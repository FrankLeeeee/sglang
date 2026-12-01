"""Prototype: apply a source patch to a running engine (experiment, not for merge).

``forward_hot_reload`` swaps one callable, the target model's forward. A patch to the engine's own files (a
Triton kernel, a speculative worker method, a model class) is not reachable that way. This module does the
general case, for ``POST /live_reload`` (see ``http_server``):

``prepare``  the engine is idle; remember the source every loaded module is built from.
             (The caller then changes the files on disk.)
``apply``    set the candidate's environment variables, re-execute the definitions that changed in every
             changed module and move the new code under the objects that already exist (``__code__`` of
             functions and methods, references to replaced objects such as Triton kernels), then recapture the
             target-verify and the draft CUDA graphs, in the order they are captured at start.

Weights, KV pools and every object that was not redefined stay as they are. What cannot be made effective that
way raises ``Unsupported``: a changed module-level statement, a changed base class, a function that only ran
while the engine was built (its result is in objects that already exist), an environment variable that was read
then. The engine may be half patched after a refusal or an error, so the caller must restart it.

Needs ``SGLANG_LIVE_PATCH=1`` (see ``sglang/_live_trace.py``), ``--enable-forward-hot-reload`` and eager
prefill (``--disable-prefill-cuda-graph``): a recapture invalidates prefill graphs.
"""

import ast
import gc
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

from sglang import _live_trace
from sglang.srt.plugins.rpc_registry import register_rpc

_SOURCES: dict[str, str] = {}  # module name -> source it is currently built from
_DISABLED: str | None = "the engine has not finished starting"
_PRIMITIVES = (int, float, str, bool, bytes, type(None), tuple, frozenset)
_SKIP_CLASS_ATTRS = {"__module__", "__qualname__", "__dict__", "__weakref__", "__doc__",
                     "__firstlineno__", "__static_attributes__", "__classcell__", "__annotations__"}


class Unsupported(RuntimeError):
    """A change that live patching cannot make effective; restart the engine instead."""


# --- the modules of this process -------------------------------------------------------------------------------
def _engine_modules() -> dict:
    out = {}
    for name, mod in list(sys.modules.items()):
        if name == "sglang" or name.startswith("sglang."):
            path = getattr(mod, "__file__", None)
            if path and path.endswith(".py"):
                out[name] = mod
    return out


def record_sources() -> int:
    """Remember what every loaded module is built from: the files as they are now."""
    for name, mod in _engine_modules().items():
        try:
            _SOURCES[name] = Path(mod.__file__).read_text()
        except OSError:
            _SOURCES.pop(name, None)
    return len(_SOURCES)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- patching one module ---------------------------------------------------------------------------------------
def _key(node, counts):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ("def", node.name)
    if isinstance(node, ast.ClassDef):
        return ("class", node.name)
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = tuple(t.id for t in targets if isinstance(t, ast.Name))
        if names and len(names) == len(targets):
            return ("assign", names)
    dump = ast.dump(node)
    counts[dump] = counts.get(dump, 0) + 1
    return ("other", dump, counts[dump])


def _index(body):
    counts: dict = {}
    return {_key(node, counts): node for node in body}


def _exec(mod, node, filename):
    code = compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), filename, "exec")
    exec(code, mod.__dict__)


def _unwrap(attr):
    """The plain function under a class attribute, and how it was wrapped."""
    if isinstance(attr, staticmethod):
        return attr.__func__, "static"
    if isinstance(attr, classmethod):
        return attr.__func__, "class"
    if isinstance(attr, types.FunctionType):
        return attr, "plain"
    return None, None


def _innermost(old, new):
    while hasattr(old, "__wrapped__") and hasattr(new, "__wrapped__"):
        # A decorator built with functools.wraps: the wrapper's code is the decorator's; the definition is
        # one level down.
        if isinstance(old.__wrapped__, types.FunctionType) and isinstance(new.__wrapped__, types.FunctionType):
            old, new = old.__wrapped__, new.__wrapped__
        else:
            break
    return old, new


def _move_code(old, new, report, label, guard):
    """Put ``new``'s code under the function object ``old``, so that every reference to ``old`` (bound methods,
    callbacks, ``from x import f``) runs it."""
    old, new = _innermost(old, new)
    if guard is not None:
        guard(old.__code__.co_filename, old.__code__.co_qualname, label)
    if old.__code__.co_freevars != new.__code__.co_freevars:
        raise Unsupported(f"{label}: closure changed {old.__code__.co_freevars} -> {new.__code__.co_freevars}")
    old.__code__ = new.__code__
    old.__defaults__ = new.__defaults__
    old.__kwdefaults__ = new.__kwdefaults__
    old.__annotations__ = dict(getattr(new, "__annotations__", {}))
    report["code_moved"].append(label)


def _with_class_cell(func, old_cls, new_cls):
    """A new method's zero-argument ``super()`` must see the class it is added to."""
    if not func.__closure__:
        return func
    cells = tuple(types.CellType(old_cls) if (c.cell_contents is new_cls) else c for c in func.__closure__)
    out = types.FunctionType(func.__code__, func.__globals__, func.__name__, func.__defaults__, cells)
    out.__kwdefaults__ = func.__kwdefaults__
    out.__qualname__ = func.__qualname__
    return out


def _replace_refs(old, new, report, label):
    """Point every holder of ``old`` (a replaced object, e.g. a Triton kernel) at ``new``."""
    done, left = 0, []
    for ref in gc.get_referrers(old):
        if isinstance(ref, dict):
            for k, v in list(ref.items()):
                if v is old:
                    ref[k] = new
                    done += 1
        elif isinstance(ref, list):
            for i, v in enumerate(ref):
                if v is old:
                    ref[i] = new
                    done += 1
        elif isinstance(ref, types.CellType):
            ref.cell_contents = new
            done += 1
        elif isinstance(ref, types.FrameType) or (isinstance(ref, types.MethodType) and ref.__self__ is old):
            continue
        elif (type(ref).__module__ or "").split(".")[0] == "triton":
            continue  # the old kernel's own compilation records
        else:
            left.append(type(ref).__name__)
    report["replaced"].append({"object": label, "references_moved": done, "references_left": left})
    if left:
        raise Unsupported(f"{label}: still held by {left} after it was replaced")


def _set_name(value, owner, attr):
    """What the class statement does for a descriptor. SGLang's ``EnvField`` closes that door once its flags
    class is defined (``_allow_set_name``); a field added by a patch is let through it."""
    hook = getattr(type(value), "__set_name__", None)
    if hook is None:
        return
    gate = next((c for c in type(value).__mro__ if "_allow_set_name" in c.__dict__), None)
    was = gate._allow_set_name if gate is not None else None
    try:
        if gate is not None:
            gate._allow_set_name = True
        hook(value, owner, attr)
    finally:
        if gate is not None:
            gate._allow_set_name = was


def _patch_class(mod, name, old_node, new_node, filename, report, guard):
    head = lambda n: ([ast.dump(d) for d in n.decorator_list], [ast.dump(b) for b in n.bases],  # noqa: E731
                      [ast.dump(k) for k in n.keywords])
    if head(old_node) != head(new_node):
        raise Unsupported(f"class {name}: bases or decorators changed")
    old_body, new_body = _index(old_node.body), _index(new_node.body)
    changed = [(k, n) for k, n in new_body.items() if k not in old_body or ast.dump(old_body[k]) != ast.dump(n)]
    for key, node in changed:
        if key[0] == "class" or (key[0] == "other" and not (isinstance(node, ast.Expr)
                                                           and isinstance(node.value, ast.Constant))):
            raise Unsupported(f"class {name}: statement changed: {ast.unparse(node)[:80]!r}")
    if not changed:
        return
    old_cls = mod.__dict__[name]
    if all(key[0] == "assign" and key not in old_body for key, _ in changed):
        # Only new class attributes (the usual case: a new option in a flags class). Each is evaluated on its
        # own; the class body is not executed again, which a class that guards its definition would refuse.
        for key, node in changed:
            scope: dict = {}
            code = compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), filename, "exec")
            exec(code, mod.__dict__, scope)
            for attr, value in scope.items():
                setattr(old_cls, attr, value)
                _set_name(value, old_cls, attr)
                report["added"].append(f"{mod.__name__}.{name}.{attr}")
        return
    _exec(mod, new_node, filename)
    new_cls = mod.__dict__[name]
    mod.__dict__[name] = old_cls
    for key, node in changed:
        attrs = [key[1]] if key[0] == "def" else list(key[1]) if key[0] == "assign" else []
        for attr in attrs:
            if attr in _SKIP_CLASS_ATTRS:
                continue
            label = f"{mod.__name__}.{name}.{attr}"
            value, old_value = new_cls.__dict__.get(attr), old_cls.__dict__.get(attr)
            new_f, kind = _unwrap(value)
            old_f, old_kind = _unwrap(old_value)
            if new_f is not None and old_f is not None and kind == old_kind:
                _move_code(old_f, new_f, report, label, guard)
            elif new_f is not None and attr not in old_cls.__dict__:
                fixed = _with_class_cell(new_f, old_cls, new_cls)
                wrap = {"static": staticmethod, "class": classmethod, "plain": lambda f: f}[kind]
                setattr(old_cls, attr, wrap(fixed))
                report["added"].append(label)
            elif isinstance(value, property) and isinstance(old_value, property):
                for part in ("fget", "fset", "fdel"):
                    a, b = getattr(old_value, part), getattr(value, part)
                    if a is not None and b is not None:
                        _move_code(a, b, report, f"{label}.{part}", guard)
            elif attr not in old_cls.__dict__:
                setattr(old_cls, attr, value)
                _set_name(value, old_cls, attr)
                report["added"].append(label)
            else:
                raise Unsupported(f"{label}: class attribute changed")


def patch_module(mod, old_src: str, new_src: str, guard=None) -> dict:
    """``guard(file, qualname, label)`` may refuse a function whose code is about to be replaced."""
    report = {"module": mod.__name__, "code_moved": [], "added": [], "replaced": []}
    filename = mod.__file__
    old_top, new_top = _index(ast.parse(old_src).body), _index(ast.parse(new_src).body)
    changed = [(k, n) for k, n in new_top.items() if k not in old_top or ast.dump(old_top[k]) != ast.dump(n)]
    # Refuse before touching anything.
    for key, node in changed:
        if key[0] == "other" and not isinstance(node, (ast.Import, ast.ImportFrom)):
            raise Unsupported(f"{mod.__name__}: module-level statement changed: {ast.unparse(node)[:80]!r}")
    for key, node in changed:
        kind = key[0]
        if kind == "other":
            _exec(mod, node, filename)
            report["added"].append(f"{mod.__name__}: {ast.unparse(node)[:60]}")
        elif kind == "assign":
            olds = {n: mod.__dict__[n] for n in key[1] if n in mod.__dict__ and key in old_top}
            _exec(mod, node, filename)
            for n in key[1]:
                label = f"{mod.__name__}.{n}"
                if n not in olds:
                    report["added"].append(label)
                elif callable(olds[n]) and not isinstance(olds[n], type):
                    _replace_refs(olds[n], mod.__dict__[n], report, label)
                else:
                    raise Unsupported(f"{label}: module-level value changed")
        elif kind == "def":
            name = key[1]
            old = mod.__dict__.get(name) if key in old_top else None
            _exec(mod, node, filename)
            new = mod.__dict__[name]
            label = f"{mod.__name__}.{name}"
            if old is None:
                report["added"].append(label)
            elif isinstance(old, types.FunctionType) and isinstance(new, types.FunctionType):
                mod.__dict__[name] = old
                _move_code(old, new, report, label, guard)
            else:
                # A decorated definition that is an object of its own (a Triton kernel): the new object
                # replaces the old one wherever it is held.
                _replace_refs(old, new, report, label)
        elif kind == "class":
            name = key[1]
            if key not in old_top:
                _exec(mod, node, filename)
                report["added"].append(f"{mod.__name__}.{name}")
            else:
                _patch_class(mod, name, old_top[key], node, filename, report, guard)
    return report


def patch_changed(guard=None) -> dict:
    """Patch every loaded module whose file no longer matches what it is built from. Returns what was done and,
    per changed file, the hash of the source that is now loaded."""
    if not _SOURCES:
        raise RuntimeError("no record of the loaded sources: call prepare before changing files")
    started = time.perf_counter()
    todo = []
    for name, mod in _engine_modules().items():
        old = _SOURCES.get(name)
        try:
            new = Path(mod.__file__).read_text()
        except OSError:
            raise Unsupported(f"{name}: its file {mod.__file__} is gone") from None
        if old is None:
            raise Unsupported(f"{name} was imported after prepare")
        if new != old:
            todo.append((name, mod, old, new))
    reports = []
    for name, mod, old, new in todo:
        reports.append(patch_module(mod, old, new, guard))
        _SOURCES[name] = new
    root = _live_trace.ROOT
    return {"patch_s": time.perf_counter() - started, "reports": reports,
            "loaded": {os.path.relpath(mod.__file__, os.path.dirname(root.rstrip(os.sep))): _sha(new)
                       for _, mod, _, new in todo}}


def apply_env(env: dict, check: bool) -> list:
    """Set (or, for ``None``, unset) variables in this process. With ``check``, refuse one that was read while
    the engine was built."""
    changed = []
    for key, value in env.items():
        current = os.environ.get(key)
        if value == current:
            continue
        why = _live_trace.baked(key) if check else None
        if why:
            raise Unsupported(f"environment variable {key}: {why}")
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
        changed.append(key)
    return changed


def _guard(file: str, qualname: str, label: str) -> None:
    ran = _live_trace.ran(file, qualname)
    if ran["startup"] and not (ran["capture"] or ran["serving"]):
        raise Unsupported(f"{label} only ran while the engine was built")


# --- the scheduler process -------------------------------------------------------------------------------------
def _memory() -> dict:
    import torch

    free, _ = torch.cuda.mem_get_info()
    gib = 1 << 30
    return {"free_gib": round(free / gib, 3), "allocated_gib": round(torch.cuda.memory_allocated() / gib, 3),
            "reserved_gib": round(torch.cuda.memory_reserved() / gib, 3)}


def _idle(scheduler):
    if not scheduler.is_fully_idle():
        raise RuntimeError("the engine is serving requests")


def recapture(scheduler, target: bool = True, draft: bool = True, prefill: bool = False) -> dict:
    import torch

    _idle(scheduler)
    if not scheduler.flush_cache():
        raise RuntimeError("could not flush the KV cache")
    torch.cuda.synchronize()
    out = {}
    runner = scheduler.tp_worker.model_runner
    if prefill:
        started = time.perf_counter()
        runner.init_prefill_cuda_graph()
        torch.cuda.synchronize()
        out["prefill_s"] = time.perf_counter() - started
    if target:
        started = time.perf_counter()
        runner.recapture_decode_cuda_graph()
        torch.cuda.synchronize()
        out["target_s"] = time.perf_counter() - started
    worker = scheduler.draft_worker
    if draft and worker is not None:
        started = time.perf_counter()
        draft_runner = worker.draft_model_runner
        # The worker appends its sampler (and prefetch) hooks each time it captures.
        draft_runner.capture_tail_hooks.clear()
        if hasattr(draft_runner, "capture_head_hooks"):
            draft_runner.capture_head_hooks.clear()
        worker.init_cuda_graphs()
        torch.cuda.synchronize()
        out["draft_s"] = time.perf_counter() - started
    out["memory"] = _memory()
    return out


def finish_startup(scheduler) -> None:
    """Called once the scheduler is built: decide whether this engine can be patched live, learn what a graph
    capture runs, and enter the serving stage."""
    global _DISABLED
    from sglang.srt.runtime_context import get_exec, get_parallel

    if not _live_trace.ENABLED or not get_exec().features.enable_forward_hot_reload:
        _DISABLED = "start the engine with SGLANG_LIVE_PATCH=1 and --enable-forward-hot-reload"
        return
    try:
        parallel = get_parallel()
        if parallel.attn_dp_size > 1 or parallel.pp_size > 1:
            raise Unsupported("live patching supports tensor parallelism only")
        if scheduler.tp_worker.model_runner.has_prefill_cuda_graph():
            raise Unsupported("live patching needs eager prefill: --disable-prefill-cuda-graph")
        _live_trace.stage("capture")
        recapture(scheduler)
        _DISABLED = None
    except Exception as exc:  # noqa: BLE001
        _DISABLED = f"{type(exc).__name__}: {exc}"
    finally:
        _live_trace.stage("serving")
    record_sources()


def _enabled(scheduler):
    if _DISABLED is not None:
        raise Unsupported(f"live patching is off: {_DISABLED}")
    _idle(scheduler)


@register_rpc("live_prepare")
def live_prepare(scheduler) -> str:
    _enabled(scheduler)
    return json.dumps({"modules": record_sources()})


@register_rpc("live_apply")
def live_apply(scheduler, *, env: str = "{}") -> str:
    _enabled(scheduler)
    started = time.perf_counter()
    env_changed = apply_env(json.loads(env), check=True)
    out = patch_changed(_guard)
    out["env_changed"] = env_changed
    if out["reports"] or env_changed:
        _live_trace.stage("capture")
        try:
            out["recapture"] = recapture(scheduler)
        finally:
            _live_trace.stage("serving")
    out["total_s"] = time.perf_counter() - started
    return json.dumps(out)


# --- the front-end process (HTTP server, tokenizer manager) ------------------------------------------------------
def frontend_prepare() -> dict:
    return {"modules": record_sources()}


def frontend_apply(env: dict) -> dict:
    apply_env(env, check=False)
    out = patch_changed(None)
    return {"patch_s": out["patch_s"], "loaded": out["loaded"]}


# --- the experiment's own calls (hot_reload_experiments/) ---------------------------------------------------------
@register_rpc("live_snapshot")
def live_snapshot(scheduler) -> str:
    return json.dumps({"modules": record_sources(), "memory": _memory()})


@register_rpc("live_patch")
def live_patch(scheduler) -> str:
    _idle(scheduler)
    out = patch_changed(None)
    return json.dumps({"s": out["patch_s"], "changed_modules": [r["module"] for r in out["reports"]],
                       "reports": [{**r, "stale": []} for r in out["reports"]]})


@register_rpc("spec_recapture")
def spec_recapture(scheduler, *, target: bool = True, draft: bool = True, prefill: bool = False) -> str:
    return json.dumps(recapture(scheduler, target=target, draft=draft, prefill=prefill))
