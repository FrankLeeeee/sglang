"""What an engine process did in which stage of its life (prototype, see ``live_patch``).

Installed from ``sglang/__init__.py`` when ``SGLANG_LIVE_PATCH=1``, before anything else of the engine is
imported. It records, per stage (``startup``: imports and construction; ``capture``: a CUDA graph capture;
``serving``: everything after):

- which engine functions started at least once (``sys.monitoring``; each function reports once per stage and is
  switched off again, so the cost is a few milliseconds per stage), and
- which environment variables were read through ``os.environ``.

A live patch uses both to refuse what it cannot make effective: a function that only ran while the engine was
built has left its result in objects that already exist, and a variable that was read then may be baked in.

Standard library only.
"""

import os
import sys

ENABLED = os.environ.get("SGLANG_LIVE_PATCH") == "1"
ROOT = os.path.dirname(os.path.abspath(__file__)) + os.sep
STAGES = ("startup", "capture", "serving")
STAGE = "startup"
CODES = {s: set() for s in STAGES}          # (file, qualified name)
ENV_READS = {s: set() for s in STAGES}
ENV_READERS: dict = {}                      # variable -> {(file, qualified name)} of who read it during start-up
_OWN = (os.path.join(ROOT, "srt", "environ.py"), os.path.join(ROOT, "_live_trace.py"))
_TOOL = None


def _on_start(code, offset):
    name = code.co_filename
    if name.startswith(ROOT):
        CODES[STAGE].add((name, code.co_qualname))
    return sys.monitoring.DISABLE


def _reader():
    """The engine code that is reading the environment: the nearest frame in the engine that is not the
    flags module's own accessor. ``None`` when no engine code is on the stack."""
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if name.startswith(ROOT) and name not in _OWN:
            return (name, frame.f_code.co_qualname)
        frame = frame.f_back
    return None


def baked(key: str) -> str | None:
    """Why a variable that was read during start-up may be baked into the engine, or None when every reader
    is a function that has run again since (so it reads the variable each time it is used)."""
    for reader in ENV_READERS.get(key, ()):
        if reader is None:
            return "code outside the engine read it during start-up"
        file, qualname = reader
        if qualname == "<module>":
            return f"{os.path.relpath(file, ROOT)} reads it when it is imported"
        seen = ran(file, qualname)
        if not (seen["capture"] or seen["serving"]):
            return f"{qualname} read it while the engine was built and has not run since"
    return None


def stage(name: str) -> None:
    """Enter a stage; every function reports once more in it."""
    global STAGE
    assert name in STAGES
    STAGE = name
    if _TOOL is not None:
        sys.monitoring.restart_events()


def install() -> None:
    global _TOOL
    if _TOOL is not None:
        return

    class LoggedEnviron(os._Environ):
        def __getitem__(self, key):
            ENV_READS[STAGE].add(key)
            if STAGE == "startup":          # who asked: start-up is not timed, so the stack walk costs nothing
                ENV_READERS.setdefault(key, set()).add(_reader())
            return super().__getitem__(key)

    os.environ.__class__ = LoggedEnviron
    mon = sys.monitoring
    for tool in (4, 3):
        try:
            mon.use_tool_id(tool, "sglang_live_patch")
        except ValueError:
            continue
        _TOOL = tool
        mon.register_callback(tool, mon.events.PY_START, _on_start)
        mon.set_events(tool, mon.events.PY_START)
        return
    raise RuntimeError("no free sys.monitoring tool id for the live-patch trace")


def ran(file: str, qualname: str) -> dict:
    """In which stages the function, or a function defined inside it, started."""
    inner = qualname + ".<locals>."
    return {s: any(f == file and (q == qualname or q.startswith(inner)) for f, q in CODES[s]) for s in STAGES}
