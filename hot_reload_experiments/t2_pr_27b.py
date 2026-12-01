"""The pull request on the real deployment: Qwen3.8-27B + DFlash2, eager prefill as it requires."""
import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, "/work")
from common import *

TRACED = '''
import functools
import torch
LOG = {log!r}
def make_forward(original):
    @functools.wraps(original)
    def forward(*args, **kwargs):
        with open(LOG, "a") as f:
            f.write("capture\\n" if torch.cuda.is_current_stream_capturing() else "eager\\n")
        return original(*args, **kwargs)
    return forward
'''

def main():
    d = Path(tempfile.mkdtemp()); log = d / "calls.log"; cand = d / "traced.py"
    cand.write_text(TRACED.format(log=str(log)))
    def calls():
        lines = log.read_text().split() if log.exists() else []
        return {k: lines.count(k) for k in ("capture", "eager")}
    t = time.perf_counter()
    engine = sgl.Engine(**engine_kwargs(enable_forward_hot_reload=True, disable_prefill_cuda_graph=True))
    print(f"RESULT startup {time.perf_counter() - t:.1f} s", flush=True)
    try:
        ps = prompts(engine)
        run(engine, ps[:1], 32)  # warm
        base = run(engine, ps); print("RESULT baseline", summary(base), flush=True)
        base2 = run(engine, ps); print("RESULT baseline repeat same:", same(base, base2), summary(base2), flush=True)
        print("MARK before-swap", flush=True)
        t = time.perf_counter(); out = engine.hot_reload_forward(str(cand)); sw = time.perf_counter() - t
        print(f"RESULT hot_reload_forward {sw:.2f} s -> {out}; wrapper calls {calls()}", flush=True)
        print("MARK after-swap", flush=True)
        r = run(engine, ps); print("RESULT after swap same:", same(base, r), summary(r), "wrapper calls", calls(), flush=True)
        t = time.perf_counter(); back = engine.restore_forward(); rs = time.perf_counter() - t
        print(f"RESULT restore_forward {rs:.2f} s -> {back}", flush=True)
        r = run(engine, ps); print("RESULT after restore same:", same(base, r), summary(r), flush=True)
    finally:
        engine.shutdown()

if __name__ == "__main__":
    main()
