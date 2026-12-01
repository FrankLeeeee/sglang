"""The pull request's own integration test, on a local small model."""
import hashlib, sys, tempfile, time
from pathlib import Path
import sglang as sgl

MODEL = "/models/small/Qwen2.5-0.5B-Instruct"
PROMPTS = ["The capital of France is", "Write the numbers from one to ten in words:", "A haiku about the ocean:"]
SAMPLING = {"temperature": 0, "max_new_tokens": 8}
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
    t = time.perf_counter()
    engine = sgl.Engine(model_path=MODEL, enable_forward_hot_reload=True, disable_prefill_cuda_graph=True,
                        cuda_graph_max_bs_decode=4)
    startup = time.perf_counter() - t
    def gen():
        engine.flush_cache()
        return [o["text"] for o in engine.generate(PROMPTS, SAMPLING)]
    def calls():
        lines = log.read_text().split() if log.exists() else []
        return {k: lines.count(k) for k in ("capture", "eager")}
    try:
        base = gen(); print("baseline", base, calls())
        t = time.perf_counter(); out = engine.hot_reload_forward(str(cand)); switch = time.perf_counter() - t
        print("hot_reload_forward ->", out, "calls after reload", calls())
        assert out["active"] == hashlib.sha256(cand.read_bytes()).hexdigest()
        after = calls(); assert after["capture"] > 0
        same = gen() == base; c2 = calls(); print("same tokens after swap:", same, c2)
        t = time.perf_counter(); back = engine.restore_forward(); restore = time.perf_counter() - t
        print("restore_forward ->", back)
        c3 = calls(); same2 = gen() == base; print("same tokens after restore:", same2, "no more wrapper calls:", calls() == c3)
        try:
            engine.hot_reload_forward(str(cand), sha256="0" * 64); print("BAD: wrong digest accepted")
        except Exception as e:
            print("wrong digest refused:", type(e).__name__, str(e)[:120])
        print(f"RESULT startup {startup:.1f} s, switch {switch:.2f} s (recapture {out['capture_s']:.2f} s), restore {restore:.2f} s")
    finally:
        engine.shutdown()

if __name__ == "__main__":
    main()
