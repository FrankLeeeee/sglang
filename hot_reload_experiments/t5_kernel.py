"""Live changes on Qwen3.8-27B + DFlash2 (eager prefill). Steps on the command line; a generation follows each."""
import os, sys, time
from pathlib import Path
sys.path.insert(0, "/work")
from common import *
SRC = Path("/sgl-workspace/sglang/python/sglang")
KERNELS = SRC / "kernels/ops/speculative/dflash.py"
WORKER = SRC / "srt/speculative/dflash_worker_v2.py"
ANCHOR = "            index = tl.min(tl.where(hit, offsets, top_k), axis=0)\n"
ACCEPT = "        in_range = col < (block_size - 1)\n        candidate_id = tl.load(candidate_row_ptr + (col + 1), mask=in_range, other=0)\n"
METHOD = "            target_predict = target_predict.view(bs, int(self.block_size))\n"
MARKER = "/tmp/accept_calls"
# name -> (file, old text, new text, recapture afterwards)
EDITS = {
    "benign": (KERNELS, ANCHOR, ANCHOR + "            index = tl.minimum(index, top_k - 1)\n", True),
    "second": (KERNELS, ANCHOR, ANCHOR + "            index = tl.minimum(index + 1, top_k - 1)\n", True),
    "second-norecapture": (KERNELS, ANCHOR, ANCHOR + "            index = tl.minimum(index + 1, top_k - 1)\n", False),
    "accept3": (KERNELS, ACCEPT, ACCEPT.replace("col < (block_size - 1)\n", "(col < (block_size - 1)) & (col < 3)\n"), False),
    "method": (WORKER, METHOD, f"            open({MARKER!r}, 'a').write('x\\n')\n" + METHOD, False),
}

def marks():
    return len(open(MARKER).read().split()) if os.path.exists(MARKER) else 0

def main():
    steps = sys.argv[1:]
    originals = {p: p.read_text() for p in (KERNELS, WORKER)}
    for f, old, _, _ in EDITS.values():
        assert originals[f].count(old) == 1, old
    engine = sgl.Engine(**engine_kwargs(disable_prefill_cuda_graph=True))
    rpc = engine.rpc_json
    try:
        ps = prompts(engine); run(engine, ps[:1], 32)
        rpc("live_snapshot")
        base = run(engine, ps); print("RESULT baseline", summary(base), flush=True)
        for step in steps:
            print("RESULT step", step, "starting", flush=True)
            t = time.perf_counter(); note = ""
            if step == "both":
                r = rpc("spec_recapture"); note = f"target {r['target_s']:.2f} s draft {r['draft_s']:.2f} s free {r['memory']['free_gib']} GiB"
            elif step in ("revert", "revert-norecapture"):
                for p, text in originals.items():
                    p.write_text(text)
                r = rpc("live_patch"); note = f"patch {r['s']:.3f} s {r['changed_modules']}"
                if step == "revert":
                    rpc("spec_recapture")
            else:
                f, old, new, recapture = EDITS[step]
                f.write_text(originals[f].replace(old, new))
                r = rpc("live_patch")
                note = f"patch {r['s']:.3f} s; code moved {[x for rep in r['reports'] for x in rep['code_moved']]}; replaced {[x for rep in r['reports'] for x in rep['replaced']]}; stale {[x for rep in r['reports'] for x in rep['stale']]}"
                if recapture:
                    rpc("spec_recapture")
            took = time.perf_counter() - t
            before = marks(); rows = run(engine, ps)
            print(f"RESULT step {step} ok in {took:.2f} s:", summary(rows), "same tokens:", all(same(base, rows)),
                  f"| marker line ran {marks() - before}x, verify steps {sum(r['verify'] for r in rows)} |", note, flush=True)
    finally:
        for p, text in originals.items():
            p.write_text(text)
        engine.shutdown()

if __name__ == "__main__":
    main()
