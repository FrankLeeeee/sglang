"""Which recapture breaks the prefill graphs? Steps are given on the command line, e.g. target draft prefill+target+draft."""
import sys, time
sys.path.insert(0, "/work")
from common import *

def main():
    steps = sys.argv[1:]
    engine = sgl.Engine(**engine_kwargs())
    rpc = engine.rpc_json
    try:
        ps = prompts(engine)
        run(engine, ps[:1], 32)
        base = run(engine, ps); print("RESULT baseline", summary(base), flush=True)
        for step in steps:
            parts = set(step.split("+"))
            print("RESULT step", step, "starting", flush=True)
            r = rpc("spec_recapture", target="target" in parts, draft="draft" in parts, prefill="prefill" in parts)
            print("RESULT step", step, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            rows = run(engine, ps)
            print("RESULT step", step, "generation ok", summary(rows), "same tokens:", all(same(base, rows)), flush=True)
    finally:
        engine.shutdown()

if __name__ == "__main__":
    main()
