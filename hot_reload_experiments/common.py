import json, os, re, time
import sglang as sgl

TARGET = "/models/ref/Qwen3.8-27B"
DRAFTER = "/models/ref/Qwen3.8-27B-DFlash2"
QUESTIONS = [
    "A bakery sells 48 muffins in the morning and twice as many in the afternoon. Each muffin costs $3. How much money does the bakery make in a day? Explain step by step.",
    "Tom has 5 boxes with 12 pencils each. He gives 17 pencils to his friends and loses 4. How many pencils does he have left? Explain step by step.",
    "A train travels 60 miles per hour for 2.5 hours, then 40 miles per hour for 1.5 hours. What is the total distance? Explain step by step.",
    "Write a short Python function that returns the n-th Fibonacci number, and explain how it works.",
]

def engine_kwargs(**over):
    kw = dict(model_path=TARGET, dtype="bfloat16", mem_fraction_static=0.90, max_running_requests=4,
              cuda_graph_max_bs_decode=4, chunked_prefill_size=8192, disable_radix_cache=True, random_seed=0,
              speculative_algorithm="DFLASH", speculative_draft_model_path=DRAFTER, speculative_num_draft_tokens=8,
              log_level="info")
    kw.update(over)
    return {k: v for k, v in kw.items() if v is not None}

def prompts(engine):
    tok = engine.tokenizer_manager.tokenizer
    return [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            for q in QUESTIONS]

def run(engine, ps, max_new_tokens=256):
    """Greedy, one request at a time. Returns per-request output ids and timing."""
    try:
        engine.flush_cache()
    except Exception:
        pass
    rows = []
    for p in ps:
        t = time.perf_counter()
        o = engine.generate(p, {"temperature": 0, "top_k": 1, "max_new_tokens": max_new_tokens})
        dt = time.perf_counter() - t
        m = o["meta_info"]
        rows.append({"ids": o.get("output_ids"), "text": o["text"], "n": m["completion_tokens"],
                     "verify": m.get("spec_verify_ct"), "s": dt})
    return rows

def summary(rows):
    n = sum(r["n"] for r in rows); s = sum(r["s"] for r in rows); v = sum(r["verify"] or 0 for r in rows)
    return {"tokens": n, "tok_s": round(n / s, 1), "tau": round(n / v, 2) if v else None}

def same(a, b):
    return [ra["text"] == rb["text"] for ra, rb in zip(a, b)]
