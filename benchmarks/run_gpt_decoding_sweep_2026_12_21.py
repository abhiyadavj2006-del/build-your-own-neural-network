"""run_gpt_decoding_sweep_2026_12_21.py -- context / top-k edge verify.

Night of 20-21 Dec 2026, after both pilots failed the worthy rule
(no big training). The demo defaults are temperature 0.8, top-k 40,
context 32 (demo/gpt.html). Temperature is swept separately; this
sweeps the other two decoding knobs on the shipped longrun-best
weights at T=0.8:
  context in [16, 32, 64] at top_k=40
  top_k in [5, 10, 20, 40, None] at context=32
(ctx32/topk40 is the shared reference row, generated once.)
Same 4 prompts, seeds [1234]+31000..31006 (32 samples/config,
80 chars). Metrics: primary real-word (historical definition),
generated-only, unique-word ratio. Workers=2, deterministic samples.
Outputs benchmarks/gpt_decoding_sweep_2026-12-21.json + .md.
Evidence only: demo files are NOT edited here.
"""
import json
import multiprocessing as mp
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

from gpt import GPT  # noqa: E402
import gpt_big_eval_lib_2026_12_21 as lib  # noqa: E402
from gpt_big_eval_lib_2026_12_21 import (  # noqa: E402
    PROMPTS, _score_sample, _worker_init, diff_stats, generate_fast,
    load_eval_context, score_block)

SEEDS = [1234] + [31000 + i for i in range(7)]
CONFIGS = [
    ("ctx16_topk40", 16, 40),
    ("ctx32_topk40_ref", 32, 40),
    ("ctx64_topk40", 64, 40),
    ("ctx32_topk5", 32, 5),
    ("ctx32_topk10", 32, 10),
    ("ctx32_topk20", 32, 20),
    ("ctx32_topkNone", 32, None),
]
OUT_JSON = os.path.join(HERE, "gpt_decoding_sweep_2026-12-21.json")
OUT_MD = os.path.join(HERE, "gpt_decoding_sweep_2026-12-21.md")
WEIGHTS = os.path.join(REPO_ROOT, "data", "gpt_model_longrun_best.json")


def _task(task):
    prompt, seed, name, context, top_k = task
    chars = lib._WORKER["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    ids = generate_fast(lib._WORKER["model"], [stoi[c] for c in prompt],
                        seed=seed, temperature=0.8, top_k=top_k,
                        context=context)
    text = "".join(chars[i] for i in ids)
    s = _score_sample(prompt, seed, text, lib._WORKER["word_set"])
    s["config"] = name
    return s


def main():
    t_start = time.time()
    _, val_ids, tok, info, word_set = load_eval_context()
    model = GPT.load(WEIGHTS)
    tasks = [(p, s, name, ctx, tk)
             for name, ctx, tk in CONFIGS for p in PROMPTS for s in SEEDS]
    with mp.Pool(processes=2, initializer=_worker_init,
                 initargs=(model.get_weights(), tok.chars,
                           word_set)) as pool:
        samples = []
        # Per-result timeout (_it.next(t); builtin next(it,t) timeout NAHI hai) (600s): worker atak jaye to run
        # bina seema nahi rukega. Aam intezaar dasiyon second hai,
        # isliye seema jaan-boojh kar bahut upar hai.
        _it = pool.imap(_task, tasks, chunksize=1)  # chunksize>1: imap=generator, _it.next(t) tootega
        for i in range(1, len(tasks) + 1):
            try:
                s = _it.next(600)
            except mp.TimeoutError:
                raise SystemExit("worker se 600s me agla result nahi aaya -- run roka gaya (pool timeout, 21 Dec 2026); purani output file par bharosa mat karo, dobara chalao")
            samples.append(s)
            if i % 32 == 0:
                print(f"{i}/{len(tasks)} samples "
                      f"({time.time()-t_start:.0f}s)", flush=True)
    rows = {}
    for name, ctx, tk in CONFIGS:
        sub = [s for s in samples if s["config"] == name]
        ok = sum(s["real_word_ok_incl_prompt"] for s in sub)
        n = sum(s["real_word_n_incl_prompt"] for s in sub)
        okg = sum(s["real_word_ok_generated_only"] for s in sub)
        ng = sum(s["real_word_n_generated_only"] for s in sub)
        gen_words = []
        for s in sub:
            gen_words += re.findall(r"[A-Za-z]+",
                                    s["text"][len(s["prompt"]):].lower())
        rows[name] = {
            "context": ctx, "top_k": tk,
            "real_word_primary": score_block(ok, n),
            "real_word_generated_only": score_block(okg, ng),
            "unique_word_ratio_generated":
                len(set(gen_words)) / len(gen_words) if gen_words else 0.0,
            "samples": sub,
        }
        r = rows[name]["real_word_primary"]
        print(f"{name}: real-word {r['percent']:.2f}% ({ok}/{n}), "
              f"unique {rows[name]['unique_word_ratio_generated']:.3f}",
              flush=True)
    ref = rows["ctx32_topk40_ref"]["real_word_primary"]
    for name in rows:
        rows[name]["diff_vs_ref_primary"] = diff_stats(
            rows[name]["real_word_primary"], ref)
    res = {
        "date": "2026-12-21",
        "model": "data/gpt_model_longrun_best.json (shipped)",
        "design": {"temperature": 0.8, "prompts": PROMPTS,
                   "seeds_per_prompt": SEEDS, "n_new_chars": 80,
                   "configs": [c[0] for c in CONFIGS],
                   "demo_defaults": "T=0.8 topk=40 context=32 "
                                    "(demo/gpt.html)"},
        "rows": rows,
        "wall_seconds": round(time.time() - t_start, 1),
        "note": "Real-word is exact-word match, not readability. "
                "Evidence only; demo not edited.",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    lines = ["# GPT context / top-k sweep — 2026-12-21", "",
             "Shipped longrun-best weights, T=0.8, same prompts/seeds. "
             "Reference = demo defaults (ctx32, top-k 40). Real-word "
             "is exact-word match, not readability.", "",
             "| config | real-word primary | generated-only | "
             "unique ratio | diff vs ref |", "|---|---|---|---|---|"]
    for name, ctx, tk in CONFIGS:
        r = rows[name]
        p, g = r["real_word_primary"], r["real_word_generated_only"]
        d = r["diff_vs_ref_primary"]
        lines.append(
            f"| {name} | {p['percent']:.2f}% ({p['ok']}/{p['n']}) | "
            f"{g['percent']:.2f}% ({g['ok']}/{g['n']}) | "
            f"{r['unique_word_ratio_generated']:.3f} | "
            f"{d['diff_pp']:+.2f}pp (SE {d['se_pp']:.2f}) |")
    lines += ["", "Samples in JSON. Demo not edited.", ""]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"saved {OUT_JSON} and {OUT_MD}", flush=True)


if __name__ == "__main__":
    _args = sys.argv[1:]
    if _args in (["-h"], ["--help"]):
        print(__doc__)
        sys.exit(0)
    if _args:
        print("usage: " + os.path.basename(__file__) +
              " [-h|--help]  (no other arguments; run with no "
              "arguments to execute)", file=sys.stderr)
        sys.exit(2)
    main()
