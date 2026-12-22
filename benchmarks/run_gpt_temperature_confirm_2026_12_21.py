"""run_gpt_temperature_confirm_2026_12_21.py -- big-sample T confirm.

The temperature sweep (32 samples/T) found T=0.6 real-word 89.76%
vs T=0.8 (demo default) 84.28% on the shipped longrun-best weights.
Before recommending a demo default change, confirm T=0.5, T=0.6 and T=0.7
on the FULL big-eval seed list (4 prompts x 16 seeds x 80 chars,
~1,200 tokens each, identical prompts/seeds as
gpt_realword_big_eval_2026-12-21.json, whose T=0.8 row is the
reference: 83.19%, 995/1196). Also reports unique-word ratio and
repetition (most-common-word share) so the diversity cost is honest.
Workers=2, deterministic. Outputs
benchmarks/gpt_temperature_confirm_2026-12-21.json + .md.
Evidence only: demo files are NOT edited here.
"""
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

from gpt import GPT  # noqa: E402
import gpt_big_eval_lib_2026_12_21 as lib  # noqa: E402
from gpt_big_eval_lib_2026_12_21 import (  # noqa: E402
    PROMPTS, SEEDS, _score_sample, _worker_init, diff_stats,
    generate_fast, load_eval_context, score_block)

TEMPERATURES = [0.5, 0.6, 0.7]
OUT_JSON = os.path.join(HERE, "gpt_temperature_confirm_2026-12-21.json")
OUT_MD = os.path.join(HERE, "gpt_temperature_confirm_2026-12-21.md")
WEIGHTS = os.path.join(REPO_ROOT, "data", "gpt_model_longrun_best.json")
BIG_EVAL_JSON = os.path.join(HERE, "gpt_realword_big_eval_2026-12-21.json")


def _task(task):
    prompt, seed, temp = task
    chars = lib._WORKER["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    ids = generate_fast(lib._WORKER["model"], [stoi[c] for c in prompt],
                        seed=seed, temperature=temp)
    text = "".join(chars[i] for i in ids)
    s = _score_sample(prompt, seed, text, lib._WORKER["word_set"])
    s["temperature"] = temp
    return s


def main():
    t_start = time.time()
    _, val_ids, tok, info, word_set = load_eval_context()
    model = GPT.load(WEIGHTS)
    tasks = [(p, s, t) for t in TEMPERATURES for p in PROMPTS
             for s in SEEDS]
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
    with open(BIG_EVAL_JSON) as f:
        big = json.load(f)
    ref = big["models"]["longrun_best_14250"]["real_word_primary_incl_prompt"]
    ref_gen = big["models"]["longrun_best_14250"]["real_word_generated_only"]
    rows = {}
    for temp in TEMPERATURES:
        sub = [s for s in samples if s["temperature"] == temp]
        ok = sum(s["real_word_ok_incl_prompt"] for s in sub)
        n = sum(s["real_word_n_incl_prompt"] for s in sub)
        okg = sum(s["real_word_ok_generated_only"] for s in sub)
        ng = sum(s["real_word_n_generated_only"] for s in sub)
        gen_words = []
        for s in sub:
            gen_words += re.findall(r"[A-Za-z]+",
                                    s["text"][len(s["prompt"]):].lower())
        counts = Counter(gen_words)
        rows[str(temp)] = {
            "temperature": temp,
            "real_word_primary": score_block(ok, n),
            "real_word_generated_only": score_block(okg, ng),
            "unique_word_ratio_generated":
                len(counts) / len(gen_words) if gen_words else 0.0,
            "most_common_words": counts.most_common(10),
            "diff_vs_T0.8_big_eval_primary": diff_stats(
                score_block(ok, n), ref),
            "samples": sub,
        }
        r = rows[str(temp)]
        print(f"T={temp}: {r['real_word_primary']['percent']:.2f}% "
              f"({ok}/{n}), diff vs T0.8 big "
              f"{r['diff_vs_T0.8_big_eval_primary']['diff_pp']:+.2f}pp, "
              f"unique {r['unique_word_ratio_generated']:.3f}",
              flush=True)
    res = {
        "date": "2026-12-21",
        "model": "data/gpt_model_longrun_best.json (shipped)",
        "design": {"temperatures": TEMPERATURES, "prompts": PROMPTS,
                   "seeds_per_prompt": SEEDS, "top_k": 40, "context": 32,
                   "n_new_chars": 80,
                   "reference_T0.8": {"primary": ref,
                                      "generated_only": ref_gen,
                                      "source": "gpt_realword_big_eval_"
                                                "2026-12-21.json"}},
        "rows": rows,
        "wall_seconds": round(time.time() - t_start, 1),
        "note": "Real-word is exact-word match, not readability. "
                "Lower T trades diversity for word-shape; unique "
                "ratio + most-common words show the cost. Demo not "
                "edited; default change is Boss/coordinator decision.",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    lines = ["# GPT temperature confirm (big sample) — 2026-12-21", "",
             "Shipped longrun-best, full big-eval seed list "
             "(64 samples, ~1,200 tokens per temperature). Reference "
             f"T=0.8 (demo default): {ref['percent']:.2f}% "
             f"({ref['ok']}/{ref['n']}).", "",
             "| T | real-word primary | generated-only | unique "
             "ratio | diff vs T=0.8 |", "|---|---|---|---|---|"]
    for temp in TEMPERATURES:
        r = rows[str(temp)]
        p, g = r["real_word_primary"], r["real_word_generated_only"]
        d = r["diff_vs_T0.8_big_eval_primary"]
        lines.append(
            f"| {temp} | {p['percent']:.2f}% ({p['ok']}/{p['n']}) | "
            f"{g['percent']:.2f}% ({g['ok']}/{g['n']}) | "
            f"{r['unique_word_ratio_generated']:.3f} | "
            f"{d['diff_pp']:+.2f}pp (SE {d['se_pp']:.2f}, "
            f"z={d['z']:.1f}) |")
    lines += ["", "Samples + most-common words in JSON. Text still "
              "garbled at every temperature; this is word-shape, not "
              "readability. Demo not edited.", ""]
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
