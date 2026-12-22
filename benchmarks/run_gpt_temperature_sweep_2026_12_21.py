"""run_gpt_temperature_sweep_2026_12_21.py -- decoding lever check.

Small experiment for the night of 20-21 Dec 2026, run if the pilot
numbers do NOT justify big training (or as an extra edge verify).
Temperature was never swept: every historical real-word number used
temperature 0.8, top_k 40, context 32. Lower temperature usually
raises exact-word rate (sharper distribution) at the cost of
repetition/diversity -- this measures that trade-off honestly on the
shipped longrun-best weights (and pilot-final weights if present).

Design: temperatures [0.6, 0.7, 0.8, 0.9, 1.0], same 4 prompts,
seeds [1234] + 31000..31006 (8/prompt = 32 samples/temperature,
80 chars each, top_k 40, context 32). The 0.8 row is a subset of the
big eval's seed list, so it cross-checks. Metrics per temperature:
primary real-word (incl. prompt, historical definition),
generated-only real-word, unique-word ratio of generated text
(diversity proxy), mean sample word count. Workers=2; samples are
deterministic in (prompt, seed, temperature).

Outputs: benchmarks/gpt_temperature_sweep_2026-12-21.json + .md.
No checkpoint is modified. A temperature recommendation for the demo
is reported as evidence only -- demo files are NOT edited here.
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

TEMPERATURES = [0.6, 0.7, 0.8, 0.9, 1.0]
SEEDS = [1234] + [31000 + i for i in range(7)]
OUT_JSON = os.path.join(HERE, "gpt_temperature_sweep_2026-12-21.json")
OUT_MD = os.path.join(HERE, "gpt_temperature_sweep_2026-12-21.md")
MODELS = [
    ("longrun_best_14250",
     os.path.join(REPO_ROOT, "data", "gpt_model_longrun_best.json")),
    ("pilot2_final",
     os.path.join(REPO_ROOT, "data", "gpt_model_pilot2_2026-12-21.json")),
]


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


def sweep_model(model, tok, word_set, label):
    tasks = [(p, s, t) for t in TEMPERATURES for p in PROMPTS
             for s in SEEDS]
    t0 = time.time()
    with mp.Pool(processes=2, initializer=_worker_init,
                 initargs=(model.get_weights(), tok.chars,
                           word_set)) as pool:
        # Per-result timeout (_it.next(t); builtin next(it,t) timeout NAHI hai) (600s) + progress print: pehle yahan
        # pool ke dauraan koi print nahi tha, hang dikhta hi nahi.
        samples = []
        _it = pool.imap(_task, tasks, chunksize=1)  # chunksize>1: imap=generator, _it.next(t) tootega
        for i in range(1, len(tasks) + 1):
            try:
                samples.append(_it.next(600))
            except mp.TimeoutError:
                raise SystemExit("worker se 600s me agla result nahi aaya -- run roka gaya (pool timeout, 21 Dec 2026); purani output file par bharosa mat karo, dobara chalao")
            if i % 32 == 0:
                print(f"[{label}] {i}/{len(tasks)} samples "
                      f"({time.time()-t0:.0f}s)", flush=True)
    print(f"[{label}] {len(samples)} samples in {time.time()-t0:.0f}s",
          flush=True)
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
        uniq = len(set(gen_words)) / len(gen_words) if gen_words else 0.0
        rows[str(temp)] = {
            "temperature": temp,
            "real_word_primary": score_block(ok, n),
            "real_word_generated_only": score_block(okg, ng),
            "unique_word_ratio_generated": uniq,
            "generated_words": len(gen_words),
            "samples": sub,
        }
        r = rows[str(temp)]["real_word_primary"]
        print(f"[{label}] T={temp}: real-word {r['percent']:.2f}% "
              f"({ok}/{n}), generated-only "
              f"{rows[str(temp)]['real_word_generated_only']['percent']:.2f}%, "
              f"unique ratio {uniq:.3f}", flush=True)
    base = rows["0.8"]["real_word_primary"]
    for temp in TEMPERATURES:
        rows[str(temp)]["diff_vs_T0.8_primary"] = diff_stats(
            rows[str(temp)]["real_word_primary"], base)
    return rows


def main():
    if sys.argv[1:] not in ([], ["-h"], ["--help"]):
        print("Usage: python3 benchmarks/run_gpt_temperature_sweep_2026_12_21.py [--help]", file=sys.stderr)
        sys.exit(2)
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    t_start = time.time()
    _, val_ids, tok, info, word_set = load_eval_context()
    results = {}
    for label, path in MODELS:
        if not os.path.exists(path):
            print(f"skip {label}: {path} missing", flush=True)
            continue
        print(f"=== {label} ===", flush=True)
        results[label] = sweep_model(GPT.load(path), tok, word_set, label)
    res = {
        "date": "2026-12-21",
        "design": {"temperatures": TEMPERATURES, "prompts": PROMPTS,
                   "seeds_per_prompt": SEEDS, "top_k": 40, "context": 32,
                   "n_new_chars": 80,
                   "note": "T=0.8 seeds are a subset of the big-eval "
                           "seed list (cross-check)"},
        "models": results,
        "wall_seconds": round(time.time() - t_start, 1),
        "note": "Real-word is exact-word match, not readability; lower "
                "temperature trades diversity for word-shape. Demo "
                "files not edited; any recommendation is evidence only.",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    lines = ["# GPT temperature sweep — 2026-12-21", "",
             "Same prompts/seeds/top-k/context as the big eval; only "
             "temperature varies. Real-word = exact frequent-word "
             "match, not readability.", ""]
    for label, rows in results.items():
        lines += [f"## {label}", "",
                  "| T | real-word primary | generated-only | "
                  "unique-word ratio | diff vs T=0.8 |",
                  "|---|---|---|---|---|"]
        for temp in TEMPERATURES:
            r = rows[str(temp)]
            p, g = r["real_word_primary"], r["real_word_generated_only"]
            d = r["diff_vs_T0.8_primary"]
            lines.append(
                f"| {temp} | {p['percent']:.2f}% ({p['ok']}/{p['n']}) | "
                f"{g['percent']:.2f}% ({g['ok']}/{g['n']}) | "
                f"{r['unique_word_ratio_generated']:.3f} | "
                f"{d['diff_pp']:+.2f}pp (SE {d['se_pp']:.2f}) |")
        lines.append("")
    lines += ["Samples in JSON. No checkpoint modified, demo not edited.",
              ""]
    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines))
    print(f"saved {OUT_JSON} and {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
