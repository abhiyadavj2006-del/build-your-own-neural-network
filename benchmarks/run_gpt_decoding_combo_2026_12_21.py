"""run_gpt_decoding_combo_2026_12_21.py -- T x top-k combo, big sample.

Temperature sweep: T0.6 >> T0.8. Decoding sweep: topk5/topk10 >
topk40, context 32 best. Interaction untested. This tests, on the
FULL big-eval seed list (64 samples/config, ~1,200 tokens) on the
shipped longrun-best weights, context 32:
  (T0.6, topk10), (T0.7, topk10), (T0.6, topk5)
Reference rows come from existing files: (T0.8, topk40) big eval
83.19% (995/1196) and (T0.6, topk40) temperature-confirm.
Metrics: primary/generated-only real-word, unique-word ratio,
most-common words. Workers=2. Outputs
benchmarks/gpt_decoding_combo_2026-12-21.json + .md. Demo not edited;
any default-change recommendation is evidence for Boss/coordinator.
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

CONFIGS = [("T0.6_topk10", 0.6, 10), ("T0.7_topk10", 0.7, 10),
           ("T0.6_topk5", 0.6, 5)]
OUT_JSON = os.path.join(HERE, "gpt_decoding_combo_2026-12-21.json")
OUT_MD = os.path.join(HERE, "gpt_decoding_combo_2026-12-21.md")
WEIGHTS = os.path.join(REPO_ROOT, "data", "gpt_model_longrun_best.json")


def _task(task):
    prompt, seed, name, temp, top_k = task
    chars = lib._WORKER["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    ids = generate_fast(lib._WORKER["model"], [stoi[c] for c in prompt],
                        seed=seed, temperature=temp, top_k=top_k,
                        context=32)
    text = "".join(chars[i] for i in ids)
    s = _score_sample(prompt, seed, text, lib._WORKER["word_set"])
    s["config"] = name
    return s


def main():
    t_start = time.time()
    _, val_ids, tok, info, word_set = load_eval_context()
    model = GPT.load(WEIGHTS)
    tasks = [(p, s, name, t, tk)
             for name, t, tk in CONFIGS for p in PROMPTS for s in SEEDS]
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
    with open(os.path.join(HERE,
                           "gpt_realword_big_eval_2026-12-21.json")) as f:
        ref = json.load(f)["models"]["longrun_best_14250"][
            "real_word_primary_incl_prompt"]
    rows = {}
    for name, temp, top_k in CONFIGS:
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
            "temperature": temp, "top_k": top_k, "context": 32,
            "real_word_primary": score_block(ok, n),
            "real_word_generated_only": score_block(okg, ng),
            "unique_word_ratio_generated":
                len(set(gen_words)) / len(gen_words) if gen_words else 0.0,
            "most_common_words": Counter(gen_words).most_common(10),
            "diff_vs_demo_default_T0.8_topk40": diff_stats(
                score_block(ok, n), ref),
            "samples": sub,
        }
        r = rows[name]
        print(f"{name}: {r['real_word_primary']['percent']:.2f}% "
              f"({ok}/{n}), unique "
              f"{r['unique_word_ratio_generated']:.3f}, diff vs demo "
              f"default {r['diff_vs_demo_default_T0.8_topk40']['diff_pp']:+.2f}pp",
              flush=True)
    res = {"date": "2026-12-21",
           "model": "data/gpt_model_longrun_best.json (shipped)",
           "design": {"configs": [c[0] for c in CONFIGS],
                      "prompts": PROMPTS, "seeds_per_prompt": SEEDS,
                      "context": 32, "n_new_chars": 80,
                      "reference_demo_default": ref},
           "rows": rows,
           "wall_seconds": round(time.time() - t_start, 1),
           "note": "Real-word is word-shape, not readability; "
                   "diversity cost in unique ratio. Demo not edited."}
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    lines = ["# GPT decoding combo (T x top-k, big sample) — 2026-12-21",
             "",
             f"Shipped longrun-best, context 32, 64 samples/config. "
             f"Demo default reference (T0.8/topk40): "
             f"{ref['percent']:.2f}% ({ref['ok']}/{ref['n']}).", "",
             "| config | real-word primary | generated-only | unique "
             "ratio | diff vs demo default |", "|---|---|---|---|---|"]
    for name, temp, top_k in CONFIGS:
        r = rows[name]
        p, g = r["real_word_primary"], r["real_word_generated_only"]
        d = r["diff_vs_demo_default_T0.8_topk40"]
        lines.append(
            f"| {name} | {p['percent']:.2f}% ({p['ok']}/{p['n']}) | "
            f"{g['percent']:.2f}% ({g['ok']}/{g['n']}) | "
            f"{r['unique_word_ratio_generated']:.3f} | "
            f"{d['diff_pp']:+.2f}pp (SE {d['se_pp']:.2f}) |")
    lines += ["", "Samples in JSON. Text still garbled; demo not "
              "edited.", ""]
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
