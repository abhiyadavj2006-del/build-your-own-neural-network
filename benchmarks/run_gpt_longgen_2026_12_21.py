"""run_gpt_longgen_2026_12_21.py -- demo-length generation check.

The demo generates 200 chars by default; every real-word number so
far used 80. This checks whether the temperature advantage survives
at demo length: shipped longrun-best, T in [0.6, 0.8], top_k 40,
context 32, 200 new chars, 4 prompts x 8 seeds (32 samples/temp).
Real-word reported overall and in 4 consecutive 50-char generated
segments (drift check). Workers=2, deterministic.
Outputs benchmarks/gpt_longgen_2026-12-21.json + .md. Demo not edited.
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
    PROMPTS, _score_sample, _worker_init, diff_stats, generate_fast,
    load_eval_context, score_block)
from run_gpt_adamcarry_pilot import real_word_fraction  # noqa: E402

SEEDS = [1234] + [31000 + i for i in range(7)]
TEMPERATURES = [0.6, 0.8]
N_NEW = 200
OUT_JSON = os.path.join(HERE, "gpt_longgen_2026-12-21.json")
OUT_MD = os.path.join(HERE, "gpt_longgen_2026-12-21.md")
WEIGHTS = os.path.join(REPO_ROOT, "data", "gpt_model_longrun_best.json")


def _task(task):
    prompt, seed, temp = task
    chars = lib._WORKER["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    ids = generate_fast(lib._WORKER["model"], [stoi[c] for c in prompt],
                        n_new=N_NEW, seed=seed, temperature=temp)
    text = "".join(chars[i] for i in ids)
    s = _score_sample(prompt, seed, text, lib._WORKER["word_set"])
    s["temperature"] = temp
    gen = text[len(prompt):]
    s["segments"] = []
    for i in range(4):
        seg = gen[i * 50:(i + 1) * 50]
        _, ok, n = real_word_fraction(seg, lib._WORKER["word_set"])
        s["segments"].append({"ok": ok, "n": n})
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
        # Per-result timeout (_it.next(t); builtin next(it,t) timeout NAHI hai) (900s): worker atak jaye to run
        # bina seema nahi rukega. Aam intezaar dasiyon second hai,
        # isliye seema jaan-boojh kar bahut upar hai.
        _it = pool.imap(_task, tasks, chunksize=1)  # chunksize>1: imap=generator, _it.next(t) tootega
        for i in range(1, len(tasks) + 1):
            try:
                s = _it.next(900)
            except mp.TimeoutError:
                raise SystemExit("worker se 900s me agla result nahi aaya -- run roka gaya (pool timeout, 21 Dec 2026); purani output file par bharosa mat karo, dobara chalao")
            samples.append(s)
            if i % 16 == 0:
                print(f"{i}/{len(tasks)} samples "
                      f"({time.time()-t_start:.0f}s)", flush=True)
    rows = {}
    for temp in TEMPERATURES:
        sub = [s for s in samples if s["temperature"] == temp]
        ok = sum(s["real_word_ok_incl_prompt"] for s in sub)
        n = sum(s["real_word_n_incl_prompt"] for s in sub)
        okg = sum(s["real_word_ok_generated_only"] for s in sub)
        ng = sum(s["real_word_n_generated_only"] for s in sub)
        segs = []
        for i in range(4):
            sok = sum(s["segments"][i]["ok"] for s in sub)
            sn = sum(s["segments"][i]["n"] for s in sub)
            segs.append(score_block(sok, sn))
        gen_words = []
        for s in sub:
            gen_words += re.findall(r"[A-Za-z]+",
                                    s["text"][len(s["prompt"]):].lower())
        rows[str(temp)] = {
            "temperature": temp,
            "real_word_primary": score_block(ok, n),
            "real_word_generated_only": score_block(okg, ng),
            "segments_50char_generated": segs,
            "unique_word_ratio_generated":
                len(set(gen_words)) / len(gen_words) if gen_words else 0.0,
            "most_common_words": Counter(gen_words).most_common(10),
            "samples": sub,
        }
        r = rows[str(temp)]
        print(f"T={temp} 200chars: {r['real_word_primary']['percent']:.2f}% "
              f"({ok}/{n}), segments "
              f"{[round(s['percent'],1) for s in segs]}, unique "
              f"{r['unique_word_ratio_generated']:.3f}", flush=True)
    d = diff_stats(rows["0.6"]["real_word_primary"],
                   rows["0.8"]["real_word_primary"])
    res = {"date": "2026-12-21",
           "model": "data/gpt_model_longrun_best.json (shipped)",
           "design": {"temperatures": TEMPERATURES, "prompts": PROMPTS,
                      "seeds_per_prompt": SEEDS, "top_k": 40,
                      "context": 32, "n_new_chars": N_NEW,
                      "note": "200 chars = demo default length"},
           "rows": rows, "diff_T0.6_minus_T0.8_primary": d,
           "wall_seconds": round(time.time() - t_start, 1),
           "note": "Real-word is word-shape, not readability. "
                   "Demo not edited."}
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    lines = ["# GPT demo-length (200-char) generation — 2026-12-21", "",
             "Shipped longrun-best, top-k 40, context 32, 32 "
             "samples/temperature.", "",
             "| T | real-word primary | generated-only | segments "
             "50-char % | unique ratio |", "|---|---|---|---|---|"]
    for temp in TEMPERATURES:
        r = rows[str(temp)]
        p, g = r["real_word_primary"], r["real_word_generated_only"]
        lines.append(
            f"| {temp} | {p['percent']:.2f}% ({p['ok']}/{p['n']}) | "
            f"{g['percent']:.2f}% ({g['ok']}/{g['n']}) | "
            f"{[round(s['percent'],1) for s in r['segments_50char_generated']]} | "
            f"{r['unique_word_ratio_generated']:.3f} |")
    lines += ["", f"Diff T0.6-T0.8 primary: {d['diff_pp']:+.2f}pp "
              f"(SE {d['se_pp']:.2f}). Samples in JSON; text still "
              "garbled.", ""]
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
