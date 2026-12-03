#!/usr/bin/env python3
"""Mouse-style synthetic digit test set + scorer for the digit demo.

Why this exists (diagnosis, 2026-12-03)
----------------------------------------
The real-browser re-test after the 7-fix found NEW defects: a cleanly
drawn "4" was read as "5" (76.4%) and a cleanly drawn "8" as "5" (97.5%).
The existing node check (tools/verify_all_digits.js, 109/113) did NOT
catch this, because its stroke digits use a 3 px pen and shapes that
happen to sit near MNIST prototypes. Real mouse drawings differ:

  * pen is ~2 px wide in the 28-grid (20 px line on a 280 px canvas),
    i.e. THINNER than the 3 px strokes in verify_all_digits.js;
  * a hand-drawn open 4 has its diagonal running DOWN-LEFT from the
    top (not bottom-left up-right like the JS variant), and a hand-drawn
    8 is two stacked loops with a pinched middle, or a single-stroke
    figure-8 -- both look less like MNIST 8s than the JS variant;
  * the model has a broad bias toward 5 on thin stroke digits (the JS
    check already showed stroke-6 -> 5 at 94.8% and a stroke-1 -> 5).

Reproduced here (current weights, 30/digit, seed 20261203):
  6: 16.7% (25/30 -> 5), 3: 63.3% (11/30 -> 5), hand-4 weak (51.5%
  in the JS probe at pen width 2), small-top 8 -> 5 (66% in the JS
  probe). The 4/8 browser failures are the same bias on the specific
  proportions that tester drew; the fix is to train on these shapes.

This module draws every digit 0-9 honestly from stroke primitives
(tools/synth_digits.py: lines / ellipse arcs, thin pens, jittered
position / size / slant / rotation), runs them through the SAME canvas
pipeline the browser uses (bbox fit into a 20x20 box, 2x2 mean-pool
to 14x14), and scores the shipped weights (demo/digit_weights.js) on
them -- in Python, and (optionally) through the real JS pipeline via
tools/eval_mouse_style.js.

The same generators are reused as TRAINING data by
tools/export_digit_model_aug.py, so the fix is trained on exactly the
shapes this test measures.

Pure Python standard library only. Run:
    python3 tools/mouse_style_test.py [--weights demo/digit_weights.js]
        [--per-digit N] [--seed S] [--ascii]
It also writes tools/mouse_style_vectors.json (28x28 uint8 + labels)
so the set is reproducible and the test suite can load it.
"""

import argparse
import json
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from export_digit_model import downscale_14x14, MLP  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from synth_digits import ascii_art, synthetic_digit  # noqa: E402

WEIGHTS_JS = os.path.join(ROOT, "demo", "digit_weights.js")
OUT_JSON = os.path.join(HERE, "mouse_style_vectors.json")


# ------------------------------------------------------------ weight loading
def load_weights_js(path=WEIGHTS_JS):
    code = ("const w = require(process.argv[1]);"
            "console.log(JSON.stringify(w.DIGIT_WEIGHTS));")
    out = subprocess.run(["node", "-e", code, os.path.abspath(path)],
                         capture_output=True, text=True, check=True)
    w = json.loads(out.stdout)
    m = MLP.__new__(MLP)
    m.W1, m.b1, m.W2, m.b2 = w["W1"], w["b1"], w["W2"], w["b2"]
    return m


# ------------------------------------------------------------ scoring
def score(model, samples):
    """samples: list of (label, img28 uint8 list). Returns per-digit stats.

    Runs each drawing through the deterministic canvas transform
    (bbox fit, no jitter) + 2x2 downscale, exactly like the browser.
    """
    rng = random.Random(0)
    per = {d: {"correct": 0, "total": 0, "as": {}} for d in range(10)}
    for label, img in samples:
        x = downscale_14x14(_to_uint8(canvas_transform(img, rng, jitter=False)))
        pred, probs = model.predict(x)
        p = per[label]
        p["total"] += 1
        p["as"][pred] = p["as"].get(pred, 0) + 1
        if pred == label:
            p["correct"] += 1
    total = sum(p["total"] for p in per.values())
    correct = sum(p["correct"] for p in per.values())
    return per, correct, total


def generate(per_digit=30, seed=20261203):
    """Deterministic mouse-style set: per_digit samples of each digit."""
    rng = random.Random(seed)
    samples = []  # (label, img28 uint8, style)
    for d in range(10):
        for _ in range(per_digit):
            g = synthetic_digit(d, rng)
            samples.append((d, _to_uint8(g), "mixed"))
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=WEIGHTS_JS)
    ap.add_argument("--per-digit", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--ascii", action="store_true",
                    help="print one sample of each digit as ASCII art")
    args = ap.parse_args()

    print(f"Generating mouse-style set: {args.per_digit}/digit, "
          f"seed {args.seed} ...", flush=True)
    samples = generate(args.per_digit, args.seed)
    if args.ascii:
        rng = random.Random(7)
        for d in range(10):
            print(f"\n--- digit {d} ---")
            print(ascii_art(synthetic_digit(d, rng)))
    with open(OUT_JSON, "w") as f:
        json.dump({"vectors": [
            {"label": d, "style": s, "pixels28": img}
            for d, img, s in samples]}, f)
    print(f"Saved {len(samples)} vectors to {OUT_JSON}")

    model = load_weights_js(args.weights)
    per, correct, total = score(model, [(d, img) for d, img, _ in samples])
    print("\nMouse-style results (current weights), per digit:")
    for d in range(10):
        p = per[d]
        conf = sorted(p["as"].items(), key=lambda kv: -kv[1])
        print(f"  {d}: {p['correct']}/{p['total']} "
              f"({p['correct'] / p['total'] * 100:.1f}%)  "
              f"predicted as: {dict(conf)}")
    print(f"TOTAL: {correct}/{total} = {correct / total * 100:.1f}%")
    worst = [d for d in range(10) if per[d]["correct"] / per[d]["total"] < 0.8]
    if worst:
        print(f"WEAK DIGITS (<80%): {worst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
