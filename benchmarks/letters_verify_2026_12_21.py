#!/usr/bin/env python3
"""letters_verify_2026_12_21.py -- re-verify load("letters") numbers.

Round-2 use-ready check (21 Dec 2026): nn.py's docstring said letters
88.45%, the registry said 87.79%. Source of both: 87.79% raw /
87.40% canvas was the 3-epoch model; 88.45% raw / 88.11% canvas is
the shipped 5-epoch main model (benchmarks/emnist_letter_results.json,
data/emnist_letter_model.json metadata); 88.41% / 88.39% is the
browser demo's pair-specialist + GQ-bias wrapper, which the Python
load("letters") does NOT include.

This script measures the actual public path -- nn.load("letters")
-- on the FULL EMNIST Letters test set (20,800 images, canonical
order, data/emnist/ -- gitignored dataset, weights are in-repo):
  raw    = upright 28x28 -> CNN._prepare downscale (what a user
           feeding raw EMNIST rows to predict() gets)
  canvas = deterministic canvas_transform(jitter=False, seed 0)
           first, same definition as tools/verify_letter_model.py
Writes benchmarks/letters_verify_2026-12-21.json. Stdlib only.
"""
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from nn import load  # noqa: E402
from wordrec import load_emnist_test  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def evaluate(model, images, labels, tag):
    t0 = time.time()
    correct = 0
    per_class = [[0, 0] for _ in range(26)]  # [correct, total]
    chunk = 800
    for i in range(0, len(images), chunk):
        preds = model.predict(images[i:i + chunk])
        for p, t in zip(preds, labels[i:i + chunk]):
            per_class[t][1] += 1
            if p == t:
                correct += 1
                per_class[t][0] += 1
        print(f"  {tag}: {min(i + chunk, len(images))}/{len(images)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return {
        "correct": correct,
        "total": len(labels),
        "accuracy": correct / len(labels),
        "per_class_accuracy": {
            LETTERS[i]: (c / n if n else None)
            for i, (c, n) in enumerate(per_class)},
        "seconds": round(time.time() - t0, 1),
    }


def main():
    if sys.argv[1:] not in ([], ["-h"], ["--help"]):
        print("Usage: python3 benchmarks/letters_verify_2026_12_21.py [--help]", file=sys.stderr)
        sys.exit(2)
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    weights = os.path.join(ROOT, "data", "emnist_letter_model.json")
    with open(weights, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    x_test, y_test = load_emnist_test()
    assert len(x_test) == 20800 and len(y_test) == 20800
    model = load("letters")
    print(f"load('letters') -> {type(model).__name__}, "
          f"classes={''.join(model.class_names)}, weights md5={md5}")

    raw = evaluate(model, x_test, y_test, "raw")
    print(f"RAW    {raw['accuracy'] * 100:.2f}% "
          f"({raw['correct']}/{raw['total']})")

    rng = random.Random(0)
    x_canvas = [list(_to_uint8(canvas_transform(im, rng, jitter=False)))
                for im in x_test]
    canvas = evaluate(model, x_canvas, y_test, "canvas")
    print(f"CANVAS {canvas['accuracy'] * 100:.2f}% "
          f"({canvas['correct']}/{canvas['total']})")
    for ch in "GLQI":
        print(f"  {ch}: raw {raw['per_class_accuracy'][ch] * 100:.1f}% "
              f"canvas {canvas['per_class_accuracy'][ch] * 100:.1f}%")

    out = {
        "date": "2026-12-21",
        "path": "nn.load('letters') -> CNN.predict (main model only, "
                "no pair-specialist/GQ wrapper)",
        "dataset": "EMNIST Letters test, full 20,800, canonical order "
                   "(data/emnist/, gitignored; weights in-repo)",
        "weights_file": "data/emnist_letter_model.json",
        "weights_md5": md5,
        "raw": raw,
        "canvas": canvas,
        "recorded_main_model": {"raw_correct": 18398,
                                "canvas_correct": 18327,
                                "total": 20800},
        "demo_wrapper_not_in_python": {
            "raw": "88.41% (18,390/20,800)",
            "canvas": "88.39% (18,386/20,800), G 71.4%, Q 74.0%",
            "source": "benchmarks/gq_ship_results.json"},
        "stale_3epoch": "87.79% raw (18,260/20,800) / 87.40% canvas "
                        "-- superseded by the 5-epoch model",
    }
    dest = os.path.join(HERE, "letters_verify_2026-12-21.json")
    with open(dest, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"wrote {dest}")
    ok = (raw["correct"] == 18398 and canvas["correct"] == 18327)
    print("MATCH recorded 18,398 raw / 18,327 canvas" if ok
          else "MISMATCH vs recorded -- investigate, do not ship "
               "the old numbers")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
