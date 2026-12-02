#!/usr/bin/env python3
"""measure_digit_full.py -- measure the shipped digit-demo model on the
FULL MNIST test set (all 10,000 images), in the browser's JavaScript.

The Python side exports two vector files, then tools/eval_js_digits.js
scores the JS model (demo/digit_weights.js + demo/digit.js) on each:

  /tmp/digit_raw_10k.json    -- plain downscaled test images
                               (28x28 -> 2x2 mean-pool -> 14x14, /255)
  /tmp/digit_canvas_10k.json -- the same images through the deterministic
                               canvas transform (bbox fit into a 20x20
                               box centred in 28x28, bilinear resampling)
                               — exactly what demo/digit.js does to a
                               hand-drawn digit before inference.

Both use the FULL official test set in canonical order, so the numbers
are directly comparable with the Python benchmarks (which evaluate the
same 10,000 images). Nothing is sampled.

Usage:
    python3 tools/measure_digit_full.py
    node tools/eval_js_digits.js /tmp/digit_raw_10k.json
    node tools/eval_js_digits.js /tmp/digit_canvas_10k.json
"""

import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from export_digit_model import load_mnist, downscale_14x14  # noqa: E402
from export_digit_model_aug import canvas_transform  # noqa: E402

MNIST = "/home/hatch/workspace/neural-network/data/mnist.npz"


def main():
    x_train, y_train, x_test, y_test = load_mnist(MNIST)
    print(f"MNIST loaded: {len(x_train)} train, {len(x_test)} test images")
    assert len(x_test) == 10000
    assert y_test[:10] == [7, 2, 1, 0, 4, 1, 4, 9, 5, 9]

    print("Exporting raw vectors (plain downscale) ...")
    raw = {"vectors": []}
    for img, label in zip(x_test, y_test):
        raw["vectors"].append({
            "label": label,
            "input": [round(v, 6) for v in downscale_14x14(img)],
        })
    with open("/tmp/digit_raw_10k.json", "w") as f:
        json.dump(raw, f)
    print(f"  wrote /tmp/digit_raw_10k.json "
          f"({os.path.getsize('/tmp/digit_raw_10k.json'):,} bytes)")

    print("Exporting canvas-transformed vectors "
          "(bbox fit, deterministic, no jitter) ...")
    rng = random.Random(42)
    canvas = {"vectors": []}
    for img, label in zip(x_test, y_test):
        t = canvas_transform(img, rng, jitter=False)
        canvas["vectors"].append({
            "label": label,
            "input": [round(v, 6) for v in downscale_14x14(
                [max(0, min(255, int(round(v)))) for v in t])],
        })
    with open("/tmp/digit_canvas_10k.json", "w") as f:
        json.dump(canvas, f)
    print(f"  wrote /tmp/digit_canvas_10k.json "
          f"({os.path.getsize('/tmp/digit_canvas_10k.json'):,} bytes)")

    print("Done. Evaluate with:")
    print("  node tools/eval_js_digits.js /tmp/digit_raw_10k.json")
    print("  node tools/eval_js_digits.js /tmp/digit_canvas_10k.json")


if __name__ == "__main__":
    main()
