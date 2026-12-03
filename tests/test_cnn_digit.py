#!/usr/bin/env python3
"""Tests for the CNN digit demo (tools/export_cnn_digit_model.py).

The MLP demo (demo/digit.js, 196->48->10) was fragile on real
hand-drawn digits: two augmented retrains still failed the live
browser test, the last one 0/6 (4->3, 8->5, 6->0, 3->0, 7->3), even
though the round-2 synthetic mouse-style test scored 99.0% -- that
test was circular (same stroke generator for training and testing).
The demo now runs a small CNN (demo/cnn_digit.js), whose convolution
+ pooling give real translation invariance.

This file checks, against the shipped CNN weights
(demo/cnn_digit_weights.js, trained by tools/export_cnn_digit_model.py):
1. The JS forward pass agrees with the Python model on check vectors.
2. The weights file is well-formed (Conv2D 8x3x3 + Dense 64 + Dense 10).
3. Mouse-style digits (tools/mouse_style_vectors.json, 300) and the
   HELD-OUT mouse-style set (tools/mouse_style_heldout_vectors.json,
   500, different seed, never trained on) score well through the
   canvas pipeline -- with no digit collapsing into 5.
4. A canvas-transformed MNIST subset scores well (the full 10,000
   image numbers are measured by tools/eval_cnn_digits.js, not here,
   because the suite must stay fast).

Thresholds are set BELOW the measured numbers (measured 2026-12-03:
full-10k raw 96.87% / canvas 97.02%, mouse-style 99.3%, held-out
99.2%, worst per-digit on the held-out set 94.0%), so a failure here
means a real regression, not a tight threshold.

Pure standard library only. Run: python3 tests/test_cnn_digit.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import random
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
BENCH = os.path.join(ROOT, "benchmarks")
sys.path.insert(0, TOOLS)
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.join(ROOT, "src"))

from export_digit_model import load_mnist  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from run_cnn import TinyCNN, downscale_14x14_3d  # noqa: E402

MNIST_PATH = os.path.join(ROOT, "data", "mnist.npz")
MODEL_JSON = os.path.join(ROOT, "data", "cnn_digit_model.json")
WEIGHTS_JS = os.path.join(ROOT, "demo", "cnn_digit_weights.js")
CNN_JS = os.path.join(ROOT, "demo", "cnn_digit.js")
MOUSE_JSON = os.path.join(TOOLS, "mouse_style_vectors.json")
HELDOUT_JSON = os.path.join(TOOLS, "mouse_style_heldout_vectors.json")
CHECK_JSON = os.path.join(TOOLS, "cnn_digit_check_vectors.json")

# Thresholds, all below the measured numbers (see module docstring).
MIN_MOUSE_PER_DIGIT = 0.85    # measured worst: 93.3% (mouse), 94.0% (held-out)
MIN_MOUSE_OVERALL = 0.95      # measured: 99.3% / 99.2%
MAX_AS_FIVE = 0.30            # the MLP's failure mode: digits collapsing into 5
MIN_CANVAS_SUBSET = 0.90      # measured full-10k canvas: 97.02%


def load_cnn_model():
    """Load data/cnn_digit_model.json into a TinyCNN."""
    with open(MODEL_JSON) as f:
        m = json.load(f)
    net = TinyCNN()
    net.conv.W = m["layers"]["conv"]["W"]
    net.conv.b = m["layers"]["conv"]["b"]
    net.dense1.W = m["layers"]["dense1"]["W"]
    net.dense1.b = m["layers"]["dense1"]["b"]
    net.dense2.W = m["layers"]["dense2"]["W"]
    net.dense2.b = m["layers"]["dense2"]["b"]
    return net, m


class TestCNNWeightsAndPort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.model = load_cnn_model()

    def test_weights_shape(self):
        w = self.model["layers"]
        self.assertEqual(len(w["conv"]["W"]), 8)
        self.assertEqual(len(w["conv"]["W"][0]), 1)
        self.assertEqual(len(w["conv"]["W"][0][0]), 3)
        self.assertEqual(len(w["conv"]["W"][0][0][0]), 3)
        self.assertEqual(len(w["conv"]["b"]), 8)
        self.assertEqual(len(w["dense1"]["W"]), 64)
        self.assertEqual(len(w["dense1"]["W"][0]), 288)
        self.assertEqual(len(w["dense2"]["W"]), 10)
        self.assertEqual(len(w["dense2"]["W"][0]), 64)
        total = (8 * 9 + 8) + (64 * 288 + 64) + (10 * 64 + 10)
        self.assertEqual(total, 19226)
        print(f"\n  CNN digit weights: 19,226 params, "
              f"file {os.path.getsize(WEIGHTS_JS):,} bytes")

    def test_js_forward_matches_python(self):
        # Check vectors carry the Python probabilities; the JS port
        # must agree to float-rounding precision.
        with open(CHECK_JSON) as f:
            check = json.load(f)["vectors"]
        code = (
            "const {cnnDigitForward} = require(process.argv[1]);"
            "const w = require(process.argv[2]);"
            "const v = JSON.parse(process.argv[3]);"
            "console.log(JSON.stringify(cnnDigitForward(v.input, w.CNN_DIGIT_WEIGHTS)));"
        )
        max_diff = 0.0
        worst = None
        for v in check:
            out = subprocess.run(
                ["node", "-e", code, CNN_JS, WEIGHTS_JS,
                 json.dumps({"input": v["input"]})],
                capture_output=True, text=True, check=True)
            js_probs = json.loads(out.stdout)
            diff = max(abs(a - b) for a, b in
                       zip(js_probs, v["python_probs"]))
            if diff > max_diff:
                max_diff, worst = diff, v["label"]
            js_pred = max(range(10), key=lambda j: js_probs[j])
            self.assertEqual(js_pred, v["python_pred"],
                             "JS and Python disagree on a check vector")
        print(f"\n  JS-vs-Python CNN forward max |diff| over "
              f"{len(check)} vectors: {max_diff:.2e} (worst label {worst})")
        self.assertLess(max_diff, 1e-5,
                        "JS CNN forward does not match Python")


def _score_cnn(net, samples, rng):
    """samples: list of (label, img28 uint8). Score through the
    deterministic canvas transform, exactly like the browser."""
    per = {d: {"correct": 0, "total": 0, "as5": 0} for d in range(10)}
    for label, img in samples:
        x = downscale_14x14_3d(_to_uint8(
            canvas_transform(img, rng, jitter=False)))
        pred = net.predict(x)
        p = per[label]
        p["total"] += 1
        if pred == label:
            p["correct"] += 1
        if pred == 5:
            p["as5"] += 1
    return per


class TestCNNMouseStyle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, _ = load_cnn_model()
        cls.rng = random.Random(0)
        with open(MOUSE_JSON) as f:
            cls.mouse = json.load(f)["vectors"]
        with open(HELDOUT_JSON) as f:
            cls.heldout = json.load(f)["vectors"]
        cls.per_mouse = _score_cnn(
            cls.net, [(v["label"], v["pixels28"]) for v in cls.mouse],
            cls.rng)
        cls.per_held = _score_cnn(
            cls.net, [(v["label"], v["pixels28"]) for v in cls.heldout],
            cls.rng)

    def _check_set(self, per, name):
        lines = []
        correct = total = 0
        for d in range(10):
            p = per[d]
            acc = p["correct"] / p["total"]
            lines.append(f"{d}:{p['correct']}/{p['total']}")
            correct += p["correct"]
            total += p["total"]
            self.assertGreaterEqual(
                acc, MIN_MOUSE_PER_DIGIT,
                f"{name}: mouse-style digit {d} only {acc * 100:.1f}%")
            if d != 5:
                self.assertLessEqual(
                    p["as5"] / p["total"], MAX_AS_FIVE,
                    f"{name}: digit {d} collapses into 5 "
                    f"({p['as5'] / p['total'] * 100:.0f}%) -- the MLP's "
                    f"failure mode is back")
        acc = correct / total
        print(f"\n  {name}: {correct}/{total} = {acc * 100:.1f}%  " +
              " ".join(lines))
        self.assertGreaterEqual(acc, MIN_MOUSE_OVERALL,
                                f"{name}: overall too low")

    def test_mouse_style_set(self):
        self._check_set(self.per_mouse, "mouse-style 300")

    def test_heldout_mouse_style_set(self):
        self._check_set(self.per_held, "held-out mouse-style 500")


class TestCNNCanvasSubset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, _ = load_cnn_model()
        _, _, cls.x_test, cls.y_test = load_mnist(MNIST_PATH)
        cls.rng = random.Random(0)

    def test_canvas_subset_accuracy(self):
        # First 100 of each class through the canvas pipeline.
        counts = {d: 0 for d in range(10)}
        per = {d: [0, 0] for d in range(10)}
        for im, y in zip(self.x_test, self.y_test):
            if counts[y] >= 100:
                continue
            counts[y] += 1
            x = downscale_14x14_3d(_to_uint8(
                canvas_transform(im, self.rng, jitter=False)))
            pred = self.net.predict(x)
            per[y][1] += 1
            if pred == y:
                per[y][0] += 1
            if all(c >= 100 for c in counts.values()):
                break
        total = sum(v[1] for v in per.values())
        correct = sum(v[0] for v in per.values())
        print(f"\n  canvas subset: {correct}/{total} = "
              f"{correct / total * 100:.1f}%  per-digit: " +
              " ".join(f"{d}:{per[d][0]}%" for d in range(10)))
        self.assertGreaterEqual(correct / total, MIN_CANVAS_SUBSET)


if __name__ == "__main__":
    unittest.main(verbosity=2)
