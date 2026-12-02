#!/usr/bin/env python3
"""Tests for the augmented digit-demo pipeline (tools/export_digit_model_aug.py).

1. The Python canvas-equivalent transform matches the JavaScript one
   (tools/verify_all_digits.js exports bboxTransform28/downscale14):
   same 28x28 input -> same 14x14 output within tolerance, checked by
   running node from here on real MNIST test images.
2. The retrained model (demo/digit_weights.js) classifies held-out
   MNIST 7s at an acceptable rate through the canvas pipeline -- the
   exact failure the 2026-12-02 browser test found (7 read as 3).
3. The exported weights file is well-formed (196->48->10) and the
   JS/Python check vectors still agree (covered by node verify, but
   the shape + a spot forward pass are checked here too).

Pure standard library only. Run: python3 tests/test_digit_demo.py
(or: python3 -m pytest tests/test_digit_demo.py -v)
"""
import json
import math
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)

from export_digit_model import load_mnist, downscale_14x14, MLP  # noqa: E402
from export_digit_model_aug import canvas_transform, _to_uint8  # noqa: E402

MNIST_PATH = os.path.join(ROOT, "data", "mnist.npz")
WEIGHTS_JS = os.path.join(ROOT, "demo", "digit_weights.js")


def load_weights_js():
    """Load demo/digit_weights.js via node (it is a JS module, not JSON)."""
    code = (
        "const w = require(process.argv[1]);"
        "console.log(JSON.stringify(w.DIGIT_WEIGHTS));"
    )
    out = subprocess.run(
        ["node", "-e", code, WEIGHTS_JS],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


class TestPreprocessingMatchesJS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.x_test, cls.y_test = load_mnist(MNIST_PATH)
        cls.weights = load_weights_js()

    def _js_canvas_input(self, pixels28):
        """Run the JS bbox pipeline on one 28x28 image; return 196 floats."""
        code = (
            "const {canvasInput} = require(process.argv[1]);"
            "const px = JSON.parse(process.argv[2]);"
            "console.log(JSON.stringify(canvasInput(px, false)));"
        )
        out = subprocess.run(
            ["node", "-e", code,
             os.path.join(TOOLS, "verify_all_digits.js"),
             json.dumps(pixels28)],
            capture_output=True, text=True, check=True,
        )
        return json.loads(out.stdout)

    def test_python_canvas_transform_matches_js(self):
        # First test image of each class (10 images): Python deterministic
        # canvas transform + downscale vs the JS pipeline, same input.
        seen = set()
        checked = 0
        max_diff = 0.0
        for img, y in zip(self.x_test, self.y_test):
            if y in seen:
                continue
            seen.add(y)
            py = downscale_14x14(_to_uint8(canvas_transform(img, __import__("random").Random(0), jitter=False)))
            js = self._js_canvas_input(img)
            self.assertEqual(len(js), 196)
            diff = max(abs(a - b) for a, b in zip(py, js))
            max_diff = max(max_diff, diff)
            checked += 1
            if len(seen) == 10:
                break
        print(f"\n  JS-vs-Python canvas pipeline max |diff| over {checked} images: {max_diff:.4f}")
        # Bilinear resampling in the two languages agrees closely; the
        # only differences are float rounding and edge handling.
        self.assertLess(max_diff, 0.05,
                        "Python and JS canvas preprocessing disagree")

    def test_weights_shape_and_forward(self):
        w = self.weights
        self.assertEqual(len(w["W1"]), 48)
        self.assertEqual(len(w["W1"][0]), 196)
        self.assertEqual(len(w["W2"]), 10)
        self.assertEqual(len(w["W2"][0]), 48)
        m = MLP.__new__(MLP)
        m.W1, m.b1, m.W2, m.b2 = w["W1"], w["b1"], w["W2"], w["b2"]
        probs, _ = m.forward([0.0] * 196)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))


class TestRetrainedModelSevens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.x_test, cls.y_test = load_mnist(MNIST_PATH)
        w = load_weights_js()
        cls.model = MLP.__new__(MLP)
        cls.model.W1, cls.model.b1, cls.model.W2, cls.model.b2 = (
            w["W1"], w["b1"], w["W2"], w["b2"])
        import random as _r
        cls.rng = _r.Random(0)

    def _canvas_x(self, img):
        return downscale_14x14(
            _to_uint8(canvas_transform(img, self.rng, jitter=False)))

    def test_heldout_sevens_through_canvas_pipeline(self):
        # First 200 held-out test 7s, canvas-equivalent transform.
        # Old weights scored 11% here (55/100 7s read as 3); the
        # retrained model must do far better.
        sevens = [(im, y) for im, y in zip(self.x_test, self.y_test) if y == 7][:200]
        correct = 0
        as_three = 0
        for im, _ in sevens:
            pred, _ = self.model.predict(self._canvas_x(im))
            if pred == 7:
                correct += 1
            elif pred == 3:
                as_three += 1
        acc = correct / len(sevens)
        print(f"\n  held-out 7s via canvas pipeline: {correct}/{len(sevens)} "
              f"= {acc * 100:.1f}% (as 3: {as_three})")
        self.assertGreaterEqual(acc, 0.80,
                                "7 accuracy through canvas pipeline too low")
        self.assertLessEqual(as_three / len(sevens), 0.10,
                             "too many 7s still read as 3")

    def test_heldout_overall_through_canvas_pipeline(self):
        # First 100 of each class, canvas-equivalent transform.
        counts = {d: 0 for d in range(10)}
        per = {d: [0, 0] for d in range(10)}
        for im, y in zip(self.x_test, self.y_test):
            if counts[y] >= 100:
                continue
            counts[y] += 1
            pred, _ = self.model.predict(self._canvas_x(im))
            per[y][1] += 1
            if pred == y:
                per[y][0] += 1
            if all(c >= 100 for c in counts.values()):
                break
        total = sum(v[1] for v in per.values())
        correct = sum(v[0] for v in per.values())
        print(f"\n  held-out overall via canvas pipeline: {correct}/{total} "
              f"= {correct / total * 100:.1f}%  per-digit: " +
              " ".join(f"{d}:{per[d][0]}%" for d in range(10)))
        self.assertGreaterEqual(correct / total, 0.85)


if __name__ == "__main__":
    unittest.main(verbosity=2)
