#!/usr/bin/env python3
"""Tests for the mouse-style digit set (tools/mouse_style_test.py).

The real-browser tests of 2026-12-02/03 found the digit demo misreads
thin hand-drawn digits: first 7 -> 3 (99.6%), then after the 7-fix,
4 -> 5 (76.4%) and 8 -> 5 (97.5%). The node check that missed it
(tools/verify_all_digits.js) only draws 3 px strokes near MNIST
prototypes. This test scores the shipped weights on the synthetic
mouse-style set (tools/mouse_style_vectors.json, 30/digit, thin
strokes, open/closed 4s, small-top 8s, loop+stem 6s) through the
same canvas pipeline the browser uses, and requires every digit to
be recognised most of the time -- with no digit collapsing into 5.

Pure standard library only. Run: python3 tests/test_mouse_style.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)

from export_digit_model import downscale_14x14, MLP  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from mouse_style_test import load_weights_js  # noqa: E402

VECTORS_JSON = os.path.join(TOOLS, "mouse_style_vectors.json")

# The bar the round-2 fix must clear: every digit recognised at least
# 70% of the time on mouse-style drawings, 85% overall, and no digit
# may have more than 30% of its samples collapse into 5 (the old
# catch-all failure: 6 was 16.7% with 25/30 read as 5).
MIN_PER_DIGIT = 0.70
MIN_OVERALL = 0.85
MAX_AS_FIVE = 0.30


class TestMouseStyleDigits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(VECTORS_JSON) as f:
            cls.vectors = json.load(f)["vectors"]
        assert len(cls.vectors) == 300, "mouse-style set should be 300 vectors"
        cls.model = load_weights_js()
        cls.rng = random.Random(0)
        cls.per = {d: {"correct": 0, "total": 0, "as5": 0}
                   for d in range(10)}
        for v in cls.vectors:
            x = downscale_14x14(_to_uint8(
                canvas_transform(v["pixels28"], cls.rng, jitter=False)))
            pred, _ = cls.model.predict(x)
            p = cls.per[v["label"]]
            p["total"] += 1
            if pred == v["label"]:
                p["correct"] += 1
            if pred == 5:
                p["as5"] += 1

    def test_every_digit_recognised(self):
        lines = []
        for d in range(10):
            p = self.per[d]
            acc = p["correct"] / p["total"]
            lines.append(f"{d}:{p['correct']}/{p['total']}")
            self.assertGreaterEqual(
                acc, MIN_PER_DIGIT,
                f"mouse-style digit {d} only {acc * 100:.1f}% -- "
                f"the hand-drawn {d} still fails")
        print("\n  mouse-style per-digit: " + " ".join(lines))

    def test_overall_accuracy(self):
        correct = sum(p["correct"] for p in self.per.values())
        total = sum(p["total"] for p in self.per.values())
        acc = correct / total
        print(f"\n  mouse-style overall: {correct}/{total} = {acc * 100:.1f}%")
        self.assertGreaterEqual(acc, MIN_OVERALL)

    def test_no_collapse_into_five(self):
        for d in range(10):
            if d == 5:
                continue
            p = self.per[d]
            frac5 = p["as5"] / p["total"]
            self.assertLessEqual(
                frac5, MAX_AS_FIVE,
                f"mouse-style digit {d}: {frac5 * 100:.0f}% read as 5 -- "
                f"the 5 catch-all bias is back")


if __name__ == "__main__":
    unittest.main(verbosity=2)
