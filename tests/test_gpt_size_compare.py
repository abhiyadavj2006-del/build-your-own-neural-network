"""Tests for the cosine LR schedule in benchmarks/gpt_size_compare.py.

Pure-function checks only -- no training, runs in milliseconds.
Run: python3 tests/run_tests.py
Or alone: python3 tests/test_gpt_size_compare.py
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from gpt_size_compare import LR0, LR_MIN, cosine_lr


class TestCosineLr(unittest.TestCase):
    def test_starts_at_lr0(self):
        self.assertEqual(cosine_lr(0, 500), LR0)

    def test_ends_at_lr_min(self):
        self.assertEqual(cosine_lr(500, 500), LR_MIN)

    def test_midpoint_is_halfway(self):
        mid = cosine_lr(250, 500)
        self.assertAlmostEqual(mid, (LR0 + LR_MIN) / 2, places=12)

    def test_monotonic_decreasing(self):
        lrs = [cosine_lr(s, 500) for s in range(0, 501, 25)]
        for a, b in zip(lrs, lrs[1:]):
            self.assertGreater(a, b)

    def test_clamps_beyond_total(self):
        self.assertEqual(cosine_lr(600, 500), LR_MIN)
        self.assertEqual(cosine_lr(-5, 500), LR0)

    def test_matches_closed_form(self):
        for s in (0, 37, 125, 499, 500):
            expected = LR_MIN + 0.5 * (LR0 - LR_MIN) * (
                1.0 + math.cos(math.pi * s / 500))
            self.assertAlmostEqual(cosine_lr(s, 500), expected, places=15)


if __name__ == "__main__":
    unittest.main()
