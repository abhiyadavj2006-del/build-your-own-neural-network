#!/usr/bin/env python3
"""Tests for the one-command quickstart (quickstart.py).

Runs the real script in a subprocess from the repository root --
the way a fresh user runs it -- and checks it exits 0 and prints
all three parts (XOR 4/4, MNIST-quick, GPT sample). The quickstart
takes ~20-30 seconds (pure-Python CNN + tiny GPT), so the timeout
is generous.

Run: python3 tests/test_quickstart.py
(or: python3 tests/run_tests.py)
"""

import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


class TestQuickstart(unittest.TestCase):
    def test_quickstart_exits_zero(self):
        proc = subprocess.run(
            [sys.executable, "quickstart.py"],
            cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        out = proc.stdout
        self.assertIn("[1/3] XOR", out)
        self.assertIn("XOR accuracy: 100% (4/4)", out)
        self.assertIn("[2/3] MNIST-quick", out)
        self.assertIn("test  accuracy:", out)
        self.assertIn("[3/3] GPT sample", out)
        self.assertIn("generated:", out)
        self.assertIn("QUICKSTART DONE", out)

    def test_quickstart_example_wrapper(self):
        proc = subprocess.run(
            [sys.executable, "examples/quickstart_example.py"],
            cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("QUICKSTART DONE", proc.stdout)


if __name__ == "__main__":
    unittest.main()
