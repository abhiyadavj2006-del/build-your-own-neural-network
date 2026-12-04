#!/usr/bin/env python3
"""Regression tests for the benchmark save guard.

A --quick smoke run once overwrote the shipped full-run files
(data/mnist_model.json, data/cnn_model.json,
benchmarks/mnist_results.json, benchmarks/cnn_results.json) with
49%/51% smoke-run models -- the files had to be restored from
GitHub. The guard: only a run on the full dataset with default
epochs saves anything; --quick and subset runs print a note and
save nothing. These tests re-run the --quick smoke runs and assert
the shipped files are byte-identical afterwards.

The GAN and GPT scripts are checked statically instead: their
--quick runs are slow (GAN) or very slow (GPT, ~15 min), and the
GAN --quick regenerates examples/gan_samples.txt from fresh noise,
so running it in the suite would dirty a shipped file every time.
"""

import hashlib
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "benchmarks")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestQuickRunsDoNotOverwrite(unittest.TestCase):
    """--quick runs must leave every shipped model/results file untouched."""

    def _check(self, script, files):
        before = {f: _sha256(os.path.join(ROOT, f)) for f in files}
        r = subprocess.run(
            [sys.executable, os.path.join(BENCH, script), "--quick"],
            capture_output=True, text=True, timeout=280, cwd=ROOT)
        self.assertEqual(
            r.returncode, 0,
            f"{script} --quick failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        self.assertIn("NOT saved", r.stdout,
                      f"{script} --quick did not print the guard note")
        for f, digest in before.items():
            self.assertEqual(_sha256(os.path.join(ROOT, f)), digest,
                             f"{script} --quick overwrote shipped file {f}")

    def test_mnist_quick(self):
        self._check("run_mnist.py",
                    ["data/mnist_model.json", "benchmarks/mnist_results.json"])

    def test_cnn_quick(self):
        self._check("run_cnn.py",
                    ["data/cnn_model.json", "benchmarks/cnn_results.json"])

    def test_fashion_quick(self):
        self._check("run_fashion.py",
                    ["data/fashion_mlp_model.json",
                     "data/fashion_cnn_model.json",
                     "benchmarks/fashion_results.json"])

    def test_cifar10_quick(self):
        # The subset script saves results only (no weights file).
        self._check("run_cifar10.py", ["benchmarks/cifar10_results.json"])


class TestSmallRunOutputsAreSeparateFiles(unittest.TestCase):
    """Small-run scripts must default to output files of their own,
    never to the file holding the final/full-run record."""

    def test_gan_default_output_is_not_the_final_record(self):
        sys.path.insert(0, BENCH)
        import run_gan  # noqa: E402  (main-guarded; import is side-effect free)
        self.assertTrue(
            run_gan.RESULTS_JSON.endswith("gan_results_10ep.json"),
            "run_gan.py would overwrite the final 12-epoch record: "
            f"{run_gan.RESULTS_JSON}")

    def test_gpt_default_output_is_not_the_merged_record(self):
        with open(os.path.join(BENCH, "run_gpt.py")) as f:
            src = f.read()
        self.assertIn("gpt_results_30step.json", src,
                      "run_gpt.py does not write its 30-step results to "
                      "a separate file")
        self.assertNotIn(
            'results_path = os.path.join(HERE, "gpt_results.json")', src,
            "run_gpt.py would overwrite the merged 300-step record")


if __name__ == "__main__":
    unittest.main(verbosity=2)
