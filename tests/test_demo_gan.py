"""Tests for the GAN browser demo (demo/gan.html + demo/gan.js).

The demo ships the GAN v6 FULL weights in the repo
(demo/gan_v6_weights.js, exported from
data/gan_v6_full_model.json by tools/export_gan_v6_weights.py),
so these tests check: the page exists and loads the v6 weights,
states the honest numbers (readable but noisy digits, 99.0% on
the training critic vs 96-97% independent, collapsed
discriminator), the JS parses, and the JS forward pass reproduces
the Python model exactly on fixed noise + target digits (via
tools/gan_demo_check.js under Node).

Run with:  python3 tests/run_tests.py
Or alone:  python3 tests/test_demo_gan.py
"""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from gan_v6 import GANv6  # noqa: E402

NODE = shutil.which("node")


class TestGanDemoPage(unittest.TestCase):
    def test_page_exists_and_loads_v6_weights(self):
        path = os.path.join(ROOT, "demo", "gan.html")
        self.assertTrue(os.path.exists(path), "demo/gan.html missing")
        with open(path) as f:
            html = f.read()
        self.assertIn("gan_v6_weights.js", html)
        self.assertIn("gan.js", html)
        self.assertTrue(
            os.path.exists(os.path.join(ROOT, "demo",
                                        "gan_v6_weights.js")),
            "demo/gan_v6_weights.js missing")

    def test_page_states_the_honest_numbers(self):
        """The demo must not over-claim clean digits."""
        with open(os.path.join(ROOT, "demo", "gan.html")) as f:
            html = f.read()
        self.assertIn("readable digits, but thicker and noisier "
                      "than real", html)
        self.assertIn("not clean MNIST", html)
        self.assertIn("99.0%", html)
        self.assertIn("97.0%", html)
        self.assertIn("96.2%", html)
        self.assertIn("collapsed", html)
        self.assertIn("feature matching", html)

    def test_page_linked_from_index(self):
        with open(os.path.join(ROOT, "demo", "index.html")) as f:
            html = f.read()
        self.assertIn("gan.html", html)


@unittest.skipIf(NODE is None, "node not installed")
class TestGanDemoJs(unittest.TestCase):
    def test_js_parses(self):
        for name in ("demo/gan.js", "demo/gan_v6_weights.js",
                     "tools/gan_demo_check.js"):
            out = subprocess.run(
                [NODE, "--check", os.path.join(ROOT, name)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)

    def test_js_matches_python_on_fixed_noise(self):
        """Same noise + digit -> same pixels and D scores, JS vs Python."""
        gan = GANv6.load_weights(
            os.path.join(ROOT, "data", "gan_v6_full_model.json"))
        rng = random.Random(123)
        cases = [{"z": [rng.gauss(0.0, 1.0) for _ in range(100)],
                  "digit": d} for d in (0, 1, 5, 9, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            cases_path = os.path.join(tmp, "cases.json")
            with open(cases_path, "w") as f:
                json.dump({"cases": cases}, f)
            out = subprocess.run(
                [NODE, os.path.join(ROOT, "tools", "gan_demo_check.js"),
                 os.path.join(ROOT, "data", "gan_v6_full_model.json"),
                 cases_path],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr)
            js = json.loads(out.stdout)
        self.assertEqual(js["params"], gan.num_parameters())
        for case in cases:
            img = gan.generate(case["z"], case["digit"])
            py_pixels = [max(0, min(255, round((v + 1) / 2 * 255)))
                         for v in img]
            py_d = gan.discriminator.forward(img, 1)[0]
            js_pixels = js["pixels"].pop(0)
            js_d = js["d_scores"].pop(0)
            self.assertEqual(js_pixels, py_pixels)
            self.assertAlmostEqual(js_d, py_d, places=9)


if __name__ == "__main__":
    unittest.main()
