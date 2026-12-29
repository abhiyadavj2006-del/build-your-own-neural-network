"""Tests for the GAN browser demo (demo/gan.html + demo/gan.js).

The demo ships the GAN soup weights in the repo
(demo/gan_soup_weights.js: 0.5 * v6 + 0.5 * ep17, exported by
tools/export_gan_soup_weights.py; demo/gan_v6_weights.js remains
as the v6 record/fallback), so these tests check: the page exists
and loads the soup weights, states the honest numbers (readable
but noisy digits, soup 97.5%/96.5% independent vs v6 97.0%/96.2%,
small margins, collapsed discriminator), the JS parses, the
shipped soup JS weights load and generate, and the JS forward
pass reproduces the Python soup model exactly on fixed noise +
target digits (via tools/gan_demo_check.js under Node).

Skip: without Node the JS test class skips; when the local-only
data/gan_soup_alpha05_model.json is absent, the JS-vs-Python
parity test skips too (the shipped demo/gan_soup_weights.js is
its rounded export).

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
RAW_JSON = os.path.join(ROOT, "data", "gan_soup_alpha05_model.json")


class TestGanDemoPage(unittest.TestCase):
    def test_page_exists_and_loads_soup_weights(self):
        path = os.path.join(ROOT, "demo", "gan.html")
        self.assertTrue(os.path.exists(path), "demo/gan.html missing")
        with open(path, encoding="utf-8") as f:
            html = f.read()
        self.assertIn("gan_soup_weights.js", html)
        self.assertIn("gan.js", html)
        self.assertTrue(
            os.path.exists(os.path.join(ROOT, "demo",
                                        "gan_soup_weights.js")),
            "demo/gan_soup_weights.js missing")
        # v6 weights stay in the repo as record/fallback.
        self.assertTrue(
            os.path.exists(os.path.join(ROOT, "demo",
                                        "gan_v6_weights.js")),
            "demo/gan_v6_weights.js missing")

    def test_page_states_the_honest_numbers(self):
        """The demo must not over-claim clean digits."""
        with open(os.path.join(ROOT, "demo", "gan.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("readable digits, but thicker and noisier "
                      "than real", html)
        self.assertIn("not clean MNIST", html)
        self.assertIn("97.5%", html)
        self.assertIn("96.5%", html)
        self.assertIn("97.0%", html)
        self.assertIn("96.2%", html)
        self.assertIn("collapsed", html)
        self.assertIn("feature matching", html)

    def test_page_linked_from_index(self):
        with open(os.path.join(ROOT, "demo", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("gan.html", html)


@unittest.skipIf(NODE is None, "node not installed")
class TestGanDemoJs(unittest.TestCase):
    def test_js_parses(self):
        for name in ("demo/gan.js", "demo/gan_soup_weights.js",
                     "demo/gan_v6_weights.js",
                     "tools/gan_demo_check.js"):
            out = subprocess.run(
                [NODE, "--check", os.path.join(ROOT, name)],
                capture_output=True, text=True, encoding="utf-8", timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)

    def test_shipped_soup_js_weights_generate(self):
        """The actual shipped demo/gan_soup_weights.js loads in
        demo/gan.js and generates a finite 784-pixel sample."""
        script = (
            "const {GAN_SOUP_WEIGHTS}=require(process.argv[1]);"
            "const GANJS=require(process.argv[2]);"
            "const m=GANJS.loadWeights(GAN_SOUP_WEIGHTS);"
            "const img=GANJS.generate(m,GANJS.sampleNoise(100),7);"
            "if(img.length!==784||!img.every(Number.isFinite))"
            "process.exit(1);"
            "console.log(JSON.stringify({params:m.params,"
            "d:GANJS.discriminate(m,img)}));")
        out = subprocess.run(
            [NODE, "-e", script,
             os.path.join(ROOT, "demo", "gan_soup_weights.js"),
             os.path.join(ROOT, "demo", "gan.js")],
            capture_output=True, text=True, encoding="utf-8",
            timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertEqual(got["params"], 186274)
        self.assertTrue(0.0 <= got["d"] <= 1.0)

    @unittest.skipUnless(
        os.path.exists(RAW_JSON),
        "data/gan_soup_alpha05_model.json (raw full-precision "
        "soup weights) is local-only, not in the repo (the shipped "
        "demo/gan_soup_weights.js is its rounded export) -- absent "
        "in a fresh clone")
    def test_js_matches_python_on_fixed_noise(self):
        """Same noise + digit -> same pixels and D scores, JS vs Python."""
        gan = GANv6.load_weights(
            os.path.join(ROOT, "data", "gan_soup_alpha05_model.json"))
        rng = random.Random(123)
        cases = [{"z": [rng.gauss(0.0, 1.0) for _ in range(100)],
                  "digit": d} for d in (0, 1, 5, 9, 3)]
        with tempfile.TemporaryDirectory() as tmp:
            cases_path = os.path.join(tmp, "cases.json")
            with open(cases_path, "w", encoding="utf-8") as f:
                json.dump({"cases": cases}, f)
            out = subprocess.run(
                [NODE, os.path.join(ROOT, "tools", "gan_demo_check.js"),
                 os.path.join(ROOT, "data", "gan_soup_alpha05_model.json"),
                 cases_path],
                capture_output=True, text=True, encoding="utf-8", timeout=300)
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
