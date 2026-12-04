"""Tests for the GAN browser demo (demo/gan.html + demo/gan.js).

The demo fetches the trained weights from Hugging Face at runtime, so
these tests check what can be checked offline: the page exists and
points at the right weights URL, states the honest mode-collapse
caveat, the JS parses, and the JS forward pass reproduces the Python
model exactly on fixed noise (via tools/gan_demo_check.js under Node).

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

from gan import GAN  # noqa: E402

HF_WEIGHTS_URL = ("https://huggingface.co/Abhi-yadav1/gan-mnist"
                  "/resolve/main/gan_model.json")

NODE = shutil.which("node")


class TestGanDemoPage(unittest.TestCase):
    def test_page_exists_and_points_at_hugging_face(self):
        path = os.path.join(ROOT, "demo", "gan.html")
        self.assertTrue(os.path.exists(path), "demo/gan.html missing")
        with open(path) as f:
            html = f.read()
        self.assertIn(HF_WEIGHTS_URL, html)
        self.assertIn("gan.js", html)

    def test_page_states_the_honest_caveat(self):
        """The demo must never present noise as digits."""
        with open(os.path.join(ROOT, "demo", "gan.html")) as f:
            html = f.read()
        self.assertIn("mode-collapsed", html)
        self.assertIn("not recognisable digits", html)
        self.assertIn("fool", html)

    def test_page_linked_from_index(self):
        with open(os.path.join(ROOT, "demo", "index.html")) as f:
            html = f.read()
        self.assertIn("gan.html", html)


@unittest.skipIf(NODE is None, "node not installed")
class TestGanDemoJs(unittest.TestCase):
    def test_js_parses(self):
        for name in ("demo/gan.js", "tools/gan_demo_check.js"):
            out = subprocess.run(
                [NODE, "--check", os.path.join(ROOT, name)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)

    def test_js_matches_python_on_fixed_noise(self):
        """Same noise -> same pixels and D scores, JS vs Python."""
        gan = GAN.load_weights(os.path.join(ROOT, "data", "gan_model.json"))
        rng = random.Random(123)
        noise = [[rng.gauss(0.0, 1.0) for _ in range(100)]
                 for _ in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            noise_path = os.path.join(tmp, "noise.json")
            with open(noise_path, "w") as f:
                json.dump({"noise": noise}, f)
            out = subprocess.run(
                [NODE, os.path.join(ROOT, "tools", "gan_demo_check.js"),
                 os.path.join(ROOT, "data", "gan_model.json"), noise_path],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr)
            js = json.loads(out.stdout)
        self.assertEqual(js["params"], gan.num_parameters())
        for z in noise:
            img = gan.generate(z)
            py_pixels = [max(0, min(255, round((v + 1) / 2 * 255)))
                         for v in img]
            py_d = gan.discriminate(img)
            js_pixels = js["pixels"].pop(0)
            js_d = js["d_scores"].pop(0)
            self.assertEqual(js_pixels, py_pixels)
            self.assertAlmostEqual(js_d, py_d, places=9)


if __name__ == "__main__":
    unittest.main()
