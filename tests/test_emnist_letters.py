#!/usr/bin/env python3
"""Tests for the EMNIST Letters CNN demo (benchmarks/run_emnist_letters.py).

Track 4 (2026-12-04): letters alongside digits. Same tiny CNN as the
digit demo (14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2) ->
flatten (288) -> Dense(64, ReLU) -> Dense(26, softmax)), trained on
the FULL EMNIST Letters dataset (124,800 train / 20,800 test, A-Z).

This file checks, against the shipped letter weights
(demo/letter_weights.js, trained by benchmarks/run_emnist_letters.py):
1. The letter model file loads with the right shapes (26 outputs,
   20,266 parameters) and sane metadata.
2. The JS forward pass agrees with the Python model on check vectors.
3. A canvas-transformed EMNIST test subset scores well -- the same
   pipeline the browser demo uses.
4. The Digit/Letter toggle is present in demo/index.html and wired in
   demo/digit.js, and the letter scripts are referenced.
5. The per-epoch checkpoint round-trips exactly (weights + Adam
   moments + rng state), so a resume after a VM restart continues the
   same trajectory.

Thresholds are set BELOW the measured numbers (measured by
benchmarks/run_emnist_letters.py on the full 20,800-image test set;
see benchmarks/emnist_letter_results.json), so a failure here means a
real regression, not a tight threshold.

Pure standard library only. Run: python3 tests/test_emnist_letters.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
BENCH = os.path.join(ROOT, "benchmarks")
sys.path.insert(0, TOOLS)
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.join(ROOT, "src"))

from run_emnist_letters import (  # noqa: E402
    LetterCNN, load_emnist, save_checkpoint, load_checkpoint,
    N_CLASSES, LETTERS)
from run_cnn import downscale_14x14_3d  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402
from optimizers import Adam  # noqa: E402

MODEL_JSON = os.path.join(ROOT, "data", "emnist_letter_model.json")
RESULTS_JSON = os.path.join(BENCH, "emnist_letter_results.json")
WEIGHTS_JS = os.path.join(ROOT, "demo", "letter_weights.js")
LETTER_JS = os.path.join(ROOT, "demo", "cnn_letter.js")
CHECK_JSON = os.path.join(TOOLS, "emnist_letter_check_vectors.json")
INDEX_HTML = os.path.join(ROOT, "demo", "index.html")
DIGIT_JS = os.path.join(ROOT, "demo", "digit.js")
VERIFY_JS = os.path.join(TOOLS, "verify_letters_js.js")

# Thresholds, all below the measured numbers (see module docstring).
MIN_CANVAS_SUBSET = 0.75
MIN_CANVAS_PER_LETTER = 0.50


def load_letter_model():
    """Load data/emnist_letter_model.json into a LetterCNN."""
    with open(MODEL_JSON) as f:
        m = json.load(f)
    net = LetterCNN()
    net.conv.W = m["layers"]["conv"]["W"]
    net.conv.b = m["layers"]["conv"]["b"]
    net.dense1.W = m["layers"]["dense1"]["W"]
    net.dense1.b = m["layers"]["dense1"]["b"]
    net.dense2.W = m["layers"]["dense2"]["W"]
    net.dense2.b = m["layers"]["dense2"]["b"]
    return net, m


class TestLetterWeightsAndPort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, cls.model = load_letter_model()
        with open(RESULTS_JSON) as f:
            cls.results = json.load(f)

    def test_weights_shape(self):
        w = self.model["layers"]
        self.assertEqual(len(w["conv"]["W"]), 8)
        self.assertEqual(len(w["conv"]["W"][0]), 1)
        self.assertEqual(len(w["conv"]["W"][0][0]), 3)
        self.assertEqual(len(w["conv"]["W"][0][0][0]), 3)
        self.assertEqual(len(w["conv"]["b"]), 8)
        self.assertEqual(len(w["dense1"]["W"]), 64)
        self.assertEqual(len(w["dense1"]["W"][0]), 288)
        self.assertEqual(len(w["dense2"]["W"]), 26)
        self.assertEqual(len(w["dense2"]["W"][0]), 64)
        total = (8 * 9 + 8) + (64 * 288 + 64) + (26 * 64 + 26)
        self.assertEqual(total, 20266)
        self.assertEqual(self.model["n_classes"], 26)
        self.assertEqual(self.model["letters"], "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        print(f"\n  letter weights: 20,266 params, "
              f"file {os.path.getsize(WEIGHTS_JS):,} bytes")

    def test_recorded_accuracy_matches_model(self):
        # The results JSON must agree with the model file's own numbers.
        self.assertEqual(self.results["test_correct"],
                         self.model["test_correct"])
        self.assertEqual(self.results["test_total"],
                         self.model["test_total"])
        self.assertEqual(self.results["test_total"], 20800)
        self.assertEqual(self.results["canvas_correct"],
                         self.model["canvas_correct"])
        print(f"\n  recorded: raw {self.model['test_accuracy'] * 100:.2f}% "
              f"({self.model['test_correct']}/20800), canvas "
              f"{self.model['canvas_accuracy'] * 100:.2f}% "
              f"({self.model['canvas_correct']}/20800)")

    def test_js_forward_matches_python(self):
        # Check vectors carry the Python probabilities; the JS port
        # must agree to float-rounding precision.
        with open(CHECK_JSON) as f:
            check = json.load(f)["vectors"]
        code = (
            "const {cnnLetterForward} = require(process.argv[1]);"
            "const w = require(process.argv[2]);"
            "const v = JSON.parse(process.argv[3]);"
            "console.log(JSON.stringify(cnnLetterForward(v.input, w.LETTER_WEIGHTS)));"
        )
        max_diff = 0.0
        worst = None
        for v in check:
            out = subprocess.run(
                ["node", "-e", code, LETTER_JS, WEIGHTS_JS,
                 json.dumps({"input": v["input"]})],
                capture_output=True, text=True, check=True)
            js_probs = json.loads(out.stdout)
            self.assertEqual(len(js_probs), 26)
            diff = max(abs(a - b) for a, b in
                       zip(js_probs, v["python_probs"]))
            if diff > max_diff:
                max_diff, worst = diff, v["letter"]
            js_pred = max(range(26), key=lambda j: js_probs[j])
            self.assertEqual(js_pred, v["python_pred"],
                             "JS and Python disagree on a check vector")
            # predictions must be sane letters
            self.assertIn(LETTERS[js_pred], LETTERS)
        print(f"\n  JS-vs-Python letter forward max |diff| over "
              f"{len(check)} vectors: {max_diff:.2e} (worst letter {worst})")
        self.assertLess(max_diff, 1e-5,
                        "JS letter forward does not match Python")

    def test_verify_letters_js_passes(self):
        out = subprocess.run(["node", VERIFY_JS], capture_output=True,
                             text=True)
        self.assertEqual(out.returncode, 0,
                         f"tools/verify_letters_js.js failed:\n{out.stdout}"
                         f"\n{out.stderr}")
        self.assertIn("RESULT: PASS", out.stdout)


class TestLetterCanvasSubset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, _ = load_letter_model()
        _, _, cls.x_test, cls.y_test = load_emnist()
        cls.rng = random.Random(0)

    def test_canvas_subset_accuracy(self):
        # First 40 of each letter through the canvas pipeline.
        counts = {c: 0 for c in range(26)}
        per = {c: [0, 0] for c in range(26)}
        for im, y in zip(self.x_test, self.y_test):
            if counts[y] >= 40:
                continue
            counts[y] += 1
            x = downscale_14x14_3d(_to_uint8(
                canvas_transform(im, self.rng, jitter=False)))
            pred = self.net.predict(x)
            per[y][1] += 1
            if pred == y:
                per[y][0] += 1
            if all(c >= 40 for c in counts.values()):
                break
        total = sum(v[1] for v in per.values())
        correct = sum(v[0] for v in per.values())
        print(f"\n  canvas subset: {correct}/{total} = "
              f"{correct / total * 100:.1f}%  per-letter: " +
              " ".join(f"{LETTERS[c]}:{per[c][0]}" for c in range(26)))
        self.assertGreaterEqual(correct / total, MIN_CANVAS_SUBSET)
        for c in range(26):
            self.assertGreaterEqual(
                per[c][0] / per[c][1], MIN_CANVAS_PER_LETTER,
                f"letter {LETTERS[c]} only "
                f"{per[c][0] / per[c][1] * 100:.1f}% on canvas subset")


class TestLetterToggle(unittest.TestCase):
    def test_toggle_present_in_demo(self):
        with open(INDEX_HTML) as f:
            html = f.read()
        for needle in ("digit-mode-btn", "letter-mode-btn",
                       "letter_weights.js", "cnn_letter.js",
                       "Letters (A–Z)", "Digits (0–9)"):
            self.assertIn(needle, html, f"index.html missing {needle!r}")
        with open(DIGIT_JS) as f:
            js = f.read()
        for needle in ("cnnPredictLetter", "LETTER_WEIGHTS",
                       "LETTER_MODEL_INFO", "setMode",
                       "the letter ${label}"):
            self.assertIn(needle, js, f"digit.js missing {needle!r}")
        print("\n  Digit/Letter toggle present in demo/index.html + "
              "demo/digit.js")

    def test_letter_js_syntax(self):
        out = subprocess.run(["node", "--check", LETTER_JS],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)


class TestLetterCheckpointRoundTrip(unittest.TestCase):
    def test_save_load_preserves_state(self):
        net = LetterCNN(seed=42)
        opt = Adam(lr=0.003)
        # Drive the optimiser once so the Adam state is non-trivial.
        opt._state_for(net.conv)
        opt.t = 7
        shuffle_rng = random.Random(42)
        shuffle_rng.shuffle(list(range(100)))
        config = dict(conv_filters=8, hidden=64, n_classes=26, seed=42,
                      lr=0.003, batch_size=32, train_n=124800, epochs=3,
                      shuffle_rng=shuffle_rng)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.json")
            save_checkpoint(path, net, opt, 2, 123.5, [3.1, 2.9],
                            config)
            net2, opt2, done, secs, hist = load_checkpoint(path, config)
        self.assertEqual(done, 2)
        self.assertEqual(secs, 123.5)
        self.assertEqual(hist, [3.1, 2.9])
        self.assertEqual(opt2.t, 7)
        for a, b in ((net.conv.W, net2.conv.W),
                     (net.dense1.W, net2.dense1.W),
                     (net.dense2.W, net2.dense2.W)):
            self.assertEqual(a, b)
        self.assertEqual(net.conv.b, net2.conv.b)
        self.assertEqual(net.dense1.b, net2.dense1.b)
        self.assertEqual(net.dense2.b, net2.dense2.b)
        # Adam moments must survive the round-trip too.
        for layer, layer2 in zip(net.trainable, net2.trainable):
            m1 = opt._state_for(layer)
            m2 = opt2._state_for(layer2)
            self.assertEqual(m1, m2)
        # And the shuffle rng must continue identically.
        r1 = random.Random()
        r1.setstate(shuffle_rng.getstate())
        self.assertEqual(
            [r1.random() for _ in range(5)],
            [config["shuffle_rng"].random() for _ in range(5)])
        print("\n  checkpoint round-trip: weights + Adam + rng exact")

    def test_config_mismatch_rejected(self):
        net = LetterCNN(seed=42)
        opt = Adam(lr=0.003)
        config = dict(conv_filters=8, hidden=64, n_classes=26, seed=42,
                      lr=0.003, batch_size=32, train_n=124800, epochs=3,
                      shuffle_rng=random.Random(42))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.json")
            save_checkpoint(path, net, opt, 1, 10.0, [3.0], config)
            bad = dict(config, lr=0.004)
            with self.assertRaises(ValueError):
                load_checkpoint(path, bad)
        print("  checkpoint config-mismatch rejected")

    def test_epochs_extension_allowed(self):
        # A checkpoint saved with epochs=3, 1 done, may be resumed with
        # a larger planned total (trains epochs 2..5) but never shrunk.
        net = LetterCNN(seed=42)
        opt = Adam(lr=0.003)
        config = dict(conv_filters=8, hidden=64, n_classes=26, seed=42,
                      lr=0.003, batch_size=32, train_n=124800, epochs=3,
                      shuffle_rng=random.Random(42))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.json")
            save_checkpoint(path, net, opt, 1, 10.0, [3.0], config)
            extended = dict(config, epochs=5)
            _, _, done, _, _ = load_checkpoint(path, extended)
            self.assertEqual(done, 1)
            shrunk = dict(config, epochs=2)
            with self.assertRaises(ValueError):
                load_checkpoint(path, shrunk)
        print("  checkpoint epochs extension allowed, shrink rejected")


if __name__ == "__main__":
    unittest.main(verbosity=2)
