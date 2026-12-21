#!/usr/bin/env python3
"""Letters numbers + registry/generate edge cases (21 Dec 2026).

Round-2 use-ready audit. The letters inconsistency: src/nn.py's
docstring said 88.45%, the registry said 87.79%. Both were real
once -- 87.79% raw / 87.40% canvas was the 3-epoch model,
88.45% / 88.11% is the shipped 5-epoch main model that
load("letters") returns, and 88.41% / 88.39% is the browser
demo's pair-specialist + GQ-bias wrapper (NOT in the Python
loader). Full 20,800-image re-verification through the public
load() path: benchmarks/letters_verify_2026_12_21.py +
benchmarks/letters_verify_2026-12-21.md. These tests pin the
registry text to the verified numbers and cover the edge cases
the audit found:

* load() with case/whitespace variants, empty/None/int/list names
  (list used to crash with a cryptic unhashable TypeError);
* every list_models() row carries sane fields;
* gan-v6 generate() silently truncating digit=7.9 / digits=[7.9]
  to 7, accepting digit="7", digit=True, n=True, digits="7"
  (all now strict ValueErrors), plus digit out of range, n=0,
  and seed-repeat determinism;
* ImageGen.generate(n=0) silently returning [];
* CNN.predict() re-running forward() once per class (26x for
  letters) -- same answers, ~26x slower; now one forward/image.

Pure standard library only.
Skip: when the EMNIST Letters test files (data/emnist/, gitignored)
are absent, the stratified-subset sanity test skips.
Run: python3 tests/test_letters_registry_edge.py
"""

import contextlib
import io
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from nn import CNN, ImageGen, MODEL_REGISTRY, list_models, load  # noqa: E402


class TestLettersRegistryNumbers(unittest.TestCase):
    def test_registry_says_verified_5epoch_numbers(self):
        measured = MODEL_REGISTRY["letters"]["measured"]
        self.assertIn("88.45%", measured)
        self.assertIn("18,398/20,800", measured)
        self.assertIn("88.11%", measured)
        # The demo wrapper must be disclosed as not-in-Python,
        # and the stale 3-epoch number only as history.
        self.assertIn("88.39%", measured)
        self.assertIn("browser-only", measured)
        self.assertIn("87.79%", measured)
        self.assertIn("3-epoch", measured)

    def test_words_registry_discloses_demo_difference(self):
        measured = MODEL_REGISTRY["words"]["measured"]
        self.assertIn("50.0%", measured)       # Python pipeline
        self.assertIn("51.5%", measured)       # demo wrapper
        self.assertIn("plain letter CNN", measured)

    def test_letters_model_shape(self):
        m = load("letters")
        self.assertIsInstance(m, CNN)
        self.assertEqual(m.num_classes, 26)
        self.assertEqual("".join(m.class_names),
                         "ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    @unittest.skipUnless(
        os.path.exists(os.path.join(
            ROOT, "data", "emnist",
            "emnist-letters-test-images-idx3-ubyte.gz"))
        and os.path.exists(os.path.join(
            ROOT, "data", "emnist",
            "emnist-letters-test-labels-idx1-ubyte.gz")),
        "EMNIST test files not present (data/emnist/, gitignored)")
    def test_letters_stratified_subset_sanity(self):
        # First 20 test images of each class (520 total). A sanity
        # floor, not the headline claim -- the full 20,800 number
        # lives in benchmarks/letters_verify_2026-12-21.md.
        sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        from wordrec import load_emnist_test
        x, y = load_emnist_test()
        seen, xs, ys = {}, [], []
        for img, lab in zip(x, y):
            if seen.get(lab, 0) < 20:
                seen[lab] = seen.get(lab, 0) + 1
                xs.append(img)
                ys.append(lab)
        self.assertEqual(len(xs), 520)
        acc = load("letters").score(xs, ys)
        self.assertGreater(acc, 0.80)


class TestLoadEdgeCases(unittest.TestCase):
    def test_case_and_whitespace_variants_load(self):
        for name in ("MNIST", " MnIsT ", "LETTERS", "\tgan-v6\n"):
            model = load(name)
            self.assertEqual(model._registry_name,
                             name.strip().lower())

    def test_bad_names_raise_valueerror_listing_names(self):
        for bad in ("nope", "", "   ", "mnist2", None, 123, 7.5,
                    ["mnist"], ("mnist",), b"mnist", {"mnist": 1}):
            with self.assertRaises(ValueError, msg=repr(bad)) as cm:
                load(bad)
            self.assertIn("unknown model", str(cm.exception))
            self.assertIn("mnist", str(cm.exception))
            self.assertIn("gan-v6", str(cm.exception))

    def test_no_empty_still_training_clause(self):
        # No pending entries today: the message must not end in
        # the old dangling "Still training: ."
        with self.assertRaises(ValueError) as cm:
            load("nope")
        self.assertNotIn("Still training: .", str(cm.exception))


class TestListModelsRows(unittest.TestCase):
    def test_every_row_sane(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rows = list_models()
        self.assertEqual(len(rows), len(MODEL_REGISTRY))
        self.assertEqual([r["name"] for r in rows],
                         list(MODEL_REGISTRY))
        for r in rows:
            self.assertTrue(r["kind"], r)
            self.assertIn(r["status"], ("ready", "pending"))
            self.assertTrue(r["what"].strip(), r)
            self.assertTrue(r["measured"]
                            and r["measured"].strip(), r)
            self.assertTrue(r["fresh_clone"].strip(), r)
            entry = MODEL_REGISTRY[r["name"]]
            if entry.get("local_only"):
                self.assertIn("not in a fresh clone",
                              r["fresh_clone"])
                self.assertTrue(entry.get("missing_help"), r)
            elif entry.get("needs_help"):
                # Weights in repo, a needed file not in the repo
                # yet (no entry today; future entries must
                # disclose it instead of claiming repo-only).
                self.assertIn("not in a fresh clone yet",
                              r["fresh_clone"], r)
            else:
                self.assertTrue(
                    r["fresh_clone"].startswith("repo files only"),
                    r)


class TestGanV6GenerateEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load("gan-v6")

    def test_digit_out_of_range(self):
        for d in (10, -1, 99):
            with self.assertRaises(ValueError):
                self.g.generate(n=1, digit=d, seed=1)
        with self.assertRaises(ValueError):
            self.g.generate(digits=[0, 10], seed=1)

    def test_no_silent_truncation_or_coercion(self):
        for kw in ({"digit": 7.9}, {"digit": 7.0}, {"digit": "7"},
                   {"digit": True}, {"digits": [7.9]},
                   {"digits": "7"}, {"digits": 7},
                   {"n": True, "digit": 7},
                   {"n": 2.0, "digit": 7}):
            with self.assertRaises(ValueError, msg=str(kw)):
                self.g.generate(seed=1, **kw)

    def test_n_zero_and_negative(self):
        for n in (0, -1):
            with self.assertRaises(ValueError):
                self.g.generate(n=n, digit=7, seed=1)
        with self.assertRaises(ValueError):
            self.g.generate(digits=[], seed=1)

    def test_seed_repeat_determinism(self):
        a = self.g.generate(n=2, digit=7, seed=42)
        b = self.g.generate(n=2, digit=7, seed=42)
        c = self.g.generate(n=2, digit=7, seed=43)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        # Random-digit path is seed-deterministic too.
        self.assertEqual(self.g.generate(n=2, seed=42),
                         self.g.generate(n=2, seed=42))
        self.assertEqual(len(a), 2)
        self.assertTrue(all(len(img) == 784 for img in a))


class TestPushedGanV2Honesty(unittest.TestCase):
    """src/gan_v2.py + data/gan_v2_model.json (9.64 MB,
    9,636,829 bytes) ship in the repo, so gan-v2 and gan-v6
    (whose src/gan_v6.py imports gan_v2) are repo-files-only:
    no local_only / missing_help / needs_help flags, and a
    missing file in a clone must say restore it -- never that
    it is an unpushed push candidate."""

    def test_gan_v2_entry_ships_in_repo(self):
        entry = MODEL_REGISTRY["gan-v2"]
        self.assertEqual(entry["path"], "data/gan_v2_model.json")
        self.assertEqual(entry["needs"], ["src/gan_v2.py"])
        self.assertNotIn("local_only", entry)
        self.assertNotIn("missing_help", entry)
        self.assertNotIn("needs_help", entry)
        self.assertNotIn("not yet pushed", entry["what"])
        self.assertNotIn("not on GitHub", entry["measured"])
        self.assertIn("ship in the repo", entry["measured"])

    def test_gan_v6_entry_no_needs_help(self):
        entry = MODEL_REGISTRY["gan-v6"]
        self.assertNotIn("local_only", entry)
        self.assertNotIn("needs_help", entry)
        self.assertIn("src/gan_v2.py", entry["needs"])

    def test_gan_v2_missing_weights_message(self):
        import nn
        with self.assertRaises(FileNotFoundError) as cm:
            nn._check_registry_files(
                "gan-v2", MODEL_REGISTRY["gan-v2"],
                os.path.join(ROOT, "data", "no-such-gan-v2.json"))
        msg = str(cm.exception)
        self.assertIn("data/gan_v2_model.json", msg)
        self.assertIn("ships in this repo", msg)
        self.assertIn("git checkout -- data/gan_v2_model.json",
                      msg)
        self.assertNotIn("push candidate", msg)
        self.assertNotIn("not been pushed", msg)

    def test_gan_v6_missing_gan_v2_code_message(self):
        import nn
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            # Weights + critic + gan_v4/v5/v6 present, gan_v2.py
            # absent = an incomplete clone (file deleted).
            for rel in ("demo/gan_v6_weights.js",
                        "data/cnn_digit_model.json",
                        "src/gan_v6.py", "src/gan_v4.py",
                        "src/gan_v5.py"):
                dest = os.path.join(tmp, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                open(dest, "w", encoding="utf-8").close()
            saved = nn.REPO_ROOT
            nn.REPO_ROOT = tmp
            try:
                with self.assertRaises(FileNotFoundError) as cm:
                    nn._check_registry_files(
                        "gan-v6", MODEL_REGISTRY["gan-v6"],
                        os.path.join(tmp, "demo",
                                     "gan_v6_weights.js"))
            finally:
                nn.REPO_ROOT = saved
        msg = str(cm.exception)
        self.assertIn("src/gan_v2.py", msg)
        self.assertIn("ships in this repo", msg)
        self.assertIn("git checkout -- src/gan_v2.py", msg)
        self.assertNotIn("not been pushed", msg)
        self.assertNotIn("push candidate", msg)


class TestImageGenGenerateEdgeCases(unittest.TestCase):
    def test_n_must_be_positive_int(self):
        g = ImageGen()
        for n in (0, -1, 2.0, True, "2"):
            with self.assertRaises(ValueError, msg=repr(n)):
                g.generate(n=n, seed=1)


class TestCnnPredictSingleForward(unittest.TestCase):
    def test_one_forward_per_image(self):
        m = load("letters")
        calls = []
        orig = m.forward

        def counting(x):
            calls.append(1)
            return orig(x)

        m.forward = counting
        try:
            preds = m.predict([[0] * 784, [255] * 784])
        finally:
            m.forward = orig
        self.assertEqual(len(preds), 2)
        self.assertEqual(len(calls), 2)  # was 52 (26 classes x 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
