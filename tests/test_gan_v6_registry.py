#!/usr/bin/env python3
"""Tests for load("gan-v6") and registry fresh-clone honesty.

GAN v6 FULL is the conditional DCGAN that draws readable digits
(benchmarks/gan_v6_full_summary.md). Its full-precision weights
JSON (data/gan_v6_full_model.json) is local / Hugging Face only,
NOT in the repo; the in-repo weights are the browser demo's
demo/gan_v6_weights.js (floats rounded to 6 decimals). The
registry loader reads that JS file first, so load("gan-v6") works
from repo files in a fresh clone: src/gan_v2.py (which
src/gan_v6.py imports) ships in this repo, as do the gan-v2
weights (data/gan_v2_model.json). The simulation here copies
ALL local src/*.py, gan_v2.py included, to a temp dir
(explicitly WITHOUT the local JSON and WITHOUT the optional C
matmul kernel) and loads there in a subprocess.

They also pin the fresh-clone audit (2026-12-21): 14 of the 15
registry entries load from repo files only; the one exception
is "gan", whose weights are local-only / Hugging Face only.
In a fresh clone it must raise a clear FileNotFoundError saying
what is missing and how to get it -- never a cryptic crash,
never a silent model swap (load("gan") stays v1). "gan-v2"
ships in the repo (src/gan_v2.py + data/gan_v2_model.json) and
"gpt-longrun" reads the in-repo demo JS weights -- see
tests/test_gpt_longrun_registry.py. In the simulation below
the gpt-longrun JS file and the gan-v2 weights are deliberately
not copied, so those two must raise the clear missing-file
errors (restore-the-file for gan-v2, both-files-missing for
gpt-longrun).

Measured numbers these tests rely on (not re-measured in full
here): training critic 198/200 = 99.0%, independent MLP 97.0% /
CNN 96.2% on fresh 1,000 (benchmarks/gan_v6_independent_eval.json).
The small conditional check below (20 samples, fixed seed) is a
sanity floor, not a new accuracy claim. Full parity / 200-sample
numbers: benchmarks/gan_v6_registry_2026-12-21.md.

Pure standard library only.
Skip: when the local-only raw data/gan_v6_full_model.json is absent,
the raw-JSON parity test skips; when data/gan_model.json is absent,
the load("gan") v1-model test skips.
Run: python3 tests/test_gan_v6_registry.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from nn import (ImageGen, ImageGenV6, MODEL_REGISTRY,  # noqa: E402
                list_models, load)

RAW_JSON = os.path.join(ROOT, "data", "gan_v6_full_model.json")
DEMO_JS = os.path.join(ROOT, "demo", "gan_v6_weights.js")


class TestGanV6RegistryEntry(unittest.TestCase):
    def test_entry_points_at_in_repo_demo_weights(self):
        entry = MODEL_REGISTRY["gan-v6"]
        self.assertEqual(entry["kind"], "imagegen6")
        self.assertEqual(entry["path"], "demo/gan_v6_weights.js")
        self.assertEqual(entry["status"], "ready")
        self.assertNotIn("local_only", entry)
        self.assertNotIn("needs_help", entry)
        # Honest numbers on the tin: independent check + caveats,
        # never a clean-MNIST or fool-rate claim.
        self.assertIn("97.0%", entry["measured"])
        self.assertIn("96.2%", entry["measured"])
        self.assertIn("teaching-to-test", entry["measured"])
        self.assertIn("collapsed", entry["measured"])
        self.assertIn("thicker/noisier", entry["measured"])

    def test_list_models_shows_fresh_clone_status(self):
        rows = {r["name"]: r for r in list_models()}
        self.assertIn("gan-v6", rows)
        # gan-v6 weights are in-repo and src/gan_v2.py (which
        # src/gan_v6.py imports) ships in the repo too, so the
        # row is plain repo-files-only -- no not-on-GitHub caveat.
        self.assertTrue(
            rows["gan-v6"]["fresh_clone"].startswith(
                "repo files only"),
            rows["gan-v6"]["fresh_clone"])
        self.assertIn("src/gan_v2.py", rows["gan-v6"]["fresh_clone"])
        self.assertNotIn("not on GitHub",
                         rows["gan-v6"]["fresh_clone"])
        # gan-v2 ships in the repo as well (src/gan_v2.py +
        # data/gan_v2_model.json, 9.64 MB / 9,636,829 bytes):
        # no local_only / missing_help / needs_help left on it.
        gan_v2 = MODEL_REGISTRY["gan-v2"]
        self.assertNotIn("local_only", gan_v2)
        self.assertNotIn("missing_help", gan_v2)
        self.assertNotIn("needs_help", gan_v2)
        self.assertEqual(gan_v2["needs"], ["src/gan_v2.py"])
        # The one remaining local-only entry must say so in the
        # table data; every other row (14 of 15) is
        # repo-files-only.
        self.assertIn("local-only", rows["gan"]["fresh_clone"])
        self.assertIn("data/gan_model.json",
                      rows["gan"]["fresh_clone"])
        for name, row in rows.items():
            if name != "gan":
                self.assertTrue(
                    row["fresh_clone"].startswith("repo files only"),
                    f"{name}: {row['fresh_clone']}")
        # Exact fresh-clone count, pinned as a number (not just
        # per-row): 15 entries, exactly one local-only ("gan"),
        # no needs_help anywhere, 14 repo-files-only rows.
        self.assertEqual(len(rows), 15)
        self.assertEqual(
            [n for n, e in MODEL_REGISTRY.items()
             if e.get("local_only")], ["gan"])
        self.assertEqual(
            [n for n, e in MODEL_REGISTRY.items()
             if e.get("needs_help")], [])
        self.assertEqual(
            sum(1 for r in rows.values()
                if r["fresh_clone"].startswith("repo files only")),
            14)


class TestLoadGanV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load("gan-v6")

    def test_loads_from_demo_js_first(self):
        """JS weights win even where the local raw JSON exists:
        one name, one model, everywhere (see _load_gan_v6)."""
        self.assertIsInstance(self.g, ImageGenV6)
        if os.path.exists(DEMO_JS):
            self.assertEqual(os.path.abspath(self.g.weights_source),
                             os.path.abspath(DEMO_JS))
        self.assertEqual(self.g.latent_dim, 100)
        self.assertEqual(self.g.n_classes, 10)
        self.assertEqual(self.g.gan.num_parameters(), 186274)
        # Trained hyper-parameters, not constructor defaults
        # (the JS export does not carry them).
        self.assertEqual(self.g.gan.lr_g, 2e-4)
        self.assertEqual(self.g.gan.lr_d, 1e-4)
        self.assertEqual(self.g.gan.fm_weight, 0.25)

    def test_generate_shape_range_determinism(self):
        imgs = self.g.generate(n=3, digit=7, seed=1)
        self.assertEqual(len(imgs), 3)
        for img in imgs:
            self.assertEqual(len(img), 784)
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))
        self.assertEqual(imgs, self.g.generate(n=3, digit=7, seed=1))
        self.assertNotEqual(imgs, self.g.generate(n=3, digit=7, seed=2))
        # digits= list form, n inferred.
        imgs2 = self.g.generate(digits=[0, 1, 2], seed=5)
        self.assertEqual(len(imgs2), 3)
        self.assertEqual(len(imgs2[0]), 784)
        # Random-digit form is reproducible under a seed too.
        self.assertEqual(self.g.generate(n=2, seed=9),
                         self.g.generate(n=2, seed=9))

    def test_generate_seed_noise_convention(self):
        """digit + seed: noise is Random(seed).gauss in image order,
        the same convention as ImageGen.generate()."""
        rng = random.Random(99)
        z = [rng.gauss(0.0, 1.0) for _ in range(100)]
        self.assertEqual(self.g.generate(n=1, digit=3, seed=99)[0],
                         self.g.gan.generate(z, 3))

    def test_generate_bad_args_rejected(self):
        with self.assertRaises(ValueError):
            self.g.generate(n=1, digit=10)
        with self.assertRaises(ValueError):
            self.g.generate(n=1, digit=-1)
        with self.assertRaises(ValueError):
            self.g.generate(n=2, digit=7, digits=[7, 7])
        with self.assertRaises(ValueError):
            self.g.generate(n=3, digits=[1, 2])
        with self.assertRaises(ValueError):
            self.g.generate(n=0, digit=7)

    def test_discriminate_range_and_summary(self):
        img = self.g.generate(n=1, digit=4, seed=3)[0]
        score = self.g.discriminate(img)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        summary = self.g.summary()
        self.assertIn("186,274", summary)
        self.assertIn("collapsed", summary)
        self.assertIn("gan_v6_weights.js", summary)

    def test_fit_and_direct_construction_refuse_honestly(self):
        with self.assertRaises(NotImplementedError):
            self.g.fit([])
        with self.assertRaises(TypeError):
            ImageGenV6()

    def test_save_load_round_trip(self):
        img = self.g.generate(n=1, digit=8, seed=11)[0]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gan_v6.json")
            self.g.save(path)
            g2 = ImageGenV6.load(path)
        self.assertEqual(g2.generate(n=1, digit=8, seed=11)[0], img)

    def test_load_rejects_wrong_files_clearly(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.js")
            with open(bad, "w", encoding="utf-8") as f:
                f.write("const SOMETHING_ELSE = {};\n")
            with self.assertRaises(ValueError):
                ImageGenV6.load(bad)
            wrong = os.path.join(d, "wrong.json")
            with open(wrong, "w", encoding="utf-8") as f:
                json.dump({"format": "gan-weights-v1"}, f)
            with self.assertRaises(ValueError):
                ImageGenV6.load(wrong)

    def test_conditional_sanity_small_fixed_seed(self):
        """20 samples (2/digit, seed 20261221) through the frozen
        training critic and the independent MLP. Measured
        2026-12-21: critic 20/20, MLP 19/20. Thresholds are a
        sanity floor with margin -- the real accuracy numbers are
        the fresh-1,000 independent eval, not this."""
        from gan_v5 import downscale_28_to_14  # noqa: E402
        digits = [d for d in range(10) for _ in range(2)]
        imgs = self.g.generate(digits=digits, seed=20261221)
        critic_pred = [
            self.g.gan.critic.predict(
                downscale_28_to_14([(v + 1.0) / 2.0 for v in img]))
            for img in imgs]
        critic_correct = sum(p == d for p, d in zip(critic_pred, digits))
        self.assertGreaterEqual(critic_correct, 17)
        mlp = load("mnist")
        mlp_pred = mlp.predict([[(v + 1.0) / 2.0 for v in img]
                                for img in imgs])
        mlp_correct = sum(p == d for p, d in zip(mlp_pred, digits))
        self.assertGreaterEqual(mlp_correct, 16)

    @unittest.skipUnless(os.path.exists(RAW_JSON),
                         "raw v6 JSON is local-only, not in the repo")
    def test_parity_vs_raw_json(self):
        """JS-rounded weights vs full-precision raw JSON, fixed
        noise (seed 123, digits 0/1/5/9/3 -- the demo-check cases).
        Measured 2026-12-21: max pixel diff 4.13e-05, max
        discriminator diff 6.62e-06. Bound here is loose on
        purpose; the exact number lives in the benchmark note."""
        from gan_v6 import GANv6  # noqa: E402
        raw = GANv6.load_weights(RAW_JSON)
        rng = random.Random(123)
        max_pixel = 0.0
        max_d = 0.0
        for digit in (0, 1, 5, 9, 3):
            z = [rng.gauss(0.0, 1.0) for _ in range(100)]
            a = self.g.gan.generate(z, digit)
            b = raw.generate(z, digit)
            max_pixel = max(max_pixel,
                            max(abs(x - y) for x, y in zip(a, b)))
            max_d = max(
                max_d,
                abs(self.g.gan.discriminator.forward(a, 1)[0]
                    - raw.discriminator.forward(b, 1)[0]))
        self.assertLess(max_pixel, 1e-3)
        self.assertLess(max_d, 1e-3)


class TestGanUnchanged(unittest.TestCase):
    def test_load_gan_still_v1_entry(self):
        entry = MODEL_REGISTRY["gan"]
        self.assertEqual(entry["kind"], "imagegen")
        self.assertEqual(entry["path"], "data/gan_model.json")
        # ...and honestly marked local-only (gitignored, HF-hosted).
        self.assertTrue(entry.get("local_only"))
        self.assertIn("huggingface.co/Abhi-yadav1/gan-mnist",
                      entry["missing_help"])
        # The gan-v2 pointer must not claim it is unpushed any
        # more -- it ships in the repo (negative result).
        self.assertNotIn("had not been pushed",
                         entry["missing_help"])
        self.assertIn("ships in the repo", entry["missing_help"])

    @unittest.skipUnless(
        os.path.exists(os.path.join(ROOT, "data", "gan_model.json")),
        "data/gan_model.json is gitignored/local-only (HF-hosted)")
    def test_load_gan_still_v1_model(self):
        g = load("gan")
        self.assertIsInstance(g, ImageGen)
        self.assertNotIsInstance(g, ImageGenV6)
        img = g.generate(n=1, seed=1)[0]
        self.assertEqual(len(img), 784)


class TestFreshCloneSimulation(unittest.TestCase):
    """Copy ONLY repo files to a temp dir and load there.

    Copied: src/*.py (ALL of them, including src/gan_v2.py,
    which src/gan_v6.py imports and which ships in this repo),
    demo/gan_v6_weights.js,
    data/cnn_digit_model.json (the frozen critic the GANv6 object
    loads). Explicitly NOT copied: data/gan_v6_full_model.json
    (local-only raw weights), data/gan_model.json (local-only
    registry weights), data/gan_v2_model.json (in-repo weights
    left out on purpose, so gan-v2 hits its restore-the-file
    error), demo/gpt_longrun_weights.js and
    data/gpt_model_longrun_best.json (so gpt-longrun hits its
    both-files-missing error), and src/accel/*.so (gitignored C
    kernel -- the pure-Python matmul fallback must carry a fresh
    clone).
    """

    def test_fresh_clone_gan_v6_works_missing_entries_explain(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "src"))
            os.makedirs(os.path.join(tmp, "demo"))
            os.makedirs(os.path.join(tmp, "data"))
            for name in os.listdir(os.path.join(ROOT, "src")):
                if name.endswith(".py"):
                    shutil.copy(os.path.join(ROOT, "src", name),
                                os.path.join(tmp, "src", name))
            shutil.copy(DEMO_JS,
                        os.path.join(tmp, "demo", "gan_v6_weights.js"))
            shutil.copy(
                os.path.join(ROOT, "data", "cnn_digit_model.json"),
                os.path.join(tmp, "data", "cnn_digit_model.json"))
            for absent in ("data/gan_v6_full_model.json",
                           "data/gan_model.json",
                           "data/gan_v2_model.json",
                           "data/gpt_model_longrun_best.json"):
                self.assertFalse(os.path.exists(os.path.join(tmp, absent)),
                                 absent)
            code = (
                "import json, os, sys\n"
                "sys.path.insert(0, os.path.join(os.getcwd(), 'src'))\n"
                "from nn import load\n"
                "out = {}\n"
                "g = load('gan-v6')\n"
                "img = g.generate(n=1, digit=7, seed=1)[0]\n"
                "out['source'] = os.path.relpath(g.weights_source)\n"
                "out['len'] = len(img)\n"
                "out['min'] = min(img)\n"
                "out['max'] = max(img)\n"
                "out['sum'] = sum(img)\n"
                "for name in ('gan', 'gan-v2', 'gpt-longrun'):\n"
                "    try:\n"
                "        load(name)\n"
                "        out[name] = 'LOADED (unexpected)'\n"
                "    except FileNotFoundError as e:\n"
                "        out[name] = str(e)\n"
                "print(json.dumps(out))\n"
            )
            env = {k: v for k, v in os.environ.items()
                   if k != "PYTHONPATH"}
            proc = subprocess.run(
                [sys.executable, "-c", code], cwd=tmp, env=env,
                capture_output=True, text=True, encoding="utf-8", timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout.strip().splitlines()[-1])

        # gan-v6 generated from the copied repo files only, same
        # image as here
        # (tiny tolerance: C kernel here vs pure-Python there).
        self.assertEqual(out["source"],
                         os.path.join("demo", "gan_v6_weights.js"))
        self.assertEqual(out["len"], 784)
        self.assertGreaterEqual(out["min"], -1.0)
        self.assertLessEqual(out["max"], 1.0)
        local_img = load("gan-v6").generate(n=1, digit=7, seed=1)[0]
        self.assertAlmostEqual(out["sum"], sum(local_img), delta=1e-4)
        # The local-only entry: clear, actionable error.
        self.assertIn("data/gan_model.json", out["gan"])
        self.assertIn("huggingface.co/Abhi-yadav1/gan-mnist", out["gan"])
        self.assertIn("gan-v6", out["gan"])
        self.assertNotIn("had not been pushed", out["gan"])
        # gan-v2 weights ship in the repo but were not copied
        # here: the error must say restore the file, never that
        # it is an unpushed push candidate.
        self.assertIn("data/gan_v2_model.json", out["gan-v2"])
        self.assertIn("ships in this repo", out["gan-v2"])
        self.assertIn("git checkout -- data/gan_v2_model.json",
                      out["gan-v2"])
        self.assertNotIn("push candidate", out["gan-v2"])
        self.assertNotIn("not been pushed", out["gan-v2"])
        # gpt-longrun with neither its demo JS weights (not
        # copied here) nor the local raw JSON: clear error naming
        # both files -- it is not local-only (with the
        # JS file present it loads; see
        # tests/test_gpt_longrun_registry.py).
        self.assertIn("demo/gpt_longrun_weights.js",
                      out["gpt-longrun"])
        self.assertIn("data/gpt_model_longrun_best.json",
                      out["gpt-longrun"])
        self.assertIn("run_gpt_longrun.py", out["gpt-longrun"])
        self.assertIn("gpt-lrdecay", out["gpt-longrun"])


if __name__ == "__main__":
    unittest.main()
