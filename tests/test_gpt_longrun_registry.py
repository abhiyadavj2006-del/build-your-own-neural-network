#!/usr/bin/env python3
"""Tests for load("gpt-longrun") and its fresh-clone JS loader.

The longrun model (15,000 total steps on the FULL Tiny
Shakespeare corpus, best-val weights at step 14,250, val loss
1.6178) used to be registry-local-only: its raw weights JSON
(data/gpt_model_longrun_best.json) is kept local, not in the
repo, so a fresh clone could not load it -- even though the
browser demo ships the same weights in-repo as
demo/gpt_longrun_weights.js (``const GPT_WEIGHTS = {...};`` plus
``const GPT_CHARS = [...];``). The registry loader now reads
that JS file first with the standard library only (the gan-v6
pattern), falling back to the local raw JSON only if the JS
file is missing; .weights_source records which file was read.

Parity pinned here: the JS export is rounded to 5 decimal places
(21 Dec 2026 pilot, benchmarks/improvement_model_levers_2026-12-21.md)
-- every numeric leaf is within 5e-6 of the local raw JSON, logits
within 2e-3 (measured 6.6e-4 on the test prompt), and same-seed
generations were character-identical in the checks run. The fresh-clone
test copies only the minimal repo files (8 src/*.py modules +
the demo JS; no data/ at all, so neither the raw JSON nor the
corpus) to a temp dir and loads + generates there in a
subprocess.

Honest caveats these tests must never paper over: val loss
1.6178 is the lowest yet, but the text is still garbled and the
big-sample real-word fraction was 83.19% (995/1196) vs 84.29%
(1030/1222) for gpt-lrdecay -- a difference that is not
statistically significant (p ~ 0.466).

Pure standard library only.
Skip: when the local raw data/gpt_model_longrun_best.json is absent
(fresh clone), the raw-JSON parity class and the local-JSON fallback
test skip.
Run:
python3 tests/test_gpt_longrun_registry.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import nn as nn_module  # noqa: E402
from nn import MODEL_REGISTRY, Text, list_models, load  # noqa: E402

DEMO_JS = os.path.join(ROOT, "demo", "gpt_longrun_weights.js")
RAW_JSON = os.path.join(ROOT, "data", "gpt_model_longrun_best.json")
PROMPT = "To be, or not to be"


def _max_numeric_diff(a, b):
    """Max abs diff over all numeric leaves of two nested
    dict/list structures (structures must match)."""
    if isinstance(a, dict):
        assert set(a) == set(b), set(a) ^ set(b)
        return max((_max_numeric_diff(a[k], b[k]) for k in a),
                   default=0.0)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((_max_numeric_diff(x, y)
                    for x, y in zip(a, b)), default=0.0)
    if isinstance(a, (int, float)):
        return abs(a - b)
    assert a == b
    return 0.0


def _tiny_js_weights(chars=("a", "b", "c"), tok_emb_rows=3):
    """A minimal valid GPT demo-JS weights text (all zeros), for
    corrupt-file tests that should not need the real 2.2 MB file."""
    vocab, embd, d_ff = 3, 4, 8
    mat = lambda r, c: [[0.0] * c for _ in range(r)]  # noqa: E731
    vec = lambda n: [0.0] * n  # noqa: E731
    data = {
        "config": {"vocab_size": vocab, "n_layer": 1,
                   "n_embd": embd, "n_head": 2, "block_size": 8,
                   "d_ff": d_ff, "seed": 42, "dropout_p": 0.0},
        "tok_emb": mat(tok_emb_rows, embd),
        "blocks": [{
            "Wq": mat(embd, embd), "Wk": mat(embd, embd),
            "Wv": mat(embd, embd), "Wo": mat(embd, embd),
            "ln1_gamma": vec(embd), "ln1_beta": vec(embd),
            "W1": mat(d_ff, embd), "b1": vec(d_ff),
            "W2": mat(embd, d_ff), "b2": vec(embd),
            "ln2_gamma": vec(embd), "ln2_beta": vec(embd),
        }],
        "ln_f_gamma": vec(embd), "ln_f_beta": vec(embd),
        "W_head": mat(vocab, embd), "b_head": vec(vocab),
    }
    return ("const GPT_WEIGHTS = " + json.dumps(data) + ";\n"
            "const GPT_CHARS = " + json.dumps(list(chars)) + ";\n")


class TestGptLongrunRegistryEntry(unittest.TestCase):
    def test_entry_points_at_in_repo_demo_weights(self):
        entry = MODEL_REGISTRY["gpt-longrun"]
        self.assertEqual(entry["kind"], "text")
        self.assertEqual(entry["path"],
                         "demo/gpt_longrun_weights.js")
        self.assertEqual(entry["status"], "ready")
        self.assertNotIn("local_only", entry)
        # GPT_CHARS carries the vocab: no corpus file needed.
        self.assertNotIn("needs", entry)
        # Honest numbers on the tin, caveats included.
        self.assertIn("1.6178", entry["measured"])
        self.assertIn("83.19%", entry["measured"])
        self.assertIn("84.29%", entry["measured"])
        self.assertIn("not statistically significant",
                      entry["measured"])
        self.assertIn("garbled", entry["measured"])
        self.assertIn("rounded to 5 decimal", entry["measured"])

    def test_list_models_shows_fresh_clone_status(self):
        rows = {r["name"]: r for r in list_models()}
        self.assertTrue(
            rows["gpt-longrun"]["fresh_clone"].startswith(
                "repo files only"),
            rows["gpt-longrun"]["fresh_clone"])
        self.assertIn("demo/gpt_longrun_weights.js",
                      rows["gpt-longrun"]["fresh_clone"])
        # The one remaining local-only entry still says so;
        # gan-v2 landed on GitHub 21 Dec 2026 (repo files only).
        self.assertIn("local-only", rows["gan"]["fresh_clone"])
        self.assertTrue(
            rows["gan-v2"]["fresh_clone"].startswith(
                "repo files only"),
            rows["gan-v2"]["fresh_clone"])


class TestLoadGptLongrun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = load("gpt-longrun")

    def test_loads_from_demo_js_first(self):
        """JS weights win even where the local raw JSON exists:
        one name, one model, everywhere (see _load_gpt_longrun)."""
        self.assertIsInstance(self.t, Text)
        self.assertEqual(os.path.abspath(self.t.weights_source),
                         os.path.abspath(DEMO_JS))
        self.assertEqual(self.t.tok.vocab_size, 61)
        self.assertEqual(self.t.model.num_parameters(), 107453)
        self.assertEqual(
            (self.t.n_layer, self.t.n_embd, self.t.n_head,
             self.t.block_size), (2, 64, 4, 64))

    def test_generate_deterministic_per_seed(self):
        out1 = self.t.generate(PROMPT, n_new=30, temperature=0.8,
                               seed=7)
        out2 = self.t.generate(PROMPT, n_new=30, temperature=0.8,
                               seed=7)
        self.assertEqual(out1, out2)
        self.assertTrue(out1.startswith(PROMPT))
        self.assertEqual(len(out1), len(PROMPT) + 30)

    def test_generate_greedy_deterministic(self):
        out1 = self.t.generate(PROMPT, n_new=30, temperature=0,
                               seed=7)
        out2 = self.t.generate(PROMPT, n_new=30, temperature=0,
                               seed=99)
        self.assertEqual(out1, out2)
        self.assertEqual(len(out1), len(PROMPT) + 30)

    def test_text_load_reads_demo_js_directly(self):
        t = Text.load(DEMO_JS)
        self.assertEqual(t.weights_source, DEMO_JS)
        self.assertEqual(
            t.generate(PROMPT, n_new=30, temperature=0.8, seed=7),
            self.t.generate(PROMPT, n_new=30, temperature=0.8,
                            seed=7))

    def test_bad_input_raises_value_error(self):
        # Same error type as every other Text registry entry:
        # unknown prompt character, negative temperature,
        # top_k < 1, empty prompt.
        with self.assertRaises(ValueError):
            self.t.generate("To be ~", n_new=5)  # '~' not in vocab
        with self.assertRaises(ValueError):
            self.t.generate(PROMPT, n_new=5, temperature=-1)
        with self.assertRaises(ValueError):
            self.t.generate(PROMPT, n_new=5, top_k=0)
        with self.assertRaises(ValueError):
            self.t.generate("", n_new=5)

    def test_bad_registry_name_raises_value_error(self):
        with self.assertRaises(ValueError):
            load("gpt-longrun-typo")
        with self.assertRaises(ValueError):
            load(123)


@unittest.skipUnless(os.path.exists(RAW_JSON),
                     "local raw JSON not present (fresh clone): "
                     "parity vs demo JS cannot be re-measured")
class TestParityWithLocalRawJson(unittest.TestCase):
    """JS-loaded (5-decimal rounded) model ~= raw-JSON model."""

    @classmethod
    def setUpClass(cls):
        cls.js_model = load("gpt-longrun")
        cls.raw_model = Text.load(RAW_JSON)

    def test_weights_within_rounding(self):
        with open(DEMO_JS, encoding="utf-8") as f:
            js_data, js_chars = nn_module._parse_gpt_weights_js(
                f.read(), DEMO_JS)
        with open(RAW_JSON, encoding="utf-8") as f:
            raw_data = json.load(f)
        # The JS export's only extra key is the parameter count.
        self.assertEqual(js_data.pop("num_parameters"), 107453)
        self.assertLessEqual(
            _max_numeric_diff(js_data, raw_data), 5e-6)
        self.assertEqual(js_chars, self.raw_model.tok.chars)

    def test_logits_within_rounding(self):
        ids = self.js_model.tok.encode(PROMPT)
        js_logits = self.js_model.model.forward(ids)
        raw_logits = self.raw_model.model.forward(ids)
        self.assertLessEqual(
            _max_numeric_diff(js_logits, raw_logits), 2e-3)

    def test_generations_identical(self):
        for temperature in (0.8, 0):
            self.assertEqual(
                self.js_model.generate(PROMPT, n_new=40,
                                       temperature=temperature,
                                       seed=7),
                self.raw_model.generate(PROMPT, n_new=40,
                                        temperature=temperature,
                                        seed=7),
                f"temperature={temperature}")


class TestFallbackAndCorruptFiles(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(RAW_JSON),
                         "local raw JSON not present")
    def test_fallback_to_local_json_when_js_missing(self):
        t = nn_module._load_gpt_longrun(
            os.path.join(ROOT, "demo", "no_such_file.js"))
        self.assertEqual(os.path.abspath(t.weights_source),
                         os.path.abspath(RAW_JSON))
        self.assertEqual(
            t.generate(PROMPT, n_new=20, temperature=0.8, seed=7),
            load("gpt-longrun").generate(PROMPT, n_new=20,
                                         temperature=0.8, seed=7))

    def test_both_missing_raises_clear_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(nn_module, "REPO_ROOT", tmp):
                with self.assertRaises(FileNotFoundError) as ctx:
                    nn_module._load_gpt_longrun(
                        os.path.join(tmp, "demo",
                                     "gpt_longrun_weights.js"))
        msg = str(ctx.exception)
        self.assertIn("demo/gpt_longrun_weights.js", msg)
        self.assertIn("data/gpt_model_longrun_best.json", msg)
        self.assertIn("run_gpt_longrun.py", msg)
        self.assertIn("gpt-lrdecay", msg)

    def _load_js_text(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "weights.js")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            return Text.load(path)

    def test_tiny_valid_js_loads(self):
        t = self._load_js_text(_tiny_js_weights())
        self.assertEqual(t.tok.chars, ["a", "b", "c"])
        self.assertEqual(len(t.generate("ab", n_new=5, seed=1)), 7)

    def test_missing_chars_marker_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self._load_js_text("const GPT_WEIGHTS = {};\n")
        self.assertIn("GPT_CHARS", str(ctx.exception))

    def test_truncated_json_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self._load_js_text(
                'const GPT_WEIGHTS = {"config": {"vocab_size": 61')
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_wrong_shape_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self._load_js_text(_tiny_js_weights(tok_emb_rows=2))
        self.assertIn("tok_emb", str(ctx.exception))

    def test_unsorted_vocab_rejected(self):
        # CharTokenizer sorts; an unsorted file vocab would map
        # characters to the wrong embedding rows silently.
        with self.assertRaises(ValueError) as ctx:
            self._load_js_text(_tiny_js_weights(
                chars=("b", "a", "c")))
        self.assertIn("sorted", str(ctx.exception))

    def test_non_json_non_js_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            self._load_js_text("hello, not weights")
        self.assertIn("not a recognised", str(ctx.exception))


class TestFreshCloneProof(unittest.TestCase):
    def test_loads_and_generates_from_repo_files_only(self):
        """Copy ONLY the minimal repo files load('gpt-longrun')
        needs -- the src import closure of nn.py plus the demo
        JS -- to a temp dir. No data/ at all: neither the local
        raw JSON nor the corpus. Load + generate there in a
        subprocess; output must match this machine exactly (one
        name, one model, everywhere)."""
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "src"))
            os.makedirs(os.path.join(tmp, "demo"))
            for name in ("nn.py", "neuralnet.py", "layers.py",
                         "optimizers.py", "checkpoint.py", "gpt.py",
                         "gan.py", "sequence.py"):
                shutil.copy(os.path.join(ROOT, "src", name),
                            os.path.join(tmp, "src", name))
            shutil.copy(DEMO_JS, os.path.join(
                tmp, "demo", "gpt_longrun_weights.js"))
            for absent in ("data/gpt_model_longrun_best.json",
                           "data/tiny_shakespeare.txt", "data"):
                self.assertFalse(
                    os.path.exists(os.path.join(tmp, absent)),
                    absent)
            code = (
                "import json, os, sys\n"
                "sys.path.insert(0, os.path.join(os.getcwd(), "
                "'src'))\n"
                "from nn import load\n"
                "t = load('gpt-longrun')\n"
                "out = {\n"
                "  'source': os.path.relpath(t.weights_source),\n"
                "  'vocab': t.tok.vocab_size,\n"
                "  'params': t.model.num_parameters(),\n"
                "  'sampled': t.generate(%r, n_new=30, "
                "temperature=0.8, seed=7),\n"
                "  'greedy': t.generate(%r, n_new=30, "
                "temperature=0, seed=7),\n"
                "}\n"
                "print(json.dumps(out))\n" % (PROMPT, PROMPT)
            )
            env = {k: v for k, v in os.environ.items()
                   if k != "PYTHONPATH"}
            proc = subprocess.run(
                [sys.executable, "-c", code], cwd=tmp, env=env,
                capture_output=True, text=True, encoding="utf-8", timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout.strip().splitlines()[-1])

        self.assertEqual(out["source"], os.path.join(
            "demo", "gpt_longrun_weights.js"))
        self.assertEqual(out["vocab"], 61)
        self.assertEqual(out["params"], 107453)
        local = load("gpt-longrun")
        self.assertEqual(out["sampled"], local.generate(
            PROMPT, n_new=30, temperature=0.8, seed=7))
        self.assertEqual(out["greedy"], local.generate(
            PROMPT, n_new=30, temperature=0, seed=7))


if __name__ == "__main__":
    unittest.main()
