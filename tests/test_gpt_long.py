"""Regression tests for the long GPT run (Track 2).

Covers the long-run model in data/gpt_model_long.json against its
recorded results in benchmarks/gpt_results_long.json:
  * the model loads with the unchanged 2-layer / 64-dim architecture
  * the recorded final val loss reproduces from the shipped weights
  * generation reproduces the recorded sample (prefix check, fixed
    prompt/seed/temperature/top_k)

Skipped when the long-run files are absent (e.g. a fresh checkout
before the long run is committed) -- the 300-step model is covered
by tests/test_gpt.py instead.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_gpt_long.py
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gpt import CharTokenizer, GPT, evaluate, load_corpus  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
WEIGHTS_PATH = os.path.join(REPO_ROOT, "data", "gpt_model_long.json")
RESULTS_PATH = os.path.join(REPO_ROOT, "benchmarks", "gpt_results_long.json")
CORPUS_PATH = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")

LONG_FILES_PRESENT = (os.path.exists(WEIGHTS_PATH)
                      and os.path.exists(RESULTS_PATH))


def _load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


@unittest.skipUnless(LONG_FILES_PRESENT,
                     "long GPT run files not present "
                     "(data/gpt_model_long.json / "
                     "benchmarks/gpt_results_long.json)")
class TestGPTLongRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = _load_results()
        cls.model = GPT.load(WEIGHTS_PATH)
        text = load_corpus(CORPUS_PATH)
        cls.tok = CharTokenizer.from_text(text)
        data = cls.tok.encode(text)
        split = int(0.9 * len(data))
        cls.val_ids = data[split:]

    def test_architecture_unchanged(self):
        cfg = self.results["config"]
        self.assertEqual(cfg["n_layer"], 2)
        self.assertEqual(cfg["n_embd"], 64)
        self.assertEqual(cfg["n_head"], 4)
        self.assertEqual(cfg["block_size"], 64)
        self.assertEqual(cfg["d_ff"], 256)
        self.assertEqual(self.model.num_parameters(), 107453)
        self.assertEqual(self.results["parameters"], 107453)

    def test_recorded_val_loss_matches(self):
        # Same 8 val batches (seed 43) as the training runs: the
        # recorded final val loss must reproduce from the weights.
        val = evaluate(self.model, self.val_ids,
                       self.results["val_batches"],
                       self.model.block_size, seed=43)
        self.assertAlmostEqual(val, self.results["val_loss_final"],
                               delta=0.01)

    def test_generation_reproduces_recorded_sample(self):
        # Fixed prompt/seed/temperature/top_k, 20 new tokens: must
        # match the prefix of the recorded 80-token sample exactly.
        recorded = next(s for s in self.results["samples"]
                        if s["prompt"] == "To be, or not to be")
        prompt = recorded["prompt"]
        ids = self.model.generate(self.tok.encode(prompt), 20,
                                  temperature=0.8, top_k=40, seed=1234,
                                  context=32)
        text = self.tok.decode(ids)
        self.assertTrue(text.startswith(prompt))
        self.assertEqual(text, recorded["text"][:len(text)])

    def test_val_loss_below_300_step_run(self):
        # Success bar for the long run: clearly below the 300-step
        # run's 2.4438.
        self.assertLess(self.results["val_loss_final"], 2.4438)


if __name__ == "__main__":
    unittest.main(verbosity=2)
