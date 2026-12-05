"""Regression tests for the GPT LR-decay continuation (Track 2, Round 2).

Covers:
  * the cosine LR schedule in benchmarks/run_gpt_lrdecay.py
    (starts at 0.004, ends at 0.0001, monotone, holds at the floor)
  * GPT.train_step(lr=...) -- the per-step LR override the driver uses
    (lr=0.0 must leave the weights unchanged)
  * the decay-run model in data/gpt_model_lrdecay.json against its
    recorded results in benchmarks/gpt_results_lrdecay.json (skipped
    when those files are absent, same pattern as test_gpt_long.py):
    architecture unchanged, recorded final val reproduces from the
    shipped weights, generation reproduces the recorded sample prefix,
    final val below the 300-step run's 2.4438.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_gpt_lrdecay.py
"""

import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))

from gpt import Adam, CharTokenizer, GPT, evaluate, load_corpus  # noqa: E402
import run_gpt_lrdecay as lrdecay  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
WEIGHTS_PATH = os.path.join(REPO_ROOT, "data", "gpt_model_lrdecay.json")
RESULTS_PATH = os.path.join(REPO_ROOT, "benchmarks",
                            "gpt_results_lrdecay.json")
CORPUS_PATH = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")

DECAY_FILES_PRESENT = (os.path.exists(WEIGHTS_PATH)
                       and os.path.exists(RESULTS_PATH))


class TestLRDecaySchedule(unittest.TestCase):
    def test_starts_at_lr0(self):
        self.assertAlmostEqual(lrdecay.lr_at(0), 0.004, places=9)

    def test_ends_at_lr_min(self):
        self.assertAlmostEqual(lrdecay.lr_at(lrdecay.T_DECAY), 0.0001,
                               places=9)

    def test_midpoint_is_halfway(self):
        # Cosine midpoint: (lr0 + lr_min) / 2.
        mid = lrdecay.lr_at(lrdecay.T_DECAY // 2)
        self.assertAlmostEqual(mid, (0.004 + 0.0001) / 2, places=9)

    def test_monotone_decreasing(self):
        prev = lrdecay.lr_at(0)
        for s in (1, 10, 100, 500, 1000, 1500, 1999, 2000):
            cur = lrdecay.lr_at(s)
            self.assertLessEqual(cur, prev)
            prev = cur

    def test_holds_at_floor_past_horizon(self):
        self.assertAlmostEqual(lrdecay.lr_at(lrdecay.T_DECAY + 500),
                               0.0001, places=9)
        self.assertAlmostEqual(lrdecay.lr_at(10 * lrdecay.T_DECAY),
                               0.0001, places=9)

    def test_schedule_record_matches_constants(self):
        self.assertEqual(lrdecay.SCHEDULE["lr0"], lrdecay.LR0)
        self.assertEqual(lrdecay.SCHEDULE["lr_min"], lrdecay.LR_MIN)
        self.assertEqual(lrdecay.SCHEDULE["t_decay"], lrdecay.T_DECAY)
        self.assertEqual(lrdecay.SCHEDULE["kind"], "cosine")

    def test_config_matches_long_run(self):
        # Same model + training hyperparams as the run we continue.
        import run_gpt_long as _long
        self.assertEqual(lrdecay.CONFIG, _long.CONFIG)
        self.assertEqual(lrdecay.START_TOTAL_STEPS, 3250)


class TestTrainStepLROverride(unittest.TestCase):
    def test_lr_zero_leaves_weights_unchanged(self):
        import random
        from gpt import random_batch
        text = load_corpus(CORPUS_PATH)
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        model = GPT(tok.vocab_size, seed=42)
        before = json.dumps(model.get_weights(), sort_keys=True)
        rng = random.Random(42)
        batch = random_batch(data, 4, 64, rng)
        opt = Adam(lr=0.004)
        model.train_step(batch, opt, clip=1.0, lr=0.0)
        after = json.dumps(model.get_weights(), sort_keys=True)
        self.assertEqual(before, after)

    def test_lr_override_changes_weights(self):
        import random
        from gpt import random_batch
        text = load_corpus(CORPUS_PATH)
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        model = GPT(tok.vocab_size, seed=42)
        before = json.dumps(model.get_weights(), sort_keys=True)
        rng = random.Random(42)
        batch = random_batch(data, 4, 64, rng)
        opt = Adam(lr=0.004)
        model.train_step(batch, opt, clip=1.0, lr=0.004)
        after = json.dumps(model.get_weights(), sort_keys=True)
        self.assertNotEqual(before, after)

    def test_default_lr_unchanged_behaviour(self):
        # train_step without lr= must behave exactly as before the
        # override was added (uses the optimiser's own rate).
        import random
        from gpt import random_batch
        text = load_corpus(CORPUS_PATH)
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        m1 = GPT(tok.vocab_size, seed=42)
        m2 = GPT(tok.vocab_size, seed=42)
        rng = random.Random(42)
        batch = random_batch(data, 4, 64, rng)
        o1, o2 = Adam(lr=0.004), Adam(lr=0.004)
        m1.train_step(batch, o1, clip=1.0)
        m2.train_step(batch, o2, clip=1.0, lr=0.004)
        self.assertEqual(json.dumps(m1.get_weights(), sort_keys=True),
                         json.dumps(m2.get_weights(), sort_keys=True))


def _load_results():
    with open(RESULTS_PATH) as f:
        return json.load(f)


@unittest.skipUnless(DECAY_FILES_PRESENT,
                     "LR-decay GPT run files not present "
                     "(data/gpt_model_lrdecay.json / "
                     "benchmarks/gpt_results_lrdecay.json)")
class TestGPTLRDecayRun(unittest.TestCase):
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
        # Success bar vs the original run: clearly below 2.4438.
        self.assertLess(self.results["val_loss_final"], 2.4438)

    def test_continued_from_long_run(self):
        self.assertEqual(self.results["continued_from"]["steps"], 3250)
        self.assertEqual(self.results["continued_from"]["weights_file"],
                         "data/gpt_model_long.json")
        self.assertEqual(self.results["lr_schedule"]["kind"], "cosine")
        self.assertEqual(self.results["config"]["steps_total"],
                         3250 + self.results["config"]["steps_additional"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
