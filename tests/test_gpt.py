"""Unit tests for the character-level GPT in src/gpt.py.

Covers the tokenizer roundtrip, a training run that must decrease the
loss, generation length / vocabulary membership, and a weights
save/load roundtrip. The tests use a deliberately tiny model
(1 layer, 16-dim, 16-token context) on a small slice of the corpus
so the whole file runs in seconds.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_gpt.py
"""

import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gpt import Adam, CharTokenizer, GPT, evaluate, random_batch  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
CORPUS_PATH = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")

# Fallback text (Shakespeare, public domain) if the corpus file is absent.
FALLBACK_TEXT = (
    "To be, or not to be, that is the question:\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles\n"
    "And by opposing end them.\n"
)


def _corpus_text():
    if os.path.exists(CORPUS_PATH):
        with open(CORPUS_PATH, encoding="utf-8") as f:
            return f.read()
    return FALLBACK_TEXT


def _tiny_model(tok):
    """A miniature GPT: fast enough for unit tests."""
    return GPT(tok.vocab_size, n_layer=1, n_embd=16, n_head=2,
               block_size=16, d_ff=64, seed=42)


class TestCharTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        text = _corpus_text()
        tok = CharTokenizer.from_text(text)
        sample = text[100:400]
        self.assertEqual(tok.decode(tok.encode(sample)), sample)

    def test_vocab_is_sorted_unique_chars(self):
        text = _corpus_text()
        tok = CharTokenizer.from_text(text)
        self.assertEqual(tok.chars, sorted(set(text)))
        self.assertEqual(tok.vocab_size, len(tok.chars))
        for i, c in enumerate(tok.chars):
            self.assertEqual(tok.stoi[c], i)
            self.assertEqual(tok.itos[i], c)

    def test_unknown_char_raises(self):
        tok = CharTokenizer("abc")
        with self.assertRaises(ValueError):
            tok.encode("xyz")

    def test_to_from_dict(self):
        tok = CharTokenizer.from_text(_corpus_text())
        tok2 = CharTokenizer.from_dict(tok.to_dict())
        self.assertEqual(tok2.chars, tok.chars)
        self.assertEqual(tok2.vocab_size, tok.vocab_size)


class TestGPTForward(unittest.TestCase):
    def test_logits_shape(self):
        tok = CharTokenizer.from_text(_corpus_text())
        model = _tiny_model(tok)
        ids = tok.encode("To be, or not")
        logits = model.forward(ids)
        self.assertEqual(len(logits), len(ids))
        for row in logits:
            self.assertEqual(len(row), tok.vocab_size)

    def test_too_long_raises(self):
        tok = CharTokenizer.from_text(_corpus_text())
        model = _tiny_model(tok)
        with self.assertRaises(ValueError):
            model.forward([0] * (model.block_size + 1))

    def test_num_parameters(self):
        tok = CharTokenizer.from_text(_corpus_text())
        model = _tiny_model(tok)
        # tok_emb (V*16) + 1 block (attn 4*16*16, FFN 64*16 + 64*16,
        # ln1/ln2 4*16) + ln_f (2*16) + head (V*16 + V)
        V = tok.vocab_size
        expected = V * 16 + (4 * 16 * 16 + 64 * 16 + 64 + 64 * 16 + 16
                             + 4 * 16) + 2 * 16 + V * 16 + V
        self.assertEqual(model.num_parameters(), expected)


class TestGPTTraining(unittest.TestCase):
    def test_training_decreases_loss(self):
        text = _corpus_text()[:4000]
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        model = _tiny_model(tok)
        opt = Adam(lr=0.01)
        batch = random_batch(data, 2, 16, random.Random(7))
        initial = sum(model.loss_and_dlogits(ids, model.forward(ids))[0]
                      for ids in batch) / len(batch)
        for _ in range(8):
            step_batch = random_batch(data, 2, 16, random.Random(1234))
            model.train_step(step_batch, opt, clip=1.0)
        final = sum(model.loss_and_dlogits(ids, model.forward(ids))[0]
                    for ids in batch) / len(batch)
        self.assertLess(final, initial,
                        f"loss did not decrease: {initial:.4f} -> {final:.4f}")

    def test_evaluate_matches_loss(self):
        text = _corpus_text()[:4000]
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        model = _tiny_model(tok)
        val = evaluate(model, data, 3, 16, seed=5)
        self.assertGreater(val, 0.0)
        self.assertLess(val, 20.0)  # sanity: finite, near ln(vocab)


class TestGPTGeneration(unittest.TestCase):
    def test_generation_length_and_vocab(self):
        text = _corpus_text()
        tok = CharTokenizer.from_text(text)
        model = _tiny_model(tok)
        prompt = "To be"
        ids = model.generate(tok.encode(prompt), 40, temperature=1.0,
                             top_k=10, seed=1)
        self.assertEqual(len(ids), len(prompt) + 40)
        generated = tok.decode(ids)
        self.assertTrue(generated.startswith(prompt))
        self.assertTrue(all(c in tok.stoi for c in generated))

    def test_greedy_generation_is_deterministic(self):
        text = _corpus_text()
        tok = CharTokenizer.from_text(text)
        model = _tiny_model(tok)
        prompt_ids = tok.encode("To be")
        first = model.generate(prompt_ids, 20, temperature=0, seed=1)
        second = model.generate(prompt_ids, 20, temperature=0, seed=99)
        self.assertEqual(first, second)


class TestGPTWeights(unittest.TestCase):
    def test_save_load_roundtrip(self):
        tok = CharTokenizer.from_text(_corpus_text())
        model = _tiny_model(tok)
        with tempfile.NamedTemporaryFile("w", suffix=".json",
                                         delete=False) as f:
            path = f.name
        try:
            model.save(path)
            with open(path) as f:
                saved = json.load(f)
            self.assertEqual(saved["config"]["n_layer"], 1)
            self.assertEqual(saved["config"]["n_embd"], 16)
            model2 = GPT.load(path)
            ids = tok.encode("To be, or not")
            out1 = model.forward(ids)
            out2 = model2.forward(ids)
            for r1, r2 in zip(out1, out2):
                for a, b in zip(r1, r2):
                    self.assertAlmostEqual(a, b, places=9)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
