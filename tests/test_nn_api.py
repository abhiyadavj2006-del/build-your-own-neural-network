#!/usr/bin/env python3
"""Tests for the easy API (src/nn.py): one unified interface for
every task -- MLP classification + regression, CNN image
classification, tiny-GPT text, GAN image generation, the
pre-trained model registry, and the dataset loaders.

Fast on purpose: no full training runs. The CNN test trains 1 epoch
on 8 images, the GPT test trains 2 steps on one sentence, the GAN
test never trains at all (it generates from the local/HF-only
gan weights, skipping visibly when data/gan_model.json is absent
-- those weights are NOT shipped in the repo).
The numbers the shipped models must hit are the measured ones from
benchmarks/*.json, with thresholds set below them.

Pure standard library only, except one CIFAR test that imports numpy
when available and skips when numpy is not installed.
Run: python3 tests/test_nn_api.py
(or: python3 tests/run_tests.py)
"""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from nn import (CNN, MLP, Text, ImageGen, ImageGenV6, Words,  # noqa: E402
                list_models, load, load_cifar10, load_fashion,
                load_mnist, show_image)
from nn import MODEL_REGISTRY  # noqa: E402

XOR_X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
XOR_Y = [0, 1, 1, 0]


class TestMLPClassification(unittest.TestCase):
    def test_xor_three_lines(self):
        """The literal 3-line usage from the README solves XOR 4/4."""
        m = MLP([2, 4, 1])
        m.fit(XOR_X, XOR_Y)
        self.assertEqual(m.predict(XOR_X), [0, 1, 1, 0])
        self.assertEqual(m.score(XOR_X, XOR_Y), 1.0)

    def test_predict_single_vs_batch(self):
        m = MLP([2, 4, 1])
        m.fit(XOR_X, XOR_Y)
        self.assertEqual(m.predict([0.0, 1.0]), 1)
        self.assertEqual(m.predict([[0.0, 1.0], [1.0, 1.0]]), [1, 0])
        proba = m.predict_proba([0.0, 1.0])
        self.assertEqual(len(proba), 1)
        self.assertGreater(proba[0], 0.5)
        batch_proba = m.predict_proba(XOR_X)
        self.assertEqual(len(batch_proba), 4)

    def test_one_hot_labels_accepted(self):
        m = MLP([2, 4, 1])
        m.fit(XOR_X, [[0.0], [1.0], [1.0], [0.0]])
        self.assertEqual(m.predict(XOR_X), [0, 1, 1, 0])

    def test_multiclass(self):
        # Three well-separated blobs in 2-D, one-hot vs label input.
        X = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1],
             [5.0, 5.0], [5.1, 5.0], [5.0, 5.1],
             [0.0, 5.0], [0.1, 5.0], [0.0, 5.1]]
        y = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        m = MLP([2, 8, 3], hidden="relu")
        m.fit(X, y, epochs=500, lr=0.1)
        self.assertEqual(m.score(X, y), 1.0)

    def test_save_load_round_trip(self):
        m = MLP([2, 4, 1])
        m.fit(XOR_X, XOR_Y)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "xor.json")
            m.save(path)
            m2 = MLP.load(path)
        self.assertEqual(m2.predict(XOR_X), m.predict(XOR_X))
        self.assertEqual(m2.sizes, [2, 4, 1])

    def test_linear_activation_exists(self):
        """The 'linear' output (added for regression) constructs and
        runs; it must not disturb the existing activations."""
        from neuralnet import NeuralNetwork
        net = NeuralNetwork([2, 2, 1], hidden="tanh", output="linear",
                            loss="mse")
        out = net.forward([0.5, -0.5])
        self.assertEqual(len(out), 1)
        self.assertIsInstance(out[0], float)


class TestMLPRegression(unittest.TestCase):
    def test_line(self):
        X = [[i / 19.0] for i in range(20)]
        y = [2.0 * (i / 19.0) + 1.0 for i in range(20)]
        r = MLP([1, 16, 1], task="regression")
        r.fit(X, y)
        self.assertGreater(r.score(X, y), 0.99)
        self.assertAlmostEqual(r.predict([0.5]), 2.0, places=1)
        self.assertEqual(len(r.predict(X)), 20)

    def test_bad_task_rejected(self):
        with self.assertRaises(ValueError):
            MLP([2, 4, 1], task="clustering")


class TestCNN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Xtr, cls.ytr, cls.Xte, cls.yte = load_mnist(n_train=8,
                                                        n_test=5)

    def test_tiny_fit_and_predict(self):
        c = CNN()
        history = c.fit(self.Xtr, self.ytr, epochs=1)
        self.assertEqual(len(history), 1)
        self.assertLess(history[0], 3.0)  # loss starts near ln(10)
        preds = c.predict(self.Xte)
        self.assertEqual(len(preds), 5)
        self.assertTrue(all(0 <= p <= 9 for p in preds))
        self.assertIsInstance(c.predict(self.Xte[0]), int)
        proba = c.predict_proba(self.Xte[0])
        self.assertEqual(len(proba), 10)
        self.assertAlmostEqual(sum(proba), 1.0, places=5)

    def test_3d_input_accepted(self):
        c = CNN()
        img3d = c._prepare(self.Xte[0])
        self.assertEqual(len(img3d), 1)
        self.assertEqual(len(img3d[0]), 14)
        pred_flat = c.predict(self.Xte[0])
        pred_3d = c.predict(img3d)
        self.assertEqual(pred_flat, pred_3d)

    def test_cifar_shape(self):
        c = CNN(num_classes=10, channels=3, size=32)
        self.assertEqual(c.flat_size, 8 * 7 * 7)
        self.assertIn("downscale 16x16", c.summary())
        self.assertIn("3x32x32", c.summary())

    def test_bad_image_rejected(self):
        c = CNN()
        with self.assertRaises(ValueError):
            c.predict([0.0] * 100)  # not a 784-pixel image

    def test_save_load_round_trip(self):
        c = CNN()
        c.fit(self.Xtr, self.ytr, epochs=1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cnn.json")
            c.save(path)
            c2 = CNN.load(path)
        self.assertEqual(c2.predict(self.Xte), c.predict(self.Xte))
        self.assertEqual((c2.channels, c2.size), (1, 28))

    def test_load_shipped_mnist_cnn(self):
        c = CNN.load(os.path.join(ROOT, "data", "cnn_model.json"))
        self.assertEqual(c.predict(self.Xte[0]), self.yte[0])
        self.assertGreater(c.score(self.Xte, self.yte), 0.5)

    def test_load_shipped_cifar_cnn_shape(self):
        c = CNN.load(os.path.join(ROOT, "data", "cifar10_model.json"))
        self.assertEqual((c.channels, c.size), (3, 32))
        self.assertEqual(c.num_classes, 10)
        self.assertEqual(c.class_names[3], "cat")


class TestText(unittest.TestCase):
    def test_tiny_fit_and_generate(self):
        text = ("To be, or not to be, that is the question. "
                "Whether tis nobler in the mind to suffer.")
        t = Text(text)
        history = t.fit(steps=2)
        self.assertLess(history["val_loss_final"],
                        history["val_loss_initial"] + 1.0)
        out = t.generate("To be", n_new=20, temperature=0)
        self.assertTrue(out.startswith("To be"))
        self.assertEqual(len(out), len("To be") + 20)

    def test_short_text_rejected(self):
        t = Text("Too short.")
        with self.assertRaises(ValueError):
            t.fit(steps=1)

    def test_no_text_rejected(self):
        with self.assertRaises(ValueError):
            Text()

    def test_save_load_round_trip(self):
        text = ("To be, or not to be, that is the question. "
                "Whether tis nobler in the mind to suffer.")
        t = Text(text)
        t.fit(steps=2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "text.json")
            t.save(path)
            t2 = Text.load(path)
        self.assertEqual(
            t2.generate("To be", n_new=20, temperature=0),
            t.generate("To be", n_new=20, temperature=0))

    def test_load_shipped_gpt(self):
        t = Text.load(os.path.join(ROOT, "data", "gpt_model_300.json"))
        out = t.generate("To be, or not to be", n_new=20, temperature=0)
        self.assertTrue(out.startswith("To be, or not to be"))
        self.assertEqual(len(out), len("To be, or not to be") + 20)


class TestImageGen(unittest.TestCase):
    def test_generate_and_discriminate(self):
        g = ImageGen()
        imgs = g.generate(n=2, seed=7)
        self.assertEqual(len(imgs), 2)
        for img in imgs:
            self.assertEqual(len(img), 784)
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))
            score = g.discriminate(img)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
        # Same seed -> same images (reproducible).
        again = g.generate(n=2, seed=7)
        self.assertEqual(imgs, again)

    def test_save_load_round_trip(self):
        g = ImageGen()
        img = g.generate(n=1, seed=3)[0]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "gan.json")
            g.save(path)
            g2 = ImageGen.load(path)
        self.assertAlmostEqual(g2.discriminate(img),
                               g.discriminate(img), places=9)

    @unittest.skipUnless(
        os.path.exists(os.path.join(ROOT, "data", "gan_model.json")),
        "data/gan_model.json is gitignored/local-only (HF-hosted)")
    def test_load_shipped_gan(self):
        g = ImageGen.load(os.path.join(ROOT, "data", "gan_model.json"))
        img = g.generate(n=1, seed=1)[0]
        self.assertEqual(len(img), 784)


class TestRegistry(unittest.TestCase):
    def test_list_models(self):
        rows = list_models()
        names = [r["name"] for r in rows]
        for ready in ("mnist", "mnist-cnn", "digit-cnn", "fashion",
                      "fashion-cnn", "cifar10", "gpt", "gan", "letters",
                      "words", "gpt-long", "gpt-lrdecay", "gpt-longrun",
                      "gan-v2", "gan-v6"):
            self.assertIn(ready, names)
        ready_rows = [r for r in rows if r["status"] == "ready"]
        self.assertEqual(len(ready_rows), 15)
        pending_rows = [r for r in rows if r["status"] == "pending"]
        self.assertEqual(pending_rows, [])

    def test_load_ready_models(self):
        # All 15 registry entries are load-checked here. Only
        # "gan" (v1) is conditional: its weights
        # (data/gan_model.json) are gitignored/local-only
        # (HF-hosted), so in a fresh clone that one entry is
        # skipped -- visibly, as a subTest -- while every other
        # ready model below is still load-checked. When the file
        # is present all 15 entries are checked; the whole test
        # never skips. ("gpt-longrun"/"gan-v6" load from the
        # in-repo demo JS weights, so no local raw JSON is
        # needed. "gan-v2"'s weights + src/gan_v2.py -- also a
        # "gan-v6" need -- ship in this repo, so a fresh clone
        # load-checks 14 of 15 entries and skips only "gan".)
        checked = []
        self.assertIsInstance(load("mnist"), MLP)
        checked.append("mnist")
        self.assertIsInstance(load("mnist-cnn"), CNN)
        checked.append("mnist-cnn")
        self.assertIsInstance(load("digit-cnn"), CNN)
        checked.append("digit-cnn")
        self.assertIsInstance(load("fashion"), MLP)
        checked.append("fashion")
        self.assertIsInstance(load("fashion-cnn"), CNN)
        checked.append("fashion-cnn")
        self.assertIsInstance(load("cifar10"), CNN)
        checked.append("cifar10")
        self.assertIsInstance(load("letters"), CNN)
        checked.append("letters")
        self.assertIsInstance(load("gpt"), Text)
        checked.append("gpt")
        with self.subTest(model="gan"):
            if not os.path.exists(os.path.join(
                    ROOT, "data", "gan_model.json")):
                self.skipTest(
                    "data/gan_model.json is gitignored/local-only "
                    "(HF-hosted); 'gan' (v1) not checked, other "
                    "ready models still are")
            self.assertIsInstance(load("gan"), ImageGen)
            checked.append("gan")
        self.assertIsInstance(load("gpt-long"), Text)
        checked.append("gpt-long")
        self.assertIsInstance(load("gpt-lrdecay"), Text)
        checked.append("gpt-lrdecay")
        self.assertIsInstance(load("gpt-longrun"), Text)
        checked.append("gpt-longrun")
        self.assertIsInstance(load("gan-v2"), ImageGen)
        checked.append("gan-v2")
        self.assertIsInstance(load("gan-v6"), ImageGenV6)
        checked.append("gan-v6")
        self.assertIsInstance(load("words"), Words)
        checked.append("words")
        print(f"\n  test_load_ready_models checked "
              f"{len(checked)}/15 ready models: "
              f"{', '.join(checked)}")

    def test_load_letters_predicts_letter(self):
        m = load("letters")
        name = m.predict_name([[0.0] * 784])[0]
        self.assertEqual(len(name), 1)
        self.assertIn(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.assertIn(m.predict([[0.0] * 784])[0], range(26))

    def test_load_mnist_predicts(self):
        _, _, Xte, yte = load_mnist(n_test=5)
        m = load("mnist")
        # The shipped MLP takes raw 784-pixel rows (it downscales).
        self.assertEqual(m.predict(Xte[0]), yte[0])
        self.assertEqual(len(m.predict(Xte[:5])), 5)

    def test_load_gpt_long_is_the_long_model(self):
        # 3,250 steps, not the 300-step model: its val loss is the
        # recorded 1.9131, not 2.4438 (recomputed from the weights
        # here on the same 8 val batches, seed 43).
        from gpt import CharTokenizer, evaluate, load_corpus  # noqa: E402
        t = load("gpt-long")
        text = load_corpus(os.path.join(ROOT, "data",
                                        "tiny_shakespeare.txt"))
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        val_ids = data[int(0.9 * len(data)):]
        val = evaluate(t.model, val_ids, 8, t.model.block_size,
                       seed=43)
        self.assertAlmostEqual(val, 1.9131, delta=0.01)

    def test_load_gpt_lrdecay_is_the_decayed_model(self):
        # 5,250 steps (LR-decay continuation of the 3,250-step model),
        # not the long model: its val loss is the recorded 1.7238,
        # not 1.9131 (recomputed from the weights here on the same
        # 8 val batches, seed 43).
        from gpt import CharTokenizer, evaluate, load_corpus  # noqa: E402
        t = load("gpt-lrdecay")
        text = load_corpus(os.path.join(ROOT, "data",
                                        "tiny_shakespeare.txt"))
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        val_ids = data[int(0.9 * len(data)):]
        val = evaluate(t.model, val_ids, 8, t.model.block_size,
                       seed=43)
        self.assertAlmostEqual(val, 1.7238, delta=0.01)

    @unittest.skipUnless(
        os.path.exists(os.path.join(
            ROOT, "demo", "gpt_longrun_weights.js")),
        "gpt-longrun weights ship in-repo as "
        "demo/gpt_longrun_weights.js (raw JSON kept local)")
    def test_load_gpt_longrun_is_the_longrun_model(self):
        # 15,000 total steps on the full corpus, best-val weights at
        # step 14,250: val loss is the recorded 1.6178, not the
        # LR-decay model's 1.7238 (recomputed from the weights here
        # on the same 8 val batches, seed 43).
        from gpt import CharTokenizer, evaluate, load_corpus  # noqa: E402
        t = load("gpt-longrun")
        self.assertIsInstance(t, Text)
        text = load_corpus(os.path.join(ROOT, "data",
                                        "tiny_shakespeare.txt"))
        tok = CharTokenizer.from_text(text)
        data = tok.encode(text)
        val_ids = data[int(0.9 * len(data)):]
        val = evaluate(t.model, val_ids, 8, t.model.block_size,
                       seed=43)
        self.assertAlmostEqual(val, 1.6178, delta=0.01)

    def test_load_gan_v2_generates_but_draws_no_digits(self):
        # The v2 generator loads through the v2 reader (the v1
        # reader rejects its 1x264 discriminator) and generates
        # 784-pixel images -- but the registry must never claim it
        # draws real digits.
        g = load("gan-v2")
        img = g.generate(n=1, seed=1)[0]
        self.assertEqual(len(img), 784)
        self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))
        entry = MODEL_REGISTRY["gan-v2"]
        self.assertIn("negative result", entry["measured"])
        self.assertNotIn("real digit", entry["measured"].lower()
                         .replace("no recognisable digits", ""))

    def test_load_words_pipeline(self):
        w = load("words")
        # Empty canvas -> no word, not a crash.
        self.assertEqual(w.predict([[0] * 56 for _ in range(28)]), "")
        # A pipeline has nothing to train.
        with self.assertRaises(NotImplementedError):
            w.fit([], [])

    @unittest.skipUnless(
        os.path.exists(os.path.join(
            ROOT, "data", "emnist",
            "emnist-letters-test-images-idx3-ubyte.gz"))
        and os.path.exists(os.path.join(
            ROOT, "data", "emnist",
            "emnist-letters-test-labels-idx1-ubyte.gz")),
        "EMNIST test files not present (data/emnist/, gitignored)")
    def test_load_words_reads_a_word_end_to_end(self):
        # One real synthetic word ("AND", seed 7) through the
        # registry-loaded pipeline. Word reading is honestly
        # unreliable (50.0%), so this pins the pipeline shape --
        # 3 segments, 3 capital letters -- not a lucky exact read.
        import random  # noqa: E402
        from wordrec import (LETTERS, compose_word,  # noqa: E402
                             load_emnist_test)
        x_test, y_test = load_emnist_test()
        pools = {}
        for im, y in zip(x_test, y_test):
            pools.setdefault(y, []).append(im)
        images = [pools[LETTERS.index(c)].pop() for c in "AND"]
        strip, width, _ = compose_word(images, random.Random(7),
                                       gap_lo=2, gap_hi=6)
        w = load("words")
        word, letters, segments = w.predict_detail(strip, width=width)
        self.assertEqual(len(segments), 3)
        self.assertEqual(len(word), 3)
        self.assertTrue(all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                            for c in word))
        self.assertEqual(len(letters), 3)

    def test_load_pending_raises_not_pretends(self):
        # No entry is pending today (all 15 ready), but the
        # mechanism must still refuse instead of pretending: flip
        # one entry to pending, check load() raises, restore it.
        entry = MODEL_REGISTRY["gan-v2"]
        saved = dict(entry)
        try:
            entry["status"] = "pending"
            entry["note"] = "test-only pending flip"
            with self.assertRaises(RuntimeError):
                load("gan-v2")
        finally:
            entry.clear()
            entry.update(saved)
        self.assertIsInstance(load("gan-v2"), ImageGen)

    def test_load_unknown_lists_names(self):
        with self.assertRaises(ValueError) as cm:
            load("nope")
        self.assertIn("mnist", str(cm.exception))

    def test_load_missing_file_is_honest(self):
        with self.assertRaises(FileNotFoundError):
            MLP.load(os.path.join(ROOT, "data", "does-not-exist.json"))


class TestDatasets(unittest.TestCase):
    def test_load_mnist(self):
        Xtr, ytr, Xte, yte = load_mnist(n_train=10, n_test=5)
        self.assertEqual(len(Xtr), 10)
        self.assertEqual(len(Xtr[0]), 784)
        self.assertEqual(ytr[:10], [5, 0, 4, 1, 9, 2, 1, 3, 1, 4])
        self.assertEqual(len(Xte), 5)

    def test_load_fashion(self):
        Xtr, ytr, Xte, yte = load_fashion(n_train=10, n_test=5)
        self.assertEqual(len(Xtr), 10)
        self.assertEqual(len(Xtr[0]), 784)
        self.assertTrue(all(0 <= v <= 9 for v in ytr))

    def test_load_cifar10(self):
        try:
            import numpy  # noqa: F401 -- needed to unpickle batches
        except ImportError:
            self.skipTest("numpy not installed (CIFAR batches need it "
                          "to unpickle; see benchmarks/run_cifar10.py)")
        Xtr, ytr, Xte, yte, names = load_cifar10(n_train=10, n_test=5)
        self.assertEqual(len(Xtr), 10)
        self.assertEqual(len(Xtr[0]), 3072)
        self.assertEqual(names[3], "cat")

    def test_show_image(self):
        _, _, Xte, _ = load_mnist(n_test=1)
        art = show_image([v / 255.0 for v in Xte[0]])
        self.assertEqual(len(art.splitlines()), 28)
        self.assertIn("#", art)


if __name__ == "__main__":
    unittest.main()
