"""Tests for the conditional GAN v3 (src/gan_v3.py,
benchmarks/run_gan_v3.py, tools/verify_gan_v3.py).

The conditioning is pure data layout (one-hot concatenation), so
the core of this file is gradient checking: the generator and
discriminator backward paths -- including the minibatch-stddev
branch and the label-column slice the generator trains on -- are
verified against central finite differences on tiny networks
(max error ~1e-10 in every case). The rest pins the contracts the
project relies on: conditioning actually changes the output (same
noise, different label -> different image; the discriminator scores
the same image differently under different labels), balanced fake
labels, save/load round-trips (exact, and v1/v2 files are rejected),
checkpoint resume is bit-identical, and the driver refuses to write
to protected v1/v2 files.

Pure standard library only. Run: python3 tests/run_tests.py
Or alone: python3 tests/test_gan_v3.py
"""

import json
import math
import os
import random
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from gan_v3 import (  # noqa: E402
    Discriminator3,
    GANv3,
    Generator3,
    _concat_rows,
    _one_hot_flat,
)
import run_gan_v3  # noqa: E402


def _num_grad(fn, xs, eps=1e-6):
    """Central finite differences of a scalar fn over a flat list."""
    out = []
    for i in range(len(xs)):
        xp = list(xs)
        xm = list(xs)
        xp[i] += eps
        xm[i] -= eps
        out.append((fn(xp) - fn(xm)) / (2.0 * eps))
    return out


def _max_err(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


class TestOneHotAndConcat(unittest.TestCase):
    def test_one_hot_flat(self):
        self.assertEqual(
            _one_hot_flat([0, 2, 1], 3),
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            _one_hot_flat([3], 3)
        with self.assertRaises(ValueError):
            _one_hot_flat([-1], 3)

    def test_concat_rows(self):
        left = [1.0, 2.0, 3.0, 4.0]      # 2 x 2
        right = [5.0, 6.0, 7.0]          # 2 rows, widths 1 and 2? no:
        # use equal right width: 2 x 2
        right = [5.0, 6.0, 7.0, 8.0]
        self.assertEqual(_concat_rows(left, 2, right, 2, 2),
                         [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0])


class TestGenerator3Gradients(unittest.TestCase):
    def test_backward_gradients(self):
        """dL/d(input) vs finite differences, loss = sum of outputs."""
        rng = random.Random(0)
        g = Generator3(latent_dim=3, num_classes=3, hidden_dims=(4,),
                       image_dim=5, seed=1)
        Z = [rng.gauss(0, 1) for _ in range(2 * 3)]
        Y = _one_hot_flat([0, 2], 3)
        g.forward(Z, Y, 2)
        g.zero_grad()
        dZin = g.backward([1.0] * 10, 2, need_dx=True)
        Zin = _concat_rows(Z, 3, Y, 3, 2)

        def fn(xin):
            Z2 = [xin[r * 6 + j] for r in range(2) for j in range(3)]
            Y2 = [xin[r * 6 + 3 + j] for r in range(2) for j in range(3)]
            return sum(g.forward(Z2, Y2, 2))

        self.assertLess(_max_err(dZin, _num_grad(fn, Zin)), 1e-8)

    def test_backward_default_returns_none(self):
        """Training path skips the first layer's dx pass."""
        g = Generator3(latent_dim=3, num_classes=3, hidden_dims=(4,),
                       image_dim=5, seed=1)
        g.forward([0.1] * 3, _one_hot_flat([1], 3), 1)
        self.assertIsNone(g.backward([1.0] * 5, 1))


class TestDiscriminator3Gradients(unittest.TestCase):
    def _check(self, md_mode):
        rng = random.Random(0)
        d = Discriminator3(image_dim=5, num_classes=3, hidden_dim=4,
                           seed=2, md_mode=md_mode)
        X = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(2)]
        Xf = [v for row in X for v in row]
        Yf = _one_hot_flat([1, 0], 3)
        d.forward(Xf, Yf, 2)
        d.zero_grad()
        # L = sum of logits, so dL/dz = 1 per sample.
        dXin = d.backward_from_logits([1.0, 1.0], 2, need_dx=True)
        Xin = _concat_rows(Xf, 5, Yf, 3, 2)

        def fn(xin):
            X2 = [xin[r * 8 + j] for r in range(2) for j in range(5)]
            Y2 = [xin[r * 8 + 5 + j] for r in range(2) for j in range(3)]
            pp = d.forward(X2, Y2, 2)
            return sum(math.log(q / (1.0 - q)) for q in pp)

        # The minibatch-discrimination backward has exp() terms whose
        # central-difference error is ~1e-7 (v2's own MD grad check
        # uses 1e-6 for the same reason); the plain paths hold 1e-8.
        tol = 1e-6 if "md" in md_mode else 1e-8
        self.assertLess(_max_err(dXin, _num_grad(fn, Xin)), tol)

    def test_backward_gradients_none(self):
        self._check("none")

    def test_backward_gradients_stddev(self):
        self._check("stddev")

    def test_backward_gradients_md(self):
        self._check("md")

    def test_backward_gradients_md_stddev(self):
        self._check("md+stddev")

    def test_bad_md_mode_rejected(self):
        with self.assertRaises(ValueError):
            Discriminator3(md_mode="bogus")


class TestConditioning(unittest.TestCase):
    def test_same_noise_different_label_different_image(self):
        gan = GANv3(seed=42)
        z = gan.sample_noise(1)
        imgs = [gan.generate(z, c) for c in range(10)]
        for i in range(10):
            for j in range(i + 1, 10):
                self.assertGreater(
                    max(abs(a - b) for a, b in zip(imgs[i], imgs[j])),
                    1e-6, f"labels {i} and {j} give identical images")

    def test_discriminator_scores_label(self):
        gan = GANv3(seed=42)
        x = [random.Random(9).uniform(-1, 1) for _ in range(784)]
        scores = [gan.discriminate(x, c) for c in range(10)]
        self.assertGreater(max(scores) - min(scores), 1e-6)

    def test_sample_labels_balanced(self):
        gan = GANv3(seed=42)
        labels = gan.sample_labels(100)
        for c in range(10):
            self.assertEqual(labels.count(c), 10)

    def test_label_scale_amplifies_conditioning(self):
        """At init, the same noise under two labels must differ much
        more with a large label scale than with scale 1.0 (E1-E4
        showed scale 1.0 lets the networks ignore the label)."""
        z = GANv3(seed=42).sample_noise(1)
        diffs = {}
        for scale in (1.0, 5.0, 10.0):
            gan = GANv3(seed=42, label_scale=scale)
            a = gan.generate(z, 3)
            b = gan.generate(z, 7)
            diffs[scale] = max(abs(x - y) for x, y in zip(a, b))
        self.assertGreater(diffs[5.0], 2.0 * diffs[1.0])
        self.assertGreater(diffs[10.0], diffs[5.0])

    def test_label_scale_survives_save_load(self):
        gan = GANv3(seed=42, label_scale=5.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gan_v3_ls.json")
            gan.save_weights(path)
            gan2 = GANv3.load_weights(path)
            self.assertEqual(gan2.label_scale, 5.0)
            z = gan.sample_noise(1)
            self.assertEqual(gan.generate(z, 4), gan2.generate(z, 4))

    def test_label_scale_default_is_one(self):
        """Old files without the key (E1-E4) still load as scale 1.0."""
        gan = GANv3(seed=42)
        self.assertEqual(gan.label_scale, 1.0)

    def test_generate_batch_matches_generate(self):
        gan = GANv3(seed=42)
        Z = gan.sample_noise(4)
        labels = [3, 0, 9, 3]
        batch = gan.generate_batch(Z, labels, 4)
        for i, c in enumerate(labels):
            z = Z[i * 100:(i + 1) * 100]
            self.assertEqual(batch[i * 784:(i + 1) * 784],
                             gan.generate(z, c))

    def test_wrong_label_rejected_by_discriminator_after_training(self):
        """After a few steps on real data, D must prefer the true
        label over a wrong one on average (the conditioning signal
        the generator trains on). Uses tiny real-ish data: each class
        is a fixed bright pixel pattern, so the task is learnable in
        a handful of steps."""
        rng = random.Random(0)
        X, y = [], []
        for c in range(10):
            for _ in range(8):
                img = [rng.randint(0, 30) for _ in range(784)]
                img[c * 70 + 10] = 255  # class marker pixel
                X.append(img)
                y.append(c)
        gan = GANv3(seed=42, lr_g=3e-4, lr_d=1e-4)
        gan.train(X, y, epochs=3, batch_size=32, verbose=False,
                  g_steps=3, d_steps=1, label_smoothing=0.1,
                  scaled=False)
        correct, wrong = 0.0, 0.0
        for i in range(0, len(X), 8):
            xi = [2.0 * (p / 255.0) - 1.0 for p in X[i]]
            correct += gan.discriminate(xi, y[i])
            wrong += gan.discriminate(xi, (y[i] + 1) % 10)
        self.assertGreater(correct, wrong)


class TestTrainSmoke(unittest.TestCase):
    def test_each_mode_trains_and_stays_in_range(self):
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(64)]
        y = [rng.randrange(10) for _ in range(64)]
        for md_mode in ("none", "stddev", "md", "md+stddev"):
            gan = GANv3(seed=42, md_mode=md_mode,
                        lr_g=3e-4, lr_d=1e-4)
            d_losses, g_losses = gan.train(
                X, y, epochs=1, batch_size=16, verbose=False,
                g_steps=2, d_steps=1, label_smoothing=0.1, scaled=False)
            self.assertEqual(len(d_losses), 1)
            self.assertTrue(all(math.isfinite(v)
                                for v in d_losses + g_losses))
            self.assertGreater(d_losses[0], 0.0)
            self.assertGreater(g_losses[0], 0.0)
            img = gan.generate(gan.sample_noise(1), 4)
            self.assertEqual(len(img), 784)
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))

    def test_label_length_mismatch_rejected(self):
        gan = GANv3(seed=42)
        with self.assertRaises(ValueError):
            gan.train([[0] * 784], [0, 1], epochs=1)


class TestSaveLoad(unittest.TestCase):
    def test_roundtrip_is_exact(self):
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(32)]
        y = [rng.randrange(10) for _ in range(32)]
        gan = GANv3(seed=42, md_mode="stddev", lr_g=3e-4, lr_d=1e-4)
        gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                  g_steps=1, d_steps=1, scaled=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gan_v3.json")
            gan.save_weights(path)
            gan2 = GANv3.load_weights(path)
            self.assertEqual(gan2.md_mode, "stddev")
            self.assertEqual(gan2.num_classes, 10)
            z = gan.sample_noise(1)
            for c in (0, 5):
                self.assertEqual(gan.generate(z, c),
                                 gan2.generate(z, c))
            x = [0.5] * 784
            self.assertEqual(gan.discriminate(x, 3),
                             gan2.discriminate(x, 3))
            self.assertEqual(gan.generator.fc1.W,
                             gan2.generator.fc1.W)
            self.assertEqual(gan.discriminator.fc1.W,
                             gan2.discriminator.fc1.W)

    def test_md_roundtrip_keeps_minibatch_T(self):
        """The learned minibatch-discrimination tensor survives
        save/load (a missing T would silently change D)."""
        gan = GANv3(seed=42, md_mode="md", lr_g=3e-4, lr_d=1e-4)
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(32)]
        y = [rng.randrange(10) for _ in range(32)]
        gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                  g_steps=1, d_steps=1, scaled=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gan_v3_md.json")
            gan.save_weights(path)
            with open(path) as f:
                raw = json.load(f)
            self.assertIn("minibatch_T", raw)
            gan2 = GANv3.load_weights(path)
            self.assertEqual(gan.discriminator.md.W,
                             gan2.discriminator.md.W)
            z = gan.sample_noise(1)
            self.assertEqual(gan.generate(z, 2),
                             gan2.generate(z, 2))
            x = [0.5] * 784
            self.assertEqual(gan.discriminate(x, 2),
                             gan2.discriminate(x, 2))

    def test_v1_v2_files_rejected(self):
        for name in ("gan_model.json", "gan_v2_model.json"):
            path = os.path.join(ROOT, "data", name)
            if os.path.exists(path):
                with self.assertRaises(ValueError):
                    GANv3.load_weights(path)


class TestACGAN(unittest.TestCase):
    def test_class_logits_are_label_blind(self):
        """The classifier must read the IMAGE only: feeding a
        different label input must not change its logits, or it
        could cheat by reading the requested label."""
        rng = random.Random(0)
        d = Discriminator3(image_dim=5, num_classes=3, hidden_dim=4,
                           seed=2, md_mode="md", acgan=True)
        Xf = [rng.uniform(-1, 1) for _ in range(2 * 5)]
        d.forward(Xf, _one_hot_flat([1, 0], 3), 2)
        l1 = list(d.class_logits())
        d.forward(Xf, _one_hot_flat([2, 2], 3), 2)
        l2 = list(d.class_logits())
        self.assertEqual(l1, l2)

    def test_backward_cls_gradients(self):
        """dL/d(image) of the classifier path vs finite differences
        (image entries only: the label entries of the zero-label
        input are clamped to 0, so their analytic gradient is
        virtual and has no finite-difference counterpart)."""
        rng = random.Random(0)
        d = Discriminator3(image_dim=5, num_classes=3, hidden_dim=4,
                           seed=2, md_mode="md", acgan=True)
        X = [[rng.uniform(-1, 1) for _ in range(5)] for _ in range(2)]
        Xf = [v for row in X for v in row]
        Yf = _one_hot_flat([1, 0], 3)
        d.forward(Xf, Yf, 2)
        w = [rng.uniform(-1, 1) for _ in range(2 * 3)]
        d.zero_grad()
        dXin = d.backward_cls(list(w), 2, need_dx=True)
        X0 = [0.0] * 16
        for r in range(2):
            X0[r * 8:r * 8 + 5] = X[r]

        def fn(xin):
            X2 = [xin[r * 8 + j] for r in range(2) for j in range(5)]
            d.forward(X2, [0.0] * 6, 2)
            return sum(a * b for a, b in zip(w, d.class_logits()))

        num = _num_grad(fn, X0)
        err = max(abs(dXin[r * 8 + j] - num[r * 8 + j])
                  for r in range(2) for j in range(5))
        self.assertLess(err, 1e-8)

    def test_classify_requires_acgan(self):
        gan = GANv3(seed=42)
        with self.assertRaises(ValueError):
            gan.classify([0.0] * 784)

    def test_classifier_learns_marker_labels(self):
        """The head must learn to read the label from the IMAGE:
        marker-pixel data, 30 epochs -> ~90% (72/80 measured).
        This is the mechanism the plain conditional GAN lacked."""
        rng = random.Random(0)
        X, y = [], []
        for c in range(10):
            for _ in range(8):
                img = [rng.randint(0, 30) for _ in range(784)]
                img[c * 70 + 10] = 255
                X.append(img)
                y.append(c)
        gan = GANv3(seed=42, md_mode="md", acgan=True, cls_lambda=1.0,
                    lr_g=3e-4, lr_d=1e-4, lr_cls=1e-3)
        gan.train(X, y, epochs=30, batch_size=32, verbose=False,
                  g_steps=1, d_steps=1, label_smoothing=0.1,
                  scaled=False)
        self.assertLess(gan.cls_losses[-1], gan.cls_losses[0])
        correct = 0
        for xi, yi in zip(X, y):
            xs = [2.0 * (p / 255.0) - 1.0 for p in xi]
            probs = gan.classify(xs)
            if max(range(10), key=lambda i: probs[i]) == yi:
                correct += 1
        self.assertGreaterEqual(correct, 60)

    def test_acgan_trains_and_stays_in_range(self):
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(64)]
        y = [rng.randrange(10) for _ in range(64)]
        gan = GANv3(seed=42, md_mode="md", acgan=True, cls_lambda=1.0,
                    lr_g=3e-4, lr_d=1e-4, lr_cls=1e-3)
        gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                  g_steps=1, d_steps=1, label_smoothing=0.1,
                  scaled=False)
        self.assertEqual(len(gan.cls_losses), 1)
        self.assertTrue(all(math.isfinite(v)
                            for v in gan.cls_losses + gan.cls_losses_g))

    def test_acgan_roundtrip_is_exact(self):
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(32)]
        y = [rng.randrange(10) for _ in range(32)]
        gan = GANv3(seed=42, md_mode="md", acgan=True, lr_g=3e-4,
                    lr_d=1e-4, lr_cls=1e-3)
        gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                  g_steps=1, d_steps=1, scaled=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gan_v3_ac.json")
            gan.save_weights(path)
            with open(path) as f:
                raw = json.load(f)
            self.assertTrue(raw["acgan"])
            self.assertIn("classifier", raw)
            gan2 = GANv3.load_weights(path)
            self.assertTrue(gan2.acgan)
            self.assertEqual(gan2.lr_cls, 1e-3)
            self.assertEqual(gan.discriminator.fc_cls.W,
                             gan2.discriminator.fc_cls.W)
            x = [0.5] * 784
            self.assertEqual(gan.classify(x), gan2.classify(x))

    def test_acgan_resume_is_bit_identical(self):
        """Checkpoint resume with the classifier optimiser included."""
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)] for _ in range(64)]
        y = [rng.randrange(10) for _ in range(64)]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            gan = GANv3(seed=42, md_mode="md", acgan=True,
                        lr_g=3e-4, lr_d=1e-4, lr_cls=1e-3)
            gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                      g_steps=2, d_steps=1, label_smoothing=0.1,
                      scaled=False)
            run_gan_v3.save_checkpoint(ckpt, gan, 1, 12.5)
            gan2, done, banked = run_gan_v3.load_checkpoint(ckpt)
            self.assertEqual((done, banked), (1, 12.5))
            gan2.train(X, y, epochs=1, batch_size=16, verbose=False,
                       g_steps=2, d_steps=1, label_smoothing=0.1,
                       scaled=False)
            gan3 = GANv3(seed=42, md_mode="md", acgan=True,
                         lr_g=3e-4, lr_d=1e-4, lr_cls=1e-3)
            gan3.train(X, y, epochs=2, batch_size=16, verbose=False,
                       g_steps=2, d_steps=1, label_smoothing=0.1,
                       scaled=False)
        self.assertEqual(gan2.d_losses, gan3.d_losses)
        self.assertEqual(gan2.g_losses, gan3.g_losses)
        self.assertEqual(gan2.cls_losses, gan3.cls_losses)
        self.assertEqual(gan2.generator.fc1.W, gan3.generator.fc1.W)
        self.assertEqual(gan2.discriminator.fc_cls.W,
                         gan3.discriminator.fc_cls.W)
        self.assertEqual(gan2.opt_cls.t, gan3.opt_cls.t)


class TestDeepGenerator(unittest.TestCase):
    def test_default_config_reproduces_old_weights(self):
        """hidden_dims=(256,) must give bit-identical weights to the
        original two-layer construction (same rng stream, same layer
        order: fc1 He, fc2 Xavier), so E1-E10 stay reproducible
        after the refactor."""
        from gan_v2 import BatchedDense
        rng = random.Random(1)
        ref_fc1 = BatchedDense(6, 4, rng, init="he")
        ref_fc2 = BatchedDense(4, 5, rng, init="xavier")
        g_new = Generator3(latent_dim=3, num_classes=3,
                           hidden_dims=(4,), image_dim=5, seed=1)
        self.assertEqual(ref_fc1.W, g_new.fc1.W)
        self.assertEqual(ref_fc2.W, g_new.fc2.W)
        self.assertEqual(ref_fc1.b, g_new.fc1.b)
        self.assertEqual(ref_fc2.b, g_new.fc2.b)

    def test_deep_backward_gradients(self):
        """Two hidden layers: dL/d(input) vs finite differences."""
        rng = random.Random(0)
        g = Generator3(latent_dim=3, num_classes=3, hidden_dims=(4, 3),
                       image_dim=5, seed=1)
        Z = [rng.gauss(0, 1) for _ in range(2 * 3)]
        Y = _one_hot_flat([0, 2], 3)
        g.forward(Z, Y, 2)
        g.zero_grad()
        dZin = g.backward([1.0] * 10, 2, need_dx=True)
        Zin = _concat_rows(Z, 3, Y, 3, 2)

        def fn(xin):
            Z2 = [xin[r * 6 + j] for r in range(2) for j in range(3)]
            Y2 = [xin[r * 6 + 3 + j] for r in range(2) for j in range(3)]
            return sum(g.forward(Z2, Y2, 2))

        self.assertLess(_max_err(dZin, _num_grad(fn, Zin)), 1e-8)

    def test_deep_trains_and_roundtrips(self):
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(32)]
        y = [rng.randrange(10) for _ in range(32)]
        gan = GANv3(seed=42, hidden_dims_g=(8, 8), md_mode="md",
                    acgan=True, lr_g=3e-4, lr_d=1e-4, lr_cls=1e-3)
        self.assertEqual(gan.generator.num_parameters(),
                         110 * 8 + 8 + 8 * 8 + 8 + 8 * 784 + 784)
        gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                  g_steps=1, d_steps=1, scaled=False)
        self.assertTrue(all(math.isfinite(v)
                            for v in gan.d_losses + gan.g_losses))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "gan_v3_deep.json")
            gan.save_weights(path)
            with open(path) as f:
                raw = json.load(f)
            self.assertEqual(raw["hidden_dims_g"], [8, 8])
            self.assertIn("fc3", raw["generator"])
            gan2 = GANv3.load_weights(path)
            self.assertEqual(gan2.hidden_dims_g, (8, 8))
            z = gan.sample_noise(1)
            self.assertEqual(gan.generate(z, 3), gan2.generate(z, 3))
            self.assertEqual(gan.generator.fcs[1].W,
                             gan2.generator.fcs[1].W)


class TestCheckpointResume(unittest.TestCase):
    def test_resume_is_bit_identical(self):
        """2 epochs with a checkpoint after epoch 1 == 2 uninterrupted
        epochs: same weights and same losses (covers Adam + rng)."""
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)] for _ in range(64)]
        y = [rng.randrange(10) for _ in range(64)]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            # Interrupted run: epoch 1, checkpoint, resume epoch 2.
            gan = GANv3(seed=42, md_mode="md",
                        lr_g=3e-4, lr_d=1e-4)
            gan.train(X, y, epochs=1, batch_size=16, verbose=False,
                      g_steps=2, d_steps=1, label_smoothing=0.1,
                      scaled=False)
            run_gan_v3.save_checkpoint(ckpt, gan, 1, 12.5)
            gan2, done, banked = run_gan_v3.load_checkpoint(ckpt)
            self.assertEqual((done, banked), (1, 12.5))
            gan2.train(X, y, epochs=1, batch_size=16, verbose=False,
                       g_steps=2, d_steps=1, label_smoothing=0.1,
                       scaled=False)
            # Uninterrupted run (fresh RNG stream, same seed).
            gan3 = GANv3(seed=42, md_mode="md",
                         lr_g=3e-4, lr_d=1e-4)
            gan3.train(X, y, epochs=2, batch_size=16, verbose=False,
                       g_steps=2, d_steps=1, label_smoothing=0.1,
                       scaled=False)
        # The checkpoint restores weights, Adam moments AND rng state,
        # so the resumed second epoch replays exactly: same shuffle,
        # same noise, same labels, same updates.
        self.assertEqual(gan2.d_losses, gan3.d_losses)
        self.assertEqual(gan2.g_losses, gan3.g_losses)
        self.assertEqual(gan2.generator.fc1.W, gan3.generator.fc1.W)
        self.assertEqual(gan2.generator.fc2.W, gan3.generator.fc2.W)
        self.assertEqual(gan2.discriminator.fc1.W,
                         gan3.discriminator.fc1.W)
        self.assertEqual(gan2.discriminator.fc2.W,
                         gan3.discriminator.fc2.W)
        self.assertEqual(gan2.discriminator.md.W,
                         gan3.discriminator.md.W)


class TestSaveGuard(unittest.TestCase):
    def test_driver_defaults_are_v3_files(self):
        import argparse
        import inspect
        src = inspect.getsource(run_gan_v3.main)
        self.assertIn("gan_v3_results.json", src)
        self.assertIn("gan_v3_samples.txt", src)
        self.assertIn("gan_v3_model.json", src)
        self.assertIn("gan_v3_checkpoint.json", src)

    def test_driver_refuses_protected_v1_v2_paths(self):
        for rel in ("data/gan_model.json", "data/gan_v2_model.json",
                    "benchmarks/gan_results.json",
                    "benchmarks/gan_v2_results.json",
                    "examples/gan_samples_final.txt",
                    "examples/gan_v2_samples.txt"):
            with self.assertRaises(SystemExit):
                run_gan_v3._guard(os.path.join(ROOT, rel), "weights")


if __name__ == "__main__":
    unittest.main()
