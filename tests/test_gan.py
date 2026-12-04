"""Tests for the vanilla GAN (src/gan.py).

Run with:  python3 tests/run_tests.py
Or alone:  python3 tests/test_gan.py
"""

import json
import math
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "benchmarks"))

from gan import GAN, Generator, Discriminator, LeakyReLU  # noqa: E402
import run_gan  # noqa: E402  (MNIST loader + scale_to_tanh; main-guarded)


class TestLeakyReLU(unittest.TestCase):
    def test_forward_positive_and_negative(self):
        act = LeakyReLU(alpha=0.2)
        out = act.forward([2.0, -3.0, 0.0])
        for got, want in zip(out, [2.0, -0.6, 0.0]):
            self.assertAlmostEqual(got, want)

    def test_backward_slope_is_1_above_0_and_alpha_below(self):
        act = LeakyReLU(alpha=0.2)
        act.forward([2.0, -3.0, 0.0])
        grad = act.backward([1.0, 1.0, 1.0])
        self.assertEqual(grad, [1.0, 0.2, 0.2])


class TestGenerator(unittest.TestCase):
    def test_output_shape_and_tanh_range(self):
        """Generator output: 784 values, all inside [-1, 1] (tanh)."""
        gen = Generator()  # default 100 -> 256 -> 784
        rng = random.Random(0)
        for _ in range(3):
            z = [rng.gauss(0.0, 1.0) for _ in range(100)]
            out = gen.forward(z)
            self.assertEqual(len(out), 784)
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in out),
                            "tanh output left [-1, 1]")
            self.assertTrue(all(math.isfinite(v) for v in out))

    def test_different_noise_gives_different_images(self):
        gen = Generator()
        a = gen.forward([0.5] * 100)
        b = gen.forward([-0.5] * 100)
        self.assertNotEqual(a, b)

    def test_parameter_count(self):
        gen = Generator()
        # (100*256 + 256) + (256*784 + 784) = 227,344
        self.assertEqual(gen.num_parameters(), 227344)


class TestDiscriminator(unittest.TestCase):
    def test_output_is_a_probability(self):
        """Discriminator output: a single value in [0, 1] (sigmoid)."""
        disc = Discriminator()  # default 784 -> 256 -> 1
        rng = random.Random(0)
        # all-black image, all-white image, and a random image in [-1, 1]
        for img in ([-1.0] * 784, [1.0] * 784,
                    [rng.uniform(-1.0, 1.0) for _ in range(784)]):
            p = disc.forward(img)[0]
            self.assertEqual(len(disc.forward(img)), 1)
            self.assertTrue(0.0 <= p <= 1.0,
                            f"sigmoid output {p} left [0, 1]")
            self.assertTrue(math.isfinite(p))

    def test_parameter_count(self):
        disc = Discriminator()
        # (784*256 + 256) + (256*1 + 1) = 201,217
        self.assertEqual(disc.num_parameters(), 201217)


class TestGANTrainingStep(unittest.TestCase):
    def _tiny_gan(self):
        # Small hidden size keeps the test fast; image size stays 784
        # so the test still exercises the real MNIST-shaped pipeline.
        return GAN(latent_dim=8, hidden_dim=16, image_dim=784, seed=1)

    def _tiny_data(self, n=8):
        rng = random.Random(7)
        return [[rng.uniform(-1.0, 1.0) for _ in range(784)]
                for _ in range(n)]

    def test_one_training_step_runs_and_updates_weights(self):
        """One D step + one G step: no error, finite losses, weights move."""
        gan = self._tiny_gan()
        X = self._tiny_data()
        before_g = [row[:] for row in gan.generator.fc1.W]
        before_d = [row[:] for row in gan.discriminator.fc1.W]
        d_losses, g_losses = gan.train(X, epochs=1, batch_size=4,
                                       verbose=False)
        self.assertEqual(len(d_losses), 1)
        self.assertEqual(len(g_losses), 1)
        self.assertTrue(math.isfinite(d_losses[0]) and d_losses[0] > 0.0)
        self.assertTrue(math.isfinite(g_losses[0]) and g_losses[0] > 0.0)
        self.assertNotEqual(gan.generator.fc1.W, before_g,
                            "generator weights did not move")
        self.assertNotEqual(gan.discriminator.fc1.W, before_d,
                            "discriminator weights did not move")

    def test_losses_are_recorded_per_epoch(self):
        gan = self._tiny_gan()
        X = self._tiny_data(n=8)
        gan.train(X, epochs=2, batch_size=4, verbose=False)
        self.assertEqual(len(gan.d_losses), 2)
        self.assertEqual(len(gan.g_losses), 2)

    def test_generate_and_discriminate_after_training(self):
        gan = self._tiny_gan()
        X = self._tiny_data(n=8)
        gan.train(X, epochs=1, batch_size=4, verbose=False)
        img = gan.generate(gan.sample_noise(1)[0])
        self.assertEqual(len(img), 784)
        self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))
        p = gan.discriminate(img)
        self.assertTrue(0.0 <= p <= 1.0)

    def test_default_size_gan_trains_one_batch(self):
        """The full-size GAN (100 -> 256 -> 784) runs one batch end to end."""
        gan = GAN(seed=1)  # default sizes
        self.assertEqual(gan.num_parameters(), 227344 + 201217)
        rng = random.Random(3)
        X = [[rng.uniform(-1.0, 1.0) for _ in range(784)]
             for _ in range(4)]
        d_losses, g_losses = gan.train(X, epochs=1, batch_size=4,
                                       verbose=False)
        self.assertTrue(math.isfinite(d_losses[0]))
        self.assertTrue(math.isfinite(g_losses[0]))


class TestGANBalanceKnobs(unittest.TestCase):
    """The train() balance knobs: label smoothing, g/d steps, per-net lr,
    and the JSON weights round-trip (src/gan.py). All small, fast and
    deterministic (fixed seeds, tiny hidden size)."""

    def _tiny_gan(self, **kw):
        return GAN(latent_dim=8, hidden_dim=16, image_dim=784, seed=1, **kw)

    def _tiny_data(self, n=8):
        rng = random.Random(7)
        return [[rng.uniform(-1.0, 1.0) for _ in range(784)]
                for _ in range(n)]

    def test_label_smoothing_changes_d_loss(self):
        """Same seed, same data: smoothing 0.1 must change the D loss.

        The only difference between the two runs is the D step's
        real-image target (1.0 vs 0.9), so the per-epoch D loss has to
        differ -- the G step's fool target stays 1.0 in both.
        """
        X = self._tiny_data()
        d_plain, _ = self._tiny_gan().train(
            X, epochs=1, batch_size=4, verbose=False, label_smoothing=0.0)
        d_smooth, _ = self._tiny_gan().train(
            X, epochs=1, batch_size=4, verbose=False, label_smoothing=0.1)
        self.assertTrue(math.isfinite(d_smooth[0]) and d_smooth[0] > 0.0)
        self.assertNotEqual(d_plain[0], d_smooth[0],
                            "label smoothing did not change the D loss")

    def test_g_steps_two_runs_and_records_losses(self):
        """g_steps=2: two G steps per D step, per-epoch losses recorded."""
        gan = self._tiny_gan()
        d_losses, g_losses = gan.train(
            self._tiny_data(), epochs=1, batch_size=4, verbose=False,
            g_steps=2)
        self.assertEqual(len(d_losses), 1)
        self.assertEqual(len(g_losses), 1)
        self.assertTrue(math.isfinite(d_losses[0])
                        and math.isfinite(g_losses[0]))

    def test_d_steps_two_runs_and_records_losses(self):
        """d_steps=2: two D steps per G step, per-epoch losses recorded."""
        gan = self._tiny_gan()
        d_losses, g_losses = gan.train(
            self._tiny_data(), epochs=1, batch_size=4, verbose=False,
            d_steps=2)
        self.assertEqual(len(d_losses), 1)
        self.assertEqual(len(g_losses), 1)
        self.assertTrue(math.isfinite(d_losses[0])
                        and math.isfinite(g_losses[0]))

    def test_separate_learning_rates_accepted_and_stored(self):
        """lr_g != lr_d is accepted on the constructor and on train()."""
        gan = self._tiny_gan(lr_g=1e-3, lr_d=5e-4)
        self.assertEqual(gan.lr_g, 1e-3)
        self.assertEqual(gan.lr_d, 5e-4)
        self.assertEqual(gan.opt_g.lr, 1e-3)
        self.assertEqual(gan.opt_d.lr, 5e-4)
        # train() kwargs are accepted too (and fall back to the
        # constructor rates when omitted)
        d_losses, g_losses = gan.train(
            self._tiny_data(), epochs=1, batch_size=4, verbose=False,
            lr_g=2e-3, lr_d=2e-4)
        self.assertTrue(math.isfinite(d_losses[0])
                        and math.isfinite(g_losses[0]))
        # constructor default: both rates fall back to lr
        plain = self._tiny_gan()
        self.assertEqual(plain.lr_g, plain.lr)
        self.assertEqual(plain.lr_d, plain.lr)

    def test_weights_save_load_roundtrip(self):
        """save_weights/load_weights: reloaded GAN scores identically."""
        gan = self._tiny_gan()
        gan.train(self._tiny_data(), epochs=1, batch_size=4, verbose=False)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "gan_weights.json")
            gan.save_weights(path)
            reloaded = GAN.load_weights(path)
        self.assertEqual(reloaded.latent_dim, gan.latent_dim)
        self.assertEqual(reloaded.hidden_dim, gan.hidden_dim)
        rng = random.Random(11)
        for _ in range(3):
            x = [rng.uniform(-1.0, 1.0) for _ in range(784)]
            self.assertEqual(gan.discriminate(x),
                             reloaded.discriminate(x))
            z = [rng.gauss(0.0, 1.0) for _ in range(8)]
            self.assertEqual(gan.generate(z), reloaded.generate(z))


class TestGANVerifyFromWeights(unittest.TestCase):
    """Saved-weights verification: the shipped final GAN weights
    (data/gan_model.json) re-score to the eval metrics recorded in
    benchmarks/gan_results.json. Standalone version with the full
    reasoning: tools/verify_gan.py.

    The real side is deterministic (same 200 held-out test images,
    seed 42) and must match EXACTLY. The fake side uses a fresh noise
    draw -- the saved weights carry no RNG state, so the benchmark's
    own eval fakes (drawn after 12 epochs of training) cannot be
    replayed -- and is therefore checked with loose bounds, not
    exact equality. Training losses cannot be re-derived from
    weights alone and are not checked here.
    """

    @classmethod
    def setUpClass(cls):
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo, "benchmarks",
                               "gan_results.json")) as f:
            cls.claimed = json.load(f)
        cls.gan = GAN.load_weights(os.path.join(repo, "data",
                                                "gan_model.json"))
        x_train, _y_train, x_test, _y_test = run_gan.load_mnist_npz()
        rng = random.Random(cls.claimed["seed"])
        train_idx = list(range(len(x_train)))
        rng.shuffle(train_idx)
        train_idx = train_idx[:cls.claimed["train_subset"]]
        test_idx = list(range(len(x_test)))
        rng.shuffle(test_idx)
        test_idx = test_idx[:cls.claimed["eval_n"]]
        cls.x_real = [run_gan.scale_to_tanh(x_test[i]) for i in test_idx]
        cls.d_real = [cls.gan.discriminate(x) for x in cls.x_real]
        fakes = [cls.gan.generate(z)
                 for z in cls.gan.sample_noise(cls.claimed["eval_n"])]
        cls.d_fake = [cls.gan.discriminate(x) for x in fakes]

    def test_saved_weights_reproduce_d_real_exactly(self):
        """D(real) on the 200 held-out images: exact match to the
        recorded value, and the same fraction called real."""
        mean = sum(self.d_real) / len(self.d_real)
        self.assertAlmostEqual(
            mean, self.claimed["discriminator_mean_p_real_on_real"],
            places=9, msg="D(real) from saved weights != recorded value")
        called_real = sum(1 for p in self.d_real if p >= 0.5) / len(self.d_real)
        self.assertAlmostEqual(
            called_real, self.claimed["fraction_real_called_real"],
            places=9)

    def test_saved_weights_still_fool_discriminator_on_fresh_noise(self):
        """Fresh 200-noise draw: the saved generator must still fool
        the saved discriminator most of the time (recorded 85%; the
        independent re-check measured 86% on its own fresh draw).
        Bounds are deliberately loose -- only the real side can be
        exact, the fake side depends on the noise draw."""
        mean_fake = sum(self.d_fake) / len(self.d_fake)
        fool = sum(1 for p in self.d_fake if p >= 0.5) / len(self.d_fake)
        self.assertGreaterEqual(fool, 0.70,
                                f"fool rate {fool:.2f} collapsed below 0.70")
        self.assertTrue(0.5 <= mean_fake <= 0.85,
                        f"D(fake) mean {mean_fake:.3f} outside [0.5, 0.85]")


if __name__ == "__main__":
    unittest.main(verbosity=2)
