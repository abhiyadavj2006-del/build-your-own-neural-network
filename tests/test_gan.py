"""Tests for the vanilla GAN (src/gan.py).

Run with:  python3 tests/run_tests.py
Or alone:  python3 tests/test_gan.py
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))

from gan import GAN, Generator, Discriminator, LeakyReLU  # noqa: E402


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
