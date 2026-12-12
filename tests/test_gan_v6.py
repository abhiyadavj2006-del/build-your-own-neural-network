"""tests/test_gan_v6.py -- tests for the DCGAN v6 feature-matching GAN.

v6 replaces the falsified v5 CE critic term with ONE new mechanism:
per-class feature matching on the frozen digit CNN's 64-dim hidden
representation. The generator loss adds fm_weight * MSE(features
(fake), mu_target), where mu_target is the mean hidden-feature
vector of REAL images of the target digit. These tests pin down
the new mechanism:

  1. the feature extractor returns 64-dim vectors and the
     centroids are 10 distinct 64-dim vectors from real data;
  2. the feature-matching gradient (through downscale + CNN)
     matches central finite differences;
  3. the FM term's gradient through the whole conditional
     generator matches central finite differences (catches a wrong
     chain through the conditioning, the downscale or the
     (t+1)/2 mapping);
  4. the critic weights are bit-identical after real training
     steps with the FM term on (frozen means frozen);
  5. a tiny training run produces finite losses and records FM
     losses per epoch.

Pure standard library only. Run: python3 tests/run_tests.py
Or alone: python3 tests/test_gan_v6.py
"""

import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

from gan_v6 import (FEATURE_DIM, GANv6, compute_class_centroids,  # noqa: E402
                    downscale_14_to_28_grad, downscale_28_to_14)
from run_gan import load_mnist_npz  # noqa: E402

MODEL_JSON = os.path.join(ROOT, "data", "cnn_digit_model.json")


def _numeric_grad(fn, xs, eps=1e-6):
    grads = []
    for i in range(len(xs)):
        orig = xs[i]
        xs[i] = orig + eps
        fp = fn(xs)
        xs[i] = orig - eps
        fm = fn(xs)
        xs[i] = orig
        grads.append((fp - fm) / (2 * eps))
    return grads


class TestCentroids(unittest.TestCase):
    def test_centroids_from_real_data(self):
        x_train, y_train, _, _ = load_mnist_npz()
        gan = GANv6(seed=42, fm_weight=0.1)
        centroids, counts = compute_class_centroids(
            gan.critic, x_train[:2000], y_train[:2000])
        self.assertEqual(len(centroids), 10)
        self.assertTrue(all(len(mu) == FEATURE_DIM for mu in centroids))
        self.assertTrue(all(c > 100 for c in counts),
                        f"per-class counts too small: {counts}")
        # Centroids must be distinct: the mechanism only works if
        # different digits live in different parts of feature space.
        def dist(a, b):
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        dmin = min(dist(centroids[i], centroids[j])
                   for i in range(10) for j in range(i + 1, 10))
        print(f"\n  min pairwise centroid distance: {dmin:.3f}")
        self.assertGreater(dmin, 0.5,
                           "class centroids are too close together")
        # Feature magnitudes: ReLU hidden activations, O(1)-ish.
        mag = sum(abs(v) for mu in centroids for v in mu) / (10 * 64)
        print(f"  mean |feature| over centroids: {mag:.3f}")
        self.assertTrue(0.05 < mag < 50.0, mag)


class TestFeatureGradient(unittest.TestCase):
    def test_feature_loss_and_grad_matches_finite_differences(self):
        """dMSE/d(img28) through downscale + frozen CNN vs central
        finite differences, on 24 random pixels."""
        rng = random.Random(5)
        gan = GANv6(seed=42, fm_weight=0.1)
        mu = [rng.uniform(0.0, 2.0) for _ in range(FEATURE_DIM)]
        img = [rng.uniform(-1.0, 1.0) for _ in range(784)]

        def loss_fn(im):
            x01 = [(v + 1.0) / 2.0 for v in im]
            x14 = downscale_28_to_14(x01)
            loss, _ = gan.critic.feature_loss_and_grad(x14, mu)
            return loss

        x01 = [(v + 1.0) / 2.0 for v in img]
        x14 = downscale_28_to_14(x01)
        _, dx14 = gan.critic.feature_loss_and_grad(x14, mu)
        analytic = [0.5 * g for g in downscale_14_to_28_grad(dx14)]
        pixels = rng.sample(range(784), 24)
        num = _numeric_grad(loss_fn, list(img))
        err = max(abs(analytic[i] - num[i]) for i in pixels)
        print(f"\n  FM grad check: max |analytic - numeric| over "
              f"24 pixels: {err:.2e}")
        self.assertLess(err, 1e-5, f"FM gradient mismatch: {err}")


class TestFMThroughGenerator(unittest.TestCase):
    def test_fm_loss_grad_dz_matches_finite_differences(self):
        """d(FM MSE)/dz through the whole conditional generator vs
        central finite differences."""
        rng = random.Random(6)
        gan = GANv6(seed=42, fm_weight=0.1)
        mu = [rng.uniform(0.0, 2.0) for _ in range(FEATURE_DIM)]
        z = [rng.gauss(0.0, 1.0) for _ in range(gan.latent_dim)]
        target = 7

        def loss_fn(zv):
            img = gan.generate(list(zv), target=target)
            x01 = [(v + 1.0) / 2.0 for v in img]
            loss, _ = gan.critic.feature_loss_and_grad(
                downscale_28_to_14(x01), mu)
            return loss

        img = gan.generate(list(z), target=target)
        x01 = [(v + 1.0) / 2.0 for v in img]
        _, dx14 = gan.critic.feature_loss_and_grad(
            downscale_28_to_14(x01), mu)
        grad_x = [0.5 * g
                  for g in downscale_14_to_28_grad(dx14)]
        gan.generator.zero_grad()
        dz = gan.generator.backward(grad_x, 1)
        dz = dz[:gan.latent_dim]
        num = _numeric_grad(loss_fn, list(z))
        err = max(abs(a - b) for a, b in zip(dz, num))
        print(f"\n  FM-through-generator grad check: "
              f"max |analytic - numeric|: {err:.2e}")
        self.assertLess(err, 1e-5, f"FM dL/dz mismatch: {err}")


class TestCriticStaysFrozen(unittest.TestCase):
    def test_weights_bit_identical_after_training(self):
        rng = random.Random(7)
        gan = GANv6(seed=42, fm_weight=0.1)
        x_train, y_train, _, _ = load_mnist_npz()
        centroids, _ = compute_class_centroids(
            gan.critic, x_train[:2000], y_train[:2000])
        gan.set_centroids(centroids)
        before = gan.critic._weights_snapshot()
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(64)]
        d, g = gan.train(X, epochs=1, batch_size=32, verbose=False)
        self.assertEqual(len(d), 1)
        self.assertEqual(len(g), 1)
        self.assertEqual(len(gan.fm_losses), 1)
        self.assertTrue(math.isfinite(gan.fm_losses[0]))
        self.assertTrue(0.0 < gan.fm_losses[0] < 1000.0,
                        gan.fm_losses)
        self.assertTrue(gan.critic.weights_unchanged(),
                        "frozen critic weights moved during training")
        self.assertEqual(gan.critic._weights_snapshot(), before)
        # ... while the generator DID move (training actually ran).
        self.assertTrue(any(
            abs(a - b) > 0.0
            for a, b in zip(gan.generator.fc1.W,
                            GANv6(seed=42).generator.fc1.W)))


class TestTrainingSmoke(unittest.TestCase):
    def test_one_epoch_finite_with_fm(self):
        rng = random.Random(8)
        gan = GANv6(seed=42, fm_weight=0.1)
        x_train, y_train, _, _ = load_mnist_npz()
        centroids, _ = compute_class_centroids(
            gan.critic, x_train[:2000], y_train[:2000])
        gan.set_centroids(centroids)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(64)]
        d, g = gan.train(X, epochs=1, batch_size=32, verbose=False)
        self.assertEqual(len(d), 1)
        self.assertEqual(len(g), 1)
        self.assertTrue(math.isfinite(d[0]) and math.isfinite(g[0]))
        self.assertTrue(0.0 < d[0] < 5.0 and 0.0 < g[0] < 5.0, (d, g))
        for target in range(10):
            img = gan.generate(gan.sample_noise(1)[0], target=target)
            self.assertEqual(len(img), 784)
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))

    def test_callback_sees_fm_losses_live(self):
        """Regression: the per-epoch callback (as the driver uses
        it) must see fm_losses already populated -- it reads them
        DURING train(), before train() returns. A copy made after
        train() returns crashed the v6 pilot at the end of
        epoch 1 (IndexError on fm_losses[-1])."""
        rng = random.Random(9)
        gan = GANv6(seed=42, fm_weight=0.1)
        x_train, y_train, _, _ = load_mnist_npz()
        centroids, _ = compute_class_centroids(
            gan.critic, x_train[:2000], y_train[:2000])
        gan.set_centroids(centroids)
        X = [[rng.randint(0, 255) for _ in range(784)]
             for _ in range(64)]
        seen = []

        def cb(epoch, g):
            seen.append(list(g.fm_losses))

        gan.train(X, epochs=1, batch_size=32, verbose=False,
                  callback=cb)
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(seen[0]), 1)
        self.assertTrue(math.isfinite(seen[0][0]))

    def test_save_load_roundtrip(self):
        gan = GANv6(seed=7, fm_weight=0.1)
        z = gan.sample_noise(1)[0]
        before = gan.generate(z, target=4)
        path = "/tmp/gan_v6_roundtrip.json"
        gan.save_weights(path)
        gan2 = GANv6.load_weights(path)
        after = gan2.generate(z, target=4)
        err = max(abs(a - b) for a, b in zip(before, after))
        self.assertEqual(err, 0.0)
        self.assertEqual(gan2.fm_weight, 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
