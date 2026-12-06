"""tests/test_gan_v4.py -- grad checks + smoke test for the DCGAN (v4).

The batched conv layer is hand-rolled (im2col + C matmul), so its
gradients are verified three ways, the same discipline as
tests/test_gan_v2.py:
  1. forward() matches layers.Conv2D (the slow reference) exactly;
  2. backward() gradients match central finite differences;
  3. one full D step + one full G step run and produce finite losses.

Pure standard library only. Run: python3 tests/run_tests.py
Or alone: python3 tests/test_gan_v4.py
"""

import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from gan_v4 import BatchedConv2D, GANv4, Upsample2D  # noqa: E402
from layers import Conv2D  # noqa: E402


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


class TestConvForward(unittest.TestCase):
    def test_forward_matches_reference(self):
        rng = random.Random(0)
        for (C, F, H, W, stride) in ((1, 2, 5, 5, 1), (2, 3, 6, 5, 2),
                                     (3, 2, 7, 7, 1)):
            conv = BatchedConv2D(C, F, 3, stride=stride, seed=1)
            ref = Conv2D(C, F, 3, stride=stride, padding="same", seed=1)
            # same weights in both: flat (F, C*9) -> nested [F][C][3][3]
            ref.W = [[[[conv.W[f * C * 9 + c * 9 + u * 3 + v]
                        for v in range(3)] for u in range(3)]
                      for c in range(C)] for f in range(F)]
            ref.b = list(conv.b)
            X = [rng.uniform(-1, 1) for _ in range(C * H * W)]
            got = conv.forward(X, 1, C, H, W)
            OH = -(-H // stride)
            OW = -(-W // stride)
            x3d = [[[X[(c * H + h) * W + w] for w in range(W)]
                    for h in range(H)] for c in range(C)]
            want3d = ref.forward(x3d)
            want = [want3d[f][i][j] for f in range(F)
                    for i in range(OH) for j in range(OW)]
            self.assertEqual(len(got), len(want))
            err = max(abs(a - b) for a, b in zip(got, want))
            self.assertLess(err, 1e-9,
                            f"forward mismatch C={C} F={F} s={stride}: {err}")


class TestConvBackward(unittest.TestCase):
    def test_backward_matches_finite_differences(self):
        rng = random.Random(1)
        for (C, F, H, W, stride) in ((2, 2, 5, 5, 1), (1, 2, 6, 6, 2)):
            conv = BatchedConv2D(C, F, 3, stride=stride, seed=2)
            OH = -(-H // stride)
            OW = -(-W // stride)
            X = [rng.uniform(-1, 1) for _ in range(C * H * W)]
            w_out = [rng.uniform(-1, 1) for _ in range(F * OH * OW)]

            def loss_fn(x):
                out = conv.forward(list(x), 1, C, H, W)
                return sum(o * w for o, w in zip(out, w_out))

            # analytic dL/dX
            conv.forward(list(X), 1, C, H, W)
            conv.zero_grad()
            dX = conv.backward(list(w_out), 1)
            num_dX = _numeric_grad(loss_fn, list(X))
            err_x = max(abs(a - b) for a, b in zip(dX, num_dX))
            self.assertLess(err_x, 1e-5, f"dX mismatch s={stride}: {err_x}")

            # analytic dL/dW (grad_W after the same backward)
            saved_W = list(conv.W)

            def loss_w(w):
                conv.W = list(w)
                return loss_fn(X)

            num_dW = _numeric_grad(loss_w, list(saved_W))
            conv.W = saved_W
            err_w = max(abs(a - b) for a, b in zip(conv.grad_W, num_dW))
            self.assertLess(err_w, 1e-5, f"dW mismatch s={stride}: {err_w}")


class TestUpsample(unittest.TestCase):
    def test_roundtrip(self):
        rng = random.Random(2)
        B, C, H, W = 2, 3, 4, 5
        X = [rng.uniform(-1, 1) for _ in range(B * C * H * W)]
        up = Upsample2D.forward(X, B, C, H, W)
        self.assertEqual(len(up), B * C * 2 * H * 2 * W)
        # every source pixel appears 4 times in the output
        for b in range(B):
            for c in range(C):
                for h in range(H):
                    for w in range(W):
                        v = X[((b * C + c) * H + h) * W + w]
                        for dh in (0, 1):
                            for dw in (0, 1):
                                got = up[((b * C + c) * 2 * H + 2 * h + dh)
                                         * 2 * W + 2 * w + dw]
                                self.assertEqual(got, v)
        # backward: gradient of sum(up) is 4 per input pixel
        dX = Upsample2D.backward([1.0] * len(up), B, C, H, W)
        self.assertTrue(all(v == 4.0 for v in dX))


class TestGeneratorBackward(unittest.TestCase):
    def test_generator_dz_matches_finite_differences(self):
        """dL/dz through the whole generator (fc -> up -> conv -> up
        -> conv -> conv -> tanh) vs central finite differences. This
        is the check that catches a wrong layer order in backward()
        -- a per-layer conv check cannot see it."""
        rng = random.Random(4)
        gan = GANv4(seed=42)
        z = [rng.gauss(0.0, 1.0) for _ in range(gan.latent_dim)]
        w_out = [rng.uniform(-1, 1) for _ in range(784)]

        def loss_fn(zv):
            img = gan.generate(list(zv))
            return sum(o * w for o, w in zip(img, w_out))

        # analytic dL/dz: forward_cache, then backward with dL/d(img)
        img = gan.generate(list(z))
        gan.generator.zero_grad()
        dz = gan.generator.backward(list(w_out), 1)
        num = _numeric_grad(loss_fn, list(z))
        err = max(abs(a - b) for a, b in zip(dz, num))
        self.assertLess(err, 1e-5, f"generator dL/dz mismatch: {err}")


class TestTrainingStep(unittest.TestCase):
    def test_one_epoch_finite(self):
        rng = random.Random(3)
        gan = GANv4(seed=42)
        X = [[rng.randint(0, 255) for _ in range(784)] for _ in range(64)]
        d, g = gan.train(X, epochs=1, batch_size=32, verbose=False)
        self.assertEqual(len(d), 1)
        self.assertEqual(len(g), 1)
        self.assertTrue(math.isfinite(d[0]) and math.isfinite(g[0]))
        self.assertTrue(0.0 < d[0] < 5.0 and 0.0 < g[0] < 5.0, (d, g))
        # generate one image: 784 values in [-1, 1]
        img = gan.generate(gan.sample_noise(1)[0])
        self.assertEqual(len(img), 784)
        self.assertTrue(all(-1.0 <= v <= 1.0 for v in img))

    def test_save_load_roundtrip(self):
        gan = GANv4(seed=7)
        z = gan.sample_noise(1)[0]
        before = gan.generate(z)
        path = "/tmp/gan_v4_roundtrip.json"
        gan.save_weights(path)
        gan2 = GANv4.load_weights(path)
        after = gan2.generate(z)
        err = max(abs(a - b) for a, b in zip(before, after))
        self.assertEqual(err, 0.0)


if __name__ == "__main__":
    unittest.main()
