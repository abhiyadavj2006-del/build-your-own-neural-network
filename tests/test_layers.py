"""Unit + gradient-check tests for the advanced layers in layers.py.

Gradient checks compare the analytic gradient from backward() against a
central finite difference of the loss. Tolerance is 1e-4 on the largest
absolute error over every scalar parameter (and, where it applies, the
input). All shapes are kept small so the checks stay fast.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_layers.py
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from layers import BatchNorm, Conv2D, Dropout, MaxPool2D, ResidualBlock  # noqa: E402


# ---------------------------------------------------------------------------
# Gradient-check helpers (central finite differences)
# ---------------------------------------------------------------------------

def _leaves(struct):
    """Yield (path, value) for every scalar inside nested lists."""
    if isinstance(struct, list):
        for i, v in enumerate(struct):
            for path, val in _leaves(v):
                yield [i] + path, val
    else:
        yield [], struct


def _get(struct, path):
    for p in path:
        struct = struct[p]
    return struct


def _set(struct, path, value):
    for p in path[:-1]:
        struct = struct[p]
    struct[path[-1]] = value


def check_grads(test, loss_fn, param_grad_pairs, eps=1e-5, tol=1e-4):
    """Check analytic gradients against finite differences.

    loss_fn(): scalar loss; re-runs forward() each call. Each pair is
    (parameter, analytic gradient) as nested lists of the same shape.
    Returns the largest absolute error found.
    """
    max_err = 0.0
    worst = None
    for param, grad in param_grad_pairs:
        for path, analytic in _leaves(grad):
            old = _get(param, path)
            _set(param, path, old + eps)
            loss_plus = loss_fn()
            _set(param, path, old - eps)
            loss_minus = loss_fn()
            _set(param, path, old)
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            err = abs(numeric - analytic)
            if err > max_err:
                max_err = err
                worst = (path, analytic, numeric)
    test.assertLess(max_err, tol,
                    f"gradient check failed (max err {max_err:.2e}, "
                    f"worst {worst})")
    return max_err


def rand_3d(rng, c, h, w, lo=-1.0, hi=1.0):
    return [[[rng.uniform(lo, hi) for _ in range(w)]
             for _ in range(h)] for _ in range(c)]


def sum_sq_3d(out):
    return sum(v * v for ch in out for row in ch for v in row)


def grad_sum_sq_3d(out):
    return [[[2.0 * v for v in row] for row in ch] for ch in out]


# ---------------------------------------------------------------------------
# Conv2D
# ---------------------------------------------------------------------------

class TestConv2D(unittest.TestCase):
    def test_forward_known_values(self):
        conv = Conv2D(1, 1, 2, seed=1)
        conv.W = [[[[1.0, 0.0], [0.0, -1.0]]]]
        conv.b = [0.0]
        x = [[[1.0, 2.0, 3.0],
              [4.0, 5.0, 6.0],
              [7.0, 8.0, 9.0]]]
        out = conv.forward(x)
        # each 2x2 window: top-left - bottom-right
        self.assertEqual(out, [[[-4.0, -4.0], [-4.0, -4.0]]])

    def test_forward_shapes(self):
        rng = random.Random(0)
        x = rand_3d(rng, 2, 5, 5)
        conv = Conv2D(2, 3, 3, stride=1, padding="valid", seed=1)
        out = conv.forward(x)
        self.assertEqual((len(out), len(out[0]), len(out[0][0])), (3, 3, 3))
        conv_same = Conv2D(2, 3, 3, stride=1, padding="same", seed=1)
        out = conv_same.forward(x)
        self.assertEqual((len(out), len(out[0]), len(out[0][0])), (3, 5, 5))
        conv_s2 = Conv2D(2, 3, 3, stride=2, padding="same", seed=1)
        out = conv_s2.forward(x)
        self.assertEqual((len(out), len(out[0]), len(out[0][0])), (3, 3, 3))
        conv_s2v = Conv2D(2, 3, 3, stride=2, padding="valid", seed=1)
        out = conv_s2v.forward(x)
        self.assertEqual((len(out), len(out[0]), len(out[0][0])), (3, 2, 2))

    def test_forward_bias(self):
        conv = Conv2D(1, 1, 1, seed=1)
        conv.W = [[[[2.0]]]]
        conv.b = [5.0]
        self.assertEqual(conv.forward([[[3.0]]]), [[[11.0]]])

    def test_bad_padding(self):
        with self.assertRaises(ValueError):
            Conv2D(1, 1, 3, padding="circular")

    def test_grad_check_valid(self):
        rng = random.Random(7)
        x = rand_3d(rng, 2, 4, 4)
        conv = Conv2D(2, 2, 3, stride=1, padding="valid", seed=3)

        def loss_fn():
            return sum_sq_3d(conv.forward(x))

        out = conv.forward(x)
        conv.zero_grad()
        dx = conv.backward(grad_sum_sq_3d(out))
        check_grads(self, loss_fn, [(conv.W, conv.grad_w),
                                     (conv.b, conv.grad_b),
                                     (x, dx)])

    def test_grad_check_same_stride2(self):
        rng = random.Random(11)
        x = rand_3d(rng, 2, 5, 5)
        conv = Conv2D(2, 2, 3, stride=2, padding="same", seed=5)

        def loss_fn():
            return sum_sq_3d(conv.forward(x))

        out = conv.forward(x)
        conv.zero_grad()
        dx = conv.backward(grad_sum_sq_3d(out))
        check_grads(self, loss_fn, [(conv.W, conv.grad_w),
                                     (conv.b, conv.grad_b),
                                     (x, dx)])

    def test_determinism_same_seed(self):
        a = Conv2D(2, 3, 3, seed=9)
        b = Conv2D(2, 3, 3, seed=9)
        self.assertEqual(a.W, b.W)
        c = Conv2D(2, 3, 3, seed=10)
        self.assertNotEqual(a.W, c.W)


# ---------------------------------------------------------------------------
# MaxPool2D
# ---------------------------------------------------------------------------

class TestMaxPool2D(unittest.TestCase):
    def test_forward_known_values(self):
        pool = MaxPool2D(2)
        x = [[[1.0, 3.0, 0.0, 2.0],
              [2.0, 4.0, 5.0, 1.0],
              [0.0, 1.0, 6.0, 2.0],
              [3.0, 0.0, 1.0, 7.0]]]
        out = pool.forward(x)
        self.assertEqual(out, [[[4.0, 5.0], [3.0, 7.0]]])

    def test_backward_routes_to_argmax(self):
        pool = MaxPool2D(2)
        x = [[[1.0, 3.0],
              [2.0, 4.0]]]
        pool.forward(x)
        dx = pool.backward([[[5.0]]])
        # the max (4.0) sits at the bottom-right corner
        self.assertEqual(dx, [[[0.0, 0.0], [0.0, 5.0]]])

    def test_grad_check(self):
        rng = random.Random(13)
        x = rand_3d(rng, 2, 4, 4)
        pool = MaxPool2D(2, stride=2)
        # fixed random upstream gradient, so loss = sum(dout * out)
        dout = rand_3d(rng, 2, 2, 2)

        def loss_fn():
            out = pool.forward(x)
            return sum(d * o for ch_d, ch_o in zip(dout, out)
                       for row_d, row_o in zip(ch_d, ch_o)
                       for d, o in zip(row_d, row_o))

        pool.forward(x)
        dx = pool.backward(dout)
        check_grads(self, loss_fn, [(x, dx)])

    def test_stride_default_is_kernel(self):
        pool = MaxPool2D(3)
        self.assertEqual(pool.stride, 3)


# ---------------------------------------------------------------------------
# BatchNorm
# ---------------------------------------------------------------------------

class TestBatchNorm(unittest.TestCase):
    def test_forward_train_normalises(self):
        bn = BatchNorm(2)
        x = [[1.0, 2.0], [3.0, 4.0]]
        out = bn.forward(x)
        # each feature has mean 2 / 3 and var 1, so x_hat is -1 / +1
        # (up to the 1e-5 eps inside the sqrt, hence places=5)
        self.assertAlmostEqual(out[0][0], -1.0, places=5)
        self.assertAlmostEqual(out[1][0], 1.0, places=5)
        self.assertAlmostEqual(out[0][1], -1.0, places=5)
        self.assertAlmostEqual(out[1][1], 1.0, places=5)

    def test_forward_eval_uses_running_stats(self):
        bn = BatchNorm(2)
        bn.training = False
        bn.running_mean = [2.0, 3.0]
        bn.running_var = [1.0, 4.0]
        out = bn.forward([[3.0, 5.0]])
        self.assertAlmostEqual(out[0][0], 1.0, places=5)
        self.assertAlmostEqual(out[0][1], 1.0, places=5)

    def test_running_stats_update(self):
        bn = BatchNorm(1, momentum=0.5)
        bn.forward([[0.0], [2.0]])  # batch mean 1, var 1
        self.assertAlmostEqual(bn.running_mean[0], 0.5, places=9)
        self.assertAlmostEqual(bn.running_var[0], 1.0, places=9)

    def test_eval_deterministic(self):
        bn = BatchNorm(3)
        bn.forward([[0.5, -1.0, 2.0], [1.5, 0.0, -2.0]])
        bn.training = False
        x = [[0.25, 1.0, -0.5]]
        self.assertEqual(bn.forward(x), bn.forward(x))

    def test_grad_check(self):
        rng = random.Random(17)
        bn = BatchNorm(4)
        x = [[rng.uniform(-1, 1) for _ in range(4)] for _ in range(3)]

        def loss_fn():
            out = bn.forward(x)
            return sum(v * v for row in out for v in row)

        out = bn.forward(x)
        dout = [[2.0 * v for v in row] for row in out]
        bn.zero_grad()
        dx = bn.backward(dout)
        check_grads(self, loss_fn, [(bn.gamma, bn.grad_gamma),
                                     (bn.beta, bn.grad_beta),
                                     (x, dx)])

    def test_grad_check_with_gamma_beta(self):
        # non-default gamma/beta, so the check exercises those paths too
        rng = random.Random(19)
        bn = BatchNorm(3)
        bn.gamma = [2.0, 0.5, -1.0]
        bn.beta = [0.3, -0.2, 1.0]
        x = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(4)]

        def loss_fn():
            out = bn.forward(x)
            return sum(v * v for row in out for v in row)

        out = bn.forward(x)
        dout = [[2.0 * v for v in row] for row in out]
        bn.zero_grad()
        dx = bn.backward(dout)
        check_grads(self, loss_fn, [(bn.gamma, bn.grad_gamma),
                                     (bn.beta, bn.grad_beta),
                                     (x, dx)])


# ---------------------------------------------------------------------------
# Dropout
# ---------------------------------------------------------------------------

class TestDropout(unittest.TestCase):
    def test_eval_mode_is_identity(self):
        drop = Dropout(p=0.5, seed=1)
        drop.training = False
        x = [1.0, -2.0, 3.0, 0.5]
        self.assertEqual(drop.forward(x), x)
        self.assertEqual(drop.backward([1.0, 1.0, 1.0, 1.0]),
                         [1.0, 1.0, 1.0, 1.0])

    def test_train_mode_mask_behaviour(self):
        drop = Dropout(p=0.5, seed=2)
        x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        out = drop.forward(x)
        kept = [i for i, m in enumerate(drop.mask) if m == 1.0]
        dropped = [i for i, m in enumerate(drop.mask) if m == 0.0]
        self.assertTrue(0 < len(kept) < len(x))  # some kept, some dropped
        for i in kept:
            self.assertAlmostEqual(out[i], x[i] * 2.0)  # scale 1/(1-p)
        for i in dropped:
            self.assertEqual(out[i], 0.0)
        # backward: gradient only through kept units, same scale
        grad = drop.backward([1.0] * len(x))
        for i in kept:
            self.assertAlmostEqual(grad[i], 2.0)
        for i in dropped:
            self.assertEqual(grad[i], 0.0)

    def test_determinism_same_seed(self):
        a = Dropout(p=0.5, seed=21)
        b = Dropout(p=0.5, seed=21)
        x = [float(i) for i in range(10)]
        self.assertEqual(a.forward(x), b.forward(x))

    def test_p_zero_is_identity(self):
        drop = Dropout(p=0.0, seed=1)
        x = [1.0, 2.0, 3.0]
        self.assertEqual(drop.forward(x), x)
        self.assertEqual(drop.backward([4.0, 5.0, 6.0]), [4.0, 5.0, 6.0])

    def test_expected_value_preserved(self):
        # over many samples the mean output should stay near the mean input
        drop = Dropout(p=0.5, seed=3)
        x = [2.0]
        total = sum(drop.forward(x)[0] for _ in range(2000))
        self.assertAlmostEqual(total / 2000.0, 2.0, delta=0.2)


# ---------------------------------------------------------------------------
# ResidualBlock
# ---------------------------------------------------------------------------

class TestResidualBlock(unittest.TestCase):
    def test_forward_shape(self):
        block = ResidualBlock(4, hidden=6, seed=1)
        out = block.forward([0.1, -0.2, 0.3, 0.4])
        self.assertEqual(len(out), 4)

    def test_skip_connection_identity_when_path_zero(self):
        block = ResidualBlock(3, hidden=5, seed=1)
        # zero the second Dense layer: the main path contributes nothing
        block.dense2.W = [[0.0] * 5 for _ in range(3)]
        block.dense2.b = [0.0] * 3
        x = [1.0, -2.0, 0.5]
        self.assertEqual(block.forward(x), x)

    def test_backward_grad_check(self):
        rng = random.Random(23)
        block = ResidualBlock(3, hidden=4, activation="relu", seed=5)
        x = [rng.uniform(-1, 1) for _ in range(3)]

        def loss_fn():
            out = block.forward(x)
            return sum(v * v for v in out)

        out = block.forward(x)
        dout = [2.0 * v for v in out]
        block.zero_grad()
        dx = block.backward(dout)
        check_grads(self, loss_fn, [
            (block.dense1.W, block.dense1.grad_w),
            (block.dense1.b, block.dense1.grad_b),
            (block.dense2.W, block.dense2.grad_w),
            (block.dense2.b, block.dense2.grad_b),
            (x, dx),
        ])

    def test_backward_grad_check_tanh(self):
        rng = random.Random(29)
        block = ResidualBlock(3, hidden=4, activation="tanh", seed=6)
        x = [rng.uniform(-1, 1) for _ in range(3)]

        def loss_fn():
            out = block.forward(x)
            return sum(v * v for v in out)

        out = block.forward(x)
        dout = [2.0 * v for v in out]
        block.zero_grad()
        dx = block.backward(dout)
        check_grads(self, loss_fn, [
            (block.dense1.W, block.dense1.grad_w),
            (block.dense1.b, block.dense1.grad_b),
            (block.dense2.W, block.dense2.grad_w),
            (block.dense2.b, block.dense2.grad_b),
            (x, dx),
        ])

    def test_step_moves_weights(self):
        block = ResidualBlock(2, hidden=3, seed=1)
        before = [row[:] for row in block.dense1.W]
        x = [0.5, -0.5]
        out = block.forward(x)
        block.zero_grad()
        block.backward([1.0, 1.0])
        block.step(0.1)
        self.assertNotEqual(block.dense1.W, before)


if __name__ == "__main__":
    unittest.main()
