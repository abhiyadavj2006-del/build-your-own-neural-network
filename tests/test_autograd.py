"""Tests for the micrograd-style autograd engine (src/autograd.py).

Gradient checks compare analytic grads from backward() against central
finite differences, tolerance < 1e-6.  Also: XOR to 100% with the autograd
MLP, and a small regression whose loss must decrease.
"""

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

from autograd import MLP, Value, Tensor, train_xor, xor_accuracy

TOL = 1e-6
H = 1e-5


def central_diff(fn, x):
    """Central finite difference of scalar fn at x."""
    return (fn(x + H) - fn(x - H)) / (2 * H)


def grad_check(fn, x0):
    """Analytic vs numerical gradient of fn at x0; returns abs error."""
    v = Value(x0)
    out = fn(v)
    out.backward()
    num = central_diff(lambda t: fn(Value(t)).data, x0)
    return abs(v.grad - num), v.grad, num


class TestValueGradients(unittest.TestCase):
    def test_add_mul(self):
        err, _, _ = grad_check(lambda x: x * 3 + x * x, 2.0)
        self.assertLess(err, TOL, f"add/mul grad error {err}")

    def test_sub_div(self):
        err, _, _ = grad_check(lambda x: (x - 5) / (x + 2), 1.5)
        self.assertLess(err, TOL, f"sub/div grad error {err}")

    def test_pow(self):
        err, _, _ = grad_check(lambda x: x ** 3, 2.0)
        self.assertLess(err, TOL, f"pow grad error {err}")

    def test_exp(self):
        err, _, _ = grad_check(lambda x: x.exp(), 0.7)
        self.assertLess(err, TOL, f"exp grad error {err}")

    def test_log(self):
        err, _, _ = grad_check(lambda x: x.log(), 1.3)
        self.assertLess(err, TOL, f"log grad error {err}")

    def test_tanh(self):
        err, _, _ = grad_check(lambda x: x.tanh(), 0.4)
        self.assertLess(err, TOL, f"tanh grad error {err}")

    def test_relu_positive(self):
        err, _, _ = grad_check(lambda x: x.relu(), 1.2)
        self.assertLess(err, TOL, f"relu(+) grad error {err}")

    def test_relu_negative(self):
        # ReLU is flat below 0: gradient must be exactly 0.
        v = Value(-1.2)
        v.relu().backward()
        self.assertEqual(v.grad, 0.0)

    def test_sigmoid(self):
        err, _, _ = grad_check(lambda x: x.sigmoid(), 0.3)
        self.assertLess(err, TOL, f"sigmoid grad error {err}")

    def test_composite_graph(self):
        # A longer chain through several ops.
        def f(x):
            return ((x * 2 + 1).tanh() * (x - 0.5).exp()).log() + x ** 2

        err, _, _ = grad_check(f, 0.8)
        self.assertLess(err, TOL, f"composite grad error {err}")

    def test_shared_node_accumulates(self):
        # x used twice: d(x*x + x)/dx at 3 must be 2*3 + 1 = 7.
        v = Value(3.0)
        out = v * v + v
        out.backward()
        self.assertAlmostEqual(v.grad, 7.0, places=9)

    def test_multivariate(self):
        # f = a*b + tanh(a); grads checked per input by finite differences.
        a, b = Value(1.5), Value(-0.7)
        out = a * b + a.tanh()
        out.backward()
        num_a = central_diff(lambda t: t * b.data + math.tanh(t), a.data)
        num_b = central_diff(lambda t: a.data * t + math.tanh(a.data), b.data)
        self.assertLess(abs(a.grad - num_a), TOL)
        self.assertLess(abs(b.grad - num_b), TOL)

    def test_tensor_dot(self):
        # Tensor.dot gradient: d(a.b)/da_i = b_i.
        a = Tensor([1.0, 2.0, 3.0])
        b = Tensor([4.0, -1.0, 0.5])
        a.dot(b).backward()
        for av, bv in zip(a, b):
            self.assertAlmostEqual(av.grad, bv.data, places=9)


class TestAutogradTraining(unittest.TestCase):
    def test_xor_100_percent(self):
        _, loss, acc = train_xor()
        self.assertEqual(acc, 1.0, f"XOR accuracy {acc}, loss {loss}")

    def test_regression_loss_decreases(self):
        # Fit y = 2x + 1 with a 1-parameter-per-weight tiny model.
        import random

        rng = random.Random(1)
        w = Value(rng.uniform(-1, 1))
        b = Value(rng.uniform(-1, 1))
        xs = [0.0, 0.25, 0.5, 0.75, 1.0]
        ys = [2 * x + 1 for x in xs]

        def mse():
            loss = Value(0.0)
            for x, y in zip(xs, ys):
                loss = loss + (w * x + b - y) ** 2
            return loss * (1.0 / len(xs))

        start = mse().data
        for _ in range(300):
            loss = mse()
            w.grad = b.grad = 0.0
            loss.backward()
            w.data -= 0.1 * w.grad
            b.data -= 0.1 * b.grad
        end = mse().data
        self.assertLess(end, start * 0.1, f"loss {start:.4f} -> {end:.4f}")
        self.assertAlmostEqual(w.data, 2.0, delta=0.05)
        self.assertAlmostEqual(b.data, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
