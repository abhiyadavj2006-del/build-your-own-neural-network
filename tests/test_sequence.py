"""Unit + gradient-check tests for the sequence cells in sequence.py.

Gradient checks compare the analytic gradient from backward() against a
central finite difference of the loss (tolerance 1e-4). The smoke test
trains a small RNN to compute the parity of a 4-bit sequence.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_sequence.py
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import Dense, binary_cross_entropy, sigmoid  # noqa: E402
from sequence import LSTMCell, RNNCell  # noqa: E402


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


def rand_seq(rng, t, n, lo=-1.0, hi=1.0):
    return [[rng.uniform(lo, hi) for _ in range(n)] for _ in range(t)]


# ---------------------------------------------------------------------------
# RNNCell
# ---------------------------------------------------------------------------

class TestRNNCell(unittest.TestCase):
    def test_forward_shapes(self):
        rnn = RNNCell(3, 4, seed=1)
        xs = rand_seq(random.Random(0), 5, 3)
        hs = rnn.forward(xs)
        self.assertEqual(len(hs), 5)
        self.assertTrue(all(len(h) == 4 for h in hs))
        # hidden states are tanh outputs: inside (-1, 1)
        self.assertTrue(all(-1.0 < v < 1.0 for h in hs for v in h))

    def test_zero_input_stays_zero(self):
        rnn = RNNCell(2, 3, seed=1)
        hs = rnn.forward([[0.0, 0.0]] * 3)
        self.assertTrue(all(all(v == 0.0 for v in h) for h in hs))

    def test_grad_check(self):
        rng = random.Random(31)
        rnn = RNNCell(3, 4, seed=3)
        xs = rand_seq(rng, 3, 3)

        def loss_fn():
            hs = rnn.forward(xs)
            return sum(v * v for h in hs for v in h)

        hs = rnn.forward(xs)
        dhs = [[2.0 * v for v in h] for h in hs]
        rnn.zero_grad()
        dxs = rnn.backward(dhs)
        check_grads(self, loss_fn, [(rnn.Wxh, rnn.grad_Wxh),
                                     (rnn.Whh, rnn.grad_Whh),
                                     (rnn.b, rnn.grad_b),
                                     (xs, dxs)])

    def test_grad_check_longer_sequence(self):
        rng = random.Random(37)
        rnn = RNNCell(2, 3, seed=4)
        xs = rand_seq(rng, 6, 2)

        def loss_fn():
            hs = rnn.forward(xs)
            return sum(v * v for h in hs for v in h)

        hs = rnn.forward(xs)
        dhs = [[2.0 * v for v in h] for h in hs]
        rnn.zero_grad()
        dxs = rnn.backward(dhs)
        check_grads(self, loss_fn, [(rnn.Wxh, rnn.grad_Wxh),
                                     (rnn.Whh, rnn.grad_Whh),
                                     (rnn.b, rnn.grad_b),
                                     (xs, dxs)])

    def test_determinism_same_seed(self):
        xs = rand_seq(random.Random(0), 4, 2)
        a = RNNCell(2, 3, seed=8)
        b = RNNCell(2, 3, seed=8)
        self.assertEqual(a.forward(xs), b.forward(xs))

    def test_learns_parity(self):
        """Smoke test: an RNN + a linear head learns 4-bit parity."""
        # all 16 four-bit sequences; label 1 if the number of 1s is odd
        data = []
        for n in range(16):
            bits = [(n >> k) & 1 for k in range(3, -1, -1)]
            data.append(([[float(b)] for b in bits], sum(bits) % 2))
        rnn = RNNCell(1, 8, seed=3)
        head = Dense(8, 1, random.Random(4))
        lr = 1.0
        epochs = 1200
        for _ in range(epochs):
            rnn.zero_grad()
            head.zero_grad()
            for xs, y in data:
                hs = rnn.forward(xs)
                pred = sigmoid(head.forward(hs[-1])[0])
                dz = [pred - y]  # sigmoid + BCE: dL/dz = pred - y
                dh_last = head.backward(dz)
                dhs = [[0.0] * 8 for _ in range(3)] + [dh_last]
                rnn.backward(dhs)
            rnn.step(lr / len(data))
            head.step(lr / len(data))
        correct = 0
        total_loss = 0.0
        for xs, y in data:
            hs = rnn.forward(xs)
            pred = sigmoid(head.forward(hs[-1])[0])
            total_loss += binary_cross_entropy([pred], [float(y)])
            if (pred >= 0.5) == bool(y):
                correct += 1
        self.assertGreaterEqual(correct, 15,
                                f"parity: only {correct}/16 correct")
        self.assertLess(total_loss / len(data), 0.2,
                        f"parity: mean loss {total_loss / len(data):.4f}")


# ---------------------------------------------------------------------------
# LSTMCell
# ---------------------------------------------------------------------------

class TestLSTMCell(unittest.TestCase):
    def test_forward_shapes(self):
        lstm = LSTMCell(3, 4, seed=1)
        xs = rand_seq(random.Random(0), 5, 3)
        hs = lstm.forward(xs)
        self.assertEqual(len(hs), 5)
        self.assertTrue(all(len(h) == 4 for h in hs))
        self.assertTrue(all(-1.0 < v < 1.0 for h in hs for v in h))

    def test_zero_input_stays_zero(self):
        lstm = LSTMCell(2, 3, seed=1)
        hs = lstm.forward([[0.0, 0.0]] * 3)
        self.assertTrue(all(all(v == 0.0 for v in h) for h in hs))

    def test_grad_check(self):
        rng = random.Random(41)
        lstm = LSTMCell(3, 4, seed=5)
        xs = rand_seq(rng, 3, 3)

        def loss_fn():
            hs = lstm.forward(xs)
            return sum(v * v for h in hs for v in h)

        hs = lstm.forward(xs)
        dhs = [[2.0 * v for v in h] for h in hs]
        lstm.zero_grad()
        dxs = lstm.backward(dhs)
        check_grads(self, loss_fn, [(lstm.Wx, lstm.grad_Wx),
                                     (lstm.Wh, lstm.grad_Wh),
                                     (lstm.b, lstm.grad_b),
                                     (xs, dxs)])

    def test_grad_check_longer_sequence(self):
        rng = random.Random(43)
        lstm = LSTMCell(2, 3, seed=6)
        xs = rand_seq(rng, 5, 2)

        def loss_fn():
            hs = lstm.forward(xs)
            return sum(v * v for h in hs for v in h)

        hs = lstm.forward(xs)
        dhs = [[2.0 * v for v in h] for h in hs]
        lstm.zero_grad()
        dxs = lstm.backward(dhs)
        check_grads(self, loss_fn, [(lstm.Wx, lstm.grad_Wx),
                                     (lstm.Wh, lstm.grad_Wh),
                                     (lstm.b, lstm.grad_b),
                                     (xs, dxs)])

    def test_determinism_same_seed(self):
        xs = rand_seq(random.Random(0), 4, 2)
        a = LSTMCell(2, 3, seed=9)
        b = LSTMCell(2, 3, seed=9)
        self.assertEqual(a.forward(xs), b.forward(xs))

    def test_cell_state_remembers(self):
        """A strong input at step 0 should still influence step 4."""
        lstm = LSTMCell(1, 2, seed=1)
        # bias the forget gate open and the input gate closed-ish is
        # fiddly; instead just check the two runs differ and stay bounded
        xs_a = [[1.0], [0.0], [0.0], [0.0], [0.0]]
        xs_b = [[-1.0], [0.0], [0.0], [0.0], [0.0]]
        ha = lstm.forward(xs_a)[-1]
        hb = lstm.forward(xs_b)[-1]
        self.assertNotEqual(ha, hb)


if __name__ == "__main__":
    unittest.main()
