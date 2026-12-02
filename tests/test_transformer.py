"""Unit + gradient-check tests for the transformer block in sequence.py.

Gradient checks compare the analytic gradient from backward() against a
central finite difference of the loss (tolerance 1e-4) over every
parameter of the block, in both the plain and the causal-mask modes.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_transformer.py
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sequence import TransformerEncoderBlock  # noqa: E402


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


def block_params(block):
    """Every (parameter, gradient) pair of a TransformerEncoderBlock."""
    return [
        (block.attn.Wq, block.attn.grad_Wq),
        (block.attn.Wk, block.attn.grad_Wk),
        (block.attn.Wv, block.attn.grad_Wv),
        (block.attn.Wo, block.attn.grad_Wo),
        (block.W1, block.grad_W1),
        (block.b1, block.grad_b1),
        (block.W2, block.grad_W2),
        (block.b2, block.grad_b2),
        (block.ln1.gamma, block.ln1.grad_gamma),
        (block.ln1.beta, block.ln1.grad_beta),
        (block.ln2.gamma, block.ln2.grad_gamma),
        (block.ln2.beta, block.ln2.grad_beta),
    ]


class TestTransformerEncoderBlock(unittest.TestCase):
    def test_forward_shape(self):
        block = TransformerEncoderBlock(4, 2, 8, seed=1)
        x = rand_seq(random.Random(0), 3, 4)
        out = block.forward(x)
        self.assertEqual(len(out), 3)
        self.assertTrue(all(len(row) == 4 for row in out))

    def test_grad_check(self):
        rng = random.Random(53)
        block = TransformerEncoderBlock(4, 2, 8, seed=7)
        x = rand_seq(rng, 3, 4)

        def loss_fn():
            out = block.forward(x)
            return sum(v * v for row in out for v in row)

        out = block.forward(x)
        dout = [[2.0 * v for v in row] for row in out]
        block.zero_grad()
        dx = block.backward(dout)
        check_grads(self, loss_fn, block_params(block) + [(x, dx)])

    def test_grad_check_causal(self):
        rng = random.Random(59)
        block = TransformerEncoderBlock(4, 2, 8, seed=8)
        x = rand_seq(rng, 3, 4)

        def loss_fn():
            out = block.forward(x, causal=True)
            return sum(v * v for row in out for v in row)

        out = block.forward(x, causal=True)
        dout = [[2.0 * v for v in row] for row in out]
        block.zero_grad()
        dx = block.backward(dout)
        check_grads(self, loss_fn, block_params(block) + [(x, dx)])

    def test_determinism_same_seed(self):
        x = rand_seq(random.Random(0), 4, 4)
        a = TransformerEncoderBlock(4, 2, 8, seed=11)
        b = TransformerEncoderBlock(4, 2, 8, seed=11)
        self.assertEqual(a.forward(x), b.forward(x))
        c = TransformerEncoderBlock(4, 2, 8, seed=12)
        self.assertNotEqual(a.forward(x), c.forward(x))

    def test_attention_weights_sum_to_one(self):
        block = TransformerEncoderBlock(4, 2, 8, seed=1)
        x = rand_seq(random.Random(0), 4, 4)
        block.forward(x)
        for head in block.attention_weights:
            for row in head:
                self.assertAlmostEqual(sum(row), 1.0, places=9)
                self.assertTrue(all(0.0 <= w <= 1.0 for w in row))

    def test_causal_mask_blocks_future(self):
        block = TransformerEncoderBlock(4, 2, 8, seed=1)
        x = rand_seq(random.Random(0), 4, 4)
        block.forward(x, causal=True)
        for head in block.attention_weights:
            for i, row in enumerate(head):
                for j in range(i + 1, len(row)):
                    self.assertEqual(row[j], 0.0)
                self.assertAlmostEqual(sum(row), 1.0, places=9)

    def test_causal_changes_output(self):
        # the future must not leak into earlier positions: with the
        # causal mask, the first output may only depend on the first input
        block = TransformerEncoderBlock(4, 2, 8, seed=1)
        x = rand_seq(random.Random(0), 3, 4)
        out_causal = block.forward(x, causal=True)
        x_changed = [list(x[0]), list(x[1]),
                     [v + 5.0 for v in x[2]]]
        out_changed = block.forward(x_changed, causal=True)
        # position 0 and 1 cannot see position 2, so they must not move
        self.assertEqual(out_causal[0], out_changed[0])
        self.assertEqual(out_causal[1], out_changed[1])
        self.assertNotEqual(out_causal[2], out_changed[2])

    def test_positional_encoding_present(self):
        # position 0 gets sin(0)=0 / cos(0)=1, position 1 differs
        block = TransformerEncoderBlock(4, 2, 8, seed=1)
        self.assertEqual(block.pe[0][0], 0.0)
        self.assertEqual(block.pe[0][1], 1.0)
        self.assertNotEqual(block.pe[0], block.pe[1])

    def test_step_moves_weights(self):
        block = TransformerEncoderBlock(4, 2, 8, seed=1)
        before = [row[:] for row in block.W1]
        x = rand_seq(random.Random(0), 3, 4)
        out = block.forward(x)
        block.zero_grad()
        block.backward([[1.0] * 4 for _ in range(3)])
        block.step(0.01)
        self.assertNotEqual(block.W1, before)


if __name__ == "__main__":
    unittest.main()
