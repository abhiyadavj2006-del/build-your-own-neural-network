"""Unit tests for optimizers.py: AdamW and Muon (appended 2026-12-02).

Covers: AdamW matching Adam with weight_decay=0, decoupled decay
actually shrinking weights, Muon training on the bowl and on XOR,
Newton-Schulz producing a near-orthogonal matrix, and all new
optimisers working through the same step() interface as Adam.

Run:  python3 tests/test_optimizers2.py
   or python3 tests/run_tests.py
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import Dense, NeuralNetwork  # noqa: E402
from optimizers import (  # noqa: E402
    SGD, Adam, AdamW, Muon, newton_schulz_orthogonalize,
)

XOR_X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
XOR_Y = [[0.0], [1.0], [1.0], [0.0]]
XOR_LABELS = [0, 1, 1, 0]


def train_xor_with(net, optimizer, epochs, lr):
    """Full-batch training loop driven by an optimiser object.

    Same loop as tests/test_optimizers.py (gradients summed over the
    batch, then one step with lr / batch_size). Returns per-epoch
    average losses.
    """
    layers = [l for l in net.layers if isinstance(l, Dense)]
    n = len(XOR_X)
    losses = []
    for _ in range(epochs):
        net.zero_grad()
        total = 0.0
        for x, t in zip(XOR_X, XOR_Y):
            out = net.forward(x)
            total += net.loss_value(out, t)
            net.backward(net.loss_grad(out, t))
        optimizer.step(layers, lr=lr / n)
        losses.append(total / n)
    return losses


def bowl_layer():
    """A Dense(2, 1) layer at w = (0, 0) on the bowl

        f(w) = (w0 - 3)^2 + 100 * (w1 + 2)^2

    (same setup as tests/test_optimizers.py)."""
    layer = Dense(2, 1, random.Random(0))
    layer.W = [[0.0, 0.0]]
    layer.b = [0.0]
    return layer


def bowl_step(layer, optimizer, lr):
    w0, w1 = layer.W[0]
    layer.grad_w = [[2.0 * (w0 - 3.0), 200.0 * (w1 + 2.0)]]
    layer.grad_b = [0.0]
    optimizer.step([layer], lr=lr)


def bowl_loss(layer):
    w0, w1 = layer.W[0]
    return (w0 - 3.0) ** 2 + 100.0 * (w1 + 2.0) ** 2


def weight_norm(layer):
    return math.sqrt(sum(v * v for row in layer.W for v in row))


def max_orth_error(U, tall):
    """Max |U^T U - I| (tall matrix) or |U U^T - I| (wide matrix)."""
    m, n = len(U), len(U[0])
    if tall:
        P = [[sum(U[i][k] * U[i][l] for i in range(m))
              for l in range(n)] for k in range(n)]
        size = n
    else:
        P = [[sum(U[i][k] * U[j][k] for k in range(n))
              for j in range(m)] for i in range(m)]
        size = m
    return max(abs(P[i][j] - (1.0 if i == j else 0.0))
               for i in range(size) for j in range(size))


class TestAdamWMaths(unittest.TestCase):
    """AdamW's first step and its decoupled decay, checked exactly."""

    def test_first_step_applies_decay_then_adam(self):
        # W = 1.0, g = 1.0, lr = 0.1, wd = 0.1:
        #   decay: 1.0 - 0.1 * 0.1 * 1.0 = 0.99
        #   Adam:  first step moves by lr / (1 + eps) (bias-corrected)
        #   -> 0.99 - 0.1 / (1 + 1e-8) = 0.890000001. The bias is
        #   never decayed: 0 - 0.1 / (1 + 1e-8).
        layer = Dense(1, 1, random.Random(0))
        layer.W = [[1.0]]
        layer.b = [0.0]
        layer.grad_w = [[1.0]]
        layer.grad_b = [1.0]
        AdamW(lr=0.1, weight_decay=0.1).step([layer])
        self.assertAlmostEqual(layer.W[0][0], 0.89, places=7)
        self.assertAlmostEqual(layer.b[0], -0.1, places=7)

    def test_zero_weight_decay_matches_adam_exactly(self):
        # With wd=0 AdamW is literally Adam: same moments, same update.
        adam_layer, adamw_layer = bowl_layer(), bowl_layer()
        adam, adamw = Adam(lr=0.1), AdamW(lr=0.1, weight_decay=0.0)
        for _ in range(200):
            bowl_step(adam_layer, adam, 0.1)
            bowl_step(adamw_layer, adamw, 0.1)
        self.assertAlmostEqual(bowl_loss(adam_layer),
                               bowl_loss(adamw_layer), places=12)
        self.assertAlmostEqual(adam_layer.W[0][0],
                               adamw_layer.W[0][0], places=12)
        self.assertAlmostEqual(adam_layer.W[0][1],
                               adamw_layer.W[0][1], places=12)

    def test_zero_gradient_still_decays_weights(self):
        # Decoupled decay does not need a gradient: with g = 0 Adam
        # does nothing, but AdamW still shrinks W by (1 - lr*wd)
        # per step. 10 steps at lr=0.1, wd=0.1 -> factor 0.99**10.
        layer = Dense(2, 1, random.Random(0))
        layer.W = [[2.0, -1.0]]
        layer.b = [0.5]
        layer.grad_w = [[0.0, 0.0]]
        layer.grad_b = [0.0]
        adamw = AdamW(lr=0.1, weight_decay=0.1)
        for _ in range(10):
            adamw.step([layer])
        factor = 0.99 ** 10
        self.assertAlmostEqual(layer.W[0][0], 2.0 * factor, places=9)
        self.assertAlmostEqual(layer.W[0][1], -1.0 * factor, places=9)
        self.assertAlmostEqual(layer.b[0], 0.5, places=9)  # bias kept
        # Plain Adam with the same zero gradients moves nothing.
        layer2 = Dense(2, 1, random.Random(0))
        layer2.W = [[2.0, -1.0]]
        layer2.b = [0.5]
        layer2.grad_w = [[0.0, 0.0]]
        layer2.grad_b = [0.0]
        for _ in range(10):
            Adam(lr=0.1).step([layer2])
        self.assertEqual(layer2.W, [[2.0, -1.0]])

    def test_invalid_weight_decay_rejected(self):
        with self.assertRaises(ValueError):
            AdamW(lr=0.1, weight_decay=-0.1)


class TestAdamWConvergence(unittest.TestCase):
    """AdamW trains; with decay it ends up with smaller weights.

    Measured 2026-12-02 (fixed seeds, deterministic):
        bowl, 300 steps: Adam lr=0.1        -> loss 3.3e-07, |W| 3.6056
                           AdamW wd=0.01     -> loss 0.0037,  |W| 3.5891
                           AdamW wd=0.1      -> loss 0.385,   |W| 3.4314
        XOR, 500 epochs: AdamW lr=0.05 wd=0.01 -> acc 1.0, loss 0.0098
    """

    def test_adamw_decreases_loss_on_bowl(self):
        layer = bowl_layer()
        opt = AdamW(lr=0.1, weight_decay=0.01)
        start = bowl_loss(layer)
        for _ in range(300):
            bowl_step(layer, opt, 0.1)
        self.assertLess(bowl_loss(layer), 0.01)
        self.assertLess(bowl_loss(layer), start / 100.0)

    def test_adamw_shrinks_weights_more_than_adam(self):
        adam_layer, adamw_layer = bowl_layer(), bowl_layer()
        adam, adamw = Adam(lr=0.1), AdamW(lr=0.1, weight_decay=0.1)
        for _ in range(300):
            bowl_step(adam_layer, adam, 0.1)
            bowl_step(adamw_layer, adamw, 0.1)
        self.assertLess(weight_norm(adamw_layer), weight_norm(adam_layer))
        self.assertGreater(weight_norm(adam_layer)
                           - weight_norm(adamw_layer), 0.1)

    def test_adamw_solves_xor(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=42)
        losses = train_xor_with(net, AdamW(lr=0.05, weight_decay=0.01),
                                epochs=500, lr=0.05)
        self.assertEqual(net.accuracy(XOR_X, XOR_LABELS), 1.0)
        self.assertLess(losses[-1], 0.05)
        self.assertLess(losses[-1], losses[0])


class TestNewtonSchulz(unittest.TestCase):
    """newton_schulz_orthogonalize really returns a semi-orthogonal matrix.

    The tall test matrix is well-conditioned (smallest singular value
    ~0.5 of the Frobenius norm), so 5 steps suffice; a random Gaussian
    4x3 has a smallest singular value of only ~0.04 of the norm and
    needs 8 steps -- see test_more_steps_fix_ill_conditioned.
    """

    def test_tall_matrix_near_orthogonal(self):
        G = [[1.0, 0.2, 0.1],
             [0.2, 1.0, 0.3],
             [0.1, 0.3, 1.0],
             [0.4, -0.2, 0.5]]
        U = newton_schulz_orthogonalize(G)
        self.assertLess(max_orth_error(U, tall=True), 1e-6)

    def test_wide_matrix_near_orthogonal(self):
        G = [[1.0, 0.2, 0.1, 0.4, -0.2],
             [0.2, 1.0, 0.3, 0.1, 0.5],
             [0.1, 0.3, 1.0, -0.3, 0.2]]
        U = newton_schulz_orthogonalize(G)
        self.assertLess(max_orth_error(U, tall=False), 1e-6)

    def test_square_matrix_near_orthogonal(self):
        rng = random.Random(7)
        G = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(3)]
        U = newton_schulz_orthogonalize(G, steps=10)
        self.assertLess(max_orth_error(U, tall=True), 1e-9)

    def test_more_steps_fix_ill_conditioned(self):
        # Random Gaussian 4x3 (seed 1): smallest singular value is
        # ~0.037 of the Frobenius norm, so 5 steps leave a 0.27 error;
        # 10 steps converge to machine precision.
        rng = random.Random(1)
        G = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(4)]
        self.assertGreater(
            max_orth_error(newton_schulz_orthogonalize(G, steps=5),
                           tall=True), 0.1)
        self.assertLess(
            max_orth_error(newton_schulz_orthogonalize(G, steps=10),
                           tall=True), 1e-9)

    def test_scale_invariance(self):
        rng = random.Random(3)
        G = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(4)]
        U1 = newton_schulz_orthogonalize(G, steps=10)
        U2 = newton_schulz_orthogonalize(
            [[5.0 * v for v in row] for row in G], steps=10)
        diff = max(abs(a - b) for r1, r2 in zip(U1, U2)
                   for a, b in zip(r1, r2))
        self.assertLess(diff, 1e-9)

    def test_zero_matrix_unchanged(self):
        self.assertEqual(
            newton_schulz_orthogonalize([[0.0, 0.0], [0.0, 0.0]]),
            [[0.0, 0.0], [0.0, 0.0]])

    def test_rejects_non_matrix(self):
        with self.assertRaises(ValueError):
            newton_schulz_orthogonalize([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            newton_schulz_orthogonalize([[1.0]], steps=0)


class TestMuon(unittest.TestCase):
    """Muon trains on the bowl and on XOR; its update has the
    documented 0.2 * sqrt(max(m, n)) scale.

    Measured 2026-12-02 (fixed seeds, deterministic):
        bowl, 1000 steps: Muon lr=0.02 -> loss 0.0008
                           Muon lr=0.05 -> loss 0.0050
                           Muon lr=0.1  -> loss 0.020 (plateau: the
                             fixed-size update orbits the minimum)
        XOR, 1000 epochs: Muon lr=0.05 -> acc 1.0, loss 0.0097
    """

    def test_muon_decreases_loss_on_bowl(self):
        layer = bowl_layer()
        opt = Muon(lr=0.05)
        start = bowl_loss(layer)
        for _ in range(1000):
            bowl_step(layer, opt, 0.05)
        self.assertLess(bowl_loss(layer), 0.01)
        self.assertLess(bowl_loss(layer), start / 100.0)

    def test_muon_solves_xor(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=42)
        losses = train_xor_with(net, Muon(lr=0.05),
                                epochs=1000, lr=0.05)
        self.assertEqual(net.accuracy(XOR_X, XOR_LABELS), 1.0)
        self.assertLess(losses[-1], 0.05)
        self.assertLess(losses[-1], losses[0])

    def test_muon_update_has_documented_scale(self):
        # Diagonal gradient: Newton-Schulz of a diagonal matrix is the
        # identity (up to signs), so the first Muon step on a 2x2
        # weight matrix moves each diagonal entry by exactly
        # lr * 0.2 * sqrt(2). Momentum/Nesterov only rescale the
        # gradient, and NS is scale-invariant, so they drop out.
        layer = Dense(2, 2, random.Random(0))
        layer.W = [[0.0, 0.0], [0.0, 0.0]]
        layer.b = [0.0, 0.0]
        layer.grad_w = [[3.0, 0.0], [0.0, 4.0]]
        layer.grad_b = [1.0, 1.0]
        Muon(lr=0.1).step([layer])
        expected = -0.1 * 0.2 * math.sqrt(2)
        self.assertAlmostEqual(layer.W[0][0], expected, places=6)
        self.assertAlmostEqual(layer.W[1][1], expected, places=6)
        self.assertAlmostEqual(layer.W[0][1], 0.0, places=9)
        self.assertAlmostEqual(layer.W[1][0], 0.0, places=9)
        # Biases take the Adam-style fallback: first step moves by lr.
        self.assertAlmostEqual(layer.b[0], -0.1, places=7)
        self.assertAlmostEqual(layer.b[1], -0.1, places=7)

    def test_muon_handles_non_matrix_weights(self):
        # Conv2D's 4-D kernel cannot be orthogonalized: Muon must fall
        # back to the Adam-style update instead of crashing.
        try:
            from layers import Conv2D
        except ImportError:
            self.skipTest("src/layers.py not present")
        layer = Conv2D(1, 1, 2, seed=0)  # W is 1x1x2x2, b is [0.0]
        layer.grad_w = [[[[1.0, 1.0], [1.0, 1.0]]]]
        layer.grad_b = [1.0]
        before = [[[[v for v in row] for row in ch] for ch in f]
                  for f in layer.W]
        Muon(lr=0.1).step([layer])
        self.assertNotEqual(layer.W, before)
        self.assertNotEqual(layer.b[0], 0.0)

    def test_muon_invalid_args_rejected(self):
        with self.assertRaises(ValueError):
            Muon(lr=0.1, momentum=1.0)
        with self.assertRaises(ValueError):
            Muon(lr=0.1, beta2=-0.1)
        with self.assertRaises(ValueError):
            Muon(lr=0.1, weight_decay=-0.1)
        with self.assertRaises(ValueError):
            Muon(lr=0.1, ns_steps=0)


class TestSharedInterface(unittest.TestCase):
    """AdamW and Muon work through exactly the same step() interface
    as Adam: step(layers), step(layers, lr=...), reset()."""

    def _fake_layer(self):
        class FakeLayer:
            def __init__(self):
                self.W = [[0.5, -0.5], [0.25, 0.75]]
                self.b = [0.1, -0.1]
                self.dW = [[1.0, -1.0], [0.5, 0.5]]
                self.db = [2.0, -2.0]
        return FakeLayer()

    def test_all_new_optimizers_share_step_interface(self):
        for make_opt in (lambda: AdamW(lr=0.05),
                         lambda: Muon(lr=0.05),
                         lambda: Adam(lr=0.05)):
            layer = self._fake_layer()
            before_w = [row[:] for row in layer.W]
            opt = make_opt()
            opt.step([layer])              # default lr
            self.assertNotEqual(layer.W, before_w)
            self.assertNotEqual(layer.b, [0.1, -0.1])
            opt.step([layer], lr=0.01)     # explicit lr override
            opt.reset()                    # state cleared, reusable
            layer2 = self._fake_layer()
            opt.step([layer2])
            self.assertNotEqual(layer2.W, before_w)

    def test_non_trainable_layers_are_skipped(self):
        from neuralnet import Activation
        for make_opt in (lambda: AdamW(lr=0.1), lambda: Muon(lr=0.1)):
            layer = self._fake_layer()
            make_opt().step([Activation("tanh"), layer])
            self.assertNotEqual(layer.W, [[0.5, -0.5], [0.25, 0.75]])


if __name__ == "__main__":
    unittest.main()
