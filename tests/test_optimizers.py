"""Unit tests for optimizers.py: Adam / RMSprop convergence, learning-rate
schedules, gradient clipping and early stopping.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_optimizers.py
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import Dense, NeuralNetwork  # noqa: E402
from optimizers import (  # noqa: E402
    SGD, Adam, RMSprop, StepDecay, CosineAnnealing,
    clip_grad_norm, global_grad_norm, EarlyStopping,
)

XOR_X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
XOR_Y = [[0.0], [1.0], [1.0], [0.0]]
XOR_LABELS = [0, 1, 1, 0]


def train_xor_with(net, optimizer, epochs, lr):
    """Full-batch training loop driven by an optimiser object.

    Mirrors NeuralNetwork.fit() (gradients summed over the batch, then
    one step with lr / batch_size) but lets the optimiser be swapped.
    Returns the list of per-epoch average losses.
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
    """A Dense(2, 1) layer sitting at w = (0, 0) on the bowl

        f(w) = (w0 - 3)^2 + 100 * (w1 + 2)^2

    The two directions have curvatures 2 and 200: a single SGD step
    size cannot serve both, which is exactly where adaptive methods
    earn their keep. Gradients are set analytically each step.
    """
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


def bowl_steps_to_target(make_opt, lr, target=1e-4, cap=2000):
    """Steps needed to push the bowl loss below ``target`` (None if never)."""
    layer = bowl_layer()
    opt = make_opt()
    for step in range(1, cap + 1):
        bowl_step(layer, opt, lr)
        if bowl_loss(layer) < target:
            return step
    return None


class TestSingleStepMaths(unittest.TestCase):
    """One Adam / RMSprop step on a known gradient must match the formula."""

    def test_adam_first_step_is_bias_corrected(self):
        # g = 1 everywhere, t = 1: m_hat = 1, v_hat = 1, so the update
        # is exactly lr * 1 / (1 + eps).
        layer = Dense(1, 1, random.Random(0))
        layer.W = [[0.0]]
        layer.b = [0.0]
        layer.grad_w = [[1.0]]
        layer.grad_b = [1.0]
        Adam(lr=0.1).step([layer])
        self.assertAlmostEqual(layer.W[0][0], -0.1, places=7)
        self.assertAlmostEqual(layer.b[0], -0.1, places=7)

    def test_rmsprop_first_step(self):
        # cache = 0.1 * 1^2 = 0.1, update = lr * 1 / (sqrt(0.1) + eps).
        layer = Dense(1, 1, random.Random(0))
        layer.W = [[0.0]]
        layer.b = [0.0]
        layer.grad_w = [[1.0]]
        layer.grad_b = [1.0]
        RMSprop(lr=0.1).step([layer])
        expected = -0.1 / math.sqrt(0.1)
        self.assertAlmostEqual(layer.W[0][0], expected, places=7)
        self.assertAlmostEqual(layer.b[0], expected, places=7)

    def test_adam_and_rmsprop_accept_dW_db_layers(self):
        # Layers exposing .dW/.db instead of .grad_w/.grad_b must work.
        class FakeLayer:
            def __init__(self):
                self.W = [[0.0]]
                self.b = [0.0]
                self.dW = [[1.0]]
                self.db = [2.0]

        for opt in (Adam(lr=0.1), RMSprop(lr=0.1), SGD(lr=0.1)):
            layer = FakeLayer()
            opt.step([layer])
            self.assertNotEqual(layer.W[0][0], 0.0)
            self.assertNotEqual(layer.b[0], 0.0)


class TestConvergence(unittest.TestCase):
    """Adam and RMSprop beat plain SGD on the ill-conditioned bowl.

    Measured 2026-12-02 (fixed seeds, deterministic):
        300 steps, bowl loss:  SGD lr=0.005 -> 0.0216
                               Adam lr=0.1   -> < 1e-9
                               RMSprop lr=0.05 -> < 1e-9
        steps to loss < 1e-4:  SGD 568, Adam 82, RMSprop 83
        SGD lr=0.01 never converges (oscillates, loss ~400);
        SGD lr=0.05 diverges outright.
    """

    def test_adam_and_rmsprop_beat_sgd_on_bowl(self):
        results = {}
        for name, make_opt, lr in [
                ("sgd", lambda: SGD(lr=0.005), 0.005),
                ("adam", lambda: Adam(lr=0.1), 0.1),
                ("rmsprop", lambda: RMSprop(lr=0.05), 0.05)]:
            layer = bowl_layer()
            opt = make_opt()
            for _ in range(300):
                bowl_step(layer, opt, lr)
            results[name] = bowl_loss(layer)
        self.assertLess(results["adam"], 1e-6,
                        f"Adam bowl loss after 300 steps: {results['adam']}")
        self.assertLess(results["rmsprop"], 1e-6,
                        f"RMSprop bowl loss after 300 steps: "
                        f"{results['rmsprop']}")
        self.assertGreater(results["sgd"], 0.01,
                           f"SGD should still be far off: {results['sgd']}")

    def test_adam_and_rmsprop_need_fewer_steps(self):
        sgd_steps = bowl_steps_to_target(lambda: SGD(lr=0.005), 0.005)
        adam_steps = bowl_steps_to_target(lambda: Adam(lr=0.1), 0.1)
        rms_steps = bowl_steps_to_target(lambda: RMSprop(lr=0.05), 0.05)
        self.assertIsNotNone(sgd_steps)
        self.assertIsNotNone(adam_steps)
        self.assertIsNotNone(rms_steps)
        self.assertLess(adam_steps, sgd_steps,
                        f"Adam {adam_steps} steps vs SGD {sgd_steps}")
        self.assertLess(rms_steps, sgd_steps,
                        f"RMSprop {rms_steps} steps vs SGD {sgd_steps}")
        self.assertLess(adam_steps, 150)
        self.assertGreater(sgd_steps, 400)

    def test_sgd_with_too_large_lr_oscillates_on_bowl(self):
        # lr=0.01 is stable for the flat direction (curvature 2) but
        # unstable for the steep one (curvature 200): the loss stalls
        # around 400 instead of converging.
        layer = bowl_layer()
        opt = SGD(lr=0.01)
        for _ in range(300):
            bowl_step(layer, opt, 0.01)
        self.assertGreater(bowl_loss(layer), 10.0)


class TestXorWithOptimizers(unittest.TestCase):
    """End-to-end: the optimisers drive a real NeuralNetwork on XOR."""

    def test_adam_solves_xor(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=42)
        losses = train_xor_with(net, Adam(lr=0.05), epochs=500, lr=0.05)
        self.assertEqual(net.accuracy(XOR_X, XOR_LABELS), 1.0)
        self.assertLess(losses[-1], 0.02)
        self.assertLess(losses[-1], losses[0])

    def test_rmsprop_solves_xor(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=42)
        losses = train_xor_with(net, RMSprop(lr=0.02), epochs=500, lr=0.02)
        self.assertEqual(net.accuracy(XOR_X, XOR_LABELS), 1.0)
        self.assertLess(losses[-1], 0.05)


class TestNestedWeights(unittest.TestCase):
    """Optimisers and clipping also work on deeper weights (Conv2D)."""

    def _conv(self):
        try:
            from layers import Conv2D
        except ImportError:
            self.skipTest("src/layers.py not present")
        layer = Conv2D(1, 1, 2, seed=0)  # W is 1x1x2x2, b is [0.0]
        layer.grad_w = [[[[1.0, 1.0], [1.0, 1.0]]]]
        layer.grad_b = [1.0]
        return layer

    def test_adam_updates_4d_kernels(self):
        layer = self._conv()
        before = [[[[v for v in row] for row in ch] for ch in f]
                  for f in layer.W]
        Adam(lr=0.1).step([layer])
        self.assertNotEqual(layer.W, before)
        # All four kernel grads are 1.0, so each weight moves by ~lr
        # (bias-corrected first Adam step) from its own start value.
        for f_new, f_old in zip(layer.W, before):
            for ch_new, ch_old in zip(f_new, f_old):
                for row_new, row_old in zip(ch_new, ch_old):
                    for v, orig in zip(row_new, row_old):
                        self.assertAlmostEqual(v, orig - 0.1, places=6)

    def test_global_norm_and_clipping_on_4d_grads(self):
        layer = self._conv()
        # 4 kernel grads of 1.0 + 1 bias grad of 1.0 -> norm sqrt(5).
        self.assertAlmostEqual(global_grad_norm([layer]), math.sqrt(5.0))
        before, after = clip_grad_norm([layer], max_norm=1.0)
        self.assertAlmostEqual(before, math.sqrt(5.0))
        self.assertAlmostEqual(after, 1.0, places=9)


class TestStepDecay(unittest.TestCase):
    def test_values_at_given_epochs(self):
        sched = StepDecay(lr0=0.1, drop_every=10, factor=0.5)
        self.assertAlmostEqual(sched.get_lr(0), 0.1)
        self.assertAlmostEqual(sched.get_lr(9), 0.1)
        self.assertAlmostEqual(sched.get_lr(10), 0.05)
        self.assertAlmostEqual(sched.get_lr(19), 0.05)
        self.assertAlmostEqual(sched.get_lr(20), 0.025)
        self.assertAlmostEqual(sched.get_lr(30), 0.0125)
        self.assertAlmostEqual(sched(25), 0.025)  # callable alias

    def test_factor_one_third(self):
        sched = StepDecay(lr0=0.9, drop_every=5, factor=1.0 / 3.0)
        self.assertAlmostEqual(sched.get_lr(5), 0.3)
        self.assertAlmostEqual(sched.get_lr(10), 0.1)

    def test_invalid_args_rejected(self):
        with self.assertRaises(ValueError):
            StepDecay(lr0=0.1, drop_every=0)
        with self.assertRaises(ValueError):
            StepDecay(lr0=0.1, drop_every=10, factor=1.5)
        with self.assertRaises(ValueError):
            StepDecay(lr0=0.1, drop_every=10).get_lr(-1)


class TestCosineAnnealing(unittest.TestCase):
    def test_values_at_given_epochs(self):
        sched = CosineAnnealing(lr0=0.1, T_max=100)
        self.assertAlmostEqual(sched.get_lr(0), 0.1)
        self.assertAlmostEqual(sched.get_lr(25), 0.08535533905932738)
        self.assertAlmostEqual(sched.get_lr(50), 0.05)   # halfway down
        self.assertAlmostEqual(sched.get_lr(75), 0.01464466094067262)
        self.assertAlmostEqual(sched.get_lr(100), 0.0)   # eta_min default
        self.assertAlmostEqual(sched.get_lr(150), 0.0)   # pinned at eta_min

    def test_eta_min_floor(self):
        sched = CosineAnnealing(lr0=0.1, T_max=10, eta_min=0.01)
        self.assertAlmostEqual(sched.get_lr(10), 0.01)
        self.assertAlmostEqual(sched.get_lr(5), 0.055)

    def test_warm_restarts(self):
        sched = CosineAnnealing(lr0=0.1, T_max=10, warm_restarts=True)
        self.assertAlmostEqual(sched.get_lr(0), 0.1)
        self.assertAlmostEqual(sched.get_lr(10), 0.1)   # new cycle: back up
        self.assertAlmostEqual(sched.get_lr(15), 0.05)  # mid second cycle
        self.assertAlmostEqual(sched.get_lr(20), 0.1)   # third cycle starts

    def test_warm_restarts_with_cycle_mult(self):
        # Cycles of length 10, then 20: epoch 25 is mid second cycle.
        sched = CosineAnnealing(lr0=0.1, T_max=10, warm_restarts=True,
                                cycle_mult=2)
        self.assertAlmostEqual(sched.get_lr(10), 0.1)
        self.assertAlmostEqual(sched.get_lr(20), 0.05)
        self.assertAlmostEqual(sched.get_lr(30), 0.1)


class TestGradientClipping(unittest.TestCase):
    def _layer_with_grads(self, gw, gb):
        layer = Dense(len(gw[0]), len(gw), random.Random(0))
        layer.grad_w = [row[:] for row in gw]
        layer.grad_b = list(gb)
        return layer

    def test_clipping_caps_global_norm(self):
        # grads across two layers: 3^2 + 1^2 + 4^2 + 2^2 = 30,
        # so the global norm is sqrt(30).
        l1 = self._layer_with_grads([[3.0, 0.0]], [1.0])
        l2 = self._layer_with_grads([[4.0, 0.0]], [2.0])
        before = global_grad_norm([l1, l2])
        self.assertAlmostEqual(before, math.sqrt(30.0))
        norm_before, norm_after = clip_grad_norm([l1, l2], max_norm=1.0)
        self.assertAlmostEqual(norm_before, math.sqrt(30.0))
        self.assertAlmostEqual(norm_after, 1.0, places=9)
        # Every gradient scaled by the same factor 1/sqrt(30).
        self.assertAlmostEqual(l1.grad_w[0][0], 3.0 / math.sqrt(30.0))
        self.assertAlmostEqual(l2.grad_b[0], 2.0 / math.sqrt(30.0))

    def test_small_norm_is_left_alone(self):
        layer = self._layer_with_grads([[0.1, 0.2]], [0.3])
        before_w = [row[:] for row in layer.grad_w]
        norm_before, norm_after = clip_grad_norm([layer], max_norm=5.0)
        self.assertEqual(norm_before, norm_after)
        self.assertEqual(layer.grad_w, before_w)

    def test_zero_gradients_do_not_crash(self):
        layer = self._layer_with_grads([[0.0, 0.0]], [0.0])
        norm_before, norm_after = clip_grad_norm([layer], max_norm=1.0)
        self.assertEqual((norm_before, norm_after), (0.0, 0.0))

    def test_non_trainable_layers_are_skipped(self):
        from neuralnet import Activation
        layer = self._layer_with_grads([[3.0]], [4.0])
        clip_grad_norm([Activation("tanh"), layer], max_norm=1.0)
        self.assertAlmostEqual(global_grad_norm([layer]), 1.0, places=9)


class TestEarlyStopping(unittest.TestCase):
    def test_triggers_on_plateau_and_reports_best_epoch(self):
        stop = EarlyStopping(patience=2)
        metrics = [1.0, 0.9, 0.8, 0.8, 0.8, 0.8]
        stopped_at = None
        for epoch, value in enumerate(metrics):
            if stop.update(value, epoch):
                stopped_at = epoch
                break
        self.assertTrue(stop.should_stop)
        self.assertEqual(stopped_at, 4)       # 2 bad epochs after best
        self.assertEqual(stop.best_epoch, 2)  # first epoch at 0.8
        self.assertAlmostEqual(stop.best_value, 0.8)
        self.assertEqual(stop.stopped_epoch, 4)

    def test_does_not_trigger_while_improving(self):
        stop = EarlyStopping(patience=2)
        for epoch, value in enumerate([1.0, 0.9, 0.8, 0.7, 0.6]):
            self.assertFalse(stop.update(value, epoch))
        self.assertEqual(stop.best_epoch, 4)

    def test_min_delta_ignores_tiny_improvements(self):
        # Improvements smaller than min_delta do not reset the patience.
        stop = EarlyStopping(patience=2, min_delta=0.01)
        self.assertFalse(stop.update(1.00, 0))
        self.assertFalse(stop.update(0.995, 1))  # better by only 0.005
        self.assertTrue(stop.update(0.994, 2))   # second bad epoch: stop
        self.assertEqual(stop.best_epoch, 0)
        self.assertAlmostEqual(stop.best_value, 1.00)

    def test_mode_max_watches_accuracy(self):
        stop = EarlyStopping(patience=1, mode="max")
        self.assertFalse(stop.update(0.80, 0))
        self.assertFalse(stop.update(0.85, 1))
        self.assertTrue(stop.update(0.85, 2))   # no improvement: stop
        self.assertEqual(stop.best_epoch, 1)
        self.assertAlmostEqual(stop.best_value, 0.85)

    def test_invalid_args_rejected(self):
        with self.assertRaises(ValueError):
            EarlyStopping(patience=0)
        with self.assertRaises(ValueError):
            EarlyStopping(patience=3, mode="sideways")


if __name__ == "__main__":
    unittest.main()
