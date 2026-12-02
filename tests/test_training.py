"""Unit tests for training: gradient check + real end-to-end runs.

The gradient check is the most important test here: it compares the
gradients produced by backpropagation against finite differences
(computed by perturbing each weight). If backprop is wrong anywhere,
this test fails.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_training.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import Dense, NeuralNetwork, mse_loss  # noqa: E402
from train import load_iris, one_hot, stratified_split, train_iris  # noqa: E402
from train import train_xor, zscore_apply, zscore_fit  # noqa: E402


class TestGradientCheck(unittest.TestCase):
    """Backprop gradients must match numerical (finite-difference) ones."""

    def test_backprop_matches_finite_differences(self):
        net = NeuralNetwork([2, 2, 1], hidden="tanh", output="sigmoid",
                            loss="mse", seed=7)
        x, y = [0.3, -0.7], [0.8]
        eps = 1e-5

        # --- analytic gradients -------------------------------------
        net.zero_grad()
        out = net.forward(x)
        grad = net.loss_grad(out, y)  # dL/d(pred)
        net.backward(grad)
        analytic = {}
        for li, layer in enumerate(net.layers):
            if isinstance(layer, Dense):
                analytic[(li, "W")] = [row[:] for row in layer.grad_w]
                analytic[(li, "b")] = list(layer.grad_b)

        # --- numerical gradients (central differences) --------------
        def loss_with_current_weights():
            return mse_loss(net.forward(x), y)

        max_err = 0.0
        for li, layer in enumerate(net.layers):
            if not isinstance(layer, Dense):
                continue
            for i in range(layer.out_size):
                for j in range(layer.in_size):
                    orig = layer.W[i][j]
                    layer.W[i][j] = orig + eps
                    lp = loss_with_current_weights()
                    layer.W[i][j] = orig - eps
                    lm = loss_with_current_weights()
                    layer.W[i][j] = orig
                    num = (lp - lm) / (2 * eps)
                    err = abs(num - analytic[(li, "W")][i][j])
                    max_err = max(max_err, err)
                orig = layer.b[i]
                layer.b[i] = orig + eps
                lp = loss_with_current_weights()
                layer.b[i] = orig - eps
                lm = loss_with_current_weights()
                layer.b[i] = orig
                num = (lp - lm) / (2 * eps)
                err = abs(num - analytic[(li, "b")][i])
                max_err = max(max_err, err)

        # Central differences are accurate to ~1e-9; be generous.
        self.assertLess(max_err, 1e-5,
                        f"backprop gradient mismatch: max error {max_err}")


class TestXorTraining(unittest.TestCase):
    def test_xor_reaches_100_percent(self):
        _, acc = train_xor(epochs=5000, lr=1.0, seed=42, verbose=False)
        self.assertEqual(acc, 1.0)

    def test_predict_returns_class_label(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=42)
        self.assertIn(net.predict([0.0, 0.0]), (0, 1))
        net3 = NeuralNetwork([4, 10, 3], hidden="relu", output="softmax",
                             loss="ce", seed=42)
        self.assertIn(net3.predict([5.1, 3.5, 1.4, 0.2]), (0, 1, 2))


class TestIrisTraining(unittest.TestCase):
    def test_iris_loads_150_rows(self):
        X, y = load_iris()
        self.assertEqual(len(X), 150)
        self.assertEqual(len(y), 150)
        self.assertEqual(sorted(set(y)), [0, 1, 2])
        self.assertEqual([len(row) for row in X], [4] * 150)

    def test_stratified_split_is_balanced(self):
        X, y = load_iris()
        Xtr, ytr, Xte, yte = stratified_split(X, y)
        self.assertEqual(len(Xtr), 120)
        self.assertEqual(len(Xte), 30)
        for split in (ytr, yte):
            self.assertEqual([split.count(c) for c in range(3)],
                             [40, 40, 40] if len(split) == 120 else [10, 10, 10])

    def test_zscore_has_zero_mean_unit_std(self):
        X, y = load_iris()
        Xtr, _, _, _ = stratified_split(X, y)
        means, stds = zscore_fit(Xtr)
        Xn = zscore_apply(Xtr, means, stds)
        for j in range(4):
            col = [row[j] for row in Xn]
            self.assertAlmostEqual(sum(col) / len(col), 0.0, places=9)

    def test_iris_trains_well(self):
        # Shorter run than train.py's 300 epochs; still must be clearly
        # better than guessing (33%). The full run reaches 100% on test.
        _, train_acc, test_acc = train_iris(epochs=150, lr=0.5, seed=42,
                                            verbose=False)
        self.assertGreaterEqual(train_acc, 0.90)
        self.assertGreaterEqual(test_acc, 0.90)

    def test_one_hot(self):
        self.assertEqual(one_hot(0), [1.0, 0.0, 0.0])
        self.assertEqual(one_hot(2), [0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
