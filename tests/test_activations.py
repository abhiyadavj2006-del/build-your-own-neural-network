"""Unit tests for the activations and losses in neuralnet.py.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_activations.py
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import (apply_activation, apply_activation_deriv,  # noqa: E402
                       binary_cross_entropy, cross_entropy_loss, mse_loss,
                       relu, sigmoid, softmax, tanh)


class TestActivations(unittest.TestCase):
    def test_sigmoid(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertAlmostEqual(sigmoid(100.0), 1.0, places=6)
        self.assertAlmostEqual(sigmoid(-100.0), 0.0, places=6)

    def test_sigmoid_deriv(self):
        # f'(0) = 0.5 * (1 - 0.5) = 0.25
        from neuralnet import sigmoid_deriv
        self.assertAlmostEqual(sigmoid_deriv(0.5), 0.25)

    def test_tanh(self):
        self.assertAlmostEqual(tanh(0.0), 0.0)
        self.assertAlmostEqual(tanh(1.0), math.tanh(1.0))

    def test_tanh_deriv(self):
        from neuralnet import tanh_deriv
        self.assertAlmostEqual(tanh_deriv(0.0), 1.0)   # 1 - 0^2
        self.assertAlmostEqual(tanh_deriv(1.0), 0.0)   # 1 - 1^2

    def test_relu(self):
        self.assertEqual(relu(3.5), 3.5)
        self.assertEqual(relu(-2.0), 0.0)
        self.assertEqual(relu(0.0), 0.0)

    def test_softmax_sums_to_one(self):
        probs = softmax([1.0, 2.0, 3.0])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertTrue(all(0.0 < p < 1.0 for p in probs))
        # largest logit -> largest probability
        self.assertEqual(probs.index(max(probs)), 2)

    def test_softmax_numerically_stable(self):
        probs = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertTrue(all(math.isfinite(p) for p in probs))

    def test_apply_activation(self):
        self.assertEqual(apply_activation([0.0, -1.0, 2.0], "relu"),
                         [0.0, 0.0, 2.0])
        self.assertEqual(apply_activation([0.0], "sigmoid"), [0.5])

    def test_softmax_has_no_elementwise_deriv(self):
        with self.assertRaises(ValueError):
            apply_activation_deriv([0.5, 0.5], "softmax")


class TestLosses(unittest.TestCase):
    def test_mse(self):
        self.assertAlmostEqual(mse_loss([1.0, 2.0], [1.0, 2.0]), 0.0)
        self.assertAlmostEqual(mse_loss([0.0], [1.0]), 1.0)

    def test_binary_cross_entropy(self):
        # confident correct prediction -> tiny loss
        self.assertLess(binary_cross_entropy([0.99], [1.0]), 0.02)
        # confident wrong prediction -> large loss
        self.assertGreater(binary_cross_entropy([0.01], [1.0]), 4.0)
        # coin flip -> ln(2)
        self.assertAlmostEqual(binary_cross_entropy([0.5], [1.0]),
                               math.log(2))

    def test_cross_entropy(self):
        # perfect prediction -> ~0
        self.assertLess(cross_entropy_loss([1.0, 0.0, 0.0],
                                           [1.0, 0.0, 0.0]), 1e-9)
        # uniform over 3 classes -> ln(3)
        self.assertAlmostEqual(
            cross_entropy_loss([1 / 3, 1 / 3, 1 / 3], [1.0, 0.0, 0.0]),
            math.log(3))


if __name__ == "__main__":
    unittest.main()
