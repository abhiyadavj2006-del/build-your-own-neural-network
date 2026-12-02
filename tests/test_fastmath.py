"""Unit tests for the flat-math helpers in fastmath.py.

Every test compares against the reference implementation in
neuralnet.py / layers.py: the fast version must agree to within 1e-9.
Fixed seeds everywhere, so the tests are deterministic.

Run:  python3 tests/run_tests.py
   or python3 tests/test_fastmath.py
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastmath import (  # noqa: E402
    FlatMatrix, conv2d_im2col, flat_matmul, flat_matmul_ikj, flat_matvec,
    flat_outer, flat_transpose, flat_vecmat, flatten, im2col, unflatten,
)
from layers import Conv2D  # noqa: E402
from neuralnet import matmul, matvec, outer, transpose, vecmat  # noqa: E402

TOL = 1e-9


def rand_nested(r, c, rng):
    return [[rng.uniform(-1, 1) for _ in range(c)] for _ in range(r)]


def max_abs_diff_nested(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def max_abs_diff_3d(a, b):
    return max(abs(x - y)
               for pa, pb in zip(a, b)
               for ra, rb in zip(pa, pb)
               for x, y in zip(ra, rb))


class TestFlatMatrix(unittest.TestCase):
    def test_flatten_round_trip(self):
        m = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        flat = flatten(m)
        self.assertEqual((flat.rows, flat.cols), (2, 3))
        self.assertEqual(flat.data, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(unflatten(flat), m)
        self.assertEqual(flat.to_nested(), m)

    def test_flatten_ragged_raises(self):
        with self.assertRaises(ValueError):
            flatten([[1, 2], [3]])

    def test_flatten_bad_size_raises(self):
        with self.assertRaises(ValueError):
            FlatMatrix([1.0, 2.0, 3.0], 2, 2)

    def test_flat_transpose_matches_reference(self):
        rng = random.Random(1)
        m = rand_nested(4, 7, rng)
        self.assertEqual(flat_transpose(flatten(m)).to_nested(),
                         transpose(m))


class TestFlatMatmul(unittest.TestCase):
    def _check(self, a, b):
        got = flat_matmul(flatten(a), flatten(b)).to_nested()
        want = matmul(a, b)
        self.assertEqual(len(got), len(want))
        self.assertEqual(len(got[0]), len(want[0]))
        self.assertLessEqual(max_abs_diff_nested(got, want), TOL)

    def test_small(self):
        self._check([[1, 2], [3, 4]], [[5, 6], [7, 8]])

    def test_1xn_times_nx1(self):
        self._check([[1, 2, 3]], [[4], [5], [6]])

    def test_nx1_times_1xn(self):
        self._check([[1], [2], [3]], [[4, 5, 6]])

    def test_1x1(self):
        self._check([[2.5]], [[4.0]])

    def test_rectangular(self):
        rng = random.Random(2)
        self._check(rand_nested(3, 5, rng), rand_nested(5, 2, rng))

    def test_random_37x53(self):
        # Fixed seed: the same matrices every run.
        rng = random.Random(1234)
        a = rand_nested(37, 53, rng)
        b = rand_nested(53, 29, rng)
        self._check(a, b)

    def test_random_64x64(self):
        rng = random.Random(99)
        self._check(rand_nested(64, 64, rng), rand_nested(64, 64, rng))

    def test_bad_shape_raises(self):
        with self.assertRaises(ValueError):
            flat_matmul(flatten([[1, 2]]), flatten([[1, 2]]))

    def test_ikj_is_bit_identical_to_reference(self):
        rng = random.Random(5)
        a = rand_nested(9, 7, rng)
        b = rand_nested(7, 11, rng)
        got = flat_matmul_ikj(flatten(a), flatten(b)).to_nested()
        self.assertEqual(got, matmul(a, b))

    def test_repeat_is_identical(self):
        """Running the same computation twice gives identical results."""
        rng = random.Random(6)
        a, b = flatten(rand_nested(17, 13, rng)), flatten(rand_nested(13, 19, rng))
        first = flat_matmul(a, b)
        second = flat_matmul(a, b)
        self.assertEqual(first, second)
        self.assertEqual(first.data, second.data)


class TestFlatVecOps(unittest.TestCase):
    def test_matvec(self):
        rng = random.Random(7)
        for rows, cols in ((1, 5), (5, 1), (4, 4), (13, 29)):
            m = rand_nested(rows, cols, rng)
            v = [rng.uniform(-1, 1) for _ in range(cols)]
            got = flat_matvec(flatten(m), v)
            want = matvec(m, v)
            self.assertEqual(len(got), len(want))
            self.assertLessEqual(
                max(abs(x - y) for x, y in zip(got, want)), TOL)

    def test_matvec_bad_size_raises(self):
        with self.assertRaises(ValueError):
            flat_matvec(flatten([[1, 2], [3, 4]]), [1, 2, 3])

    def test_vecmat(self):
        rng = random.Random(8)
        for rows, cols in ((1, 5), (5, 1), (4, 4), (11, 7)):
            m = rand_nested(rows, cols, rng)
            v = [rng.uniform(-1, 1) for _ in range(rows)]
            got = flat_vecmat(v, flatten(m))
            want = vecmat(v, m)
            self.assertLessEqual(
                max(abs(x - y) for x, y in zip(got, want)), TOL)

    def test_outer(self):
        rng = random.Random(9)
        a = [rng.uniform(-1, 1) for _ in range(5)]
        b = [rng.uniform(-1, 1) for _ in range(3)]
        self.assertEqual(flat_outer(a, b).to_nested(), outer(a, b))

    def test_vec_ops_repeat_is_identical(self):
        rng = random.Random(10)
        m = flatten(rand_nested(6, 6, rng))
        v = [rng.uniform(-1, 1) for _ in range(6)]
        self.assertEqual(flat_matvec(m, v), flat_matvec(m, v))
        self.assertEqual(flat_vecmat(v, m), flat_vecmat(v, m))


class TestIm2colConv(unittest.TestCase):
    def _check(self, conv, x):
        got = conv2d_im2col(conv, x)
        want = conv.forward(x)
        self.assertEqual(len(got), len(want))
        self.assertEqual(len(got[0]), len(want[0]))
        self.assertLessEqual(max_abs_diff_3d(got, want), TOL)

    def _rand_input(self, c, h, w, seed):
        rng = random.Random(seed)
        return [[[rng.uniform(-1, 1) for _ in range(w)]
                 for _ in range(h)] for _ in range(c)]

    def test_valid_stride1(self):
        conv = Conv2D(2, 3, 3, stride=1, padding="valid", seed=11)
        self._check(conv, self._rand_input(2, 5, 5, 11))

    def test_same_stride1(self):
        conv = Conv2D(2, 3, 3, stride=1, padding="same", seed=12)
        self._check(conv, self._rand_input(2, 5, 5, 12))

    def test_same_stride2(self):
        conv = Conv2D(3, 4, 3, stride=2, padding="same", seed=13)
        self._check(conv, self._rand_input(3, 7, 6, 13))

    def test_valid_stride2(self):
        conv = Conv2D(1, 2, 2, stride=2, padding="valid", seed=14)
        self._check(conv, self._rand_input(1, 6, 6, 14))

    def test_1x1_kernel(self):
        conv = Conv2D(3, 2, 1, stride=1, padding="valid", seed=15)
        self._check(conv, self._rand_input(3, 4, 4, 15))

    def test_rectangular_kernel(self):
        conv = Conv2D(2, 2, (2, 3), stride=1, padding="same", seed=16)
        self._check(conv, self._rand_input(2, 5, 4, 16))

    def test_im2col_shape(self):
        x = self._rand_input(2, 5, 5, 17)
        cols, oh, ow = im2col(x, 3, 3, stride=1, padding="valid")
        self.assertEqual((cols.rows, cols.cols), (2 * 3 * 3, 3 * 3))
        self.assertEqual((oh, ow), (3, 3))
        cols, oh, ow = im2col(x, 3, 3, stride=1, padding="same")
        self.assertEqual((cols.rows, cols.cols), (2 * 3 * 3, 5 * 5))
        self.assertEqual((oh, ow), (5, 5))

    def test_im2col_bad_padding_raises(self):
        with self.assertRaises(ValueError):
            im2col(self._rand_input(1, 4, 4, 18), 3, 3, padding="circular")

    def test_im2col_kernel_too_big_raises(self):
        with self.assertRaises(ValueError):
            im2col(self._rand_input(1, 2, 2, 19), 3, 3, padding="valid")

    def test_repeat_is_identical(self):
        """Running the same convolution twice gives identical results."""
        conv = Conv2D(2, 3, 3, stride=1, padding="same", seed=20)
        x = self._rand_input(2, 5, 5, 20)
        self.assertEqual(conv2d_im2col(conv, x), conv2d_im2col(conv, x))


if __name__ == "__main__":
    unittest.main()
