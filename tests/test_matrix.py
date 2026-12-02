"""Unit tests for the matrix helpers in neuralnet.py.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_matrix.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import matmul, matvec, outer, transpose, vec_add, vecmat  # noqa: E402


class TestMatrix(unittest.TestCase):
    def test_matmul(self):
        A = [[1, 2], [3, 4]]
        B = [[5, 6], [7, 8]]
        self.assertEqual(matmul(A, B), [[19, 22], [43, 50]])

    def test_matmul_rectangular(self):
        A = [[1, 2, 3]]
        B = [[4], [5], [6]]
        self.assertEqual(matmul(A, B), [[32]])

    def test_matmul_bad_shape(self):
        with self.assertRaises(ValueError):
            matmul([[1, 2]], [[1, 2]])

    def test_transpose(self):
        self.assertEqual(transpose([[1, 2, 3], [4, 5, 6]]),
                         [[1, 4], [2, 5], [3, 6]])

    def test_matvec(self):
        self.assertEqual(matvec([[1, 2], [3, 4]], [5, 6]), [17, 39])

    def test_vecmat(self):
        # [1, 2] . [[1, 0], [0, 1]] == [1, 2]
        self.assertEqual(vecmat([1, 2], [[1, 0], [0, 1]]), [1, 2])
        self.assertEqual(vecmat([1, 2], [[1, 2], [3, 4]]), [7, 10])

    def test_outer(self):
        self.assertEqual(outer([1, 2], [3, 4]), [[3, 4], [6, 8]])

    def test_vec_add(self):
        self.assertEqual(vec_add([1, 2], [10, 20]), [11, 22])


if __name__ == "__main__":
    unittest.main()
