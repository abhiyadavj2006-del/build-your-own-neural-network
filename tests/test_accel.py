"""Tests for the optional C matmul accelerator (src/accel/).

These tests must PASS both with and without the built .so:
  - correctness of the pure-Python reference always runs;
  - C-kernel assertions are skipped gracefully when the library is
    not built / not loadable;
  - the fallback (library absent) is explicitly tested by pointing
    the wrapper at a missing path and checking results are still
    correct.
"""

import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import accel  # noqa: E402
from accel import matmul_flat, matmul_flat_py  # noqa: E402


def rand_flat(rows, cols, rng):
    return [rng.uniform(-2.0, 2.0) for _ in range(rows * cols)]


def close(a, b, tol=1e-9):
    """Element-wise closeness with a scale-aware tolerance."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if abs(x - y) > tol * max(1.0, abs(x), abs(y)):
            return False
    return True


class TestPurePythonReference(unittest.TestCase):
    def test_known_2x3_times_3x2(self):
        a = [1, 2, 3, 4, 5, 6]          # 2x3
        b = [7, 8, 9, 10, 11, 12]       # 3x2
        self.assertEqual(matmul_flat_py(a, b, 2, 3, 2),
                         [58.0, 64.0, 139.0, 154.0])

    def test_identity(self):
        rng = random.Random(1)
        a = rand_flat(4, 4, rng)
        ident = [1.0 if i == j else 0.0 for i in range(4) for j in range(4)]
        self.assertTrue(close(matmul_flat_py(a, ident, 4, 4, 4), a))
        self.assertTrue(close(matmul_flat_py(ident, a, 4, 4, 4), a))

    def test_1xN_and_Nx1(self):
        row = [1.0, 2.0, 3.0, 4.0]      # 1x4
        col = [5.0, 6.0, 7.0, 8.0]      # 4x1
        self.assertEqual(matmul_flat_py(row, col, 1, 4, 1), [70.0])
        self.assertEqual(matmul_flat_py(col, row, 4, 1, 4),
                         [5.0, 10.0, 15.0, 20.0,
                          6.0, 12.0, 18.0, 24.0,
                          7.0, 14.0, 21.0, 28.0,
                          8.0, 16.0, 24.0, 32.0])

    def test_1x1(self):
        self.assertEqual(matmul_flat_py([3.0], [4.0], 1, 1, 1), [12.0])

    def test_zero_inner_dimension(self):
        self.assertEqual(matmul_flat_py([], [], 2, 0, 3),
                         [0.0] * 6)
        self.assertEqual(matmul_flat_py([], [], 0, 5, 0), [])

    def test_zero_entries(self):
        a = [0.0, 0.0, 0.0, 0.0]
        b = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(matmul_flat_py(a, b, 2, 2, 2), [0.0] * 4)

    def test_bad_shapes_raise(self):
        with self.assertRaises(ValueError):
            matmul_flat_py([1.0, 2.0], [1.0] * 4, 1, 3, 2)
        with self.assertRaises(ValueError):
            matmul_flat_py([1.0] * 4, [1.0, 2.0], 2, 2, 2)
        with self.assertRaises(ValueError):
            matmul_flat_py([1.0], [1.0], -1, 1, 1)


@unittest.skipUnless(accel.ACCEL_AVAILABLE,
                     "C accelerator not built/loaded -- skipping C checks")
class TestCKernel(unittest.TestCase):
    """C result vs pure-Python result, several sizes incl. edges."""

    SIZES = [(1, 1, 1), (1, 5, 1), (1, 4, 7), (7, 1, 4),
             (2, 3, 2), (3, 4, 2), (5, 5, 5), (17, 13, 29),
             (32, 48, 16), (64, 64, 64)]

    def test_c_matches_python(self):
        rng = random.Random(42)
        for (m, k, n) in self.SIZES:
            with self.subTest(m=m, k=k, n=n):
                a = rand_flat(m, k, rng)
                b = rand_flat(k, n, rng)
                c_result = matmul_flat(a, b, m, k, n)
                py_result = matmul_flat_py(a, b, m, k, n)
                self.assertTrue(
                    close(c_result, py_result),
                    "C vs Python mismatch at %dx%dx%d" % (m, k, n))

    def test_c_known_values(self):
        a = [1, 2, 3, 4, 5, 6]
        b = [7, 8, 9, 10, 11, 12]
        self.assertEqual(matmul_flat(a, b, 2, 3, 2),
                         [58.0, 64.0, 139.0, 154.0])

    def test_c_zero_inner_dimension(self):
        self.assertEqual(matmul_flat([], [], 2, 0, 3), [0.0] * 6)

    def test_c_uses_library(self):
        self.assertTrue(accel.ACCEL_AVAILABLE)
        self.assertIsNotNone(accel.LIB_PATH)


class TestFallback(unittest.TestCase):
    """The wrapper must work when the library is absent."""

    def setUp(self):
        self._was_available = accel.ACCEL_AVAILABLE
        self._lib_path = accel.LIB_PATH

    def tearDown(self):
        # Restore whatever state the module had on import.
        accel.load_lib(self._lib_path)

    def test_fallback_with_missing_lib(self):
        accel.load_lib(os.path.join(HERE, "does-not-exist.so"))
        self.assertFalse(accel.ACCEL_AVAILABLE)
        rng = random.Random(7)
        for (m, k, n) in [(1, 4, 1), (4, 1, 4), (2, 3, 2), (9, 7, 5)]:
            with self.subTest(m=m, k=k, n=n):
                a = rand_flat(m, k, rng)
                b = rand_flat(k, n, rng)
                self.assertTrue(
                    close(matmul_flat(a, b, m, k, n),
                          matmul_flat_py(a, b, m, k, n)))

    def test_load_lib_missing_path_returns_false(self):
        self.assertFalse(accel.load_lib("/nonexistent/dir/_matmul.so"))
        self.assertFalse(accel.ACCEL_AVAILABLE)

    def test_wrapper_result_identical_either_way(self):
        """Same answer via C (if present) and via forced fallback."""
        rng = random.Random(99)
        a = rand_flat(8, 6, rng)
        b = rand_flat(6, 5, rng)
        fast = matmul_flat(a, b, 8, 6, 5)
        accel.load_lib(os.path.join(HERE, "does-not-exist.so"))
        slow = matmul_flat(a, b, 8, 6, 5)
        self.assertTrue(close(fast, slow))
        self.assertTrue(close(slow, matmul_flat_py(a, b, 8, 6, 5)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
