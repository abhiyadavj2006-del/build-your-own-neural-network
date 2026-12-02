"""
accel -- OPTIONAL C accelerator for the from-scratch neural network.

The pure-Python implementation in ``neuralnet.py`` is and remains the
default reference: every test in this project passes with or without
this package. This package only *speeds up* one hot spot -- flat
row-major float64 matmul -- when its C shared library has been built
(see ``build.sh``) and loads successfully. Otherwise it falls back to
the pure-Python reference silently, with no error.

Usage
-----
    from accel import matmul_flat, ACCEL_AVAILABLE

    c = matmul_flat(a_flat, b_flat, m, k, n)   # lists of floats

``matmul_flat`` takes flat row-major lists (lengths m*k and k*n) and
returns a flat row-major list of length m*n.

The library path can be overridden for testing with
``load_lib(path)``; pass a nonexistent path (or ``None`` after
unloading) to force the pure-Python fallback.
"""

import ctypes
import os

__all__ = [
    "matmul_flat",
    "matmul_flat_py",
    "ACCEL_AVAILABLE",
    "LIB_PATH",
    "load_lib",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_LIB = os.path.join(_HERE, "_matmul.so")

# Path of the shared library we tried to load (None if none found).
LIB_PATH = _DEFAULT_LIB if os.path.exists(_DEFAULT_LIB) else None
# True only when the C kernel is loaded and callable.
ACCEL_AVAILABLE = False
_lib = None


def _matmul_flat_py(a, b, m, k, n):
    """Pure-Python reference matmul on flat row-major lists.

    Same i-k-j accumulation order as ``neuralnet.matmul`` (and as the
    C kernel), so results agree to within floating-point round-off.
    """
    out = [0.0] * (m * n)
    for i in range(m):
        a_base = i * k
        c_base = i * n
        for p in range(k):
            av = a[a_base + p]
            if av == 0.0:
                continue
            b_base = p * n
            for j in range(n):
                out[c_base + j] += av * b[b_base + j]
    return out


def matmul_flat_py(a, b, m, k, n):
    """Public pure-Python reference on flat arrays (for comparison)."""
    _validate(a, b, m, k, n)
    return _matmul_flat_py(a, b, m, k, n)


def _validate(a, b, m, k, n):
    for name, v in (("m", m), ("k", k), ("n", n)):
        if not isinstance(v, int) or isinstance(v, bool):
            raise TypeError("matmul_flat: %s must be an int, got %r" % (name, v))
        if v < 0:
            raise ValueError("matmul_flat: %s must be >= 0, got %d" % (name, v))
    if len(a) != m * k:
        raise ValueError(
            "matmul_flat: len(a)=%d != m*k=%d" % (len(a), m * k))
    if len(b) != k * n:
        raise ValueError(
            "matmul_flat: len(b)=%d != k*n=%d" % (len(b), k * n))


def load_lib(path=None):
    """(Re)load the C shared library.

    ``path`` defaults to ``src/accel/_matmul.so`` next to this file.
    Returns True if the C kernel is now available, False otherwise
    (missing file, unloadable library, missing symbol). Never raises
    for a bad path -- the caller just gets the pure-Python fallback.
    """
    global _lib, ACCEL_AVAILABLE, LIB_PATH
    _lib = None
    ACCEL_AVAILABLE = False
    LIB_PATH = None
    if path is None:
        path = _DEFAULT_LIB
    if not path or not os.path.exists(path):
        return False
    try:
        lib = ctypes.CDLL(path)
        fn = lib.matmul_flat
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        fn.restype = None
    except (OSError, AttributeError):
        return False
    _lib = lib
    ACCEL_AVAILABLE = True
    LIB_PATH = os.path.abspath(path)
    return True


def matmul_flat(a, b, m, k, n):
    """Multiply flat row-major A (m x k) by B (k x n) -> flat C (m x n).

    Uses the C kernel when it is built and loadable, otherwise the
    pure-Python reference. Never fails because the accelerator is
    missing -- the fallback is silent and exact.
    """
    _validate(a, b, m, k, n)
    if m == 0 or n == 0:
        return [0.0] * (m * n)
    if _lib is not None:
        a_arr = (ctypes.c_double * (m * k))(*a)
        b_arr = (ctypes.c_double * (k * n))(*b)
        c_arr = (ctypes.c_double * (m * n))()
        _lib.matmul_flat(a_arr, b_arr, c_arr, m, k, n)
        return list(c_arr)
    return _matmul_flat_py(a, b, m, k, n)


# Try to load the accelerator on import; failure is fine.
load_lib()
