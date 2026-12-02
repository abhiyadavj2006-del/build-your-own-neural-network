"""Benchmark: pure-Python matmul vs the optional C accelerator.

Measures the SAME workload both ways and prints real timings:

  * 200x200 and 500x500 square matmuls (raw kernel speed)
  * one realistic workload: a single forward + backward step of a
    196 -> 64 -> 10 MLP on one 196-dim input (the kind of step the
    MNIST demo does per sample), expressed as flat matmuls

Pure-Python numbers use the same code path the C kernel replaces
(``accel.matmul_flat_py`` -- the identical i-k-j algorithm as
``neuralnet.matmul``); the list-of-lists ``neuralnet.matmul`` timing
is shown for 200x200 as an extra reference point.

Run:  python3 benchmarks/accel_bench.py
"""

import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import accel  # noqa: E402
from accel import matmul_flat, matmul_flat_py  # noqa: E402
from neuralnet import matmul as nn_matmul  # noqa: E402


def _time(fn, reps):
    """Best-of-reps wall time for one call of fn() (seconds)."""
    fn()  # warm-up (also faults pages in for the C path)
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def _rand_flat(rows, cols, rng):
    return [rng.uniform(-1.0, 1.0) for _ in range(rows * cols)]


def _to_nested(flat, rows, cols):
    return [flat[i * cols:(i + 1) * cols] for i in range(rows)]


def _bench_square(size, reps):
    rng = random.Random(1234)
    a = _rand_flat(size, size, rng)
    b = _rand_flat(size, size, rng)
    py = _time(lambda: matmul_flat_py(a, b, size, size, size), reps)
    c = None
    if accel.ACCEL_AVAILABLE:
        c = _time(lambda: matmul_flat(a, b, size, size, size), reps)
    return py, c


def _bench_mlp_step(reps):
    """One 196->64->10 forward + backward step, flat matmuls only.

    Forward:  h = W1 . x        (64x196 times 196x1)
              y = W2 . h        (10x64  times 64x1)
    Backward: dW2 = d . h^T     (10x1   times 1x64)
              dW1 = dh . x^T    (64x1   times 1x196)
    The four matmuls above are the whole matmul cost of the step.
    """
    rng = random.Random(7)
    x = _rand_flat(196, 1, rng)
    w1 = _rand_flat(64, 196, rng)
    w2 = _rand_flat(10, 64, rng)
    d = _rand_flat(10, 1, rng)      # output gradient
    dh = _rand_flat(64, 1, rng)     # hidden gradient

    def step_py():
        h = matmul_flat_py(w1, x, 64, 196, 1)
        matmul_flat_py(w2, h, 10, 64, 1)
        matmul_flat_py(d, _transpose_flat(h, 64), 10, 1, 64)
        matmul_flat_py(dh, _transpose_flat(x, 196), 64, 1, 196)

    def step_c():
        h = matmul_flat(w1, x, 64, 196, 1)
        matmul_flat(w2, h, 10, 64, 1)
        matmul_flat(d, _transpose_flat(h, 64), 10, 1, 64)
        matmul_flat(dh, _transpose_flat(x, 196), 64, 1, 196)

    py = _time(step_py, reps)
    c = _time(step_c, reps) if accel.ACCEL_AVAILABLE else None
    return py, c


def _transpose_flat(col, n):
    """Transpose a flat n x 1 column vector into a flat 1 x n row."""
    return list(col)


def main():
    print("C accelerator available: %s" % accel.ACCEL_AVAILABLE)
    if accel.ACCEL_AVAILABLE:
        print("C library: %s" % accel.LIB_PATH)
    else:
        print("C library: NOT BUILT/LOADED -- run src/accel/build.sh, "
              "then re-run this benchmark for the C column.")
    print()
    print("%-28s %12s %12s %10s" % ("workload", "pure Py (s)", "C (s)", "speedup"))
    print("-" * 66)

    results = []
    for size, reps in ((200, 3), (500, 2)):
        py, c = _bench_square(size, reps)
        speed = (py / c) if c else None
        results.append((py, c))
        print("%-28s %12.4f %12s %10s" % (
            "%dx%d matmul" % (size, size), py,
            ("%.4f" % c) if c is not None else "n/a",
            ("%.1fx" % speed) if speed else "n/a"))

    # Extra reference: list-of-lists neuralnet.matmul on 200x200.
    rng = random.Random(1234)
    a2 = _to_nested(_rand_flat(200, 200, rng), 200, 200)
    b2 = _to_nested(_rand_flat(200, 200, rng), 200, 200)
    nn = _time(lambda: nn_matmul(a2, b2), 1)
    print("%-28s %12.4f %12s %10s" % (
        "200x200 neuralnet.matmul", nn, "-", "-"))

    py, c = _bench_mlp_step(20)
    speed = (py / c) if c else None
    results.append((py, c))
    print("%-28s %12.4f %12s %10s" % (
        "MLP 196->64->10 step", py,
        ("%.4f" % c) if c is not None else "n/a",
        ("%.1fx" % speed) if speed else "n/a"))
    print("-" * 66)
    if all(c is not None for _, c in results):
        worst = min(py / c for py, c in results)
        print("Worst-case speedup across workloads: %.1fx" % worst)
    else:
        print("C column empty -- build the accelerator to see speedups.")


if __name__ == "__main__":
    main()
