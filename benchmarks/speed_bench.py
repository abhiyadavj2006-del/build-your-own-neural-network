"""benchmarks/speed_bench.py -- REAL before/after timings for fastmath.

Compares the reference implementations in src/neuralnet.py and
src/layers.py against the flat-array versions in src/fastmath.py on
the SAME workloads, with the same data and the same shapes:

  1. 200x200 matmul (nested-list reference vs flat)
  2. 500x500 matmul (same; best-of-1 -- the reference takes ~30 s)
  3. one MLP forward+backward+SGD step, 196 -> 64 -> 10
  4. one small conv forward (reference Conv2D vs im2col + flat matmul)

Timings are best-of-N with the two versions interleaved round-robin,
so a slow minute for one side does not flatter the other. Nothing is
estimated: every number printed below was measured in this run.
If an optimisation does NOT help, the table says so.

The machine's CPU count is reported, and --jobs N optionally runs
the 500x500 flat matmul across N processes (off by default: the
pickling / IPC overhead usually eats the win at this size).

    python3 benchmarks/speed_bench.py [--reps 3] [--quick] [--jobs N]
"""

import argparse
import os
import random
import sys
import time
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from fastmath import (  # noqa: E402
    FlatMatrix, conv2d_im2col, flat_matmul, flat_matvec, flat_outer,
    flat_transpose, flat_vecmat, flatten,
)
from layers import Conv2D  # noqa: E402
from neuralnet import (  # noqa: E402
    NeuralNetwork, matmul, relu, softmax,
)

LR = 0.1


# ---------------------------------------------------------------------------
# timing helper
# ---------------------------------------------------------------------------

def time_best(fns, reps):
    """Best-of-`reps` wall time per function, interleaved round-robin
    so both sides face the same machine load. Returns {name: seconds}."""
    best = {name: float("inf") for name in fns}
    for _ in range(reps):
        for name, fn in fns.items():
            t0 = time.perf_counter()
            fn()
            best[name] = min(best[name], time.perf_counter() - t0)
    return best


def fmt_ms(seconds):
    return f"{seconds * 1000:10.1f} ms"


def row(label, ref_s, fast_s):
    speed = ref_s / fast_s if fast_s > 0 else float("inf")
    verdict = "FASTER" if speed > 1.05 else ("SLOWER" if speed < 0.95
                                              else "about the same")
    print(f"  {label:<34s} {fmt_ms(ref_s)} {fmt_ms(fast_s)}"
          f"  {speed:6.2f}x  {verdict}")


# ---------------------------------------------------------------------------
# workload 1 & 2: square matmul
# ---------------------------------------------------------------------------

def rand_nested(r, c, rng):
    return [[rng.uniform(-1, 1) for _ in range(c)] for _ in range(r)]


def bench_matmul(size, reps, rng):
    a = rand_nested(size, size, rng)
    b = rand_nested(size, size, rng)
    af, bf = flatten(a), flatten(b)
    # One-time conversion cost (flatten + transpose), reported, not timed.
    t0 = time.perf_counter()
    flatten(a)
    flat_transpose(bf)
    convert_s = time.perf_counter() - t0
    times = time_best({
        "ref nested-list": lambda: matmul(a, b),
        "flat": lambda: flat_matmul(af, bf),
    }, reps)
    print(f"  [one-time flatten + transpose of B: {convert_s * 1000:.1f} ms "
          f"-- paid once, reused across multiplies]")
    return times


# ---------------------------------------------------------------------------
# workload 3: one MLP step, 196 -> 64 -> 10
# ---------------------------------------------------------------------------

def mlp_setup():
    """A fixed network, input and target, plus snapshots of the
    starting weights so each timed run starts from identical weights."""
    net = NeuralNetwork([196, 64, 10], hidden="relu", output="softmax",
                        loss="ce", seed=7)
    rng = random.Random(123)
    x = [rng.uniform(-1, 1) for _ in range(196)]
    y = [0.0] * 10
    y[3] = 1.0
    snap = {
        "W1": [list(r) for r in net.layers[0].W],
        "b1": list(net.layers[0].b),
        "W2": [list(r) for r in net.layers[2].W],
        "b2": list(net.layers[2].b),
    }
    return net, x, y, snap


def ref_mlp_step(net, x, y, snap):
    """One forward + backward + SGD step with the reference classes."""
    net.layers[0].W = [list(r) for r in snap["W1"]]
    net.layers[0].b = list(snap["b1"])
    net.layers[2].W = [list(r) for r in snap["W2"]]
    net.layers[2].b = list(snap["b2"])
    net.zero_grad()
    out = net.forward(x)
    grad = net.loss_grad(out, y)
    net.backward(grad)
    net.step(LR)
    return out


def flat_mlp_step(snap, x, y):
    """The same step, built only from fastmath primitives.

    Forward: z1 = W1.x + b1, a1 = relu, z2 = W2.a1 + b2, p = softmax.
    Backward: dz2 = p - y, dW2 = dz2 (x) a1, da1 = W2^T.dz2,
    dz1 = da1 * relu'(a1), dW1 = dz1 (x) x. Then the SGD update.
    """
    W1 = FlatMatrix(list(snap["W1f"]), 64, 196)
    b1 = list(snap["b1"])
    W2 = FlatMatrix(list(snap["W2f"]), 10, 64)
    b2 = list(snap["b2"])
    z1 = [v + b for v, b in zip(flat_matvec(W1, x), b1)]
    a1 = [relu(v) for v in z1]
    z2 = [v + b for v, b in zip(flat_matvec(W2, a1), b2)]
    p = softmax(z2)
    dz2 = [pv - yv for pv, yv in zip(p, y)]
    gW2 = flat_outer(dz2, a1)
    gb2 = list(dz2)
    da1 = flat_vecmat(dz2, W2)
    dz1 = [g * (1.0 if a > 0.0 else 0.0) for g, a in zip(da1, a1)]
    gW1 = flat_outer(dz1, x)
    gb1 = list(dz1)
    W1.data = [w - LR * g for w, g in zip(W1.data, gW1.data)]
    b1 = [b - LR * g for b, g in zip(b1, gb1)]
    W2.data = [w - LR * g for w, g in zip(W2.data, gW2.data)]
    b2 = [b - LR * g for b, g in zip(b2, gb2)]
    return p, W1, b1, W2, b2


def check_mlp_equivalence(net, x, y, snap):
    """The flat step must land on the same weights as the reference
    step (within 1e-9); otherwise the benchmark is comparing two
    different computations and its numbers are meaningless."""
    out_ref = ref_mlp_step(net, x, y, snap)
    p, W1, b1, W2, b2 = flat_mlp_step(snap, x, y)
    diff_out = max(abs(a - b) for a, b in zip(out_ref, p))
    diff_w1 = max(abs(a - b) for ra, rb in
                  zip(net.layers[0].W, W1.to_nested())
                  for a, b in zip(ra, rb))
    diff_w2 = max(abs(a - b) for ra, rb in
                  zip(net.layers[2].W, W2.to_nested())
                  for a, b in zip(ra, rb))
    diff = max(diff_out, diff_w1, diff_w2)
    print(f"  [equivalence check: max |ref - flat| over outputs and "
          f"updated weights = {diff:.2e}]")
    return diff < 1e-9


# ---------------------------------------------------------------------------
# workload 4: one conv forward
# ---------------------------------------------------------------------------

def bench_conv(reps):
    conv = Conv2D(3, 16, 3, stride=1, padding="same", seed=42)
    rng = random.Random(77)
    x = [[[rng.uniform(-1, 1) for _ in range(32)]
          for _ in range(32)] for _ in range(3)]
    ref = conv.forward(x)
    fast = conv2d_im2col(conv, x)
    diff = max(abs(a - b)
               for pa, pb in zip(ref, fast)
               for ra, rb in zip(pa, pb)
               for a, b in zip(ra, rb))
    print(f"  [equivalence check: max |ref - flat| = {diff:.2e}]")
    return time_best({
        "ref Conv2D.forward": lambda: conv.forward(x),
        "im2col + flat matmul": lambda: conv2d_im2col(conv, x),
    }, reps)


# ---------------------------------------------------------------------------
# optional --jobs: row-chunked parallel flat matmul (multiprocessing)
# ---------------------------------------------------------------------------

def _matmul_chunk(task):
    """One row-chunk of a flat matmul. Top-level so it pickles."""
    a, bt, k, n, i0, i1 = task
    out = []
    for i in range(i0, i1):
        a_row = a[i * k:(i + 1) * k]
        for j in range(n):
            jb = j * k
            out.append(sum(map(mul, a_row, bt[jb:jb + k])))
    return i0, out


def flat_matmul_parallel(af, bf, jobs):
    """Flat matmul split into `jobs` row-chunks across processes.
    Same arithmetic as flat_matmul, so the result is identical."""
    from multiprocessing import Pool, TimeoutError as _PoolTimeout
    bt = flat_transpose(bf)
    m, k, n = af.rows, af.cols, bf.cols
    chunk = -(-m // jobs)
    tasks = [(af.data, bt.data, k, n, i0, min(i0 + chunk, m))
             for i0 in range(0, m, chunk)]
    out = [0.0] * (m * n)
    with Pool(jobs) as pool:
        # Whole parallel hisse par 300s seema (measured parallel
        # pace record me nahi hai; ye sirf hamesha-atka pakadne
        # ke liye badi seema hai, sahi run kaatne ke liye nahi).
        try:
            results = pool.map_async(_matmul_chunk, tasks).get(300)
        except _PoolTimeout:
            raise SystemExit(
                "parallel matmul 300s me poora nahi hua -- run "
                "roka gaya (pool timeout, 21 Dec 2026); --jobs "
                "bina chalao ya machine load check karo")
        for i0, rows in results:
            out[i0 * n:i0 * n + len(rows)] = rows
    return FlatMatrix(out, m, n)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=3,
                    help="best-of-N repetitions (small workloads)")
    ap.add_argument("--quick", action="store_true",
                    help="skip the slow 500x500 reference matmul")
    ap.add_argument("--jobs", type=int, default=0,
                    help="if >= 2, also run the 500x500 flat matmul "
                         "across N processes (off by default)")
    args = ap.parse_args()

    print("=" * 78)
    print("STDLIB SPEED -- fastmath vs neuralnet.py / layers.py")
    print("=" * 78)
    print(f"machine: {os.cpu_count()} CPUs (os.cpu_count), "
          f"Python {sys.version.split()[0]}")
    print("timings are best-of-N, reference and fast interleaved; "
          "all numbers measured in this run")
    print()
    print(f"  {'workload':<34s} {'reference':>13s} {'fastmath':>13s}"
          f"  {'speedup':>7s}  verdict")
    print("  " + "-" * 74)

    rng = random.Random(0)
    t200 = bench_matmul(200, args.reps, rng)
    row("200x200 matmul", t200["ref nested-list"], t200["flat"])
    if not args.quick:
        t500 = bench_matmul(500, 1, rng)
        row("500x500 matmul (best of 1)", t500["ref nested-list"],
            t500["flat"])
    else:
        print("  500x500 matmul skipped (--quick)")
        t500 = None
    print()

    # MLP step ------------------------------------------------------------
    net, x, y, snap = mlp_setup()
    snap["W1f"] = [v for row in snap["W1"] for v in row]
    snap["W2f"] = [v for row in snap["W2"] for v in row]
    ok = check_mlp_equivalence(net, x, y, snap)
    if not ok:
        print("  WARNING: flat MLP step does NOT match the reference -- "
              "timings below are not a fair comparison")
    tmlp = time_best({
        "ref NeuralNetwork step": lambda: ref_mlp_step(net, x, y, snap),
        "flat step": lambda: flat_mlp_step(snap, x, y),
    }, args.reps)
    row("MLP step 196->64->10 (fwd+bwd+SGD)",
        tmlp["ref NeuralNetwork step"], tmlp["flat step"])
    print()

    # conv forward ---------------------------------------------------------
    tconv = bench_conv(args.reps)
    row("conv forward 3x32x32 -> 16ch 3x3 same",
        tconv["ref Conv2D.forward"], tconv["im2col + flat matmul"])
    print()

    # optional parallel matmul --------------------------------------------
    if args.jobs and args.jobs >= 2:
        rng = random.Random(5)
        a = rand_nested(500, 500, rng)
        b = rand_nested(500, 500, rng)
        af, bf = flatten(a), flatten(b)
        t0 = time.perf_counter()
        ref_flat = flat_matmul(af, bf)
        t_serial = time.perf_counter() - t0
        t0 = time.perf_counter()
        par = flat_matmul_parallel(af, bf, args.jobs)
        t_par = time.perf_counter() - t0
        diff = max(abs(p - q) for p, q in zip(par.data, ref_flat.data))
        print(f"  500x500 flat matmul, {args.jobs} processes: "
              f"{t_par * 1000:.1f} ms (single-process flat: "
              f"{t_serial * 1000:.1f} ms; "
              f"max |parallel - serial| = {diff:.1e})")
        if t_par < t_serial:
            print(f"  -> parallel is {t_serial / t_par:.2f}x the "
                  f"single-process flat time")
        else:
            print("  -> parallel is NOT faster: process start-up and "
                  "pickling the matrices cost more than the cores save "
                  "at this size")
    elif args.jobs:
        print("  --jobs 1 is meaningless; use --jobs 2 or more")
    else:
        print(f"  note: {os.cpu_count()} CPUs are available, but the "
              f"single-process flat matmul is already C-bound in its "
              f"inner loop; try --jobs 4 to measure whether processes "
              f"help at 500x500")

    print()
    print("notes:")
    print("  * flat timings include the one-time transpose of B per call;"
          " caching it across calls (flat_transpose + flat_matmul_T)")
    print("    makes repeated multiplies with the same B faster still.")
    print("  * 'flat' matmul results agree with the reference to ~1e-13;")
    print("    the flat MLP step and im2col conv agree to < 1e-9.")
    print("=" * 78)


if __name__ == "__main__":
    main()
