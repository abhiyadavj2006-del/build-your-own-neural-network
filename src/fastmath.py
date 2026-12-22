"""
fastmath.py -- faster pure-Python matrix maths for the from-scratch network.

Standard library only, no numpy / torch / sklearn. The whole point of
this module is to make the *same* maths run faster than the nested
list-of-lists code in ``neuralnet.py`` without changing any result.

Why the reference is slow
--------------------------
``neuralnet.matmul`` walks nested lists with an i,k,j loop. Every inner
step does several list-index operations and one float multiply-add in
bytecode, so a 500x500 multiply costs tens of seconds (an
order-of-magnitude timing observed on the development machine;
the machine and date were not recorded with the claim, so treat
it as approximate and machine-dependent, not a benchmark result
-- re-measure with ``benchmarks/speed_bench.py``).

What this module does differently
---------------------------------
1.  **Flat storage.** A matrix is one flat list (row-major), so an
    element is ``data[i * cols + j]``. A whole row is one slice, and
    slices are copied by C code, not by a Python loop.
2.  **Transposed-B caching.** ``flat_matmul`` transposes B once, so the
    inner product for output ``(i, j)`` reads two *contiguous* rows:
    row ``i`` of A and row ``j`` of B-transposed. If the caller is going
    to multiply by the same B many times (a training loop), it can
    pre-transpose once with :func:`flat_transpose` and call
    :func:`flat_matmul_T` directly, skipping the transpose entirely.
3.  **Loop reordering + a C-level inner product.** The computation is
    reordered to i,j,k (one dot product per output element) and the dot
    product itself is ``sum(map(operator.mul, row_a, row_b))`` -- the
    multiply and the add run in C, not in bytecode. That is where the
    speedup comes from: roughly 1.4x-2x on 200x200 and 500x500
    multiplies on the development machine (which machine and what
    date were not recorded with this claim, and it was not
    re-measured in the 2026-12-21 docstring audit -- approximate
    and machine-dependent; see ``benchmarks/speed_bench.py`` to
    measure on your machine -- numbers vary with machine load).
4.  **im2col.** A 2D convolution is rewritten as a single matmul: the
    input is unfolded into a patch matrix (one column per output
    position) and the kernels become the rows of a weight matrix.
    ``conv2d_im2col`` is therefore one :func:`flat_matmul` plus a bias
    add, instead of six nested Python loops.

Numerical equivalence
---------------------
Every function here is numerically equivalent to the reference in
``src/neuralnet.py`` (``matmul`` / ``matvec`` / ``vecmat`` / ``outer``)
or ``src/layers.py`` (``Conv2D.forward``). "Equivalent" means the same
result to within floating-point rounding, **not** bit-identical: the
dot products here go through the built-in ``sum()``, which since
Python 3.12 uses compensated (Neumaier) summation, while the reference
accumulates naively. On a 200x200 multiply the largest difference
observed is ~2e-14 (the input/seed for that observation was not
recorded, and the ~1e-13 figures in the function docstrings below
are likewise observed orders of magnitude, not proven bounds),
far below any tolerance that matters. The one
exception is :func:`flat_matmul_ikj`, which keeps the reference's
exact accumulation order and *is* bit-identical -- at the cost of
being slower than the reference, so it is kept only for cases where
bit-exactness matters more than speed.

Determinism: every function here is pure and deterministic -- running
the same computation twice gives byte-identical results.
"""

from operator import mul

__all__ = [
    "FlatMatrix",
    "flatten",
    "unflatten",
    "flat_transpose",
    "flat_matmul",
    "flat_matmul_T",
    "flat_matmul_ikj",
    "flat_matvec",
    "flat_vecmat",
    "flat_outer",
    "im2col",
    "conv2d_im2col",
]


# ---------------------------------------------------------------------------
# Flat storage
# ---------------------------------------------------------------------------

class FlatMatrix:
    """A matrix stored as one flat row-major list of floats.

    ``data[i * cols + j]`` is element ``(i, j)``. ``data`` is a plain
    ``list`` (an ``array('d')`` passed to the constructor is converted
    with ``list(...)`` -- lists are what the fast paths below slice).
    """

    __slots__ = ("data", "rows", "cols")

    def __init__(self, data, rows, cols):
        data = list(data)
        if rows < 0 or cols < 0:
            raise ValueError("FlatMatrix: negative shape")
        if len(data) != rows * cols:
            raise ValueError(
                f"FlatMatrix: {len(data)} values do not fill "
                f"a {rows}x{cols} matrix")
        self.data = data
        self.rows = rows
        self.cols = cols

    def __repr__(self):
        return f"FlatMatrix({self.rows}x{self.cols})"

    def __eq__(self, other):
        return (isinstance(other, FlatMatrix)
                and self.rows == other.rows
                and self.cols == other.cols
                and self.data == other.data)

    def to_nested(self):
        """Back to a list of lists (the ``neuralnet.py`` format)."""
        n = self.cols
        return [self.data[i * n:(i + 1) * n] for i in range(self.rows)]


def flatten(nested):
    """Nested list of lists -> :class:`FlatMatrix` (row-major)."""
    if not nested:
        raise ValueError("flatten: empty matrix")
    rows = len(nested)
    cols = len(nested[0])
    data = []
    for row in nested:
        if len(row) != cols:
            raise ValueError("flatten: ragged matrix (rows differ in length)")
        data.extend(row)
    return FlatMatrix(data, rows, cols)


def unflatten(flat):
    """A :class:`FlatMatrix` -> nested list of lists."""
    return flat.to_nested()


# ---------------------------------------------------------------------------
# Transpose (the "transposed-B cache")
# ---------------------------------------------------------------------------

def flat_transpose(A):
    """Transpose a flat matrix: (m x k) -> (k x m).

    This is the one-time cost paid so that :func:`flat_matmul` can read
    B's columns as contiguous rows. Cache the result and reuse it
    across multiplies with the same B.
    """
    m, k = A.rows, A.cols
    src = A.data
    out = [0.0] * (m * k)
    for i in range(m):
        ib = i * k
        for j in range(k):
            out[j * m + i] = src[ib + j]
    return FlatMatrix(out, k, m)


# ---------------------------------------------------------------------------
# Matmul
# ---------------------------------------------------------------------------

def flat_matmul_T(A, Bt):
    """Multiply A (m x k) by B-transposed (n x k) -> (m x n).

    ``Bt`` must already be the transpose of B -- see
    :func:`flat_transpose`. The inner product for each output element
    is ``sum(map(mul, a_row, b_row))`` over two contiguous slices, so
    the multiply-add loop runs in C. Numerically equivalent to
    ``neuralnet.matmul`` to within ~1e-13 (compensated summation in
    ``sum()``; see the module docstring).
    """
    m, k = A.rows, A.cols
    n = Bt.rows
    if Bt.cols != k:
        raise ValueError(
            f"flat_matmul_T: inner sizes differ ({k} != {Bt.cols})")
    a = A.data
    bt = Bt.data
    out = [0.0] * (m * n)
    for i in range(m):
        ib = i * k
        ob = i * n
        a_row = a[ib:ib + k]
        for j in range(n):
            jb = j * k
            out[ob + j] = sum(map(mul, a_row, bt[jb:jb + k]))
    return FlatMatrix(out, m, n)


def flat_matmul(A, B):
    """Multiply flat A (m x k) by flat B (k x n) -> flat (m x n).

    Transposes B once (cached inside this call) and delegates to
    :func:`flat_matmul_T`. Numerically equivalent to
    ``neuralnet.matmul`` to within ~1e-13. Raises ``ValueError`` if
    the inner sizes differ, like the reference.
    """
    if A.cols != B.rows:
        raise ValueError(
            f"flat_matmul: inner sizes differ ({A.cols} != {B.rows})")
    return flat_matmul_T(A, flat_transpose(B))


def flat_matmul_ikj(A, B):
    """Multiply flat A by flat B with the reference's i,k,j loop order.

    Same flat storage and zero-skip as ``neuralnet.matmul``, so the
    result is *bit-identical* to the reference. It is kept for cases
    where exact reproducibility matters more than speed -- measured
    slower than the reference on the development machine (machine
    and date not recorded with the claim; approximate and
    machine-dependent -- index arithmetic costs more than the
    nested list's row references), so prefer :func:`flat_matmul`.
    """
    m, k = A.rows, A.cols
    n = B.cols
    if A.cols != B.rows:
        raise ValueError(
            f"flat_matmul_ikj: inner sizes differ ({A.cols} != {B.rows})")
    a, b = A.data, B.data
    out = [0.0] * (m * n)
    for i in range(m):
        ib = i * k
        ob = i * n
        for p in range(k):
            av = a[ib + p]
            if av == 0.0:
                continue
            bp = p * n
            for j in range(n):
                out[ob + j] += av * b[bp + j]
    return FlatMatrix(out, m, n)


# ---------------------------------------------------------------------------
# Matvec / vecmat / outer (flat versions of neuralnet.py helpers)
# ---------------------------------------------------------------------------

def flat_matvec(M, v):
    """Multiply flat matrix M (m x n) by vector v (n) -> vector (m).

    One C-level dot product per row. Numerically equivalent to
    ``neuralnet.matvec`` (same compensated ``sum()`` the reference
    already uses, so this one is typically bit-identical).
    """
    if M.cols != len(v):
        raise ValueError(
            f"flat_matvec: sizes differ ({M.cols} != {len(v)})")
    data = M.data
    n = M.cols
    return [sum(map(mul, data[i * n:(i + 1) * n], v))
            for i in range(M.rows)]


def flat_vecmat(v, M):
    """Multiply row vector v (m) by flat matrix M (m x n) -> vector (n).

    This is v^T . M, used to push a gradient back through a Dense
    layer. Numerically equivalent to ``neuralnet.vecmat``.
    """
    if M.rows != len(v):
        raise ValueError(
            f"flat_vecmat: sizes differ ({M.rows} != {len(v)})")
    return flat_matvec(flat_transpose(M), v)


def flat_outer(a, b):
    """Outer product of vectors a (m) and b (n) -> flat (m x n).

    Numerically equivalent to ``neuralnet.outer``.
    """
    return FlatMatrix([x * y for x in a for y in b], len(a), len(b))


# ---------------------------------------------------------------------------
# im2col: convolution as one matmul
# ---------------------------------------------------------------------------

def _pad_amounts(h, w, kh, kw, stride, padding):
    """(pad_top, pad_bottom, pad_left, pad_right) -- exactly the
    formula ``layers.Conv2D._pad_amounts`` uses, so the padded input
    (and therefore the output shape) matches ``Conv2D`` exactly.

    "valid": no padding. "same": pad with zeros so the output has
    ceil(H / stride) rows and ceil(W / stride) columns, with the extra
    row/column (when the total pad is odd) going to the bottom/right.
    """
    if padding == "valid":
        return 0, 0, 0, 0
    if padding != "same":
        raise ValueError(
            f"im2col: padding must be 'valid' or 'same', got {padding!r}")
    out_h = -(-h // stride)  # ceil(h / stride)
    out_w = -(-w // stride)
    pad_h = max((out_h - 1) * stride + kh - h, 0)
    pad_w = max((out_w - 1) * stride + kw - w, 0)
    pad_top = pad_h // 2
    pad_left = pad_w // 2
    return pad_top, pad_h - pad_top, pad_left, pad_w - pad_left


def im2col(x, kh, kw, stride=1, padding="valid"):
    """Unfold a 2D-convolution input into a patch matrix.

    Input ``x`` is ``[C][H][W]`` (the ``layers.Conv2D`` format).
    Returns ``(cols, out_h, out_w)`` where ``cols`` is a flat matrix
    of shape ``(C * KH * KW) x (OH * OW)``: each *column* is one
    receptive-field patch, in (channel, u, v) order, taken from the
    input after the same zero-padding ``Conv2D`` applies.

    With the kernels reshaped into rows in the same (c, u, v) order,
    the convolution is exactly ``flat_matmul(W_flat, cols)`` -- one
    matmul instead of six nested loops. Numerically equivalent to
    ``Conv2D.forward`` to within ~1e-13.
    """
    if kh <= 0 or kw <= 0:
        raise ValueError("im2col: kernel size must be positive")
    if stride <= 0:
        raise ValueError("im2col: stride must be positive")
    c_in = len(x)
    h, w = len(x[0]), len(x[0][0])
    pt, pb, pl, pr = _pad_amounts(h, w, kh, kw, stride, padding)
    hp, wp = h + pt + pb, w + pl + pr
    out_h = (hp - kh) // stride + 1
    out_w = (wp - kw) // stride + 1
    if out_h < 1 or out_w < 1:
        raise ValueError("im2col: kernel larger than (padded) input")

    # Zero-padded input, exactly as Conv2D._pad builds it. For "valid"
    # this is just a copy of x (we only read from it).
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        padded = x
    else:
        padded = []
        for ch in x:
            rows = [[0.0] * wp for _ in range(pt)]
            for row in ch:
                rows.append([0.0] * pl + list(row) + [0.0] * pr)
            rows += [[0.0] * wp for _ in range(pb)]
            padded.append(rows)

    patch_rows = c_in * kh * kw
    ncols = out_h * out_w
    cols = [0.0] * (patch_rows * ncols)
    col = 0
    for i in range(out_h):
        base_i = i * stride
        for j in range(out_w):
            base_j = j * stride
            r = 0
            for c in range(c_in):
                ch = padded[c]
                for u in range(kh):
                    row = ch[base_i + u]
                    for v in range(kw):
                        cols[r * ncols + col] = row[base_j + v]
                        r += 1
            col += 1
    return FlatMatrix(cols, patch_rows, ncols), out_h, out_w


def conv2d_im2col(conv, x):
    """Run a 2D convolution as one matmul (im2col + flat_matmul).

    ``conv`` is any object with the ``layers.Conv2D`` attributes
    (``W`` [F][C][KH][KW], ``b`` [F], ``in_channels``,
    ``out_channels``, ``kh``, ``kw``, ``stride``, ``padding``) and
    ``x`` is ``[C][H][W]``. Returns ``[F][OH][OW]``, numerically
    equivalent to ``conv.forward(x)`` to within ~1e-13.
    """
    if len(x) != conv.in_channels:
        raise ValueError(
            f"conv2d_im2col: expected {conv.in_channels} input channels, "
            f"got {len(x)}")
    cols, out_h, out_w = im2col(x, conv.kh, conv.kw,
                                stride=conv.stride, padding=conv.padding)
    # Kernels as rows, in the same (c, u, v) order im2col uses.
    w_rows = [[conv.W[f][c][u][v]
               for c in range(conv.in_channels)
               for u in range(conv.kh)
               for v in range(conv.kw)]
              for f in range(conv.out_channels)]
    out = flat_matmul(flatten(w_rows), cols)  # F x (OH*OW)
    data = out.data
    n = out_h * out_w
    return [[[conv.b[f] + data[f * n + i * out_w + j]
              for j in range(out_w)]
             for i in range(out_h)]
            for f in range(conv.out_channels)]


if __name__ == "__main__":
    import sys as _sys

    _note = ("This is a library module: import it from your own code "
             "instead of running it directly. Running it directly only "
             "prints this help and does no training or file writing.")
    if _sys.argv[1:] and _sys.argv[1:] not in (["-h"], ["--help"]):
        print((__doc__ or "").strip(), file=_sys.stderr)
        print("\n" + _note, file=_sys.stderr)
        raise SystemExit(2)
    print((__doc__ or "").strip())
    print("\n" + _note)
