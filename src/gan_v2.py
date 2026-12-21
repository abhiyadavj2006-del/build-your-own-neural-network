"""
gan_v2.py -- batched GAN v2 on MNIST, built ENTIRELY from scratch.

No numpy, no torch, no sklearn. Only the Python standard library
(plus the project's own OPTIONAL C matmul kernel, src/accel/).

Why v2 exists
------------
The vanilla GAN in src/gan.py trains one sample at a time and, after
its best run (12 epochs x 2,000 images, D loss 0.7329 / G loss 0.6973,
fool rate 85% (eval_n=200; a fresh draw gave 86%)), still
produces mode-collapsed bright noise: mean pairwise cosine
similarity 0.912 across generated samples vs 0.720 across real
digits. Two things were wrong: the discriminator had no
way to notice that a whole batch of fakes looks alike, and the
generator was only ever rewarded for fooling the discriminator on
single images. v2 fixes both, and fixes the speed that made a
full-dataset run impossible:

* **Batched training.** A whole mini-batch is one flat matrix, so
  every dense op is a single matmul. The matmul runs in the C kernel
  (src/accel/, ~1-3 GMAC/s -- approximate throughput observed on
  the development machine; which machine and what date were not
  recorded with the claim, and it was not re-measured in the
  2026-12-21 docstring audit, so treat it as machine-dependent)
  with a zero-copy ``array('d')`` handoff;
  without the kernel it falls back to fastmath.flat_matmul, same
  maths. Adam still runs in Python, but once per batch instead of
  once per sample. Measured pace: see benchmarks/gan_v2_results.json.
* **Minibatch discrimination** (Salimans et al., 2016, "Improved
  Techniques for Training GANs"): the discriminator sees, for every
  sample, how similar it is to every other sample in the batch
  (``o_b(x_i) = sum_j exp(-||M_b(x_i) - M_b(x_j)||_1)`` over a
  learned projection ``M = h . T``), so a generator that emits one
  image over and over is caught immediately. ``md_mode="md"``.
* **Minibatch standard deviation** (Karras et al., 2017, "Progressive
  Growing of GANs"): the cheap cousin -- the mean per-feature
  standard deviation across the batch, appended as one extra
  discriminator feature. Same idea (the batch, not the image, is the
  unit the discriminator judges), nearly free. ``md_mode="stddev"``.
* **Feature matching** (Salimans et al., 2016): the generator loss
  gains ``lambda_fm * ||E[h(x_real)] - E[h(x_fake)]||^2`` on the
  discriminator's hidden activations, so the generator must match
  the *statistics* of real features, not just cross the decision
  boundary. ``fm_lambda > 0`` enables it.

The generator is UNCHANGED from v1 (100 -> 256 LeakyReLU(0.2) ->
784 tanh, same seeds, same He/Xavier init via neuralnet.Dense), so
its forward pass is identical to v1's. (demo/gan.js no longer ports
this generator -- it now runs the v6 DCGAN from
demo/gan_v6_weights.js; v2 weights load in Python via this module
plus data/gan_v2_model.json.) v2 weights are saved in the
gan-weights-v1 format plus optional v2
extension keys (``md_mode``, ``minibatch_T``, ``fm_lambda``) that
older readers ignore. Only the discriminator grows: its final layer
takes ``hidden + B [+ 1]`` inputs instead of ``hidden``.

Training matches v1's conventions: Adam lr_g / lr_d, g_steps /
d_steps, label smoothing on the D step only, per-sample gradients
averaged over the batch (the D step divides by 2*batch_size because
it sees a real and a fake half, exactly like v1's
``_train_discriminator_batch``). ``GANv2.train`` accepts raw uint8
images (0-255) and scales each batch to [-1, 1] on the fly, so a
full 60,000-image run does not need 60,000 pre-scaled float lists
in memory.

Example
-------
    from gan_v2 import GANv2
    gan = GANv2(md_mode="stddev", fm_lambda=1.0)
    gan.train(X_raw_uint8, epochs=3, batch_size=128)
    print(gan.d_losses, gan.g_losses)
    img = gan.generate(gan.sample_noise(1)[0])
"""

import json
import math
import random
from array import array
from operator import sub

try:
    from .neuralnet import Dense
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from neuralnet import Dense

__all__ = [
    "BatchedDense",
    "BatchedAdam",
    "MinibatchDiscrimination",
    "MinibatchStddev",
    "Generator2",
    "Discriminator2",
    "GANv2",
    "matmul_backend",
]

# ---------------------------------------------------------------------------
# Matmul backend: the project's C kernel when it loads, else fastmath.
# The C path uses array('d') + ctypes.from_buffer, so the flat lists are
# handed to the kernel WITHOUT the per-call list->ctypes conversion
# that makes accel.matmul_flat slow (measured on the development
# machine: 256x784x256 in ~26 ms this way vs ~178 ms through
# matmul_flat, ~1000+ ms pure Python; machine/date not recorded
# with the claim and not re-measured in the 2026-12-21 docstring
# audit -- approximate and machine-dependent).
# ---------------------------------------------------------------------------

_C_LIB = None
ctypes = None  # set below only when the C path can actually load
try:
    # Guarded like accel: a Python build without _ctypes must still
    # import this module and use the pure-Python fallback.
    import ctypes
    try:
        from . import accel as _accel
    except ImportError:  # flat convention: src/ on sys.path
        import accel as _accel
    _C_LIB = _accel._lib  # None when the shared library did not load
except Exception:  # pragma: no cover - accel import is best-effort
    _C_LIB = None

ACCEL_AVAILABLE = _C_LIB is not None


def matmul_backend():
    """'c' when the C kernel is in use, 'python' for the fallback."""
    return "c" if _C_LIB is not None else "python"


def _matmul(a, b, m, k, n):
    """C = A . B, flat row-major lists: A (m x k), B (k x n) -> (m x n).

    Same accumulation order (i-k-j) as the C kernel and as
    neuralnet.matmul, so results agree with the reference to within
    floating-point round-off.
    """
    if m == 0 or n == 0:
        return [0.0] * (m * n)
    if k == 0:
        return [0.0] * (m * n)
    if _C_LIB is not None:
        aa = array("d", a)
        bb = array("d", b)
        cc = array("d", [0.0]) * (m * n)
        ap = (ctypes.c_double * (m * k)).from_buffer(aa)
        bp = (ctypes.c_double * (k * n)).from_buffer(bb)
        cp = (ctypes.c_double * (m * n)).from_buffer(cc)
        _C_LIB.matmul_flat(ap, bp, cp, m, k, n)
        return list(cc)
    # Pure-Python fallback (fresh clone: src/accel/*.so is
    # gitignored). flat_matmul, NOT flat_matmul_T: b here is B
    # itself, flat row-major (k x n); flat_matmul_T expects the
    # already-transposed Bt (n x k) and raised "inner sizes
    # differ" for every non-square multiply -- a bug the C kernel
    # hid on machines that had it. Fixed 2026-12-21, proven by
    # tests/test_gan_v6_registry.py fresh-clone simulation.
    try:
        from .fastmath import FlatMatrix, flat_matmul
    except ImportError:  # flat convention: src/ on sys.path
        from fastmath import FlatMatrix, flat_matmul
    return flat_matmul(FlatMatrix(a, m, k), FlatMatrix(b, k, n)).data


def _transpose(flat, rows, cols):
    """Transpose a flat row-major (rows x cols) matrix, C-speed slices.

    out[j * rows + i] = flat[i * cols + j]: column i of the output is
    row i of the input, copied by one slice assignment each.
    """
    out = [0.0] * (rows * cols)
    for i in range(rows):
        out[i::rows] = flat[i * cols:(i + 1) * cols]
    return out


# ---------------------------------------------------------------------------
# Flat element-wise activations (batch-major flat lists)
# ---------------------------------------------------------------------------

def _leaky_forward(z, alpha):
    return [v if v > 0.0 else alpha * v for v in z]


def _leaky_backward(grad, out, alpha):
    return [g if o > 0.0 else alpha * g for g, o in zip(grad, out)]


def _tanh_forward(z):
    return [math.tanh(v) for v in z]


def _tanh_backward(grad, out):
    return [g * (1.0 - o * o) for g, o in zip(grad, out)]


# ---------------------------------------------------------------------------
# BatchedDense -- one Dense layer on flat batches
# ---------------------------------------------------------------------------

class BatchedDense:
    """Dense layer, same maths as neuralnet.Dense, on flat batches.

    ``W`` is flat row-major (out x in), ``b`` is flat (out). The
    transposed copy ``WT`` (in x out) is cached and rebuilt only when
    the weights move. Gradients accumulate into ``grad_W`` / ``grad_b``
    (mean gradients -- callers scale dZ by 1/batch_size) and are
    applied by BatchedAdam, which updates the lists in place so the
    cached transpose only needs invalidating, never rebinding.
    """

    def __init__(self, in_size, out_size, rng=None, init="xavier",
                 W=None, b=None):
        self.in_size = in_size
        self.out_size = out_size
        if W is None:
            # Init through neuralnet.Dense so the weights are
            # bit-identical to the v1 layer with the same rng/init.
            ref = Dense(in_size, out_size, rng, init=init)
            W = [w for row in ref.W for w in row]
            b = list(ref.b)
        self.W = list(W)
        self.b = list(b)
        self.grad_W = [0.0] * (out_size * in_size)
        self.grad_b = [0.0] * out_size
        self._WT = None
        self.input = None

    def WT(self):
        """W transposed, flat (in x out), cached until the weights move."""
        if self._WT is None:
            self._WT = _transpose(self.W, self.out_size, self.in_size)
        return self._WT

    def mark_dirty(self):
        self._WT = None

    def forward(self, X, bsz):
        """X flat (bsz x in) -> Z flat (bsz x out), bias added."""
        self.input = X
        Z = _matmul(X, self.WT(), bsz, self.in_size, self.out_size)
        b, o = self.b, self.out_size
        for r in range(bsz):
            base = r * o
            Z[base:base + o] = [v + bv
                                for v, bv in zip(Z[base:base + o], b)]
        return Z

    def backward(self, dZ, bsz, need_dx=True, accumulate=True):
        """dZ flat (bsz x out) -> dX flat (bsz x in), or None.

        Accumulates the mean gradients (dZ is already scaled by
        1/batch_size by the caller): grad_W += dZ^T . X,
        grad_b += sum over batch of dZ.
        """
        if accumulate:
            dZT = _transpose(dZ, bsz, self.out_size)
            gW = _matmul(dZT, self.input, self.out_size, bsz,
                         self.in_size)
            self.grad_W = [g + v for g, v in zip(self.grad_W, gW)]
            o = self.out_size
            self.grad_b = [gb + sum(dZ[j::o])
                           for j, gb in enumerate(self.grad_b)]
        if not need_dx:
            return None
        return _matmul(dZ, self.W, bsz, self.out_size, self.in_size)

    def zero_grad(self):
        self.grad_W = [0.0] * len(self.grad_W)
        self.grad_b = [0.0] * len(self.grad_b)

    def adam_pairs(self):
        """(weights, grads) pairs for BatchedAdam, in a fixed order."""
        return [(self.W, self.grad_W), (self.b, self.grad_b)]

    def num_parameters(self):
        return self.out_size * self.in_size + self.out_size


# ---------------------------------------------------------------------------
# BatchedAdam -- Adam on flat (weights, grads) pairs
# ---------------------------------------------------------------------------

class BatchedAdam:
    """Adam (Kingma & Ba, 2014), same update rule as gan.FastAdam and
    optimizers.Adam, but on flat lists: one bias-corrected update per
    (weights, grads) pair, lists updated in place by slice assignment
    so a BatchedDense keeps its W identity (and only its cached
    transpose needs invalidating, which the caller does).
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self._state = {}  # id(weights list) -> (m, v) flat lists

    def _state_for(self, w):
        state = self._state.get(id(w))
        if state is None:
            state = ([0.0] * len(w), [0.0] * len(w))
            self._state[id(w)] = state
        return state

    def step(self, pairs, lr=None):
        """Apply one Adam update to every (weights, grads) pair."""
        lr = self.lr if lr is None else lr
        self.t += 1
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        c1 = 1.0 - b1
        c2 = 1.0 - b2
        sqrt = math.sqrt
        for w, g in pairs:
            m, v = self._state_for(w)
            m2 = [b1 * mi + c1 * gi for mi, gi in zip(m, g)]
            v2 = [b2 * vi + c2 * gi * gi for vi, gi in zip(v, g)]
            w[:] = [wi - lr * (mi / bc1) / (sqrt(vi / bc2) + eps)
                    for wi, mi, vi in zip(w, m2, v2)]
            self._state[id(w)] = (m2, v2)

    def snapshot(self, pairs):
        """Adam state as plain JSON-able data, in ``pairs`` order."""
        snap = {"t": self.t, "pairs": []}
        for w, _g in pairs:
            m, v = self._state_for(w)
            snap["pairs"].append({"m": list(m), "v": list(v)})
        return snap

    def restore(self, pairs, snap):
        """Restore state saved by snapshot (matched by pair order)."""
        self.t = snap["t"]
        self._state.clear()
        for (w, _g), ps in zip(pairs, snap["pairs"]):
            self._state[id(w)] = (list(ps["m"]), list(ps["v"]))

    def reset(self):
        self.t = 0
        self._state.clear()


# ---------------------------------------------------------------------------
# Minibatch discrimination (Salimans et al., 2016)
# ---------------------------------------------------------------------------

class MinibatchDiscrimination:
    """Let the discriminator judge the batch, not just the image.

    ``M = h . T`` projects the hidden features ``h`` (batch x A)
    through a learned tensor ``T`` (A x B*C); for each sample ``i``
    and each kernel ``b`` the extra feature is
    ``o_b(x_i) = sum_j exp(-||M_b(x_i) - M_b(x_j)||_1)`` -- near B
    when the batch is full of lookalikes (every distance ~0), near 1
    when the sample is unique. A generator that collapses to one
    image is therefore caught no matter how realistic that image is.

    Backward (dL/dM, with ``do`` the gradient w.r.t. ``o``):
    ``dM[i,b,c] = -sum_j exp(-d_ij[b]) * (do[i,b] + do[j,b])
    * sign(M[i,b,c] - M[j,b,c])`` -- both the ``o[i]`` term and the
    ``o[j]`` term hit ``M[i]`` with the same factor, so one pass over
    the pairs (i, j) accumulates the whole gradient. Verified against
    central finite differences in tests/test_gan_v2.py.
    """

    def __init__(self, in_features, num_kernels=8, kernel_dim=5,
                 rng=None, init_std=0.05):
        if num_kernels < 1 or kernel_dim < 1:
            raise ValueError("minibatch discrimination needs "
                             "num_kernels >= 1 and kernel_dim >= 1")
        self.in_features = in_features
        self.num_kernels = num_kernels
        self.kernel_dim = kernel_dim
        self.BC = num_kernels * kernel_dim
        rng = rng or random.Random(0)
        self.W = [rng.gauss(0.0, init_std)
                  for _ in range(in_features * self.BC)]
        self.grad_W = [0.0] * len(self.W)
        self._cache = None

    def adam_pairs(self):
        return [(self.W, self.grad_W)]

    def zero_grad(self):
        self.grad_W = [0.0] * len(self.grad_W)

    def forward(self, H, bsz):
        """H flat (bsz x A) -> o flat (bsz x B). Caches M and E."""
        B, C, BC = self.num_kernels, self.kernel_dim, self.BC
        M = _matmul(H, self.W, bsz, self.in_features, BC)
        o = [0.0] * (bsz * B)
        E = [0.0] * (bsz * bsz * B)
        Mrows = [M[i * BC:(i + 1) * BC] for i in range(bsz)]
        for i in range(bsz):
            Mi = Mrows[i]
            oi = i * B
            for j in range(bsz):
                diff = list(map(sub, Mi, Mrows[j]))
                base = (i * bsz + j) * B
                for b_ in range(B):
                    d = sum(map(abs, diff[b_ * C:(b_ + 1) * C]))
                    e = math.exp(-d)
                    E[base + b_] = e
                    o[oi + b_] += e
        self._cache = (H, M, E)
        return o

    def backward(self, do, bsz, accumulate=True):
        """do flat (bsz x B) -> dH flat (bsz x A).

        With ``accumulate`` the gradient w.r.t. T is added to
        ``grad_W`` (the discriminator's own step); the generator's
        step passes False -- D's weights are frozen there, only the
        gradient w.r.t. the images matters.
        """
        B, C, BC = self.num_kernels, self.kernel_dim, self.BC
        H, M, E = self._cache
        Mrows = [M[i * BC:(i + 1) * BC] for i in range(bsz)]
        dM_rows = [[0.0] * BC for _ in range(bsz)]
        for i in range(bsz):
            Mi = Mrows[i]
            dMi = dM_rows[i]
            doi = do[i * B:(i + 1) * B]
            for j in range(bsz):
                if i == j:
                    continue  # sign(0) = 0: no contribution
                diff = list(map(sub, Mi, Mrows[j]))
                Eij = E[(i * bsz + j) * B:(i * bsz + j) * B + B]
                doj = do[j * B:(j + 1) * B]
                f = [e * (x + y) for e, x, y in zip(Eij, doi, doj)]
                fvec = [fv for fv in f for _ in range(C)]
                sgn = [1.0 if d > 0.0 else (-1.0 if d < 0.0 else 0.0)
                       for d in diff]
                dMi[:] = [a - fv * s
                          for a, fv, s in zip(dMi, fvec, sgn)]
        dM = [v for row in dM_rows for v in row]
        if accumulate:
            HT = _transpose(H, bsz, self.in_features)
            gW = _matmul(HT, dM, self.in_features, bsz, BC)
            self.grad_W = [g + v for g, v in zip(self.grad_W, gW)]
        # dH = dM . T^T  (T is A x BC, so T^T is BC x A)
        TT = _transpose(self.W, self.in_features, BC)
        return _matmul(dM, TT, bsz, BC, self.in_features)


# ---------------------------------------------------------------------------
# Minibatch standard deviation (Karras et al., 2017)
# ---------------------------------------------------------------------------

class MinibatchStddev:
    """One extra discriminator feature: the mean per-feature standard
    deviation across the batch. Same idea as minibatch discrimination
    (a collapsed batch has ~zero spread), but O(batch x features) --
    no pairwise loop. ``forward`` returns a flat (bsz x 1) column
    holding the same scalar for every sample; ``backward`` takes the
    gradient w.r.t. that column and returns dH.
    """

    def __init__(self):
        self._cache = None

    def forward(self, H, bsz, features):
        mu = [sum(H[i * features + f] for i in range(bsz)) / bsz
              for f in range(features)]
        var = [sum((H[i * features + f] - mu[f]) ** 2
                   for i in range(bsz)) / bsz
               for f in range(features)]
        std = [math.sqrt(v) for v in var]
        s = sum(std) / features
        self._cache = (H, mu, std, bsz, features)
        return [s] * bsz

    def backward(self, ds, bsz=None):
        """ds flat (bsz x 1): gradient w.r.t. the appended scalar."""
        H, mu, std, bsz, features = self._cache
        total = sum(ds)
        if total == 0.0:
            return [0.0] * (bsz * features)
        dH = [0.0] * (bsz * features)
        for f in range(features):
            denom = bsz * features * (std[f] if std[f] > 1e-12 else 1e-12)
            coef = total / denom
            muf = mu[f]
            for i in range(bsz):
                dH[i * features + f] = (
                    coef * (H[i * features + f] - muf))
        return dH


# ---------------------------------------------------------------------------
# Generator2 -- same architecture, weights and init as v1 (batched)
# ---------------------------------------------------------------------------

class Generator2:
    """z (latent_dim) -> hidden_dim (LeakyReLU) -> image_dim (tanh).

    Identical weights to gan.Generator for the same seed: the layers
    are initialised through neuralnet.Dense with the same rng stream.
    """

    def __init__(self, latent_dim=100, hidden_dim=256, image_dim=784,
                 seed=42, alpha=0.2):
        rng = random.Random(seed)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.image_dim = image_dim
        self.fc1 = BatchedDense(latent_dim, hidden_dim, rng, init="he")
        self.alpha = alpha
        self.fc2 = BatchedDense(hidden_dim, image_dim, rng, init="xavier")
        self.trainable_layers = [self.fc1, self.fc2]
        self._cache = None

    def forward(self, Z, bsz):
        """Z flat (bsz x latent) -> images flat (bsz x image)."""
        h1 = _leaky_forward(self.fc1.forward(Z, bsz), self.alpha)
        out = _tanh_forward(self.fc2.forward(h1, bsz))
        self._cache = (Z, h1, out)
        return out

    def backward(self, grad_out, bsz):
        """grad_out flat (bsz x image) -> dZ (never used by callers,
        but returned for gradient checking)."""
        _Z, h1, out = self._cache
        dz2 = _tanh_backward(grad_out, out)
        dh1 = self.fc2.backward(dz2, bsz, need_dx=True)
        dz1 = _leaky_backward(dh1, h1, self.alpha)
        return self.fc1.backward(dz1, bsz, need_dx=False)

    def zero_grad(self):
        for layer in self.trainable_layers:
            layer.zero_grad()

    def adam_pairs(self):
        pairs = []
        for layer in self.trainable_layers:
            pairs.extend(layer.adam_pairs())
        return pairs

    def mark_dirty(self):
        for layer in self.trainable_layers:
            layer.mark_dirty()

    def num_parameters(self):
        return sum(layer.num_parameters()
                   for layer in self.trainable_layers)


# ---------------------------------------------------------------------------
# Discriminator2 -- v1 discriminator + minibatch features
# ---------------------------------------------------------------------------

class Discriminator2:
    """image (784) -> hidden_dim (LeakyReLU) -> [minibatch features]
    -> 1 (sigmoid). With md_mode="none" this is exactly the v1
    discriminator (same weights for the same seed).
    """

    def __init__(self, image_dim=784, hidden_dim=256, seed=43, alpha=0.2,
                 md_mode="none", md_kernels=8, md_dim=5):
        if md_mode not in ("none", "md", "stddev", "md+stddev"):
            raise ValueError(f"md_mode must be 'none'/'md'/'stddev'/"
                             f"'md+stddev', got {md_mode!r}")
        rng = random.Random(seed)
        self.image_dim = image_dim
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.md_mode = md_mode
        self.md_kernels = md_kernels
        self.md_dim = md_dim
        self.fc1 = BatchedDense(image_dim, hidden_dim, rng, init="he")
        self.md = None
        if "md" in md_mode:
            self.md = MinibatchDiscrimination(
                hidden_dim, num_kernels=md_kernels, kernel_dim=md_dim,
                rng=random.Random(seed + 500), init_std=0.05)
        self.stddev = MinibatchStddev() if "stddev" in md_mode else None
        feat = hidden_dim
        if self.md is not None:
            feat += md_kernels
        if self.stddev is not None:
            feat += 1
        self.feat_dim = feat
        self.fc2 = BatchedDense(feat, 1, rng, init="xavier")
        self.trainable_layers = [self.fc1, self.fc2]
        self._cache = None

    def forward(self, X, bsz):
        """X flat (bsz x image) -> probs flat (bsz x 1).

        Caches the hidden activations (for feature matching), the
        minibatch features and every intermediate the backward pass
        needs. Call backward() immediately after forward(); a second
        forward() overwrites the caches.
        """
        h = _leaky_forward(self.fc1.forward(X, bsz), self.alpha)
        feats = [h]
        if self.md is not None:
            feats.append(self.md.forward(h, bsz))
        if self.stddev is not None:
            feats.append(self.stddev.forward(h, bsz, self.hidden_dim))
        if len(feats) == 1:
            F = h
        else:
            F = [0.0] * (bsz * self.feat_dim)
            for r in range(bsz):
                pos = 0
                for part in feats:
                    w = len(part) // bsz
                    F[r * self.feat_dim + pos:
                      r * self.feat_dim + pos + w] = \
                        part[r * w:(r + 1) * w]
                    pos += w
        z2 = self.fc2.forward(F, bsz)
        probs = [1.0 / (1.0 + math.exp(-v)) for v in z2]
        self._cache = (X, h, F, probs)
        return probs

    def hidden_mean(self):
        """Mean hidden activation over the last forwarded batch
        (feature matching compares real vs fake means of this)."""
        _X, h, _F, _p = self._cache
        bsz = len(h) // self.hidden_dim
        return [sum(h[i * self.hidden_dim + f] for i in range(bsz)) / bsz
                for f in range(self.hidden_dim)]

    def backward_from_logits(self, dz, bsz, need_dx=True, accumulate=True,
                             extra_dh=None):
        """dz flat (bsz x 1): dL/dz of the output neuron (sigmoid +
        BCE folds to (p - y), already scaled by 1/batch_size by the
        caller). Returns dL/dX flat (bsz x image) or None.

        ``extra_dh`` (flat bsz x hidden) is an extra gradient w.r.t.
        the post-activation hidden features -- the feature-matching
        gradient, added before the LeakyReLU backward so it flows
        through fc1 into the images with the BCE gradient.
        """
        _X, h, _F, _p = self._cache
        dF = self.fc2.backward(dz, bsz, need_dx=True,
                               accumulate=accumulate)
        dH = dF[:bsz * self.hidden_dim] \
            if self.feat_dim == self.hidden_dim else \
            [dF[r * self.feat_dim + f]
             for r in range(bsz) for f in range(self.hidden_dim)]
        pos = self.hidden_dim
        if self.md is not None:
            do = [dF[r * self.feat_dim + pos + k]
                  for r in range(bsz) for k in range(self.md_kernels)]
            dH_md = self.md.backward(do, bsz, accumulate=accumulate)
            dH = [a + b for a, b in zip(dH, dH_md)]
            pos += self.md_kernels
        if self.stddev is not None:
            ds = [dF[r * self.feat_dim + pos] for r in range(bsz)]
            dH_sd = self.stddev.backward(ds, bsz)
            dH = [a + b for a, b in zip(dH, dH_sd)]
        if extra_dh is not None:
            dH = [a + b for a, b in zip(dH, extra_dh)]
        dz1 = _leaky_backward(dH, h, self.alpha)
        return self.fc1.backward(dz1, bsz, need_dx=need_dx,
                                 accumulate=accumulate)

    def zero_grad(self):
        for layer in self.trainable_layers:
            layer.zero_grad()
        if self.md is not None:
            self.md.zero_grad()

    def adam_pairs(self):
        pairs = []
        for layer in self.trainable_layers:
            pairs.extend(layer.adam_pairs())
        if self.md is not None:
            pairs.extend(self.md.adam_pairs())
        return pairs

    def mark_dirty(self):
        for layer in self.trainable_layers:
            layer.mark_dirty()

    def num_parameters(self):
        total = sum(layer.num_parameters()
                    for layer in self.trainable_layers)
        if self.md is not None:
            total += len(self.md.W)
        return total


# ---------------------------------------------------------------------------
# The GAN v2: batched alternating D / G training
# ---------------------------------------------------------------------------

class GANv2:
    """Batched GAN with minibatch features + optional feature matching.

    The defaults do NOT reproduce the v1 winning balance (config B:
    g_steps=3, label_smoothing=0.1, lr_g=3e-4, lr_d=1e-4). The actual
    defaults are lr_g=lr_d=2e-4 (lr=2e-4, lr_g/lr_d=None) here and
    g_steps=1, label_smoothing=0.0 in ``train()``, with
    md_mode="none" and fm_lambda=0.0. To use the v1 winning balance,
    pass it explicitly: ``GANv2(lr_g=3e-4, lr_d=1e-4)`` and
    ``train(..., g_steps=3, label_smoothing=0.1)``. Turn on
    ``md_mode`` and ``fm_lambda`` for the v2 fixes.
    """

    def __init__(self, latent_dim=100, hidden_dim=256, image_dim=784,
                 seed=42, lr=2e-4, alpha=0.2, lr_g=None, lr_d=None,
                 md_mode="none", md_kernels=8, md_dim=5, fm_lambda=0.0):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.image_dim = image_dim
        self.seed = seed
        self.lr = lr
        self.alpha = alpha
        self.lr_g = lr if lr_g is None else lr_g
        self.lr_d = lr if lr_d is None else lr_d
        self.md_mode = md_mode
        self.md_kernels = md_kernels
        self.md_dim = md_dim
        self.fm_lambda = fm_lambda
        self.generator = Generator2(latent_dim, hidden_dim, image_dim,
                                    seed=seed, alpha=alpha)
        self.discriminator = Discriminator2(image_dim, hidden_dim,
                                            seed=seed + 1, alpha=alpha,
                                            md_mode=md_mode,
                                            md_kernels=md_kernels,
                                            md_dim=md_dim)
        self.opt_g = BatchedAdam(lr=self.lr_g)
        self.opt_d = BatchedAdam(lr=self.lr_d)
        self.rng = random.Random(seed + 1000)
        self.d_losses = []
        self.g_losses = []
        self.fm_losses = []  # per-epoch mean feature-matching loss (0 if off)
        self._mean_h_real = None

    # -- sampling / inference ----------------------------------------------
    def sample_noise(self, n=1):
        """n noise vectors, flat list (n x latent_dim)."""
        return [self.rng.gauss(0.0, 1.0)
                for _ in range(n * self.latent_dim)]

    def generate(self, z):
        """One noise vector -> one generated image (784 in [-1, 1])."""
        return self.generator.forward(list(z), 1)

    def generate_batch(self, Z, bsz):
        """Flat noise (bsz x latent) -> flat images (bsz x image)."""
        return self.generator.forward(list(Z), bsz)

    def discriminate(self, x):
        """One image -> P(real)."""
        return self.discriminator.forward(list(x), 1)[0]

    def discriminate_batch(self, X, bsz):
        """Flat images (bsz x image) -> flat probs (bsz x 1)."""
        return self.discriminator.forward(list(X), bsz)

    def num_parameters(self):
        return (self.generator.num_parameters()
                + self.discriminator.num_parameters())

    def summary(self):
        g = self.generator.num_parameters()
        d = self.discriminator.num_parameters()
        lines = [
            "GAN v2 (batched, minibatch features + feature matching)  "
            f"latent={self.latent_dim} hidden={self.hidden_dim} "
            f"image={self.image_dim}  lr_g={self.lr_g} lr_d={self.lr_d} "
            f"seed={self.seed}  matmul={matmul_backend()}",
            f"  Generator:     {self.latent_dim} -> {self.hidden_dim} "
            f"(LeakyReLU) -> {self.image_dim} (tanh)   {g:,} params",
            f"  Discriminator: {self.image_dim} -> {self.hidden_dim} "
            f"(LeakyReLU) -> [{self.discriminator.feat_dim} features] "
            f"-> 1 (sigmoid)     {d:,} params",
            f"  md_mode={self.md_mode} "
            f"(kernels={self.md_kernels} dim={self.md_dim})  "
            f"fm_lambda={self.fm_lambda}",
            f"  Total trainable parameters: {g + d:,}",
        ]
        return "\n".join(lines)

    # -- weights persistence (gan-weights-v1 + v2 extension keys) ---------
    def save_weights(self, path):
        """Save G+D weights as JSON.

        The base layout is exactly the gan-weights-v1 format
        (``GAN.save_weights``), so Python readers that only know v1
        still load the generator. (demo/gan.js is NOT such a reader
        any more -- it now runs the v6 DCGAN and rejects any format
        other than gan-v6-weights-v1.) v2-only state rides along as
        extra keys (``md_mode``, ``md_kernels``, ``md_dim``,
        ``fm_lambda``, ``minibatch_T``), which v1 readers ignore.
        Note the v2 discriminator's fc2 is (1 x feat_dim), not
        (1 x hidden), when minibatch features are on, so a v1-only
        reader cannot score with it; generation still works from
        the generator layers alone.
        """
        data = {
            "format": "gan-weights-v1",
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "image_dim": self.image_dim,
            "seed": self.seed,
            "alpha": self.alpha,
            "lr": self.lr,
            "lr_g": self.lr_g,
            "lr_d": self.lr_d,
            "md_mode": self.md_mode,
            "md_kernels": self.md_kernels,
            "md_dim": self.md_dim,
            "fm_lambda": self.fm_lambda,
            "generator": {
                "fc1": {"W": [self.generator.fc1.W[i * self.latent_dim:
                                                   (i + 1) * self.latent_dim]
                              for i in range(self.hidden_dim)],
                        "b": list(self.generator.fc1.b)},
                "fc2": {"W": [self.generator.fc2.W[i * self.hidden_dim:
                                                   (i + 1) * self.hidden_dim]
                              for i in range(self.image_dim)],
                        "b": list(self.generator.fc2.b)},
            },
            "discriminator": {
                "fc1": {"W": [self.discriminator.fc1.W[i * self.image_dim:
                                                       (i + 1) * self.image_dim]
                              for i in range(self.hidden_dim)],
                        "b": list(self.discriminator.fc1.b)},
                "fc2": {"W": [self.discriminator.fc2.W],
                        "b": list(self.discriminator.fc2.b)},
            },
        }
        if self.discriminator.md is not None:
            data["minibatch_T"] = list(self.discriminator.md.W)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    @classmethod
    def load_weights(cls, path):
        """Rebuild a GANv2 from a ``save_weights()`` JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != "gan-weights-v1":
            raise ValueError(f"{path}: unknown weights format "
                             f"{data.get('format')!r}")
        gan = cls(latent_dim=data["latent_dim"],
                  hidden_dim=data["hidden_dim"],
                  image_dim=data["image_dim"],
                  seed=data.get("seed", 42),
                  lr=data.get("lr", 2e-4),
                  alpha=data.get("alpha", 0.2),
                  lr_g=data.get("lr_g"),
                  lr_d=data.get("lr_d"),
                  md_mode=data.get("md_mode", "none"),
                  md_kernels=data.get("md_kernels", 8),
                  md_dim=data.get("md_dim", 5),
                  fm_lambda=data.get("fm_lambda", 0.0))
        for net_key, net, layers in (
                ("generator", gan.generator,
                 (("fc1", gan.generator.fc1, gan.generator.latent_dim,
                   gan.generator.hidden_dim),
                  ("fc2", gan.generator.fc2, gan.generator.hidden_dim,
                   gan.generator.image_dim))),
                ("discriminator", gan.discriminator,
                 (("fc1", gan.discriminator.fc1,
                   gan.discriminator.image_dim, gan.discriminator.hidden_dim),
                  ("fc2", gan.discriminator.fc2,
                   gan.discriminator.feat_dim, 1)))):
            for layer_key, layer, in_size, out_size in layers:
                saved = data[net_key][layer_key]
                W = [w for row in saved["W"] for w in row]
                b = list(saved["b"])
                if (len(W) != out_size * in_size
                        or len(b) != out_size):
                    raise ValueError(
                        f"{path}: {net_key}.{layer_key} shape mismatch")
                layer.W = W
                layer.b = b
                layer.mark_dirty()
        if gan.discriminator.md is not None:
            saved_T = data.get("minibatch_T")
            if saved_T is None or len(saved_T) != len(
                    gan.discriminator.md.W):
                raise ValueError(f"{path}: minibatch_T missing or wrong "
                                 f"size for md_mode={gan.md_mode!r}")
            gan.discriminator.md.W = list(saved_T)
        return gan

    # -- one training step per network (batched) ----------------------------
    def _bce(self, probs, y):
        """Mean BCE over a flat probs list against scalar target y."""
        eps = 1e-15
        total = 0.0
        for p in probs:
            p = min(max(p, eps), 1.0 - eps)
            total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
        return total / len(probs)

    def _train_discriminator_batch(self, real, fake, bsz,
                                   real_target=1.0, lr=None):
        """One D step on a batch: real -> real_target, fake -> 0.

        ``real`` / ``fake`` are flat (bsz x image). Returns the mean
        BCE over the batch (real + fake halves), matching v1's
        normalisation (divide by 2 * bsz). Gradients are mean
        gradients: dz is scaled by 1/(2*bsz) per half.
        """
        self.discriminator.zero_grad()
        p_real = self.discriminator.forward(real, bsz)
        self._mean_h_real = self.discriminator.hidden_mean()
        loss_real = self._bce(p_real, real_target)
        dz = [(p - real_target) / (2.0 * bsz) for p in p_real]
        self.discriminator.backward_from_logits(dz, bsz, need_dx=False)
        p_fake = self.discriminator.forward(fake, bsz)
        loss_fake = self._bce(p_fake, 0.0)
        dz = [p / (2.0 * bsz) for p in p_fake]
        self.discriminator.backward_from_logits(dz, bsz, need_dx=False)
        self.opt_d.step(self.discriminator.adam_pairs(), lr=lr)
        self.discriminator.mark_dirty()
        return 0.5 * (loss_real + loss_fake)

    def _train_generator_batch(self, bsz, lr=None):
        """One G step on a batch: fresh fakes, trained to fool D.

        Loss is BCE against target 1 plus, when fm_lambda > 0, the
        feature-matching term on D's hidden means. D's gradients
        from this pass are discarded. Returns (mean BCE, fm loss).
        """
        self.generator.zero_grad()
        self.discriminator.zero_grad()  # throw away D grads from this pass
        z = self.sample_noise(bsz)
        fake = self.generator.forward(z, bsz)
        p = self.discriminator.forward(fake, bsz)
        loss = self._bce(p, 1.0)
        dz = [(v - 1.0) / bsz for v in p]
        extra_dh = None
        fm_loss = 0.0
        if self.fm_lambda > 0.0 and self._mean_h_real is not None:
            mean_fake = self.discriminator.hidden_mean()
            diff = [mf - mr for mf, mr in
                    zip(mean_fake, self._mean_h_real)]
            fm_loss = sum(d * d for d in diff)
            lam = self.fm_lambda
            # dL/dh_fake[i, f] = 2 * lambda * diff[f] / bsz, same vector
            # for every sample; the LeakyReLU mask is applied inside
            # backward_from_logits via extra_dh (post-activation grad).
            extra_dh = [2.0 * lam * d / bsz for d in diff] * bsz
        grad_x = self.discriminator.backward_from_logits(
            dz, bsz, need_dx=True, accumulate=False, extra_dh=extra_dh)
        self.generator.backward(grad_x, bsz)
        self.discriminator.zero_grad()  # discard D grads from this pass
        self.opt_g.step(self.generator.adam_pairs(), lr=lr)
        self.generator.mark_dirty()
        return loss, fm_loss

    # -- full training -------------------------------------------------------
    def train(self, X, epochs=3, batch_size=32, verbose=True,
              g_steps=1, d_steps=1, label_smoothing=0.0,
              lr_g=None, lr_d=None, scaled=True):
        """Train on X (list of images).

        ``scaled=True``: X holds floats already in [-1, 1] (v1 style).
        ``scaled=False``: X holds raw uint8 ints (0-255); each batch
        is scaled to [-1, 1] on the fly, so a full 60,000-image run
        does not keep 60,000 pre-scaled float lists in memory.
        Otherwise the semantics match gan.GAN.train exactly (shuffle
        per epoch with self.rng, d_steps D steps then g_steps G steps
        per batch, label smoothing on the D step only).
        """
        n = len(X)
        if n == 0:
            raise ValueError("train: empty dataset")
        if batch_size < 1:
            raise ValueError(f"train: batch_size must be >= 1, "
                             f"got {batch_size}")
        if g_steps < 1 or d_steps < 1:
            raise ValueError("train: g_steps and d_steps must be >= 1")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError("train: label_smoothing must be in [0, 1), "
                             f"got {label_smoothing}")
        eff_lr_g = self.lr_g if lr_g is None else lr_g
        eff_lr_d = self.lr_d if lr_d is None else lr_d
        real_target = 1.0 - label_smoothing
        for epoch in range(1, epochs + 1):
            idx = list(range(n))
            self.rng.shuffle(idx)
            d_sum = 0.0
            g_sum = 0.0
            fm_sum = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                bsz = len(batch_idx)
                if scaled:
                    real = [v for i in batch_idx for v in X[i]]
                else:
                    real = [2.0 * (p / 255.0) - 1.0
                            for i in batch_idx for p in X[i]]
                d_loss_sum = 0.0
                for _ in range(d_steps):
                    z = self.sample_noise(bsz)
                    fake = self.generator.forward(z, bsz)
                    d_loss_sum += self._train_discriminator_batch(
                        real, fake, bsz, real_target=real_target,
                        lr=eff_lr_d)
                g_loss_sum = 0.0
                fm_loss_sum = 0.0
                for _ in range(g_steps):
                    gl, fl = self._train_generator_batch(bsz, lr=eff_lr_g)
                    g_loss_sum += gl
                    fm_loss_sum += fl
                d_sum += d_loss_sum / d_steps
                g_sum += g_loss_sum / g_steps
                fm_sum += fm_loss_sum / g_steps
                batches += 1
            d_epoch = d_sum / batches
            g_epoch = g_sum / batches
            fm_epoch = fm_sum / batches
            self.d_losses.append(d_epoch)
            self.g_losses.append(g_epoch)
            self.fm_losses.append(fm_epoch)
            if verbose:
                print(f"  epoch {epoch}/{epochs}  "
                      f"D loss {d_epoch:.4f}  G loss {g_epoch:.4f}  "
                      f"FM loss {fm_epoch:.4f}")
        return self.d_losses, self.g_losses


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
