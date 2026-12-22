"""
gan_v4.py -- DCGAN (Radford et al., 2015) on MNIST, built ENTIRELY from scratch.

No numpy, no torch, no sklearn. Only the Python standard library
(plus the project's own OPTIONAL C matmul kernel, src/accel/, the
same one gan_v2.py uses).

Why v4 exists
------------
v1 (vanilla MLP GAN), v2 (MLP generator + minibatch discrimination)
and v3 (conditional MLP GAN, 12 experiments) all failed the same way:
the generator draws mode-collapsed noise, never a recognisable digit
-- v1 fool rate ~85% with cosine 0.912 vs 0.720 real; v2 fixed the
diversity (cosine 0.654) but still drew blobby noise; v3's best
independent CNN conditional accuracy was 12.0% vs 10% chance. The
common factor is the MLP generator: it has no notion that a digit is
a spatial pattern. DCGAN's fix is architectural -- convolutional
generator and discriminator -- so v4 is the first GAN in this repo
whose generator and discriminator are both convolutional.

Architecture (small DCGAN, sized for pure-Python training)
----------------------------------------------------------
Generator:  z(100) -> Dense -> 32x7x7 (LeakyReLU 0.2)
            -> nearest-neighbour upsample x2 -> 32x14x14
            -> Conv 32->16, 3x3, same (LeakyReLU 0.2)
            -> nearest-neighbour upsample x2 -> 16x28x28
            -> Conv 16->8, 3x3, same (LeakyReLU 0.2)
            -> Conv 8->1, 3x3, same -> tanh -> 28x28 image
Discriminator: image 1x28x28
            -> Conv 1->16, 3x3, stride 2, same (LeakyReLU 0.2) -> 16x14x14
            -> Conv 16->32, 3x3, stride 2, same (LeakyReLU 0.2) -> 32x7x7
            -> flatten (1568) -> Dense -> 1 (sigmoid)
No batch norm in the pilot (added only if instability demands it);
Adam beta1=0.5, the DCGAN literature default (v1/v2/v3 used 0.9).

How the convolution runs fast enough
------------------------------------
A convolution is one matmul once the input is unfolded (im2col):
``out = W_flat . cols`` where ``cols`` is (C*KH*KW) x (B*OH*OW).
The matmul itself is the C kernel from gan_v2 (``_matmul``); the
unfolding is slice copies, which run in C. The backward pass is the
same two matmuls in reverse plus a col2im scatter. Every gradient
is verified against central finite differences in tests/test_gan_v4.py.

Training matches v1/v2 conventions: BCE loss, Adam lr_g / lr_d,
g_steps / d_steps, label smoothing on the D step only, per-sample
gradients averaged over the batch. ``GANv4.train`` accepts raw uint8
images (0-255) and scales each batch to [-1, 1] on the fly.

Example
-------
    from gan_v4 import GANv4
    gan = GANv4()
    gan.train(X_raw_uint8, epochs=3, batch_size=32)
    print(gan.d_losses, gan.g_losses)
    img = gan.generate(gan.sample_noise(1)[0])
"""

import json
import math
import random

try:
    from .gan_v2 import BatchedAdam, BatchedDense, _leaky_backward, _leaky_forward
    from .gan_v2 import _matmul, _tanh_backward, _tanh_forward, _transpose
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from gan_v2 import BatchedAdam, BatchedDense, _leaky_backward, _leaky_forward
    from gan_v2 import _matmul, _tanh_backward, _tanh_forward, _transpose

__all__ = [
    "BatchedConv2D",
    "Upsample2D",
    "Generator4",
    "Discriminator4",
    "GANv4",
    "matmul_backend",
]

try:
    from .gan_v2 import matmul_backend  # noqa: E402  (re-exported for drivers)
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from gan_v2 import matmul_backend  # noqa: E402  (re-exported for drivers)


# ---------------------------------------------------------------------------
# Helpers: sigmoid + BCE on flat lists (same maths as gan.py)
# ---------------------------------------------------------------------------

def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _sigmoid_flat(z):
    return [_sigmoid(v) for v in z]


def _bce(p, y):
    """Binary cross-entropy for one sample; p clamped off 0/1."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


# ---------------------------------------------------------------------------
# BatchedConv2D -- 2D convolution on flat batches, via im2col + C matmul
# ---------------------------------------------------------------------------

class BatchedConv2D:
    """Conv2D on a flat batch: X is (B, C, H, W) row-major, output is
    (B, F, OH, OW) row-major. ``W`` is flat (F, C*KH*KW) in (c, u, v)
    order, ``b`` is flat (F). Padding "same" only (the DCGAN use case);
    stride 1 or 2. Gradients accumulate into ``grad_W`` / ``grad_b``
    (mean gradients -- callers scale dOut by 1/batch_size) and are
    applied by BatchedAdam.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 seed=42, W=None, b=None):
        if kernel_size != 3:
            raise ValueError("BatchedConv2D: only kernel_size=3 is supported")
        if stride not in (1, 2):
            raise ValueError("BatchedConv2D: stride must be 1 or 2, "
                             f"got {stride}")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh = self.kw = 3
        self.stride = stride
        self.seed = seed
        k = in_channels * 9
        if W is None:
            rng = random.Random(seed)
            fan_in = in_channels * 9
            fan_out = out_channels * 9
            limit = math.sqrt(6.0 / (fan_in + fan_out))
            W = [rng.uniform(-limit, limit)
                 for _ in range(out_channels * k)]
            b = [0.0] * out_channels
        self.W = list(W)
        self.b = list(b)
        self.grad_W = [0.0] * (out_channels * k)
        self.grad_b = [0.0] * out_channels
        # cache for backward()
        self.cols = None
        self.bsz = 0
        self.in_h = 0
        self.in_w = 0
        self.pad_h = 0
        self.pad_w = 0
        self.out_h = 0
        self.out_w = 0

    def num_parameters(self):
        return len(self.W) + len(self.b)

    def mark_dirty(self):
        # No weight cache in this layer (forward reads self.W directly);
        # present so networks can invalidate every layer uniformly.
        pass

    # -- shape helpers ------------------------------------------------------
    def _pad_amounts(self, h, w):
        """(pad_top, pad_bottom, pad_left, pad_right) for "same" padding."""
        out_h = -(-h // self.stride)
        out_w = -(-w // self.stride)
        pad_h = max((out_h - 1) * self.stride + 3 - h, 0)
        pad_w = max((out_w - 1) * self.stride + 3 - w, 0)
        return pad_h // 2, pad_h - pad_h // 2, pad_w // 2, pad_w - pad_w // 2

    def _im2col(self, X, bsz, C, H, W):
        """Unfold the padded batch into cols (C*9) x (B*OH*OW).

        Row r = c*9 + u*3 + v holds, for every (b, i, j), the padded
        input value Xp[b, c, i*s+u, j*s+v]. Built with row slices, so
        the per-element copying runs in C.
        """
        s = self.stride
        pt, pb, pl, pr = self._pad_amounts(H, W)
        Hp, Wp = H + pt + pb, W + pl + pr
        OH = -(-H // s)
        OW = -(-W // s)
        self.pad_h, self.pad_w = pt, pl
        self.out_h, self.out_w = OH, OW
        # padded batch, flat (B, C, Hp, Wp)
        Xp = [0.0] * (bsz * C * Hp * Wp)
        for b in range(bsz):
            for c in range(C):
                src0 = (b * C + c) * H * W
                for h in range(H):
                    dst = ((b * C + c) * Hp + h + pt) * Wp + pl
                    Xp[dst:dst + W] = X[src0 + h * W:src0 + (h + 1) * W]
        cols = [0.0] * (C * 9 * bsz * OH * OW)
        N = bsz * OH * OW
        for c in range(C):
            for u in range(3):
                for v in range(3):
                    r = c * 9 + u * 3 + v
                    row0 = r * N
                    for b in range(bsz):
                        for i in range(OH):
                            src = ((b * C + c) * Hp + i * s + u) * Wp + v
                            dst = row0 + (b * OH + i) * OW
                            cols[dst:dst + OW] = Xp[src:src + OW * s:s]
        return cols, Hp, Wp

    def forward(self, X, bsz, C, H, W):
        """X flat (B, C, H, W) -> flat (B, F, OH, OW)."""
        self.bsz, self.in_h, self.in_w = bsz, H, W
        self.in_channels = C
        cols, _Hp, _Wp = self._im2col(X, bsz, C, H, W)
        self.cols = cols
        OH, OW, F = self.out_h, self.out_w, self.out_channels
        K = C * 9
        N = bsz * OH * OW
        # out (F x N) = W (F x K) . cols (K x N)
        out = _matmul(self.W, cols, F, K, N)
        # bias + reshape to (B, F, OH, OW): out[f, n] -> out[b, f, i, j]
        res = [0.0] * (bsz * F * OH * OW)
        for f in range(F):
            bf = self.b[f]
            fbase = f * N
            for b in range(bsz):
                for i in range(OH):
                    src = fbase + (b * OH + i) * OW
                    dst = ((b * F + f) * OH + i) * OW
                    res[dst:dst + OW] = [v + bf for v in out[src:src + OW]]
        return res

    def backward(self, dOut, bsz, accumulate=True):
        """dOut flat (B, F, OH, OW) -> dX flat (B, C, H, W).

        Accumulates grad_W / grad_b (dOut is already scaled by
        1/batch_size by the caller).
        """
        F, C = self.out_channels, self.in_channels
        OH, OW = self.out_h, self.out_w
        H, W = self.in_h, self.in_w
        K = C * 9
        N = bsz * OH * OW
        # dOut as (F x N): dOut[b, f, i, j] -> dOut[f, b*OH*OW + i*OW + j]
        dOutFN = [0.0] * (F * N)
        for f in range(F):
            for b in range(bsz):
                for i in range(OH):
                    src = ((b * F + f) * OH + i) * OW
                    dst = f * N + (b * OH + i) * OW
                    dOutFN[dst:dst + OW] = dOut[src:src + OW]
        if accumulate:
            colsT = _transpose(self.cols, K, N)
            gW = _matmul(dOutFN, colsT, F, N, K)
            self.grad_W = [g + v for g, v in zip(self.grad_W, gW)]
            self.grad_b = [gb + sum(dOutFN[f * N:(f + 1) * N])
                           for f, gb in enumerate(self.grad_b)]
        # dCols (K x N) = W^T (K x F) . dOut (F x N)
        WT = _transpose(self.W, F, K)
        dCols = _matmul(WT, dOutFN, K, F, N)
        # col2im: scatter dCols back into the padded input gradient
        s = self.stride
        pt, pl = self.pad_h, self.pad_w
        # pad amounts recomputed exactly as in _im2col.
        _pt, pb, _pl, pr = self._pad_amounts(H, W)
        Hp, Wp = H + _pt + pb, W + _pl + pr
        dXp = [0.0] * (bsz * C * Hp * Wp)
        for c in range(C):
            for u in range(3):
                for v in range(3):
                    r = c * 9 + u * 3 + v
                    row0 = r * N
                    for b in range(bsz):
                        for i in range(OH):
                            src = row0 + (b * OH + i) * OW
                            dst = ((b * C + c) * Hp + i * s + u) * Wp + v
                            seg = dCols[src:src + OW]
                            old = dXp[dst:dst + OW * s:s]
                            dXp[dst:dst + OW * s:s] = [a + g for a, g in
                                                      zip(old, seg)]
        # strip the padding -> dX (B, C, H, W)
        dX = [0.0] * (bsz * C * H * W)
        for b in range(bsz):
            for c in range(C):
                for h in range(H):
                    src = ((b * C + c) * Hp + h + _pt) * Wp + _pl
                    dst = (b * C + c) * H * W + h * W
                    dX[dst:dst + W] = dXp[src:src + W]
        return dX

    def zero_grad(self):
        self.grad_W = [0.0] * len(self.grad_W)
        self.grad_b = [0.0] * len(self.grad_b)

    def adam_pairs(self):
        return [(self.W, self.grad_W), (self.b, self.grad_b)]


# ---------------------------------------------------------------------------
# Upsample2D -- nearest-neighbour x2 (fixed, no parameters)
# ---------------------------------------------------------------------------

class Upsample2D:
    """(B, C, H, W) -> (B, C, 2H, 2W), each pixel repeated 2x2.
    Backward sums the 2x2 block gradients back onto the source pixel.
    """

    @staticmethod
    def forward(X, bsz, C, H, W):
        out = [0.0] * (bsz * C * 2 * H * 2 * W)
        for b in range(bsz):
            for c in range(C):
                for h in range(H):
                    src = (b * C + c) * H * W + h * W
                    row = X[src:src + W]
                    dbl = [v for v in row for _ in (0, 1)]
                    dst = (b * C + c) * 2 * H * 2 * W + (2 * h) * 2 * W
                    out[dst:dst + 2 * W] = dbl
                    out[dst + 2 * W:dst + 4 * W] = dbl
        return out

    @staticmethod
    def backward(dOut, bsz, C, H, W):
        dX = [0.0] * (bsz * C * H * W)
        for b in range(bsz):
            for c in range(C):
                for h in range(H):
                    dst = (b * C + c) * H * W + h * W
                    r0 = (b * C + c) * 2 * H * 2 * W + (2 * h) * 2 * W
                    top = dOut[r0:r0 + 2 * W]
                    bot = dOut[r0 + 2 * W:r0 + 4 * W]
                    dX[dst:dst + W] = [top[2 * j] + top[2 * j + 1]
                                       + bot[2 * j] + bot[2 * j + 1]
                                       for j in range(W)]
        return dX


# ---------------------------------------------------------------------------
# Generator: z(100) -> 32x7x7 -> up -> 32x14x14 -> conv -> 16x14x14
#            -> up -> 16x28x28 -> conv -> 8x28x28 -> conv -> 1x28x28 (tanh)
# ---------------------------------------------------------------------------

class Generator4:
    def __init__(self, latent_dim=100, seed=42, alpha=0.2):
        self.latent_dim = latent_dim
        self.alpha = alpha
        rng = random.Random(seed)
        self.fc1 = BatchedDense(latent_dim, 32 * 7 * 7, rng, init="he")
        self.conv1 = BatchedConv2D(32, 16, 3, stride=1, seed=seed + 1)
        self.conv2 = BatchedConv2D(16, 8, 3, stride=1, seed=seed + 2)
        self.conv3 = BatchedConv2D(8, 1, 3, stride=1, seed=seed + 3)
        self.layers = [self.fc1, self.conv1, self.conv2, self.conv3]

    def forward(self, Z, bsz):
        """Z flat (B, latent) -> images flat (B, 784) in [-1, 1]."""
        return self.forward_cache(Z, bsz)

    def backward(self, grad_out, bsz):
        """grad w.r.t. tanh output (B, 784) -> dL/dZ (B, latent).

        Reverse of forward_cache: tanh -> conv3 -> leaky2 -> conv2
        -> upsample(16,14,14) -> leaky1 -> conv1 -> upsample(32,7,7)
        -> leaky0 -> fc1. The leaky backward for a stage runs AFTER
        the upsample backward that feeds it (the leaky sits before
        the upsample in the forward pass).
        """
        g = _tanh_backward(grad_out, self._tanh_out)
        g = self.conv3.backward(g, bsz)
        g = _leaky_backward(g, self._leaky2_out, self.alpha)
        g = self.conv2.backward(g, bsz)
        g = Upsample2D.backward(g, bsz, 16, 14, 14)
        g = _leaky_backward(g, self._leaky1_out, self.alpha)
        g = self.conv1.backward(g, bsz)
        g = Upsample2D.backward(g, bsz, 32, 7, 7)
        g = _leaky_backward(g, self._leaky0_out, self.alpha)
        return self.fc1.backward(g, bsz, need_dx=True)

    def forward_cache(self, Z, bsz):
        """forward() that also caches the activation outputs backward()
        needs (leaky/tanh outputs). Returns the tanh images."""
        h = self.fc1.forward(Z, bsz)
        self._leaky0_out = _leaky_forward(h, self.alpha)
        h = Upsample2D.forward(self._leaky0_out, bsz, 32, 7, 7)
        h = self.conv1.forward(h, bsz, 32, 14, 14)
        self._leaky1_out = _leaky_forward(h, self.alpha)
        h = Upsample2D.forward(self._leaky1_out, bsz, 16, 14, 14)
        h = self.conv2.forward(h, bsz, 16, 28, 28)
        self._leaky2_out = _leaky_forward(h, self.alpha)
        # NOTE: conv3 takes the ACTIVATED output (_leaky2_out), not the
        # raw conv2 output still sitting in h -- passing h here was a
        # real bug (forward/backward mismatch, caught by the grad check).
        h = self.conv3.forward(self._leaky2_out, bsz, 8, 28, 28)
        self._tanh_out = _tanh_forward(h)
        return self._tanh_out

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def adam_pairs(self):
        pairs = []
        for layer in self.layers:
            pairs.extend(layer.adam_pairs())
        return pairs

    def mark_dirty(self):
        """Drop every layer's cached weight transform after an Adam step.

        BatchedDense caches W transposed; BatchedAdam updates W in place
        and never invalidates the cache, so without this call the dense
        forward keeps using the transpose of the weights as they were
        when the cache was first built (frozen at init for the whole
        run). See tests/test_gan_v4_stale_cache.py.
        """
        for layer in self.layers:
            layer.mark_dirty()

    def num_parameters(self):
        return sum(layer.num_parameters() for layer in self.layers)


# ---------------------------------------------------------------------------
# Discriminator: 1x28x28 -> conv s2 -> 16x14x14 -> conv s2 -> 32x7x7
#                -> flatten -> Dense -> 1 (sigmoid)
# ---------------------------------------------------------------------------

class Discriminator4:
    def __init__(self, seed=43, alpha=0.2):
        self.alpha = alpha
        self.conv1 = BatchedConv2D(1, 16, 3, stride=2, seed=seed)
        self.conv2 = BatchedConv2D(16, 32, 3, stride=2, seed=seed + 1)
        self.fc = BatchedDense(32 * 7 * 7, 1, random.Random(seed + 2),
                               init="xavier")
        self.layers = [self.conv1, self.conv2, self.fc]

    def forward_logits(self, X, bsz):
        """X flat (B, 784) in [-1, 1] -> logits flat (B,)."""
        h = self.conv1.forward(X, bsz, 1, 28, 28)   # (B, 16, 14, 14)
        self._leaky1_out = _leaky_forward(h, self.alpha)
        h = self.conv2.forward(self._leaky1_out, bsz, 16, 14, 14)
        self._leaky2_out = _leaky_forward(h, self.alpha)  # (B, 32, 7, 7)
        z = self.fc.forward(self._leaky2_out, bsz)  # (B, 1)
        return z

    def forward(self, X, bsz):
        return _sigmoid_flat(self.forward_logits(X, bsz))

    def backward_from_logits(self, grad_z, bsz):
        """grad w.r.t. logits (B,) -> dL/dX (B, 784)."""
        g = self.fc.backward(list(grad_z), bsz, need_dx=True)
        g = _leaky_backward(g, self._leaky2_out, self.alpha)
        g = self.conv2.backward(g, bsz)
        g = _leaky_backward(g, self._leaky1_out, self.alpha)
        return self.conv1.backward(g, bsz)

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def adam_pairs(self):
        pairs = []
        for layer in self.layers:
            pairs.extend(layer.adam_pairs())
        return pairs

    def mark_dirty(self):
        """Drop every layer's cached weight transform after an Adam step.

        Same stale-cache hazard as Generator4.mark_dirty: without this,
        the fc forward keeps using the transpose of its initial weights
        for the whole run. See tests/test_gan_v4_stale_cache.py.
        """
        for layer in self.layers:
            layer.mark_dirty()

    def num_parameters(self):
        return sum(layer.num_parameters() for layer in self.layers)


# ---------------------------------------------------------------------------
# The DCGAN
# ---------------------------------------------------------------------------

class GANv4:
    """DCGAN (Radford et al., 2015) on 28x28 images, batched.

    Adam beta1=0.5 (the DCGAN default) unless told otherwise.
    """

    def __init__(self, latent_dim=100, seed=42, lr=2e-4, alpha=0.2,
                 lr_g=None, lr_d=None, beta1=0.5):
        self.latent_dim = latent_dim
        self.seed = seed
        self.lr = lr
        self.alpha = alpha
        self.lr_g = lr if lr_g is None else lr_g
        self.lr_d = lr if lr_d is None else lr_d
        self.beta1 = beta1
        self.generator = Generator4(latent_dim, seed=seed, alpha=alpha)
        self.discriminator = Discriminator4(seed=seed + 1, alpha=alpha)
        self.opt_g = BatchedAdam(lr=self.lr_g, beta1=beta1)
        self.opt_d = BatchedAdam(lr=self.lr_d, beta1=beta1)
        self.rng = random.Random(seed + 1000)
        self.d_losses = []
        self.g_losses = []

    # -- sampling / inference ----------------------------------------------
    def sample_noise(self, n=1):
        """n noise vectors, each latent_dim standard-normal values.

        Same shape as gan.GAN.sample_noise: a list of n vectors
        (callers that need one flat batch flatten it themselves).
        """
        return [[self.rng.gauss(0.0, 1.0) for _ in range(self.latent_dim)]
                for _ in range(n)]

    def generate(self, z):
        """One noise vector -> one image (784 values in [-1, 1])."""
        return self.generator.forward_cache(list(z), 1)

    def generate_batch(self, Z, bsz):
        """Z: list of bsz noise vectors -> flat (bsz, 784) images."""
        flat = [v for z in Z for v in z]
        return self.generator.forward_cache(flat, bsz)

    def discriminate(self, x):
        return self.discriminator.forward(list(x), 1)[0]

    def num_parameters(self):
        return (self.generator.num_parameters()
                + self.discriminator.num_parameters())

    def summary(self):
        g = self.generator.num_parameters()
        d = self.discriminator.num_parameters()
        lines = [
            "DCGAN v4 (Radford et al., 2015)  "
            f"latent={self.latent_dim}  lr_g={self.lr_g} lr_d={self.lr_d} "
            f"beta1={self.beta1}  seed={self.seed}",
            "  Generator:     z(100) -> Dense 1568 -> 32x7x7 "
            "-> up -> Conv 32->16 -> up -> Conv 16->8 -> Conv 8->1 (tanh)"
            f"   {g:,} params",
            "  Discriminator: 1x28x28 -> Conv 1->16 s2 -> Conv 16->32 s2 "
            f"-> Dense 1568->1 (sigmoid)     {d:,} params",
            f"  Total trainable parameters: {g + d:,}",
        ]
        return "\n".join(lines)

    # -- weights persistence (JSON) -----------------------------------------
    def save_weights(self, path):
        data = {
            "format": "gan-v4-weights-v1",
            "latent_dim": self.latent_dim,
            "seed": self.seed,
            "alpha": self.alpha,
            "lr": self.lr,
            "lr_g": self.lr_g,
            "lr_d": self.lr_d,
            "beta1": self.beta1,
            "generator": {
                "fc1": {"W": list(self.generator.fc1.W),
                        "b": list(self.generator.fc1.b)},
                "conv1": {"W": list(self.generator.conv1.W),
                          "b": list(self.generator.conv1.b)},
                "conv2": {"W": list(self.generator.conv2.W),
                          "b": list(self.generator.conv2.b)},
                "conv3": {"W": list(self.generator.conv3.W),
                          "b": list(self.generator.conv3.b)},
            },
            "discriminator": {
                "conv1": {"W": list(self.discriminator.conv1.W),
                          "b": list(self.discriminator.conv1.b)},
                "conv2": {"W": list(self.discriminator.conv2.W),
                          "b": list(self.discriminator.conv2.b)},
                "fc": {"W": list(self.discriminator.fc.W),
                       "b": list(self.discriminator.fc.b)},
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    @classmethod
    def load_weights(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != "gan-v4-weights-v1":
            raise ValueError(f"{path}: unknown weights format "
                             f"{data.get('format')!r}")
        gan = cls(latent_dim=data["latent_dim"], seed=data.get("seed", 42),
                  lr=data.get("lr", 2e-4), alpha=data.get("alpha", 0.2),
                  lr_g=data.get("lr_g"), lr_d=data.get("lr_d"),
                  beta1=data.get("beta1", 0.5))
        for net_key, net, keys in (
                ("generator", gan.generator,
                 ("fc1", "conv1", "conv2", "conv3")),
                ("discriminator", gan.discriminator,
                 ("conv1", "conv2", "fc"))):
            for key in keys:
                layer = getattr(net, key)
                saved = data[net_key][key]
                layer.W = list(saved["W"])
                layer.b = list(saved["b"])
        return gan

    # -- one training step per network --------------------------------------
    def _train_discriminator_batch(self, real_batch, fake_batch,
                                   real_target=1.0):
        """One D step on a batch (real + fake halves). Returns mean BCE."""
        bsz = len(real_batch) // 784
        self.discriminator.zero_grad()
        # real half: X is already flat (B, 784)
        logits = self.discriminator.forward_logits(real_batch, bsz)
        probs = _sigmoid_flat(logits)
        loss = sum(_bce(p, real_target) for p in probs)
        grad = [(p - real_target) / (2 * bsz) for p in probs]
        self.discriminator.backward_from_logits(grad, bsz)
        # fake half
        logits = self.discriminator.forward_logits(fake_batch, bsz)
        probs = _sigmoid_flat(logits)
        loss += sum(_bce(p, 0.0) for p in probs)
        grad = [(p - 0.0) / (2 * bsz) for p in probs]
        self.discriminator.backward_from_logits(grad, bsz)
        self.opt_d.step(self.discriminator.adam_pairs())
        # BatchedAdam updates W in place; the fc layer caches W
        # transposed, so the cache must be dropped or the next forward
        # reuses the pre-step weights (stale-cache bug: the fc forward
        # stayed frozen at its initial weights for the whole run).
        self.discriminator.mark_dirty()
        return loss / (2 * bsz)

    def _train_generator_batch(self, batch_size):
        """One G step: fresh fakes trained to fool D (target 1)."""
        self.generator.zero_grad()
        self.discriminator.zero_grad()  # D grads from this pass discarded
        z = [v for vec in self.sample_noise(batch_size) for v in vec]
        fake = self.generator.forward_cache(z, batch_size)
        logits = self.discriminator.forward_logits(fake, batch_size)
        probs = _sigmoid_flat(logits)
        loss = sum(_bce(p, 1.0) for p in probs) / batch_size
        grad = [(p - 1.0) / batch_size for p in probs]
        grad_x = self.discriminator.backward_from_logits(grad, batch_size)
        self.generator.backward(grad_x, batch_size)
        self.opt_g.step(self.generator.adam_pairs())
        # Same stale-cache hazard as the discriminator step: drop the
        # fc layer's cached transpose or the generator's fc1 forward
        # stays frozen at its initial weights.
        self.generator.mark_dirty()
        return loss

    # -- full training -------------------------------------------------------
    def train(self, X, epochs=3, batch_size=32, verbose=True,
              g_steps=1, d_steps=1, label_smoothing=0.0,
              lr_g=None, lr_d=None, callback=None,
              mid_state=None, batch_callback=None):
        """Train on X: flat uint8 images (0-255), scaled per batch.

        ``callback(epoch, gan)`` runs after every epoch (drivers use it
        for checkpointing). ``batch_callback(epoch, batches_done, gan,
        state)`` runs after every batch, where ``state`` carries the
        in-progress epoch's ``idx`` (shuffled order), ``d_sum``,
        ``g_sum`` and ``batches`` -- drivers use it for mid-epoch
        checkpointing.

        ``mid_state`` resumes an epoch mid-way (see
        benchmarks/run_gan_v4.py): it must carry the epoch number,
        ``batches_done``, the epoch's shuffled ``idx`` and the partial
        loss sums. The resumed trajectory is bit-identical to an
        uninterrupted run: weights, Adam moments and the rng state are
        restored by the caller, the data order comes from ``idx``
        (never re-shuffled), and the partial sums continue
        accumulating, so the epoch-end averages match exactly.
        Returns (d_losses, g_losses).
        """
        n = len(X)
        if n == 0:
            raise ValueError("train: empty dataset")
        eff_lr_g = self.lr_g if lr_g is None else lr_g
        eff_lr_d = self.lr_d if lr_d is None else lr_d
        # Per-call lr overrides only change the rate, never reset Adam
        # state (a resume must keep its moments).
        self.opt_g.lr = eff_lr_g
        self.opt_d.lr = eff_lr_d
        real_target = 1.0 - label_smoothing
        start_epoch = len(self.d_losses)
        if mid_state is not None:
            # Defensive: a mid-epoch resume only makes sense for the
            # next epoch after the completed ones.
            if mid_state.get("epoch") != start_epoch + 1:
                raise ValueError(
                    "train: mid_state epoch "
                    f"{mid_state.get('epoch')} does not follow "
                    f"completed epochs {start_epoch}")
            if len(mid_state.get("idx", [])) != n:
                raise ValueError(
                    "train: mid_state idx length "
                    f"{len(mid_state.get('idx', []))} != dataset size {n}")
            batches_per_epoch = -(-n // batch_size)
            if not 0 <= mid_state.get("batches_done", -1) < batches_per_epoch:
                raise ValueError(
                    "train: mid_state batches_done "
                    f"{mid_state.get('batches_done')} out of range for "
                    f"{batches_per_epoch} batches/epoch")
        for epoch in range(start_epoch + 1, start_epoch + epochs + 1):
            if (mid_state is not None and epoch == mid_state["epoch"]):
                # Resume mid-epoch: same shuffled order, same partial
                # sums -- never re-shuffle, never reset the sums.
                idx = list(mid_state["idx"])
                d_sum = float(mid_state["d_sum"])
                g_sum = float(mid_state["g_sum"])
                batches = int(mid_state["batches"])
                start_batch = int(mid_state["batches_done"])
            else:
                idx = list(range(n))
                self.rng.shuffle(idx)
                d_sum = 0.0
                g_sum = 0.0
                batches = 0
                start_batch = 0
            for batch_no, start in enumerate(range(0, n, batch_size)):
                if batch_no < start_batch:
                    continue
                batch_idx = idx[start:start + batch_size]
                bsz = len(batch_idx)
                real = [2.0 * (X[i][j] / 255.0) - 1.0
                        for i in batch_idx for j in range(784)]
                d_loss_sum = 0.0
                for _ in range(d_steps):
                    fake = self.generate_batch(
                        self.sample_noise(bsz), bsz)
                    d_loss_sum += self._train_discriminator_batch(
                        real, fake, real_target=real_target)
                g_loss_sum = 0.0
                for _ in range(g_steps):
                    g_loss_sum += self._train_generator_batch(bsz)
                d_sum += d_loss_sum / d_steps
                g_sum += g_loss_sum / g_steps
                batches += 1
                if batch_callback is not None:
                    batch_callback(epoch, batches, self,
                                   {"d_sum": d_sum, "g_sum": g_sum,
                                    "batches": batches, "idx": idx})
            d_epoch = d_sum / batches
            g_epoch = g_sum / batches
            self.d_losses.append(d_epoch)
            self.g_losses.append(g_epoch)
            if verbose:
                print(f"  epoch {epoch}/{start_epoch + epochs}  "
                      f"D loss {d_epoch:.4f}  G loss {g_epoch:.4f}",
                      flush=True)
            if callback is not None:
                callback(epoch, self)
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
