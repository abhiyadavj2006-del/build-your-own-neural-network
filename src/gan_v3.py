"""
gan_v3.py -- CONDITIONAL GAN on MNIST, built ENTIRELY from scratch.

No numpy, no torch, no sklearn. Only the Python standard library
(plus the project's own OPTIONAL C matmul kernel, src/accel/).

Why v3 exists
------------
The vanilla GAN (v1) produced mode-collapsed bright noise
(cosine 0.912 vs real 0.720). v2 fixed the diversity with minibatch
discrimination (cosine 0.912 in v1 -> 0.654 in v2, CNN top
class 37%; v2's own E0 control was 0.953 / 94%) but still
produced NO recognisable digits -- diverse blobby noise --
and the run had to be STOPPED at epoch 6 of 12 because the
discriminator dominated (D loss 1.03 -> 0.44, G loss 0.82 -> 1.73).
The generator never got a signal about WHAT to draw: fooling D with
any blob was enough. v3 gives it that signal, the classic fix
(Mirza & Osindero, 2014, "Conditional Generative Adversarial Nets"):
condition BOTH networks on the digit class label.

* Generator:     noise z (100) + one-hot label y (10) -> 256
                 (LeakyReLU) -> 784 (tanh). Same z, different y must
                 give different digits; the demo can ask for a chosen
                 digit.
* Discriminator: image (784) + one-hot label y (10) -> 256
                 (LeakyReLU) -> [optional minibatch-stddev feature]
                 -> 1 (sigmoid). D must now reject not only fake
                 images but images with the WRONG label, so G is
                 forced to draw the requested digit, not just any
                 digit-like blob.

Training matches v2's conventions (batched flat matrices, C matmul
with fastmath fallback, Adam lr_g / lr_d, g_steps / d_steps, label
smoothing on the D step only, mean gradients) and reuses v2's
BatchedDense / BatchedAdam / MinibatchStddev unchanged -- the only
new maths is the one-hot concatenation, which is pure data layout:
no new backward path except that the generator's gradient is the
IMAGE part (first 784 of 794) of the discriminator's input gradient
(the label part is a constant, not a learned parameter). Feature
matching is deliberately NOT carried over: v2 found it hurts (it
pulls G towards the average digit).

Labels per batch are BALANCED: each batch cycles 0..9 (shuffled),
so every D/G step sees every class -- a uniform-random draw would
starve some classes in small batches and let G ignore them.

Weights use a NEW format tag ("gan-weights-v3"): the generator's
fc1 is 256x110 and the discriminator's fc1 is 256x794, so v1/v2
readers must not mistake them for v1 weights. There is no JS demo
port of v3 in this repo (no demo/gan_v3.js); demo/gan.js now runs
the v6 DCGAN from demo/gan_v6_weights.js and rejects any format
other than gan-v6-weights-v1.

Example
-------
    from gan_v3 import GANv3
    gan = GANv3(md_mode="stddev")
    gan.train(X_raw_uint8, y_labels, epochs=3, batch_size=128)
    print(gan.d_losses, gan.g_losses)
    img = gan.generate(gan.sample_noise(1)[0], 7)   # a "7"
"""

import json
import math
import random

try:
    from .gan_v2 import (
        BatchedAdam,
        BatchedDense,
        MinibatchDiscrimination,
        MinibatchStddev,
        _leaky_backward,
        _leaky_forward,
        _tanh_backward,
        _tanh_forward,
        matmul_backend,
    )
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from gan_v2 import (
        BatchedAdam,
        BatchedDense,
        MinibatchDiscrimination,
        MinibatchStddev,
        _leaky_backward,
        _leaky_forward,
        _tanh_backward,
        _tanh_forward,
        matmul_backend,
    )

__all__ = [
    "Generator3",
    "Discriminator3",
    "GANv3",
    "matmul_backend",
]


def _one_hot_flat(labels, num_classes, scale=1.0):
    """labels (bsz ints) -> flat (bsz x num_classes) one-hot rows.

    ``scale`` multiplies the hot entry: the label is only 10 of the
    794/110 input values, so with scale=1.0 its contribution to a
    hidden unit is ~10x smaller than the image/noise contribution
    and the networks learn to ignore it (E1-E4: every requested
    digit renders the same blob). scale=5..10 makes the label a
    first-class input instead of a rounding error.
    """
    out = [0.0] * (len(labels) * num_classes)
    for r, lab in enumerate(labels):
        if not 0 <= lab < num_classes:
            raise ValueError(f"label {lab} out of range "
                             f"[0, {num_classes})")
        out[r * num_classes + lab] = scale
    return out


def _concat_rows(left, left_width, right, right_width, bsz):
    """Interleave two flat batch matrices row-wise: [left | right]."""
    out = [0.0] * (bsz * (left_width + right_width))
    w = left_width + right_width
    for r in range(bsz):
        base = r * w
        out[base:base + left_width] = \
            left[r * left_width:(r + 1) * left_width]
        out[base + left_width:base + w] = \
            right[r * right_width:(r + 1) * right_width]
    return out


# ---------------------------------------------------------------------------
# Generator3 -- z (latent) + one-hot y -> hidden layer(s) -> image (tanh)
#
# ``hidden_dims`` is a tuple of hidden-layer widths: (256,) is the
# original single-hidden-layer generator; (512, 512) is the
# deeper/wider alternative (lever 2 -- tried after plain conditioning
# and AC-GAN both failed to produce recognisable digits in E1-E10).
# A single hidden layer must map noise straight to pixels; two
# layers let the first compose stroke-like parts and the second
# assemble them, the structure Goodfellow et al. (2014) used
# (2 x 1200-wide) for their MNIST MLP GAN. The default (256,)
# reproduces the original weights exactly (same rng stream, same
# layer order), so earlier results stay reproducible.
# ---------------------------------------------------------------------------

class Generator3:
    """Turns a noise vector + digit label into a 28x28 image in [-1, 1]."""

    def __init__(self, latent_dim=100, num_classes=10, hidden_dims=(256,),
                 image_dim=784, seed=42, alpha=0.2):
        rng = random.Random(seed)
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.hidden_dims = tuple(hidden_dims)
        self.hidden_dim = self.hidden_dims[0]
        self.image_dim = image_dim
        self.in_dim = latent_dim + num_classes
        dims = [self.in_dim] + list(self.hidden_dims) + [image_dim]
        self.fcs = []
        for i in range(len(dims) - 1):
            init = "he" if i < len(dims) - 2 else "xavier"
            self.fcs.append(BatchedDense(dims[i], dims[i + 1], rng,
                                         init=init))
        # First / last layer, for callers that only know the
        # single-hidden-layer layout (save/load, checkpoints, tests).
        self.fc1 = self.fcs[0]
        self.fc2 = self.fcs[-1]
        self.alpha = alpha
        self.trainable_layers = list(self.fcs)
        self._cache = None

    def forward(self, Z, Y, bsz):
        """Z flat (bsz x latent), Y flat one-hot (bsz x classes)
        -> images flat (bsz x image)."""
        Zin = _concat_rows(Z, self.latent_dim, Y, self.num_classes, bsz)
        h = Zin
        hiddens = []
        for fc in self.fcs[:-1]:
            h = _leaky_forward(fc.forward(h, bsz), self.alpha)
            hiddens.append(h)
        out = _tanh_forward(self.fcs[-1].forward(h, bsz))
        self._cache = (Zin, hiddens, out)
        return out

    def backward(self, grad_out, bsz, need_dx=False):
        """grad_out flat (bsz x image) -> dZin flat (bsz x in_dim)
        when need_dx=True, else None.

        Training never consumes dL/dz (the default, which skips the
        first layer's dx pass); need_dx=True exists so the backward
        path stays gradient-checkable end to end.
        """
        _Zin, hiddens, out = self._cache
        dz = _tanh_backward(grad_out, out)
        n = len(self.fcs)
        for i in range(n - 1, -1, -1):
            need = True if i > 0 else need_dx
            dz = self.fcs[i].backward(dz, bsz, need_dx=need)
            if i > 0:
                dz = _leaky_backward(dz, hiddens[i - 1], self.alpha)
        return dz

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
# Discriminator3 -- image + one-hot y -> hidden -> [stddev] -> 1 (sigmoid)
# ---------------------------------------------------------------------------

class Discriminator3:
    """Scores an (image, label) pair: near 1 = "real image of that
    digit", near 0 = "fake, or the wrong digit for the label".

    With ``acgan=True`` (Odena et al., 2017, "Conditional Image
    Synthesis With Auxiliary Classifier GANs") the discriminator
    gains a second head: a 10-way classifier on the hidden features
    (image -> label). The plain conditional GAN failed because D
    NEVER learned to use its label input -- D(real, true label) and
    D(real, wrong label) were both 0.989 after training, so the
    generator got no label signal at all and drew the same blob for
    every digit. The classifier head fixes that structurally: D is
    trained (supervised, on real images) to predict the label, and
    G is trained to make D's classifier read its fakes as the
    requested digit. The classifier gives G a direct, shape-aware
    gradient that the real/fake game never provided. The head reads
    the hidden features h (not the minibatch features, which are
    batch statistics and meaningless for one image).
    """

    def __init__(self, image_dim=784, num_classes=10, hidden_dim=256,
                 seed=43, alpha=0.2, md_mode="none", md_kernels=8,
                 md_dim=5, acgan=False):
        if md_mode not in ("none", "md", "stddev", "md+stddev"):
            raise ValueError(f"md_mode must be 'none'/'md'/'stddev'/"
                             f"'md+stddev', got {md_mode!r}")
        rng = random.Random(seed)
        self.image_dim = image_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.md_mode = md_mode
        self.md_kernels = md_kernels
        self.md_dim = md_dim
        self.acgan = acgan
        self.in_dim = image_dim + num_classes
        self.fc1 = BatchedDense(self.in_dim, hidden_dim, rng, init="he")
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
        self.fc_cls = None
        if acgan:
            self.fc_cls = BatchedDense(hidden_dim, num_classes, rng,
                                       init="xavier")
        self.trainable_layers = [self.fc1, self.fc2]
        self._cache = None

    def forward(self, X, Y, bsz):
        """X flat (bsz x image), Y flat one-hot (bsz x classes)
        -> probs flat (bsz x 1).

        With acgan=True the classifier head reads a LABEL-BLIND
        hidden layer: h_img is a second pass through fc1 with the
        label columns zeroed, so the head can only classify from
        the IMAGE. (If it read h -- which contains the label input
        -- it would cheat by reading the requested label straight
        out of its input, the classifier loss would be ~0, and the
        generator would get no shape signal at all.) The extra fc1
        pass costs ~30% more compute (an approximate estimate; the
        basis -- which total it is 30% of, and on what machine/date
        -- was not recorded with the claim and it was not
        re-measured in the 2026-12-21 docstring audit); fc1's cached
        input is restored to the labelled Xin afterwards so the BCE
        backward (which reads the cache) stays correct, and
        backward_cls swaps the zero-label input back in while it runs.
        """
        Xin = _concat_rows(X, self.image_dim, Y, self.num_classes, bsz)
        h = _leaky_forward(self.fc1.forward(Xin, bsz), self.alpha)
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
        cls_logits = None
        X0 = None
        h_img = None
        if self.fc_cls is not None:
            X0 = _concat_rows(X, self.image_dim,
                              [0.0] * (bsz * self.num_classes),
                              self.num_classes, bsz)
            h_img = _leaky_forward(self.fc1.forward(X0, bsz), self.alpha)
            self.fc1.input = Xin  # restore: BCE backward reads this
            cls_logits = self.fc_cls.forward(h_img, bsz)
        self._cache = (Xin, h, F, probs, cls_logits, X0, h_img)
        return probs

    def logits(self):
        """Pre-sigmoid logits of the last forwarded batch (for tests)."""
        _Xin, _h, _F, probs, _c, _x0, _hi = self._cache
        return [math.log(p / (1.0 - p)) if 0.0 < p < 1.0 else 0.0
                for p in probs]

    def class_logits(self):
        """Classifier-head logits of the last forwarded batch (None
        when acgan=False). Call immediately after forward(), before
        any other forward() overwrites the cache."""
        return self._cache[4]

    def backward_cls(self, dlogits, bsz, need_dx=True, accumulate=True):
        """Push a gradient w.r.t. the classifier logits back through
        the label-blind hidden layer (and fc1) into the images.

        ``dlogits`` is dL/d(logits), flat (bsz x num_classes),
        already scaled by 1/batch_size by the caller. The gradient
        ADDS to the BCE path's gradient at fc1 (both call
        fc1.backward with accumulate=True in the D step); in the G
        step both paths run with accumulate=False and the caller
        adds the two dX vectors. Returns dL/dXin flat
        (bsz x in_dim) or None. While this runs, fc1's cached input
        is swapped to the zero-label X0 (the input the classifier
        actually saw) and restored afterwards, so the classifier
        gradient w.r.t. fc1's weights is exact.
        """
        if self.fc_cls is None:
            raise ValueError("backward_cls: acgan=False, no head")
        _Xin, _h, _F, _p, _c, X0, h_img = self._cache
        dH = self.fc_cls.backward(dlogits, bsz, need_dx=True,
                                  accumulate=accumulate)
        dz1 = _leaky_backward(dH, h_img, self.alpha)
        saved_input = self.fc1.input
        self.fc1.input = X0
        try:
            return self.fc1.backward(dz1, bsz, need_dx=need_dx,
                                     accumulate=accumulate)
        finally:
            self.fc1.input = saved_input

    def backward_from_logits(self, dz, bsz, need_dx=True, accumulate=True):
        """dz flat (bsz x 1): dL/dz of the output neuron (sigmoid +
        BCE folds to (p - y), already scaled by 1/batch_size by the
        caller). Returns dL/dXin flat (bsz x in_dim) or None -- the
        first image_dim entries per row are dL/d(image), the last
        num_classes are dL/d(one-hot label) and are discarded by
        callers (labels are constants).
        """
        _Xin, h, _F, _p, _c, _x0, _hi = self._cache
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
        dz1 = _leaky_backward(dH, h, self.alpha)
        return self.fc1.backward(dz1, bsz, need_dx=need_dx,
                                 accumulate=accumulate)

    def zero_grad(self):
        for layer in self.trainable_layers:
            layer.zero_grad()
        if self.md is not None:
            self.md.zero_grad()
        if self.fc_cls is not None:
            self.fc_cls.zero_grad()

    def adam_pairs(self):
        pairs = []
        for layer in self.trainable_layers:
            pairs.extend(layer.adam_pairs())
        if self.md is not None:
            pairs.extend(self.md.adam_pairs())
        if self.fc_cls is not None:
            pairs.extend(self.fc_cls.adam_pairs())
        return pairs

    def adam_pairs_bce(self):
        """(weights, grads) for the real/fake path only (fc1, fc2,
        minibatch T) -- the classifier head has its own optimiser
        (see GANv3), because it must learn much faster than the BCE
        path (lr_cls defaults to 1e-3, i.e. ~10x the lr_d=1e-4 of
        the v2 winning balance and 5x the constructor-default
        lr_d=2e-4): at lr_d=1e-4 it would need on the order of
        ~500 steps to move its weights by one init-std, while a
        small experiment may only have on the order of ~117 D
        steps. Those step counts are rough order-of-magnitude
        estimates -- the experiment size behind ~117 was not
        recorded with the claim and neither figure was re-measured
        in the 2026-12-21 docstring audit."""
        pairs = []
        for layer in self.trainable_layers:
            pairs.extend(layer.adam_pairs())
        if self.md is not None:
            pairs.extend(self.md.adam_pairs())
        return pairs

    def adam_pairs_cls(self):
        """(weights, grads) for the classifier head only."""
        if self.fc_cls is None:
            return []
        return self.fc_cls.adam_pairs()

    def mark_dirty(self):
        for layer in self.trainable_layers:
            layer.mark_dirty()
        if self.fc_cls is not None:
            self.fc_cls.mark_dirty()

    def num_parameters(self):
        total = sum(layer.num_parameters()
                    for layer in self.trainable_layers)
        if self.md is not None:
            total += len(self.md.W)
        if self.fc_cls is not None:
            total += self.fc_cls.num_parameters()
        return total


# ---------------------------------------------------------------------------
# The conditional GAN v3
# ---------------------------------------------------------------------------

class GANv3:
    """Conditional GAN (Mirza & Osindero, 2014) on MNIST.

    The defaults do NOT reproduce the v2 winning balance (g_steps=3,
    label_smoothing=0.1, lr_g=3e-4, lr_d=1e-4). The actual defaults
    are lr_g=lr_d=2e-4 (lr=2e-4, lr_g/lr_d=None) here and g_steps=1,
    label_smoothing=0.0 in ``train()``, with md_mode="none" and
    acgan=False. To use that winning balance, pass it explicitly:
    ``GANv3(lr_g=3e-4, lr_d=1e-4)`` and
    ``train(..., g_steps=3, label_smoothing=0.1)``.
    With ``acgan=True`` the discriminator also carries an auxiliary
    10-way classifier head (Odena et al., 2017): D is trained to
    classify real images (supervised cross-entropy, weight
    ``cls_lambda``) and G is trained to make the classifier read
    its fakes as the requested digit. This is the fix for the plain
    conditional GAN's failure: without the head D never learns to
    use its label input at all (D(real, true) == D(real, wrong)),
    so G gets no label signal.
    """

    def __init__(self, latent_dim=100, num_classes=10, hidden_dim=256,
                 image_dim=784, seed=42, lr=2e-4, alpha=0.2,
                 lr_g=None, lr_d=None, md_mode="none", md_kernels=8,
                 md_dim=5, label_scale=1.0, acgan=False, cls_lambda=1.0,
                 lr_cls=1e-3, hidden_dims_g=(256,)):
        self.latent_dim = latent_dim
        self.num_classes = num_classes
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
        self.label_scale = label_scale
        self.acgan = acgan
        self.cls_lambda = cls_lambda
        self.lr_cls = lr_cls
        self.hidden_dims_g = tuple(hidden_dims_g)
        self.generator = Generator3(latent_dim, num_classes,
                                    hidden_dims=self.hidden_dims_g,
                                    image_dim=image_dim, seed=seed,
                                    alpha=alpha)
        self.discriminator = Discriminator3(image_dim, num_classes,
                                            hidden_dim, seed=seed + 1,
                                            alpha=alpha, md_mode=md_mode,
                                            md_kernels=md_kernels,
                                            md_dim=md_dim, acgan=acgan)
        self.opt_g = BatchedAdam(lr=self.lr_g)
        self.opt_d = BatchedAdam(lr=self.lr_d)
        # The classifier head learns on its own optimiser (see
        # Discriminator3.adam_pairs_bce): lr_cls=1e-3 by default,
        # ~10x the winning-balance lr_d=1e-4 (5x the default
        # lr_d=2e-4), or it never leaves chance in a short run.
        self.opt_cls = BatchedAdam(lr=self.lr_cls)
        self.rng = random.Random(seed + 1000)
        self.d_losses = []
        self.g_losses = []
        self.cls_losses = []  # per-epoch mean classifier CE (0 if off)
        self.cls_losses_g = []  # per-epoch mean classifier CE on fakes

    # -- sampling / inference ----------------------------------------------
    def sample_noise(self, n=1):
        """n noise vectors, flat list (n x latent_dim)."""
        return [self.rng.gauss(0.0, 1.0)
                for _ in range(n * self.latent_dim)]

    def sample_labels(self, n):
        """n labels, balanced: every batch cycles 0..9 (shuffled), so
        no class is starved and G cannot ignore a digit."""
        labels = [i % self.num_classes for i in range(n)]
        self.rng.shuffle(labels)
        return labels

    def generate(self, z, y):
        """One noise vector + one label -> one image (784 in [-1, 1])."""
        Y = _one_hot_flat([y], self.num_classes, self.label_scale)
        return self.generator.forward(list(z), Y, 1)

    def generate_batch(self, Z, labels, bsz):
        """Flat noise (bsz x latent) + labels -> flat images."""
        Y = _one_hot_flat(labels, self.num_classes, self.label_scale)
        return self.generator.forward(list(Z), Y, bsz)

    def discriminate(self, x, y):
        """One image + one label -> P(real image of that digit)."""
        Y = _one_hot_flat([y], self.num_classes, self.label_scale)
        return self.discriminator.forward(list(x), Y, 1)[0]

    def discriminate_batch(self, X, labels, bsz):
        """Flat images (bsz x image) + labels -> flat probs."""
        Y = _one_hot_flat(labels, self.num_classes, self.label_scale)
        return self.discriminator.forward(list(X), Y, bsz)

    def num_parameters(self):
        return (self.generator.num_parameters()
                + self.discriminator.num_parameters())

    def summary(self):
        g = self.generator.num_parameters()
        d = self.discriminator.num_parameters()
        lines = [
            "GAN v3 (conditional, Mirza & Osindero 2014)  "
            f"latent={self.latent_dim}+{self.num_classes} "
            f"hidden={self.hidden_dim} image={self.image_dim}  "
            f"lr_g={self.lr_g} lr_d={self.lr_d} seed={self.seed}  "
            f"matmul={matmul_backend()}",
            f"  Generator:     {self.latent_dim}+{self.num_classes} "
            f"-> {' x '.join(str(d) for d in self.hidden_dims_g)} "
            f"(LeakyReLU) -> {self.image_dim} "
            f"(tanh)   {g:,} params",
            f"  Discriminator: {self.image_dim}+{self.num_classes} "
            f"-> {self.hidden_dim} (LeakyReLU) -> "
            f"[{self.discriminator.feat_dim} features] -> 1 "
            f"(sigmoid)     {d:,} params",
            f"  md_mode={self.md_mode} "
            f"(kernels={self.md_kernels} dim={self.md_dim})  "
            f"label_scale={self.label_scale}",
            f"  AC-GAN head: {'on (cls_lambda=' + str(self.cls_lambda) + ', lr_cls=' + str(self.lr_cls) + ')' if self.acgan else 'off'}",
            f"  Total trainable parameters: {g + d:,}",
        ]
        return "\n".join(lines)

    def classify(self, x):
        """One image -> classifier-head probabilities (10 floats).

        Raises ValueError when acgan=False (no head). The classifier
        is label-blind by construction (it reads the zero-label
        hidden pass), so the dummy label fed to the BCE path here
        cannot affect the result.
        """
        if not self.acgan:
            raise ValueError("classify: acgan=False, no classifier head")
        Y = [0.0] * self.num_classes
        self.discriminator.forward(list(x), Y, 1)
        logits = self.discriminator.class_logits()
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        return [e / s for e in exps]

    # -- weights persistence (NEW format gan-weights-v3) --------------------
    def save_weights(self, path):
        """Save G+D weights as JSON (format "gan-weights-v3").

        Same layout as the gan-weights-v1 format, plus "num_classes"
        and "md_mode" -- and, crucially, different layer shapes
        (generator fc1 256x110, discriminator fc1 256x794), so v1/v2
        readers must not load these files: the format tag is v3 and
        load_weights() rejects anything else.
        """
        data = {
            "format": "gan-weights-v3",
            "latent_dim": self.latent_dim,
            "num_classes": self.num_classes,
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
            "label_scale": self.label_scale,
            "acgan": self.acgan,
            "cls_lambda": self.cls_lambda,
            "lr_cls": self.lr_cls,
            "hidden_dims_g": list(self.hidden_dims_g),
            "generator": {
                f"fc{i + 1}": {
                    "W": [layer.W[j * layer.in_size:
                                  (j + 1) * layer.in_size]
                          for j in range(layer.out_size)],
                    "b": list(layer.b),
                }
                for i, layer in enumerate(self.generator.fcs)
            },
            "discriminator": {
                "fc1": {"W": [self.discriminator.fc1.W[i * self.discriminator.in_dim:
                                                       (i + 1) * self.discriminator.in_dim]
                              for i in range(self.hidden_dim)],
                        "b": list(self.discriminator.fc1.b)},
                "fc2": {"W": [self.discriminator.fc2.W],
                        "b": list(self.discriminator.fc2.b)},
            },
        }
        if self.discriminator.md is not None:
            data["minibatch_T"] = list(self.discriminator.md.W)
        if self.discriminator.fc_cls is not None:
            layer = self.discriminator.fc_cls
            data["classifier"] = {
                "W": [layer.W[i * self.hidden_dim:
                              (i + 1) * self.hidden_dim]
                      for i in range(self.num_classes)],
                "b": list(layer.b),
            }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    @classmethod
    def load_weights(cls, path):
        """Rebuild a GANv3 from a ``save_weights()`` JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != "gan-weights-v3":
            raise ValueError(f"{path}: unknown weights format "
                             f"{data.get('format')!r} (want "
                             f"'gan-weights-v3')")
        gan = cls(latent_dim=data["latent_dim"],
                  num_classes=data.get("num_classes", 10),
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
                  label_scale=data.get("label_scale", 1.0),
                  acgan=data.get("acgan", False),
                  cls_lambda=data.get("cls_lambda", 1.0),
                  lr_cls=data.get("lr_cls", 1e-3),
                  hidden_dims_g=tuple(data.get("hidden_dims_g", [256])))
        gen_layers = tuple(
            (f"fc{i + 1}", layer, layer.in_size, layer.out_size)
            for i, layer in enumerate(gan.generator.fcs))
        for net_key, net, layers in (
                ("generator", gan.generator, gen_layers),
                ("discriminator", gan.discriminator,
                 (("fc1", gan.discriminator.fc1,
                   gan.discriminator.in_dim, gan.discriminator.hidden_dim),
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
        if gan.discriminator.fc_cls is not None:
            saved_cls = data.get("classifier")
            if saved_cls is None:
                raise ValueError(f"{path}: classifier head missing "
                                 f"for acgan=True")
            W = [w for row in saved_cls["W"] for w in row]
            b = list(saved_cls["b"])
            layer = gan.discriminator.fc_cls
            if (len(W) != layer.out_size * layer.in_size
                    or len(b) != layer.out_size):
                raise ValueError(f"{path}: classifier shape mismatch")
            layer.W = W
            layer.b = b
            layer.mark_dirty()
        return gan

    # -- one training step per network (batched, conditional) ---------------
    def _bce(self, probs, y):
        """Mean BCE over a flat probs list against scalar target y."""
        eps = 1e-15
        total = 0.0
        for p in probs:
            p = min(max(p, eps), 1.0 - eps)
            total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
        return total / len(probs)

    @staticmethod
    def _softmax(logits, bsz, num_classes):
        """Flat (bsz x classes) logits -> flat softmax probabilities."""
        out = [0.0] * (bsz * num_classes)
        for r in range(bsz):
            row = logits[r * num_classes:(r + 1) * num_classes]
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            s = sum(exps)
            out[r * num_classes:(r + 1) * num_classes] = \
                [e / s for e in exps]
        return out

    def _ce(self, logits, labels, bsz):
        """Mean cross-entropy of the classifier logits vs labels."""
        probs = self._softmax(logits, bsz, self.num_classes)
        total = 0.0
        for r, lab in enumerate(labels):
            total += -math.log(max(probs[r * self.num_classes + lab],
                                   1e-15))
        return total / bsz

    def _ce_grad(self, logits, labels, bsz):
        """d(mean CE)/d(logits), flat (bsz x classes): (softmax -
        onehot) / bsz. Already scaled for the mean loss; the caller
        multiplies by cls_lambda for the weighted loss."""
        probs = self._softmax(logits, bsz, self.num_classes)
        grad = list(probs)
        for r, lab in enumerate(labels):
            grad[r * self.num_classes + lab] -= 1.0
        return [g / bsz for g in grad]

    def _train_discriminator_batch(self, real, y_real, fake, y_fake, bsz,
                                   real_target=1.0, lr=None):
        """One D step: real (x, true label) -> real_target, fake
        (G(z, y), y) -> 0. With acgan=True the D step ALSO trains
        the classifier head on the real images (supervised CE,
        weight cls_lambda) -- the classifier backward runs BEFORE
        the fake forward, while the cache still holds the real
        batch. Returns (mean BCE, mean classifier CE on reals)."""
        self.discriminator.zero_grad()
        Y_real = _one_hot_flat(y_real, self.num_classes, self.label_scale)
        p_real = self.discriminator.forward(real, Y_real, bsz)
        loss_real = self._bce(p_real, real_target)
        dz = [(p - real_target) / (2.0 * bsz) for p in p_real]
        self.discriminator.backward_from_logits(dz, bsz, need_dx=False)
        cls_loss = 0.0
        if self.acgan:
            cls_logits = self.discriminator.class_logits()
            cls_loss = self._ce(cls_logits, y_real, bsz)
            dlogits = [self.cls_lambda * g for g in
                       self._ce_grad(cls_logits, y_real, bsz)]
            self.discriminator.backward_cls(dlogits, bsz, need_dx=False)
        Y_fake = _one_hot_flat(y_fake, self.num_classes, self.label_scale)
        p_fake = self.discriminator.forward(fake, Y_fake, bsz)
        loss_fake = self._bce(p_fake, 0.0)
        dz = [p / (2.0 * bsz) for p in p_fake]
        self.discriminator.backward_from_logits(dz, bsz, need_dx=False)
        self.opt_d.step(self.discriminator.adam_pairs_bce(), lr=lr)
        if self.acgan:
            self.opt_cls.step(self.discriminator.adam_pairs_cls())
        self.discriminator.mark_dirty()
        return 0.5 * (loss_real + loss_fake), cls_loss

    def _train_generator_batch(self, bsz, lr=None):
        """One G step: fresh (z, y) pairs, trained to fool D on the
        SAME label (target 1) and -- with acgan=True -- to make D's
        classifier read the fakes as the requested digit (CE weight
        cls_lambda). Both gradients flow back through D into G's
        output; only the image part of D's input gradient is used
        (the label part is a constant). D's gradients from this pass
        are discarded. Returns (mean BCE loss, mean classifier CE
        on fakes)."""
        self.generator.zero_grad()
        self.discriminator.zero_grad()  # throw away D grads from this pass
        z = self.sample_noise(bsz)
        labels = self.sample_labels(bsz)
        Y = _one_hot_flat(labels, self.num_classes, self.label_scale)
        fake = self.generator.forward(z, Y, bsz)
        p = self.discriminator.forward(fake, Y, bsz)
        loss = self._bce(p, 1.0)
        dz = [(v - 1.0) / bsz for v in p]
        grad_xin = self.discriminator.backward_from_logits(
            dz, bsz, need_dx=True, accumulate=False)
        cls_loss = 0.0
        if self.acgan:
            cls_logits = self.discriminator.class_logits()
            cls_loss = self._ce(cls_logits, labels, bsz)
            dlogits = [self.cls_lambda * g for g in
                       self._ce_grad(cls_logits, labels, bsz)]
            grad_xin_cls = self.discriminator.backward_cls(
                dlogits, bsz, need_dx=True, accumulate=False)
            grad_xin = [a + b for a, b in zip(grad_xin, grad_xin_cls)]
        # Slice the image part (first image_dim of each 794-wide row).
        im = self.image_dim
        inw = self.discriminator.in_dim
        grad_x = [v for r in range(bsz)
                  for v in grad_xin[r * inw:r * inw + im]]
        self.generator.backward(grad_x, bsz)
        self.discriminator.zero_grad()  # discard D grads from this pass
        self.opt_g.step(self.generator.adam_pairs(), lr=lr)
        self.generator.mark_dirty()
        return loss, cls_loss

    # -- full training -------------------------------------------------------
    def train(self, X, y, epochs=3, batch_size=32, verbose=True,
              g_steps=1, d_steps=1, label_smoothing=0.0,
              lr_g=None, lr_d=None, scaled=True):
        """Train on X (list of images) with labels y (list of ints).

        ``scaled=True``: X holds floats already in [-1, 1] (v1 style).
        ``scaled=False``: X holds raw uint8 ints (0-255, or bytes
        rows); each batch is scaled to [-1, 1] on the fly, so a full
        60,000-image run does not keep 60,000 pre-scaled float lists
        in memory. Otherwise the semantics match gan_v2.GANv2.train
        exactly (shuffle per epoch with self.rng, d_steps D steps
        then g_steps G steps per batch, label smoothing on the D step
        only, balanced fake labels per batch).
        """
        n = len(X)
        if n == 0:
            raise ValueError("train: empty dataset")
        if len(y) != n:
            raise ValueError(f"train: len(y)={len(y)} != len(X)={n}")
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
            cls_sum = 0.0
            cls_g_sum = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                bsz = len(batch_idx)
                y_real = [y[i] for i in batch_idx]
                if scaled:
                    real = [v for i in batch_idx for v in X[i]]
                else:
                    real = [2.0 * (p / 255.0) - 1.0
                            for i in batch_idx for p in X[i]]
                d_loss_sum = 0.0
                cls_loss_sum = 0.0
                for _ in range(d_steps):
                    z = self.sample_noise(bsz)
                    y_fake = self.sample_labels(bsz)
                    Y_fake = _one_hot_flat(y_fake, self.num_classes, self.label_scale)
                    fake = self.generator.forward(z, Y_fake, bsz)
                    d_loss, cls_loss = self._train_discriminator_batch(
                        real, y_real, fake, y_fake, bsz,
                        real_target=real_target, lr=eff_lr_d)
                    d_loss_sum += d_loss
                    cls_loss_sum += cls_loss
                g_loss_sum = 0.0
                cls_g_loss_sum = 0.0
                for _ in range(g_steps):
                    g_loss, cls_g_loss = self._train_generator_batch(
                        bsz, lr=eff_lr_g)
                    g_loss_sum += g_loss
                    cls_g_loss_sum += cls_g_loss
                d_sum += d_loss_sum / d_steps
                g_sum += g_loss_sum / g_steps
                cls_sum += cls_loss_sum / d_steps
                cls_g_sum += cls_g_loss_sum / g_steps
                batches += 1
            d_epoch = d_sum / batches
            g_epoch = g_sum / batches
            cls_epoch = cls_sum / batches
            cls_g_epoch = cls_g_sum / batches
            self.d_losses.append(d_epoch)
            self.g_losses.append(g_epoch)
            self.cls_losses.append(cls_epoch)
            self.cls_losses_g.append(cls_g_epoch)
            if verbose:
                extra = (f"  CLS loss {cls_epoch:.4f} "
                         f"(G side {cls_g_epoch:.4f})"
                         if self.acgan else "")
                print(f"  epoch {epoch}/{epochs}  "
                      f"D loss {d_epoch:.4f}  G loss {g_epoch:.4f}"
                      f"{extra}")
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
