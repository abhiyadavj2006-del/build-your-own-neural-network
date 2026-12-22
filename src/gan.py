"""
gan.py -- a vanilla GAN on MNIST, built ENTIRELY from scratch.

No numpy, no torch, no sklearn. Only the Python standard library.
Builds on src/neuralnet.py (Dense layers, sigmoid/tanh, BCE loss).
The one piece neuralnet.py does not have -- LeakyReLU -- is
implemented LOCALLY in this file, along with two speed variants
that keep the exact same maths: FastDense (faster inner loops
than Dense) and FastAdam (the same Adam update rule as
optimizers.Adam, with flat list-comprehension updates instead of
its recursive per-element walk, which costs seconds per step on
a 256x784 layer -- an approximate timing from the development
machine, with no machine/date recorded; machine-dependent).
Pure-Python GAN training is heavy -- roughly 2.7M multiply-adds
per sample as an order-of-magnitude estimate, not a measured
count: one G+D forward pass alone is 226,304 + 200,960 =
427,264 MACs, and a default training sample (one D step on real
+ fake plus one G step, forward and backward) is on the order
of a few million MACs plus element-wise Adam/averaging work;
the exact total depends on g_steps/d_steps and layer sizes --
so these keep a short run inside a few minutes on a shared
machine (likewise approximate and machine-dependent).

The model (Goodfellow et al., 2014)
-----------------------------------
* Generator:     noise z (100) -> 256 (LeakyReLU) -> 784 (tanh)
                 The tanh output lives in [-1, 1], so real MNIST images
                 are scaled to [-1, 1] before training.
* Discriminator: image (784) -> 256 (LeakyReLU) -> 1 (sigmoid)
                 Outputs P(image is real).

The game
--------
* D is trained to say 1 for real images and 0 for generated ones
  (binary cross-entropy, both halves).
* G is trained to make D say 1 for its generated images
  (binary cross-entropy against target 1).

Gradients flow from D's output back through D into G's output and
then through G -- the standard trick, done here by hand: for the
sigmoid + BCE pair dL/dz is simply (p - y), so the discriminator's
backward pass starts from that value and skips the final sigmoid
layer (its derivative is already folded into the loss gradient).

Training alternates one D step and one G step per mini-batch, with
a separate Adam optimiser (lr 2e-4, the GAN literature default)
for each network. ``GAN.train()`` also exposes balance knobs --
``g_steps`` / ``d_steps`` (how many steps of one network per step of
the other), ``label_smoothing`` (real-image target 1 - smoothing in
the D step only) and per-network learning rates (``lr_g`` / ``lr_d``,
either on the constructor or per ``train()`` call) -- all defaulting
to exactly the behaviour above, so existing code is unaffected.
``GAN.save_weights()`` / ``GAN.load_weights()`` persist the trained
networks (architecture + every FastDense W/b) as JSON; see
``save_weights`` for the format.

Example
-------
    from gan import GAN
    gan = GAN()                              # 100 -> 256 -> 784 / 784 -> 256 -> 1
    gan.train(X_scaled_to_minus1_1, epochs=3, batch_size=32)
    print(gan.d_losses, gan.g_losses)        # per-epoch average losses
    img = gan.generate(gan.sample_noise(1)[0])
"""

import json
import math
import random
from operator import mul

try:
    from .neuralnet import Dense, Activation, binary_cross_entropy
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from neuralnet import Dense, Activation, binary_cross_entropy

__all__ = [
    "LeakyReLU",
    "FastDense",
    "FastAdam",
    "Generator",
    "Discriminator",
    "GAN",
]


# ---------------------------------------------------------------------------
# FastDense -- a Dense layer with the same maths and the same weight
# storage (.W / .b / .grad_w / .grad_b, so optimizers.Adam works on it
# unchanged), but faster inner loops: C-level map(mul) for the forward
# pass and row-wise list comprehensions for the backward pass, instead
# of the generator expressions / nested index loops in Dense.
# Pure-Python GAN training is heavy (roughly 2.7M multiply-adds per
# sample as an order-of-magnitude estimate including forward and
# backward passes -- see the module docstring for the basis; it is
# not a measured count); this roughly halves the wall-clock cost
# (approximate, development-machine timing with no machine/date
# recorded; machine-dependent) with identical gradients and
# identical updates.
# ---------------------------------------------------------------------------

class FastDense(Dense):
    """Dense layer, same maths as neuralnet.Dense, faster inner loops."""

    def forward(self, x):
        if len(x) != self.in_size:
            raise ValueError(
                f"FastDense: expected {self.in_size} inputs, "
                f"got {len(x)}")
        self.input = list(x)
        return [sum(map(mul, row, x)) + b
                for row, b in zip(self.W, self.b)]

    def backward(self, grad_z, need_dx=True):
        """Accumulate gradients; return dL/dx for the previous layer.

        grad_w += outer(grad_z, input); grad_b += grad_z;
        dL/dx = W^T . grad_z, accumulated row by row so no explicit
        transpose is needed. With need_dx=False the dL/dx pass is
        skipped (about half the cost) -- valid when the caller only
        needs the weight gradients, e.g. the discriminator's own step
        or the generator's first layer, whose dL/dz nobody consumes.
        """
        inp = self.input
        dx = [0.0] * self.in_size if need_dx else None
        for i in range(self.out_size):
            g = grad_z[i]
            if g == 0.0:
                continue
            gw_row = self.grad_w[i]
            self.grad_w[i] = [w + g * v for w, v in zip(gw_row, inp)]
            self.grad_b[i] += g
            if need_dx:
                w_row = self.W[i]
                dx = [d + g * w for d, w in zip(dx, w_row)]
        return dx


# ---------------------------------------------------------------------------
# FastAdam -- Adam (Kingma & Ba, 2014), same maths as optimizers.Adam
# (bias-corrected first/second moments, lr * m_hat / (sqrt(v_hat) + eps))
# but with flat list-comprehension updates instead of the recursive
# _map2 + lambda-per-element walk in optimizers.py, which costs
# several seconds per step on a 256x784 layer (approximate
# development-machine timing; no machine/date recorded, and not
# re-measured in the 2026-12-21 docstring audit). Same formula, same
# trajectory for the same gradients -- only the loop is faster.
# ---------------------------------------------------------------------------

class FastAdam:
    """Adam with the same update rule as optimizers.Adam, faster loops."""

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0                       # number of steps taken
        self._state = {}                 # id(layer) -> (m_w, v_w, m_b, v_b)

    def _state_for(self, layer):
        key = id(layer)
        state = self._state.get(key)
        if state is None:
            state = ([[0.0] * layer.in_size
                      for _ in range(layer.out_size)],
                     [[0.0] * layer.in_size
                      for _ in range(layer.out_size)],
                     [0.0] * layer.out_size,
                     [0.0] * layer.out_size)
            self._state[key] = state
        return state

    def step(self, layers, lr=None):
        """Apply one Adam update to every trainable layer in ``layers``."""
        lr = self.lr if lr is None else lr
        self.t += 1
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** self.t   # bias-correction denominators
        bc2 = 1.0 - b2 ** self.t
        c1 = 1.0 - b1
        c2 = 1.0 - b2
        sqrt = math.sqrt
        for layer in layers:
            m_w, v_w, m_b, v_b = self._state_for(layer)
            gw, gb = layer.grad_w, layer.grad_b
            new_m_w, new_v_w, new_W = [], [], []
            for mrow, vrow, grow, wrow in zip(m_w, v_w, gw, layer.W):
                mrow2 = [b1 * m + c1 * g for m, g in zip(mrow, grow)]
                vrow2 = [b2 * v + c2 * g * g for v, g in zip(vrow, grow)]
                wrow2 = [w - lr * (m / bc1) / (sqrt(v / bc2) + eps)
                         for w, m, v in zip(wrow, mrow2, vrow2)]
                new_m_w.append(mrow2)
                new_v_w.append(vrow2)
                new_W.append(wrow2)
            layer.W = new_W
            m_b2 = [b1 * m + c1 * g for m, g in zip(m_b, gb)]
            v_b2 = [b2 * v + c2 * g * g for v, g in zip(v_b, gb)]
            layer.b = [b - lr * (m / bc1) / (sqrt(v / bc2) + eps)
                       for b, m, v in zip(layer.b, m_b2, v_b2)]
            self._state[id(layer)] = (new_m_w, new_v_w, m_b2, v_b2)

    def reset(self):
        """Forget all moment estimates and restart the step counter."""
        self.t = 0
        self._state.clear()


# ---------------------------------------------------------------------------
# LeakyReLU -- implemented locally (neuralnet.py has no leaky variant)
# ---------------------------------------------------------------------------

class LeakyReLU:
    """f(x) = x if x > 0 else alpha * x. The small slope for x < 0 keeps
    gradients flowing through "dead" units, which matters for GANs:
    a plain ReLU discriminator can silence the generator's gradient
    entirely. Derivative: 1 if the unit fired, else alpha.
    """

    def __init__(self, alpha=0.2):
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        self.alpha = alpha
        self.output = None

    def forward(self, z):
        a = self.alpha
        self.output = [v if v > 0.0 else a * v for v in z]
        return list(self.output)

    def backward(self, grad_a):
        """dL/dz = dL/da * f'(z); the output is > 0 exactly when z > 0."""
        a = self.alpha
        return [g if o > 0.0 else a * g
                for g, o in zip(grad_a, self.output)]


# ---------------------------------------------------------------------------
# Generator:  z (latent_dim) -> hidden_dim (LeakyReLU) -> image_dim (tanh)
# ---------------------------------------------------------------------------

class Generator:
    """Turns a noise vector into a 28x28 (= 784) image in [-1, 1]."""

    def __init__(self, latent_dim=100, hidden_dim=256, image_dim=784,
                 seed=42, alpha=0.2):
        rng = random.Random(seed)
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.image_dim = image_dim
        self.fc1 = FastDense(latent_dim, hidden_dim, rng, init="he")
        self.act1 = LeakyReLU(alpha)
        self.fc2 = FastDense(hidden_dim, image_dim, rng, init="xavier")
        self.act2 = Activation("tanh")
        self.layers = [self.fc1, self.act1, self.fc2, self.act2]
        self.trainable_layers = [self.fc1, self.fc2]

    def forward(self, z):
        out = list(z)
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad_out):
        """Push dL/d(image) back through every layer; return dL/dz.

        The dL/dz out of the first layer is never consumed by the
        caller, so that layer's dx pass is skipped (need_dx=False).
        """
        grad = list(grad_out)
        for layer in reversed(self.layers):
            if layer is self.fc1:
                grad = layer.backward(grad, need_dx=False)
            else:
                grad = layer.backward(grad)
        return grad

    def zero_grad(self):
        for layer in self.trainable_layers:
            layer.zero_grad()

    def num_parameters(self):
        return sum(layer.in_size * layer.out_size + layer.out_size
                   for layer in self.trainable_layers)


# ---------------------------------------------------------------------------
# Discriminator:  image (784) -> hidden_dim (LeakyReLU) -> 1 (sigmoid)
# ---------------------------------------------------------------------------

class Discriminator:
    """Scores an image: output near 1 = "looks real", near 0 = "fake"."""

    def __init__(self, image_dim=784, hidden_dim=256, seed=43, alpha=0.2):
        rng = random.Random(seed)
        self.image_dim = image_dim
        self.hidden_dim = hidden_dim
        self.fc1 = FastDense(image_dim, hidden_dim, rng, init="he")
        self.act1 = LeakyReLU(alpha)
        self.fc2 = FastDense(hidden_dim, 1, rng, init="xavier")
        self.act2 = Activation("sigmoid")
        self.layers = [self.fc1, self.act1, self.fc2, self.act2]
        self.trainable_layers = [self.fc1, self.fc2]

    def forward(self, x):
        out = list(x)
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward_from_logits(self, grad_z, need_dx=True):
        """Push a gradient back from the final Dense layer's pre-activation.

        ``grad_z`` is dL/dz for the output neuron -- for sigmoid + BCE
        that is simply (p - y), so the final sigmoid layer is skipped:
        its derivative is already folded into the loss gradient.
        Returns dL/dx (the gradient w.r.t. the input image), which is
        what the generator trains on -- unless need_dx=False, in which
        case the first layer's dx pass is skipped and None is returned
        (the discriminator's own step never uses dL/dx).
        """
        grad = self.fc2.backward(list(grad_z))
        grad = self.act1.backward(grad)
        grad = self.fc1.backward(grad, need_dx=need_dx)
        return grad

    def zero_grad(self):
        for layer in self.trainable_layers:
            layer.zero_grad()

    def num_parameters(self):
        return sum(layer.in_size * layer.out_size + layer.out_size
                   for layer in self.trainable_layers)


# ---------------------------------------------------------------------------
# The GAN: alternating D / G training with two Adam optimisers
# ---------------------------------------------------------------------------

class GAN:
    """Vanilla GAN (Goodfellow et al., 2014) on 28x28 images.

    Generator:     latent_dim -> hidden_dim (LeakyReLU) -> image_dim (tanh)
    Discriminator: image_dim -> hidden_dim (LeakyReLU) -> 1 (sigmoid)
    Both networks use Adam with lr 2e-4 (the GAN literature default),
    unless separate per-network rates are given via ``lr_g`` / ``lr_d``
    (each falls back to ``lr`` when not given).
    """

    def __init__(self, latent_dim=100, hidden_dim=256, image_dim=784,
                 seed=42, lr=2e-4, alpha=0.2, lr_g=None, lr_d=None):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.image_dim = image_dim
        self.seed = seed
        self.lr = lr
        self.alpha = alpha
        self.lr_g = lr if lr_g is None else lr_g
        self.lr_d = lr if lr_d is None else lr_d
        self.generator = Generator(latent_dim, hidden_dim, image_dim,
                                   seed=seed, alpha=alpha)
        self.discriminator = Discriminator(image_dim, hidden_dim,
                                           seed=seed + 1, alpha=alpha)
        self.opt_g = FastAdam(lr=self.lr_g)
        self.opt_d = FastAdam(lr=self.lr_d)
        self.rng = random.Random(seed + 1000)
        self.d_losses = []   # per-epoch average discriminator loss
        self.g_losses = []   # per-epoch average generator loss

    # -- sampling / inference ----------------------------------------------
    def sample_noise(self, n=1):
        """n noise vectors, each latent_dim standard-normal values."""
        return [[self.rng.gauss(0.0, 1.0) for _ in range(self.latent_dim)]
                for _ in range(n)]

    def generate(self, z):
        """One noise vector -> one generated image (784 values in [-1, 1])."""
        return self.generator.forward(z)

    def discriminate(self, x):
        """One image -> P(real), a float in [0, 1]."""
        return self.discriminator.forward(x)[0]

    def num_parameters(self):
        return (self.generator.num_parameters()
                + self.discriminator.num_parameters())

    def summary(self):
        g = self.generator.num_parameters()
        d = self.discriminator.num_parameters()
        if self.lr_g == self.lr_d == self.lr:
            lr_part = f"lr={self.lr}"
        else:
            lr_part = f"lr_g={self.lr_g} lr_d={self.lr_d}"
        lines = [
            "GAN (vanilla, Goodfellow 2014)  "
            f"latent={self.latent_dim} hidden={self.hidden_dim} "
            f"image={self.image_dim}  {lr_part}  seed={self.seed}",
            f"  Generator:     {self.latent_dim} -> {self.hidden_dim} "
            f"(LeakyReLU) -> {self.image_dim} (tanh)   {g:,} params",
            f"  Discriminator: {self.image_dim} -> {self.hidden_dim} "
            f"(LeakyReLU) -> 1 (sigmoid)     {d:,} params",
            f"  Total trainable parameters: {g + d:,}",
        ]
        return "\n".join(lines)

    # -- weights persistence (JSON) -----------------------------------------
    def save_weights(self, path):
        """Save the trained G+D weights to ``path`` as JSON.

        Format (``"format": "gan-weights-v1"``)::

            {
              "format": "gan-weights-v1",
              "latent_dim": 100, "hidden_dim": 256, "image_dim": 784,
              "seed": 42, "alpha": 0.2,
              "lr": 2e-4, "lr_g": 2e-4, "lr_d": 2e-4,
              "generator":     {"fc1": {"W": [[...]], "b": [...]},
                                "fc2": {"W": [[...]], "b": [...]}},
              "discriminator": {"fc1": {"W": [[...]], "b": [...]},
                                "fc2": {"W": [[...]], "b": [...]}},
            }

        Only the architecture, run config and the four FastDense layers'
        W/b are stored -- enough for ``load_weights()`` to rebuild the
        networks and re-score them exactly (same ``discriminate`` /
        ``generate`` outputs for the same inputs). The Adam moment
        estimates and the RNG state are NOT stored, so a loaded GAN
        re-scores identically but does not resume training identically.
        Returns the path written.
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
            "generator": {
                name: {"W": [list(row) for row in layer.W],
                       "b": list(layer.b)}
                for name, layer in (("fc1", self.generator.fc1),
                                    ("fc2", self.generator.fc2))
            },
            "discriminator": {
                name: {"W": [list(row) for row in layer.W],
                       "b": list(layer.b)}
                for name, layer in (("fc1", self.discriminator.fc1),
                                    ("fc2", self.discriminator.fc2))
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    @classmethod
    def load_weights(cls, path):
        """Rebuild a GAN from a ``save_weights()`` JSON file.

        The architecture, seed and learning rates come from the file;
        the four FastDense layers' W/b are overwritten with the stored
        values, so the rebuilt networks score identically to the saved
        ones. Raises ValueError on an unknown format or a shape
        mismatch.
        """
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
                  lr_d=data.get("lr_d"))
        for net_key, net in (("generator", gan.generator),
                             ("discriminator", gan.discriminator)):
            for layer_key, layer in (("fc1", net.fc1),
                                     ("fc2", net.fc2)):
                saved = data[net_key][layer_key]
                W = [list(row) for row in saved["W"]]
                b = list(saved["b"])
                if (len(W) != layer.out_size
                        or any(len(row) != layer.in_size for row in W)
                        or len(b) != layer.out_size):
                    raise ValueError(
                        f"{path}: {net_key}.{layer_key} shape mismatch "
                        f"(stored {len(W)}x{len(W[0]) if W else 0}, "
                        f"expected {layer.out_size}x{layer.in_size})")
                layer.W = W
                layer.b = b
        return gan

    # -- one training step per network --------------------------------------
    def _train_discriminator_batch(self, real_batch, fake_batch,
                                   real_target=1.0, lr=None):
        """One D step on a batch: real images -> ``real_target``, fake -> 0.

        ``real_target`` is 1.0 by default; label smoothing passes
        1.0 - smoothing here (D step only -- the G step's fool target
        stays 1.0). Returns the average BCE loss over the batch
        (real + fake halves).
        """
        self.discriminator.zero_grad()
        total_loss = 0.0
        count = 0
        for x in real_batch:
            p = self.discriminator.forward(x)[0]
            total_loss += binary_cross_entropy([p], [real_target])
            self.discriminator.backward_from_logits([p - real_target],
                                                    need_dx=False)
            count += 1
        for x in fake_batch:
            p = self.discriminator.forward(x)[0]
            total_loss += binary_cross_entropy([p], [0.0])
            self.discriminator.backward_from_logits([p - 0.0],
                                                    need_dx=False)
            count += 1
        self._average_grads(self.discriminator.trainable_layers, count)
        self.opt_d.step(self.discriminator.trainable_layers, lr=lr)
        return total_loss / count

    def _train_generator_batch(self, batch_size, lr=None):
        """One G step on a batch: fresh fakes, trained to fool D (target 1).

        The gradient flows back through D into G's output and then
        through G. D's own gradients from this pass are discarded --
        D is only updated by its own step. Returns the average BCE loss.
        """
        self.generator.zero_grad()
        self.discriminator.zero_grad()  # throw away D grads from this pass
        total_loss = 0.0
        for _ in range(batch_size):
            z = self.sample_noise(1)[0]
            fake = self.generator.forward(z)
            p = self.discriminator.forward(fake)[0]
            total_loss += binary_cross_entropy([p], [1.0])
            grad_x = self.discriminator.backward_from_logits([p - 1.0])
            self.generator.backward(grad_x)
        self._average_grads(self.generator.trainable_layers, batch_size)
        self.opt_g.step(self.generator.trainable_layers, lr=lr)
        return total_loss / batch_size

    @staticmethod
    def _average_grads(layers, n):
        """Divide accumulated gradients by the batch size (mean gradient)."""
        if n <= 1:
            return
        for layer in layers:
            for i in range(layer.out_size):
                gw_row = layer.grad_w[i]
                for j in range(layer.in_size):
                    gw_row[j] /= n
                layer.grad_b[i] /= n

    # -- full training -------------------------------------------------------
    def train(self, X, epochs=3, batch_size=32, verbose=True,
              g_steps=1, d_steps=1, label_smoothing=0.0,
              lr_g=None, lr_d=None):
        """Train on X: a list of images already scaled to [-1, 1].

        Alternates ``d_steps`` D steps and ``g_steps`` G steps per
        mini-batch (both 1 by default -- exactly the original behaviour).
        ``label_smoothing`` (default 0.0) turns the D step's real-image
        target into 1.0 - label_smoothing; the G step's fool target
        stays 1.0. ``lr_g`` / ``lr_d`` override the per-network Adam
        learning rates for this call only (default: the rates set on
        the constructor, i.e. ``lr`` unless ``lr_g`` / ``lr_d`` were
        given there). Records the per-epoch average D and G losses in
        ``self.d_losses`` / ``self.g_losses`` and returns them as
        ``(d_losses, g_losses)``.
        """
        n = len(X)
        if n == 0:
            raise ValueError("train: empty dataset")
        if batch_size < 1:
            raise ValueError(f"train: batch_size must be >= 1, "
                             f"got {batch_size}")
        if g_steps < 1:
            raise ValueError(f"train: g_steps must be >= 1, got {g_steps}")
        if d_steps < 1:
            raise ValueError(f"train: d_steps must be >= 1, got {d_steps}")
        if not 0.0 <= label_smoothing < 1.0:
            raise ValueError(f"train: label_smoothing must be in [0, 1), "
                             f"got {label_smoothing}")
        eff_lr_g = self.lr_g if lr_g is None else lr_g
        eff_lr_d = self.lr_d if lr_d is None else lr_d
        real_target = 1.0 - label_smoothing
        for epoch in range(1, epochs + 1):
            idx = list(range(n))
            self.rng.shuffle(idx)
            d_sum = 0.0
            g_sum = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                real = [X[i] for i in batch_idx]
                d_loss_sum = 0.0
                for _ in range(d_steps):
                    # Fresh fakes per D step (with d_steps=1 this is
                    # exactly the single fake batch of the old code).
                    fake = [self.generator.forward(z)
                            for z in self.sample_noise(len(real))]
                    d_loss_sum += self._train_discriminator_batch(
                        real, fake, real_target=real_target, lr=eff_lr_d)
                g_loss_sum = 0.0
                for _ in range(g_steps):
                    g_loss_sum += self._train_generator_batch(
                        len(real), lr=eff_lr_g)
                d_sum += d_loss_sum / d_steps
                g_sum += g_loss_sum / g_steps
                batches += 1
            d_epoch = d_sum / batches
            g_epoch = g_sum / batches
            self.d_losses.append(d_epoch)
            self.g_losses.append(g_epoch)
            if verbose:
                print(f"  epoch {epoch}/{epochs}  "
                      f"D loss {d_epoch:.4f}  G loss {g_epoch:.4f}")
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
