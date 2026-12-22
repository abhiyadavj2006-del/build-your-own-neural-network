"""
gan_v5.py -- DCGAN v4 + a FROZEN pretrained digit-CNN critic.

No numpy, no torch, no sklearn. Only the Python standard library
(plus the project's own OPTIONAL C matmul kernel, the same one
gan_v4.py uses).

Why v5 exists
------------
v4 finished 10/10 epochs with balanced losses (D 0.6373, G 0.9344)
but its samples are still structured loop-like strokes, not clean
readable digits: the discriminator only asks "does this look like
*a* digit?", never "does this look like a *specific* digit?". The
untried lever is a second, much sharper signal: the project's own
verified digit recognizer (data/cnn_digit_model.json -- TinyCNN,
14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2) -> Dense(64, ReLU)
-> Dense(10, softmax), 19,226 params, 96.87% raw accuracy on the
full 10,000-image MNIST test set), used FROZEN as a critic.

Architecture
------------
Generator: same conv stack as v4, but CONDITIONAL: z(100) is
concatenated with a one-hot target digit (10) before the first
dense layer, so fc1 maps 110 -> 1568 instead of 100 -> 1568.
Discriminator: unchanged from v4 (unconditional).

Generator loss per batch:
    L_G = mean BCE(D(fake), 1)                       (fool D, as in v4)
        + critic_weight * mean CE(critic(fake), d)   (be digit d)
where critic(fake) is the frozen CNN applied to the generated
28x28 tanh image mapped to [0, 1] and downscaled 2x2 to 14x14
(the exact preprocessing the CNN was verified on: raw downscale,
96.87% on full MNIST test). The critic term's gradient flows back
through the CNN (weights frozen -- no gradient ever reaches an
optimizer, and the critic's own grad buffers are zeroed after every
sample), through the 2x2 downscale (each input pixel gets g/4) and
through the (t+1)/2 mapping (x0.5), into the generator's backward
pass alongside the discriminator gradient.

The critic is a fixed scorer, not a learned adversary: it cannot
co-adapt with the generator, so it cannot be fooled by the
generator drifting into a blind spot the way a trainable D can.
The risk it guards against is the opposite -- the generator
finding adversarial strokes that score as a digit without looking
like one -- which is why the pilot verdict is visual, never the
CNN histogram alone.

Training matches v4 conventions: BCE loss, Adam lr_g / lr_d,
beta1=0.5, label smoothing on the D step only, per-sample
gradients averaged over the batch. ``GANv5.train`` accepts raw
uint8 images (0-255) and scales each batch to [-1, 1] on the fly.

Example
-------
    from gan_v5 import GANv5
    gan = GANv5(critic_weight=1.0)
    gan.train(X_raw_uint8, epochs=3, batch_size=32)
    print(gan.d_losses, gan.g_losses, gan.critic_losses)
    img = gan.generate(gan.sample_noise(1)[0], target=7)
"""

import json
import math
import os
import random

try:
    from .gan_v2 import BatchedAdam, BatchedDense, _leaky_backward, _leaky_forward
    from .gan_v2 import _tanh_backward, _tanh_forward
    from .gan_v4 import (BatchedConv2D, Discriminator4, GANv4, Upsample2D,
                        _bce, _sigmoid_flat)
    from .layers import Conv2D, MaxPool2D
    from .neuralnet import (Activation, Dense, cross_entropy_grad,
                            cross_entropy_loss, softmax)
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from gan_v2 import BatchedAdam, BatchedDense, _leaky_backward, _leaky_forward
    from gan_v2 import _tanh_backward, _tanh_forward
    from gan_v4 import (BatchedConv2D, Discriminator4, GANv4, Upsample2D,
                        _bce, _sigmoid_flat)
    from layers import Conv2D, MaxPool2D
    from neuralnet import (Activation, Dense, cross_entropy_grad,
                           cross_entropy_loss, softmax)

__all__ = [
    "FrozenDigitCritic",
    "Generator5",
    "GANv5",
    "downscale_28_to_14",
    "downscale_14_to_28_grad",
    "matmul_backend",
]

try:
    from .gan_v2 import matmul_backend  # noqa: E402  (re-exported for drivers)
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from gan_v2 import matmul_backend  # noqa: E402  (re-exported for drivers)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CRITIC_PATH = os.path.join(REPO_ROOT, "data", "cnn_digit_model.json")

N_CLASSES = 10


# ---------------------------------------------------------------------------
# Downscale helpers: 28x28 [0, 1] <-> 14x14 [0, 1], 2x2 block average.
# (Same maths as benchmarks/run_cnn.py downscale_14x14_3d, flat form.)
# ---------------------------------------------------------------------------

def downscale_28_to_14(img28):
    """Flat 784 values in [0, 1] -> flat 196 values, 2x2 block mean."""
    out = [0.0] * 196
    for br in range(14):
        for bc in range(14):
            base = (2 * br) * 28 + 2 * bc
            out[br * 14 + bc] = (img28[base] + img28[base + 1]
                                 + img28[base + 28] + img28[base + 29]) / 4.0
    return out


def downscale_14_to_28_grad(grad14):
    """Adjoint of downscale_28_to_14: each 14x14 gradient is spread
    over its 2x2 block, divided by 4 (the block mean)."""
    out = [0.0] * 784
    for br in range(14):
        for bc in range(14):
            g = grad14[br * 14 + bc] / 4.0
            base = (2 * br) * 28 + 2 * bc
            out[base] = g
            out[base + 1] = g
            out[base + 28] = g
            out[base + 29] = g
    return out


def _relu3d(x):
    """Element-wise ReLU on a [C][H][W] tensor."""
    return [[[v if v > 0.0 else 0.0 for v in row] for row in ch]
            for ch in x]


def _relu3d_backward(dout, out):
    """dL/dx for ReLU, evaluated at the ReLU output `out`."""
    return [[[g if o > 0.0 else 0.0 for g, o in zip(drow, orow)]
             for drow, orow in zip(dch, och)]
            for dch, och in zip(dout, out)]


def _flatten3d(x):
    return [v for ch in x for row in ch for v in row]


def _unflatten3d(vec, c, h, w):
    out = []
    i = 0
    for _ in range(c):
        ch = []
        for _ in range(h):
            ch.append(vec[i:i + w])
            i += w
        out.append(ch)
    return out


def _one_hot(label, n=N_CLASSES):
    if (not isinstance(label, int) or isinstance(label, bool)
            or not 0 <= label < n):
        raise ValueError(
            f"digit/label must be an integer in [0, {n}), "
            f"got {label!r}")
    v = [0.0] * n
    v[label] = 1.0
    return v


# ---------------------------------------------------------------------------
# FrozenDigitCritic -- the shipped digit CNN, weights frozen, used only
# as a fixed scorer. Backward returns dL/d(input) and never steps.
# ---------------------------------------------------------------------------

class FrozenDigitCritic:
    """14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2) -> flatten
    (288) -> Dense(64, ReLU) -> Dense(10, softmax), cross-entropy.

    Loads data/cnn_digit_model.json (19,226 params, 96.87% raw
    accuracy on the full 10,000-image MNIST test set). The weights
    are snapshotted at load; weights_unchanged() proves no training
    step ever touched them. ``loss_and_grad`` accumulates gradients
    into the layers' grad buffers (the layers' backward() API does
    that by construction) and then zeroes them again -- the buffers
    are never read by any optimizer.
    """

    def __init__(self, path=DEFAULT_CRITIC_PATH):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        layers = m["layers"]
        self.conv = Conv2D(1, 8, 3, padding="valid", seed=42)
        self.conv.W = layers["conv"]["W"]
        self.conv.b = list(layers["conv"]["b"])
        self.pool = MaxPool2D(2)
        self.dense1 = Dense(288, 64, random.Random(42), init="he")
        self.dense1.W = layers["dense1"]["W"]
        self.dense1.b = list(layers["dense1"]["b"])
        self.act1 = Activation("relu")
        self.dense2 = Dense(64, 10, random.Random(42), init="xavier")
        self.dense2.W = layers["dense2"]["W"]
        self.dense2.b = list(layers["dense2"]["b"])
        self.test_accuracy = m.get("test_accuracy")
        self.test_correct = m.get("test_correct")
        self.test_total = m.get("test_total")
        self._snapshot = self._weights_snapshot()

    def _weights_snapshot(self):
        def deep(x):
            return [deep(v) if isinstance(v, list) else v for v in x]
        return {
            "conv_W": deep(self.conv.W), "conv_b": list(self.conv.b),
            "dense1_W": deep(self.dense1.W),
            "dense1_b": list(self.dense1.b),
            "dense2_W": deep(self.dense2.W),
            "dense2_b": list(self.dense2.b),
        }

    def weights_unchanged(self):
        """True iff every critic weight is bit-identical to load time."""
        return self._weights_snapshot() == self._snapshot

    def num_parameters(self):
        return 19226

    def forward_probs(self, x14):
        """x14: flat 196 values in [0, 1] -> softmax probs (list of 10)."""
        x3d = _unflatten3d(x14, 1, 14, 14)
        c = self.conv.forward(x3d)
        a = _relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(_flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        return softmax(z)

    def predict(self, x14):
        probs = self.forward_probs(x14)
        return max(range(10), key=lambda i: probs[i])

    def loss_and_grad(self, x14, target):
        """One sample: cross-entropy of the critic on x14 for
        `target`, and dL/d(x14) as a flat 196 list.

        The gradient flows dense2 -> relu -> dense1 -> pool -> relu
        -> conv, exactly the reverse of forward_probs; the layers'
        grad buffers are zeroed afterwards so nothing accumulates.
        """
        x3d = _unflatten3d(x14, 1, 14, 14)
        c = self.conv.forward(x3d)
        a = _relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(_flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        probs = softmax(z)
        loss = cross_entropy_loss(probs, _one_hot(target))
        grad = cross_entropy_grad(probs, _one_hot(target))
        grad = self.dense2.backward(grad)
        grad = self.act1.backward(grad)
        grad = self.dense1.backward(grad)
        grad3 = _unflatten3d(grad, 8, 6, 6)
        grad3 = self.pool.backward(grad3)
        grad3 = _relu3d_backward(grad3, a)
        dx3d = self.conv.backward(grad3)
        # The critic is frozen: its grad buffers are never stepped,
        # and are zeroed here so a stale accumulation can never leak
        # into any later use.
        self.conv.zero_grad()
        self.dense1.zero_grad()
        self.dense2.zero_grad()
        return loss, _flatten3d(dx3d)


# ---------------------------------------------------------------------------
# Generator: z(100) + one-hot digit (10) -> 32x7x7 -> up -> 32x14x14
#            -> conv -> 16x14x14 -> up -> 16x28x28 -> conv -> 8x28x28
#            -> conv -> 1x28x28 (tanh). Conv stack identical to v4.
# ---------------------------------------------------------------------------

class Generator5:
    def __init__(self, latent_dim=100, n_classes=N_CLASSES, seed=42,
                 alpha=0.2):
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.alpha = alpha
        rng = random.Random(seed)
        self.fc1 = BatchedDense(latent_dim + n_classes, 32 * 7 * 7,
                                rng, init="he")
        self.conv1 = BatchedConv2D(32, 16, 3, stride=1, seed=seed + 1)
        self.conv2 = BatchedConv2D(16, 8, 3, stride=1, seed=seed + 2)
        self.conv3 = BatchedConv2D(8, 1, 3, stride=1, seed=seed + 3)
        self.layers = [self.fc1, self.conv1, self.conv2, self.conv3]

    def forward(self, Z, bsz):
        """Z flat (B, latent+10) -> images flat (B, 784) in [-1, 1]."""
        return self.forward_cache(Z, bsz)

    def backward(self, grad_out, bsz):
        """grad w.r.t. tanh output (B, 784) -> dL/dZ (B, latent+10).

        Same layer order as Generator4.backward (v4): tanh -> conv3
        -> leaky2 -> conv2 -> upsample(16,14,14) -> leaky1 -> conv1
        -> upsample(32,7,7) -> leaky0 -> fc1.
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
        """Drop every layer's cached weight transform after an Adam step
        (same stale-cache hazard as Generator4.mark_dirty)."""
        for layer in self.layers:
            layer.mark_dirty()

    def num_parameters(self):
        return sum(layer.num_parameters() for layer in self.layers)


# ---------------------------------------------------------------------------
# The DCGAN + frozen critic
# ---------------------------------------------------------------------------

class GANv5(GANv4):
    """DCGAN v4 + frozen digit-CNN critic on the generator loss.

    The discriminator is v4's, unchanged and unconditional. The
    generator is conditional (z + one-hot target digit) and its loss
    is BCE(fool D) + critic_weight * CE(critic(fake), target).
    """

    def __init__(self, latent_dim=100, seed=42, lr=2e-4, alpha=0.2,
                 lr_g=None, lr_d=None, beta1=0.5, critic_weight=1.0,
                 critic_path=DEFAULT_CRITIC_PATH):
        super().__init__(latent_dim=latent_dim, seed=seed, lr=lr,
                         alpha=alpha, lr_g=lr_g, lr_d=lr_d, beta1=beta1)
        # The v4 constructor built an unconditional Generator4; v5
        # replaces it (the v4 Adam state is empty at construction, so
        # nothing is lost).
        self.generator = Generator5(latent_dim, N_CLASSES, seed=seed,
                                    alpha=alpha)
        self.opt_g = BatchedAdam(lr=self.lr_g, beta1=beta1)
        self.critic_weight = critic_weight
        self.critic = FrozenDigitCritic(critic_path)
        self.critic_losses = []
        self._last_critic_loss = None

    # -- sampling / inference ----------------------------------------------
    def sample_targets(self, n):
        """n target digits, uniform over 0..9."""
        return [self.rng.randrange(N_CLASSES) for _ in range(n)]

    def _condition(self, Z, targets):
        """Z: list of n noise vectors, targets: n digits ->
        flat (n, latent+10) with the one-hot appended."""
        flat = []
        for z, d in zip(Z, targets):
            flat.extend(z)
            flat.extend(_one_hot(d))
        return flat

    def generate(self, z, target=None):
        """One noise vector -> one image (784 values in [-1, 1]).
        target defaults to a uniform random digit."""
        if len(z) != self.latent_dim:
            raise ValueError(
                f"generate: noise vector must have {self.latent_dim} "
                f"values, got {len(z)}")
        if target is None:
            target = self.rng.randrange(N_CLASSES)
        return self.generator.forward_cache(
            self._condition([list(z)], [target]), 1)

    def generate_batch(self, Z, bsz, targets=None):
        """Z: list of bsz noise vectors -> flat (bsz, 784) images.
        targets defaults to uniform random digits."""
        if len(Z) != bsz or any(len(z) != self.latent_dim for z in Z):
            raise ValueError(
                f"generate_batch: expected {bsz} noise vectors of "
                f"{self.latent_dim} values each")
        if targets is not None and len(targets) != bsz:
            raise ValueError(
                f"generate_batch: {len(targets)} targets for a "
                f"batch of {bsz}")
        if targets is None:
            targets = self.sample_targets(bsz)
        return self.generator.forward_cache(
            self._condition([list(z) for z in Z], targets), bsz)

    def num_parameters(self):
        return (self.generator.num_parameters()
                + self.discriminator.num_parameters())

    def summary(self):
        g = self.generator.num_parameters()
        d = self.discriminator.num_parameters()
        lines = [
            "DCGAN v5 (v4 + frozen digit-CNN critic)  "
            f"latent={self.latent_dim}  lr_g={self.lr_g} lr_d={self.lr_d} "
            f"beta1={self.beta1}  seed={self.seed}  "
            f"critic_weight={self.critic_weight}",
            "  Generator:     z(100)+one-hot(10) -> Dense 1568 "
            "-> 32x7x7 -> up -> Conv 32->16 -> up -> Conv 16->8 "
            "-> Conv 8->1 (tanh)"
            f"   {g:,} params",
            "  Discriminator: 1x28x28 -> Conv 1->16 s2 -> Conv 16->32 s2 "
            f"-> Dense 1568->1 (sigmoid)     {d:,} params",
            "  Frozen critic: TinyCNN 19,226 params, "
            f"test acc {self.critic.test_accuracy} "
            f"({self.critic.test_correct}/{self.critic.test_total}) "
            "-- NOT trained",
            f"  Total trainable parameters: {g + d:,}",
        ]
        return "\n".join(lines)

    # -- weights persistence (JSON) -----------------------------------------
    def save_weights(self, path):
        data = {
            "format": "gan-v5-weights-v1",
            "latent_dim": self.latent_dim,
            "n_classes": N_CLASSES,
            "seed": self.seed,
            "alpha": self.alpha,
            "lr": self.lr,
            "lr_g": self.lr_g,
            "lr_d": self.lr_d,
            "beta1": self.beta1,
            "critic_weight": self.critic_weight,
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
        if data.get("format") != "gan-v5-weights-v1":
            raise ValueError(f"{path}: unknown weights format "
                             f"{data.get('format')!r}")
        gan = cls(latent_dim=data["latent_dim"], seed=data.get("seed", 42),
                  lr=data.get("lr", 2e-4), alpha=data.get("alpha", 0.2),
                  lr_g=data.get("lr_g"), lr_d=data.get("lr_d"),
                  beta1=data.get("beta1", 0.5),
                  critic_weight=data.get("critic_weight", 1.0))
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

    # -- one training step for the generator (v4 + critic term) ------------
    def _train_generator_batch(self, batch_size):
        """One G step: fresh fakes trained to fool D (target 1) AND to
        be classified as their target digit by the frozen critic.

        Returns the mean BCE fool loss; the mean critic CE for this
        batch is left in self._last_critic_loss.
        """
        self.generator.zero_grad()
        self.discriminator.zero_grad()  # D grads from this pass discarded
        Z = self.sample_noise(batch_size)
        targets = self.sample_targets(batch_size)
        fake = self.generator.forward_cache(
            self._condition(Z, targets), batch_size)
        logits = self.discriminator.forward_logits(fake, batch_size)
        probs = _sigmoid_flat(logits)
        loss = sum(_bce(p, 1.0) for p in probs) / batch_size
        grad = [(p - 1.0) / batch_size for p in probs]
        grad_x = self.discriminator.backward_from_logits(grad, batch_size)
        # Frozen-critic term: per sample, CE(critic(fake), target).
        # dL/d(tanh28) = critic_weight * (1/bsz) * 0.5 *
        #                downscale-adjoint(dL/d(x14)), the 0.5 from
        #                the (t+1)/2 mapping tanh -> [0, 1].
        critic_loss_sum = 0.0
        if self.critic_weight != 0.0:
            scale = self.critic_weight / batch_size * 0.5
            for i in range(batch_size):
                img = fake[i * 784:(i + 1) * 784]
                x01 = [(v + 1.0) / 2.0 for v in img]
                x14 = downscale_28_to_14(x01)
                loss_i, dx14 = self.critic.loss_and_grad(x14, targets[i])
                critic_loss_sum += loss_i
                g28 = downscale_14_to_28_grad(dx14)
                base = i * 784
                for j in range(784):
                    grad_x[base + j] += scale * g28[j]
        self._last_critic_loss = critic_loss_sum / batch_size
        self.generator.backward(grad_x, batch_size)
        self.opt_g.step(self.generator.adam_pairs())
        # Same stale-cache hazard as v4: drop the fc layer's cached
        # transpose or the generator's fc1 forward stays frozen at
        # its initial weights.
        self.generator.mark_dirty()
        return loss

    # -- full training -------------------------------------------------------
    def train(self, X, epochs=3, batch_size=32, verbose=True,
              g_steps=1, d_steps=1, label_smoothing=0.0,
              lr_g=None, lr_d=None, callback=None,
              mid_state=None, batch_callback=None):
        """Train on X: flat uint8 images (0-255), scaled per batch.

        Same contract as GANv4.train (callback after every epoch,
        batch_callback after every batch, mid_state resumes an epoch
        mid-way, bit-identical trajectory), plus the critic: every
        epoch also records its mean critic CE in self.critic_losses,
        and the batch state carries the partial critic sum "c_sum".
        """
        n = len(X)
        if n == 0:
            raise ValueError("train: empty dataset")
        eff_lr_g = self.lr_g if lr_g is None else lr_g
        eff_lr_d = self.lr_d if lr_d is None else lr_d
        self.opt_g.lr = eff_lr_g
        self.opt_d.lr = eff_lr_d
        real_target = 1.0 - label_smoothing
        start_epoch = len(self.d_losses)
        if mid_state is not None:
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
                idx = list(mid_state["idx"])
                d_sum = float(mid_state["d_sum"])
                g_sum = float(mid_state["g_sum"])
                c_sum = float(mid_state.get("c_sum", 0.0))
                batches = int(mid_state["batches"])
                start_batch = int(mid_state["batches_done"])
            else:
                idx = list(range(n))
                self.rng.shuffle(idx)
                d_sum = 0.0
                g_sum = 0.0
                c_sum = 0.0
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
                c_loss_sum = 0.0
                for _ in range(g_steps):
                    g_loss_sum += self._train_generator_batch(bsz)
                    c_loss_sum += self._last_critic_loss
                d_sum += d_loss_sum / d_steps
                g_sum += g_loss_sum / g_steps
                c_sum += c_loss_sum / g_steps
                batches += 1
                if batch_callback is not None:
                    batch_callback(epoch, batches, self,
                                   {"d_sum": d_sum, "g_sum": g_sum,
                                    "c_sum": c_sum, "batches": batches,
                                    "idx": idx})
            d_epoch = d_sum / batches
            g_epoch = g_sum / batches
            c_epoch = c_sum / batches
            self.d_losses.append(d_epoch)
            self.g_losses.append(g_epoch)
            self.critic_losses.append(c_epoch)
            if verbose:
                print(f"  epoch {epoch}/{start_epoch + epochs}  "
                      f"D loss {d_epoch:.4f}  G loss {g_epoch:.4f}  "
                      f"critic CE {c_epoch:.4f}",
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
