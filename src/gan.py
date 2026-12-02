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
a 256x784 layer). Pure-Python GAN training is heavy -- about
2.7M multiply-adds per sample -- so these keep a short run
inside a few minutes on a shared machine.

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
for each network.

Example
-------
    from gan import GAN
    gan = GAN()                              # 100 -> 256 -> 784 / 784 -> 256 -> 1
    gan.train(X_scaled_to_minus1_1, epochs=3, batch_size=32)
    print(gan.d_losses, gan.g_losses)        # per-epoch average losses
    img = gan.generate(gan.sample_noise(1)[0])
"""

import math
import random
from operator import mul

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
# Pure-Python GAN training is heavy (about 2.7M multiply-adds per
# sample); this roughly halves the wall-clock cost with identical
# gradients and identical updates.
# ---------------------------------------------------------------------------

class FastDense(Dense):
    """Dense layer, same maths as neuralnet.Dense, faster inner loops."""

    def forward(self, x):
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
# several seconds per step on a 256x784 layer. Same formula, same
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
    Both networks use Adam with lr 2e-4 (the GAN literature default).
    """

    def __init__(self, latent_dim=100, hidden_dim=256, image_dim=784,
                 seed=42, lr=2e-4, alpha=0.2):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.image_dim = image_dim
        self.seed = seed
        self.lr = lr
        self.alpha = alpha
        self.generator = Generator(latent_dim, hidden_dim, image_dim,
                                   seed=seed, alpha=alpha)
        self.discriminator = Discriminator(image_dim, hidden_dim,
                                           seed=seed + 1, alpha=alpha)
        self.opt_g = FastAdam(lr=lr)
        self.opt_d = FastAdam(lr=lr)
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
        lines = [
            "GAN (vanilla, Goodfellow 2014)  "
            f"latent={self.latent_dim} hidden={self.hidden_dim} "
            f"image={self.image_dim}  lr={self.lr}  seed={self.seed}",
            f"  Generator:     {self.latent_dim} -> {self.hidden_dim} "
            f"(LeakyReLU) -> {self.image_dim} (tanh)   {g:,} params",
            f"  Discriminator: {self.image_dim} -> {self.hidden_dim} "
            f"(LeakyReLU) -> 1 (sigmoid)     {d:,} params",
            f"  Total trainable parameters: {g + d:,}",
        ]
        return "\n".join(lines)

    # -- one training step per network --------------------------------------
    def _train_discriminator_batch(self, real_batch, fake_batch):
        """One D step on a batch: real images -> 1, fake images -> 0.

        Returns the average BCE loss over the batch (real + fake halves).
        """
        self.discriminator.zero_grad()
        total_loss = 0.0
        count = 0
        for x in real_batch:
            p = self.discriminator.forward(x)[0]
            total_loss += binary_cross_entropy([p], [1.0])
            self.discriminator.backward_from_logits([p - 1.0],
                                                    need_dx=False)
            count += 1
        for x in fake_batch:
            p = self.discriminator.forward(x)[0]
            total_loss += binary_cross_entropy([p], [0.0])
            self.discriminator.backward_from_logits([p - 0.0],
                                                    need_dx=False)
            count += 1
        self._average_grads(self.discriminator.trainable_layers, count)
        self.opt_d.step(self.discriminator.trainable_layers)
        return total_loss / count

    def _train_generator_batch(self, batch_size):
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
        self.opt_g.step(self.generator.trainable_layers)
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
    def train(self, X, epochs=3, batch_size=32, verbose=True):
        """Train on X: a list of images already scaled to [-1, 1].

        Alternates one D step and one G step per mini-batch. Records the
        per-epoch average D and G losses in ``self.d_losses`` /
        ``self.g_losses`` and returns them as ``(d_losses, g_losses)``.
        """
        n = len(X)
        if n == 0:
            raise ValueError("train: empty dataset")
        if batch_size < 1:
            raise ValueError(f"train: batch_size must be >= 1, "
                             f"got {batch_size}")
        for epoch in range(1, epochs + 1):
            idx = list(range(n))
            self.rng.shuffle(idx)
            d_sum = 0.0
            g_sum = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                real = [X[i] for i in batch_idx]
                fake = [self.generator.forward(z)
                        for z in self.sample_noise(len(real))]
                d_loss = self._train_discriminator_batch(real, fake)
                g_loss = self._train_generator_batch(len(real))
                d_sum += d_loss
                g_sum += g_loss
                batches += 1
            d_epoch = d_sum / batches
            g_epoch = g_sum / batches
            self.d_losses.append(d_epoch)
            self.g_losses.append(g_epoch)
            if verbose:
                print(f"  epoch {epoch}/{epochs}  "
                      f"D loss {d_epoch:.4f}  G loss {g_epoch:.4f}")
        return self.d_losses, self.g_losses
