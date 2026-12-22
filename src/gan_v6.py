"""
gan_v6.py -- DCGAN v5 + PER-CLASS FEATURE MATCHING on the frozen digit CNN.

No numpy, no torch, no sklearn. Only the Python standard library
(plus the project's own OPTIONAL C matmul kernel, the same one
gan_v4.py / gan_v5.py use).

Why v6 exists
------------
The v5 diagnosis (benchmarks/gan_v5_diagnosis_summary.md) and the
diagD balance-point pilot (benchmarks/gan_v5_diagD_summary.md)
settled the balance question: w=0, lr_d 1e-4 puts the discriminator
at chance (P(real) 0.505/0.495, fool rate 0.40). But digit identity
is still absent: conditional accuracy 9.0%, BELOW the 10% chance
rate; only 8 and 2 are ever "recognised", regardless of target.

The v5 critic term -- CE(critic(fake), target) -- is FALSIFIED and
is NOT reused here. It failed for a structural reason, not a
weight-tuning reason: cross-entropy asks one scalar question --
"are you past the decision boundary for class c?" -- and that
question is answered by texture. The easiest high-confidence class
is 8 (loop-like texture, exactly what the generator's stroke-blobs
already look like), so every target collapsed to 8-like texture,
conditional accuracy stayed at chance, and the sharp, saturating
gradient destabilised the generator (G loss 2.05 in pilot 1;
diagA vs diagC proved the critic term hurts balance).

v6 replaces the CE term with ONE new mechanism: per-class FEATURE
MATCHING on the frozen CNN's penultimate representation.

Mechanism
---------
The frozen critic is the verified digit recognizer
(data/cnn_digit_model.json -- TinyCNN, 19,226 params, 96.87% raw
accuracy on the full 10,000-image MNIST test set), used FROZEN.
Its hidden representation is the 64-dim ReLU output of dense1
(conv -> relu -> pool -> flatten -> Dense(64, ReLU)) -- the
learned, class-discriminative feature space the classifier itself
uses to separate digits.

For each class c, the centroid mu_c is the mean of that 64-dim
feature vector over REAL images of class c (computed once, from
the training subset, before training starts). The generator loss
becomes:

    L_G = mean BCE(D(fake), 1)                       (fool D, as in v4)
        + fm_weight * mean MSE(features(fake_i), mu_{target_i})

Why this should supply digit identity where CE did not:

1.  It is a 64-dimensional target, not a 1-bit label. A blob that
    the classifier reads as 8 has features far from the class-0
    centroid, so the "everything is 8" shortcut is penalised
    directly in feature space -- there is no decision boundary to
    slip past.
2.  MSE on features is smooth and non-saturating: the gradient
    neither vanishes when the classifier is confident nor explodes
    the way CE-through-softmax did. Feature matching is the
    classic Salimans et al. (2016) stabiliser for exactly this
    failure mode.
3.  It is still frozen -- the critic weights are never stepped, so
    there is no co-adaptation and no moving target (verified by
    weights_unchanged(), as in v5).
4.  Per-class centroids, not a global mean: each target digit gets
    its own attractor in feature space. Matching the global mean
    would pull every target toward the average digit.
5.  The BCE term stays for realism, which counters feature
    matching's known failure mode (producing the blurry
    class-average image): a blurry average fools no discriminator.

The gradient flows back through dense1 -> pool -> conv (the same
chain the v5 CE term used, minus dense2), through the 2x2
downscale adjoint and the (t+1)/2 mapping, into the generator's
backward pass alongside the discriminator gradient.

Training matches the diagD balance point: lr_g 2e-4, lr_d 1e-4,
beta1=0.5, label smoothing 0.1, critic_weight 0.0 (CE critic OFF).

Shipped full run (60,000 images, 10 epochs, batch_size=32, seed 42,
fm_weight=0.25, lr_d=1e-4): conditional accuracy 198/200 = 99.0%
on the frozen critic whose features training optimised (partly
teaching to the test); on 1,000 fresh samples independent
classifiers score MLP 97.0% (970/1,000) / CNN 96.2% (962/1,000).
Honest negative: the discriminator stayed collapsed (mean
P(real) 0.455 on real images, 0.431 on fakes), so digit identity
came from feature matching, not the adversarial game -- see
src/nn.py ImageGenV6 for the full caveats.

Example
-------
    from gan_v6 import GANv6, compute_class_centroids
    gan = GANv6(fm_weight=0.25, lr_d=1e-4)
    # Shipped full-run config, passed explicitly above. The
    # constructor defaults are DIFFERENT: fm_weight=0.1 and
    # lr=2e-4 with lr_g/lr_d=None, i.e. lr_g=lr_d=2e-4 -- so a
    # bare GANv6() does NOT reproduce the shipped fm_weight=0.25 /
    # lr_d=1e-4 run (see src/nn.py ImageGenV6 for the caveats).
    gan.set_centroids(compute_class_centroids(gan.critic, X, y))
    gan.train(X_raw_uint8, epochs=3, batch_size=32)
    print(gan.d_losses, gan.g_losses, gan.fm_losses)
"""

import json
import math
import os

try:
    from .gan_v2 import BatchedAdam
    from .gan_v4 import _bce, _sigmoid_flat
    from .gan_v5 import (DEFAULT_CRITIC_PATH, FrozenDigitCritic, GANv5,
                        Generator5, _flatten3d, _relu3d, _relu3d_backward,
                        _unflatten3d, downscale_14_to_28_grad,
                        downscale_28_to_14, matmul_backend)
except ImportError:  # flat convention: src/ on sys.path, or run directly
    from gan_v2 import BatchedAdam
    from gan_v4 import _bce, _sigmoid_flat
    from gan_v5 import (DEFAULT_CRITIC_PATH, FrozenDigitCritic, GANv5,
                        Generator5, _flatten3d, _relu3d, _relu3d_backward,
                        _unflatten3d, downscale_14_to_28_grad,
                        downscale_28_to_14, matmul_backend)

__all__ = [
    "GANv6",
    "compute_class_centroids",
    "matmul_backend",
]

N_CLASSES = 10
FEATURE_DIM = 64


def compute_class_centroids(critic, X, y, per_class=None):
    """Mean 64-dim hidden features of REAL images, one centroid per
    class. X: flat uint8 images (0-255); y: int labels. Uses the
    same raw-downscale path the critic was verified on. If
    per_class is given, at most that many images per class are
    used (first ones encountered, deterministic). Returns a list
    of 10 lists of 64 floats, plus per-class counts.
    """
    sums = [[0.0] * FEATURE_DIM for _ in range(N_CLASSES)]
    counts = [0] * N_CLASSES
    for img, label in zip(X, y):
        if per_class is not None and counts[label] >= per_class:
            continue
        x01 = [v / 255.0 for v in img]
        feats = critic.features(downscale_28_to_14(x01))
        for k in range(FEATURE_DIM):
            sums[label][k] += feats[k]
        counts[label] += 1
    centroids = []
    for c in range(N_CLASSES):
        if counts[c] == 0:
            raise ValueError(f"compute_class_centroids: no images "
                             f"of class {c}")
        centroids.append([s / counts[c] for s in sums[c]])
    return centroids, counts


# ---------------------------------------------------------------------------
# Feature-matching additions to the frozen critic (new methods on a
# subclass so the v5 FrozenDigitCritic stays untouched).
# ---------------------------------------------------------------------------

class FeatureCritic(FrozenDigitCritic):
    """FrozenDigitCritic + access to its 64-dim hidden features and
    the feature-matching loss/gradient. The forward chain is the
    same as loss_and_grad, but stops at dense1 (no dense2): the
    feature vector is act1(dense1(flatten(pool(relu(conv(x)))))).
    """

    def features(self, x14):
        """x14: flat 196 values in [0, 1] -> 64-dim hidden features."""
        x3d = _unflatten3d(x14, 1, 14, 14)
        c = self.conv.forward(x3d)
        a = _relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(_flatten3d(p))
        return self.act1.forward(h)

    def feature_loss_and_grad(self, x14, mu):
        """One sample: MSE(features(x14), mu) and dL/d(x14) as a flat
        196 list. mu: 64-dim centroid. The gradient flows dense1 ->
        pool -> relu -> conv (no dense2); the layers' grad buffers
        are zeroed afterwards, exactly as in loss_and_grad.
        """
        x3d = _unflatten3d(x14, 1, 14, 14)
        c = self.conv.forward(x3d)
        a = _relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(_flatten3d(p))
        ha = self.act1.forward(h)
        loss = sum((v - m) ** 2 for v, m in zip(ha, mu)) / FEATURE_DIM
        grad = [2.0 * (v - m) / FEATURE_DIM for v, m in zip(ha, mu)]
        grad = self.act1.backward(grad)
        grad = self.dense1.backward(grad)
        grad3 = _unflatten3d(grad, 8, 6, 6)
        grad3 = self.pool.backward(grad3)
        grad3 = _relu3d_backward(grad3, a)
        dx3d = self.conv.backward(grad3)
        self.conv.zero_grad()
        self.dense1.zero_grad()
        return loss, _flatten3d(dx3d)


# ---------------------------------------------------------------------------
# The DCGAN + per-class feature matching
# ---------------------------------------------------------------------------

class GANv6(GANv5):
    """DCGAN v5 with the CE critic term REPLACED by per-class
    feature matching on the frozen CNN's hidden features.

    The discriminator is v4's, unchanged and unconditional. The
    generator is conditional (z + one-hot target digit) and its
    loss is BCE(fool D) + fm_weight * MSE(features(fake), mu_target).
    critic_weight is always 0.0 (the CE term is falsified).

    Defaults are NOT the shipped full-run config: fm_weight=0.1
    (shipped 0.25) and lr=2e-4 with lr_g/lr_d=None, i.e.
    lr_g=lr_d=2e-4 (shipped lr_d=1e-4). Pass
    ``GANv6(fm_weight=0.25, lr_d=1e-4)`` for the shipped values.
    """

    def __init__(self, latent_dim=100, seed=42, lr=2e-4, alpha=0.2,
                 lr_g=None, lr_d=None, beta1=0.5, fm_weight=0.1,
                 critic_path=None):
        # critic_weight=0.0: the CE critic term stays off. The base
        # class builds its own FrozenDigitCritic; we replace it with
        # the feature-capable subclass (same weights, same file).
        path = critic_path or DEFAULT_CRITIC_PATH
        super().__init__(latent_dim=latent_dim, seed=seed, lr=lr,
                         alpha=alpha, lr_g=lr_g, lr_d=lr_d, beta1=beta1,
                         critic_weight=0.0, critic_path=path)
        self.critic = FeatureCritic(path)
        self.fm_weight = fm_weight
        self.centroids = None
        # fm_losses ALIASES critic_losses (same list object): the
        # base train() appends the per-epoch FM mean to
        # critic_losses (routed through _last_critic_loss), and the
        # driver's per-epoch callback reads fm_losses DURING
        # training -- so it must be live, not a copy made after
        # train() returns. (A copy-after-train alias broke the
        # pilot at the end of epoch 1: IndexError on fm_losses[-1].)
        self.fm_losses = self.critic_losses
        self._last_fm_loss = None

    def set_centroids(self, centroids):
        """centroids: list of 10 lists of 64 floats (from
        compute_class_centroids). Must be set before training with
        fm_weight != 0."""
        if len(centroids) != N_CLASSES:
            raise ValueError(f"set_centroids: want {N_CLASSES} "
                             f"centroids, got {len(centroids)}")
        for c, mu in enumerate(centroids):
            if len(mu) != FEATURE_DIM:
                raise ValueError(f"set_centroids: centroid {c} has "
                                 f"{len(mu)} dims, want {FEATURE_DIM}")
        self.centroids = [list(mu) for mu in centroids]

    def summary(self):
        lines = super().summary().split("\n")
        lines[0] = ("DCGAN v6 (v5 + per-class feature matching)  "
                    f"latent={self.latent_dim}  lr_g={self.lr_g} "
                    f"lr_d={self.lr_d} beta1={self.beta1}  "
                    f"seed={self.seed}  fm_weight={self.fm_weight}")
        lines.append("  Feature matching: mean MSE(64-dim hidden "
                     "features(fake), class centroid mu_target), "
                     "centroids from real images; CE critic OFF")
        return "\n".join(lines)

    # -- weights persistence (JSON) -----------------------------------------
    def save_weights(self, path):
        data = {
            "format": "gan-v6-weights-v1",
            "latent_dim": self.latent_dim,
            "n_classes": N_CLASSES,
            "seed": self.seed,
            "alpha": self.alpha,
            "lr": self.lr,
            "lr_g": self.lr_g,
            "lr_d": self.lr_d,
            "beta1": self.beta1,
            "fm_weight": self.fm_weight,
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
        if data.get("format") != "gan-v6-weights-v1":
            raise ValueError(f"{path}: unknown weights format "
                             f"{data.get('format')!r}")
        gan = cls(latent_dim=data["latent_dim"], seed=data.get("seed", 42),
                  lr=data.get("lr", 2e-4), alpha=data.get("alpha", 0.2),
                  lr_g=data.get("lr_g"), lr_d=data.get("lr_d"),
                  beta1=data.get("beta1", 0.5),
                  fm_weight=data.get("fm_weight", 0.1))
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

    # -- one training step for the generator (v5 + feature matching) -------
    def _train_generator_batch(self, batch_size):
        """One G step: fresh fakes trained to fool D (target 1) AND
        to match the hidden-feature centroid of their target digit.

        Returns the mean BCE fool loss; the mean feature-matching
        MSE for this batch is left in self._last_fm_loss (and in
        self._last_critic_loss, so the base train() records it in
        self.critic_losses -- the v6 driver relabels that series
        as fm_losses).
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
        # Feature-matching term: per sample, MSE(features(fake),
        # mu_target). dL/d(tanh28) = fm_weight * (1/bsz) * 0.5 *
        # downscale-adjoint(dL/d(x14)), the 0.5 from the (t+1)/2
        # mapping tanh -> [0, 1].
        fm_loss_sum = 0.0
        if self.fm_weight != 0.0:
            if self.centroids is None:
                raise ValueError("_train_generator_batch: centroids "
                                 "not set -- call set_centroids() "
                                 "before training")
            scale = self.fm_weight / batch_size * 0.5
            for i in range(batch_size):
                img = fake[i * 784:(i + 1) * 784]
                x01 = [(v + 1.0) / 2.0 for v in img]
                x14 = downscale_28_to_14(x01)
                loss_i, dx14 = self.critic.feature_loss_and_grad(
                    x14, self.centroids[targets[i]])
                fm_loss_sum += loss_i
                g28 = downscale_14_to_28_grad(dx14)
                base = i * 784
                for j in range(784):
                    grad_x[base + j] += scale * g28[j]
        self._last_fm_loss = fm_loss_sum / batch_size
        # The base train() accumulates self._last_critic_loss into
        # the per-epoch "critic" series; v6 routes the FM loss
        # through that channel (the driver relabels it fm_losses).
        self._last_critic_loss = self._last_fm_loss
        self.generator.backward(grad_x, batch_size)
        self.opt_g.step(self.generator.adam_pairs())
        # Same stale-cache hazard as v4/v5: drop the fc layer's
        # cached transpose or the generator's fc1 forward stays
        # frozen at its initial weights.
        self.generator.mark_dirty()
        return loss

    def train(self, X, epochs=3, batch_size=32, verbose=True,
              g_steps=1, d_steps=1, label_smoothing=0.0,
              lr_g=None, lr_d=None, callback=None,
              mid_state=None, batch_callback=None):
        """Same contract as GANv5.train. self.fm_losses is an alias
        of self.critic_losses (set in __init__), so it is already
        live during training -- no post-hoc copy here.
        """
        return super().train(
            X, epochs=epochs, batch_size=batch_size, verbose=verbose,
            g_steps=g_steps, d_steps=d_steps,
            label_smoothing=label_smoothing, lr_g=lr_g, lr_d=lr_d,
            callback=callback, mid_state=mid_state,
            batch_callback=batch_callback)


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
