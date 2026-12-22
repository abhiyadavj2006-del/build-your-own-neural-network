"""
optimizers.py -- optimisers, learning-rate schedules, gradient clipping
and early stopping for the from-scratch network.

Pure Python standard library only (math). Works with any layer that
exposes weights ``.W`` / biases ``.b`` and gradients ``.grad_w`` /
``.grad_b`` -- the convention used by ``neuralnet.Dense``. Layers that
expose the gradients under the shorter names ``.dW`` / ``.db`` are
accepted too. Weights may be nested to any depth, so the same code
updates a Dense matrix and a Conv2D 4-D kernel.

Optimisers
----------
* SGD      -- plain stochastic gradient descent (the baseline
              ``neuralnet`` already uses: ``W -= lr * grad_w``)
* Adam     -- adaptive moments, bias-corrected (Kingma & Ba, 2014)
* RMSprop  -- decaying average of squared gradients (Hinton)
* AdamW    -- Adam with decoupled weight decay
              (Loshchilov & Hutter, 2017)
* Muon     -- momentum + Newton-Schulz orthogonalization of the
              update for 2-D weight matrices (helper:
              ``newton_schulz_orthogonalize``)

Schedules (queried once per epoch by the training loop)
-------------------------------------------------------
* StepDecay        -- multiply the LR by ``factor`` every ``drop_every``
                      epochs
* CosineAnnealing  -- cosine decay to ``eta_min`` over ``T_max`` epochs,
                      optionally restarting (warm restarts, SGDR)

Helpers
-------
* clip_grad_norm   -- rescale all gradients so their global L2 norm
                      is at most ``max_norm``
* EarlyStopping    -- watch a metric (e.g. validation loss), stop
                      training after ``patience`` epochs without a
                      real improvement, and remember the best epoch

Example
-------
    from neuralnet import NeuralNetwork
    from optimizers import Adam, CosineAnnealing, clip_grad_norm

    net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                        loss="bce", seed=42)
    opt = Adam(lr=0.05)
    sched = CosineAnnealing(lr0=0.05, T_max=2000)
    layers = [l for l in net.layers if hasattr(l, "W")]
    for epoch in range(2000):
        net.zero_grad()
        for x, y in zip(X, Y):
            out = net.forward(x)
            net.backward(net.loss_grad(out, y))
        clip_grad_norm(layers, max_norm=5.0)
        opt.step(layers, lr=sched.get_lr(epoch))
"""

import math

__all__ = [
    "SGD", "Adam", "RMSprop",
    "StepDecay", "CosineAnnealing",
    "clip_grad_norm", "global_grad_norm",
    "EarlyStopping",
]


# ---------------------------------------------------------------------------
# Layer plumbing -- read/write weights and gradients, whatever the names
# ---------------------------------------------------------------------------

def _grad_w(layer):
    """Gradient of the weights: ``.grad_w`` (neuralnet) or ``.dW``."""
    if hasattr(layer, "grad_w"):
        return layer.grad_w
    if hasattr(layer, "dW"):
        return layer.dW
    raise AttributeError(
        f"layer {type(layer).__name__!r} exposes neither .grad_w nor .dW")


def _grad_b(layer):
    """Gradient of the biases: ``.grad_b`` (neuralnet) or ``.db``."""
    if hasattr(layer, "grad_b"):
        return layer.grad_b
    if hasattr(layer, "db"):
        return layer.db
    raise AttributeError(
        f"layer {type(layer).__name__!r} exposes neither .grad_b nor .db")


def _is_trainable(layer):
    """True if the layer has weights and biases to optimise."""
    return hasattr(layer, "W") and hasattr(layer, "b")


def _zeros_like(struct):
    """A zero structure mirroring ``struct`` -- works for vectors,
    matrices, and deeper nests such as Conv2D's 4-D kernels."""
    if isinstance(struct, list):
        return [_zeros_like(v) for v in struct]
    return 0.0


def _zeros_like_vec(vec):
    return [0.0] * len(vec)


def _shape(struct):
    """Nested shape of a list structure, e.g. (2, 3) or (2, 1, 3, 3)."""
    if isinstance(struct, list):
        return (len(struct),) + (_shape(struct[0]) if struct else ())
    return ()


def _map2(a, b, fn):
    """Element-wise ``fn(x, y)`` over two identically-shaped structures."""
    if isinstance(a, list):
        return [_map2(x, y, fn) for x, y in zip(a, b)]
    return fn(a, b)


def _map_scalar(struct, fn):
    """Element-wise ``fn(x)`` over a nested structure."""
    if isinstance(struct, list):
        return [_map_scalar(v, fn) for v in struct]
    return fn(struct)


def _sum_sq(struct):
    """Sum of squares of every scalar in a nested structure."""
    if isinstance(struct, list):
        return sum(_sum_sq(v) for v in struct)
    return struct * struct


# ---------------------------------------------------------------------------
# Optimisers
# ---------------------------------------------------------------------------

def _check_lr(lr, where="lr"):
    if lr < 0:
        raise ValueError(
            f"{where} must be >= 0, got {lr} (a negative lr trains "
            "uphill, away from the answer)")
    return lr


class SGD:
    """Plain stochastic gradient descent: ``W -= lr * grad_w``.

    The same update ``neuralnet.Dense.step()`` performs. Included so
    training loops can swap optimisers without special-casing SGD.
    """

    def __init__(self, lr=0.01):
        self.lr = _check_lr(lr)

    def step(self, layers, lr=None):
        """Apply one update to every trainable layer in ``layers``."""
        lr = _check_lr(self.lr if lr is None else lr)
        for layer in layers:
            if not _is_trainable(layer):
                continue
            gw, gb = _grad_w(layer), _grad_b(layer)
            layer.W = _map2(layer.W, gw, lambda w, g: w - lr * g)
            layer.b = [b - lr * g for b, g in zip(layer.b, gb)]

    def reset(self):
        """SGD keeps no state; present for a uniform optimiser API."""
        return None


class Adam:
    """Adam (Kingma & Ba, 2014): adaptive moment estimation.

    Keeps a decaying average ``m`` of the gradient (first moment) and
    ``v`` of the squared gradient (second moment), per weight. Both
    are bias-corrected, which matters most in the first few steps
    when the averages still start at zero::

        m_t = beta1 * m + (1 - beta1) * g
        v_t = beta2 * v + (1 - beta2) * g^2
        m_hat = m_t / (1 - beta1^t) ;  v_hat = v_t / (1 - beta2^t)
        W -= lr * m_hat / (sqrt(v_hat) + eps)

    Defaults are the paper's: beta1=0.9, beta2=0.999, eps=1e-8.
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        self.lr = _check_lr(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0                       # number of steps taken
        self._state = {}                 # id(layer) -> (m_w, v_w, m_b, v_b)

    def _state_for(self, layer):
        key = id(layer)
        state = self._state.get(key)
        if state is None or _shape(state[0]) != _shape(layer.W):
            state = (_zeros_like(layer.W), _zeros_like(layer.W),
                     _zeros_like_vec(layer.b), _zeros_like_vec(layer.b))
            self._state[key] = state
        return state

    def step(self, layers, lr=None):
        """Apply one Adam update to every trainable layer in ``layers``."""
        lr = _check_lr(self.lr if lr is None else lr)
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t   # bias-correction denominators
        bc2 = 1.0 - self.beta2 ** self.t
        b1, b2, eps = self.beta1, self.beta2, self.eps
        for layer in layers:
            if not _is_trainable(layer):
                continue
            m_w, v_w, m_b, v_b = self._state_for(layer)
            gw, gb = _grad_w(layer), _grad_b(layer)
            m_w = _map2(m_w, gw, lambda m, g: b1 * m + (1.0 - b1) * g)
            v_w = _map2(v_w, gw, lambda v, g: b2 * v + (1.0 - b2) * g * g)
            upd_w = _map2(
                m_w, v_w,
                lambda m, v: lr * (m / bc1) / (math.sqrt(v / bc2) + eps))
            layer.W = _map2(layer.W, upd_w, lambda w, u: w - u)
            m_b = [b1 * m + (1.0 - b1) * g
                   for m, g in zip(m_b, gb)]
            v_b = [b2 * v + (1.0 - b2) * g * g
                   for v, g in zip(v_b, gb)]
            layer.b = [b - lr * (m / bc1) / (math.sqrt(v / bc2) + eps)
                       for b, m, v in zip(layer.b, m_b, v_b)]
            self._state[id(layer)] = (m_w, v_w, m_b, v_b)

    def reset(self):
        """Forget all moment estimates and restart the step counter."""
        self.t = 0
        self._state.clear()


class RMSprop:
    """RMSprop (Hinton, lecture 6e): scale the step by a decaying
    average of the squared gradient.

        cache_t = rho * cache + (1 - rho) * g^2
        W -= lr * g / (sqrt(cache_t) + eps)

    A large recent gradient shrinks the next step for that weight;
    a quiet weight gets a larger step. Defaults: rho=0.9, eps=1e-8.
    """

    def __init__(self, lr=0.001, rho=0.9, eps=1e-8):
        if not 0.0 <= rho < 1.0:
            raise ValueError(f"rho must be in [0, 1), got {rho}")
        self.lr = _check_lr(lr)
        self.rho = rho
        self.eps = eps
        self._state = {}                 # id(layer) -> (cache_w, cache_b)

    def _state_for(self, layer):
        key = id(layer)
        state = self._state.get(key)
        if state is None or _shape(state[0]) != _shape(layer.W):
            state = (_zeros_like(layer.W), _zeros_like_vec(layer.b))
            self._state[key] = state
        return state

    def step(self, layers, lr=None):
        """Apply one RMSprop update to every trainable layer."""
        lr = _check_lr(self.lr if lr is None else lr)
        rho, eps = self.rho, self.eps
        for layer in layers:
            if not _is_trainable(layer):
                continue
            cache_w, cache_b = self._state_for(layer)
            gw, gb = _grad_w(layer), _grad_b(layer)
            cache_w = _map2(cache_w, gw,
                            lambda c, g: rho * c + (1.0 - rho) * g * g)
            upd_w = _map2(cache_w, gw,
                          lambda c, g: lr * g / (math.sqrt(c) + eps))
            layer.W = _map2(layer.W, upd_w, lambda w, u: w - u)
            cache_b = [rho * c + (1.0 - rho) * g * g
                       for c, g in zip(cache_b, gb)]
            layer.b = [b - lr * g / (math.sqrt(c) + eps)
                       for b, g, c in zip(layer.b, gb, cache_b)]
            self._state[id(layer)] = (cache_w, cache_b)

    def reset(self):
        """Forget all squared-gradient caches."""
        self._state.clear()


# ---------------------------------------------------------------------------
# Learning-rate schedules -- queried once per epoch: sched.get_lr(epoch)
# ---------------------------------------------------------------------------

class StepDecay:
    """Drop the learning rate by ``factor`` every ``drop_every`` epochs.

    ``lr(epoch) = lr0 * factor ** (epoch // drop_every)``

    Epochs are 0-based: with lr0=0.1, drop_every=10, factor=0.5 the
    rate is 0.1 for epochs 0-9, 0.05 for 10-19, 0.025 for 20-29...
    """

    def __init__(self, lr0, drop_every, factor=0.5):
        if drop_every < 1:
            raise ValueError(f"drop_every must be >= 1, got {drop_every}")
        if not 0.0 < factor < 1.0:
            raise ValueError(f"factor must be in (0, 1), got {factor}")
        self.lr0 = _check_lr(lr0, 'lr0')
        self.drop_every = drop_every
        self.factor = factor

    def get_lr(self, epoch):
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        return self.lr0 * (self.factor ** (epoch // self.drop_every))

    def __call__(self, epoch):
        return self.get_lr(epoch)


class CosineAnnealing:
    """Cosine decay from ``lr0`` down to ``eta_min`` over ``T_max`` epochs.

    ``lr(t) = eta_min + 0.5 * (lr0 - eta_min) * (1 + cos(pi * t / T_max))``

    With ``warm_restarts=True`` the cycle repeats every ``T_max``
    epochs (SGDR, Loshchilov & Hutter 2016): at the start of each new
    cycle the rate jumps back to ``lr0``. With ``cycle_mult > 1`` each
    successive cycle is that many times longer than the previous one.
    """

    def __init__(self, lr0, T_max, eta_min=0.0, warm_restarts=False,
                 cycle_mult=1):
        if T_max < 1:
            raise ValueError(f"T_max must be >= 1, got {T_max}")
        if cycle_mult < 1:
            raise ValueError(f"cycle_mult must be >= 1, got {cycle_mult}")
        self.lr0 = _check_lr(lr0, 'lr0')
        self.T_max = T_max
        self.eta_min = eta_min
        self.warm_restarts = warm_restarts
        self.cycle_mult = cycle_mult

    def _position(self, epoch):
        """Return (t, T) = position inside the current cycle and its length."""
        if not self.warm_restarts:
            # Single cycle; epochs past T_max stay pinned at eta_min.
            return min(epoch, self.T_max), self.T_max
        T, start = self.T_max, 0
        while epoch >= start + T:
            start += T
            T *= self.cycle_mult
        return epoch - start, T

    def get_lr(self, epoch):
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        t, T = self._position(epoch)
        cosine = 0.5 * (1.0 + math.cos(math.pi * t / T))
        return self.eta_min + (self.lr0 - self.eta_min) * cosine

    def __call__(self, epoch):
        return self.get_lr(epoch)


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------

def global_grad_norm(layers):
    """L2 norm of all gradients across all trainable layers.

    Works for any weight shape, including Conv2D's 4-D kernels.
    """
    total = 0.0
    for layer in layers:
        if not _is_trainable(layer):
            continue
        total += _sum_sq(_grad_w(layer))
        total += sum(g * g for g in _grad_b(layer))
    return math.sqrt(total)


def clip_grad_norm(layers, max_norm):
    """Rescale gradients so their global L2 norm is at most ``max_norm``.

    If the norm is already <= ``max_norm`` nothing changes. Otherwise
    every gradient is multiplied by ``max_norm / norm``. Returns
    ``(norm_before, norm_after)`` so the caller can log it.
    """
    if max_norm <= 0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")
    norm_before = global_grad_norm(layers)
    if norm_before <= max_norm or norm_before == 0.0:
        return norm_before, norm_before
    scale = max_norm / norm_before
    for layer in layers:
        if not _is_trainable(layer):
            continue
        gw, gb = _grad_w(layer), _grad_b(layer)
        _scale_in_place(gw, scale)
        for j in range(len(gb)):
            gb[j] *= scale
    return norm_before, global_grad_norm(layers)


def _scale_in_place(struct, scale):
    """Multiply every scalar in a nested gradient structure in place."""
    for i, v in enumerate(struct):
        if isinstance(v, list):
            _scale_in_place(v, scale)
        else:
            struct[i] = v * scale


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Stop training when a monitored metric stops improving.

    ``mode="min"`` (default) watches a loss: lower is better.
    ``mode="max"`` watches a score such as accuracy: higher is better.
    An improvement only counts if it beats the best value by more than
    ``min_delta``. After ``patience`` consecutive epochs without such
    an improvement, :meth:`update` reports that training should stop.

    Attributes after use: ``best_value``, ``best_epoch``,
    ``stopped_epoch`` (None until stopping triggers) and
    ``should_stop``.
    """

    def __init__(self, patience, min_delta=0.0, mode="min"):
        if patience < 1:
            raise ValueError(f"patience must be >= 1, got {patience}")
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_value = None
        self.best_epoch = None
        self.stopped_epoch = None
        self.should_stop = False
        self._bad_epochs = 0

    def _is_better(self, value):
        if self.best_value is None:
            return True
        if self.mode == "min":
            return value < self.best_value - self.min_delta
        return value > self.best_value + self.min_delta

    def update(self, value, epoch):
        """Feed one epoch's metric. Returns True when training should stop."""
        if self.should_stop:
            return True
        if self._is_better(value):
            self.best_value = value
            self.best_epoch = epoch
            self._bad_epochs = 0
        else:
            self._bad_epochs += 1
            if self._bad_epochs >= self.patience:
                self.should_stop = True
                self.stopped_epoch = epoch
        return self.should_stop

    def reset(self):
        """Forget all history (e.g. when starting a fresh training run)."""
        self.best_value = None
        self.best_epoch = None
        self.stopped_epoch = None
        self.should_stop = False
        self._bad_epochs = 0


# ---------------------------------------------------------------------------
# AdamW and Muon -- appended 2026-12-02 (workstream 5)
#
# NOTE: these two optimisers were appended after the rest of the file;
# they are listed in the module docstring above and added to __all__
# just below.
# ---------------------------------------------------------------------------

__all__ += ["AdamW", "Muon", "newton_schulz_orthogonalize"]


class AdamW:
    """AdamW (Loshchilov & Hutter, 2017): Adam with *decoupled* weight decay.

    Identical to :class:`Adam` except for one line: the weight decay is
    applied to the parameters themselves, not folded into the gradient::

        W -= lr * weight_decay * W          # decoupled decay, first
        W -= lr * m_hat / (sqrt(v_hat) + eps)   # then the Adam step

    Folding decay into the gradient (the classic "L2 regularisation"
    way) makes the decay get rescaled by ``1 / sqrt(v_hat)`` -- weights
    with large gradients get decayed less, which is not what "decay"
    means. Decoupled decay shrinks every weight by the same factor
    ``(1 - lr * weight_decay)`` per step, whatever its gradient is.

    With ``weight_decay=0`` this is exactly Adam: same moments, same
    update, same trajectory. Biases are never decayed (standard
    practice: decay applies to weights only).
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8,
                 weight_decay=0.01):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        if weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be >= 0, got {weight_decay}")
        self.lr = _check_lr(lr)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0                       # number of steps taken
        self._state = {}                 # id(layer) -> (m_w, v_w, m_b, v_b)

    def _state_for(self, layer):
        key = id(layer)
        state = self._state.get(key)
        if state is None or _shape(state[0]) != _shape(layer.W):
            state = (_zeros_like(layer.W), _zeros_like(layer.W),
                     _zeros_like_vec(layer.b), _zeros_like_vec(layer.b))
            self._state[key] = state
        return state

    def step(self, layers, lr=None):
        """Apply one AdamW update to every trainable layer in ``layers``."""
        lr = _check_lr(self.lr if lr is None else lr)
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t   # bias-correction denominators
        bc2 = 1.0 - self.beta2 ** self.t
        b1, b2, eps, wd = self.beta1, self.beta2, self.eps, self.weight_decay
        for layer in layers:
            if not _is_trainable(layer):
                continue
            m_w, v_w, m_b, v_b = self._state_for(layer)
            gw, gb = _grad_w(layer), _grad_b(layer)
            # Decoupled decay: shrink the weights directly, before the
            # adaptive step. Biases are left alone.
            if wd != 0.0:
                layer.W = _map_scalar(layer.W, lambda w: w - lr * wd * w)
            m_w = _map2(m_w, gw, lambda m, g: b1 * m + (1.0 - b1) * g)
            v_w = _map2(v_w, gw, lambda v, g: b2 * v + (1.0 - b2) * g * g)
            upd_w = _map2(
                m_w, v_w,
                lambda m, v: lr * (m / bc1) / (math.sqrt(v / bc2) + eps))
            layer.W = _map2(layer.W, upd_w, lambda w, u: w - u)
            m_b = [b1 * m + (1.0 - b1) * g
                   for m, g in zip(m_b, gb)]
            v_b = [b2 * v + (1.0 - b2) * g * g
                   for v, g in zip(v_b, gb)]
            layer.b = [b - lr * (m / bc1) / (math.sqrt(v / bc2) + eps)
                       for b, m, v in zip(layer.b, m_b, v_b)]
            self._state[id(layer)] = (m_w, v_w, m_b, v_b)

    def reset(self):
        """Forget all moment estimates and restart the step counter."""
        self.t = 0
        self._state.clear()


# ---------------------------------------------------------------------------
# Small dense-matrix helpers for Newton-Schulz (plain lists, no numpy)
# ---------------------------------------------------------------------------

def _is_matrix(struct):
    """True if ``struct`` is a 2-D matrix: a non-empty list of lists of
    scalars. Vectors (list of scalars) and deeper nests return False."""
    if not isinstance(struct, list) or not struct:
        return False
    row0 = struct[0]
    if not isinstance(row0, list) or not row0:
        return False
    return not isinstance(row0[0], list)


def _matmul(A, B):
    """Multiply matrix A (m x k) by matrix B (k x n) -> matrix (m x n)."""
    m, k = len(A), len(A[0])
    n = len(B[0])
    out = [[0.0] * n for _ in range(m)]
    for i in range(m):
        Ai, outi = A[i], out[i]
        for p in range(k):
            a = Ai[p]
            if a == 0.0:
                continue
            Bp = B[p]
            for j in range(n):
                outi[j] += a * Bp[j]
    return out


def _transpose(A):
    """Transpose a matrix."""
    return [list(row) for row in zip(*A)]


def _frobenius_norm(A):
    """sqrt(sum of squares of all entries)."""
    return math.sqrt(sum(v * v for row in A for v in row))


def newton_schulz_orthogonalize(G, steps=5):
    """Orthogonalize a 2-D matrix with Newton-Schulz iteration.

    Returns the semi-orthogonal matrix closest to ``G`` (the polar
    factor ``U`` of ``G``): for a tall matrix (m > n) the columns are
    orthonormal (``U^T U = I``); for a wide one (m <= n) the rows are
    (``U U^T = I``). The iteration is the quintic Newton-Schulz step
    ``X <- X (15I - 10A + 3A^2) / 8`` with ``A = X X^T``, run on the
    matrix normalised by its Frobenius norm so its spectral norm is at
    most 1, which is what the iteration needs to converge. Five steps
    are the standard choice and already land within ~1e-3 of
    orthogonal for a reasonably conditioned matrix.

    Coefficient choice, stated plainly because it differs from the
    Muon reference implementation: Muon's original quintic uses
    (3.4445, -4.7750, 2.0315), coefficients fitted to maximise the
    slope at zero for fast early progress. That polynomial has no
    fixed point at 1 (it maps 1 -> 0.701), so its singular values
    oscillate around 0.7-1.1 and never settle -- measured here on a
    random 4x3 matrix, max |U^T U - I| = 0.26 after 5 steps (the
    matrix/seed for that measurement was not recorded, so the
    exact 0.26 cannot be reproduced from this docstring alone and
    was not re-measured in the 2026-12-21 docstring audit; treat
    it as an observed example, not a bound). This
    implementation instead uses the convergent quintic (15, -10, 3)/8,
    whose polynomial satisfies p(1) = 1 and p'(1) = 0, so it genuinely
    converges to the polar factor: same (unrecorded) matrix,
    max |U^T U - I| < 1e-3 after 5 steps. The optimizer behaviour
    is otherwise identical to Muon (same momentum, same
    0.2 * sqrt(max(m, n)) scaling); only
    the orthogonalization is exact instead of approximate.

    A zero matrix has no direction to orthogonalize and is returned
    unchanged. The result is scale-invariant: orthogonalizing ``G``
    and ``c * G`` (c > 0) gives the same matrix. Very small singular
    values (below ~0.05 after normalisation) need more than 5 steps
    to reach 1, so near-orthogonality assumes a reasonably
    conditioned input -- pass ``steps`` higher for ill-conditioned
    matrices.
    """
    if not _is_matrix(G):
        raise ValueError(
            "newton_schulz_orthogonalize expects a 2-D matrix, got "
            f"shape {_shape(G)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    m, n = len(G), len(G[0])
    # Work on the smaller side: a tall matrix is orthogonalized as its
    # transpose, then transposed back.
    transposed = m > n
    X = _transpose(G) if transposed else [row[:] for row in G]
    norm = _frobenius_norm(X)
    if norm == 0.0:
        return [row[:] for row in G]
    X = [[v / (norm + 1e-7) for v in row] for row in X]
    # Convergent quintic Newton-Schulz coefficients (15, -10, 3) / 8;
    # see the docstring for why these replace Muon's (3.4445, -4.7750,
    # 2.0315). a + b + c = 1 and a + 3b + 5c = 0, i.e. p(1) = 1,
    # p'(1) = 0: singular values converge to 1 instead of oscillating.
    a, b, c = 15.0 / 8.0, -10.0 / 8.0, 3.0 / 8.0
    for _ in range(steps):
        A = _matmul(X, _transpose(X))
        A2 = _matmul(A, A)
        B = [[b * a_ij + c * a2_ij for a_ij, a2_ij in zip(row_a, row_a2)]
             for row_a, row_a2 in zip(A, A2)]
        BX = _matmul(B, X)
        X = [[a * x_ij + bx_ij for x_ij, bx_ij in zip(row_x, row_bx)]
             for row_x, row_bx in zip(X, BX)]
    if transposed:
        X = _transpose(X)
    return X


class Muon:
    """Muon (Liu et al., 2024; popularised by Keller Jordan's
    Modded-NanoGPT): momentum plus Newton-Schulz orthogonalization.

    For a 2-D weight matrix ``W`` (m x n) the update is::

        buf = momentum * buf + g
        upd = g + momentum * buf        # Nesterov look-ahead (default)
        upd = newton_schulz_orthogonalize(upd)   # 5 NS steps
        upd *= 0.2 * sqrt(max(m, n))    # shape-independent RMS scale
        W -= lr * upd

    Orthogonalizing the update makes every singular direction move by
    the same amount, so the step size no longer depends on the
    gradient's scale or on the layer's shape -- that is why Muon's
    learning rate (default 0.02) is much larger than Adam's and why a
    fixed-size update orbits rather than settles exactly on a
    quadratic minimum: on the ill-conditioned bowl Muon gets close
    fast but plateaus at a small nonzero loss set by ``lr``. Use a
    learning-rate schedule (e.g. :class:`CosineAnnealing`) to decay
    ``lr`` if an exact minimum is needed.

    1-D parameters (biases) and anything that is not a 2-D matrix
    (e.g. a Conv2D 4-D kernel) cannot be orthogonalized, so they get
    a plain Adam-style update with the same ``beta1``/``beta2``/``eps``
    -- the Modded-NanoGPT recipe, where Muon handles hidden matrices
    and AdamW handles everything else. ``weight_decay``, when nonzero,
    is applied decoupled (AdamW-style) to the weights only.
    """

    def __init__(self, lr=0.02, momentum=0.95, beta2=0.999, eps=1e-8,
                 weight_decay=0.0, nesterov=True, ns_steps=5):
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        if weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be >= 0, got {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        self.lr = _check_lr(lr)
        self.momentum = momentum
        self.beta1 = momentum      # Adam moments reuse these names
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.ns_steps = ns_steps
        self.t = 0                       # number of steps taken
        # id(layer) -> (buf_w, m_w, v_w, m_b, v_b); m_w/v_w are only
        # used for non-matrix weights, buf_w only for 2-D matrices.
        self._state = {}

    def _state_for(self, layer):
        key = id(layer)
        state = self._state.get(key)
        if state is None or _shape(state[0]) != _shape(layer.W):
            state = (_zeros_like(layer.W), _zeros_like(layer.W),
                     _zeros_like(layer.W),
                     _zeros_like_vec(layer.b), _zeros_like_vec(layer.b))
            self._state[key] = state
        return state

    def _adam_update_vec(self, m, v, g, lr, bc1, bc2):
        """One bias-corrected Adam step for a flat list; returns
        ``(new_m, new_v, new_values_delta)`` -- the caller subtracts
        the delta. Kept separate so the bias path stays readable."""
        b1, b2, eps = self.beta1, self.beta2, self.eps
        m = [b1 * mi + (1.0 - b1) * gi for mi, gi in zip(m, g)]
        v = [b2 * vi + (1.0 - b2) * gi * gi for vi, gi in zip(v, g)]
        delta = [lr * (mi / bc1) / (math.sqrt(vi / bc2) + eps)
                 for mi, vi in zip(m, v)]
        return m, v, delta

    def step(self, layers, lr=None):
        """Apply one Muon update to every trainable layer in ``layers``."""
        lr = _check_lr(self.lr if lr is None else lr)
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t   # bias-correction denominators
        bc2 = 1.0 - self.beta2 ** self.t
        mom, wd = self.momentum, self.weight_decay
        for layer in layers:
            if not _is_trainable(layer):
                continue
            buf_w, m_w, v_w, m_b, v_b = self._state_for(layer)
            gw, gb = _grad_w(layer), _grad_b(layer)
            # Decoupled weight decay on the weights only, as in AdamW.
            if wd != 0.0:
                layer.W = _map_scalar(layer.W, lambda w: w - lr * wd * w)
            if _is_matrix(layer.W):
                # --- Muon path: momentum + Newton-Schulz, 2-D only ---
                buf_w = _map2(buf_w, gw, lambda b, g: mom * b + g)
                if self.nesterov:
                    upd = _map2(gw, buf_w, lambda g, b: g + mom * b)
                else:
                    upd = buf_w
                upd = newton_schulz_orthogonalize(upd, steps=self.ns_steps)
                scale = 0.2 * math.sqrt(max(len(upd), len(upd[0])))
                layer.W = _map2(
                    layer.W, upd, lambda w, u: w - lr * scale * u)
            else:
                # --- Adam-style fallback for non-matrix weights ---
                m_w = _map2(m_w, gw,
                            lambda m, g: self.beta1 * m
                            + (1.0 - self.beta1) * g)
                v_w = _map2(v_w, gw,
                            lambda v, g: self.beta2 * v
                            + (1.0 - self.beta2) * g * g)
                upd_w = _map2(
                    m_w, v_w,
                    lambda m, v: lr * (m / bc1)
                    / (math.sqrt(v / bc2) + self.eps))
                layer.W = _map2(layer.W, upd_w, lambda w, u: w - u)
            # --- Biases: always the Adam-style update ---
            m_b, v_b, delta_b = self._adam_update_vec(
                m_b, v_b, gb, lr, bc1, bc2)
            layer.b = [b - d for b, d in zip(layer.b, delta_b)]
            self._state[id(layer)] = (buf_w, m_w, v_w, m_b, v_b)

    def reset(self):
        """Forget all momentum buffers and Adam moments."""
        self.t = 0
        self._state.clear()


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
