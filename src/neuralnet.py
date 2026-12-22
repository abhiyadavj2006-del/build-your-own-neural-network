"""
neuralnet.py -- a neural network built ENTIRELY from scratch.

No numpy, no torch, no sklearn. Only the Python standard library.
Every matrix is a plain list of lists, every gradient is derived by hand.

What is inside
--------------
* Matrix helpers  -- matmul, transpose, matvec, outer product
* Dense layers   -- a fully-connected layer:  y = W . x + b
* Activations    -- sigmoid, tanh, ReLU, softmax (+ their derivatives)
* Losses         -- mean-squared error, binary cross-entropy, cross-entropy
* NeuralNetwork  -- stacks layers, runs a forward pass, backpropagates
                   the error (chain rule) and updates weights with SGD

The maths, in one paragraph
---------------------------
A forward pass pushes an input x through the layers: each Dense layer
computes z = W.x + b and an activation turns z into a = f(z).
The loss L measures how wrong the final answer is.
Backpropagation applies the chain rule backwards: for the last layer we
know dL/dz directly (for sigmoid + binary cross-entropy it is simply
a - y; for softmax + cross-entropy it is p - y), and every earlier
layer gets its gradient from the layer after it:
    dL/dW = (dL/dz) (x)^T ,   dL/db = dL/dz ,   dL/dx = W^T . (dL/dz)
Then SGD nudges every weight a small step downhill:
    W = W - lr * dL/dW
Repeat thousands of times and the network learns.
"""

import math
import random

# ---------------------------------------------------------------------------
# Matrix helpers (plain Python lists)
# ---------------------------------------------------------------------------

def matmul(A, B):
    """Multiply matrix A (m x k) by matrix B (k x n) -> matrix (m x n)."""
    if not A or not B or not A[0] or not B[0]:
        raise ValueError("matmul: matrices must be non-empty")
    m, k = len(A), len(A[0])
    k2, n = len(B), len(B[0])
    if any(len(row) != k for row in A) or any(len(row) != n for row in B):
        raise ValueError("matmul: ragged matrix (rows differ in length)")
    if k != k2:
        raise ValueError(f"matmul: inner sizes differ ({k} != {k2})")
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


def transpose(A):
    """Transpose a matrix."""
    if A and any(len(row) != len(A[0]) for row in A):
        raise ValueError("transpose: ragged matrix (rows differ in length)")
    return [list(row) for row in zip(*A)]


def matvec(M, v):
    """Multiply matrix M (m x n) by vector v (n) -> vector (m)."""
    if M and any(len(row) != len(v) for row in M):
        raise ValueError(
            f"matvec: matrix expects {len(M[0])} inputs, got {len(v)}")
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def vecmat(v, M):
    """Multiply row vector v (m) by matrix M (m x n) -> vector (n).

    This is v^T . M, used to push a gradient back through a Dense layer.
    """
    if not M:
        raise ValueError("vecmat: matrix must be non-empty")
    if len(v) != len(M):
        raise ValueError(
            f"vecmat: vector has {len(v)} entries, matrix has "
            f"{len(M)} rows")
    n = len(M[0])
    return [sum(v[i] * M[i][j] for i in range(len(v))) for j in range(n)]


def outer(a, b):
    """Outer product of vectors a (m) and b (n) -> matrix (m x n)."""
    return [[x * y for y in b] for x in a]


def vec_add(a, b):
    """Element-wise addition of two vectors."""
    if len(a) != len(b):
        raise ValueError(
            f"vec_add: lengths differ ({len(a)} != {len(b)})")
    return [x + y for x, y in zip(a, b)]


def vec_sub(a, b):
    """Element-wise subtraction of two vectors."""
    if len(a) != len(b):
        raise ValueError(
            f"vec_sub: lengths differ ({len(a)} != {len(b)})")
    return [x - y for x, y in zip(a, b)]


def vec_scale(a, s):
    """Multiply every element of a vector by a scalar."""
    return [x * s for x in a]


# ---------------------------------------------------------------------------
# Activations (value + derivative, both written in terms of the output a)
# ---------------------------------------------------------------------------

def sigmoid(x):
    """Squashes a number into (0, 1). Used for binary outputs."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def sigmoid_deriv(a):
    """d(sigmoid)/dz written with the output a = sigmoid(z): a * (1 - a)."""
    return a * (1.0 - a)


def tanh(x):
    """Squashes a number into (-1, 1). Zero-centred, so often better hidden."""
    return math.tanh(x)


def tanh_deriv(a):
    """d(tanh)/dz with a = tanh(z): 1 - a^2."""
    return 1.0 - a * a


def relu(x):
    """max(0, x). Simple, fast, the default hidden activation today."""
    return x if x > 0.0 else 0.0


def relu_deriv(a):
    """d(ReLU)/dz: 1 if the neuron fired (a > 0), else 0."""
    return 1.0 if a > 0.0 else 0.0


def linear(x):
    """Identity: the output is the input. Used for regression outputs."""
    return x


def linear_deriv(a):
    """d(linear)/dz is 1 everywhere."""
    return 1.0


def softmax(z):
    """Turns raw scores into probabilities that sum to 1 (multi-class out)."""
    if not z:
        raise ValueError("softmax: input must be non-empty")
    m = max(z)
    exps = [math.exp(v - m) for v in z]  # subtract max: avoids overflow
    total = sum(exps)
    return [e / total for e in exps]


# name -> (function, derivative). Softmax has no element-wise derivative:
# it is always paired with cross-entropy, whose gradient is simply p - y.
ACTIVATIONS = {
    "sigmoid": (sigmoid, sigmoid_deriv),
    "tanh": (tanh, tanh_deriv),
    "relu": (relu, relu_deriv),
    "softmax": (softmax, None),
    "linear": (linear, linear_deriv),
}


def apply_activation(values, name):
    """Apply an activation element-wise (softmax is applied as a whole)."""
    if name == "softmax":
        return softmax(values)
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation: {name}")
    fn, _ = ACTIVATIONS[name]
    return [fn(v) for v in values]


def apply_activation_deriv(outputs, name):
    """Derivative of an activation, evaluated at its outputs."""
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation: {name}")
    _, deriv = ACTIVATIONS[name]
    if deriv is None:
        raise ValueError("softmax has no element-wise derivative; "
                         "pair it with cross-entropy instead")
    return [deriv(a) for a in outputs]


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def _check_pair(pred, true, where):
    if len(pred) != len(true):
        raise ValueError(
            f"{where}: pred has {len(pred)} entries, true has "
            f"{len(true)} -- they must match")
    if not true:
        raise ValueError(f"{where}: pred/true must be non-empty")


def mse_loss(pred, true):
    """Mean squared error: average of (pred - true)^2."""
    _check_pair(pred, true, "mse_loss")
    return sum((p - t) ** 2 for p, t in zip(pred, true)) / len(true)


def mse_grad(pred, true):
    """d(MSE)/d(pred): 2 * (pred - true) / n."""
    _check_pair(pred, true, "mse_grad")
    n = len(true)
    return [2.0 * (p - t) / n for p, t in zip(pred, true)]


def binary_cross_entropy(pred, true):
    """BCE for one binary output. pred must be a sigmoid probability."""
    _check_pair(pred, true, "binary_cross_entropy")
    eps = 1e-15
    p = min(max(pred[0], eps), 1.0 - eps)
    y = true[0]
    return -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))


def binary_cross_entropy_grad(pred, true):
    """d(BCE)/dz for sigmoid + BCE combined: simply pred - true.

    The division by pred*(1-pred) from dL/d(pred) cancels exactly with
    the sigmoid derivative, which is why this pair is so convenient.
    """
    _check_pair(pred, true, "binary_cross_entropy_grad")
    return [pred[0] - true[0]]


def cross_entropy_loss(pred, true):
    """Cross-entropy for one-hot targets. pred must be softmax probs."""
    _check_pair(pred, true, "cross_entropy_loss")
    eps = 1e-15
    return -sum(t * math.log(min(max(p, eps), 1.0)) for p, t in zip(pred, true))


def cross_entropy_grad(pred, true):
    """d(CE)/dz for softmax + cross-entropy combined: pred - true."""
    _check_pair(pred, true, "cross_entropy_grad")
    return [p - t for p, t in zip(pred, true)]


LOSSES = {
    "mse": (mse_loss, mse_grad, False),
    "bce": (binary_cross_entropy, binary_cross_entropy_grad, True),
    "ce": (cross_entropy_loss, cross_entropy_grad, True),
}
# The third item says whether the gradient is already dL/dz (combined
# with the output activation) -- if True, backprop skips the last
# activation layer, because its derivative is already folded in.


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class Dense:
    """A fully-connected layer:  z = W . x + b.

    W is a list of rows, one per output neuron, each row holding the
    weights from every input. Gradients are ACCUMULATED into grad_w /
    grad_b by backward() and applied later by step(), so a whole
    mini-batch can contribute before any weight moves.
    """

    def __init__(self, in_size, out_size, rng, init="xavier"):
        if (not isinstance(in_size, int) or isinstance(in_size, bool)
                or not isinstance(out_size, int)
                or isinstance(out_size, bool)
                or in_size < 1 or out_size < 1):
            raise ValueError(
                f"Dense: in_size/out_size must be positive integers, "
                f"got in_size={in_size!r} out_size={out_size!r}")
        self.in_size = in_size
        self.out_size = out_size
        if init == "he":  # good for ReLU: variance 2 / fan_in
            limit = math.sqrt(2.0 / in_size)
        else:             # Xavier/Glorot: good for tanh / sigmoid
            limit = math.sqrt(6.0 / (in_size + out_size))
        self.W = [[rng.uniform(-limit, limit) for _ in range(in_size)]
                  for _ in range(out_size)]
        self.b = [0.0] * out_size
        self.grad_w = [[0.0] * in_size for _ in range(out_size)]
        self.grad_b = [0.0] * out_size
        self.input = None

    def forward(self, x):
        self.input = list(x)
        return vec_add(matvec(self.W, x), self.b)

    def backward(self, grad_z):
        """Accumulate gradients; return dL/dx for the previous layer."""
        # dL/dW = grad_z (outer) input ; dL/db = grad_z
        for i in range(self.out_size):
            g = grad_z[i]
            gw_row = self.grad_w[i]
            for j in range(self.in_size):
                gw_row[j] += g * self.input[j]
            self.grad_b[i] += g
        # dL/dx = W^T . grad_z
        return vecmat(grad_z, self.W)

    def zero_grad(self):
        for i in range(self.out_size):
            for j in range(self.in_size):
                self.grad_w[i][j] = 0.0
            self.grad_b[i] = 0.0

    def step(self, lr):
        """SGD update: W -= lr * grad_w, b -= lr * grad_b."""
        for i in range(self.out_size):
            for j in range(self.in_size):
                self.W[i][j] -= lr * self.grad_w[i][j]
            self.b[i] -= lr * self.grad_b[i]


class Activation:
    """An element-wise activation layer (sigmoid / tanh / relu / softmax)."""

    def __init__(self, name):
        if name not in ACTIVATIONS:
            raise ValueError(f"unknown activation: {name}")
        self.name = name
        self.output = None

    def forward(self, z):
        self.output = apply_activation(z, self.name)
        return list(self.output)

    def backward(self, grad_a):
        """dL/dz = dL/da * f'(z), with f' evaluated at the output."""
        deriv = apply_activation_deriv(self.output, self.name)
        return [g * d for g, d in zip(grad_a, deriv)]


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------

class NeuralNetwork:
    """A feed-forward network built from Dense + Activation layers.

    Example -- XOR:  NeuralNetwork([2, 4, 1], hidden="tanh",
                                   output="sigmoid", loss="bce")
    Example -- Iris: NeuralNetwork([4, 10, 3], hidden="relu",
                                   output="softmax", loss="ce")
    """

    def __init__(self, layer_sizes, hidden="tanh", output="sigmoid",
                 loss="bce", seed=42):
        if len(layer_sizes) < 2:
            raise ValueError("need at least input and output sizes")
        if any(not isinstance(s, int) or isinstance(s, bool) or s < 1
               for s in layer_sizes):
            raise ValueError(
                f"layer_sizes must be positive integers, "
                f"got {list(layer_sizes)!r}")
        if loss not in LOSSES:
            raise ValueError(f"unknown loss: {loss}")
        if output == "softmax" and loss != "ce":
            raise ValueError("softmax output must be paired with loss='ce'")
        if output == "sigmoid" and loss == "ce":
            raise ValueError("sigmoid output cannot be paired with loss='ce'")

        self.layer_sizes = list(layer_sizes)
        self.loss = loss
        self.rng = random.Random(seed)
        self.layers = []
        init = "he" if hidden == "relu" else "xavier"
        for i in range(len(layer_sizes) - 1):
            is_last = (i == len(layer_sizes) - 2)
            self.layers.append(
                Dense(layer_sizes[i], layer_sizes[i + 1], self.rng,
                      init=init if not is_last else "xavier"))
            self.layers.append(Activation(output if is_last else hidden))

    # -- forward ------------------------------------------------------------
    def forward(self, x):
        out = list(x)
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict_proba(self, x):
        """Raw network output (a probability for sigmoid/softmax nets)."""
        return self.forward(x)

    def predict(self, x):
        """Class prediction: threshold 0.5 for one output, argmax otherwise."""
        out = self.forward(x)
        if len(out) == 1:
            return 1 if out[0] >= 0.5 else 0
        return max(range(len(out)), key=lambda i: out[i])

    # -- backward -----------------------------------------------------------
    def backward(self, grad):
        """Push a gradient back through every layer (chain rule)."""
        _, _, combined = LOSSES[self.loss]
        layers = list(reversed(self.layers))
        if combined:
            # grad is already dL/dz for the output layer: skip the final
            # activation layer, its derivative is folded into the loss.
            layers = layers[1:]
        for layer in layers:
            if isinstance(layer, Dense):
                grad = layer.backward(grad)
            else:
                grad = layer.backward(grad)
        return grad

    def zero_grad(self):
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.zero_grad()

    def step(self, lr):
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.step(lr)

    def loss_value(self, pred, true):
        fn, _, _ = LOSSES[self.loss]
        return fn(pred, true)

    def loss_grad(self, pred, true):
        _, grad_fn, _ = LOSSES[self.loss]
        return grad_fn(pred, true)

    # -- training -----------------------------------------------------------
    def fit(self, X, y, epochs=1000, lr=0.1, batch_size=None,
            log_every=0, verbose=True):
        """Train with mini-batch SGD.

        X: list of input vectors, y: list of target vectors (one-hot for
        multi-class, [0]/[1] for binary). Returns a list of per-epoch
        average losses. batch_size=None means full-batch.
        """
        n = len(X)
        if n == 0:
            raise ValueError("fit: X is empty -- nothing to train on")
        if len(y) != n:
            raise ValueError(
                f"fit: X has {n} samples but y has {len(y)} -- "
                "they must match")
        if epochs < 0:
            raise ValueError(f"fit: epochs must be >= 0, got {epochs}")
        if lr < 0:
            raise ValueError(
                f"fit: lr must be >= 0, got {lr} (a negative lr "
                "trains uphill, away from the answer)")
        if batch_size is not None and batch_size < 1:
            raise ValueError(
                f"fit: batch_size must be >= 1, got {batch_size}")
        if batch_size is None or batch_size > n:
            batch_size = n
        history = []
        for epoch in range(1, epochs + 1):
            idx = list(range(n))
            self.rng.shuffle(idx)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                batch = idx[start:start + batch_size]
                self.zero_grad()
                batch_loss = 0.0
                for i in batch:
                    out = self.forward(X[i])
                    batch_loss += self.loss_value(out, y[i])
                    grad = self.loss_grad(out, y[i])
                    self.backward(grad)
                # average the accumulated gradient over the batch
                self.step(lr / len(batch))
                epoch_loss += batch_loss
            epoch_loss /= n
            history.append(epoch_loss)
            if verbose and log_every and epoch % log_every == 0:
                print(f"  epoch {epoch:6d}  loss {epoch_loss:.6f}")
        return history

    def accuracy(self, X, y):
        """Fraction of samples predicted correctly (y = class labels)."""
        if len(X) != len(y):
            raise ValueError(
                f"accuracy: X has {len(X)} samples but y has "
                f"{len(y)} -- they must match")
        correct = sum(1 for x, t in zip(X, y) if self.predict(x) == t)
        return correct / len(y) if y else 0.0

    def summary(self):
        """A readable description of the architecture."""
        lines = [f"NeuralNetwork {self.layer_sizes}  loss={self.loss}"]
        for layer in self.layers:
            if isinstance(layer, Dense):
                lines.append(
                    f"  Dense {layer.in_size} -> {layer.out_size} "
                    f"({layer.in_size * layer.out_size} weights + "
                    f"{layer.out_size} biases)")
            else:
                lines.append(f"  Activation({layer.name})")
        total = sum(l.in_size * l.out_size + l.out_size
                    for l in self.layers if isinstance(l, Dense))
        lines.append(f"  Total trainable parameters: {total}")
        return "\n".join(lines)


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
