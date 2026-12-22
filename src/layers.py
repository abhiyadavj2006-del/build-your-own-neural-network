"""
layers.py -- advanced layers for the from-scratch neural network.

Same rules as neuralnet.py: standard library only, plain lists of lists,
every gradient derived by hand. Every layer follows the Dense convention:

    forward(x)    -> output (and caches whatever backward() needs)
    backward(d)   -> dL/dx, accumulating gradients into grad_* attributes
    zero_grad()   -> reset the accumulated gradients
    step(lr)      -> one SGD update

Layers
------
* Conv2D        -- 2D convolution, multi-channel, stride + "valid"/"same"
* MaxPool2D     -- max pooling, gradient routed to the argmax position
* BatchNorm     -- per-feature normalisation over a batch, train/eval modes
* Dropout       -- inverted dropout, gradient only through kept units
* ResidualBlock -- Dense -> activation -> Dense -> add(input), the skip
                   connection carries the gradient straight through
"""

import math
import random

try:
    from neuralnet import (Dense, apply_activation, apply_activation_deriv,
                           matvec, vecmat, outer, vec_add)
except ImportError:  # imported as part of the src package
    from .neuralnet import (Dense, apply_activation, apply_activation_deriv,
                            matvec, vecmat, outer, vec_add)


# ---------------------------------------------------------------------------
# Small helpers for nested lists
# ---------------------------------------------------------------------------

def _zeros_like(struct):
    """A zero-filled copy of a nested list of numbers."""
    if isinstance(struct, list):
        return [_zeros_like(v) for v in struct]
    return 0.0


def _zeros_3d(c, h, w):
    return [[[0.0] * w for _ in range(h)] for _ in range(c)]


def _zeros_4d(a, b, c, d):
    return [[[[0.0] * d for _ in range(c)] for _ in range(b)]
            for _ in range(a)]


def _positive_int(value, where):
    if (not isinstance(value, int) or isinstance(value, bool)
            or value < 1):
        raise ValueError(
            f"{where} must be a positive integer, got {value!r}")
    return value


# ---------------------------------------------------------------------------
# Conv2D
# ---------------------------------------------------------------------------

class Conv2D:
    """2D convolution over a single sample.

    Input  x: [in_channels][height][width]
    Output y: [out_channels][out_h][out_w], where
        y[f][i][j] = b[f] + sum_{c,u,v} x[c][i*s+u][j*s+v] * W[f][c][u][v]

    padding "valid" means no padding; "same" pads with zeros so the
    output has ceil(H / stride) rows and ceil(W / stride) columns.
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding="valid", seed=42):
        if padding not in ("valid", "same"):
            raise ValueError(f"padding must be 'valid' or 'same', got {padding!r}")
        _positive_int(in_channels, "Conv2D: in_channels")
        _positive_int(out_channels, "Conv2D: out_channels")
        _positive_int(stride, "Conv2D: stride")
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        _positive_int(kernel_size[0], "Conv2D: kernel_size")
        _positive_int(kernel_size[1], "Conv2D: kernel_size")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kh, self.kw = kernel_size
        self.stride = stride
        self.padding = padding
        rng = random.Random(seed)
        # Xavier-style init: fan_in = C * KH * KW, fan_out = F * KH * KW
        fan_in = in_channels * self.kh * self.kw
        fan_out = out_channels * self.kh * self.kw
        limit = math.sqrt(6.0 / (fan_in + fan_out))
        self.W = [[[[rng.uniform(-limit, limit) for _ in range(self.kw)]
                    for _ in range(self.kh)]
                   for _ in range(in_channels)]
                  for _ in range(out_channels)]
        self.b = [0.0] * out_channels
        self.grad_w = _zeros_like(self.W)
        self.grad_b = [0.0] * out_channels
        # cache for backward()
        self.input_padded = None
        self.pad_top = 0
        self.pad_bottom = 0
        self.pad_left = 0
        self.pad_right = 0
        self.input_h = 0
        self.input_w = 0
        self.out_h = 0
        self.out_w = 0

    # -- shape helpers ------------------------------------------------------
    def _pad_amounts(self, h, w):
        """(pad_top, pad_bottom, pad_left, pad_right) for this padding."""
        if self.padding == "valid":
            return 0, 0, 0, 0
        out_h = -(-h // self.stride)  # ceil(h / stride)
        out_w = -(-w // self.stride)
        pad_h = max((out_h - 1) * self.stride + self.kh - h, 0)
        pad_w = max((out_w - 1) * self.stride + self.kw - w, 0)
        pad_top = pad_h // 2
        pad_left = pad_w // 2
        return pad_top, pad_h - pad_top, pad_left, pad_w - pad_left

    def _pad(self, x):
        h, w = len(x[0]), len(x[0][0])
        pt, pb, pl, pr = self._pad_amounts(h, w)
        self.pad_top, self.pad_bottom = pt, pb
        self.pad_left, self.pad_right = pl, pr
        self.input_h, self.input_w = h, w
        if pt == 0 and pb == 0 and pl == 0 and pr == 0:
            return [ [list(row) for row in ch] for ch in x ]
        padded = []
        for ch in x:
            rows = [[0.0] * (w + pl + pr) for _ in range(pt)]
            for row in ch:
                rows.append([0.0] * pl + list(row) + [0.0] * pr)
            rows += [[0.0] * (w + pl + pr) for _ in range(pb)]
            padded.append(rows)
        return padded

    # -- forward / backward -------------------------------------------------
    def forward(self, x):
        """x: [C][H][W] -> [F][OH][OW]."""
        if len(x) != self.in_channels:
            raise ValueError(
                f"Conv2D: expected {self.in_channels} input channels, "
                f"got {len(x)}")
        padded = self._pad(x)
        self.input_padded = padded
        h, w = len(padded[0]), len(padded[0][0])
        self.out_h = (h - self.kh) // self.stride + 1
        self.out_w = (w - self.kw) // self.stride + 1
        out = _zeros_3d(self.out_channels, self.out_h, self.out_w)
        for f in range(self.out_channels):
            Wf = self.W[f]
            bf = self.b[f]
            for i in range(self.out_h):
                base_i = i * self.stride
                for j in range(self.out_w):
                    base_j = j * self.stride
                    total = bf
                    for c in range(self.in_channels):
                        xch = padded[c]
                        Wfc = Wf[c]
                        for u in range(self.kh):
                            xrow = xch[base_i + u]
                            Wrow = Wfc[u]
                            for v in range(self.kw):
                                total += xrow[base_j + v] * Wrow[v]
                    out[f][i][j] = total
        return out

    def backward(self, dout):
        """dout: [F][OH][OW] -> dL/dx: [C][H][W].

        Accumulates dL/dW and dL/db. The gradient w.r.t. the padded
        input is a transposed convolution: every output gradient is
        scattered back through the kernel that produced it.
        """
        padded = self.input_padded
        ph, pw = len(padded[0]), len(padded[0][0])
        dx_padded = _zeros_3d(self.in_channels, ph, pw)
        for f in range(self.out_channels):
            Wf = self.W[f]
            # dL/db[f] = sum of dout[f]
            self.grad_b[f] += sum(sum(row) for row in dout[f])
            for i in range(self.out_h):
                base_i = i * self.stride
                for j in range(self.out_w):
                    base_j = j * self.stride
                    g = dout[f][i][j]
                    if g == 0.0:
                        continue
                    for c in range(self.in_channels):
                        xch = padded[c]
                        Wfc = Wf[c]
                        gw = self.grad_w[f][c]
                        dxch = dx_padded[c]
                        for u in range(self.kh):
                            xrow = xch[base_i + u]
                            gwrow = gw[u]
                            Wrow = Wfc[u]
                            dxrow = dxch[base_i + u]
                            for v in range(self.kw):
                                gwrow[v] += g * xrow[base_j + v]
                                dxrow[base_j + v] += g * Wrow[v]
        # strip the padding to get dL/dx in the original shape
        dx = [[row[self.pad_left:self.pad_left + self.input_w]
               for row in ch[self.pad_top:self.pad_top + self.input_h]]
              for ch in dx_padded]
        return dx

    def zero_grad(self):
        self.grad_w = _zeros_like(self.W)
        self.grad_b = [0.0] * self.out_channels

    def step(self, lr):
        for f in range(self.out_channels):
            for c in range(self.in_channels):
                for u in range(self.kh):
                    for v in range(self.kw):
                        self.W[f][c][u][v] -= lr * self.grad_w[f][c][u][v]
            self.b[f] -= lr * self.grad_b[f]


# ---------------------------------------------------------------------------
# MaxPool2D
# ---------------------------------------------------------------------------

class MaxPool2D:
    """Max pooling over a single sample: [C][H][W] -> [C][OH][OW].

    The forward pass remembers which input position won each window
    (the argmax mask); backward() routes each output gradient back to
    exactly that position and nowhere else. No parameters, so no
    zero_grad()/step() -- the methods exist anyway so a layer list can
    treat every layer the same.
    """

    def __init__(self, kernel_size, stride=None):
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        _positive_int(kernel_size[0], "MaxPool2D: kernel_size")
        _positive_int(kernel_size[1], "MaxPool2D: kernel_size")
        self.kh, self.kw = kernel_size
        self.stride = stride if stride is not None else kernel_size[0]
        _positive_int(self.stride, "MaxPool2D: stride")
        self.argmax = None   # [C][OH][OW] of (u, v) offsets
        self.in_shape = None

    def forward(self, x):
        """x: [C][H][W] -> [C][OH][OW]."""
        c = len(x)
        h, w = len(x[0]), len(x[0][0])
        oh = (h - self.kh) // self.stride + 1
        ow = (w - self.kw) // self.stride + 1
        if oh < 1 or ow < 1:
            raise ValueError("MaxPool2D: kernel larger than input")
        out = _zeros_3d(c, oh, ow)
        argmax = [[[None] * ow for _ in range(oh)] for _ in range(c)]
        for ch in range(c):
            for i in range(oh):
                base_i = i * self.stride
                for j in range(ow):
                    base_j = j * self.stride
                    best = None
                    best_uv = (0, 0)
                    for u in range(self.kh):
                        row = x[ch][base_i + u]
                        for v in range(self.kw):
                            val = row[base_j + v]
                            if best is None or val > best:
                                best = val
                                best_uv = (u, v)
                    out[ch][i][j] = best
                    argmax[ch][i][j] = best_uv
        self.argmax = argmax
        self.in_shape = (c, h, w)
        return out

    def backward(self, dout):
        """dout: [C][OH][OW] -> dL/dx: [C][H][W]."""
        c, h, w = self.in_shape
        dx = _zeros_3d(c, h, w)
        oh, ow = len(dout[0]), len(dout[0][0])
        for ch in range(c):
            for i in range(oh):
                base_i = i * self.stride
                for j in range(ow):
                    base_j = j * self.stride
                    u, v = self.argmax[ch][i][j]
                    dx[ch][base_i + u][base_j + v] += dout[ch][i][j]
        return dx

    def zero_grad(self):
        pass

    def step(self, lr):
        pass


# ---------------------------------------------------------------------------
# BatchNorm (1D, per-feature, over a batch)
# ---------------------------------------------------------------------------

class BatchNorm:
    """Batch normalisation for a batch of vectors.

    Input  x: a batch -- a list of vectors, each of num_features numbers.
    For each feature j, over the batch:
        mean_j = mean(x[:, j]) ,  var_j = var(x[:, j])
        x_hat = (x - mean) / sqrt(var + eps)
        y = gamma * x_hat + beta

    In train mode the batch statistics are used and the running
    mean/var are updated (momentum); in eval mode (training=False)
    the running statistics are used instead, so the output is
    deterministic. Gradients follow the standard derivation:
        dgamma = sum(dout * x_hat),  dbeta = sum(dout)
        dx = dx_hat / sqrt(var+eps)
             + dvar * 2 (x - mean) / n + dmean / n
    """

    def __init__(self, num_features, momentum=0.9, eps=1e-5):
        _positive_int(num_features, "BatchNorm: num_features")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(
                f"BatchNorm: momentum must be in [0, 1), got {momentum}")
        if eps <= 0:
            raise ValueError(f"BatchNorm: eps must be > 0, got {eps}")
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.training = True
        self.gamma = [1.0] * num_features
        self.beta = [0.0] * num_features
        self.running_mean = [0.0] * num_features
        self.running_var = [1.0] * num_features
        self.grad_gamma = [0.0] * num_features
        self.grad_beta = [0.0] * num_features
        # cache for backward()
        self.input = None
        self.batch_mean = None
        self.batch_var = None
        self.x_hat = None

    def forward(self, x):
        """x: list of vectors (batch) -> list of vectors, same shape."""
        n = len(x)
        if n == 0:
            raise ValueError("BatchNorm: empty batch")
        if any(len(row) != self.num_features for row in x):
            raise ValueError(
                f"BatchNorm: expected {self.num_features} features "
                f"per row, got {[len(row) for row in x]}")
        self.input = [list(row) for row in x]
        out = []
        if self.training:
            self.batch_mean = []
            self.batch_var = []
            self.x_hat = []
            for j in range(self.num_features):
                col = [row[j] for row in x]
                mean = sum(col) / n
                var = sum((v - mean) ** 2 for v in col) / n
                self.batch_mean.append(mean)
                self.batch_var.append(var)
                # update the running statistics for inference
                self.running_mean[j] = (self.momentum * self.running_mean[j]
                                        + (1.0 - self.momentum) * mean)
                self.running_var[j] = (self.momentum * self.running_var[j]
                                       + (1.0 - self.momentum) * var)
                inv_std = 1.0 / math.sqrt(var + self.eps)
                xhat_col = [(v - mean) * inv_std for v in col]
                self.x_hat.append(xhat_col)
            for i in range(n):
                out.append([self.gamma[j] * self.x_hat[j][i] + self.beta[j]
                            for j in range(self.num_features)])
        else:
            for row in x:
                out.append([
                    self.gamma[j] * (row[j] - self.running_mean[j])
                    / math.sqrt(self.running_var[j] + self.eps)
                    + self.beta[j]
                    for j in range(self.num_features)])
        return out

    def backward(self, dout):
        """dout: same shape as the input batch -> dL/dx, same shape."""
        if not self.training:
            raise ValueError("BatchNorm.backward: called in eval mode; "
                             "run forward() in train mode first")
        n = len(dout)
        dx = [[0.0] * self.num_features for _ in range(n)]
        for j in range(self.num_features):
            mean = self.batch_mean[j]
            var = self.batch_var[j]
            inv_std = 1.0 / math.sqrt(var + self.eps)
            col = [row[j] for row in self.input]
            dcol = [row[j] for row in dout]
            xhat_col = self.x_hat[j]
            # dL/dgamma, dL/dbeta
            self.grad_gamma[j] += sum(d * xh for d, xh in zip(dcol, xhat_col))
            self.grad_beta[j] += sum(dcol)
            # dL/dx_hat = dout * gamma
            dxhat = [d * self.gamma[j] for d in dcol]
            # dL/dvar = sum(dxhat * (x - mean)) * (-1/2) * (var+eps)^(-3/2)
            dvar = (sum(dxhat[i] * (col[i] - mean) for i in range(n))
                    * (-0.5) * inv_std ** 3)
            # dL/dmean = sum(dxhat * -inv_std) + dvar * mean(-2 (x-mean))
            dmean = (sum(-dxhat[i] * inv_std for i in range(n))
                     + dvar * sum(-2.0 * (col[i] - mean)
                                  for i in range(n)) / n)
            for i in range(n):
                dx[i][j] = (dxhat[i] * inv_std
                            + dvar * 2.0 * (col[i] - mean) / n
                            + dmean / n)
        return dx

    def zero_grad(self):
        self.grad_gamma = [0.0] * self.num_features
        self.grad_beta = [0.0] * self.num_features

    def step(self, lr):
        for j in range(self.num_features):
            self.gamma[j] -= lr * self.grad_gamma[j]
            self.beta[j] -= lr * self.grad_beta[j]


# ---------------------------------------------------------------------------
# Dropout
# ---------------------------------------------------------------------------

class Dropout:
    """Inverted dropout: during training each unit is kept with
    probability (1 - p) and scaled by 1 / (1 - p), so the expected
    value of the output is unchanged and eval mode needs no scaling.
    In eval mode (training=False) the layer is the identity. The
    backward pass sends the gradient only through the units that were
    kept, scaled by the same 1 / (1 - p).
    """

    def __init__(self, p=0.5, seed=42):
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout: p must be in [0, 1), got {p}")
        self.p = p
        self.rng = random.Random(seed)
        self.training = True
        self.mask = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            self.mask = None
            return list(x)
        scale = 1.0 / (1.0 - self.p)
        self.mask = [1.0 if self.rng.random() >= self.p else 0.0
                     for _ in x]
        return [v * m * scale for v, m in zip(x, self.mask)]

    def backward(self, dout):
        if not self.training or self.p == 0.0 or self.mask is None:
            return list(dout)
        if len(dout) != len(self.mask):
            raise ValueError(
                f"Dropout.backward: expected {len(self.mask)} "
                f"gradients (the forward input size), got {len(dout)}")
        scale = 1.0 / (1.0 - self.p)
        return [d * m * scale for d, m in zip(dout, self.mask)]

    def zero_grad(self):
        pass

    def step(self, lr):
        pass


# ---------------------------------------------------------------------------
# ResidualBlock
# ---------------------------------------------------------------------------

class ResidualBlock:
    """Dense -> activation -> Dense -> add(input).

    y = x + W2 . f(W1 . x + b1) + b2, with f the activation (default
    ReLU). The skip connection means the gradient splits: dL/dx is
    the incoming gradient itself (straight down the skip) plus the
    gradient that travelled through the two Dense layers. Input and
    output sizes must match so the addition is defined.
    """

    def __init__(self, size, hidden=None, activation="relu", seed=42):
        if activation not in ("sigmoid", "tanh", "relu"):
            raise ValueError(
                f"ResidualBlock: activation must be sigmoid/tanh/relu, "
                f"got {activation!r}")
        rng = random.Random(seed)
        hidden = hidden if hidden is not None else size
        self.size = size
        self.hidden = hidden
        self.activation = activation
        init = "he" if activation == "relu" else "xavier"
        self.dense1 = Dense(size, hidden, rng, init=init)
        self.dense2 = Dense(hidden, size, rng, init="xavier")
        self.input = None
        self.act_out = None

    def forward(self, x):
        """x: vector of length size -> vector of length size."""
        if len(x) != self.size:
            raise ValueError(
                f"ResidualBlock: expected input of size {self.size}, "
                f"got {len(x)}")
        self.input = list(x)
        h = self.dense1.forward(x)
        self.act_out = apply_activation(h, self.activation)
        out = self.dense2.forward(self.act_out)
        return vec_add(x, out)

    def backward(self, dout):
        """dout: dL/dy -> dL/dx, accumulating into both Dense layers."""
        if len(dout) != self.size:
            raise ValueError(
                f"ResidualBlock.backward: expected {self.size} "
                f"gradients, got {len(dout)}")
        # through dense2: dL/d(act_out)
        d_act = self.dense2.backward(dout)
        # through the activation: dL/dh
        deriv = apply_activation_deriv(self.act_out, self.activation)
        d_h = [g * d for g, d in zip(d_act, deriv)]
        # through dense1: dL/dx via the main path
        d_main = self.dense1.backward(d_h)
        # plus the skip connection: dL/dx also gets dout unchanged
        return vec_add(dout, d_main)

    def zero_grad(self):
        self.dense1.zero_grad()
        self.dense2.zero_grad()

    def step(self, lr):
        self.dense1.step(lr)
        self.dense2.step(lr)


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
