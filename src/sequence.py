"""
sequence.py -- sequence layers for the from-scratch neural network.

Same rules as neuralnet.py: standard library only, plain lists of lists,
every gradient derived by hand. Each cell/block follows the Dense
convention: forward() caches what backward() needs, backward()
accumulates gradients into grad_* attributes, zero_grad() resets them,
step(lr) does one SGD update.

Contents
--------
* RNNCell  -- vanilla tanh RNN, forward over a sequence + BPTT
* LSTMCell -- input/forget/output gates + cell state, forward + BPTT
* LayerNorm -- per-token normalisation over features (no batch)
* MultiHeadAttention -- scaled dot-product attention, causal mask option
* TransformerEncoderBlock -- attention + feed-forward + layer norms,
  with sinusoidal positional encoding and a full backward pass
"""

import math
import random

try:
    from neuralnet import matmul, transpose, matvec, vecmat, outer, vec_add, \
        softmax
except ImportError:  # imported as part of the src package
    from .neuralnet import matmul, transpose, matvec, vecmat, outer, vec_add, \
        softmax


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _zeros_like(struct):
    """A zero-filled copy of a nested list of numbers."""
    if isinstance(struct, list):
        return [_zeros_like(v) for v in struct]
    return 0.0


def _mat_add(A, B):
    """Element-wise addition of two matrices of the same shape."""
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def _sigmoid_scalar(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _sigmoid_vec(z):
    return [_sigmoid_scalar(v) for v in z]


# ---------------------------------------------------------------------------
# RNNCell
# ---------------------------------------------------------------------------

class RNNCell:
    """A vanilla tanh RNN cell.

    h_t = tanh(Wxh . x_t + Whh . h_{t-1} + b)

    forward(xs) runs over a whole sequence and returns the list of
    hidden states. backward(dhs) runs backpropagation through time:
    the gradient at each step is the external gradient for that step
    plus the gradient flowing back from the next step, pushed through
    the tanh derivative, then split into dWxh, dWhh, db and dL/dx_t.
    """

    def __init__(self, input_size, hidden_size, seed=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = random.Random(seed)
        lim_x = math.sqrt(6.0 / (input_size + hidden_size))
        lim_h = math.sqrt(6.0 / (hidden_size + hidden_size))
        self.Wxh = [[rng.uniform(-lim_x, lim_x) for _ in range(input_size)]
                    for _ in range(hidden_size)]
        self.Whh = [[rng.uniform(-lim_h, lim_h) for _ in range(hidden_size)]
                    for _ in range(hidden_size)]
        self.b = [0.0] * hidden_size
        self.grad_Wxh = _zeros_like(self.Wxh)
        self.grad_Whh = _zeros_like(self.Whh)
        self.grad_b = [0.0] * hidden_size
        self.cache = []  # per step: (x_t, h_{t-1}, h_t)

    def forward(self, xs, h0=None):
        """xs: list of input vectors -> list of hidden states."""
        h = list(h0) if h0 is not None else [0.0] * self.hidden_size
        self.cache = []
        outs = []
        for x in xs:
            if len(x) != self.input_size:
                raise ValueError(
                    f"RNNCell: expected input of size {self.input_size}, "
                    f"got {len(x)}")
            z = vec_add(vec_add(matvec(self.Wxh, x), matvec(self.Whh, h)),
                        self.b)
            h_new = [math.tanh(v) for v in z]
            self.cache.append((list(x), list(h), list(h_new)))
            h = h_new
            outs.append(list(h))
        return outs

    def backward(self, dhs):
        """dhs: dL/dh_t for each step -> list of dL/dx_t per step."""
        if len(dhs) != len(self.cache):
            raise ValueError(
                f"RNNCell.backward: got {len(dhs)} gradients for "
                f"{len(self.cache)} cached steps")
        dh_next = [0.0] * self.hidden_size
        dxs = [None] * len(self.cache)
        for t in range(len(self.cache) - 1, -1, -1):
            x, h_prev, h = self.cache[t]
            # gradient arriving at h_t: external + from the future
            dh = vec_add(dhs[t], dh_next)
            # through tanh: dt = dh * (1 - h^2)
            dt = [g * (1.0 - v * v) for g, v in zip(dh, h)]
            for r in range(self.hidden_size):
                g = dt[r]
                gw_x = self.grad_Wxh[r]
                gw_h = self.grad_Whh[r]
                for j in range(self.input_size):
                    gw_x[j] += g * x[j]
                for j in range(self.hidden_size):
                    gw_h[j] += g * h_prev[j]
                self.grad_b[r] += g
            dxs[t] = vecmat(dt, self.Wxh)
            dh_next = vecmat(dt, self.Whh)
        return dxs

    def zero_grad(self):
        self.grad_Wxh = _zeros_like(self.Wxh)
        self.grad_Whh = _zeros_like(self.Whh)
        self.grad_b = [0.0] * self.hidden_size

    def step(self, lr):
        for r in range(self.hidden_size):
            for j in range(self.input_size):
                self.Wxh[r][j] -= lr * self.grad_Wxh[r][j]
            for j in range(self.hidden_size):
                self.Whh[r][j] -= lr * self.grad_Whh[r][j]
            self.b[r] -= lr * self.grad_b[r]


# ---------------------------------------------------------------------------
# LSTMCell
# ---------------------------------------------------------------------------

class LSTMCell:
    """A full LSTM cell.

    The four gates are computed from one stacked pre-activation:
        z = Wx . x_t + Wh . h_{t-1} + b      (length 4 * hidden)
        i = sigmoid(z[0:h])    f = sigmoid(z[h:2h])
        o = sigmoid(z[2h:3h])  g = tanh(z[3h:4h])
        c_t = f * c_{t-1} + i * g
        h_t = o * tanh(c_t)

    backward() is BPTT: at each step the cell-state gradient flows
    back both through time (dc_next, gated by f) and into the gates,
    and the hidden gradient splits into the output gate and the cell.
    """

    def __init__(self, input_size, hidden_size, seed=42):
        self.input_size = input_size
        self.hidden_size = hidden_size
        rng = random.Random(seed)
        lim_x = math.sqrt(6.0 / (input_size + hidden_size))
        lim_h = math.sqrt(6.0 / (hidden_size + hidden_size))
        rows = 4 * hidden_size
        self.Wx = [[rng.uniform(-lim_x, lim_x) for _ in range(input_size)]
                   for _ in range(rows)]
        self.Wh = [[rng.uniform(-lim_h, lim_h) for _ in range(hidden_size)]
                   for _ in range(rows)]
        self.b = [0.0] * rows
        self.grad_Wx = _zeros_like(self.Wx)
        self.grad_Wh = _zeros_like(self.Wh)
        self.grad_b = [0.0] * rows
        self.cache = []  # per step: (x, h_prev, c_prev, i, f, o, g, c, tanh_c, h)

    def forward(self, xs, h0=None, c0=None):
        """xs: list of input vectors -> list of hidden states."""
        h = list(h0) if h0 is not None else [0.0] * self.hidden_size
        c = list(c0) if c0 is not None else [0.0] * self.hidden_size
        hid = self.hidden_size
        self.cache = []
        outs = []
        for x in xs:
            if len(x) != self.input_size:
                raise ValueError(
                    f"LSTMCell: expected input of size {self.input_size}, "
                    f"got {len(x)}")
            z = vec_add(vec_add(matvec(self.Wx, x), matvec(self.Wh, h)),
                        self.b)
            i = _sigmoid_vec(z[0:hid])
            f = _sigmoid_vec(z[hid:2 * hid])
            o = _sigmoid_vec(z[2 * hid:3 * hid])
            g = [math.tanh(v) for v in z[3 * hid:4 * hid]]
            c_new = [f[k] * c[k] + i[k] * g[k] for k in range(hid)]
            tanh_c = [math.tanh(v) for v in c_new]
            h_new = [o[k] * tanh_c[k] for k in range(hid)]
            self.cache.append((list(x), list(h), list(c), i, f, o, g,
                               list(c_new), tanh_c, list(h_new)))
            h, c = h_new, c_new
            outs.append(list(h))
        return outs

    def backward(self, dhs):
        """dhs: dL/dh_t for each step -> list of dL/dx_t per step."""
        if len(dhs) != len(self.cache):
            raise ValueError(
                f"LSTMCell.backward: got {len(dhs)} gradients for "
                f"{len(self.cache)} cached steps")
        hid = self.hidden_size
        rows = 4 * hid
        dh_next = [0.0] * hid
        dc_next = [0.0] * hid
        dxs = [None] * len(self.cache)
        for t in range(len(self.cache) - 1, -1, -1):
            (x, h_prev, c_prev, i, f, o, g,
             c, tanh_c, h) = self.cache[t]
            dh = vec_add(dhs[t], dh_next)
            # h = o * tanh(c)
            do = [dh[k] * tanh_c[k] for k in range(hid)]
            dc = [dh[k] * o[k] * (1.0 - tanh_c[k] ** 2) + dc_next[k]
                  for k in range(hid)]
            # c = f * c_prev + i * g
            df = [dc[k] * c_prev[k] for k in range(hid)]
            di = [dc[k] * g[k] for k in range(hid)]
            dg = [dc[k] * i[k] for k in range(hid)]
            # through the gate activations
            d_i = [di[k] * i[k] * (1.0 - i[k]) for k in range(hid)]
            d_f = [df[k] * f[k] * (1.0 - f[k]) for k in range(hid)]
            d_o = [do[k] * o[k] * (1.0 - o[k]) for k in range(hid)]
            d_g = [dg[k] * (1.0 - g[k] ** 2) for k in range(hid)]
            dz = d_i + d_f + d_o + d_g
            for r in range(rows):
                gval = dz[r]
                gw_x = self.grad_Wx[r]
                gw_h = self.grad_Wh[r]
                for j in range(self.input_size):
                    gw_x[j] += gval * x[j]
                for j in range(hid):
                    gw_h[j] += gval * h_prev[j]
                self.grad_b[r] += gval
            dxs[t] = vecmat(dz, self.Wx)
            dh_next = vecmat(dz, self.Wh)
            dc_next = [dc[k] * f[k] for k in range(hid)]
        return dxs

    def zero_grad(self):
        self.grad_Wx = _zeros_like(self.Wx)
        self.grad_Wh = _zeros_like(self.Wh)
        self.grad_b = [0.0] * (4 * self.hidden_size)

    def step(self, lr):
        rows = 4 * self.hidden_size
        for r in range(rows):
            for j in range(self.input_size):
                self.Wx[r][j] -= lr * self.grad_Wx[r][j]
            for j in range(self.hidden_size):
                self.Wh[r][j] -= lr * self.grad_Wh[r][j]
            self.b[r] -= lr * self.grad_b[r]


# ---------------------------------------------------------------------------
# LayerNorm (per token, over features -- no batch dimension)
# ---------------------------------------------------------------------------

class LayerNorm:
    """Normalises one vector over its features:
        y = gamma * (x - mean) / sqrt(var + eps) + beta
    The same maths as BatchNorm.backward, but the statistics are per
    vector instead of per batch. forward() may be called several times
    (once per token) before backward(); the caches are kept in a list
    and consumed in the same order -- call begin_pass() first.
    """

    def __init__(self, size, eps=1e-5):
        self.size = size
        self.eps = eps
        self.gamma = [1.0] * size
        self.beta = [0.0] * size
        self.grad_gamma = [0.0] * size
        self.grad_beta = [0.0] * size
        self.cache = []
        self._pos = 0

    def begin_pass(self):
        """Start a new forward pass: drop old caches."""
        self.cache = []
        self._pos = 0

    def rewind(self):
        """Rewind to the first cache, for a backward pass (keeps caches)."""
        self._pos = 0

    def forward(self, x):
        n = self.size
        mean = sum(x) / n
        var = sum((v - mean) ** 2 for v in x) / n
        inv_std = 1.0 / math.sqrt(var + self.eps)
        xhat = [(v - mean) * inv_std for v in x]
        self.cache.append((list(x), mean, inv_std, xhat))
        return [self.gamma[j] * xhat[j] + self.beta[j] for j in range(n)]

    def backward(self, dout):
        x, mean, inv_std, xhat = self.cache[self._pos]
        self._pos += 1
        n = self.size
        dxhat = [d * self.gamma[j] for j, d in enumerate(dout)]
        for j in range(n):
            self.grad_gamma[j] += dout[j] * xhat[j]
            self.grad_beta[j] += dout[j]
        dvar = (sum(dxhat[j] * (x[j] - mean) for j in range(n))
                * (-0.5) * inv_std ** 3)
        dmean = (sum(-dxhat[j] * inv_std for j in range(n))
                 + dvar * sum(-2.0 * (x[j] - mean) for j in range(n)) / n)
        return [dxhat[j] * inv_std
                + dvar * 2.0 * (x[j] - mean) / n
                + dmean / n for j in range(n)]

    def zero_grad(self):
        self.grad_gamma = [0.0] * self.size
        self.grad_beta = [0.0] * self.size

    def step(self, lr):
        for j in range(self.size):
            self.gamma[j] -= lr * self.grad_gamma[j]
            self.beta[j] -= lr * self.grad_beta[j]


# ---------------------------------------------------------------------------
# Multi-head self-attention
# ---------------------------------------------------------------------------

class MultiHeadAttention:
    """Scaled dot-product multi-head self-attention.

    Q = X Wq^T, K = X Wk^T, V = X Wv^T  (one linear map each, then the
    columns are split into num_heads heads of width d_model/heads).
    Per head:  A = softmax(Q K^T / sqrt(dk))   (causal mask optional:
    positions j > i are set to -1e9 before the softmax, so a query
    can never attend to the future),  O_h = A V. The heads are
    concatenated and projected once more: out = O Wo^T.

    Backward, per head, given dO_h:
        dA = dO_h V^T,            dV = A^T dO_h
        dS = A * (dA - row_dot(A, dA)) / sqrt(dk)   (softmax Jacobian;
             masked entries have A = 0, so their dS is exactly 0)
        dQ = dS K,                dK = dS^T Q
    then the head gradients are concatenated and pushed through the
    four linear maps (dW = dOut^T X, dX = dOut W).
    """

    def __init__(self, d_model, num_heads, seed=42):
        if d_model % num_heads != 0:
            raise ValueError(
                f"MultiHeadAttention: d_model {d_model} not divisible by "
                f"num_heads {num_heads}")
        self.d_model = d_model
        self.num_heads = num_heads
        self.dk = d_model // num_heads
        rng = random.Random(seed)
        limit = math.sqrt(6.0 / (d_model + d_model))
        def _mat():
            return [[rng.uniform(-limit, limit) for _ in range(d_model)]
                    for _ in range(d_model)]
        self.Wq, self.Wk, self.Wv, self.Wo = _mat(), _mat(), _mat(), _mat()
        self.grad_Wq = _zeros_like(self.Wq)
        self.grad_Wk = _zeros_like(self.Wk)
        self.grad_Wv = _zeros_like(self.Wv)
        self.grad_Wo = _zeros_like(self.Wo)
        self.cache = None
        self.attention_weights = None  # per head: [T][T]

    def forward(self, X, causal=False):
        """X: list of T vectors (d_model) -> list of T vectors."""
        T = len(X)
        dm = self.d_model
        dk = self.dk
        Q = matmul(X, transpose(self.Wq))
        K = matmul(X, transpose(self.Wk))
        V = matmul(X, transpose(self.Wv))
        scale = 1.0 / math.sqrt(dk)
        heads_out = []
        weights = []
        for hd in range(self.num_heads):
            lo, hi = hd * dk, (hd + 1) * dk
            Qh = [row[lo:hi] for row in Q]
            Kh = [row[lo:hi] for row in K]
            Vh = [row[lo:hi] for row in V]
            S = matmul(Qh, transpose(Kh))
            for i in range(T):
                for j in range(T):
                    if causal and j > i:
                        S[i][j] = -1e9
                    else:
                        S[i][j] *= scale
            A = [softmax(row) for row in S]
            weights.append(A)
            heads_out.append(matmul(A, Vh))
        # concatenate the heads, column by column
        O = [[heads_out[hd][t][k]
              for hd in range(self.num_heads) for k in range(dk)]
             for t in range(T)]
        out = matmul(O, transpose(self.Wo))
        self.cache = (X, Q, K, V, O)
        self.attention_weights = weights
        return out

    def backward(self, dout):
        """dout: [T][d_model] -> dL/dX: [T][d_model]."""
        X, Q, K, V, O = self.cache
        T = len(X)
        dm = self.d_model
        dk = self.dk
        scale = 1.0 / math.sqrt(dk)
        # out = O Wo^T  ->  dO = dout Wo,  dWo = dout^T O
        dO = matmul(dout, self.Wo)
        for r in range(dm):
            for c in range(dm):
                self.grad_Wo[r][c] += sum(dout[t][r] * O[t][c]
                                          for t in range(T))
        dQ = [[0.0] * dm for _ in range(T)]
        dK = [[0.0] * dm for _ in range(T)]
        dV = [[0.0] * dm for _ in range(T)]
        for hd in range(self.num_heads):
            lo, hi = hd * dk, (hd + 1) * dk
            Qh = [row[lo:hi] for row in Q]
            Kh = [row[lo:hi] for row in K]
            Vh = [row[lo:hi] for row in V]
            Ah = self.attention_weights[hd]
            dOh = [row[lo:hi] for row in dO]
            dA = matmul(dOh, transpose(Vh))
            dVh = matmul(transpose(Ah), dOh)
            # softmax backward, per row: dS = A * (dA - <A, dA>)
            dS = [[0.0] * T for _ in range(T)]
            for i in range(T):
                row_dot = sum(Ah[i][j] * dA[i][j] for j in range(T))
                for j in range(T):
                    dS[i][j] = Ah[i][j] * (dA[i][j] - row_dot) * scale
            dQh = matmul(dS, Kh)
            dKh = matmul(transpose(dS), Qh)
            for t in range(T):
                for k in range(dk):
                    dQ[t][lo + k] = dQh[t][k]
                    dK[t][lo + k] = dKh[t][k]
                    dV[t][lo + k] = dVh[t][k]
        # through the three input projections: dW = dOut^T X, dX = dOut W
        for d_out, W, grad_W in ((dQ, self.Wq, self.grad_Wq),
                                 (dK, self.Wk, self.grad_Wk),
                                 (dV, self.Wv, self.grad_Wv)):
            for r in range(dm):
                for c in range(dm):
                    grad_W[r][c] += sum(d_out[t][r] * X[t][c]
                                        for t in range(T))
        dx_q = matmul(dQ, self.Wq)
        dx_k = matmul(dK, self.Wk)
        dx_v = matmul(dV, self.Wv)
        return _mat_add(_mat_add(dx_q, dx_k), dx_v)

    def zero_grad(self):
        self.grad_Wq = _zeros_like(self.Wq)
        self.grad_Wk = _zeros_like(self.Wk)
        self.grad_Wv = _zeros_like(self.Wv)
        self.grad_Wo = _zeros_like(self.Wo)

    def step(self, lr):
        for W, g in ((self.Wq, self.grad_Wq), (self.Wk, self.grad_Wk),
                     (self.Wv, self.grad_Wv), (self.Wo, self.grad_Wo)):
            for r in range(self.d_model):
                for c in range(self.d_model):
                    W[r][c] -= lr * g[r][c]


# ---------------------------------------------------------------------------
# Transformer encoder block
# ---------------------------------------------------------------------------

def _positional_encoding(max_len, d_model):
    """Sinusoidal positional encodings, [max_len][d_model].

    PE[pos][2i]   = sin(pos / 10000^(2i / d_model))
    PE[pos][2i+1] = cos(pos / 10000^(2i / d_model))
    """
    pe = []
    for pos in range(max_len):
        row = []
        for i in range(d_model):
            denom = 10000.0 ** ((2 * (i // 2)) / d_model)
            row.append(math.sin(pos / denom) if i % 2 == 0
                       else math.cos(pos / denom))
        pe.append(row)
    return pe


class TransformerEncoderBlock:
    """One transformer encoder block (post-norm, as in the original).

        x_pe  = x + PE
        x1    = LayerNorm(x_pe + MultiHeadAttention(x_pe))
        out   = LayerNorm(x1 + FFN(x1)),   FFN = W2 . relu(W1 . x + b1) + b2

    forward(x, causal=False) takes a list of T vectors (d_model) and
    returns a list of T vectors. backward(dout) runs the chain rule
    back through both layer norms, the feed-forward net and the
    attention, including the two residual (skip) connections.
    """

    def __init__(self, d_model, num_heads, d_ff, seed=42, max_len=512,
                 dropout_p=0.0, dropout_rng=None):
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        rng = random.Random(seed)
        self.attn = MultiHeadAttention(d_model, num_heads, seed=seed + 1)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        # Dropout (default off: p=0.0 reproduces the old behaviour
        # exactly). When training and p > 0, the attention output and
        # the FFN output are masked (inverted dropout) before their
        # residual adds; the masks are cached so backward() applies
        # the same mask to the gradient entering each sublayer.
        # ``dropout_rng`` is a dedicated random.Random: dropout draws
        # never touch any other RNG stream (batch sampling, init).
        self.dropout_p = dropout_p
        self.dropout_rng = dropout_rng
        self.training = True
        self._drop_masks = None  # (attn masks, ffn masks) per token
        lim1 = math.sqrt(6.0 / (d_model + d_ff))
        lim2 = math.sqrt(6.0 / (d_ff + d_model))
        self.W1 = [[rng.uniform(-lim1, lim1) for _ in range(d_model)]
                   for _ in range(d_ff)]
        self.b1 = [0.0] * d_ff
        self.W2 = [[rng.uniform(-lim2, lim2) for _ in range(d_ff)]
                   for _ in range(d_model)]
        self.b2 = [0.0] * d_model
        self.grad_W1 = _zeros_like(self.W1)
        self.grad_b1 = [0.0] * d_ff
        self.grad_W2 = _zeros_like(self.W2)
        self.grad_b2 = [0.0] * d_model
        self.pe = _positional_encoding(max_len, d_model)
        self.cache = None       # (x_pe, n1)
        self.ffn_cache = []     # per token: (input, relu output)

    # -- feed-forward net (per token) ---------------------------------------
    def _ffn_forward(self, x):
        h = [max(0.0, v) for v in vec_add(matvec(self.W1, x), self.b1)]
        out = vec_add(matvec(self.W2, h), self.b2)
        self.ffn_cache.append((list(x), list(h)))
        return out

    def _ffn_backward(self, dout, cache):
        x, h = cache
        # out = W2 . h + b2
        for r in range(self.d_model):
            g = dout[r]
            gw = self.grad_W2[r]
            for j in range(self.d_ff):
                gw[j] += g * h[j]
            self.grad_b2[r] += g
        da = vecmat(dout, self.W2)
        # h = relu(W1 . x + b1): derivative is 1 where h > 0
        dh = [g if hv > 0.0 else 0.0 for g, hv in zip(da, h)]
        for r in range(self.d_ff):
            g = dh[r]
            gw = self.grad_W1[r]
            for j in range(self.d_model):
                gw[j] += g * x[j]
            self.grad_b1[r] += g
        return vecmat(dh, self.W1)

    def _dropout(self, vecs):
        """Inverted dropout on a list of vectors (training only).

        Returns (dropped, masks): each mask entry is 0.0 (dropped) or
        1/(1-p) (kept), so E[dropped] == vecs. With p == 0.0 returns
        the input unchanged and masks of None (no RNG drawn).
        """
        p = self.dropout_p
        if p <= 0.0 or not self.training:
            return vecs, None
        if self.dropout_rng is None:
            self.dropout_rng = random.Random(1234)
        keep = 1.0 / (1.0 - p)
        dropped = []
        masks = []
        for v in vecs:
            m = [0.0 if self.dropout_rng.random() < p else keep
                 for _ in range(len(v))]
            masks.append(m)
            dropped.append([a * b for a, b in zip(v, m)])
        return dropped, masks

    @staticmethod
    def _apply_mask(vecs, masks):
        """Multiply each vector by its cached dropout mask (backward)."""
        if masks is None:
            return vecs
        return [[a * b for a, b in zip(v, m)] for v, m in zip(vecs, masks)]

    # -- the block ----------------------------------------------------------
    def forward(self, x, causal=False):
        """x: list of T vectors (d_model) -> list of T vectors."""
        T = len(x)
        if T > len(self.pe):
            raise ValueError(
                f"TransformerEncoderBlock: sequence of {T} exceeds "
                f"max_len {len(self.pe)}")
        for row in x:
            if len(row) != self.d_model:
                raise ValueError(
                    f"TransformerEncoderBlock: expected vectors of size "
                    f"{self.d_model}, got {len(row)}")
        x_pe = [vec_add(x[t], self.pe[t]) for t in range(T)]
        attn_out = self.attn.forward(x_pe, causal=causal)
        attn_drop, m1 = self._dropout(attn_out)
        r1 = [vec_add(a, b) for a, b in zip(x_pe, attn_drop)]
        self.ln1.begin_pass()
        n1 = [self.ln1.forward(v) for v in r1]
        self.ffn_cache = []
        ffn_out = [self._ffn_forward(v) for v in n1]
        ffn_drop, m2 = self._dropout(ffn_out)
        r2 = [vec_add(a, b) for a, b in zip(n1, ffn_drop)]
        self.ln2.begin_pass()
        out = [self.ln2.forward(v) for v in r2]
        self.cache = (x_pe, n1)
        self._drop_masks = (m1, m2)
        return out

    def backward(self, dout):
        """dout: [T][d_model] -> dL/dx: [T][d_model]."""
        x_pe, n1 = self.cache
        m1, m2 = self._drop_masks if self._drop_masks is not None \
            else (None, None)
        # out = LN2(r2), r2 = n1 + drop(ffn(n1)): the gradient entering
        # the FFN is masked (residual branch passes d_r2 unchanged).
        self.ln2.rewind()
        d_r2 = [self.ln2.backward(d) for d in dout]
        d_ffn = [self._ffn_backward(d, c)
                 for d, c in zip(self._apply_mask(d_r2, m2),
                                 self.ffn_cache)]
        d_n1 = [vec_add(a, b) for a, b in zip(d_r2, d_ffn)]
        # n1 = LN1(r1), r1 = x_pe + drop(attn(x_pe)): same masking
        # for the gradient entering attention.
        self.ln1.rewind()
        d_r1 = [self.ln1.backward(d) for d in d_n1]
        d_xpe_attn = self.attn.backward(
            self._apply_mask(d_r1, m1))
        # residual: x_pe reaches the output both through attention
        # and straight down the skip connection
        return [vec_add(a, b) for a, b in zip(d_xpe_attn, d_r1)]

    @property
    def attention_weights(self):
        """Attention weights from the last forward(), per head: [H][T][T]."""
        return self.attn.attention_weights

    def zero_grad(self):
        self.attn.zero_grad()
        self.ln1.zero_grad()
        self.ln2.zero_grad()
        self.grad_W1 = _zeros_like(self.W1)
        self.grad_b1 = [0.0] * self.d_ff
        self.grad_W2 = _zeros_like(self.W2)
        self.grad_b2 = [0.0] * self.d_model

    def step(self, lr):
        self.attn.step(lr)
        self.ln1.step(lr)
        self.ln2.step(lr)
        for r in range(self.d_ff):
            for j in range(self.d_model):
                self.W1[r][j] -= lr * self.grad_W1[r][j]
            self.b1[r] -= lr * self.grad_b1[r]
        for r in range(self.d_model):
            for j in range(self.d_ff):
                self.W2[r][j] -= lr * self.grad_W2[r][j]
            self.b2[r] -= lr * self.grad_b2[r]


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
