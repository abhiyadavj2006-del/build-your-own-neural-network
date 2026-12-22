"""
gpt.py -- a small causal character-level GPT built from scratch.

Pure Python standard library only (math, json, random). The transformer
itself lives in sequence.py: ``TransformerEncoderBlock`` (multi-head
self-attention + feed-forward + layer norms, sinusoidal positional
encoding, hand-derived backward pass). This module adds what turns
those blocks into a language model:

* ``CharTokenizer`` -- character vocabulary built from the corpus,
  with encode/decode.
* ``GPT`` -- token embedding + N causal transformer blocks + a final
  layer norm + a linear language-model head. Cross-entropy over the
  next-token prediction at every position, with a full backward pass
  (head -> final norm -> blocks in reverse -> token embedding).
* ``Adam`` (local, tiny) -- the optimiser in src/optimizers.py works
  on layers exposing ``.W`` / ``.b`` with ``.grad_w`` / ``.grad_b``
  and *reassigns* ``layer.W`` on every step; the transformer block
  stores its parameters as ``W1``/``b1``/``W2``/``b2`` and
  ``attn.Wq``/``Wk``/``Wv``/``Wo`` with ``grad_*`` gradients, so that
  interface does not fit. This Adam instead takes the same
  (parameter, gradient) pairs the block exposes and updates every
  weight in place, with the same maths (Kingma & Ba, 2014).
* ``train_gpt`` / ``evaluate`` -- a training loop with a train/val
  split, mini-batches of random windows, gradient clipping, and
  periodic logging.
* ``generate`` -- autoregressive sampling with temperature and top-k.

Architecture (defaults, the benchmark config)::

    tokens -> token embedding (vocab x n_embd)
           -> 2 x TransformerEncoderBlock(d_model=64, heads=4, d_ff=256)
              each adds its own sinusoidal positional encoding and
              runs with causal=True, so position t can only see <= t
           -> final LayerNorm
           -> lm_head (vocab x n_embd) -> next-token logits

Honest results (recorded 2026-12-21; not re-measured here): the
shipped long-run model's best validation loss is 1.6178 (best step
14,250). Its generated text's real-word rate is 83.19% (995/1,196)
vs 84.29% (1,030/1,222) for the baseline -- a -1.09
percentage-point difference that is NOT statistically significant --
and the generated text is still garbled. This is a small
character-level model, not a usable language model; see README.md
and benchmarks/ for the full measured record.

Run:  python3 benchmarks/run_gpt.py
Test: python3 tests/run_tests.py   (or python3 tests/test_gpt.py)
"""

import json
import math
import os
import random

try:
    from neuralnet import matvec, vecmat, softmax
    from sequence import LayerNorm, TransformerEncoderBlock
except ImportError:  # imported as part of the src package
    from .neuralnet import matvec, vecmat, softmax
    from .sequence import LayerNorm, TransformerEncoderBlock


# ---------------------------------------------------------------------------
# Small nested-list helpers (the model stores weights as plain lists)
# ---------------------------------------------------------------------------

def _zeros_like(struct):
    """A zero-filled copy of a nested list of numbers."""
    if isinstance(struct, list):
        return [_zeros_like(v) for v in struct]
    return 0.0


def _count_scalars(struct):
    if isinstance(struct, list):
        return sum(_count_scalars(v) for v in struct)
    return 1


def _scale_in_place(struct, scale):
    for i, v in enumerate(struct):
        if isinstance(v, list):
            _scale_in_place(v, scale)
        else:
            struct[i] = v * scale


def _sum_sq(struct):
    if isinstance(struct, list):
        return sum(_sum_sq(v) for v in struct)
    return struct * struct


def global_grad_norm(pairs):
    """L2 norm of every gradient across all (param, grad) pairs."""
    return math.sqrt(sum(_sum_sq(g) for _, g in pairs))


def clip_grad_norm(pairs, max_norm):
    """Rescale gradients in place so their global L2 norm is <= max_norm.

    Returns (norm_before, norm_after). Does nothing when the norm is
    already small enough.
    """
    if max_norm <= 0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")
    before = global_grad_norm(pairs)
    if before <= max_norm or before == 0.0:
        return before, before
    _scale = max_norm / before
    for _, g in pairs:
        _scale_in_place(g, _scale)
    return before, global_grad_norm(pairs)


# ---------------------------------------------------------------------------
# Adam (local: works on (parameter, gradient) pairs, updates in place)
# ---------------------------------------------------------------------------

def _adam_update(param, grad, m, v, lr, b1, b2, bc1, bc2, eps):
    """One Adam update, mutating ``param``/``m``/``v`` in place."""
    for i in range(len(param)):
        if isinstance(param[i], list):
            _adam_update(param[i], grad[i], m[i], v[i],
                         lr, b1, b2, bc1, bc2, eps)
        else:
            g = grad[i]
            m[i] = b1 * m[i] + (1.0 - b1) * g
            v[i] = b2 * v[i] + (1.0 - b2) * g * g
            m_hat = m[i] / bc1
            v_hat = v[i] / bc2
            param[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)


def _apply_decay_2d(struct, coef):
    """Decoupled weight decay on 2-D parameters only (matrices).

    ``struct`` is a weight matrix (list of lists): every scalar is
    shrunk by ``coef * value`` in place. A flat 1-D list (biases,
    LayerNorm gamma/beta) is left untouched -- standard AdamW
    practice decays matrices only. Returns True if decay applied.
    """
    if not struct or not isinstance(struct[0], list):
        return False
    for row in struct:
        for j in range(len(row)):
            row[j] -= coef * row[j]
    return True


class Adam:
    """Adam (Kingma & Ba, 2014), same maths as src/optimizers.py.

    ``step(pairs)`` takes a list of (parameter, gradient) pairs --
    the shape ``TransformerEncoderBlock`` exposes its weights in --
    and updates every parameter in place, keeping per-weight first
    and second moment estimates keyed by ``id(parameter)``.

    ``weight_decay`` is decoupled (AdamW-style): each step, matrices
    are shrunk by ``lr * weight_decay * param`` BEFORE the Adam
    moment update, so the decay does not enter the moments. It
    defaults to 0.0 (off -- previous behaviour exactly).
    """

    def __init__(self, lr=0.003, beta1=0.9, beta2=0.999, eps=1e-8,
                 weight_decay=0.0):
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"beta1 must be in [0, 1), got {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"beta2 must be in [0, 1), got {beta2}")
        if weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be >= 0, got {weight_decay}")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self._state = {}  # id(param) -> (m, v)

    def step(self, pairs, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        wd = self.weight_decay
        for param, grad in pairs:
            if wd > 0.0:
                _apply_decay_2d(param, lr * wd)
            state = self._state.get(id(param))
            if state is None:
                state = (_zeros_like(param), _zeros_like(param))
                self._state[id(param)] = state
            m, v = state
            _adam_update(param, grad, m, v, lr, b1, b2, bc1, bc2, eps)

    def reset(self):
        self.t = 0
        self._state.clear()


# ---------------------------------------------------------------------------
# Character tokenizer
# ---------------------------------------------------------------------------

class CharTokenizer:
    """Character-level tokenizer: the vocab is the sorted set of
    distinct characters in the corpus."""

    def __init__(self, chars):
        self.chars = sorted(set(chars))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}
        self.vocab_size = len(self.chars)

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    def encode(self, text):
        """str -> list of token ids. Raises ValueError on an unknown char."""
        try:
            return [self.stoi[c] for c in text]
        except KeyError as exc:
            raise ValueError(
                f"CharTokenizer: character {exc.args[0]!r} is not in the "
                f"vocabulary") from exc

    def decode(self, ids):
        """list of token ids -> str."""
        return "".join(self.itos[i] for i in ids)

    def to_dict(self):
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, data):
        return cls(data["chars"])


# ---------------------------------------------------------------------------
# The GPT model
# ---------------------------------------------------------------------------

class GPT:
    """Small causal GPT: token embedding + transformer blocks + lm_head.

    Parameters
    ----------
    vocab_size : size of the character vocabulary
    n_layer    : number of TransformerEncoderBlock layers (default 2)
    n_embd     : model width; every block's d_model (default 64)
    n_head     : attention heads per block (default 4)
    block_size : context window in tokens (default 64); also the
                 length of each block's sinusoidal positional table
    d_ff       : feed-forward width per block (default 4 * n_embd)
    seed       : random seed for all weight initialisation
    """

    def __init__(self, vocab_size, n_layer=2, n_embd=64, n_head=4,
                 block_size=64, d_ff=None, seed=42, dropout_p=0.0):
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.n_head = n_head
        self.block_size = block_size
        self.d_ff = d_ff if d_ff is not None else 4 * n_embd
        self.seed = seed
        # Dropout (default off: p=0.0 reproduces the old behaviour
        # exactly). A dedicated RNG, seeded from the model seed, so
        # dropout draws never disturb the batch-sampling RNG or the
        # weight-init RNG. ``training`` gates dropout: train_step()
        # turns it on, evaluate()/generate() turn it off.
        self.dropout_p = dropout_p
        self.dropout_rng = random.Random(seed + 777)
        self.training = True
        rng = random.Random(seed)
        lim_e = math.sqrt(6.0 / (vocab_size + n_embd))
        self.tok_emb = [[rng.uniform(-lim_e, lim_e) for _ in range(n_embd)]
                        for _ in range(vocab_size)]
        self.grad_tok_emb = _zeros_like(self.tok_emb)
        self.blocks = [TransformerEncoderBlock(
            n_embd, n_head, self.d_ff,
            seed=seed + 100 + i, max_len=block_size,
            dropout_p=dropout_p, dropout_rng=self.dropout_rng)
            for i in range(n_layer)]
        self.ln_f = LayerNorm(n_embd)
        lim_h = math.sqrt(6.0 / (n_embd + vocab_size))
        self.W_head = [[rng.uniform(-lim_h, lim_h) for _ in range(n_embd)]
                       for _ in range(vocab_size)]
        self.b_head = [0.0] * vocab_size
        self.grad_W_head = _zeros_like(self.W_head)
        self.grad_b_head = [0.0] * vocab_size
        self.cache = None  # (ids, final hidden states) from forward()

    # -- shape / bookkeeping -------------------------------------------------
    def num_parameters(self):
        """Total trainable scalars (embeddings + blocks + head)."""
        total = _count_scalars(self.tok_emb) + _count_scalars(self.W_head) \
            + self.vocab_size  # b_head
        total += 2 * self.n_embd  # ln_f gamma + beta
        for blk in self.blocks:
            a = blk.attn
            total += _count_scalars(a.Wq) + _count_scalars(a.Wk) \
                + _count_scalars(a.Wv) + _count_scalars(a.Wo)
            total += _count_scalars(blk.W1) + len(blk.b1) \
                + _count_scalars(blk.W2) + len(blk.b2)
            total += 4 * self.n_embd  # ln1 + ln2 gamma + beta
        return total

    def parameters(self):
        """[(parameter, gradient), ...] for every trainable tensor."""
        pairs = [(self.tok_emb, self.grad_tok_emb)]
        for blk in self.blocks:
            a = blk.attn
            pairs += [(a.Wq, a.grad_Wq), (a.Wk, a.grad_Wk),
                      (a.Wv, a.grad_Wv), (a.Wo, a.grad_Wo)]
            pairs += [(blk.ln1.gamma, blk.ln1.grad_gamma),
                      (blk.ln1.beta, blk.ln1.grad_beta)]
            pairs += [(blk.W1, blk.grad_W1), (blk.b1, blk.grad_b1),
                      (blk.W2, blk.grad_W2), (blk.b2, blk.grad_b2)]
            pairs += [(blk.ln2.gamma, blk.ln2.grad_gamma),
                      (blk.ln2.beta, blk.ln2.grad_beta)]
        pairs += [(self.ln_f.gamma, self.ln_f.grad_gamma),
                  (self.ln_f.beta, self.ln_f.grad_beta)]
        pairs += [(self.W_head, self.grad_W_head),
                  (self.b_head, self.grad_b_head)]
        return pairs

    def zero_grad(self):
        self.grad_tok_emb = _zeros_like(self.tok_emb)
        for blk in self.blocks:
            blk.zero_grad()
        self.ln_f.zero_grad()
        self.grad_W_head = _zeros_like(self.W_head)
        self.grad_b_head = [0.0] * self.vocab_size

    # -- forward / loss / backward ------------------------------------------
    def forward(self, ids):
        """ids: list of token ids (len <= block_size) -> [T][vocab] logits."""
        T = len(ids)
        if T == 0:
            raise ValueError("GPT.forward: empty input")
        if T > self.block_size:
            raise ValueError(
                f"GPT.forward: sequence of {T} exceeds block_size "
                f"{self.block_size}")
        x = [list(self.tok_emb[t]) for t in ids]
        for blk in self.blocks:
            blk.training = self.training
            x = blk.forward(x, causal=True)
        self.ln_f.begin_pass()
        h = [self.ln_f.forward(v) for v in x]
        logits = [[self.b_head[r] + sum(self.W_head[r][j] * hv[j]
                                         for j in range(self.n_embd))
                   for r in range(self.vocab_size)] for hv in h]
        self.cache = (list(ids), h)
        return logits

    def loss_and_dlogits(self, ids, logits=None):
        """Mean next-token cross-entropy over positions 0..T-2.

        Returns (loss, dlogits): the gradient of the loss with respect
        to the logits, already divided by the number of predicted
        positions, so a caller's backward() accumulates a per-sequence
        mean gradient.
        """
        if logits is None:
            logits = self.forward(ids)
        T = len(ids)
        n = T - 1  # positions that have a next token to predict
        total = 0.0
        dlogits = [[0.0] * self.vocab_size for _ in range(T)]
        for t in range(n):
            probs = softmax(logits[t])
            target = ids[t + 1]
            total += -math.log(max(probs[target], 1e-300))
            for c in range(self.vocab_size):
                dlogits[t][c] = (probs[c]
                                 - (1.0 if c == target else 0.0)) / n
        return total / n, dlogits

    def backward(self, dlogits):
        """Push dL/dlogits back through head, final norm, blocks and
        embedding, accumulating into the grad_* attributes."""
        ids, h = self.cache
        T = len(ids)
        # lm_head: logits[t] = W_head . h[t] + b_head
        for t in range(T):
            dl = dlogits[t]
            hv = h[t]
            for r in range(self.vocab_size):
                g = dl[r]
                if g == 0.0:
                    continue
                gw = self.grad_W_head[r]
                for j in range(self.n_embd):
                    gw[j] += g * hv[j]
                self.grad_b_head[r] += g
        dh = [vecmat(dlogits[t], self.W_head) for t in range(T)]
        # final layer norm (caches consumed in forward order)
        self.ln_f.rewind()
        dx = [self.ln_f.backward(d) for d in dh]
        # transformer blocks, last to first
        for blk in reversed(self.blocks):
            dx = blk.backward(dx)
        # token embedding: scatter-add; the sinusoidal positional
        # encoding inside the blocks is constant, so all of dx flows
        # into the embedding.
        for t, tok in enumerate(ids):
            ge = self.grad_tok_emb[tok]
            dxt = dx[t]
            for j in range(self.n_embd):
                ge[j] += dxt[j]
        return dx

    def train_step(self, batch, optimizer, clip=1.0, lr=None):
        """One optimiser step on a batch (list of id sequences).

        ``lr`` overrides the optimiser's learning rate for this step
        only (passed through to ``optimizer.step``); ``None`` keeps
        the optimiser's own rate. Added for LR-schedule continuations
        (see benchmarks/run_gpt_lrdecay.py).

        Returns the mean per-sequence loss of the batch.
        """
        self.training = True
        self.zero_grad()
        total = 0.0
        for ids in batch:
            logits = self.forward(ids)
            loss, dlogits = self.loss_and_dlogits(ids, logits)
            total += loss
            self.backward(dlogits)
        pairs = self.parameters()
        for _, g in pairs:
            _scale_in_place(g, 1.0 / len(batch))
        if clip is not None:
            clip_grad_norm(pairs, clip)
        optimizer.step(pairs, lr=lr)
        return total / len(batch)

    # -- generation ----------------------------------------------------------
    def generate(self, prompt_ids, n_new, temperature=1.0, top_k=None,
                 seed=1234, context=None):
        """Autoregressively sample ``n_new`` tokens after ``prompt_ids``.

        temperature=0 is greedy (argmax). top_k keeps only the k most
        likely next tokens before sampling. Returns the full id list
        (prompt + generated).
        """
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        rng = random.Random(seed)
        ids = list(prompt_ids)
        ctx_len = context or self.block_size
        self.training = False  # generation never drops out
        for _ in range(n_new):
            ctx = ids[-ctx_len:]
            logits = self.forward(ctx)[-1]
            if temperature == 0:
                nxt = max(range(self.vocab_size),
                          key=lambda c: logits[c])
                ids.append(nxt)
                continue
            scaled = [v / temperature for v in logits]
            if top_k is not None and top_k < self.vocab_size:
                keep = sorted(range(self.vocab_size),
                              key=lambda c: scaled[c],
                              reverse=True)[:top_k]
                keep_set = set(keep)
                scaled = [v if c in keep_set else -1e9
                          for c, v in enumerate(scaled)]
            probs = softmax(scaled)
            r = rng.random()
            cum = 0.0
            nxt = self.vocab_size - 1
            for c, p in enumerate(probs):
                cum += p
                if r < cum:
                    nxt = c
                    break
            ids.append(nxt)
        return ids

    # -- persistence ---------------------------------------------------------
    def get_weights(self):
        """Plain-JSON-able dict of config + every parameter."""
        return {
            "config": {
                "vocab_size": self.vocab_size,
                "n_layer": self.n_layer,
                "n_embd": self.n_embd,
                "n_head": self.n_head,
                "block_size": self.block_size,
                "d_ff": self.d_ff,
                "seed": self.seed,
                "dropout_p": self.dropout_p,
            },
            "tok_emb": self.tok_emb,
            "blocks": [{
                "Wq": b.attn.Wq, "Wk": b.attn.Wk,
                "Wv": b.attn.Wv, "Wo": b.attn.Wo,
                "ln1_gamma": b.ln1.gamma, "ln1_beta": b.ln1.beta,
                "W1": b.W1, "b1": b.b1, "W2": b.W2, "b2": b.b2,
                "ln2_gamma": b.ln2.gamma, "ln2_beta": b.ln2.beta,
            } for b in self.blocks],
            "ln_f_gamma": self.ln_f.gamma,
            "ln_f_beta": self.ln_f.beta,
            "W_head": self.W_head,
            "b_head": self.b_head,
        }

    def set_weights(self, data):
        """Load weights previously produced by get_weights().

        ``dropout_p`` is training-time behaviour, not a weight, so a
        mismatch there is ignored (and old files without the key
        load fine).
        """
        import copy
        cfg = data["config"]
        if cfg["vocab_size"] != self.vocab_size \
                or cfg["n_layer"] != self.n_layer \
                or cfg["n_embd"] != self.n_embd \
                or cfg["n_head"] != self.n_head \
                or cfg["block_size"] != self.block_size \
                or cfg["d_ff"] != self.d_ff:
            raise ValueError("GPT.set_weights: config mismatch")
        self.tok_emb = copy.deepcopy(data["tok_emb"])
        for blk, saved in zip(self.blocks, data["blocks"]):
            blk.attn.Wq = copy.deepcopy(saved["Wq"])
            blk.attn.Wk = copy.deepcopy(saved["Wk"])
            blk.attn.Wv = copy.deepcopy(saved["Wv"])
            blk.attn.Wo = copy.deepcopy(saved["Wo"])
            blk.ln1.gamma = list(saved["ln1_gamma"])
            blk.ln1.beta = list(saved["ln1_beta"])
            blk.W1 = copy.deepcopy(saved["W1"])
            blk.b1 = list(saved["b1"])
            blk.W2 = copy.deepcopy(saved["W2"])
            blk.b2 = list(saved["b2"])
            blk.ln2.gamma = list(saved["ln2_gamma"])
            blk.ln2.beta = list(saved["ln2_beta"])
        self.ln_f.gamma = list(data["ln_f_gamma"])
        self.ln_f.beta = list(data["ln_f_beta"])
        self.W_head = copy.deepcopy(data["W_head"])
        self.b_head = list(data["b_head"])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.get_weights(), f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        model = cls(**data["config"])
        model.set_weights(data)
        return model


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_corpus(path):
    """Read a text corpus file and return its contents as a string."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def random_batch(data_ids, batch_size, block_size, rng):
    """Sample ``batch_size`` random windows of ``block_size`` tokens."""
    n = len(data_ids)
    batch = []
    for _ in range(batch_size):
        start = rng.randrange(0, n - block_size)
        batch.append(data_ids[start:start + block_size])
    return batch


def evaluate(model, data_ids, batches, block_size, seed=999):
    """Mean next-token loss over ``batches`` random windows (no training).

    Evaluation always runs with dropout off, whatever the model's
    training flag was.
    """
    model.training = False
    rng = random.Random(seed)
    total = 0.0
    for _ in range(batches):
        ids = random_batch(data_ids, 1, block_size, rng)[0]
        logits = model.forward(ids)
        loss, _ = model.loss_and_dlogits(ids, logits)
        total += loss
    return total / batches


def train_gpt(model, train_ids, val_ids, steps=30, batch_size=4,
              block_size=64, lr=0.004, seed=42, clip=1.0,
              log_every=5, val_batches=8, log_fn=print):
    """Train ``model`` on ``train_ids`` and report train/val loss.

    Returns a history dict with per-log-step train losses, the initial
    and final validation losses, and the optimiser step count.
    """
    rng = random.Random(seed)
    opt = Adam(lr=lr)
    history = {"train_losses": [], "steps": [],
               "val_loss_initial": None, "val_loss_final": None}
    history["val_loss_initial"] = evaluate(model, val_ids, val_batches,
                                           block_size, seed=seed + 1)
    if log_fn:
        log_fn(f"  initial val loss: {history['val_loss_initial']:.4f}")
    for step in range(1, steps + 1):
        batch = random_batch(train_ids, batch_size, block_size, rng)
        loss = model.train_step(batch, opt, clip=clip)
        if step % log_every == 0 or step == 1:
            history["train_losses"].append(loss)
            history["steps"].append(step)
            if log_fn:
                log_fn(f"  step {step:4d}/{steps}: train loss {loss:.4f}")
    history["val_loss_final"] = evaluate(model, val_ids, val_batches,
                                         block_size, seed=seed + 1)
    if log_fn:
        log_fn(f"  final val loss: {history['val_loss_final']:.4f}")
    history["final_train_loss"] = history["train_losses"][-1]
    return history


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
