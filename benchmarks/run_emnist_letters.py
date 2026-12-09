#!/usr/bin/env python3
"""Train the letter-demo CNN on EMNIST Letters and export it for the browser.

Track 4 (2026-12-04): "Digit ke sath letter bhi rakho" -- keep letters
alongside digits. Same tiny CNN as the digit demo (tools/
export_cnn_digit_model.py), but 26 outputs (A-Z) trained on the FULL
EMNIST Letters dataset.

EMNIST Letters (Cohen et al., 2017; NIST Special Database 19)
---------------------------------------------------------------
26 balanced classes, 124,800 train / 20,800 test, 28x28 greyscale,
labels 1-26 (label-1 -> A-Z). NOTE: the task brief said 88,800 /
14,800 -- that is wrong. The official split is 124,800 / 20,800
(total 145,600), verified from the IDX headers (4,800/class train,
800/class test) and from the EMNIST paper's Table 1.

Download (NIST's direct per-file URLs 301-redirect to a landing page,
so the per-file download comes from the Hugging Face mirror
Heliosoph/EMNIST, which re-hosts NIST's files):
    https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/main/
        emnist-letters-{train,test}-{images,labels}-idx{3,1}-ubyte.gz
Verified byte-identical to NIST's official bundle
(https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip, 561,753,746
bytes): the zip central directory's CRC32 + uncompressed size match
the downloaded .gz files exactly for all 4 files (checked with HTTP
range requests, no 540 MB download needed).

ORIENTATION -- read this before touching the loader. EMNIST images are
stored TRANSPOSED relative to display orientation (the NIST -> MNIST
conversion baked in a reflection across the main diagonal). The fix is
a single matrix transpose, img[r][c] = stored[c][r] -- verified
visually on individual samples (E, T, L, Z) and on the mean image of
the tall (uppercase) subset for L, F and J: under the transpose they
read as clean upright letters; under a 90-degree rotation T becomes
an upside-down T and L becomes a gamma. E and Z cannot discriminate
(they are symmetric under a vertical flip), but T/L/F/J can, and all
four agree on the transpose. A plain rotation is WRONG; do not "fix"
this to a rotation.

What it does
------------
1. Loads EMNIST Letters from data/emnist/ (downloads the 4 .gz files
   if missing) and parses them with stdlib gzip + struct only.
2. Builds the augmented training set, mirroring the digit demo: 80%
   canvas bbox-fit transform with jitter (rotation +/-15 deg, shift
   +/-2.5 px, scale 0.88-1.12, dilate/erode), 20% plain affine jitter
   -- the same transforms tools/export_digit_model_aug.py uses, so the
   model matches what the browser canvas feeds it. The augmented set
   is cached as float32 to data/emnist/letter_train_aug.f32 (local
   only, gitignored) so a resume after a VM restart does not
   re-augment 124,800 images.
3. Trains LetterCNN (14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
   -> flatten (288) -> Dense(64, ReLU) -> Dense(26, softmax)),
   cross-entropy, mini-batch Adam lr 0.003, batch 32, 3 epochs.
   Checkpointed after EVERY epoch to
   data/emnist/letter_checkpoint.json (weights + Adam moments +
   shuffle-rng state, following benchmarks/run_gan_resumable.py), so a
   restart loses at most the epoch in progress and the resumed run is
   bit-identical to an uninterrupted one.
4. Evaluates, in Python, on the FULL 20,800-image test set (raw
   downscale AND deterministic canvas transform) with a confusion
   matrix and per-letter accuracy.
5. Saves data/emnist_letter_model.json (weights + config, same schema
   as data/cnn_digit_model.json), demo/letter_weights.js (JS format
   with LETTER_MODEL_INFO, same pattern as cnn_digit_weights.js),
   benchmarks/emnist_letter_results.json and
   tools/emnist_letter_check_vectors.json (20 vectors with Python
   probabilities for the JS-vs-Python check).

Pure Python standard library only. Run:
    python3 benchmarks/run_emnist_letters.py [--train N] [--epochs E]
    python3 benchmarks/run_emnist_letters.py --pace   # pace measurement
Takes roughly an hour for the default (124,800 images, 3 epochs);
measure the pace first with --pace.
"""

import argparse
import array
import gzip
import json
import os
import random
import struct
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
DEMO_DIR = os.path.join(ROOT, "demo")
sys.path.insert(0, HERE)
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(ROOT, "src"))

from export_digit_model_aug import (  # noqa: E402
    canvas_transform, plain_affine, _to_uint8)
from run_cnn import (  # noqa: E402
    downscale_14x14_3d, one_hot, _scale_grads_in_place,
    cross_entropy_loss, cross_entropy_grad, accuracy,
    confusion_matrix, per_class_accuracy)
from neuralnet import Dense, Activation, softmax  # noqa: E402
from layers import Conv2D, MaxPool2D  # noqa: E402
from optimizers import Adam  # noqa: E402

EMNIST_DIR = os.path.join(ROOT, "data", "emnist")
HF_MIRROR = ("https://huggingface.co/datasets/Heliosoph/EMNIST/"
             "resolve/main/")
NIST_BUNDLE = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
EMNIST_FILES = [
    "emnist-letters-train-images-idx3-ubyte.gz",
    "emnist-letters-train-labels-idx1-ubyte.gz",
    "emnist-letters-test-images-idx3-ubyte.gz",
    "emnist-letters-test-labels-idx1-ubyte.gz",
]
N_TRAIN, N_TEST = 124800, 20800
N_CLASSES = 26
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

MODEL_JSON = os.path.join(ROOT, "data", "emnist_letter_model.json")
RESULTS_JSON = os.path.join(HERE, "emnist_letter_results.json")
OUT_JS = os.path.join(DEMO_DIR, "letter_weights.js")
CHECK_JSON = os.path.join(TOOLS, "emnist_letter_check_vectors.json")
AUG_CACHE = os.path.join(EMNIST_DIR, "letter_train_aug.f32")
AUG_LABELS = os.path.join(EMNIST_DIR, "letter_train_labels.bin")
AUG_META = os.path.join(EMNIST_DIR, "letter_train_aug.json")
CHECKPOINT = os.path.join(EMNIST_DIR, "letter_checkpoint.json")
CHECKPOINT_FORMAT = "emnist-letter-checkpoint-v1"

SEED = 42
DEFAULTS = dict(train_n=N_TRAIN, test_n=N_TEST, epochs=3, lr=0.003,
                batch_size=32, conv_filters=8, hidden=64)


# ---------------------------------------------------------------------------
# EMNIST download + IDX parsing (stdlib only)
# ---------------------------------------------------------------------------

def download_emnist():
    """Fetch the 4 EMNIST Letters .gz files unless already on disk."""
    os.makedirs(EMNIST_DIR, exist_ok=True)
    for name in EMNIST_FILES:
        dest = os.path.join(EMNIST_DIR, name)
        if os.path.exists(dest):
            print(f"  EMNIST already present: {name} "
                  f"({os.path.getsize(dest):,} bytes)")
            continue
        url = HF_MIRROR + name
        print(f"  downloading {url}")
        t0 = time.time()
        req = urllib.request.Request(
            url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s"
              f" -> {dest}")
    return EMNIST_DIR


def _read_idx_images(path):
    """-> (n, [flat 784-byte rows]); verifies IDX magic + 28x28 dims."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 0x803:
        raise ValueError(f"{path}: bad image magic {magic:#x}")
    if (rows, cols) != (28, 28):
        raise ValueError(f"{path}: unexpected dims {(rows, cols)}")
    body = raw[16:]
    if len(body) != n * 784:
        raise ValueError(f"{path}: body {len(body)} bytes, "
                         f"expected {n * 784}")
    return n, [body[i * 784:(i + 1) * 784] for i in range(n)]


def _read_idx_labels(path):
    """-> (n, [labels]); verifies IDX magic."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 0x801:
        raise ValueError(f"{path}: bad label magic {magic:#x}")
    body = raw[8:]
    if len(body) != n:
        raise ValueError(f"{path}: body {len(body)} bytes, expected {n}")
    return n, list(body)


def transpose28(flat784):
    """Stored EMNIST row -> upright row: img[r][c] = stored[c][r].

    The NIST -> MNIST conversion stored every image transposed; a
    plain transpose (NOT a rotation) restores upright letters --
    verified visually on E/T/L/Z samples and on the uppercase means
    of L/F/J (see the module docstring). Returns a flat 784-byte row.
    """
    out = bytearray(784)
    for r in range(28):
        base = r * 28
        for c in range(28):
            out[base + c] = flat784[c * 28 + r]
    return bytes(out)


def load_emnist():
    """-> (x_train, y_train, x_test, y_test).

    Images are flat 784-byte UPRIGHT rows (transposed on load);
    labels are 0-25 (stored label 1-26 minus 1, i.e. A=0 .. Z=25).
    Verifies the official counts and the label range.
    """
    download_emnist()
    n_tr, x_tr = _read_idx_images(os.path.join(
        EMNIST_DIR, EMNIST_FILES[0]))
    _, y_tr_raw = _read_idx_labels(os.path.join(
        EMNIST_DIR, EMNIST_FILES[1]))
    n_te, x_te = _read_idx_images(os.path.join(
        EMNIST_DIR, EMNIST_FILES[2]))
    _, y_te_raw = _read_idx_labels(os.path.join(
        EMNIST_DIR, EMNIST_FILES[3]))
    assert n_tr == N_TRAIN and n_te == N_TEST, (
        f"unexpected EMNIST sizes: train {n_tr}, test {n_te} "
        f"(expected {N_TRAIN}/{N_TEST})")
    assert min(y_tr_raw) == 1 and max(y_tr_raw) == 26, (
        f"train labels out of 1..26: {min(y_tr_raw)}..{max(y_tr_raw)}")
    assert min(y_te_raw) == 1 and max(y_te_raw) == 26, (
        f"test labels out of 1..26: {min(y_te_raw)}..{max(y_te_raw)}")
    from collections import Counter
    ctr, cte = Counter(y_tr_raw), Counter(y_te_raw)
    assert all(v == 4800 for v in ctr.values()), (
        f"train classes not balanced: {dict(sorted(ctr.items()))}")
    assert all(v == 800 for v in cte.values()), (
        f"test classes not balanced: {dict(sorted(cte.items()))}")
    t0 = time.time()
    x_train = [list(transpose28(row)) for row in x_tr]
    x_test = [list(transpose28(row)) for row in x_te]
    y_train = [v - 1 for v in y_tr_raw]
    y_test = [v - 1 for v in y_te_raw]
    print(f"  transposed to upright + mapped labels 1-26 -> A-Z "
          f"({time.time() - t0:.1f}s)")
    return x_train, y_train, x_test, y_test


# ---------------------------------------------------------------------------
# The letter CNN: same architecture as TinyCNN (run_cnn.py), 26 outputs
# ---------------------------------------------------------------------------

def relu3d(x):
    """Element-wise ReLU on a [C][H][W] tensor."""
    return [[[v if v > 0.0 else 0.0 for v in row] for row in ch] for ch in x]


def relu3d_backward(dout, out):
    """dL/dx for ReLU, evaluated at the ReLU output `out` (same shape)."""
    return [[[g if o > 0.0 else 0.0 for g, o in zip(drow, orow)]
             for drow, orow in zip(dch, och)]
            for dch, och in zip(dout, out)]


def flatten3d(x):
    """[C][H][W] -> flat vector, channel-major order."""
    return [v for ch in x for row in ch for v in row]


def unflatten3d(vec, c, h, w):
    """Flat vector -> [C][H][W], the inverse of flatten3d."""
    out = []
    i = 0
    for _ in range(c):
        ch = []
        for _ in range(h):
            ch.append(vec[i:i + w])
            i += w
        out.append(ch)
    return out


class LetterCNN:
    """14x14x1 -> Conv2D(F, 3x3, ReLU) -> MaxPool2D(2x2) -> flatten
    -> Dense(hidden, ReLU) -> Dense(26, softmax). Cross-entropy loss.

    Identical to TinyCNN in benchmarks/run_cnn.py (and to the digit
    demo model in tools/export_cnn_digit_model.py) except the output
    layer has 26 units (A-Z) instead of 10. Conv output is 12x12xF,
    pooled to 6x6xF, so the flattened size is F * 36 (288 for F=8).
    Total parameters for F=8, hidden=64: 20,266.
    """

    def __init__(self, conv_filters=8, hidden=64, n_classes=N_CLASSES,
                 seed=SEED):
        self.conv_filters = conv_filters
        self.hidden = hidden
        self.n_classes = n_classes
        self.flat_size = conv_filters * 6 * 6
        self.conv = Conv2D(1, conv_filters, 3, padding="valid", seed=seed)
        self.pool = MaxPool2D(2)
        rng = random.Random(seed)
        self.dense1 = Dense(self.flat_size, hidden, rng, init="he")
        self.act1 = Activation("relu")
        self.dense2 = Dense(hidden, n_classes, rng, init="xavier")
        self.trainable = [self.conv, self.dense1, self.dense2]

    def forward(self, x):
        """x: [1][14][14] -> softmax probabilities (list of 26)."""
        c = self.conv.forward(x)
        a = relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        return softmax(z)

    def forward_train(self, x):
        """Forward pass that also returns the cache backward() needs."""
        c = self.conv.forward(x)
        a = relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        probs = softmax(z)
        return probs, a

    def backward(self, probs, y_onehot, relu_out):
        """Backpropagate one sample's loss gradient (dL/dz = p - y)."""
        grad = cross_entropy_grad(probs, y_onehot)
        grad = self.dense2.backward(grad)
        grad = self.act1.backward(grad)
        grad = self.dense1.backward(grad)
        grad3 = unflatten3d(grad, self.conv_filters, 6, 6)
        grad3 = self.pool.backward(grad3)
        grad3 = relu3d_backward(grad3, relu_out)
        self.conv.backward(grad3)

    def zero_grad(self):
        for layer in self.trainable:
            layer.zero_grad()

    def predict(self, x):
        probs = self.forward(x)
        return max(range(len(probs)), key=lambda i: probs[i])

    def summary(self):
        conv_params = (self.conv_filters * 1 * 3 * 3 + self.conv_filters)
        d1 = self.flat_size * self.hidden + self.hidden
        d2 = self.hidden * self.n_classes + self.n_classes
        lines = [
            "LetterCNN  14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
            % self.conv_filters,
            f"         -> flatten ({self.flat_size}) -> Dense({self.hidden},"
            f" ReLU) -> Dense({self.n_classes}, softmax)  loss=ce",
            f"  Conv2D  1 -> {self.conv_filters}  ({conv_params} params)",
            f"  Dense   {self.flat_size} -> {self.hidden}  ({d1} params)",
            f"  Dense   {self.hidden} -> {self.n_classes}  ({d2} params)",
            f"  Total trainable parameters: {conv_params + d1 + d2}",
        ]
        return "\n".join(lines)


def flat14_to_3d(flat196):
    """Flat 196 floats (row-major 14x14) -> [1][14][14]."""
    return [[list(flat196[r * 14:(r + 1) * 14]) for r in range(14)]]


# ---------------------------------------------------------------------------
# Augmented training set (mirrors the digit demo) + float32 cache
# ---------------------------------------------------------------------------

def build_augmented_set(x_train, y_train, train_n, seed=SEED):
    """Augment `train_n` images -> (array('f') flat 14x14 floats,
    labels). 80% canvas bbox-fit + jitter, 20% plain affine jitter --
    exactly the digit demo's recipe (tools/export_cnn_digit_model.py).
    Result is cached to data/emnist/letter_train_aug.f32 so a resume
    never re-augments; the cache is deterministic for a fixed seed.
    """
    n_floats = train_n * 196
    cache_ok = False
    if (os.path.exists(AUG_CACHE) and os.path.exists(AUG_LABELS)
            and os.path.exists(AUG_META)
            and os.path.getsize(AUG_CACHE) == n_floats * 4
            and os.path.getsize(AUG_LABELS) == train_n):
        with open(AUG_META) as f:
            meta = json.load(f)
        cache_ok = (meta.get("seed") == seed
                    and meta.get("train_n") == train_n)
    if cache_ok:
        print(f"  augmented set cached: {AUG_CACHE} "
              f"({os.path.getsize(AUG_CACHE):,} bytes)")
        with open(AUG_CACHE, "rb") as f:
            flat = array.array("f")
            flat.frombytes(f.read())
        with open(AUG_LABELS, "rb") as f:
            labels = list(f.read())
        return flat, labels
    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    print(f"  augmenting {train_n} training images (canvas bbox fit + "
          f"rot/shift/scale/dilate/erode) ...", flush=True)
    flat = array.array("f", bytes(4 * n_floats))
    labels = [0] * train_n
    t0 = time.time()
    for k, idx in enumerate(train_idx):
        im, y = x_train[idx], y_train[idx]
        if rng.random() < 0.8:
            t = canvas_transform(im, rng, jitter=True)
        else:
            t = plain_affine(im, rng)
        x14 = downscale_14x14_3d(_to_uint8(t))[0]
        base = k * 196
        for r in range(14):
            flat[base + r * 14:base + (r + 1) * 14] = \
                array.array("f", x14[r])
        labels[k] = y
        if (k + 1) % 20000 == 0:
            print(f"  augmented {k + 1}/{train_n} "
                  f"({time.time() - t0:.0f}s) ...", flush=True)
    with open(AUG_CACHE, "wb") as f:
        f.write(flat.tobytes())
    with open(AUG_LABELS, "wb") as f:
        f.write(bytes(labels))
    with open(AUG_META, "w") as f:
        json.dump({"seed": seed, "train_n": train_n,
                   "examples": train_n, "floats_per_example": 196}, f)
    print(f"  augmented set: {train_n} examples, cached "
          f"({time.time() - t0:.0f}s)")
    return flat, labels


# ---------------------------------------------------------------------------
# Checkpointing (weights + Adam moments + shuffle-rng state)
# ---------------------------------------------------------------------------

def _adam_snapshot(opt, layers):
    snap_layers = []
    for layer in layers:
        m_w, v_w, m_b, v_b = opt._state_for(layer)
        snap_layers.append({
            "m_w": m_w, "v_w": v_w, "m_b": list(m_b), "v_b": list(v_b),
        })
    return {"t": opt.t, "layers": snap_layers}


def _adam_restore(opt, layers, snap):
    opt.t = snap["t"]
    opt._state.clear()
    for layer, ls in zip(layers, snap["layers"]):
        opt._state[id(layer)] = (
            ls["m_w"], ls["v_w"], list(ls["m_b"]), list(ls["v_b"]))


def save_checkpoint(path, net, opt, epochs_done, train_seconds,
                    loss_history, config):
    rng_state = config["shuffle_rng"].getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "conv_filters": net.conv_filters,
        "hidden": net.hidden,
        "n_classes": net.n_classes,
        "seed": config["seed"],
        "lr": config["lr"],
        "batch_size": config["batch_size"],
        "train_n": config["train_n"],
        "epochs": config["epochs"],
        "epochs_done": epochs_done,
        "train_seconds": train_seconds,
        "loss_history": list(loss_history),
        "layers": {
            "conv": {"W": net.conv.W, "b": net.conv.b},
            "dense1": {"W": net.dense1.W, "b": net.dense1.b},
            "dense2": {"W": net.dense2.W, "b": net.dense2.b},
        },
        "adam": _adam_snapshot(opt, net.trainable),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    return path


def load_checkpoint(path, config):
    """Rebuild net + optimiser + progress from a checkpoint file.

    All hyper-parameters must match the checkpoint exactly, except
    ``epochs``: the planned total may be *extended* (e.g. resume a
    5-epoch checkpoint with ``--epochs 10`` to train epochs 6-10), but
    never shrunk below the total the checkpoint was saved with.
    """
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    for key in ("conv_filters", "hidden", "n_classes", "seed", "lr",
                "batch_size", "train_n"):
        if data[key] != config[key]:
            raise ValueError(
                f"{path}: checkpoint config mismatch on {key}: "
                f"{data[key]} != {config[key]}")
    if config["epochs"] < data["epochs"]:
        raise ValueError(
            f"{path}: checkpoint config mismatch on epochs: "
            f"{data['epochs']} != {config['epochs']} (planned total "
            f"may only be extended, never shrunk)")
    net = LetterCNN(conv_filters=data["conv_filters"],
                    hidden=data["hidden"], n_classes=data["n_classes"],
                    seed=data["seed"])
    layers = data["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])
    opt = Adam(lr=data["lr"])
    _adam_restore(opt, net.trainable, data["adam"])
    rng_state = data["rng_state"]
    config["shuffle_rng"].setstate(
        (rng_state[0], tuple(rng_state[1]), rng_state[2]))
    return net, opt, data["epochs_done"], data["train_seconds"], \
        list(data["loss_history"])


# ---------------------------------------------------------------------------
# JS export (same pattern as tools/export_cnn_digit_model.py)
# ---------------------------------------------------------------------------

def _fmt(f):
    return f"{f:.6f}"


def export_js(net, meta, path):
    def mat4(w):
        return "[" + ",".join(
            "[" + ",".join(
                "[" + ",".join(
                    "[" + ",".join(_fmt(v) for v in row) + "]"
                    for row in kernel) + "]"
                for kernel in ch) + "]"
            for ch in w) + "]"

    def mat(rows):
        return "[" + ",".join(
            "[" + ",".join(_fmt(v) for v in row) + "]" for row in rows
        ) + "]"

    def vec(v):
        return "[" + ",".join(_fmt(x) for x in v) + "]"

    js = f"""/* letter_weights.js -- weights for the "Draw a letter" CNN demo.
   Trained by benchmarks/run_emnist_letters.py on the FULL EMNIST
   Letters dataset (124,800 train images, 26 classes A-Z) with the
   same architecture and augmentation as the digit demo
   (tools/export_cnn_digit_model.py): canvas bbox fit + rot +/-15deg,
   shift +/-2.5px, scale, dilate/erode.
   Architecture: 14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
     -> flatten (288) -> Dense(64, ReLU) -> Dense(26, softmax).
   Test accuracy on the FULL EMNIST Letters test set:
   {(meta['test_accuracy'] * 100):.2f}% ({meta['test_correct']}/{meta['test_total']} correct,
   trained on {meta['train_size']} examples, {meta['epochs']} epochs.
   Canvas-equivalent (bbox-transformed) test accuracy:
   {(meta['canvas_accuracy'] * 100):.2f}% ({meta['canvas_correct']}/{meta['test_total']}).
   Plain data, no code: demo/cnn_letter.js does the forward pass.
*/
const LETTER_MODEL_INFO = {{
  testAccuracy: {meta['test_accuracy']:.4f},
  testCorrect: {meta['test_correct']},
  testTotal: {meta['test_total']},
  canvasAccuracy: {meta['canvas_accuracy']:.4f},
  canvasCorrect: {meta['canvas_correct']},
  trainSize: {meta['train_size']},
  epochs: {meta['epochs']},
  hidden: 64,
  convFilters: 8,
  classes: 26,
  letters: "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
  source: "EMNIST Letters (NIST Special Database 19; mirror: huggingface.co/datasets/Heliosoph/EMNIST)",
  preprocessing: "28x28 stored transposed -> transpose to upright -> canvas bbox fit 20x20 + aug (rot +/-15deg, shift +/-2.5px, scale, dilate/erode) -> 2x2 mean-pool -> 14x14, /255"
}};

const LETTER_WEIGHTS = {{
  convW: {mat4(net.conv.W)},
  convB: {vec(net.conv.b)},
  W1: {mat(net.dense1.W)},
  b1: {vec(net.dense1.b)},
  W2: {mat(net.dense2.W)},
  b2: {vec(net.dense2.b)}
}};

if (typeof module !== 'undefined' && module.exports) {{
  module.exports = {{ LETTER_WEIGHTS, LETTER_MODEL_INFO }};
}}
"""
    with open(path, "w") as f:
        f.write(js)


# ---------------------------------------------------------------------------
# Training + evaluation
# ---------------------------------------------------------------------------

def train_epoch(net, opt, Xflat, ytr, ytr_oh, shuffle_rng, batch_size):
    """One epoch over the flat float32 training set. Returns mean loss."""
    idx = list(range(len(ytr)))
    shuffle_rng.shuffle(idx)
    epoch_loss = 0.0
    for start in range(0, len(ytr), batch_size):
        batch = idx[start:start + batch_size]
        net.zero_grad()
        batch_loss = 0.0
        for i in batch:
            x = flat14_to_3d(Xflat[i * 196:(i + 1) * 196])
            probs, relu_out = net.forward_train(x)
            batch_loss += cross_entropy_loss(probs, ytr_oh[i])
            net.backward(probs, ytr_oh[i], relu_out)
        for layer in net.trainable:
            _scale_grads_in_place(layer, 1.0 / len(batch))
        opt.step(net.trainable)
        epoch_loss += batch_loss
    return epoch_loss / len(ytr)


def run(train_n=DEFAULTS["train_n"], test_n=DEFAULTS["test_n"],
        epochs=DEFAULTS["epochs"], lr=DEFAULTS["lr"],
        batch_size=DEFAULTS["batch_size"],
        conv_filters=DEFAULTS["conv_filters"], hidden=DEFAULTS["hidden"],
        seed=SEED, resume=True):
    print("=" * 64)
    print("EMNIST Letters CNN benchmark -- from-scratch network "
          "(stdlib only)")
    print(f"seed: {seed}")
    print("=" * 64)

    # -- data ---------------------------------------------------------------
    print("\n[1/4] data")
    print(f"  source (mirror): {HF_MIRROR}")
    print(f"  NIST bundle (verified byte-identical via CRC32): "
          f"{NIST_BUNDLE}")
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_emnist()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s)")
    print(f"  first train labels (0=A): {y_train[:10]}")
    print(f"  verified: {N_TRAIN} train / {N_TEST} test, labels 0-25, "
          f"4,800/class train, 800/class test")
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(y_train).items()))}")
    print(f"  test  label counts: {dict(sorted(Counter(y_test).items()))}")

    # -- augmented training set (cached) ------------------------------------
    print("\n[2/4] augmented training set")
    Xflat, ytr = build_augmented_set(x_train, y_train, train_n, seed=seed)
    assert len(ytr) == train_n
    ytr_oh = [one_hot(t, N_CLASSES) for t in ytr]

    # -- model / resume ------------------------------------------------------
    print("\n[3/4] model")
    shuffle_rng = random.Random(seed)
    config = dict(conv_filters=conv_filters, hidden=hidden,
                  n_classes=N_CLASSES, seed=seed, lr=lr,
                  batch_size=batch_size, train_n=train_n, epochs=epochs,
                  shuffle_rng=shuffle_rng)
    train_seconds = 0.0
    loss_history = []
    if resume and os.path.exists(CHECKPOINT):
        net, opt, epochs_done, train_seconds, loss_history = \
            load_checkpoint(CHECKPOINT, config)
        print(f"  RESUMED from {CHECKPOINT}: {epochs_done}/{epochs} "
              f"epochs already done ({train_seconds:.1f}s training "
              f"banked)")
    else:
        net = LetterCNN(conv_filters=conv_filters, hidden=hidden,
                        seed=seed)
        opt = Adam(lr=lr)
        epochs_done = 0
        print("  fresh LetterCNN (no checkpoint found)")
    print(net.summary())
    print(f"  epochs={epochs}  lr={lr} (Adam)  batch_size={batch_size}  "
          f"train_n={train_n}")

    # -- train, one epoch at a time, checkpoint after each ------------------
    print("\n[4/4] training (checkpoint after every epoch)")
    for epoch_no in range(epochs_done + 1, epochs + 1):
        t0 = time.time()
        loss = train_epoch(net, opt, Xflat, ytr, ytr_oh, shuffle_rng,
                           batch_size)
        dt = time.time() - t0
        train_seconds += dt
        loss_history.append(loss)
        print(f"  epoch {epoch_no}/{epochs}  loss {loss:.6f} "
              f"({dt:.0f}s this epoch, {train_seconds:.0f}s banked, "
              f"{dt / len(ytr) * 1000:.2f} ms/sample)", flush=True)
        t0 = time.time()
        save_checkpoint(CHECKPOINT, net, opt, epoch_no, train_seconds,
                        loss_history, config)
        print(f"  checkpoint saved -> {CHECKPOINT} "
              f"({time.time() - t0:.1f}s)", flush=True)
    print(f"  training took {train_seconds:.1f}s "
          f"({train_seconds / (epochs * len(ytr)) * 1000:.2f} "
          f"ms/sample)")

    # -- evaluate: full test set, raw + canvas ------------------------------
    print("\n[5/5] evaluation (measured, not estimated)")
    test_idx = list(range(len(x_test)))[:test_n]
    Xte_raw = [downscale_14x14_3d(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    t0 = time.time()
    raw_correct = sum(1 for x, y in zip(Xte_raw, yte)
                      if net.predict(x) == y)
    print(f"  raw: {raw_correct}/{len(yte)} = "
          f"{raw_correct / len(yte) * 100:.2f}% "
          f"({time.time() - t0:.0f}s)", flush=True)
    rng_e = random.Random(0)
    Xte_can = [downscale_14x14_3d(_to_uint8(
        canvas_transform(x_test[i], rng_e, jitter=False)))
        for i in test_idx]
    can_correct = sum(1 for x, y in zip(Xte_can, yte)
                      if net.predict(x) == y)
    print(f"  canvas: {can_correct}/{len(yte)} = "
          f"{can_correct / len(yte) * 100:.2f}% "
          f"({time.time() - t0:.0f}s)", flush=True)
    cm = confusion_matrix(net, Xte_can, yte, n_classes=N_CLASSES)
    pca = per_class_accuracy(cm)
    print("  canvas per-letter %: " +
          " ".join(f"{LETTERS[i]}:{a * 100:.1f}"
                   for i, a in enumerate(pca)))
    print("  confusion matrix, test set (rows=true, cols=predicted):")
    print("       " + " ".join(f"{LETTERS[d]:>4}" for d in range(26)))
    for d, row in enumerate(cm):
        print(f"  {LETTERS[d]:>3}  " + " ".join(f"{v:>4}" for v in row))

    # -- save model + results (full runs only) ------------------------------
    # A --quick or subset run must never overwrite the shipped full-run
    # model + results. Only a run on the full dataset with the default
    # epoch count saves anything (same save guard as run_cnn.py).
    full_run = (train_n >= N_TRAIN and test_n >= N_TEST
                and epochs == DEFAULTS["epochs"])
    model = {
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(26, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "n_classes": N_CLASSES,
        "letters": LETTERS,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "ce",
        "optimizer": "Adam",
        "learning_rate": lr,
        "batch_size": batch_size,
        "seed": seed,
        "preprocessing": ("28x28 stored transposed -> transpose to "
                          "upright -> canvas bbox fit 20x20 + aug "
                          "(rot +/-15deg, shift +/-2.5px, scale, "
                          "dilate/erode) -> 2x2 mean-pool -> 14x14, /255"),
        "train_size": len(ytr),
        "epochs": epochs,
        "test_accuracy": raw_correct / len(yte),
        "test_correct": raw_correct,
        "test_total": len(yte),
        "canvas_accuracy": can_correct / len(yte),
        "canvas_correct": can_correct,
        "per_class_canvas_accuracy": pca,
        "confusion_matrix_canvas": cm,
        "training_time_seconds": round(train_seconds, 2),
        "layers": {
            "conv": {"W": net.conv.W, "b": net.conv.b},
            "dense1": {"W": net.dense1.W, "b": net.dense1.b},
            "dense2": {"W": net.dense2.W, "b": net.dense2.b},
        },
    }
    results = {
        "dataset": "EMNIST Letters",
        "source_mirror": HF_MIRROR,
        "source_bundle_nist": NIST_BUNDLE,
        "source_files": EMNIST_FILES,
        "source_verification": (
            "Downloaded .gz files are byte-identical to NIST's official "
            "gzip.zip members (CRC32 + uncompressed size from the zip "
            "central directory, checked with HTTP range requests). "
            "Images stored transposed; transposed to upright on load."),
        "full_dataset": {"train": N_TRAIN, "test": N_TEST,
                         "image_size": "28x28", "classes": 26,
                         "labels": "1-26 stored, mapped to A-Z (0-25)"},
        "seed": seed,
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(26, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "n_classes": N_CLASSES,
        "letters": LETTERS,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "cross-entropy",
        "preprocessing": ("28x28 stored transposed -> transpose to "
                          "upright -> canvas bbox fit 20x20 + aug "
                          "(rot +/-15deg, shift +/-2.5px, scale, "
                          "dilate/erode) -> 2x2 mean-pool -> 14x14, "
                          "pixels scaled to [0, 1]"),
        "train_subset": train_n,
        "test_subset": test_n,
        "epochs": epochs,
        "learning_rate": lr,
        "batch_size": batch_size,
        "optimizer": "mini-batch Adam (from-scratch backprop, stdlib only)",
        "train_accuracy": None,
        "test_accuracy": raw_correct / len(yte),
        "test_correct": raw_correct,
        "test_total": len(yte),
        "canvas_accuracy": can_correct / len(yte),
        "canvas_correct": can_correct,
        "confusion_matrix_test_canvas": cm,
        "per_class_test_accuracy_canvas": pca,
        "final_train_loss": loss_history[-1],
        "loss_history": loss_history,
        "training_time_seconds": round(train_seconds, 2),
        "model_file": "data/emnist_letter_model.json",
        "checkpoint_file": "data/emnist/letter_checkpoint.json",
    }
    if full_run:
        with open(MODEL_JSON, "w") as f:
            json.dump(model, f)
        print(f"\n  saved weights -> {MODEL_JSON} "
              f"({os.path.getsize(MODEL_JSON):,} bytes)")
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  saved results -> {RESULTS_JSON}")
        meta = {
            "hidden": hidden,
            "epochs": epochs,
            "train_size": len(ytr),
            "test_total": len(yte),
            "test_correct": raw_correct,
            "test_accuracy": raw_correct / len(yte),
            "canvas_correct": can_correct,
            "canvas_accuracy": can_correct / len(yte),
        }
        export_js(net, meta, OUT_JS)
        print(f"  weights exported -> {OUT_JS} "
              f"({os.path.getsize(OUT_JS):,} bytes)")
        check = {"vectors": []}
        for i in range(20):
            x = Xte_raw[i]
            flat = [v for ch in x for row in ch for v in row]
            probs = net.forward(x)
            check["vectors"].append({
                "label": yte[i],
                "letter": LETTERS[yte[i]],
                "input": [round(v, 6) for v in flat],
                "python_pred": max(range(26), key=lambda j: probs[j]),
                "python_probs": [round(p, 6) for p in probs],
            })
        with open(CHECK_JSON, "w") as f:
            json.dump(check, f)
        print(f"  check vectors written -> {CHECK_JSON}")
    else:
        print("\n  (subset/quick run: weights NOT saved -- only a full run "
              "with default epochs updates the shipped model)")

    print("\n" + "=" * 64)
    print(f"RESULT  EMNIST Letters CNN: raw {raw_correct / len(yte) * 100:.2f}% "
          f"({raw_correct}/{len(yte)}), canvas "
          f"{can_correct / len(yte) * 100:.2f}% ({can_correct}/{len(yte)})")
    print(f"        {train_seconds:.0f}s training, {len(ytr)} examples, "
          f"{epochs} epochs")
    print("=" * 64)
    return results


def pace():
    """Measure the training pace on a small run and project the full run.

    Augments 2,000 images and trains 1 epoch on them; prints the
    measured ms/sample for augmentation and training plus the projected
    full-run cost (124,800 images x 3 epochs). Saves nothing.
    """
    print("=" * 64)
    print("EMNIST Letters -- pace measurement (no training artefacts saved)")
    print("=" * 64)
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_emnist()
    print(f"  load: {time.time() - t0:.1f}s")
    n = 2000
    t0 = time.time()
    # augment a fresh 2,000 (bypass the cache so the timing is real)
    rng = random.Random(SEED)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:n]
    flat = array.array("f", bytes(4 * n * 196))
    for k, idx in enumerate(train_idx):
        im = x_train[idx]
        if rng.random() < 0.8:
            t = canvas_transform(im, rng, jitter=True)
        else:
            t = plain_affine(im, rng)
        x14 = downscale_14x14_3d(_to_uint8(t))[0]
        base = k * 196
        for r in range(14):
            flat[base + r * 14:base + (r + 1) * 14] = \
                array.array("f", x14[r])
    aug_s = time.time() - t0
    print(f"  augmentation: {aug_s:.1f}s for {n} images "
          f"({aug_s / n * 1000:.1f} ms/image)")
    ytr = [y_train[i] for i in train_idx]
    ytr_oh = [one_hot(t, N_CLASSES) for t in ytr]
    net = LetterCNN(seed=SEED)
    opt = Adam(lr=DEFAULTS["lr"])
    shuffle_rng = random.Random(SEED)
    t0 = time.time()
    loss = train_epoch(net, opt, flat, ytr, ytr_oh, shuffle_rng,
                       DEFAULTS["batch_size"])
    tr_s = time.time() - t0
    print(f"  training: {tr_s:.1f}s for {n} samples, 1 epoch, "
          f"loss {loss:.4f} ({tr_s / n * 1000:.2f} ms/sample)")
    full_aug = aug_s / n * N_TRAIN
    full_tr = tr_s / n * N_TRAIN * DEFAULTS["epochs"]
    print(f"\n  PROJECTED full run ({N_TRAIN} images, "
          f"{DEFAULTS['epochs']} epochs):")
    print(f"    augmentation (once): ~{full_aug / 60:.1f} min")
    print(f"    training:            ~{full_tr / 60:.1f} min "
          f"({full_tr / DEFAULTS['epochs'] / 60:.1f} min/epoch)")
    print(f"    total:               ~{(full_aug + full_tr) / 60:.1f} min "
          f"(+ a few minutes for the 20,800-image eval)")
    print("=" * 64)


def main():
    ap = argparse.ArgumentParser(description="EMNIST Letters CNN "
                                             "(stdlib only)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 200 train / 100 test, 1 epoch")
    ap.add_argument("--pace", action="store_true",
                    help="pace measurement only: augment + train 2,000 "
                         "images, 1 epoch, print projections, save nothing")
    ap.add_argument("--train-n", type=int, default=DEFAULTS["train_n"])
    ap.add_argument("--test-n", type=int, default=DEFAULTS["test_n"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore any existing checkpoint, start fresh")
    args = ap.parse_args()
    if args.pace:
        pace()
    elif args.quick:
        run(train_n=200, test_n=100, epochs=1, lr=args.lr,
            batch_size=args.batch_size, seed=args.seed,
            resume=False)
    else:
        run(train_n=args.train_n, test_n=args.test_n, epochs=args.epochs,
            lr=args.lr, batch_size=args.batch_size, seed=args.seed,
            resume=not args.no_resume)


if __name__ == "__main__":
    main()
