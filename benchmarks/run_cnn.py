"""
run_cnn.py -- tiny CNN MNIST benchmark for the from-scratch neural network.

    python3 benchmarks/run_cnn.py            # full benchmark (default)
    python3 benchmarks/run_cnn.py --quick    # tiny smoke run (fast)

What it does
------------
1. Loads MNIST (60,000 train / 10,000 test, 28x28 greyscale) from
   data/mnist.npz (downloaded from
   https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
   if it is not already there) and parses it with a minimal pure-Python
   .npy reader (stdlib only: zipfile + struct + ast) -- no numpy.
2. Downscales each 28x28 image to 14x14 by averaging 2x2 blocks and
   scales pixels to [0, 1].
3. Trains a TINY CNN from src/layers.py + src/neuralnet.py (stdlib only):
       14x14x1 -> Conv2D(8 filters, 3x3, ReLU) -> MaxPool2D(2x2)
                -> flatten (288) -> Dense(64, ReLU) -> Dense(10, softmax)
   cross-entropy, mini-batch Adam (src/optimizers.py).
4. Reports REAL measured train/test accuracy, per-class accuracy and a
   confusion matrix, and saves:
     data/cnn_model.json         -- trained weights + biases (plain JSON)
     benchmarks/cnn_results.json -- every number + the exact config

Deterministic: fixed seed (42) everywhere; the seed is printed.

Default config: the FULL dataset — 60,000 train / 10,000 test,
4 epochs, Adam lr 0.003, batch size 32. Pure-Python convolution is
slow; a full run takes roughly 40 minutes. Use --train-n / --test-n
for a smaller run.

Baseline to beat (benchmarks/mnist_results.json, MLP 196->64->10):
  FULL dataset, 60,000 train / 10,000 test, 5 epochs, SGD lr 0.1:
  test accuracy 96.31% (9,631/10,000) in 1935 s. The CNN trains on the
  SAME full dataset and is evaluated on the SAME 10,000 test images,
  so the comparison is paired and fair.
"""

import argparse
import ast
import json
import math
import os
import random
import struct
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from neuralnet import (Dense, Activation, softmax, cross_entropy_loss,  # noqa: E402
                       cross_entropy_grad)
from layers import Conv2D, MaxPool2D  # noqa: E402
from optimizers import Adam  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_NPZ = os.path.join(DATA_DIR, "mnist.npz")
MODEL_JSON = os.path.join(DATA_DIR, "cnn_model.json")
RESULTS_JSON = os.path.join(BENCH_DIR, "cnn_results.json")

SEED = 42
DEFAULTS = dict(train_n=60000, test_n=10000, epochs=4, lr=0.003,
                batch_size=32, conv_filters=8, hidden=64)


# ---------------------------------------------------------------------------
# MNIST download + minimal .npy reader (stdlib only)
# ---------------------------------------------------------------------------

def download_mnist(url=MNIST_URL, dest=MNIST_NPZ):
    """Fetch the .npz unless it is already on disk. Returns the path."""
    if os.path.exists(dest):
        print(f"  MNIST already present: {dest} "
              f"({os.path.getsize(dest):,} bytes)")
        return dest
    print(f"  downloading {url}")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(data)
    print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s -> {dest}")
    return dest


def read_npy(zf, name):
    """Read one array from an open ZipFile of .npy members.

    Only the format this file actually uses is supported: C order,
    unsigned byte ('|u1'). Returns (shape, bytes).
    """
    raw = zf.read(name)
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{name}: not a .npy file (bad magic)")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        header_start, body_start = 10, 10 + hlen
    elif major in (2, 3):
        hlen = struct.unpack("<I", raw[8:12])[0]
        header_start, body_start = 12, 12 + hlen
    else:
        raise ValueError(f"{name}: unsupported .npy version {major}")
    header = ast.literal_eval(
        raw[header_start:body_start].decode("latin1").strip())
    if header["fortran_order"] or header["descr"] != "|u1":
        raise ValueError(f"{name}: unexpected header {header}")
    shape = tuple(header["shape"])
    body = raw[body_start:]
    n = 1
    for s in shape:
        n *= s
    if len(body) != n:
        raise ValueError(f"{name}: body {len(body)} bytes, expected {n}")
    return shape, body


def load_mnist_npz(path=MNIST_NPZ):
    """-> (x_train, y_train, x_test, y_test); images are flat 784-byte rows."""
    with zipfile.ZipFile(path) as zf:
        members = zf.namelist()
        for needed in ("x_train.npy", "y_train.npy",
                       "x_test.npy", "y_test.npy"):
            if needed not in members:
                raise ValueError(f"{path}: missing {needed} (has {members})")
        (n_tr, h, w), x_tr = read_npy(zf, "x_train.npy")
        (n_te, h2, w2), x_te = read_npy(zf, "x_test.npy")
        _, y_tr = read_npy(zf, "y_train.npy")
        _, y_te = read_npy(zf, "y_test.npy")
    assert (h, w) == (28, 28) == (h2, w2)
    x_train = [list(x_tr[i * 784:(i + 1) * 784]) for i in range(n_tr)]
    x_test = [list(x_te[i * 784:(i + 1) * 784]) for i in range(n_te)]
    return x_train, list(y_tr), x_test, list(y_te)


# ---------------------------------------------------------------------------
# Preprocessing: 28x28 -> 14x14x1 by 2x2 block average, pixels to [0, 1]
# ---------------------------------------------------------------------------

def downscale_14x14_3d(img28):
    """img28: flat list of 784 pixel values (0-255) -> [1][14][14] floats."""
    ch = []
    for br in range(14):
        row = []
        for bc in range(14):
            s = 0
            for dr in (0, 1):
                base = (2 * br + dr) * 28 + 2 * bc
                s += img28[base] + img28[base + 1]
            row.append(s / (4.0 * 255.0))
        ch.append(row)
    return [ch]


def one_hot(label, n_classes=10):
    vec = [0.0] * n_classes
    vec[label] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Small tensor helpers (the conv feature maps are 3-D; Dense works on
# flat vectors, so the network needs ReLU/flatten in 3-D too)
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


def _scale_grads_in_place(layer, scale):
    """Multiply a layer's accumulated grad_w / grad_b by `scale`.

    Used to average the batch gradient before the optimiser step, so
    the learning rate means the same thing whatever the batch size.
    Works for any nesting depth (Dense matrices, Conv2D 4-D kernels).
    """
    def rec(struct):
        for i, v in enumerate(struct):
            if isinstance(v, list):
                rec(v)
            else:
                struct[i] = v * scale
    rec(layer.grad_w)
    for j in range(len(layer.grad_b)):
        layer.grad_b[j] *= scale


# ---------------------------------------------------------------------------
# The tiny CNN
# ---------------------------------------------------------------------------

class TinyCNN:
    """14x14x1 -> Conv2D(F, 3x3, ReLU) -> MaxPool2D(2x2) -> flatten
    -> Dense(hidden, ReLU) -> Dense(10, softmax). Cross-entropy loss.

    Conv output is 12x12xF (valid padding), pooled to 6x6xF, so the
    flattened size is F * 36 (288 for F=8).
    """

    def __init__(self, conv_filters=8, hidden=64, seed=SEED):
        self.conv_filters = conv_filters
        self.hidden = hidden
        self.flat_size = conv_filters * 6 * 6
        self.conv = Conv2D(1, conv_filters, 3, padding="valid", seed=seed)
        self.pool = MaxPool2D(2)
        rng = random.Random(seed)
        self.dense1 = Dense(self.flat_size, hidden, rng, init="he")
        self.act1 = Activation("relu")
        self.dense2 = Dense(hidden, 10, rng, init="xavier")
        self.trainable = [self.conv, self.dense1, self.dense2]

    def forward(self, x):
        """x: [1][14][14] -> softmax probabilities (list of 10)."""
        c = self.conv.forward(x)
        a = relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        return softmax(z)

    def forward_train(self, x):
        """Forward pass that also returns the caches backward() needs."""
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
        d2 = self.hidden * 10 + 10
        lines = [
            "TinyCNN  14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
            % self.conv_filters,
            f"         -> flatten ({self.flat_size}) -> Dense({self.hidden}, ReLU)"
            " -> Dense(10, softmax)  loss=ce",
            f"  Conv2D  1 -> {self.conv_filters}  ({conv_params} params)",
            f"  Dense   {self.flat_size} -> {self.hidden}  ({d1} params)",
            f"  Dense   {self.hidden} -> 10  ({d2} params)",
            f"  Total trainable parameters: {conv_params + d1 + d2}",
        ]
        return "\n".join(lines)


def accuracy(net, X, y):
    correct = sum(1 for x, t in zip(X, y) if net.predict(x) == t)
    return correct / len(y) if y else 0.0


def confusion_matrix(net, X, y, n_classes=10):
    """rows = true digit, columns = predicted digit."""
    cm = [[0] * n_classes for _ in range(n_classes)]
    for x, t in zip(X, y):
        cm[t][net.predict(x)] += 1
    return cm


def per_class_accuracy(cm):
    out = []
    for c, row in enumerate(cm):
        total = sum(row)
        out.append(row[c] / total if total else 0.0)
    return out


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run(train_n=DEFAULTS["train_n"], test_n=DEFAULTS["test_n"],
        epochs=DEFAULTS["epochs"], lr=DEFAULTS["lr"],
        batch_size=DEFAULTS["batch_size"],
        conv_filters=DEFAULTS["conv_filters"], hidden=DEFAULTS["hidden"],
        seed=SEED):
    print("=" * 64)
    print("MNIST CNN benchmark -- from-scratch network (stdlib only)")
    print(f"seed: {seed}")
    print("=" * 64)

    # -- data ---------------------------------------------------------------
    print("\n[1/4] data")
    print(f"  source URL: {MNIST_URL}")
    download_mnist()
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_mnist_npz()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s)")
    print(f"  first train labels: {y_train[:10]}  "
          f"(canonical MNIST starts 5, 0, 4, 1, 9, 2, 1, 3, 1, 4)")
    assert len(x_train) == 60000 and len(x_test) == 10000, \
        "unexpected MNIST sizes"
    assert y_train[:10] == [5, 0, 4, 1, 9, 2, 1, 3, 1, 4], \
        f"first train labels are not canonical: {y_train[:10]}"
    print("  verified: 60,000 train / 10,000 test, canonical first labels")

    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    train_idx, test_idx = train_idx[:train_n], test_idx[:test_n]

    t0 = time.time()
    Xtr = [downscale_14x14_3d(x_train[i]) for i in train_idx]
    ytr = [y_train[i] for i in train_idx]
    Xte = [downscale_14x14_3d(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    print(f"  downscaled to 14x14 (1 channel), pixels scaled to [0, 1] "
          f"({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr)} train / {len(Xte)} test "
          f"(seeded shuffle, seed={seed})")
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(ytr).items()))}")
    print(f"  test  label counts: {dict(sorted(Counter(yte).items()))}")

    # -- model --------------------------------------------------------------
    print("\n[2/4] model")
    net = TinyCNN(conv_filters=conv_filters, hidden=hidden, seed=seed)
    print(net.summary())
    print(f"  epochs={epochs}  lr={lr} (Adam)  batch_size={batch_size}")

    # -- train --------------------------------------------------------------
    print("\n[3/4] training")
    opt = Adam(lr=lr)
    ytr_oh = [one_hot(t) for t in ytr]
    history = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        idx = list(range(len(Xtr)))
        rng.shuffle(idx)
        epoch_loss = 0.0
        for start in range(0, len(Xtr), batch_size):
            batch = idx[start:start + batch_size]
            net.zero_grad()
            batch_loss = 0.0
            for i in batch:
                probs, relu_out = net.forward_train(Xtr[i])
                batch_loss += cross_entropy_loss(probs, ytr_oh[i])
                net.backward(probs, ytr_oh[i], relu_out)
            for layer in net.trainable:
                _scale_grads_in_place(layer, 1.0 / len(batch))
            opt.step(net.trainable)
            epoch_loss += batch_loss
        epoch_loss /= len(Xtr)
        history.append(epoch_loss)
        print(f"  epoch {epoch:6d}  loss {epoch_loss:.6f}")
    train_time = time.time() - t0
    print(f"  training took {train_time:.1f}s "
          f"({train_time / epochs:.1f}s/epoch, "
          f"{train_time / (epochs * len(Xtr)) * 1000:.2f} ms/sample)")

    # -- evaluate -----------------------------------------------------------
    print("\n[4/4] evaluation (measured, not estimated)")
    t0 = time.time()
    train_acc = accuracy(net, Xtr, ytr)
    test_acc = accuracy(net, Xte, yte)
    eval_time = time.time() - t0
    train_correct = int(round(train_acc * len(ytr)))
    test_correct = int(round(test_acc * len(yte)))
    print(f"  train accuracy: {train_acc * 100:.2f}% "
          f"({train_correct}/{len(ytr)})")
    print(f"  test  accuracy: {test_acc * 100:.2f}% "
          f"({test_correct}/{len(yte)})")
    print(f"  evaluation took {eval_time:.1f}s")
    cm = confusion_matrix(net, Xte, yte)
    print("  confusion matrix, test set (rows=true, cols=predicted):")
    print("       " + " ".join(f"{d:>4}" for d in range(10)))
    for d, row in enumerate(cm):
        print(f"  {d:>3}  " + " ".join(f"{v:>4}" for v in row))
    pca = per_class_accuracy(cm)
    print("  per-class test accuracy (%):")
    print("       " + " ".join(f"{a * 100:4.1f}" for a in pca))

    # -- save model (full runs only) ----------------------------------------
    # A --quick or subset run must never overwrite the shipped full-run
    # model + results (a smoke run once did exactly that). Only a run on
    # the full dataset with the default epoch count saves anything.
    full_run = (train_n >= len(x_train) and test_n >= len(x_test)
                and epochs == DEFAULTS["epochs"])
    model = {
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(10, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "ce",
        "optimizer": "Adam",
        "learning_rate": lr,
        "batch_size": batch_size,
        "seed": seed,
        "preprocessing": "28x28 -> 14x14 by 2x2 block average, pixels / 255",
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "layers": {
            "conv": {"W": net.conv.W, "b": net.conv.b},
            "dense1": {"W": net.dense1.W, "b": net.dense1.b},
            "dense2": {"W": net.dense2.W, "b": net.dense2.b},
        },
    }
    if full_run:
        with open(MODEL_JSON, "w") as f:
            json.dump(model, f)
        print(f"\n  saved weights -> {MODEL_JSON} "
              f"({os.path.getsize(MODEL_JSON):,} bytes)")
    else:
        print("\n  (subset/quick run: weights NOT saved — only a full run "
              "with default epochs updates the shipped model)")

    results = {
        "dataset": "MNIST",
        "source_url": MNIST_URL,
        "source_file": "data/mnist.npz",
        "full_dataset": {"train": len(x_train), "test": len(x_test),
                         "image_size": "28x28"},
        "seed": seed,
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(10, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "cross-entropy",
        "preprocessing": "downscale 28x28 -> 14x14 (2x2 block average), "
                         "pixels scaled to [0, 1]",
        "train_subset": train_n,
        "test_subset": test_n,
        "epochs": epochs,
        "learning_rate": lr,
        "batch_size": batch_size,
        "optimizer": "mini-batch Adam (from-scratch backprop, stdlib only)",
        "train_accuracy": train_acc,
        "train_correct": train_correct,
        "train_total": len(ytr),
        "test_accuracy": test_acc,
        "test_correct": test_correct,
        "test_total": len(yte),
        "confusion_matrix_test": cm,
        "per_class_test_accuracy": pca,
        "final_train_loss": history[-1],
        "loss_history": history,
        "training_time_seconds": round(train_time, 2),
        "evaluation_time_seconds": round(eval_time, 2),
        "model_file": "data/cnn_model.json",
        "mlp_baseline_test_accuracy": 0.9631,
        "mlp_baseline": ("MLP 196->64->10, FULL dataset, 60,000 train / "
                         "10,000 test, 5 epochs, SGD lr 0.1: test 96.31% "
                         "in 1935 s (benchmarks/mnist_results.json)"),
    }
    if full_run:
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  saved results -> {RESULTS_JSON}")
    else:
        print("  (subset/quick run: results NOT saved — only a full run "
              "with default epochs updates the shipped results)")

    print("\n" + "=" * 64)
    print(f"RESULT  CNN test accuracy: {test_acc * 100:.2f}% "
          f"({test_correct}/{len(yte)})  |  train: {train_acc * 100:.2f}%  "
          f"|  {train_time:.0f}s training")
    print(f"        MLP baseline test: 96.31%  "
          f"(delta {test_acc * 100 - 96.31:+.2f} pp)")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(description="tiny CNN MNIST benchmark "
                                             "(stdlib only)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 200 train / 100 test, 1 epoch")
    ap.add_argument("--train-n", type=int, default=DEFAULTS["train_n"])
    ap.add_argument("--test-n", type=int, default=DEFAULTS["test_n"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--conv-filters", type=int,
                    default=DEFAULTS["conv_filters"])
    ap.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.quick:
        run(train_n=200, test_n=100, epochs=1, lr=args.lr,
            batch_size=args.batch_size, conv_filters=args.conv_filters,
            hidden=args.hidden, seed=args.seed)
    else:
        run(train_n=args.train_n, test_n=args.test_n, epochs=args.epochs,
            lr=args.lr, batch_size=args.batch_size,
            conv_filters=args.conv_filters, hidden=args.hidden,
            seed=args.seed)


if __name__ == "__main__":
    main()
