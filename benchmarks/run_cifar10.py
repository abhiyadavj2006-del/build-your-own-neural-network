"""
run_cifar10.py -- CIFAR-10 benchmark for the from-scratch neural network.

    python3 benchmarks/run_cifar10.py            # default benchmark
    python3 benchmarks/run_cifar10.py --quick    # tiny smoke run (fast)

What it does
------------
1. Downloads CIFAR-10 (50,000 train / 10,000 test, 32x32 colour) from
   the official source, https://www.cs.toronto.edu/~kriz/
   cifar-10-python.tar.gz (a ~170 MB tar.gz of pickled batches), into
   data/cifar-10-python.tar.gz and extracts it to
   data/cifar-10-batches-py/, unless already there.
2. Loads the batches with Python's pickle module (stdlib). NOTE on
   honesty: the official batches store each batch's images as a numpy
   array, so unpickling them requires numpy to be importable -- numpy
   is used ONLY by pickle to reconstruct the arrays in the official
   file. The arrays are converted to plain Python lists immediately
   (via .tolist()), and NO numpy code runs anywhere in the model,
   the training loop, or the evaluation. If numpy is not installed,
   loading fails with a clear error instead of silently faking data.
3. Downscales each 32x32x3 image to 16x16x3 by averaging 2x2 blocks
   per channel and scales pixels to [0, 1].
4. Trains a SMALL CNN from src/layers.py + src/neuralnet.py
   (stdlib only):
       16x16x3 -> Conv2D(8 filters, 3x3, ReLU) -> MaxPool2D(2x2)
                -> flatten (392) -> Dense(64, ReLU) -> Dense(10, softmax)
   cross-entropy, mini-batch Adam, with cheap horizontal-flip
   augmentation (each training image is flipped left-right with
   probability 0.5 each epoch).
5. Reports REAL measured train/test accuracy and a confusion matrix,
   and saves:
     benchmarks/cifar10_results.json -- every number + the exact config

Classes (0-9): airplane, automobile, bird, cat, deer, dog, frog,
horse, ship, truck.

Deterministic: fixed seed (42) everywhere; the seed is printed.

Default config (deliberately SMALL -- this box is shared with a full
MNIST training run, and pure-Python convolution on 3 channels is
slow): 2,000 train / 500 test, 3 epochs, Adam lr 0.003, batch size 32.
Use --train-n / --test-n / --epochs to change the subsets.
"""

import argparse
import json
import os
import pickle
import random
import sys
import tarfile
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from neuralnet import (Dense, Activation, softmax, cross_entropy_loss,  # noqa: E402
                       cross_entropy_grad)
from layers import Conv2D, MaxPool2D  # noqa: E402
from optimizers import Adam  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_TAR = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
CIFAR_DIR = os.path.join(DATA_DIR, "cifar-10-batches-py")
RESULTS_JSON = os.path.join(BENCH_DIR, "cifar10_results.json")

SEED = 42
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
DEFAULTS = dict(train_n=2000, test_n=500, epochs=3, lr=0.003,
                batch_size=32, conv_filters=8, hidden=64)


# ---------------------------------------------------------------------------
# CIFAR-10 download + extraction + pickle loading
# ---------------------------------------------------------------------------

def download_cifar(url=CIFAR_URL, dest=CIFAR_TAR):
    """Fetch the tar.gz unless it is already on disk. Returns the path."""
    if os.path.exists(dest):
        print(f"  CIFAR-10 already present: {dest} "
              f"({os.path.getsize(dest):,} bytes)")
        return dest
    print(f"  downloading {url} (~170 MB -- this can take a few minutes)")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        data = bytearray()
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            data += chunk
            if total:
                print(f"    {len(data) / 1048576:.0f} / "
                      f"{total / 1048576:.0f} MB", end="\r")
    print()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(bytes(data))
    print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s"
          f" -> {dest}")
    return dest


def extract_cifar(tar_path=CIFAR_TAR, dest_dir=DATA_DIR):
    """Extract the tarball unless the batches dir is already there."""
    if os.path.isdir(CIFAR_DIR):
        print(f"  CIFAR-10 already extracted: {CIFAR_DIR}")
        return CIFAR_DIR
    print(f"  extracting {tar_path}")
    t0 = time.time()
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(dest_dir)
    print(f"  extracted in {time.time() - t0:.1f}s -> {CIFAR_DIR}")
    return CIFAR_DIR


def _load_batch(path):
    """Load one pickled CIFAR-10 batch -> (images, labels).

    Images come back as plain lists of 3072 ints (channel-major:
    R 1024, G 1024, B 1024, each 32x32 row-major); labels as ints.
    The batches are Python-2 pickles, so keys are bytes.
    """
    with open(path, "rb") as f:
        try:
            batch = pickle.load(f, encoding="bytes")
        except ImportError as exc:
            raise RuntimeError(
                "CIFAR-10 batches store images as numpy arrays, so "
                "unpickling them needs numpy installed (used ONLY to "
                "reconstruct the arrays in the official file -- the "
                "network itself is pure stdlib). Install numpy and "
                "retry; no data was faked.") from exc
    data = batch[b"data"]
    # numpy array -> plain Python lists immediately; nothing downstream
    # ever sees a numpy object.
    if hasattr(data, "tolist"):
        data = data.tolist()
    labels = batch[b"labels"]
    if hasattr(labels, "tolist"):
        labels = labels.tolist()
    return data, [int(y) for y in labels]


def load_cifar10(data_dir=CIFAR_DIR):
    """-> (x_train, y_train, x_test, y_test, class_names).

    Verifies the canonical CIFAR-10 sizes (50,000 train / 10,000 test)
    and that every image is 3072 bytes with labels in 0..9.
    """
    with open(os.path.join(data_dir, "batches.meta"), "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
             for n in meta[b"label_names"]]
    assert names == CLASSES, f"unexpected class names: {names}"
    x_train, y_train = [], []
    for i in range(1, 6):
        data, labels = _load_batch(
            os.path.join(data_dir, f"data_batch_{i}"))
        x_train.extend(data)
        y_train.extend(labels)
    x_test, y_test = _load_batch(os.path.join(data_dir, "test_batch"))
    assert len(x_train) == 50000 and len(x_test) == 10000, \
        f"unexpected CIFAR-10 sizes: {len(x_train)} / {len(x_test)}"
    assert all(len(img) == 3072 for img in x_train[:100] + x_test[:100]), \
        "unexpected image length"
    assert set(y_train) <= set(range(10)) and set(y_test) <= set(range(10)), \
        "label out of range 0..9"
    return x_train, y_train, x_test, y_test, names


# ---------------------------------------------------------------------------
# Preprocessing: 32x32x3 -> 16x16x3 by 2x2 block average, pixels to [0, 1]
# ---------------------------------------------------------------------------

def downscale_16x16_3d(img3072):
    """img3072: flat list of 3072 bytes (R 1024, G 1024, B 1024)
    -> [3][16][16] floats in [0, 1]."""
    out = []
    for c in range(3):
        base_c = c * 1024
        ch = []
        for br in range(16):
            row = []
            for bc in range(16):
                s = 0
                for dr in (0, 1):
                    base = base_c + (2 * br + dr) * 32 + 2 * bc
                    s += img3072[base] + img3072[base + 1]
                row.append(s / (4.0 * 255.0))
            ch.append(row)
        out.append(ch)
    return out


def flip_horizontal(img):
    """Mirror a [C][H][W] image left-right (cheap augmentation)."""
    return [[list(reversed(row)) for row in ch] for ch in img]


def one_hot(label, n_classes=10):
    vec = [0.0] * n_classes
    vec[label] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Small tensor helpers (same pattern as run_cnn.py)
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
    """Multiply a layer's accumulated grad_w / grad_b by `scale`."""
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
# The small CIFAR CNN
# ---------------------------------------------------------------------------

class SmallCifarCNN:
    """16x16x3 -> Conv2D(F, 3x3, ReLU) -> MaxPool2D(2x2) -> flatten
    -> Dense(hidden, ReLU) -> Dense(10, softmax). Cross-entropy loss.

    Conv output is 14x14xF (valid padding), pooled to 7x7xF, so the
    flattened size is F * 49 (392 for F=8).
    """

    def __init__(self, conv_filters=8, hidden=64, seed=SEED):
        self.conv_filters = conv_filters
        self.hidden = hidden
        self.flat_size = conv_filters * 7 * 7
        self.conv = Conv2D(3, conv_filters, 3, padding="valid", seed=seed)
        self.pool = MaxPool2D(2)
        rng = random.Random(seed)
        self.dense1 = Dense(self.flat_size, hidden, rng, init="he")
        self.act1 = Activation("relu")
        self.dense2 = Dense(hidden, 10, rng, init="xavier")
        self.trainable = [self.conv, self.dense1, self.dense2]

    def forward(self, x):
        """x: [3][16][16] -> softmax probabilities (list of 10)."""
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
        grad3 = unflatten3d(grad, self.conv_filters, 7, 7)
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
        conv_params = (self.conv_filters * 3 * 3 * 3 + self.conv_filters)
        d1 = self.flat_size * self.hidden + self.hidden
        d2 = self.hidden * 10 + 10
        lines = [
            "SmallCifarCNN  16x16x3 -> Conv2D(%d, 3x3, ReLU) -> "
            "MaxPool2D(2x2)" % self.conv_filters,
            f"         -> flatten ({self.flat_size}) -> Dense({self.hidden}, "
            "ReLU) -> Dense(10, softmax)  loss=ce",
            f"  Conv2D  3 -> {self.conv_filters}  ({conv_params} params)",
            f"  Dense   {self.flat_size} -> {self.hidden}  ({d1} params)",
            f"  Dense   {self.hidden} -> 10  ({d2} params)",
            f"  Total trainable parameters: {conv_params + d1 + d2}",
        ]
        return "\n".join(lines)


def accuracy(net, X, y):
    correct = sum(1 for x, t in zip(X, y) if net.predict(x) == t)
    return correct / len(y) if y else 0.0


def confusion_matrix(net, X, y, n_classes=10):
    """rows = true class, columns = predicted class."""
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
        seed=SEED, augment=True):
    print("=" * 64)
    print("CIFAR-10 benchmark -- from-scratch network (stdlib only)")
    print(f"seed: {seed}")
    print("=" * 64)

    # -- data ---------------------------------------------------------------
    print("\n[1/4] data")
    print(f"  source URL: {CIFAR_URL}")
    download_cifar()
    extract_cifar()
    t0 = time.time()
    x_train, y_train, x_test, y_test, names = load_cifar10()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s)")
    print(f"  classes: {names}")
    print(f"  first train labels: {y_train[:10]} "
          f"({[names[i] for i in y_train[:10]]})")
    print(f"  first test  labels: {y_test[:10]}")

    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    train_idx, test_idx = train_idx[:train_n], test_idx[:test_n]

    t0 = time.time()
    Xtr = [downscale_16x16_3d(x_train[i]) for i in train_idx]
    ytr = [y_train[i] for i in train_idx]
    Xte = [downscale_16x16_3d(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    print(f"  downscaled to 16x16x3 (3 channels), pixels scaled to [0, 1] "
          f"({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr)} train / {len(Xte)} test "
          f"(seeded shuffle, seed={seed})")
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(ytr).items()))}")
    print(f"  test  label counts: {dict(sorted(Counter(yte).items()))}")
    print(f"  augmentation: horizontal flip with p=0.5 per sample/epoch"
          f" ({'on' if augment else 'off'})")

    # -- model --------------------------------------------------------------
    print("\n[2/4] model")
    net = SmallCifarCNN(conv_filters=conv_filters, hidden=hidden, seed=seed)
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
                x = Xtr[i]
                if augment and rng.random() < 0.5:
                    x = flip_horizontal(x)
                probs, relu_out = net.forward_train(x)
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
    for c, a in enumerate(pca):
        print(f"    {c} {CLASSES[c]:<12} {a * 100:5.1f}%")

    # -- save results (full runs only) --------------------------------------
    # This is the subset script: its defaults (2,000 train / 500 test)
    # must never overwrite the shipped full-run record in
    # benchmarks/cifar10_results.json (52.18% on the full 10,000-image
    # test set). Only a run on the full dataset with the default epoch
    # count saves anything. Use run_cifar10_full.py for the full run.
    full_run = (train_n >= len(x_train) and test_n >= len(x_test)
                and epochs == DEFAULTS["epochs"])
    results = {
        "dataset": "CIFAR-10",
        "source_url": CIFAR_URL,
        "source_file": "data/cifar-10-python.tar.gz",
        "source_dir": "data/cifar-10-batches-py/",
        "loader_note": ("Batches loaded with stdlib pickle; the official "
                        "batches store images as numpy arrays, so numpy "
                        "must be importable for pickle to reconstruct "
                        "them. Arrays are converted to plain Python lists "
                        "immediately; no numpy code runs in the model, "
                        "training, or evaluation."),
        "full_dataset": {"train": len(x_train), "test": len(x_test),
                         "image_size": "32x32x3"},
        "classes": CLASSES,
        "seed": seed,
        "architecture": ("16x16x3 -> Conv2D(%d, 3x3, ReLU) -> "
                         "MaxPool2D(2x2) -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(10, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "cross-entropy",
        "preprocessing": "downscale 32x32x3 -> 16x16x3 (2x2 block average "
                         "per channel), pixels scaled to [0, 1]",
        "augmentation": ("horizontal flip with p=0.5 per training sample "
                         "per epoch" if augment else "none"),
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
    }
    if full_run:
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  saved results -> {RESULTS_JSON}")
    else:
        print("\n  (subset/quick run: results NOT saved — only a full run "
              "with default epochs updates the shipped results)")

    print("\n" + "=" * 64)
    print(f"RESULT  CIFAR-10 test accuracy: {test_acc * 100:.2f}% "
          f"({test_correct}/{len(yte)})  |  train: {train_acc * 100:.2f}%  "
          f"|  {train_time:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(description="CIFAR-10 benchmark "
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
    ap.add_argument("--no-augment", action="store_true",
                    help="disable horizontal-flip augmentation")
    args = ap.parse_args()
    if args.quick:
        run(train_n=200, test_n=100, epochs=1, lr=args.lr,
            batch_size=args.batch_size, conv_filters=args.conv_filters,
            hidden=args.hidden, seed=args.seed,
            augment=not args.no_augment)
    else:
        run(train_n=args.train_n, test_n=args.test_n, epochs=args.epochs,
            lr=args.lr, batch_size=args.batch_size,
            conv_filters=args.conv_filters, hidden=args.hidden,
            seed=args.seed, augment=not args.no_augment)


if __name__ == "__main__":
    main()
