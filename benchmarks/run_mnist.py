"""
run_mnist.py -- MNIST benchmark for the from-scratch neural network.

    python3 benchmarks/run_mnist.py            # full benchmark (default)
    python3 benchmarks/run_mnist.py --quick    # tiny smoke run (fast)

What it does
------------
1. Downloads MNIST (60,000 train / 10,000 test, 28x28 greyscale) from
   https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
   (the official tf-keras-datasets mirror) into data/mnist.npz, unless
   the file is already there.
2. Parses the .npz with a minimal pure-Python .npy reader (stdlib only:
   zipfile + struct + ast) -- no numpy needed.
3. Downscales each 28x28 image to 14x14 by averaging 2x2 blocks and
   scales pixels to [0, 1].
4. Trains a small MLP from src/neuralnet.py (no numpy/torch/sklearn):
   196 -> 64 (ReLU) -> 10 (softmax), cross-entropy, mini-batch SGD.
5. Reports REAL measured train/test accuracy and a confusion matrix,
   and saves:
     data/mnist_model.json       -- trained weights + biases (plain JSON)
     benchmarks/mnist_results.json -- every number + the exact config

Deterministic: fixed seed (42) everywhere; the seed is printed.

Default config: the FULL dataset — 60,000 train / 10,000 test,
5 epochs, lr 0.1, batch size 32. Pure-Python training takes roughly
25 minutes; use --train-n / --test-n for a smaller run.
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
from neuralnet import NeuralNetwork, Dense  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_NPZ = os.path.join(DATA_DIR, "mnist.npz")
MODEL_JSON = os.path.join(DATA_DIR, "mnist_model.json")
RESULTS_JSON = os.path.join(BENCH_DIR, "mnist_results.json")

SEED = 42
DEFAULTS = dict(train_n=60000, test_n=10000, epochs=5, lr=0.1,
                batch_size=32, hidden=64)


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

    Only the format this file actually uses is supported: version 1.0,
    C order, unsigned byte ('|u1'). Returns (shape, bytes).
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
# Preprocessing: 28x28 -> 14x14 by 2x2 block average, pixels to [0, 1]
# ---------------------------------------------------------------------------

def downscale_14x14(img28):
    """img28: flat list of 784 pixel values (0-255) -> 196 floats in [0, 1]."""
    out = []
    for br in range(14):
        for bc in range(14):
            s = 0
            for dr in (0, 1):
                base = (2 * br + dr) * 28 + 2 * bc
                s += img28[base] + img28[base + 1]
            out.append(s / (4.0 * 255.0))
    return out


def one_hot(label, n_classes=10):
    vec = [0.0] * n_classes
    vec[label] = 1.0
    return vec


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
        batch_size=DEFAULTS["batch_size"], hidden=DEFAULTS["hidden"],
        seed=SEED):
    print("=" * 64)
    print("MNIST benchmark -- from-scratch neural network (stdlib only)")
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
    print(f"  first test  labels: {y_test[:10]}")

    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    train_idx, test_idx = train_idx[:train_n], test_idx[:test_n]

    t0 = time.time()
    Xtr = [downscale_14x14(x_train[i]) for i in train_idx]
    ytr = [y_train[i] for i in train_idx]
    Xte = [downscale_14x14(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    print(f"  downscaled to 14x14 (196 inputs), pixels scaled to [0, 1] "
          f"({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr)} train / {len(Xte)} test "
          f"(seeded shuffle, seed={seed})")
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(ytr).items()))}")
    print(f"  test  label counts: {dict(sorted(Counter(yte).items()))}")

    # -- model --------------------------------------------------------------
    print("\n[2/4] model")
    net = NeuralNetwork([196, hidden, 10], hidden="relu", output="softmax",
                        loss="ce", seed=seed)
    print(net.summary())
    print(f"  epochs={epochs}  lr={lr}  batch_size={batch_size}")

    # -- train --------------------------------------------------------------
    print("\n[3/4] training")
    t0 = time.time()
    history = net.fit(Xtr, [one_hot(t) for t in ytr], epochs=epochs, lr=lr,
                      batch_size=batch_size,
                      log_every=max(1, epochs // 5), verbose=True)
    train_time = time.time() - t0
    print(f"  training took {train_time:.1f}s "
          f"({train_time / epochs:.1f}s/epoch, "
          f"{train_time / (epochs * len(Xtr)) * 1000:.2f} ms/sample)")

    # -- evaluate -----------------------------------------------------------
    print("\n[4/4] evaluation (measured, not estimated)")
    t0 = time.time()
    train_acc = net.accuracy(Xtr, ytr)
    test_acc = net.accuracy(Xte, yte)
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
    weights = []
    for layer in net.layers:
        if isinstance(layer, Dense):
            weights.append({"W": layer.W, "b": layer.b})
    model = {
        "architecture": [196, hidden, 10],
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "ce",
        "seed": seed,
        "preprocessing": "28x28 -> 14x14 by 2x2 block average, pixels / 255",
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "layers": weights,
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
        "architecture": [196, hidden, 10],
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
        "optimizer": "mini-batch SGD (from-scratch backprop, stdlib only)",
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
        "model_file": "data/mnist_model.json",
    }
    if full_run:
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  saved results -> {RESULTS_JSON}")
    else:
        print("  (subset/quick run: results NOT saved — only a full run "
              "with default epochs updates the shipped results)")

    print("\n" + "=" * 64)
    print(f"RESULT  MNIST test accuracy: {test_acc * 100:.2f}% "
          f"({test_correct}/{len(yte)})  |  train: {train_acc * 100:.2f}%  "
          f"|  {train_time:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(description="MNIST benchmark (stdlib only)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 500 train / 200 test, 1 epoch")
    ap.add_argument("--train-n", type=int, default=DEFAULTS["train_n"])
    ap.add_argument("--test-n", type=int, default=DEFAULTS["test_n"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.quick:
        run(train_n=500, test_n=200, epochs=1, lr=args.lr,
            batch_size=args.batch_size, hidden=args.hidden, seed=args.seed)
    else:
        run(train_n=args.train_n, test_n=args.test_n, epochs=args.epochs,
            lr=args.lr, batch_size=args.batch_size, hidden=args.hidden,
            seed=args.seed)


if __name__ == "__main__":
    main()
