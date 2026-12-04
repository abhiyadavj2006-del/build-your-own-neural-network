"""
run_fashion.py -- Fashion-MNIST benchmark for the from-scratch neural network.

    python3 benchmarks/run_fashion.py            # default benchmark
    python3 benchmarks/run_fashion.py --quick    # tiny smoke run (fast)

What it does
------------
1. Downloads Fashion-MNIST (60,000 train / 10,000 test, 28x28 greyscale)
   from the official Fashion-MNIST GitHub repo
   (github.com/zalandoresearch/fashion-mnist) as four IDX.gz files into
   data/fashion/, unless they are already there. NOTE: the tf-keras-datasets
   mirror (storage.googleapis.com/tensorflow/tf-keras-datasets/
   fashion_mnist.npz) does NOT host this file -- it returns 404
   NoSuchKey, so the GitHub IDX.gz files are the source used here.
2. Parses the gzip IDX format in pure Python (stdlib only: gzip +
   struct) -- no numpy needed.
3. Downscales each 28x28 image to 14x14 by averaging 2x2 blocks and
   scales pixels to [0, 1] -- the same preprocessing as run_mnist.py.
4. Trains TWO models from src/ (no numpy/torch/sklearn):
   (a) the same MLP as run_mnist.py: 196 -> 64 (ReLU) -> 10 (softmax),
       cross-entropy, mini-batch SGD.
   (b) the same tiny CNN as run_cnn.py (imported from run_cnn):
       14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2) -> flatten (288)
       -> Dense(64, ReLU) -> Dense(10, softmax), mini-batch Adam.
5. Reports REAL measured train/test accuracy and a confusion matrix for
   each model, and saves:
     benchmarks/fashion_results.json -- every number + the exact config

Classes (0-9): T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal,
Shirt, Sneaker, Bag, Ankle boot.

Deterministic: fixed seed (42) everywhere; the seed is printed.

Default config (deliberately SMALL -- this box is shared with a full
MNIST training run, and pure-Python convolution is slow):
MLP: 5,000 train / 1,000 test, 5 epochs, lr 0.1, batch size 32.
CNN: 2,000 train / 1,000 test, 3 epochs, Adam lr 0.003, batch size 32.
Use --train-n / --test-n / --epochs to change the subsets.
"""

import argparse
import gc
import gzip
import json
import os
import random
import struct
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neuralnet import NeuralNetwork, Dense  # noqa: E402
from run_cnn import (TinyCNN, accuracy as cnn_accuracy,  # noqa: E402
                     confusion_matrix as cnn_confusion_matrix,
                     per_class_accuracy as cnn_per_class_accuracy,
                     one_hot, downscale_14x14_3d,
                     _scale_grads_in_place)
from neuralnet import cross_entropy_loss, cross_entropy_grad  # noqa: E402
from optimizers import Adam  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
FASHION_DIR = os.path.join(DATA_DIR, "fashion")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))

FASHION_BASE = ("https://github.com/zalandoresearch/fashion-mnist"
                "/raw/master/data/fashion/")
# The tf-keras-datasets mirror was tried first on 2026-12-02 and returns
# 404 NoSuchKey for fashion_mnist.npz -- it does not host this file.
FASHION_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

RESULTS_JSON = os.path.join(BENCH_DIR, "fashion_results.json")
MLP_MODEL_JSON = os.path.join(DATA_DIR, "fashion_mlp_model.json")
CNN_MODEL_JSON = os.path.join(DATA_DIR, "fashion_cnn_model.json")

SEED = 42
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
DEFAULTS = dict(mlp_train_n=5000, cnn_train_n=2000, test_n=1000,
                mlp_epochs=5, cnn_epochs=3, mlp_lr=0.1, cnn_lr=0.003,
                batch_size=32, hidden=64, conv_filters=8)


# ---------------------------------------------------------------------------
# Fashion-MNIST download + IDX.gz parsing (stdlib only: gzip + struct)
# ---------------------------------------------------------------------------

def download_fashion(base=FASHION_BASE, dest_dir=FASHION_DIR):
    """Fetch the four IDX.gz files unless already on disk. Returns dir."""
    os.makedirs(dest_dir, exist_ok=True)
    for key, name in FASHION_FILES.items():
        dest = os.path.join(dest_dir, name)
        if os.path.exists(dest):
            print(f"  already present: {name} ({os.path.getsize(dest):,} bytes)")
            continue
        url = base + name
        print(f"  downloading {url}")
        t0 = time.time()
        req = urllib.request.Request(url,
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s"
              f" -> {dest}")
    return dest_dir


def _read_idx_gz(path, magic_expected):
    """Read one gzip-compressed IDX file. Returns (shape, raw_bytes)."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 4:
        raise ValueError(f"{path}: too short to be IDX")
    magic = struct.unpack(">I", raw[:4])[0]
    if magic != magic_expected:
        raise ValueError(f"{path}: bad IDX magic {magic:#x}, "
                         f"expected {magic_expected:#x}")
    ndims = magic & 0xFF
    if len(raw) < 4 + 4 * ndims:
        raise ValueError(f"{path}: truncated IDX header")
    shape = struct.unpack(">" + "I" * ndims, raw[4:4 + 4 * ndims])
    body = raw[4 + 4 * ndims:]
    n = 1
    for s in shape:
        n *= s
    if len(body) != n:
        raise ValueError(f"{path}: body {len(body)} bytes, expected {n}")
    return shape, body


def load_fashion(data_dir=FASHION_DIR):
    """-> (x_train, y_train, x_test, y_test); images are flat 784-byte rows.

    Verifies the canonical Fashion-MNIST sizes (60,000 / 10,000) and
    returns plain Python lists of ints, exactly like load_mnist_npz().
    """
    (n_tr, h, w), x_tr = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["train_images"]), 0x803)
    (n_te, h2, w2), x_te = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["test_images"]), 0x803)
    (n_tr_l,), y_tr = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["train_labels"]), 0x801)
    (n_te_l,), y_te = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["test_labels"]), 0x801)
    assert (h, w) == (28, 28) == (h2, w2), "unexpected image size"
    assert n_tr == n_tr_l and n_te == n_te_l, "image/label count mismatch"
    assert n_tr == 60000 and n_te == 10000, \
        f"unexpected Fashion-MNIST sizes: {n_tr} / {n_te}"
    x_train = [list(x_tr[i * 784:(i + 1) * 784]) for i in range(n_tr)]
    x_test = [list(x_te[i * 784:(i + 1) * 784]) for i in range(n_te)]
    return x_train, list(y_tr), x_test, list(y_te)


# ---------------------------------------------------------------------------
# Preprocessing: 28x28 -> 14x14 by 2x2 block average, pixels to [0, 1]
# (same as run_mnist.py)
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


def confusion_matrix_mlp(net, X, y, n_classes=10):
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


def train_cnn(net, Xtr, ytr_oh, epochs, lr, batch_size, rng):
    """Mini-batch Adam training loop for a TinyCNN (same as run_cnn.py)."""
    opt = Adam(lr=lr)
    history = []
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
    return history


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run(mlp_train_n=DEFAULTS["mlp_train_n"],
        cnn_train_n=DEFAULTS["cnn_train_n"],
        test_n=DEFAULTS["test_n"],
        mlp_epochs=DEFAULTS["mlp_epochs"],
        cnn_epochs=DEFAULTS["cnn_epochs"],
        mlp_lr=DEFAULTS["mlp_lr"], cnn_lr=DEFAULTS["cnn_lr"],
        batch_size=DEFAULTS["batch_size"], hidden=DEFAULTS["hidden"],
        conv_filters=DEFAULTS["conv_filters"], seed=SEED):
    print("=" * 64)
    print("Fashion-MNIST benchmark -- from-scratch network (stdlib only)")
    print(f"seed: {seed}")
    print("=" * 64)

    # -- data ---------------------------------------------------------------
    print("\n[1/5] data")
    print(f"  source: official Fashion-MNIST repo (IDX.gz files)")
    print(f"  base URL: {FASHION_BASE}")
    download_fashion()
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_fashion()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s)")
    print(f"  first train labels: {y_train[:10]} "
          f"({[CLASSES[i] for i in y_train[:10]]})")
    print(f"  first test  labels: {y_test[:10]}")

    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    mlp_idx, cnn_idx = train_idx[:mlp_train_n], train_idx[:cnn_train_n]
    test_idx = test_idx[:test_n]

    from collections import Counter
    print(f"  MLP train label counts: "
          f"{dict(sorted(Counter(y_train[i] for i in mlp_idx).items()))}")
    print(f"  test  label counts: "
          f"{dict(sorted(Counter(y_test[i] for i in test_idx).items()))}")

    # -- MLP ----------------------------------------------------------------
    print("\n[2/5] MLP model")
    t0 = time.time()
    Xtr = [downscale_14x14(x_train[i]) for i in mlp_idx]
    ytr = [y_train[i] for i in mlp_idx]
    Xte = [downscale_14x14(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    print(f"  downscaled to 14x14 (196 inputs), pixels scaled to [0, 1] "
          f"({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr)} train / {len(Xte)} test "
          f"(seeded shuffle, seed={seed})")
    # Build the CNN 3D inputs up front too, then drop the raw 784-int
    # rows: holding raw + both downscaled sets through hours of training
    # would waste ~500 MB on this shared box.
    t0 = time.time()
    Xtr_c = [downscale_14x14_3d(x_train[i]) for i in cnn_idx]
    ytr_c = [y_train[i] for i in cnn_idx]
    Xte_c = [downscale_14x14_3d(x_test[i]) for i in test_idx]
    print(f"  CNN inputs downscaled to 14x14x1 ({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr_c)} train / {len(Xte_c)} test for CNN")
    del x_train, x_test
    gc.collect()
    print(f"  raw images freed (gc collected)")
    n_train_full, n_test_full = len(y_train), len(y_test)
    # Full-run guard (used by the save section below): only a run on
    # the full 60,000 / 10,000 with default epoch counts may overwrite
    # the shipped models + results. Computed here because the raw
    # images were just freed and x_train/x_test no longer exist.
    full_run = (mlp_train_n >= n_train_full and cnn_train_n >= n_train_full
                and test_n >= n_test_full
                and mlp_epochs == DEFAULTS["mlp_epochs"]
                and cnn_epochs == DEFAULTS["cnn_epochs"])
    net = NeuralNetwork([196, hidden, 10], hidden="relu", output="softmax",
                        loss="ce", seed=seed)
    print(net.summary())
    print(f"  epochs={mlp_epochs}  lr={mlp_lr}  batch_size={batch_size}")

    print("\n[3/5] training MLP")
    t0 = time.time()
    mlp_history = net.fit(Xtr, [one_hot(t) for t in ytr],
                          epochs=mlp_epochs, lr=mlp_lr,
                          batch_size=batch_size,
                          log_every=max(1, mlp_epochs // 5), verbose=True)
    mlp_train_time = time.time() - t0
    print(f"  MLP training took {mlp_train_time:.1f}s "
          f"({mlp_train_time / mlp_epochs:.1f}s/epoch)")

    print("\n[4/5] evaluating MLP (measured, not estimated)")
    t0 = time.time()
    mlp_train_acc = net.accuracy(Xtr, ytr)
    mlp_test_acc = net.accuracy(Xte, yte)
    mlp_eval_time = time.time() - t0
    mlp_train_correct = int(round(mlp_train_acc * len(ytr)))
    mlp_test_correct = int(round(mlp_test_acc * len(yte)))
    print(f"  MLP train accuracy: {mlp_train_acc * 100:.2f}% "
          f"({mlp_train_correct}/{len(ytr)})")
    print(f"  MLP test  accuracy: {mlp_test_acc * 100:.2f}% "
          f"({mlp_test_correct}/{len(yte)})")
    print(f"  evaluation took {mlp_eval_time:.1f}s")
    mlp_cm = confusion_matrix_mlp(net, Xte, yte)
    print("  confusion matrix, test set (rows=true, cols=predicted):")
    print("       " + " ".join(f"{d:>4}" for d in range(10)))
    for d, row in enumerate(mlp_cm):
        print(f"  {d:>3}  " + " ".join(f"{v:>4}" for v in row))
    mlp_pca = per_class_accuracy(mlp_cm)
    print("  per-class test accuracy (%):")
    for c, a in enumerate(mlp_pca):
        print(f"    {c} {CLASSES[c]:<12} {a * 100:5.1f}%")

    # -- save MLP weights (full runs only; same format as run_mnist.py)
    # See the full_run guard computed after the data load: the defaults
    # here are a subset, so a plain or --quick run must never overwrite
    # the shipped full-run models + results.
    mlp_weights = []
    for layer in net.layers:
        if isinstance(layer, Dense):
            mlp_weights.append({"W": layer.W, "b": layer.b})
    mlp_model = {
        "dataset": "Fashion-MNIST",
        "architecture": [196, hidden, 10],
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "ce",
        "seed": seed,
        "preprocessing": "28x28 -> 14x14 by 2x2 block average, pixels / 255",
        "train_accuracy": mlp_train_acc,
        "test_accuracy": mlp_test_acc,
        "layers": mlp_weights,
    }
    if full_run:
        with open(MLP_MODEL_JSON, "w") as f:
            json.dump(mlp_model, f)
        print(f"\n  saved MLP weights -> {MLP_MODEL_JSON} "
              f"({os.path.getsize(MLP_MODEL_JSON):,} bytes)")
    else:
        print("\n  (subset/quick run: MLP weights NOT saved — only a full "
              "run with default epochs updates the shipped model)")

    # -- CNN ----------------------------------------------------------------
    print("\n[5/5] CNN model + training + evaluation")
    cnn = TinyCNN(conv_filters=conv_filters, hidden=hidden, seed=seed)
    print(cnn.summary())
    print(f"  epochs={cnn_epochs}  lr={cnn_lr} (Adam)  batch_size={batch_size}")
    t0 = time.time()
    cnn_history = train_cnn(cnn, Xtr_c, [one_hot(t) for t in ytr_c],
                            cnn_epochs, cnn_lr, batch_size, rng)
    cnn_train_time = time.time() - t0
    print(f"  CNN training took {cnn_train_time:.1f}s "
          f"({cnn_train_time / cnn_epochs:.1f}s/epoch, "
          f"{cnn_train_time / (cnn_epochs * len(Xtr_c)) * 1000:.2f} "
          f"ms/sample)")

    t0 = time.time()
    cnn_train_acc = cnn_accuracy(cnn, Xtr_c, ytr_c)
    cnn_test_acc = cnn_accuracy(cnn, Xte_c, yte)
    cnn_eval_time = time.time() - t0
    cnn_train_correct = int(round(cnn_train_acc * len(ytr_c)))
    cnn_test_correct = int(round(cnn_test_acc * len(yte)))
    print(f"  CNN train accuracy: {cnn_train_acc * 100:.2f}% "
          f"({cnn_train_correct}/{len(ytr_c)})")
    print(f"  CNN test  accuracy: {cnn_test_acc * 100:.2f}% "
          f"({cnn_test_correct}/{len(yte)})")
    print(f"  evaluation took {cnn_eval_time:.1f}s")
    cnn_cm = cnn_confusion_matrix(cnn, Xte_c, yte)
    print("  confusion matrix, test set (rows=true, cols=predicted):")
    print("       " + " ".join(f"{d:>4}" for d in range(10)))
    for d, row in enumerate(cnn_cm):
        print(f"  {d:>3}  " + " ".join(f"{v:>4}" for v in row))
    cnn_pca = cnn_per_class_accuracy(cnn_cm)
    print("  per-class test accuracy (%):")
    for c, a in enumerate(cnn_pca):
        print(f"    {c} {CLASSES[c]:<12} {a * 100:5.1f}%")

    # -- save CNN weights (same format as run_cnn.py -> cnn_model.json)
    cnn_model = {
        "dataset": "Fashion-MNIST",
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(10, softmax)"
                         % (conv_filters, cnn.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "ce",
        "optimizer": "Adam",
        "learning_rate": cnn_lr,
        "batch_size": batch_size,
        "seed": seed,
        "preprocessing": "28x28 -> 14x14 by 2x2 block average, pixels / 255",
        "train_accuracy": cnn_train_acc,
        "test_accuracy": cnn_test_acc,
        "layers": {
            "conv": {"W": cnn.conv.W, "b": cnn.conv.b},
            "dense1": {"W": cnn.dense1.W, "b": cnn.dense1.b},
            "dense2": {"W": cnn.dense2.W, "b": cnn.dense2.b},
        },
    }
    if full_run:
        with open(CNN_MODEL_JSON, "w") as f:
            json.dump(cnn_model, f)
        print(f"\n  saved CNN weights -> {CNN_MODEL_JSON} "
              f"({os.path.getsize(CNN_MODEL_JSON):,} bytes)")
    else:
        print("  (subset/quick run: CNN weights NOT saved — only a full "
              "run with default epochs updates the shipped model)")

    # -- save results -------------------------------------------------------
    results = {
        "dataset": "Fashion-MNIST",
        "source_url": FASHION_BASE,
        "source_files": [FASHION_FILES[k] for k in
                         ("train_images", "train_labels",
                          "test_images", "test_labels")],
        "source_dir": "data/fashion/",
        "source_note": ("tf-keras-datasets mirror tried 2026-12-02 and "
                        "returns 404 NoSuchKey for fashion_mnist.npz; "
                        "official GitHub IDX.gz files used instead."),
        "full_dataset": {"train": n_train_full, "test": n_test_full,
                         "image_size": "28x28"},
        "classes": CLASSES,
        "seed": seed,
        "preprocessing": "downscale 28x28 -> 14x14 (2x2 block average), "
                         "pixels scaled to [0, 1]",
        "mlp": {
            "architecture": [196, hidden, 10],
            "hidden_activation": "relu",
            "output_activation": "softmax",
            "loss": "cross-entropy",
            "optimizer": "mini-batch SGD (from-scratch backprop, "
                         "stdlib only)",
            "train_subset": mlp_train_n,
            "test_subset": test_n,
            "epochs": mlp_epochs,
            "learning_rate": mlp_lr,
            "batch_size": batch_size,
            "train_accuracy": mlp_train_acc,
            "train_correct": mlp_train_correct,
            "train_total": len(ytr),
            "test_accuracy": mlp_test_acc,
            "test_correct": mlp_test_correct,
            "test_total": len(yte),
            "confusion_matrix_test": mlp_cm,
            "per_class_test_accuracy": mlp_pca,
            "final_train_loss": mlp_history[-1],
            "loss_history": mlp_history,
            "training_time_seconds": round(mlp_train_time, 2),
            "evaluation_time_seconds": round(mlp_eval_time, 2),
        },
        "cnn": {
            "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> "
                             "MaxPool2D(2x2) -> flatten (%d) -> "
                             "Dense(%d, ReLU) -> Dense(10, softmax)"
                             % (conv_filters, cnn.flat_size, hidden)),
            "conv_filters": conv_filters,
            "hidden": hidden,
            "hidden_activation": "relu",
            "output_activation": "softmax",
            "loss": "cross-entropy",
            "optimizer": "mini-batch Adam (from-scratch backprop, "
                         "stdlib only)",
            "train_subset": cnn_train_n,
            "test_subset": test_n,
            "epochs": cnn_epochs,
            "learning_rate": cnn_lr,
            "batch_size": batch_size,
            "train_accuracy": cnn_train_acc,
            "train_correct": cnn_train_correct,
            "train_total": len(ytr_c),
            "test_accuracy": cnn_test_acc,
            "test_correct": cnn_test_correct,
            "test_total": len(yte),
            "confusion_matrix_test": cnn_cm,
            "per_class_test_accuracy": cnn_pca,
            "final_train_loss": cnn_history[-1],
            "loss_history": cnn_history,
            "training_time_seconds": round(cnn_train_time, 2),
            "evaluation_time_seconds": round(cnn_eval_time, 2),
        },
    }
    # Keep the earlier subset run on record for honesty: if a previous
    # fashion_results.json exists, stash its mlp/cnn sections verbatim
    # under "previous_subset_run" instead of silently overwriting them.
    previous = None
    if os.path.exists(RESULTS_JSON):
        try:
            with open(RESULTS_JSON) as f:
                previous = json.load(f)
        except (ValueError, OSError) as e:
            print(f"  warning: could not read old {RESULTS_JSON}: {e}")
    if previous is not None and "previous_subset_run" not in previous:
        results["previous_subset_run"] = {
            "note": ("Subset run kept for honesty; the numbers above are "
                     "the FULL 60,000 train / 10,000 test run."),
            "mlp": previous.get("mlp"),
            "cnn": previous.get("cnn"),
        }
    elif previous is not None:
        # A full run was already saved once; keep the original subset
        # record chained underneath.
        results["previous_subset_run"] = previous.get("previous_subset_run")
    results["run_type"] = ("full" if mlp_train_n == 60000
                           and cnn_train_n == 60000 and test_n == 10000
                           else "subset")
    results["weights"] = {"mlp": "data/fashion_mlp_model.json",
                          "cnn": "data/fashion_cnn_model.json"}
    if full_run:
        with open(RESULTS_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  saved results -> {RESULTS_JSON}")
    else:
        print("  (subset/quick run: results NOT saved — only a full run "
              "with default epochs updates the shipped results)")

    print("\n" + "=" * 64)
    print(f"RESULT  Fashion-MNIST MLP test accuracy: "
          f"{mlp_test_acc * 100:.2f}% ({mlp_test_correct}/{len(yte)})  "
          f"|  train: {mlp_train_acc * 100:.2f}%  "
          f"|  {mlp_train_time:.0f}s training")
    print(f"RESULT  Fashion-MNIST CNN test accuracy: "
          f"{cnn_test_acc * 100:.2f}% ({cnn_test_correct}/{len(yte)})  "
          f"|  train: {cnn_train_acc * 100:.2f}%  "
          f"|  {cnn_train_time:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(description="Fashion-MNIST benchmark "
                                             "(stdlib only)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: MLP 500/200 1 epoch, CNN 200/100 "
                         "1 epoch")
    ap.add_argument("--mlp-train-n", type=int,
                    default=DEFAULTS["mlp_train_n"])
    ap.add_argument("--cnn-train-n", type=int,
                    default=DEFAULTS["cnn_train_n"])
    ap.add_argument("--test-n", type=int, default=DEFAULTS["test_n"])
    ap.add_argument("--mlp-epochs", type=int, default=DEFAULTS["mlp_epochs"])
    ap.add_argument("--cnn-epochs", type=int, default=DEFAULTS["cnn_epochs"])
    ap.add_argument("--mlp-lr", type=float, default=DEFAULTS["mlp_lr"])
    ap.add_argument("--cnn-lr", type=float, default=DEFAULTS["cnn_lr"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--hidden", type=int, default=DEFAULTS["hidden"])
    ap.add_argument("--conv-filters", type=int,
                    default=DEFAULTS["conv_filters"])
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.quick:
        run(mlp_train_n=500, cnn_train_n=200, test_n=200,
            mlp_epochs=1, cnn_epochs=1, mlp_lr=args.mlp_lr,
            cnn_lr=args.cnn_lr, batch_size=args.batch_size,
            hidden=args.hidden, conv_filters=args.conv_filters,
            seed=args.seed)
    else:
        run(mlp_train_n=args.mlp_train_n, cnn_train_n=args.cnn_train_n,
            test_n=args.test_n, mlp_epochs=args.mlp_epochs,
            cnn_epochs=args.cnn_epochs, mlp_lr=args.mlp_lr,
            cnn_lr=args.cnn_lr, batch_size=args.batch_size,
            hidden=args.hidden, conv_filters=args.conv_filters,
            seed=args.seed)


if __name__ == "__main__":
    main()
