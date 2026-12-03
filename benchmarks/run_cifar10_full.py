"""
run_cifar10_full.py -- FULL CIFAR-10 training run (50,000 train / 10,000 test).

    python3 benchmarks/run_cifar10_full.py [--train-n N] [--test-n N]
                                           [--epochs E] [--seed 42]

Same model, config and seed as benchmarks/run_cifar10.py:
    16x16x3 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2) -> flatten (392)
             -> Dense(64, ReLU) -> Dense(10, softmax), cross-entropy,
    Adam lr 0.003, batch 32, horizontal-flip augmentation p=0.5, seed 42.
The subset defaults in run_cifar10.py (2,000 train / 500 test) are the
*benchmark* config; this script defaults to the FULL dataset.

Why a separate script instead of `--train-n 50000` on run_cifar10.py
---------------------------------------------------------------------
Memory. The stock loader materialises all 60,000 raw images as plain
Python lists of ints (60,000 x 3,072 pointers ~= 1.5 GB) and then the
downscaled 16x16x3 images as nested lists of Python floats
(60,000 x 768 floats ~= 1.5 GB). This box has ~8 GB total with only
~0.2-0.5 GB free while other training jobs run, so the stock path
would OOM. This script therefore:

  * streams the batches one at a time (one 10,000-image batch's numpy
    array is ~30 MB; each row is converted with .tolist() and
    downscaled one image at a time, so the transient peak stays small),
  * stores the downscaled images ONCE in a single flat ``array('f')``
    (stdlib, float32, 60,000 x 768 x 4 bytes = ~184 MB total),
  * converts one image back to nested [3][16][16] float lists only
    when that sample is actually used (train or eval).

The stored values are the exact downscale outputs rounded to float32
(max error ~1e-7 relative); the model, the training loop, the loss and
the evaluation are the identical code from run_cifar10.py (imported,
not copied). Nothing about the maths changes.

Also saves data/cifar10_model.json (weights, mirroring the format
benchmarks/run_cifar10.py's sibling run_cnn.py uses for
data/cnn_model.json) and writes benchmarks/cifar10_results.json with
the FULL run, keeping the old subset numbers under
"previous_subset_run".

Run it with nohup for the full run -- ~70 minutes for 3 epochs:
    nohup python3 benchmarks/run_cifar10_full.py > benchmarks/cifar10_full.log 2>&1 &
"""

import argparse
import gc
import json
import os
import pickle
import random
import sys
import time
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import run_cifar10 as rc  # noqa: E402
from run_cifar10 import (  # noqa: E402
    CLASSES, SEED, SmallCifarCNN, confusion_matrix, cross_entropy_grad,
    cross_entropy_loss, downscale_16x16_3d, flip_horizontal, one_hot,
    per_class_accuracy, relu3d, relu3d_backward, unflatten3d, flatten3d,
)
from neuralnet import softmax  # noqa: E402
from optimizers import Adam  # noqa: E402

DATA_DIR = os.path.join(REPO_ROOT, "data")
CIFAR_DIR = os.path.join(DATA_DIR, "cifar-10-batches-py")
RESULTS_JSON = os.path.join(HERE, "cifar10_results.json")
MODEL_JSON = os.path.join(DATA_DIR, "cifar10_model.json")

IMG_FLOATS = 3 * 16 * 16  # 768


# ---------------------------------------------------------------------------
# Streaming loader: batch at a time, downscale, store compactly
# ---------------------------------------------------------------------------

def _load_batch_array(path):
    """Load one pickled CIFAR-10 batch, returning (numpy uint8 array,
    labels list). numpy is used ONLY to unpickle the official file, as
    in run_cifar10._load_batch; the array is never used by the model.
    """
    with open(path, "rb") as f:
        try:
            batch = pickle.load(f, encoding="bytes")
        except ImportError as exc:
            raise RuntimeError(
                "CIFAR-10 batches store images as numpy arrays, so "
                "unpickling them needs numpy installed (used ONLY to "
                "reconstruct the arrays in the official file).") from exc
    data = batch[b"data"]
    labels = batch[b"labels"]
    if hasattr(labels, "tolist"):
        labels = labels.tolist()
    return data, [int(y) for y in labels]


def load_cifar10_compact():
    """-> (x_train_flat, y_train, x_test_flat, y_test, names).

    x_*_flat are flat array('f') of length N*768 holding the downscaled
    16x16x3 images in [channel][row][col] order, pixels in [0, 1].
    Verifies the canonical 50,000 / 10,000 sizes and class names.
    """
    with open(os.path.join(CIFAR_DIR, "batches.meta"), "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
             for n in meta[b"label_names"]]
    assert names == CLASSES, f"unexpected class names: {names}"

    def _load_split(batch_paths):
        flat = array("f")
        labels_all = []
        for path in batch_paths:
            data, labels = _load_batch_array(path)
            n = len(labels)
            assert len(data) == n, f"batch size mismatch in {path}"
            for row in data:
                # row: one 3072-byte image (numpy uint8 row); .tolist()
                # is the same conversion run_cifar10._load_batch does,
                # done one image at a time so the transient peak is tiny.
                img = row.tolist() if hasattr(row, "tolist") else list(row)
                assert len(img) == 3072, "unexpected image length"
                ds = downscale_16x16_3d(img)
                flat.extend(v for ch in ds for row in ch for v in row)
            labels_all.extend(labels)
            del data, labels
            gc.collect()
        return flat, labels_all

    train_paths = [os.path.join(CIFAR_DIR, f"data_batch_{i}")
                   for i in range(1, 6)]
    x_train, y_train = _load_split(train_paths)
    x_test, y_test = _load_split([os.path.join(CIFAR_DIR, "test_batch")])
    assert len(y_train) == 50000 and len(y_test) == 10000, \
        f"unexpected CIFAR-10 sizes: {len(y_train)} / {len(y_test)}"
    assert len(x_train) == 50000 * IMG_FLOATS
    assert len(x_test) == 10000 * IMG_FLOATS
    assert set(y_train) <= set(range(10)) and set(y_test) <= set(range(10))
    return x_train, y_train, x_test, y_test, names


def get_image(flat, i):
    """flat array('f') image i -> nested [3][16][16] list of floats."""
    base = i * IMG_FLOATS
    vals = list(flat[base:base + IMG_FLOATS])
    return [[vals[c * 256 + r * 16:c * 256 + (r + 1) * 16]
             for r in range(16)]
            for c in range(3)]


# ---------------------------------------------------------------------------
# Evaluation over the compact store (no materialisation)
# ---------------------------------------------------------------------------

def accuracy_compact(net, flat, y, idx):
    correct = 0
    for i in idx:
        if net.predict(get_image(flat, i)) == y[i]:
            correct += 1
    return correct, len(idx)


def confusion_compact(net, flat, y, idx, n_classes=10):
    cm = [[0] * n_classes for _ in range(n_classes)]
    for i in idx:
        cm[y[i]][net.predict(get_image(flat, i))] += 1
    return cm


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(train_n=50000, test_n=10000, epochs=3, lr=0.003, batch_size=32,
        conv_filters=8, hidden=64, seed=SEED, augment=True, save=True):
    print("=" * 64, flush=True)
    print("CIFAR-10 FULL run -- from-scratch network (stdlib only)", flush=True)
    print(f"seed: {seed}", flush=True)
    print("=" * 64, flush=True)

    print("\n[1/4] data (streaming load, compact float32 store)", flush=True)
    print(f"  source URL: {rc.CIFAR_URL}", flush=True)
    rc.download_cifar()
    rc.extract_cifar()
    t0 = time.time()
    x_train, y_train, x_test, y_test, names = load_cifar10_compact()
    load_time = time.time() - t0
    print(f"  loaded + downscaled: {len(y_train)} train / {len(y_test)} "
          f"test images ({load_time:.1f}s)", flush=True)
    print(f"  classes: {names}", flush=True)
    print(f"  compact store: {len(x_train) * 4 / 1048576:.0f} MB train + "
          f"{len(x_test) * 4 / 1048576:.0f} MB test (array('f'))", flush=True)
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(y_train).items()))}",
          flush=True)
    print(f"  test  label counts: {dict(sorted(Counter(y_test).items()))}",
          flush=True)

    rng = random.Random(seed)
    train_idx = list(range(len(y_train)))
    rng.shuffle(train_idx)
    test_idx = list(range(len(y_test)))
    rng.shuffle(test_idx)
    train_idx, test_idx = train_idx[:train_n], test_idx[:test_n]
    print(f"  using {len(train_idx)} train / {len(test_idx)} test "
          f"(seeded shuffle, seed={seed})", flush=True)
    print(f"  augmentation: horizontal flip with p=0.5 per sample/epoch"
          f" ({'on' if augment else 'off'})", flush=True)

    print("\n[2/4] model", flush=True)
    net = SmallCifarCNN(conv_filters=conv_filters, hidden=hidden, seed=seed)
    print(net.summary(), flush=True)
    print(f"  epochs={epochs}  lr={lr} (Adam)  batch_size={batch_size}",
          flush=True)

    print("\n[3/4] training", flush=True)
    opt = Adam(lr=lr)
    ytr_oh = [one_hot(y_train[i]) for i in train_idx]
    history = []
    epoch_times = []
    t_train0 = time.time()
    for epoch in range(1, epochs + 1):
        idx = list(range(len(train_idx)))
        rng.shuffle(idx)
        epoch_loss = 0.0
        t_ep0 = time.time()
        for start in range(0, len(train_idx), batch_size):
            batch = idx[start:start + batch_size]
            net.zero_grad()
            batch_loss = 0.0
            for j in batch:
                i = train_idx[j]
                x = get_image(x_train, i)
                if augment and rng.random() < 0.5:
                    x = flip_horizontal(x)
                probs, relu_out = net.forward_train(x)
                batch_loss += cross_entropy_loss(probs, ytr_oh[j])
                net.backward(probs, ytr_oh[j], relu_out)
            for layer in net.trainable:
                rc._scale_grads_in_place(layer, 1.0 / len(batch))
            opt.step(net.trainable)
            epoch_loss += batch_loss
        epoch_loss /= len(train_idx)
        ep_time = time.time() - t_ep0
        epoch_times.append(ep_time)
        history.append(epoch_loss)
        print(f"  epoch {epoch:6d}  loss {epoch_loss:.6f}  "
              f"({ep_time:.1f}s)", flush=True)
    train_time = time.time() - t_train0
    print(f"  training took {train_time:.1f}s "
          f"({train_time / epochs:.1f}s/epoch, "
          f"{train_time / (epochs * len(train_idx)) * 1000:.2f} ms/sample)",
          flush=True)

    print("\n[4/4] evaluation (measured, not estimated)", flush=True)
    t0 = time.time()
    train_correct, train_total = accuracy_compact(
        net, x_train, y_train, train_idx)
    train_acc = train_correct / train_total
    test_correct, test_total = accuracy_compact(
        net, x_test, y_test, test_idx)
    test_acc = test_correct / test_total
    eval_time = time.time() - t0
    print(f"  train accuracy: {train_acc * 100:.2f}% "
          f"({train_correct}/{train_total})", flush=True)
    print(f"  test  accuracy: {test_acc * 100:.2f}% "
          f"({test_correct}/{test_total})", flush=True)
    print(f"  evaluation took {eval_time:.1f}s", flush=True)
    cm = confusion_compact(net, x_test, y_test, test_idx)
    print("  confusion matrix, test set (rows=true, cols=predicted):",
          flush=True)
    print("       " + " ".join(f"{d:>4}" for d in range(10)), flush=True)
    for d, row in enumerate(cm):
        print(f"  {d:>3}  " + " ".join(f"{v:>4}" for v in row), flush=True)
    pca = per_class_accuracy(cm)
    print("  per-class test accuracy (%):", flush=True)
    for c, a in enumerate(pca):
        print(f"    {c} {CLASSES[c]:<12} {a * 100:5.1f}%", flush=True)

    # -- save model (mirror run_cnn.py's format) --------------------------
    if not save:
        print("\n  (--no-save: skipping model + results files)", flush=True)
        print("\n" + "=" * 64, flush=True)
        print(f"RESULT  CIFAR-10 test accuracy: {test_acc * 100:.2f}% "
              f"({test_correct}/{test_total})  |  train: {train_acc * 100:.2f}%  "
              f"|  {train_time:.0f}s training", flush=True)
        print("=" * 64, flush=True)
        return None
    model = {
        "architecture": ("16x16x3 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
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
        "preprocessing": ("32x32x3 -> 16x16x3 by 2x2 block average per "
                          "channel, pixels / 255 (stored as float32)"),
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "layers": {
            "conv": {"W": net.conv.W, "b": net.conv.b},
            "dense1": {"W": net.dense1.W, "b": net.dense1.b},
            "dense2": {"W": net.dense2.W, "b": net.dense2.b},
        },
    }
    with open(MODEL_JSON, "w") as f:
        json.dump(model, f)
    print(f"\n  saved weights -> {MODEL_JSON} "
          f"({os.path.getsize(MODEL_JSON):,} bytes)", flush=True)

    # -- save results -------------------------------------------------------
    previous = None
    if os.path.exists(RESULTS_JSON):
        with open(RESULTS_JSON) as f:
            previous = json.load(f)
    results = {
        "dataset": "CIFAR-10",
        "source_url": rc.CIFAR_URL,
        "source_file": "data/cifar-10-python.tar.gz",
        "source_dir": "data/cifar-10-batches-py/",
        "loader_note": ("Batches loaded with stdlib pickle; the official "
                        "batches store images as numpy arrays, so numpy "
                        "must be importable for pickle to reconstruct "
                        "them. Arrays are converted to plain Python lists "
                        "immediately; no numpy code runs in the model, "
                        "training, or evaluation. This full run streams "
                        "the batches one at a time and stores the "
                        "downscaled images in one flat stdlib array('f') "
                        "(float32, ~184 MB for all 60,000 images) instead "
                        "of nested Python float lists (~1.5 GB), because "
                        "the box has only ~0.2-0.5 GB free; values are the "
                        "exact downscale outputs rounded to float32 "
                        "(max error ~1e-7 relative)."),
        "full_dataset": {"train": len(y_train), "test": len(y_test),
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
        "train_total": train_total,
        "test_accuracy": test_acc,
        "test_correct": test_correct,
        "test_total": test_total,
        "confusion_matrix_test": cm,
        "per_class_test_accuracy": pca,
        "final_train_loss": history[-1],
        "loss_history": history,
        "epoch_times_seconds": [round(t, 2) for t in epoch_times],
        "load_preprocess_time_seconds": round(load_time, 2),
        "training_time_seconds": round(train_time, 2),
        "evaluation_time_seconds": round(eval_time, 2),
        "model_file": "data/cifar10_model.json",
    }
    if previous is not None:
        results["previous_subset_run"] = previous
    with open(RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  saved results -> {RESULTS_JSON}", flush=True)

    print("\n" + "=" * 64, flush=True)
    print(f"RESULT  CIFAR-10 test accuracy: {test_acc * 100:.2f}% "
          f"({test_correct}/{test_total})  |  train: {train_acc * 100:.2f}%  "
          f"|  {train_time:.0f}s training", flush=True)
    print("=" * 64, flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description="CIFAR-10 FULL run "
                                             "(stdlib only)")
    ap.add_argument("--train-n", type=int, default=50000)
    ap.add_argument("--test-n", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--conv-filters", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--no-augment", action="store_true",
                    help="disable horizontal-flip augmentation")
    ap.add_argument("--no-save", action="store_true",
                    help="benchmark mode: do not write model/results files")
    args = ap.parse_args()
    run(train_n=args.train_n, test_n=args.test_n, epochs=args.epochs,
        lr=args.lr, batch_size=args.batch_size,
        conv_filters=args.conv_filters, hidden=args.hidden,
        seed=args.seed, augment=not args.no_augment, save=not args.no_save)


if __name__ == "__main__":
    main()
