#!/usr/bin/env python3
"""Train the digit-demo CNN and export it for the browser demo.

Why a CNN (diagnosis, 2026-12-03)
----------------------------------
The MLP demo (demo/digit.js, 196->48->10) was fragile on real
hand-drawn digits: a 2 px shift alone collapsed its accuracy, and
two rounds of augmented retraining still failed the live browser
test -- the last one 0/6 (4->3, 8->5, 6->0, 3->0, 7->3), even though
the round-2 synthetic mouse-style test scored 99.0%. That test was
circular: the model trained on strokes from the same generator it
was tested on. Real mouse drawings differ systematically, and an
MLP has no translation invariance to absorb the difference.

A small CNN (convolution + max-pooling) is the principled fix: the
pooled feature maps are robust to the few-pixel shifts and stroke
variations that kill the MLP. This script trains exactly the
architecture of benchmarks/run_cnn.py (which scored 98.17% on the
full MNIST test set), but on canvas-transformed images with heavy
augmentation, so the model matches what the browser canvas feeds it.

What it does
------------
1. Loads MNIST (60,000 train / 10,000 test) from data/mnist.npz.
2. Builds an augmented training set from a seeded shuffle of 20,000
   train images: 80% canvas bbox-fit transform with jitter
   (rotation +/-15 deg, shift +/-2.5 px, scale 0.88-1.12, dilate /
   erode), 20% plain affine jitter -- the same transforms
   tools/export_digit_model_aug.py uses. Classes 4/5/6/7/8 get a
   second, differently augmented copy (the confused classes).
   Plus ~2,800 synthetic mouse-style digits from
   tools/synth_digits.py (seed 777001 -- a DIFFERENT seed from the
   evaluation sets, so the training synthetics and the test
   synthetics are different samples).
3. Trains TinyCNN (14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
   -> flatten (288) -> Dense(64, ReLU) -> Dense(10, softmax)),
   cross-entropy, mini-batch Adam lr 0.003, batch 32, 3 epochs.
4. Evaluates, in Python, on the FULL 10,000-image test set (raw
   downscale AND deterministic canvas transform), on the mouse-style
   set (tools/mouse_style_vectors.json, 300 digits) and on a HELD-OUT
   mouse-style set (seed 777, 50/digit, 500 digits, never trained
   on), saved to tools/mouse_style_heldout_vectors.json.
5. Saves data/cnn_digit_model.json (weights + config, same schema
   as data/cnn_model.json) and demo/cnn_digit_weights.js (JS format
   with CNN_DIGIT_MODEL_INFO), plus tools/cnn_digit_check_vectors.json
   (20 vectors with Python probabilities for the JS-vs-Python check).

Pure Python standard library only. Run:
    python3 tools/export_cnn_digit_model.py [--train N] [--epochs E]
Takes roughly 15-20 minutes for the default (20,000 images, 3 epochs).
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BENCH = os.path.join(ROOT, "benchmarks")
DEMO_DIR = os.path.join(ROOT, "demo")
sys.path.insert(0, HERE)
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.join(ROOT, "src"))

from export_digit_model import load_mnist  # noqa: E402
from export_digit_model_aug import (  # noqa: E402
    canvas_transform, plain_affine, _to_uint8)
from synth_digits import synthetic_digit, synthetic_seven  # noqa: E402
from run_cnn import (  # noqa: E402
    TinyCNN, downscale_14x14_3d, one_hot, _scale_grads_in_place,
    cross_entropy_loss, cross_entropy_grad, accuracy,
    confusion_matrix, per_class_accuracy)
from optimizers import Adam  # noqa: E402

DEFAULT_MNIST = os.path.join(ROOT, "data", "mnist.npz")
MODEL_JSON = os.path.join(ROOT, "data", "cnn_digit_model.json")
OUT_JS = os.path.join(DEMO_DIR, "cnn_digit_weights.js")
HELDOUT_JSON = os.path.join(HERE, "mouse_style_heldout_vectors.json")
MOUSE_JSON = os.path.join(HERE, "mouse_style_vectors.json")
CHECK_JSON = os.path.join(HERE, "cnn_digit_check_vectors.json")

SEED = 42
SYNTH_TRAIN_SEED = 777001   # training synthetics: different seed from
                            # both evaluation sets (20261203 and 777)
HELDOUT_SEED = 777


def _fmt(f):
    return f"{f:.6f}"


def export_js(net, meta, path):
    def mat4(w):
        # conv W: [F][C][KH][KW] -> nested JS arrays, same nesting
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

    js = f"""/* cnn_digit_weights.js -- weights for the "Draw a digit" CNN demo.
   Trained by tools/export_cnn_digit_model.py on real MNIST data with
   heavy augmentation (canvas bbox fit + rot +/-15deg, shift +/-2.5px,
   scale, dilate/erode) plus synthetic mouse-style digits.
   The CNN replaces the fragile MLP demo (demo/digit_weights.js): two
   augmented MLP retrains still failed the live browser test 0/6, so
   the demo now uses convolution + pooling, which are robust to the
   few-pixel shifts and stroke variations of real hand-drawn digits.
   Architecture: 14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
     -> flatten (288) -> Dense(64, ReLU) -> Dense(10, softmax).
   Test accuracy on the FULL MNIST test set: {(meta['test_accuracy'] * 100):.2f}%
   ({meta['test_correct']}/{meta['test_total']} correct,
   trained on {meta['train_size']} examples, {meta['epochs']} epochs).
   Canvas-equivalent (bbox-transformed) test accuracy:
   {(meta['canvas_accuracy'] * 100):.2f}% ({meta['canvas_correct']}/{meta['test_total']}).
   Mouse-style synthetic set: {meta['mouse_accuracy'] * 100:.1f}%
   ({meta['mouse_correct']}/{meta['mouse_total']}); held-out mouse-style
   set (different seed, never trained on): {meta['heldout_accuracy'] * 100:.1f}%
   ({meta['heldout_correct']}/{meta['heldout_total']}).
   Plain data, no code: demo/cnn_digit.js does the forward pass.
*/
const CNN_DIGIT_MODEL_INFO = {{
  testAccuracy: {meta['test_accuracy']:.4f},
  testCorrect: {meta['test_correct']},
  testTotal: {meta['test_total']},
  canvasAccuracy: {meta['canvas_accuracy']:.4f},
  canvasCorrect: {meta['canvas_correct']},
  mouseAccuracy: {meta['mouse_accuracy']:.4f},
  mouseCorrect: {meta['mouse_correct']},
  mouseTotal: {meta['mouse_total']},
  heldoutAccuracy: {meta['heldout_accuracy']:.4f},
  heldoutCorrect: {meta['heldout_correct']},
  heldoutTotal: {meta['heldout_total']},
  trainSize: {meta['train_size']},
  epochs: {meta['epochs']},
  warmStart: false,
  hidden: 64,
  convFilters: 8,
  source: "MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)",
  preprocessing: "28x28 -> canvas bbox fit 20x20 + aug (rot +/-15deg, shift +/-2.5px, scale, dilate/erode) + synthetic mouse-style digits -> 2x2 mean-pool -> 14x14, /255"
}};

const CNN_DIGIT_WEIGHTS = {{
  convW: {mat4(net.conv.W)},
  convB: {vec(net.conv.b)},
  W1: {mat(net.dense1.W)},
  b1: {vec(net.dense1.b)},
  W2: {mat(net.dense2.W)},
  b2: {vec(net.dense2.b)}
}};

if (typeof module !== 'undefined' && module.exports) {{
  module.exports = {{ CNN_DIGIT_WEIGHTS, CNN_DIGIT_MODEL_INFO }};
}}
"""
    with open(path, "w") as f:
        f.write(js)


def _score_cnn(net, samples):
    """samples: list of (label, img28 uint8). Score through the
    deterministic canvas transform + 2x2 downscale, exactly like the
    browser. Returns (per-digit dict, correct, total)."""
    rng = random.Random(0)
    per = {d: {"correct": 0, "total": 0, "as": {}} for d in range(10)}
    for label, img in samples:
        x = downscale_14x14_3d(_to_uint8(
            canvas_transform(img, rng, jitter=False)))
        pred = net.predict(x)
        p = per[label]
        p["total"] += 1
        p["as"][pred] = p["as"].get(pred, 0) + 1
        if pred == label:
            p["correct"] += 1
    total = sum(p["total"] for p in per.values())
    correct = sum(p["correct"] for p in per.values())
    return per, correct, total


def _print_per(per, correct, total, title):
    print(f"\n{title}: {correct}/{total} = {correct / total * 100:.1f}%")
    for d in range(10):
        p = per[d]
        conf = sorted(p["as"].items(), key=lambda kv: -kv[1])
        print(f"  {d}: {p['correct']}/{p['total']} "
              f"({p['correct'] / p['total'] * 100:.1f}%)  "
              f"predicted as: {dict(conf)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", default=DEFAULT_MNIST)
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    rng = random.Random(SEED)
    x_train, y_train, x_test, y_test = load_mnist(args.mnist)
    print(f"MNIST loaded: {len(x_train)} train, {len(x_test)} test images")

    # -- build the augmented training set ---------------------------------
    print(f"Augmenting {args.train} training images "
          f"(canvas bbox fit + rot/shift/scale/dilate/erode) ...", flush=True)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[: args.train]
    train_x, train_y = [], []
    t0 = time.time()
    for i, idx in enumerate(train_idx):
        im, y = x_train[idx], y_train[idx]
        if rng.random() < 0.8:
            t = canvas_transform(im, rng, jitter=True)
        else:
            t = plain_affine(im, rng)
        train_x.append(downscale_14x14_3d(_to_uint8(t)))
        train_y.append(y)
        if y in (4, 5, 6, 7, 8):  # second, differently augmented copy
            t2 = canvas_transform(im, rng, jitter=True)
            train_x.append(downscale_14x14_3d(_to_uint8(t2)))
            train_y.append(y)
        if (i + 1) % 5000 == 0:
            print(f"  augmented {i + 1}/{len(train_idx)} "
                  f"({time.time() - t0:.0f}s) ...", flush=True)
    # 300 synthetic 7s + ~2,500 synthetic mouse-style digits for all
    # classes (seed differs from both evaluation sets).
    srng = random.Random(SYNTH_TRAIN_SEED)
    for _ in range(300):
        s7 = synthetic_seven(srng)
        t = canvas_transform(s7, srng, jitter=True)
        train_x.append(downscale_14x14_3d(_to_uint8(t)))
        train_y.append(7)
    synth_counts = {0: 100, 1: 200, 2: 150, 3: 300, 4: 400,
                    5: 400, 6: 400, 7: 0, 8: 400, 9: 150}
    n_synth = 0
    for d, n in synth_counts.items():
        for _ in range(n):
            s = synthetic_digit(d, srng)
            t = canvas_transform(s, srng, jitter=True)
            train_x.append(downscale_14x14_3d(_to_uint8(t)))
            train_y.append(d)
            n_synth += 1
    print(f"Augmented training set: {len(train_x)} examples "
          f"(incl. 300 synthetic 7s + {n_synth} synthetic mouse-style "
          f"digits), augmentation took {time.time() - t0:.0f}s", flush=True)

    # -- train --------------------------------------------------------------
    net = TinyCNN(conv_filters=8, hidden=64, seed=SEED)
    print(net.summary())
    print(f"Training on {len(train_x)} examples, {args.epochs} epochs, "
          f"batch {args.batch_size}, Adam lr {args.lr} ...", flush=True)
    opt = Adam(lr=args.lr)
    ytr_oh = [one_hot(t) for t in train_y]
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        idx = list(range(len(train_x)))
        rng.shuffle(idx)
        epoch_loss = 0.0
        for start in range(0, len(train_x), args.batch_size):
            batch = idx[start:start + args.batch_size]
            net.zero_grad()
            batch_loss = 0.0
            for i in batch:
                probs, relu_out = net.forward_train(train_x[i])
                batch_loss += cross_entropy_loss(probs, ytr_oh[i])
                net.backward(probs, ytr_oh[i], relu_out)
            for layer in net.trainable:
                _scale_grads_in_place(layer, 1.0 / len(batch))
            opt.step(net.trainable)
            epoch_loss += batch_loss
        epoch_loss /= len(train_x)
        print(f"  epoch {epoch}  loss {epoch_loss:.6f} "
              f"({time.time() - t0:.0f}s elapsed)", flush=True)
    train_time = time.time() - t0
    print(f"Training took {train_time:.0f}s "
          f"({train_time / (args.epochs * len(train_x)) * 1000:.2f} "
          f"ms/sample)")

    # -- evaluate: full 10k test set, raw + canvas --------------------------
    print("\nEvaluating on the FULL 10,000-image test set ...", flush=True)
    t0 = time.time()
    Xte_raw = [downscale_14x14_3d(im) for im in x_test]
    raw_correct = sum(1 for x, y in zip(Xte_raw, y_test)
                      if net.predict(x) == y)
    print(f"  raw: {raw_correct}/10000 = {raw_correct / 100:.2f}% "
          f"({time.time() - t0:.0f}s)", flush=True)
    rng_e = random.Random(0)
    Xte_can = [downscale_14x14_3d(_to_uint8(
        canvas_transform(im, rng_e, jitter=False))) for im in x_test]
    can_correct = sum(1 for x, y in zip(Xte_can, y_test)
                      if net.predict(x) == y)
    print(f"  canvas: {can_correct}/10000 = {can_correct / 100:.2f}% "
          f"({time.time() - t0:.0f}s)", flush=True)
    cm = confusion_matrix(net, Xte_can, y_test)
    pca = per_class_accuracy(cm)
    print("  canvas per-class %: " +
          " ".join(f"{a * 100:.1f}" for a in pca))

    # -- evaluate: mouse-style sets -----------------------------------------
    with open(MOUSE_JSON) as f:
        mouse_vecs = json.load(f)["vectors"]
    per_m, mc, mt = _score_cnn(
        net, [(v["label"], v["pixels28"]) for v in mouse_vecs])
    _print_per(per_m, mc, mt,
               "Mouse-style set (tools/mouse_style_vectors.json, 300)")

    # Held-out mouse-style set: different seed, never trained on.
    hrng = random.Random(HELDOUT_SEED)
    heldout = []
    for d in range(10):
        for _ in range(50):
            heldout.append((d, _to_uint8(synthetic_digit(d, hrng))))
    with open(HELDOUT_JSON, "w") as f:
        json.dump({"vectors": [
            {"label": d, "pixels28": img} for d, img in heldout]}, f)
    print(f"\nSaved held-out mouse-style set ({len(heldout)} vectors) to "
          f"{HELDOUT_JSON}")
    per_h, hc, ht = _score_cnn(net, heldout)
    _print_per(per_h, hc, ht,
               f"Held-out mouse-style set (seed {HELDOUT_SEED}, 500, "
               "never trained on)")

    # -- save model ---------------------------------------------------------
    model = {
        "architecture": ("14x14x1 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (288) -> Dense(64, ReLU)"
                         " -> Dense(10, softmax)"),
        "conv_filters": 8,
        "hidden": 64,
        "hidden_activation": "relu",
        "output_activation": "softmax",
        "loss": "ce",
        "optimizer": "Adam",
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "seed": SEED,
        "preprocessing": ("28x28 -> canvas bbox fit 20x20 + aug "
                          "(rot +/-15deg, shift +/-2.5px, scale, "
                          "dilate/erode) + synthetic mouse-style digits "
                          "-> 2x2 mean-pool -> 14x14, /255"),
        "train_size": len(train_x),
        "epochs": args.epochs,
        "train_accuracy": None,
        "test_accuracy": raw_correct / 10000,
        "test_correct": raw_correct,
        "test_total": 10000,
        "canvas_accuracy": can_correct / 10000,
        "canvas_correct": can_correct,
        "mouse_accuracy": mc / mt,
        "mouse_correct": mc,
        "mouse_total": mt,
        "heldout_accuracy": hc / ht,
        "heldout_correct": hc,
        "heldout_total": ht,
        "per_class_canvas_accuracy": pca,
        "confusion_matrix_canvas": cm,
        "training_time_seconds": round(train_time, 2),
        "layers": {
            "conv": {"W": net.conv.W, "b": net.conv.b},
            "dense1": {"W": net.dense1.W, "b": net.dense1.b},
            "dense2": {"W": net.dense2.W, "b": net.dense2.b},
        },
    }
    with open(MODEL_JSON, "w") as f:
        json.dump(model, f)
    print(f"\nSaved weights -> {MODEL_JSON} "
          f"({os.path.getsize(MODEL_JSON):,} bytes)")

    meta = {
        "hidden": 64,
        "epochs": args.epochs,
        "train_size": len(train_x),
        "test_total": 10000,
        "test_correct": raw_correct,
        "test_accuracy": raw_correct / 10000,
        "canvas_correct": can_correct,
        "canvas_accuracy": can_correct / 10000,
        "mouse_correct": mc,
        "mouse_accuracy": mc / mt,
        "mouse_total": mt,
        "heldout_correct": hc,
        "heldout_accuracy": hc / ht,
        "heldout_total": ht,
    }
    export_js(net, meta, OUT_JS)
    print(f"Weights exported to {OUT_JS} ({os.path.getsize(OUT_JS)} bytes)")

    # Check vectors for the JS-vs-Python agreement test.
    check = {"vectors": []}
    for i in range(20):
        x = Xte_raw[i]
        flat = [v for ch in x for row in ch for v in row]
        probs = net.forward(x)
        check["vectors"].append({
            "label": y_test[i],
            "input": [round(v, 6) for v in flat],
            "python_pred": max(range(10), key=lambda j: probs[j]),
            "python_probs": [round(p, 6) for p in probs],
        })
    with open(CHECK_JSON, "w") as f:
        json.dump(check, f)
    print(f"Check vectors written to {CHECK_JSON}")

    print("\n" + "=" * 64)
    print(f"RESULT  CNN digit demo: raw {raw_correct / 100:.2f}% "
          f"({raw_correct}/10000), canvas {can_correct / 100:.2f}% "
          f"({can_correct}/10000)")
    print(f"        mouse-style {mc}/{mt} = {mc / mt * 100:.1f}%, "
          f"held-out {hc}/{ht} = {hc / ht * 100:.1f}%")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
