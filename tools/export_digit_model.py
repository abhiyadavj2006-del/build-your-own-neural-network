#!/usr/bin/env python3
"""Train a small MLP on MNIST and export its weights for the browser demo.

Pure Python standard library only (urllib, zipfile, struct, json, math,
random). No numpy, no torch, no network calls at inference time.

Pipeline
--------
1. Download MNIST (mnist.npz, ~11 MB) from the public TensorFlow mirror
   (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) into a
   cache directory (default /tmp/mnist_cache, overridable with --mnist).
   The .npz is a zip of .npy arrays; a tiny .npy reader below parses them
   without numpy.
2. Preprocess every 28x28 image -> 14x14 by 2x2 mean-pooling, values /255
   into [0, 1]. (The browser canvas does the SAME preprocessing -- see
   demo/digit.js -- so training and inference agree.)
3. Train a 196 -> 48 (tanh) -> 10 (softmax) MLP with minibatch SGD and
   cross-entropy loss on a subset of the training set.
4. Measure accuracy on a held-out slice of the official MNIST test set and
   print the REAL number. Nothing here is fabricated: the accuracy printed
   is the accuracy of the exact weights that get exported.
5. Export the weights to demo/digit_weights.js (plain JS, no build step)
   and write a few test vectors + the Python model's predictions to
   tools/digit_check_vectors.json so tools/verify_digit_model.js can check
   the JavaScript inference against the Python model with node.

Usage:
    python3 tools/export_digit_model.py [--mnist PATH] [--train N]
        [--epochs E] [--hidden H] [--test N]
"""

import argparse
import json
import math
import os
import random
import struct
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEMO_DIR = os.path.join(ROOT, "demo")

MNIST_URL = (
    "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
)
DEFAULT_CACHE = "/tmp/mnist_cache/mnist.npz"


# ---------------------------------------------------------------- .npy I/O
def read_npy(zf, name):
    """Read one .npy array from an open ZipFile; supports uint8 only."""
    raw = zf.read(name)
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{name}: not a .npy file")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        header = raw[10 : 10 + hlen].decode("latin1")
        offset = 10 + hlen
    else:  # version 2/3
        hlen = struct.unpack("<I", raw[8:12])[0]
        header = raw[12 : 12 + hlen].decode("latin1")
        offset = 12 + hlen
    meta = eval(header)  # header is a plain dict literal by spec
    if meta["descr"] != "|u1":
        raise ValueError(f"{name}: expected uint8, got {meta['descr']}")
    shape = meta["shape"]
    count = 1
    for d in shape:
        count *= d
    data = raw[offset : offset + count]
    if len(data) != count:
        raise ValueError(f"{name}: truncated data")
    return list(data), shape


def load_mnist(path):
    if not os.path.exists(path):
        print(f"Downloading MNIST from {MNIST_URL} ...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(
            MNIST_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=180) as r, open(
            path, "wb"
        ) as f:
            f.write(r.read())
        print(f"Saved to {path} ({os.path.getsize(path)} bytes)")
    with zipfile.ZipFile(path) as zf:
        x_train, s = read_npy(zf, "x_train.npy")
        y_train, _ = read_npy(zf, "y_train.npy")
        x_test, _ = read_npy(zf, "x_test.npy")
        y_test, _ = read_npy(zf, "y_test.npy")
    n_train, n_test = s[0], len(y_test)
    # Reshape flat lists into per-image lists of 784 ints.
    x_train = [x_train[i * 784 : (i + 1) * 784] for i in range(n_train)]
    x_test = [x_test[i * 784 : (i + 1) * 784] for i in range(n_test)]
    return x_train, y_train, x_test, y_test


# ------------------------------------------------------------ preprocessing
def downscale_14x14(img28):
    """28x28 uint8 image -> 196 floats in [0, 1] via 2x2 mean-pooling.

    This is the exact preprocessing the browser canvas replicates:
    a 28x28 ink image, 2x2-averaged to 14x14, divided by 255.
    """
    out = [0.0] * 196
    for r in range(14):
        base = r * 56  # two source rows of 28
        for c in range(14):
            i = base + 2 * c
            out[r * 14 + c] = (
                img28[i] + img28[i + 1] + img28[i + 28] + img28[i + 29]
            ) / (4.0 * 255.0)
    return out


# ------------------------------------------------------------------- model
def softmax(z):
    m = max(z)
    exps = [math.exp(v - m) for v in z]
    s = sum(exps)
    return [e / s for e in exps]


class MLP:
    def __init__(self, n_in, n_hidden, n_out, seed=42):
        rng = random.Random(seed)
        lim1 = math.sqrt(6.0 / (n_in + n_hidden))
        lim2 = math.sqrt(6.0 / (n_hidden + n_out))
        self.W1 = [
            [rng.uniform(-lim1, lim1) for _ in range(n_in)]
            for _ in range(n_hidden)
        ]
        self.b1 = [0.0] * n_hidden
        self.W2 = [
            [rng.uniform(-lim2, lim2) for _ in range(n_hidden)]
            for _ in range(n_out)
        ]
        self.b2 = [0.0] * n_out

    def forward(self, x):
        h = []
        for i, w in enumerate(self.W1):
            z = self.b1[i]
            z += sum(a * b for a, b in zip(w, x))
            h.append(math.tanh(z))
        logits = []
        for j, w in enumerate(self.W2):
            z = self.b2[j]
            z += sum(a * b for a, b in zip(w, h))
            logits.append(z)
        return softmax(logits), h

    def predict(self, x):
        probs, _ = self.forward(x)
        return max(range(len(probs)), key=lambda i: probs[i]), probs

    def train(self, xs, ys, epochs, batch=64, lr=0.5, seed=1234):
        rng = random.Random(seed)
        n = len(xs)
        n_hidden, n_out = len(self.b1), len(self.b2)
        for ep in range(epochs):
            order = list(range(n))
            rng.shuffle(order)
            total_loss, correct = 0.0, 0
            for start in range(0, n, batch):
                idxs = order[start : start + batch]
                m = len(idxs)
                gW1 = [[0.0] * len(self.W1[0]) for _ in range(n_hidden)]
                gb1 = [0.0] * n_hidden
                gW2 = [[0.0] * n_hidden for _ in range(n_out)]
                gb2 = [0.0] * n_out
                for idx in idxs:
                    x, y = xs[idx], ys[idx]
                    probs, h = self.forward(x)
                    total_loss += -math.log(max(probs[y], 1e-15))
                    if max(range(n_out), key=lambda i: probs[i]) == y:
                        correct += 1
                    # dL/dlogits = probs - onehot(y)
                    dz2 = probs[:]
                    dz2[y] -= 1.0
                    for j in range(n_out):
                        dj = dz2[j]
                        w2 = self.W2[j]
                        gw2 = gW2[j]
                        for i in range(n_hidden):
                            gw2[i] += dj * h[i]
                        gb2[j] += dj
                    for i in range(n_hidden):
                        dh = sum(dz2[j] * self.W2[j][i] for j in range(n_out))
                        dh *= 1.0 - h[i] * h[i]  # through tanh
                        w1 = self.W1[i]
                        gw1 = gW1[i]
                        for k, xk in enumerate(x):
                            gw1[k] += dh * xk
                        gb1[i] += dh
                step = lr / m
                for i in range(n_hidden):
                    w1, gw1 = self.W1[i], gW1[i]
                    for k in range(len(w1)):
                        w1[k] -= step * gw1[k]
                    self.b1[i] -= step * gb1[i]
                for j in range(n_out):
                    w2, gw2 = self.W2[j], gW2[j]
                    for i in range(n_hidden):
                        w2[i] -= step * gw2[i]
                    self.b2[j] -= step * gb2[j]
            print(
                f"  epoch {ep + 1}/{epochs}: "
                f"train loss {total_loss / n:.4f}, "
                f"train acc {correct / n * 100:.2f}%",
                flush=True,
            )

    def accuracy(self, xs, ys):
        correct = sum(
            1 for x, y in zip(xs, ys) if self.predict(x)[0] == y
        )
        return correct / len(xs)


def fmt(f):
    return f"{f:.6f}"


def export_js(model, meta, path):
    def mat(rows):
        return "[" + ",".join(
            "[" + ",".join(fmt(v) for v in row) + "]" for row in rows
        ) + "]"

    def vec(v):
        return "[" + ",".join(fmt(x) for x in v) + "]"

    js = f"""/* digit_weights.js -- weights for the "Draw a digit" demo.
   Trained by tools/export_digit_model.py on real MNIST data
   (see the header of that script for the full pipeline).
   Architecture: 196 inputs (14x14 downscaled digit, values in [0, 1])
     -> {meta['hidden']} hidden units (tanh) -> 10 outputs (softmax).
   Test accuracy on held-out MNIST: {(meta['test_accuracy'] * 100):.2f}%
   ({meta['test_correct']}/{meta['test_total']} correct,
   trained on {meta['train_size']} examples, {meta['epochs']} epochs).
   Plain data, no code: demo/digit.js does the forward pass.
*/
const DIGIT_MODEL_INFO = {{
  testAccuracy: {meta['test_accuracy']:.4f},
  testCorrect: {meta['test_correct']},
  testTotal: {meta['test_total']},
  trainSize: {meta['train_size']},
  epochs: {meta['epochs']},
  hidden: {meta['hidden']},
  source: "MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)",
  preprocessing: "28x28 -> 2x2 mean-pool -> 14x14, /255"
}};

const DIGIT_WEIGHTS = {{
  input: 196,
  hidden: {meta['hidden']},
  output: 10,
  W1: {mat(model.W1)},
  b1: {vec(model.b1)},
  W2: {mat(model.W2)},
  b2: {vec(model.b2)}
}};

if (typeof module !== 'undefined' && module.exports) {{
  module.exports = {{ DIGIT_WEIGHTS, DIGIT_MODEL_INFO }};
}}
"""
    with open(path, "w") as f:
        f.write(js)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist", default=DEFAULT_CACHE)
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--test", type=int, default=2000)
    args = ap.parse_args()

    x_train, y_train, x_test, y_test = load_mnist(args.mnist)
    print(f"MNIST loaded: {len(x_train)} train, {len(x_test)} test images")

    print("Preprocessing (28x28 -> 14x14, /255) ...")
    train_x = [downscale_14x14(im) for im in x_train[: args.train]]
    test_x = [downscale_14x14(im) for im in x_test[: args.test]]
    test_y = y_test[: args.test]

    model = MLP(196, args.hidden, 10)
    print(
        f"Training 196->{args.hidden}->10 MLP on {args.train} examples, "
        f"{args.epochs} epochs, batch 64, lr 0.5 ..."
    )
    model.train(train_x, y_train[: args.train], args.epochs)

    correct = 0
    for x, y in zip(test_x, test_y):
        if model.predict(x)[0] == y:
            correct += 1
    acc = correct / len(test_y)
    print(
        f"HELD-OUT TEST ACCURACY: {acc * 100:.2f}% "
        f"({correct}/{len(test_y)} on MNIST test set)"
    )

    meta = {
        "hidden": args.hidden,
        "epochs": args.epochs,
        "train_size": args.train,
        "test_total": len(test_y),
        "test_correct": correct,
        "test_accuracy": acc,
        "source": "MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)",
        "preprocessing": "28x28 -> 2x2 mean-pool -> 14x14, /255",
    }
    out_js = os.path.join(DEMO_DIR, "digit_weights.js")
    export_js(model, meta, out_js)
    print(f"Weights exported to {out_js} ({os.path.getsize(out_js)} bytes)")

    # Check vectors for the node verification: 20 test images + the
    # Python model's prediction for each, so node can confirm the JS
    # forward pass reproduces the Python model exactly.
    check = {"vectors": []}
    for i in range(20):
        pred, probs = model.predict(test_x[i])
        check["vectors"].append(
            {
                "label": test_y[i],
                "input": [round(v, 6) for v in test_x[i]],
                "python_pred": pred,
                "python_probs": [round(p, 6) for p in probs],
            }
        )
    check_path = os.path.join(HERE, "digit_check_vectors.json")
    with open(check_path, "w") as f:
        json.dump(check, f)
    print(f"Check vectors written to {check_path}")
    print("Done. Verify with: node tools/verify_digit_model.js")


if __name__ == "__main__":
    sys.exit(main())
