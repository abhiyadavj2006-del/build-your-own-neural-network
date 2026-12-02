#!/usr/bin/env python3
"""verify_full_models.py -- independently re-verify the MNIST benchmark
models from their saved weight files.

This script does NOT train anything. It rebuilds a fresh MLP and a fresh
TinyCNN (same architectures, same seed), loads the weights from
data/mnist_model.json and data/cnn_model.json, and evaluates each model
on the FULL official MNIST test set (all 10,000 images, unshuffled,
in canonical order). The numbers it prints must match the test
accuracy recorded in benchmarks/mnist_results.json and
benchmarks/cnn_results.json exactly; any mismatch is reported as FAIL.

This is the "second pair of eyes" check: the benchmark scripts measure
accuracy right after training, this script measures it again later,
from disk, with fresh model objects.

Usage:
    python3 tools/verify_full_models.py
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

from neuralnet import Dense, NeuralNetwork  # noqa: E402
from run_mnist import (  # noqa: E402
    load_mnist_npz, downscale_14x14, MNIST_NPZ)
from run_cnn import TinyCNN, downscale_14x14_3d  # noqa: E402

SEED = 42


def load_mlp_weights(path):
    with open(path) as f:
        return json.load(f)


def build_mlp_from_weights(model):
    arch = model["architecture"]
    net = NeuralNetwork(arch, hidden=model["hidden_activation"],
                        output=model["output_activation"],
                        loss=model["loss"], seed=model["seed"])
    dense_layers = [l for l in net.layers if isinstance(l, Dense)]
    saved = model["layers"]
    assert len(dense_layers) == len(saved), (
        f"architecture mismatch: {len(dense_layers)} Dense layers, "
        f"{len(saved)} saved")
    for layer, w in zip(dense_layers, saved):
        layer.W = [row[:] for row in w["W"]]
        layer.b = list(w["b"])
    return net


def build_cnn_from_weights(model):
    net = TinyCNN(conv_filters=model["conv_filters"],
                  hidden=model["hidden"], seed=model["seed"])
    layers = model["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])
    return net


def main():
    print("=" * 64)
    print("Independent re-verification of MNIST models from saved weights")
    print("=" * 64)
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_mnist_npz(MNIST_NPZ)
    print(f"loaded MNIST: {len(x_train)} train / {len(x_test)} test "
          f"({time.time() - t0:.1f}s)")
    assert len(x_train) == 60000 and len(x_test) == 10000
    assert y_train[:10] == [5, 0, 4, 1, 9, 2, 1, 3, 1, 4], \
        "first train labels are not canonical"
    print("verified: canonical first labels 5, 0, 4, 1, 9, 2, 1, 3, 1, 4")

    failures = 0

    # -- MLP ---------------------------------------------------------------
    print("\n[MLP] data/mnist_model.json")
    mlp_model = load_mlp_weights(os.path.join(ROOT, "data",
                                              "mnist_model.json"))
    mlp_results = json.load(open(os.path.join(
        ROOT, "benchmarks", "mnist_results.json")))
    net = build_mlp_from_weights(mlp_model)
    t0 = time.time()
    Xte = [downscale_14x14(im) for im in x_test]
    correct = sum(1 for x, t in zip(Xte, y_test)
                  if net.predict(x) == t)
    acc = correct / len(y_test)
    print(f"  re-verified test accuracy: {acc * 100:.2f}% "
          f"({correct}/{len(y_test)}) in {time.time() - t0:.1f}s")
    print(f"  recorded test accuracy:    "
          f"{mlp_results['test_accuracy'] * 100:.2f}% "
          f"({mlp_results['test_correct']}/{mlp_results['test_total']})")
    if correct == mlp_results["test_correct"] and \
            mlp_results["test_total"] == len(y_test):
        print("  PASS: exact match on the full 10,000-image test set")
    else:
        print("  FAIL: mismatch with recorded results")
        failures += 1

    # -- CNN ---------------------------------------------------------------
    print("\n[CNN] data/cnn_model.json")
    cnn_model = json.load(open(os.path.join(ROOT, "data",
                                            "cnn_model.json")))
    cnn_results = json.load(open(os.path.join(
        ROOT, "benchmarks", "cnn_results.json")))
    cnn = build_cnn_from_weights(cnn_model)
    t0 = time.time()
    Xte3 = [downscale_14x14_3d(im) for im in x_test]
    correct = sum(1 for x, t in zip(Xte3, y_test)
                  if cnn.predict(x) == t)
    acc = correct / len(y_test)
    print(f"  re-verified test accuracy: {acc * 100:.2f}% "
          f"({correct}/{len(y_test)}) in {time.time() - t0:.1f}s")
    print(f"  recorded test accuracy:    "
          f"{cnn_results['test_accuracy'] * 100:.2f}% "
          f"({cnn_results['test_correct']}/{cnn_results['test_total']})")
    if correct == cnn_results["test_correct"] and \
            cnn_results["test_total"] == len(y_test):
        print("  PASS: exact match on the full 10,000-image test set")
    else:
        print("  FAIL: mismatch with recorded results")
        failures += 1

    print("\n" + "=" * 64)
    print("ALL CHECKS PASSED" if failures == 0
          else f"{failures} CHECK(S) FAILED")
    print("=" * 64)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
