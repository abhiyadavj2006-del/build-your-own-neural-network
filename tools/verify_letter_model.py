#!/usr/bin/env python3
"""verify_letter_model.py -- independently re-verify the EMNIST Letters
CNN from its saved weight file.

This script does NOT train anything. It rebuilds a fresh LetterCNN
(same architecture, same seed), loads the weights from
data/emnist_letter_model.json, and evaluates it on the FULL official
EMNIST Letters test set (all 20,800 images, unshuffled, in canonical
order, raw downscale AND deterministic canvas transform). The numbers
it prints must match the test accuracy recorded in
benchmarks/emnist_letter_results.json exactly; any mismatch is
reported as FAIL.

This is the "second pair of eyes" check, in the style of
tools/verify_full_models.py: the benchmark script measures accuracy
right after training, this script measures it again later, from disk,
with a fresh model object.

Usage:
    python3 tools/verify_letter_model.py
"""

import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

from run_emnist_letters import (  # noqa: E402
    LetterCNN, load_emnist, N_TRAIN, N_TEST)
from run_cnn import downscale_14x14_3d  # noqa: E402
from export_digit_model_aug import _to_uint8, canvas_transform  # noqa: E402


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(f"usage: python3 {sys.argv[0]}  (no arguments; "
              f"got: {' '.join(sys.argv[1:])})", file=sys.stderr)
        raise SystemExit(2)
    print("=" * 64)
    print("Independent re-verification of the EMNIST Letters CNN "
          "from saved weights")
    print("=" * 64)
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_emnist()
    print(f"loaded EMNIST Letters: {len(x_train)} train / "
          f"{len(x_test)} test ({time.time() - t0:.1f}s)")
    assert len(x_train) == N_TRAIN and len(x_test) == N_TEST
    assert y_train[:10] == [22, 6, 15, 14, 22, 16, 12, 10, 21, 23], \
        f"first train labels are not canonical: {y_train[:10]}"
    print("verified: canonical first train labels (0=A) "
          "22, 6, 15, 14, 22, 16, 12, 10, 21, 23")

    with open(os.path.join(ROOT, "data",
                           "emnist_letter_model.json"), encoding="utf-8") as f:
        model = json.load(f)
    with open(os.path.join(ROOT, "benchmarks",
                           "emnist_letter_results.json"), encoding="utf-8") as f:
        results = json.load(f)
    net = LetterCNN(conv_filters=model["conv_filters"],
                    hidden=model["hidden"], seed=model["seed"])
    layers = model["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])

    failures = 0
    t0 = time.time()
    Xte_raw = [downscale_14x14_3d(im) for im in x_test]
    correct = sum(1 for x, t in zip(Xte_raw, y_test)
                  if net.predict(x) == t)
    print(f"\n  re-verified raw test accuracy: {correct / len(y_test) * 100:.2f}% "
          f"({correct}/{len(y_test)}) in {time.time() - t0:.1f}s")
    print(f"  recorded raw test accuracy:    "
          f"{results['test_accuracy'] * 100:.2f}% "
          f"({results['test_correct']}/{results['test_total']})")
    if correct == results["test_correct"] and \
            results["test_total"] == len(y_test):
        print("  PASS: exact match on the full 20,800-image test set (raw)")
    else:
        print("  FAIL: mismatch with recorded results (raw)")
        failures += 1

    t0 = time.time()
    rng_e = random.Random(0)
    Xte_can = [downscale_14x14_3d(_to_uint8(
        canvas_transform(im, rng_e, jitter=False))) for im in x_test]
    correct_can = sum(1 for x, t in zip(Xte_can, y_test)
                      if net.predict(x) == t)
    print(f"\n  re-verified canvas test accuracy: "
          f"{correct_can / len(y_test) * 100:.2f}% "
          f"({correct_can}/{len(y_test)}) in {time.time() - t0:.1f}s")
    print(f"  recorded canvas test accuracy:    "
          f"{results['canvas_accuracy'] * 100:.2f}% "
          f"({results['canvas_correct']}/{results['test_total']})")
    if correct_can == results["canvas_correct"]:
        print("  PASS: exact match on the full 20,800-image test set "
              "(canvas)")
    else:
        print("  FAIL: mismatch with recorded results (canvas)")
        failures += 1

    print("\n" + "=" * 64)
    print("ALL CHECKS PASSED" if failures == 0
          else f"{failures} CHECK(S) FAILED")
    print("=" * 64)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
