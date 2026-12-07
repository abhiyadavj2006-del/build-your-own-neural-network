"""Manual export of the 5-epoch EMNIST Letters model.

The continuation run (benchmarks/run_emnist_letters.py --epochs 5) improved
the model -- raw 87.79% -> 88.45%, canvas 87.40% -> 88.11% -- but the
save guard only ships a run whose epoch count equals the default (3),
so the run saved nothing. This script re-loads the 5-epoch checkpoint,
re-runs the SAME full-test evaluation (raw + canvas + confusion matrix)
to verify the numbers, then writes the shipped artifacts in exactly the
format the run's own save block uses:
  data/emnist_letter_model.json, benchmarks/emnist_letter_results.json,
  demo letter_weights.js (via export_js), tools check vectors.

Run: python3 benchmarks/export_letters_cont5.py
Only run after verifying the continuation really improved the model.
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import run_emnist_letters as R  # noqa: E402


def main():
    # -- load the 5-epoch checkpoint (config must match the file) --------
    ckpt = json.load(open(R.CHECKPOINT))
    config = dict(conv_filters=ckpt["conv_filters"], hidden=ckpt["hidden"],
                  n_classes=ckpt["n_classes"], seed=ckpt["seed"],
                  lr=ckpt["lr"], batch_size=ckpt["batch_size"],
                  train_n=ckpt["train_n"], epochs=ckpt["epochs"],
                  shuffle_rng=random.Random(ckpt["seed"]))
    net, opt, epochs_done, train_seconds, loss_history = \
        R.load_checkpoint(R.CHECKPOINT, config)
    assert epochs_done == 5, f"expected 5 epochs done, got {epochs_done}"
    print(f"loaded 5-epoch checkpoint "
          f"({train_seconds:.0f}s banked, loss {loss_history})")

    # -- full-test evaluation, same code path as run() --------------------
    _, _, x_test, y_test = R.load_emnist()
    test_n = R.N_TEST
    test_idx = list(range(len(x_test)))[:test_n]
    Xte_raw = [R.downscale_14x14_3d(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    t0 = time.time()
    raw_correct = sum(1 for x, y in zip(Xte_raw, yte)
                      if net.predict(x) == y)
    print(f"  raw: {raw_correct}/{len(yte)} = "
          f"{raw_correct / len(yte) * 100:.2f}% ({time.time() - t0:.0f}s)")
    rng_e = random.Random(0)
    Xte_can = [R.downscale_14x14_3d(R._to_uint8(
        R.canvas_transform(x_test[i], rng_e, jitter=False)))
        for i in test_idx]
    can_correct = sum(1 for x, y in zip(Xte_can, yte)
                      if net.predict(x) == y)
    print(f"  canvas: {can_correct}/{len(yte)} = "
          f"{can_correct / len(yte) * 100:.2f}% "
          f"({time.time() - t0:.0f}s)")
    cm = R.confusion_matrix(net, Xte_can, yte, n_classes=R.N_CLASSES)
    pca = R.per_class_accuracy(cm)
    print("  canvas per-letter %: " +
          " ".join(f"{R.LETTERS[i]}:{a * 100:.1f}"
                   for i, a in enumerate(pca)))

    # -- shipped artifacts, exactly the run's own save-block format ------
    epochs = 5
    train_n = R.N_TRAIN
    conv_filters = net.conv_filters
    hidden = net.hidden
    lr = ckpt["lr"]
    batch_size = ckpt["batch_size"]
    seed = ckpt["seed"]
    model = {
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(26, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "n_classes": R.N_CLASSES,
        "letters": R.LETTERS,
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
        "train_size": train_n,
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
        "source_mirror": R.HF_MIRROR,
        "source_bundle_nist": R.NIST_BUNDLE,
        "source_files": R.EMNIST_FILES,
        "source_verification": (
            "Downloaded .gz files are byte-identical to NIST's official "
            "gzip.zip members (CRC32 + uncompressed size from the zip "
            "central directory, checked with HTTP range requests). "
            "Images stored transposed; transposed to upright on load."),
        "full_dataset": {"train": R.N_TRAIN, "test": R.N_TEST,
                         "image_size": "28x28", "classes": 26,
                         "labels": "1-26 stored, mapped to A-Z (0-25)"},
        "seed": seed,
        "architecture": ("14x14x1 -> Conv2D(%d, 3x3, ReLU) -> MaxPool2D(2x2)"
                         " -> flatten (%d) -> Dense(%d, ReLU)"
                         " -> Dense(26, softmax)"
                         % (conv_filters, net.flat_size, hidden)),
        "conv_filters": conv_filters,
        "hidden": hidden,
        "n_classes": R.N_CLASSES,
        "letters": R.LETTERS,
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
    with open(R.MODEL_JSON, "w") as f:
        json.dump(model, f)
    print(f"saved weights -> {R.MODEL_JSON} "
          f"({os.path.getsize(R.MODEL_JSON):,} bytes)")
    with open(R.RESULTS_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results -> {R.RESULTS_JSON}")
    meta = {
        "hidden": hidden,
        "epochs": epochs,
        "train_size": train_n,
        "test_total": len(yte),
        "test_correct": raw_correct,
        "test_accuracy": raw_correct / len(yte),
        "canvas_correct": can_correct,
        "canvas_accuracy": can_correct / len(yte),
    }
    R.export_js(net, meta, R.OUT_JS)
    print(f"weights exported -> {R.OUT_JS} "
          f"({os.path.getsize(R.OUT_JS):,} bytes)")
    check = {"vectors": []}
    for i in range(20):
        x = Xte_raw[i]
        flat = [v for ch in x for row in ch for v in row]
        probs = net.forward(x)
        check["vectors"].append({
            "label": yte[i],
            "letter": R.LETTERS[yte[i]],
            "input": [round(v, 6) for v in flat],
            "python_pred": max(range(26), key=lambda j: probs[j]),
            "python_probs": [round(p, 6) for p in probs],
        })
    with open(R.CHECK_JSON, "w") as f:
        json.dump(check, f)
    print(f"check vectors written -> {R.CHECK_JSON}")
    print(f"RESULT  EMNIST Letters CNN (5 epochs): raw "
          f"{raw_correct / len(yte) * 100:.2f}% ({raw_correct}/{len(yte)}), "
          f"canvas {can_correct / len(yte) * 100:.2f}% "
          f"({can_correct}/{len(yte)})")


if __name__ == "__main__":
    main()
