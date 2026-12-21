#!/usr/bin/env python3
"""verify_new_models.py -- independently re-verify the new full-run models
from their saved weight files.

This script does NOT train anything. It rebuilds fresh models (same
architectures, same seed), loads the weights from disk, and evaluates
each model on the FULL official test set (unshuffled, canonical order),
exactly as the training runs did (same preprocessing, seed 42):

  * Fashion-MNIST MLP  -- data/fashion_mlp_model.json
    (claimed test 8485/10000, train 51748/60000, 5 epochs)
  * Fashion-MNIST CNN  -- data/fashion_cnn_model.json
    (claimed test 8643/10000, train 52873/60000, 3 epochs)
  * CIFAR-10 CNN       -- data/cifar10_model.json
    (claimed test 5218/10000, train 26660/50000, 3 epochs)
    Uses the compact float32 array('f') loader from
    benchmarks/run_cifar10_full.py (reused, not reinvented), and
    checks the loaded values against the reference downscale on a
    sample of real test images.
  * GPT 300-step       -- data/gpt_model_300.json
    (claimed val loss 2.4438 on the same 16,000-token val split,
    8 val batches, seed 43 = training seed 42 + 1, as in
    src/gpt.py train_gpt)

The numbers it prints must match the recorded results exactly; any
mismatch is reported as FAIL. Train-set counts are NOT re-scored
here (re-scoring 50k-60k train images would take hours on this box);
only the full test sets and the GPT val loss are re-verified.

Also verifies the shipped 300-step demo export (fallback; the demo
page's primary model is demo/gpt_longrun_weights.js, which this
script does NOT check):
  * demo/gpt_weights.js (parsed in Node by tools/verify_gpt_js.js,
    or here in Python by JSON extraction) must carry exactly the
    data/gpt_model_300.json weights, plus GPT_CHARS, num_parameters
    and the window wrapper the demo page needs.
  * demo/gpt_weights.js.bak30, IF PRESENT, must carry the old
    data/gpt_model.json weights (note: the .bak30 export rounded
    floats to 6 decimals, so its max abs diff is expected to be
    <= 5e-7, not 0 -- reported exactly, not smoothed over). It is a
    local backup only (gitignored, moved outside the repo
    2026-12-21), so in a fresh clone it is absent and this check
    prints SKIP instead of failing.

Usage:
    python3 tools/verify_new_models.py [--only fashion-mlp|fashion-cnn|cifar|gpt|gpt-js]
    # run each section sequentially, one at a time, with nohup + a log:
    nohup python3 tools/verify_new_models.py --only fashion-mlp > <tempdir>/verify_fashion_mlp.log 2>&1 &
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

from neuralnet import Dense, NeuralNetwork  # noqa: E402
from run_fashion import load_fashion, downscale_14x14  # noqa: E402
from run_cnn import TinyCNN, downscale_14x14_3d  # noqa: E402
from run_cifar10 import (  # noqa: E402
    SmallCifarCNN, downscale_16x16_3d, _load_batch, CIFAR_DIR)
from run_cifar10_full import (  # noqa: E402
    load_cifar10_compact, get_image, accuracy_compact)
from gpt import CharTokenizer, GPT, load_corpus, evaluate  # noqa: E402

SEED = 42


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def max_abs_diff(a, b, path=""):
    """Max |a-b| over two nested JSON structures (numbers only).

    Returns (max_diff, path_of_max). Non-numeric leaves must be equal;
    dicts must have the same keys (extra/missing keys raise).
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            raise ValueError(
                f"key mismatch at {path or 'root'}: "
                f"only-in-a={sorted(set(a) - set(b))} "
                f"only-in-b={sorted(set(b) - set(a))}")
        worst, worst_path = 0.0, path
        for k in a:
            d, p = max_abs_diff(a[k], b[k], f"{path}.{k}" if path else k)
            if d > worst:
                worst, worst_path = d, p
        return worst, worst_path
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(
                f"length mismatch at {path}: {len(a)} vs {len(b)}")
        worst, worst_path = 0.0, path
        for i, (x, y) in enumerate(zip(a, b)):
            d, p = max_abs_diff(x, y, f"{path}[{i}]")
            if d > worst:
                worst, worst_path = d, p
        return worst, worst_path
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)), path
    if a != b:
        raise ValueError(f"value mismatch at {path}: {a!r} vs {b!r}")
    return 0.0, path


def extract_js_weights(path):
    """Parse a demo/gpt_weights.js export without executing it.

    Returns (weights_dict, chars_list, raw_text). The file format is
    (see tools/export_gpt_weights.py):
        // header comments
        const GPT_WEIGHTS = {...};
        const GPT_CHARS = [...];
        if (typeof window !== 'undefined') { ... }
    """
    raw = open(path, encoding="utf-8").read()
    marker = "const GPT_WEIGHTS = "
    start = raw.index(marker) + len(marker)
    weights, end = json.JSONDecoder().raw_decode(raw[start:])
    marker2 = "const GPT_CHARS = "
    start2 = raw.index(marker2) + len(marker2)
    chars, _ = json.JSONDecoder().raw_decode(raw[start2:])
    return weights, chars, raw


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


def build_cnn_from_weights(model, cls):
    net = cls(conv_filters=model["conv_filters"],
              hidden=model["hidden"], seed=model["seed"])
    layers = model["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])
    return net


def confusion_matrix(net, X, y, n_classes=10):
    cm = [[0] * n_classes for _ in range(n_classes)]
    for x, t in zip(X, y):
        cm[t][net.predict(x)] += 1
    return cm


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------

def verify_fashion_mlp():
    print("\n[Fashion MLP] data/fashion_mlp_model.json", flush=True)
    results = json.load(open(os.path.join(
        ROOT, "benchmarks", "fashion_results.json"), encoding="utf-8"))["mlp"]
    model = json.load(open(os.path.join(
        ROOT, "data", "fashion_mlp_model.json"), encoding="utf-8"))
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_fashion()
    print(f"  loaded Fashion-MNIST: {len(x_train)} train / "
          f"{len(y_test)} test ({time.time() - t0:.1f}s)", flush=True)
    assert len(x_train) == 60000 and len(x_test) == 10000
    assert y_train[:10] == [9, 0, 0, 3, 0, 2, 7, 2, 5, 5], \
        f"first train labels are not canonical: {y_train[:10]}"
    print("  verified: canonical first train labels "
          "9, 0, 0, 3, 0, 2, 7, 2, 5, 5", flush=True)
    net = build_mlp_from_weights(model)
    t0 = time.time()
    Xte = [downscale_14x14(im) for im in x_test]
    correct = sum(1 for x, t in zip(Xte, y_test)
                  if net.predict(x) == t)
    print(f"  re-verified test accuracy: {correct / len(y_test) * 100:.2f}% "
          f"({correct}/{len(y_test)}) in {time.time() - t0:.1f}s", flush=True)
    print(f"  recorded test accuracy:    "
          f"{results['test_accuracy'] * 100:.2f}% "
          f"({results['test_correct']}/{results['test_total']})", flush=True)
    cm = confusion_matrix(net, Xte, y_test)
    print(f"  confusion matrix matches recorded: "
          f"{cm == results['confusion_matrix_test']}", flush=True)
    ok = (correct == results["test_correct"]
          and results["test_total"] == len(y_test)
          and cm == results["confusion_matrix_test"])
    print("  PASS: exact match on the full 10,000-image test set"
          if ok else "  FAIL: mismatch with recorded results", flush=True)
    return ok


def verify_fashion_cnn():
    print("\n[Fashion CNN] data/fashion_cnn_model.json", flush=True)
    results = json.load(open(os.path.join(
        ROOT, "benchmarks", "fashion_results.json"), encoding="utf-8"))["cnn"]
    model = json.load(open(os.path.join(
        ROOT, "data", "fashion_cnn_model.json"), encoding="utf-8"))
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_fashion()
    print(f"  loaded Fashion-MNIST: {len(x_train)} train / "
          f"{len(y_test)} test ({time.time() - t0:.1f}s)", flush=True)
    assert len(x_train) == 60000 and len(x_test) == 10000
    cnn = build_cnn_from_weights(model, TinyCNN)
    t0 = time.time()
    Xte = [downscale_14x14_3d(im) for im in x_test]
    correct = 0
    cm = [[0] * 10 for _ in range(10)]
    for x, t in zip(Xte, y_test):
        p = cnn.predict(x)
        cm[t][p] += 1
        if p == t:
            correct += 1
    print(f"  re-verified test accuracy: {correct / len(y_test) * 100:.2f}% "
          f"({correct}/{len(y_test)}) in {time.time() - t0:.1f}s", flush=True)
    print(f"  recorded test accuracy:    "
          f"{results['test_accuracy'] * 100:.2f}% "
          f"({results['test_correct']}/{results['test_total']})", flush=True)
    print(f"  confusion matrix matches recorded: "
          f"{cm == results['confusion_matrix_test']}", flush=True)
    ok = (correct == results["test_correct"]
          and results["test_total"] == len(y_test)
          and cm == results["confusion_matrix_test"])
    print("  PASS: exact match on the full 10,000-image test set"
          if ok else "  FAIL: mismatch with recorded results", flush=True)
    return ok


def verify_cifar():
    print("\n[CIFAR-10 CNN] data/cifar10_model.json", flush=True)
    results = json.load(open(os.path.join(
        ROOT, "benchmarks", "cifar10_results.json"), encoding="utf-8"))
    model = json.load(open(os.path.join(
        ROOT, "data", "cifar10_model.json"), encoding="utf-8"))
    t0 = time.time()
    x_train, y_train, x_test, y_test, names = load_cifar10_compact()
    print(f"  loaded CIFAR-10 (compact float32 store): "
          f"{len(y_train)} train / {len(y_test)} test "
          f"({time.time() - t0:.1f}s)", flush=True)
    assert len(y_train) == 50000 and len(y_test) == 10000
    # Loader equivalence: compact values vs the reference downscale on
    # real test images (first 5 of the official test batch).
    raw_test, raw_labels = _load_batch(
        os.path.join(CIFAR_DIR, "test_batch"))
    worst = 0.0
    for i in range(5):
        ref = downscale_16x16_3d(raw_test[i])
        got = get_image(x_test, i)
        assert raw_labels[i] == y_test[i]
        for c in range(3):
            for r in range(16):
                for col in range(16):
                    worst = max(worst, abs(ref[c][r][col] - got[c][r][col]))
    print(f"  compact loader vs reference downscale (5 test images, "
          f"768 values each): max abs diff {worst:.3e}", flush=True)
    loader_ok = worst <= 1e-6
    print("  loader equivalence: PASS" if loader_ok
          else "  loader equivalence: FAIL", flush=True)
    net = build_cnn_from_weights(model, SmallCifarCNN)
    t0 = time.time()
    correct, total = accuracy_compact(net, x_test, y_test,
                                      list(range(len(y_test))))
    print(f"  re-verified test accuracy: {correct / total * 100:.2f}% "
          f"({correct}/{total}) in {time.time() - t0:.1f}s", flush=True)
    print(f"  recorded test accuracy:    "
          f"{results['test_accuracy'] * 100:.2f}% "
          f"({results['test_correct']}/{results['test_total']})", flush=True)
    ok = (correct == results["test_correct"]
          and results["test_total"] == total and loader_ok)
    print("  PASS: exact match on the full 10,000-image test set"
          if ok else "  FAIL: mismatch with recorded results", flush=True)
    return ok


def verify_gpt():
    print("\n[GPT 300-step] data/gpt_model_300.json", flush=True)
    run = json.load(open(os.path.join(
        ROOT, "benchmarks", "gpt_300_run.json"), encoding="utf-8"))
    claimed = run["val_loss_final"]
    text = load_corpus(os.path.join(ROOT, "data", "tiny_shakespeare.txt"))
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train_ids, val_ids = data[:split], data[split:]
    print(f"  corpus: {len(text)} chars, {len(data)} tokens, "
          f"vocab {tok.vocab_size}, train {len(train_ids)} / "
          f"val {len(val_ids)} tokens", flush=True)
    assert len(val_ids) == 16000 and tok.vocab_size == 61
    model = GPT.load(os.path.join(ROOT, "data", "gpt_model_300.json"))
    print(f"  loaded model: {model.num_parameters()} parameters "
          f"(recorded {run['parameters']})", flush=True)
    assert model.num_parameters() == run["parameters"] == 107453
    t0 = time.time()
    # Same val protocol as train_gpt: 8 random 64-token windows,
    # seed = training seed 42 + 1 = 43.
    val = evaluate(model, val_ids, 8, 64, seed=43)
    print(f"  re-computed val loss: {val:.16f} "
          f"({time.time() - t0:.1f}s)", flush=True)
    print(f"  claimed val loss:     {claimed:.16f}", flush=True)
    print(f"  abs diff: {abs(val - claimed):.3e}", flush=True)
    ok = abs(val - claimed) < 1e-9
    print("  PASS: val loss matches within 1e-9"
          if ok else "  FAIL: val loss mismatch", flush=True)
    return ok


def verify_gpt_js():
    print("\n[GPT demo export] demo/gpt_weights.js / .bak30", flush=True)
    text = load_corpus(os.path.join(ROOT, "data", "tiny_shakespeare.txt"))
    chars = CharTokenizer.from_text(text).chars
    ok = True

    # (a) live file vs the 300-step weights
    js_weights, js_chars, raw = extract_js_weights(
        os.path.join(ROOT, "demo", "gpt_weights.js"))
    saved300 = json.load(open(os.path.join(
        ROOT, "data", "gpt_model_300.json"), encoding="utf-8"))
    n_params = js_weights.pop("num_parameters", None)
    print(f"  demo/gpt_weights.js: num_parameters={n_params} "
          f"(expected 107453)", flush=True)
    if n_params != 107453:
        ok = False
    print(f"  GPT_CHARS matches corpus tokenizer: "
          f"{js_chars == chars} ({len(js_chars)} chars)", flush=True)
    if js_chars != chars:
        ok = False
    print(f"  window wrapper present: "
          f"{'window.GPT_WEIGHTS = GPT_WEIGHTS' in raw and 'window.GPT_CHARS = GPT_CHARS' in raw}",
          flush=True)
    if ("window.GPT_WEIGHTS = GPT_WEIGHTS" not in raw
            or "window.GPT_CHARS = GPT_CHARS" not in raw):
        ok = False
    diff, where = max_abs_diff(js_weights, saved300)
    print(f"  max abs diff vs data/gpt_model_300.json: {diff:.3e} "
          f"(at {where})", flush=True)
    if diff != 0.0:
        ok = False
    print("  live JS weights: PASS (exact match)"
          if diff == 0.0 else "  live JS weights: FAIL", flush=True)

    # (b) backup file vs the old 30-step weights -- local backup only
    # (gitignored, moved outside the repo 21 Dec 2026; absent in a
    # fresh clone, so skip instead of crashing there).
    bak_path = os.path.join(ROOT, "demo", "gpt_weights.js.bak30")
    if not os.path.exists(bak_path):
        print("  demo/gpt_weights.js.bak30: SKIP (local backup not "
              "in repo / fresh clone)", flush=True)
    else:
        bak_weights, bak_chars, bak_raw = extract_js_weights(
            os.path.join(ROOT, "demo", "gpt_weights.js.bak30"))
        saved30 = json.load(open(os.path.join(
            ROOT, "data", "gpt_model.json"), encoding="utf-8"))
        bak_n = bak_weights.pop("num_parameters", None)
        print(f"  demo/gpt_weights.js.bak30: num_parameters={bak_n}, "
              f"GPT_CHARS matches: {bak_chars == chars}", flush=True)
        if bak_n != 107453 or bak_chars != chars:
            ok = False
        diff30, where30 = max_abs_diff(bak_weights, saved30)
        print(f"  max abs diff vs data/gpt_model.json: {diff30:.3e} "
              f"(at {where30})", flush=True)
        print("  NOTE: the .bak30 export rounded floats to 6 decimals, so a "
              f"diff up to 5e-7 is the expected rounding, not a mismatch.",
              flush=True)
        if diff30 > 5e-7:
            ok = False
            print("  backup JS weights: FAIL (diff exceeds 6-decimal rounding)",
                  flush=True)
        else:
            print("  backup JS weights: PASS (within 6-decimal rounding)",
                  flush=True)
    print("  GPT JS checks: PASS" if ok else "  GPT JS checks: FAIL",
          flush=True)
    return ok


SECTIONS = {
    "fashion-mlp": verify_fashion_mlp,
    "fashion-cnn": verify_fashion_cnn,
    "cifar": verify_cifar,
    "gpt": verify_gpt,
    "gpt-js": verify_gpt_js,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=list(SECTIONS),
                    help="run a single section (default: all, in order)")
    args = ap.parse_args()
    print("=" * 64, flush=True)
    print("Independent re-verification of new full-run models "
          "from saved weights", flush=True)
    print("=" * 64, flush=True)
    names = [args.only] if args.only else list(SECTIONS)
    failures = []
    for name in names:
        try:
            if not SECTIONS[name]():
                failures.append(name)
        except Exception as exc:  # noqa: BLE001 - report, don't hide
            print(f"  ERROR in {name}: {exc!r}", flush=True)
            failures.append(name)
    print("\n" + "=" * 64, flush=True)
    print("ALL CHECKS PASSED" if not failures
          else f"FAILED: {', '.join(failures)}", flush=True)
    print("=" * 64, flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
