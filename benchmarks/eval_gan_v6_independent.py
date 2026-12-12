#!/usr/bin/env python3
"""
eval_gan_v6_independent.py -- independent-classifier check of GAN v6 FULL.

LOCAL ONLY. Reads existing weights/results, writes ONE new file:
benchmarks/gan_v6_independent_eval.json. No push, no upload, no demo
change, no existing file modified (md5s of the model files are checked
before/after inside the run).

Why: the headline 99.0% (198/200) conditional accuracy of the v6 full
run was measured with the SAME frozen critic (data/cnn_digit_model.json)
whose 64-dim hidden features the feature-matching loss optimised --
partly "teaching to the test". This script re-scores generated samples
with two classifiers that played NO role in GAN training:

  * data/mnist_model.json -- MNIST MLP 196->64->10, 96.31% full test
  * data/cnn_model.json   -- MNIST TinyCNN (same architecture as the
    critic, different weights/training: plain MNIST, no augmentation),
    98.17% full test

The critic itself is also run on the same samples as a sanity anchor.

Input format (verified from benchmarks/run_mnist.py, run_cnn.py and
src/gan_v5.py -- NOT assumed): all three classifiers take a flat
14x14 = 196 vector in [0, 1], made by 2x2 block-average downscaling
the 28x28 image. Generated tanh images in [-1, 1] are mapped with
(v + 1) / 2 first, exactly as conditional_eval() in run_gan_v6.py
does. Real MNIST pixels are divided by 255, then downscaled the
same way.

Sample sets:
  A) EXACT replay of the original 200-sample conditional eval.
     data/gan_v6_full_checkpoint.json stores the generator RNG state
     at the end of epoch 10 (saved by the per-epoch callback before
     evaluation). Restoring it and replaying the driver's eval order
     -- 200 unconditional fakes (sample_noise + random target), then
     conditional_eval: digits 0..9 in order, 20 samples each,
     z ~ N(0, 1) from gan.sample_noise -- reproduces the original
     200 images. The critic anchor should therefore return exactly
     198/200 with per-digit 5:0.95, 9:0.95, rest 1.00; the script
     records whether it does.
  B) Fresh larger set: 100 per digit = 1000 samples, digits 0..9 in
     order, z ~ N(0, 1) from random.Random(20261213).

Classifier validation: each classifier is first run on the first
1000 real MNIST test images (stored order) and compared with its
reported full-test accuracy.

Stdlib only. Usage: python3 benchmarks/eval_gan_v6_independent.py
"""

import hashlib
import json
import math
import os
import random
import sys
import time

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BENCH_DIR)
sys.path.insert(0, BENCH_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import run_mnist  # noqa: E402  (MNIST npz loading + real-image downscale)
from gan_v5 import FrozenDigitCritic, downscale_28_to_14  # noqa: E402
from gan_v6 import GANv6  # noqa: E402

GAN_WEIGHTS = os.path.join(REPO_ROOT, "data", "gan_v6_full_model.json")
GAN_CHECKPOINT = os.path.join(REPO_ROOT, "data",
                              "gan_v6_full_checkpoint.json")
CRITIC_PATH = os.path.join(REPO_ROOT, "data", "cnn_digit_model.json")
MLP_PATH = os.path.join(REPO_ROOT, "data", "mnist_model.json")
CNN_PATH = os.path.join(REPO_ROOT, "data", "cnn_model.json")
OUT_JSON = os.path.join(BENCH_DIR, "gan_v6_independent_eval.json")

FRESH_SEED = 20261213
FRESH_PER_DIGIT = 100
VALIDATION_N = 1000


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def softmax(z):
    m = max(z)
    exps = [math.exp(v - m) for v in z]
    s = sum(exps)
    return [e / s for e in exps]


class MLPClassifier:
    """data/mnist_model.json: 196 -> 64 (ReLU) -> 10 (softmax).
    layers[i].W is [out][in] (src/neuralnet.py Dense convention)."""

    def __init__(self, path):
        with open(path) as f:
            m = json.load(f)
        assert m["architecture"] == [196, 64, 10], m["architecture"]
        self.layers = m["layers"]
        self.reported_test_accuracy = m["test_accuracy"]
        self.preprocessing = m["preprocessing"]

    def forward_probs(self, x14):
        h = x14
        for li, layer in enumerate(self.layers):
            out = []
            for row, b in zip(layer["W"], layer["b"]):
                s = b
                for w, v in zip(row, h):
                    s += w * v
                out.append(s)
            if li == 0:  # hidden ReLU
                out = [v if v > 0.0 else 0.0 for v in out]
            h = out
        return softmax(h)


def wilson_ci(correct, total, z=1.96):
    if total == 0:
        return [0.0, 0.0]
    p = correct / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total
                         + z * z / (4 * total * total)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def score(targets, probs_list):
    """Conditional-accuracy stats for one classifier on one sample set."""
    total = len(targets)
    correct = 0
    per_digit_correct = [0] * 10
    per_digit_total = [0] * 10
    histogram = [0] * 10
    conf_sum = 0.0
    target_prob_sum = 0.0
    confusions = {}
    preds = []
    for target, probs in zip(targets, probs_list):
        pred = max(range(10), key=lambda i: probs[i])
        preds.append(pred)
        histogram[pred] += 1
        per_digit_total[target] += 1
        conf_sum += probs[pred]
        target_prob_sum += probs[target]
        if pred == target:
            correct += 1
            per_digit_correct[target] += 1
        else:
            key = "%d->%d" % (target, pred)
            confusions[key] = confusions.get(key, 0) + 1
    assert sum(per_digit_correct) == correct
    assert sum(histogram) == total
    top_confusions = sorted(confusions.items(),
                            key=lambda kv: (-kv[1], kv[0]))[:10]
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "wilson_95ci": wilson_ci(correct, total),
        "per_digit_correct": per_digit_correct,
        "per_digit_total": per_digit_total,
        "per_digit_accuracy": [
            per_digit_correct[d] / per_digit_total[d]
            if per_digit_total[d] else None for d in range(10)],
        "mean_top1_confidence": conf_sum / total,
        "mean_target_class_probability": target_prob_sum / total,
        "predicted_class_histogram": histogram,
        "top_confusions": [{"target_to_predicted": k, "count": v}
                           for k, v in top_confusions],
        "_preds": preds,
    }


def main():
    t_start = time.time()
    protected = [GAN_WEIGHTS, GAN_CHECKPOINT, CRITIC_PATH,
                 MLP_PATH, CNN_PATH]
    md5_before = {os.path.relpath(p, REPO_ROOT): md5_of(p)
                  for p in protected}

    # -- classifiers ------------------------------------------------------
    # FrozenDigitCritic is just a loader+forward for the TinyCNN JSON
    # format; cnn_model.json has the identical format/architecture.
    critic = FrozenDigitCritic(CRITIC_PATH)
    cnn = FrozenDigitCritic(CNN_PATH)
    mlp = MLPClassifier(MLP_PATH)
    classifiers = {
        "critic_cnn_digit": critic,
        "independent_cnn": cnn,
        "independent_mlp": mlp,
    }

    # -- validation on real MNIST test images -----------------------------
    print("validating classifiers on first %d real MNIST test images..."
          % VALIDATION_N)
    _, _, x_test, y_test = run_mnist.load_mnist_npz()
    val_x14 = [run_mnist.downscale_14x14(x_test[i])
               for i in range(VALIDATION_N)]
    val_y = y_test[:VALIDATION_N]
    validation = {}
    for name, clf in classifiers.items():
        probs = [clf.forward_probs(x) for x in val_x14]
        s = score(val_y, probs)
        s.pop("_preds")
        validation[name] = s
        print("  %-18s %d/%d = %.4f" % (name, s["correct"], s["total"],
                                        s["accuracy"]))

    # -- generator ---------------------------------------------------------
    gan = GANv6.load_weights(GAN_WEIGHTS)

    # Checkpoint weights must equal the shipped full-run weights, and
    # its rng_state is the pre-eval state used for the exact replay.
    with open(GAN_CHECKPOINT) as f:
        ckpt = json.load(f)
    with open(GAN_WEIGHTS) as f:
        weights_file = json.load(f)
    ckpt_weights_match = (
        ckpt["weights"]["generator"] == weights_file["generator"]
        and ckpt["weights"]["discriminator"]
        == weights_file["discriminator"])
    print("checkpoint weights == gan_v6_full_model.json weights:",
          ckpt_weights_match)

    # Set A: exact replay of the original conditional eval.
    print("set A: exact replay of original 200 conditional samples...")
    rng_state = ckpt["rng_state"]
    gan.rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    # Driver eval order (run_gan_v6.py): 200 unconditional fakes first
    # (each consumes 100 gaussians + one randrange target draw), then
    # conditional_eval(gan, per_digit=20), digits 0..9 in order.
    for _ in range(200):
        gan.generate(gan.sample_noise(1)[0])
    targets_a, images_a = [], []
    for d in range(10):
        for _ in range(20):
            images_a.append(gan.generate(gan.sample_noise(1)[0],
                                         target=d))
            targets_a.append(d)

    # Set B: fresh 100/digit, fixed seed, digit order 0..9.
    print("set B: fresh %d/digit, seed %d..."
          % (FRESH_PER_DIGIT, FRESH_SEED))
    fresh_rng = random.Random(FRESH_SEED)
    targets_b, images_b = [], []
    for d in range(10):
        for _ in range(FRESH_PER_DIGIT):
            z = [fresh_rng.gauss(0.0, 1.0) for _ in range(gan.latent_dim)]
            images_b.append(gan.generate(z, target=d))
            targets_b.append(d)

    def to_x14(images):
        return [downscale_28_to_14([(v + 1.0) / 2.0 for v in img])
                for img in images]

    sets = {
        "A_exact_replay_200": (targets_a, to_x14(images_a)),
        "B_fresh_1000": (targets_b, to_x14(images_b)),
    }

    results = {}
    for set_name, (targets, xs) in sets.items():
        per_clf = {}
        preds_by_clf = {}
        for name, clf in classifiers.items():
            probs = [clf.forward_probs(x) for x in xs]
            s = score(targets, probs)
            preds_by_clf[name] = s.pop("_preds")
            per_clf[name] = s
            print("  %s %-18s %d/%d = %.4f  conf=%.3f"
                  % (set_name, name, s["correct"], s["total"],
                     s["accuracy"], s["mean_top1_confidence"]))
        agreement = {}
        names = list(classifiers)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = preds_by_clf[names[i]], preds_by_clf[names[j]]
                agree = sum(1 for x, y in zip(a, b) if x == y)
                agreement["%s vs %s" % (names[i], names[j])] = {
                    "agree": agree, "total": len(targets),
                    "rate": agree / len(targets)}
        results[set_name] = {"classifiers": per_clf,
                             "pairwise_prediction_agreement": agreement}

    md5_after = {os.path.relpath(p, REPO_ROOT): md5_of(p)
                 for p in protected}
    assert md5_before == md5_after, "a protected file changed!"

    critic_a = results["A_exact_replay_200"]["classifiers"][
        "critic_cnn_digit"]
    exact_replay_confirmed = (
        critic_a["correct"] == 198 and critic_a["total"] == 200
        and critic_a["per_digit_correct"]
        == [20, 20, 20, 20, 20, 19, 20, 20, 20, 19])

    out = {
        "experiment": "GAN v6 full run -- independent-classifier "
                      "evaluation (local only)",
        "date": "2026-12-12",
        "generator_weights": "data/gan_v6_full_model.json",
        "generator_weights_md5": md5_before[
            "data/gan_v6_full_model.json"],
        "checkpoint_used_for_rng_replay":
            "data/gan_v6_full_checkpoint.json",
        "checkpoint_weights_match_model_file": ckpt_weights_match,
        "headline_being_checked": {
            "claim": "conditional accuracy 198/200 = 99.0%",
            "measured_with": "data/cnn_digit_model.json (frozen critic; "
                             "its 64-dim hidden features are what the "
                             "feature-matching loss optimised)",
            "source": "benchmarks/gan_v6_full_results.json / "
                      "gan_v6_full_summary.md",
        },
        "classifiers": {
            "critic_cnn_digit": {
                "file": "data/cnn_digit_model.json",
                "role_in_gan_training": "YES -- frozen feature-matching "
                                        "critic (NOT independent)",
                "architecture": "14x14x1 -> Conv2D(8,3x3,ReLU) -> "
                                "MaxPool2D(2x2) -> Dense(64,ReLU) -> "
                                "Dense(10,softmax), 19,226 params",
                "reported_accuracy": "0.9687 raw on full 10,000 MNIST "
                                     "test (canvas/augmented training)",
                "md5": md5_before["data/cnn_digit_model.json"],
            },
            "independent_cnn": {
                "file": "data/cnn_model.json",
                "role_in_gan_training": "none",
                "architecture": "same TinyCNN architecture as critic, "
                                "different weights (plain MNIST "
                                "training, benchmarks/run_cnn.py)",
                "reported_accuracy": "0.9817 on full 10,000 MNIST test",
                "md5": md5_before["data/cnn_model.json"],
                "weights_identical_to_critic": False,
            },
            "independent_mlp": {
                "file": "data/mnist_model.json",
                "role_in_gan_training": "none",
                "architecture": "MLP 196 -> 64 (ReLU) -> 10 (softmax)",
                "reported_accuracy": "0.9631 on full 10,000 MNIST test",
                "md5": md5_before["data/mnist_model.json"],
            },
        },
        "input_format_all_classifiers":
            "flat 14x14=196 in [0,1]: generated 28x28 tanh -> "
            "(v+1)/2 -> 2x2 block-average downscale (identical to "
            "conditional_eval in run_gan_v6.py and to the "
            "preprocessing in run_cnn.py / run_mnist.py); real MNIST "
            "pixels /255 then same downscale",
        "classifier_validation_real_mnist": {
            "protocol": "first %d MNIST test images, stored order, "
                        "data/mnist.npz" % VALIDATION_N,
            "results": validation,
        },
        "sample_sets": {
            "A_exact_replay_200": {
                "protocol": "rng_state restored from "
                            "gan_v6_full_checkpoint.json (end of "
                            "epoch 10, pre-eval); replayed driver "
                            "order: 200 unconditional fakes, then "
                            "digits 0..9 x 20 conditional samples, "
                            "z ~ N(0,1) via gan.sample_noise",
                "exact_replay_confirmed_by_critic_anchor":
                    exact_replay_confirmed,
            },
            "B_fresh_1000": {
                "protocol": "digits 0..9 in order, %d per digit, "
                            "z ~ N(0,1) from random.Random(%d)"
                            % (FRESH_PER_DIGIT, FRESH_SEED),
                "seed": FRESH_SEED,
            },
        },
        "results": results,
        "protected_files_md5_before": md5_before,
        "protected_files_md5_after": md5_after,
        "protected_files_unchanged": md5_before == md5_after,
        "runtime_seconds": round(time.time() - t_start, 1),
        "script": "benchmarks/eval_gan_v6_independent.py",
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (%.1fs)" % (OUT_JSON, time.time() - t_start))
    print("exact replay confirmed:", exact_replay_confirmed)


if __name__ == "__main__":
    main()
