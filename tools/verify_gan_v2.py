#!/usr/bin/env python3
"""tools/verify_gan_v2.py -- independently re-verify GAN v2 eval metrics
from saved weights (no retraining, no trust in the benchmark JSONs).

Re-scores the discriminator on the SAME 200 held-out MNIST test images
the benchmark runs used (seed 42: shuffle the 60,000 train indices,
take the first train_n, then shuffle the 10,000 test indices and take
the first eval_n) and on 200 freshly generated images, and -- the
check the v1 GAN failed -- runs the project's own CNN digit recognizer
(data/cnn_digit_model.json, full-10k test accuracy 96.87%, canvas
97.02%; on the 200-image held-out subset used here the measured
control score is 94.5%, 189/200, re-measured 2026-12-21) over
generated samples and reports the predicted-class
distribution plus mean confidence. A mode-collapsed generator scores
near 100% on one class with high confidence; real digits spread
across all 10 classes at ~10% each.

CAVEATS (same as tools/verify_gan.py):
  * The benchmark's eval fakes came from the GAN's RNG *after* training.
    ``GANv2.load_weights`` rebuilds the RNG fresh, so this script's
    fakes are a DIFFERENT noise draw. D(fake) / fool rate are therefore
    expected to agree only within sampling variation, not exactly.
    D(real) uses deterministic test images and MUST match exactly.
  * Training losses cannot be re-derived from weights alone.
  * The CNN recognizer was trained on real MNIST digits (canvas
    pipeline); generated images go through the same deterministic
    canvas transform (bbox fit, no jitter) + 2x2 downscale before
    scoring, so the numbers are comparable to its control score on
    real test images through the same pipeline (94.5% on the
    200-image subset, reported when --control is passed).

Requires data/mnist.npz (gitignored, ~11 MB): run
``python3 quickstart.py`` once first, which downloads it, or fetch
https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
into data/. Also requires the weights file (default
data/gan_v2_model.json) and src/gan_v2.py.

Usage:
    python3 tools/verify_gan_v2.py [--weights data/gan_v2_model.json]
        [--results PATH]
        [--train-n 60000] [--eval-n 200] [--seed 42]
        [--cnn-n 200] [--no-cnn] [--control]
    --results has NO default (default: none): without it the claimed
    numbers are NOT compared at all (no D(real) exact-match check);
    pass benchmarks/gan_v2_results.json for the usual claimed-vs-measured
    comparison. Exit code 0 when D(real) matches exactly (if --results
    given) and the fake-side metrics are within tolerance; 1 otherwise.
"""

import argparse
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

from gan_v2 import GANv2  # noqa: E402
import run_gan  # noqa: E402


def held_out_test_images(seed, train_n, eval_n):
    """The exact held-out test images the benchmark eval used."""
    x_train, _y_train, x_test, y_test = run_gan.load_mnist_npz()
    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:eval_n]
    return ([run_gan.scale_to_tanh(x_test[i]) for i in test_idx],
            [x_test[i] for i in test_idx],
            [y_test[i] for i in test_idx])


def evaluate(gan, x_real, n_fake):
    d_real = [gan.discriminate(x) for x in x_real]
    d_real_mean = sum(d_real) / len(d_real)
    real_called_real = sum(1 for p in d_real if p >= 0.5) / len(d_real)
    Z = gan.sample_noise(n_fake)  # flat (n_fake x latent_dim)
    fakes = [gan.generate(Z[i * gan.latent_dim:(i + 1) * gan.latent_dim])
             for i in range(n_fake)]
    d_fake = [gan.discriminate(x) for x in fakes]
    d_fake_mean = sum(d_fake) / len(d_fake)
    fake_called_real = sum(1 for p in d_fake if p >= 0.5) / len(d_fake)
    return {
        "discriminator_mean_p_real_on_real": d_real_mean,
        "discriminator_mean_p_real_on_generated": d_fake_mean,
        "fraction_generated_called_real": fake_called_real,
        "fraction_real_called_real": real_called_real,
    }, fakes


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def diversity(fakes, reals):
    """Mean pairwise cosine similarity among samples (1.0 = identical)."""
    def mean_pairwise(samples):
        n = len(samples)
        total, count = 0.0, 0
        for i in range(n):
            for j in range(i + 1, n):
                total += _cosine(samples[i], samples[j])
                count += 1
        return total / count if count else 0.0

    return mean_pairwise(fakes[:20]), mean_pairwise(reals[:20])


def load_cnn():
    """The shipped CNN digit recognizer (data/cnn_digit_model.json)."""
    from run_cnn import TinyCNN
    with open(os.path.join(REPO_ROOT, "data", "cnn_digit_model.json"), encoding="utf-8") as f:
        m = json.load(f)
    net = TinyCNN()
    net.conv.W = m["layers"]["conv"]["W"]
    net.conv.b = m["layers"]["conv"]["b"]
    net.dense1.W = m["layers"]["dense1"]["W"]
    net.dense1.b = m["layers"]["dense1"]["b"]
    net.dense2.W = m["layers"]["dense2"]["W"]
    net.dense2.b = m["layers"]["dense2"]["b"]
    return net


def cnn_score(net, images_tanh):
    """Score tanh [-1, 1] images with the CNN recognizer.

    Same deterministic pipeline as the demo scores real drawings:
    tanh -> uint8 -> canvas bbox-fit transform (no jitter) ->
    2x2 downscale to 14x14 -> CNN forward. Returns the predicted
    class histogram, the mean top-1 confidence, and the mean
    probability vector (how spread the predictions are).
    """
    from run_cnn import downscale_14x14_3d
    from export_digit_model_aug import _to_uint8, canvas_transform
    rng = random.Random(0)
    hist = {d: 0 for d in range(10)}
    confs = []
    mean_probs = [0.0] * 10
    n = len(images_tanh)
    for img in images_tanh:
        u8 = _to_uint8([(v + 1.0) / 2.0 * 255.0 for v in img])
        x = downscale_14x14_3d(canvas_transform(u8, rng, jitter=False))
        probs = net.forward(x)
        pred = max(range(10), key=lambda i: probs[i])
        hist[pred] += 1
        confs.append(probs[pred])
        for i in range(10):
            mean_probs[i] += probs[i] / n
    return {
        "predicted_class_histogram": hist,
        "mean_top1_confidence": sum(confs) / len(confs),
        "mean_probability_vector": [round(p, 3) for p in mean_probs],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="data/gan_v2_model.json")
    ap.add_argument("--results", default=None)
    ap.add_argument("--train-n", type=int, default=60000)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cnn-n", type=int, default=200)
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--control", action="store_true",
                    help="also score real test images with the CNN "
                         "(control: measured 94.5%% on the "
                         "200-image subset)")
    args = ap.parse_args()

    weights_path = os.path.join(REPO_ROOT, args.weights)
    if not os.path.exists(weights_path):
        print(f"ERROR: weights file not found: {args.weights}\n"
              "GAN v2 weights ship as data/gan_v2_model.json; if this "
              "is a fresh clone without that file, load(\"gan-v2\") "
              "cannot work either -- retrain with "
              "benchmarks/run_gan_v2.py or restore the file.")
        return 1
    mnist_path = os.path.join(REPO_ROOT, "data", "mnist.npz")
    if not os.path.exists(mnist_path):
        print("ERROR: data/mnist.npz not found (gitignored dataset, "
              "~11 MB).\nRun `python3 quickstart.py` once first -- it "
              "downloads data/mnist.npz -- then re-run this tool.")
        return 1
    print("=" * 64)
    print(f"verify_gan_v2: {args.weights}")
    print("=" * 64)
    gan = GANv2.load_weights(weights_path)
    print(f"loaded: {gan.num_parameters():,} params  "
          f"md_mode={gan.md_mode} fm_lambda={gan.fm_lambda}")

    x_real, x_real_u8, y_real = held_out_test_images(
        args.seed, args.train_n, args.eval_n)
    metrics, fakes = evaluate(gan, x_real, args.eval_n)
    fake_sim, real_sim = diversity(fakes, x_real)

    print(f"\nD(real) mean: {metrics['discriminator_mean_p_real_on_real']:.6f}")
    print(f"D(fake) mean: {metrics['discriminator_mean_p_real_on_generated']:.6f}")
    print(f"fool rate:    {metrics['fraction_generated_called_real']:.3f}")
    print(f"real called real: {metrics['fraction_real_called_real']:.3f}")
    print(f"\nmean pairwise cosine similarity (20 samples):")
    print(f"  generated: {fake_sim:.3f}   real: {real_sim:.3f}")
    if fake_sim > 0.9:
        print("  -> generated samples are near-identical: mode collapse")

    ok = True
    if args.results:
        results_path = os.path.join(REPO_ROOT, args.results)
        with open(results_path, encoding="utf-8") as f:
            claimed = json.load(f)
        print(f"\nvs claimed {args.results}:")
        print(f"  D(real) claimed "
              f"{claimed['discriminator_mean_p_real_on_real']:.6f}")
        print(f"  D(fake) claimed "
              f"{claimed['discriminator_mean_p_real_on_generated']:.6f}")
        print(f"  fool rate claimed "
              f"{claimed['fraction_generated_called_real']:.3f}")
        d_real_exact = abs(
            metrics["discriminator_mean_p_real_on_real"]
            - claimed["discriminator_mean_p_real_on_real"]) < 1e-9
        print(f"  D(real) exact match: {'YES' if d_real_exact else 'NO'}")
        ok &= d_real_exact
        if abs(metrics["discriminator_mean_p_real_on_generated"]
               - claimed["discriminator_mean_p_real_on_generated"]) > 0.05:
            print("  D(fake) outside +/-0.05 tolerance -- MISMATCH")
            ok = False
        if abs(metrics["fraction_generated_called_real"]
               - claimed["fraction_generated_called_real"]) > 0.10:
            print("  fool rate outside +/-0.10 tolerance -- MISMATCH")
            ok = False

    if not args.no_cnn:
        print(f"\nCNN digit recognizer on {args.cnn_n} generated images "
              f"(control: real digits score 94.5% on this "
              f"200-image subset through this pipeline):")
        net = load_cnn()
        stats = cnn_score(net, fakes[:args.cnn_n])
        hist = stats["predicted_class_histogram"]
        total = sum(hist.values())
        print("  predicted classes: " +
              ", ".join(f"{d}:{hist[d]}" for d in range(10)))
        top = max(hist.values())
        print(f"  largest single class: {top}/{total} "
              f"({top / total * 100:.1f}%)")
        print(f"  mean top-1 confidence: "
              f"{stats['mean_top1_confidence']:.3f}")
        print(f"  mean probability vector: "
              f"{stats['mean_probability_vector']}")
        if args.control:
            from run_cnn import downscale_14x14_3d
            from export_digit_model_aug import _to_uint8, canvas_transform
            rng = random.Random(0)
            correct = 0
            for img_u8, y in zip(x_real_u8, y_real):
                x = downscale_14x14_3d(
                    canvas_transform(_to_uint8(img_u8), rng, jitter=False))
                if net.predict(x) == y:
                    correct += 1
            print(f"  CONTROL real test images: {correct}/{len(y_real)} "
                  f"= {correct / len(y_real) * 100:.1f}% correct")

    print("\nVERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
