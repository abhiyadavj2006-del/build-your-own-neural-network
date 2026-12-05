"""tools/verify_gan_v3.py -- independently re-verify the conditional
GAN v3 eval metrics from saved weights (no retraining, no trust in
the benchmark JSONs).

The check v1/v2 never had: CONDITIONING. For each requested digit
0..9 the generator is asked for 20 samples of that digit, and the
project's own CNN digit recognizer (data/cnn_digit_model.json,
full-10k test accuracy 96.87%, canvas 97.02%) scores them. A
conditional GAN that works scores far above the 10% chance rate on
most classes; a GAN that ignores its label scores ~10% everywhere
(or collapses onto one predicted class whatever the request was).

Also re-scores the discriminator on the SAME 200 held-out MNIST
test images the benchmark runs used (seed 42) and on 200 freshly
generated images (balanced labels), plus mean pairwise cosine
similarity (generated vs real 0.720).

CAVEATS (same as tools/verify_gan_v2.py):
  * The benchmark's eval fakes came from the GAN's RNG *after*
    training. ``GANv3.load_weights`` rebuilds the RNG fresh, so this
    script's fakes are a DIFFERENT noise draw. D(fake) / fool rate
    are therefore expected to agree only within sampling variation,
    not exactly. D(real) uses deterministic test images and MUST
    match exactly.
  * Training losses cannot be re-derived from weights alone.
  * The CNN recognizer was trained on real MNIST digits (canvas
    pipeline); generated images go through the same deterministic
    canvas transform (bbox fit, no jitter) + 2x2 downscale before
    scoring, so the numbers are comparable to its 97% control score
    on real test images through the same pipeline (reported when
    --control is passed).

Usage:
    python3 tools/verify_gan_v3.py [--weights data/gan_v3_model.json]
        [--results benchmarks/gan_v3_results.json]
        [--train-n 60000] [--eval-n 200] [--seed 42]
        [--per-class 20] [--no-cnn] [--control]
    Exit code 0 when D(real) matches exactly (if --results given) and
    the fake-side metrics are within tolerance; 1 otherwise.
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

from gan_v3 import GANv3  # noqa: E402
import run_gan  # noqa: E402
import verify_gan_v2  # noqa: E402  (held-out set, CNN loader, diversity)


def evaluate(gan, x_real, y_real, n_fake):
    """D(real, true label) vs D(fake, sampled label), balanced fakes."""
    d_real = [gan.discriminate(x, y) for x, y in zip(x_real, y_real)]
    d_real_mean = sum(d_real) / len(d_real)
    real_called_real = sum(1 for p in d_real if p >= 0.5) / len(d_real)
    labels = gan.sample_labels(n_fake)
    Z = gan.sample_noise(n_fake)
    fakes = [gan.generate(Z[i * gan.latent_dim:(i + 1) * gan.latent_dim],
                          labels[i])
             for i in range(n_fake)]
    d_fake = [gan.discriminate(x, y)
              for x, y in zip(fakes, labels)]
    d_fake_mean = sum(d_fake) / len(d_fake)
    fake_called_real = sum(1 for p in d_fake if p >= 0.5) / len(d_fake)
    return {
        "discriminator_mean_p_real_on_real": d_real_mean,
        "discriminator_mean_p_real_on_generated": d_fake_mean,
        "fraction_generated_called_real": fake_called_real,
        "fraction_real_called_real": real_called_real,
    }, fakes, labels


def cnn_score_conditional(net, gan, per_class=20):
    """Per requested digit: generate per_class samples conditioned on
    it, CNN-score them. Returns per-class accuracy (fraction the CNN
    reads back as the requested digit), mean confidence, the
    predicted-class histogram per requested digit, and the overall
    conditional accuracy (mean over classes).

    Chance rate is 10%; a working conditional GAN scores far above
    it on most classes. Also reports the single most-predicted class
    across ALL samples: if the generator ignores its label and
    collapses, one class dominates regardless of the request.
    """
    per_class_stats = {}
    overall_hist = {d: 0 for d in range(10)}
    correct_total = 0
    conf_total = 0.0
    n_total = 0
    for c in range(10):
        Z = gan.sample_noise(per_class)
        imgs = [gan.generate(Z[i * gan.latent_dim:(i + 1) * gan.latent_dim], c)
                for i in range(per_class)]
        stats = verify_gan_v2.cnn_score(net, imgs)
        hist = stats["predicted_class_histogram"]
        correct = hist[c]
        per_class_stats[c] = {
            "requested": c,
            "n": per_class,
            "correct": correct,
            "accuracy": correct / per_class,
            "mean_top1_confidence":
                stats["mean_top1_confidence"],
            "predicted_class_histogram": hist,
        }
        for d in range(10):
            overall_hist[d] += hist[d]
        correct_total += correct
        conf_total += stats["mean_top1_confidence"] * per_class
        n_total += per_class
    top = max(overall_hist.values())
    return {
        "per_class": per_class_stats,
        "overall_conditional_accuracy": correct_total / n_total,
        "mean_top1_confidence": conf_total / n_total,
        "overall_predicted_histogram": overall_hist,
        "largest_predicted_class_count": top,
        "largest_predicted_class_share": top / n_total,
        "n_total": n_total,
        "per_class_n": per_class,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="data/gan_v3_model.json")
    ap.add_argument("--results", default=None)
    ap.add_argument("--train-n", type=int, default=60000)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--control", action="store_true",
                    help="also score real test images with the CNN "
                         "(control: expect ~97% accuracy)")
    args = ap.parse_args()

    weights_path = os.path.join(REPO_ROOT, args.weights)
    print("=" * 64)
    print(f"verify_gan_v3: {args.weights}")
    print("=" * 64)
    gan = GANv3.load_weights(weights_path)
    print(f"loaded: {gan.num_parameters():,} params  "
          f"md_mode={gan.md_mode} num_classes={gan.num_classes}")

    x_real, x_real_u8, y_real = verify_gan_v2.held_out_test_images(
        args.seed, args.train_n, args.eval_n)
    metrics, fakes, fake_labels = evaluate(gan, x_real, y_real, args.eval_n)
    fake_sim, real_sim = verify_gan_v2.diversity(fakes, x_real)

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
        with open(results_path) as f:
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
        claimed_cnn = claimed.get("cnn_conditional") or {}
        if claimed_cnn:
            print(f"  conditional accuracy claimed "
                  f"{claimed_cnn.get('overall_conditional_accuracy')}")

    if not args.no_cnn:
        print(f"\nCNN digit recognizer, per requested digit "
              f"({args.per_class} samples each, chance = 10%):")
        net = verify_gan_v2.load_cnn()
        stats = cnn_score_conditional(net, gan, args.per_class)
        for c in range(10):
            s = stats["per_class"][c]
            hist = s["predicted_class_histogram"]
            top_pred = max(hist, key=lambda d: hist[d])
            print(f"  digit {c}: {s['correct']}/{s['n']} read as {c} "
                  f"({s['accuracy'] * 100:.0f}%, "
                  f"conf {s['mean_top1_confidence']:.2f}, "
                  f"top prediction {top_pred}:{hist[top_pred]})")
        print(f"  OVERALL conditional accuracy: "
              f"{stats['overall_conditional_accuracy'] * 100:.1f}%")
        print(f"  mean top-1 confidence: "
              f"{stats['mean_top1_confidence']:.3f}")
        print(f"  overall predicted histogram: " +
              ", ".join(f"{d}:{stats['overall_predicted_histogram'][d]}"
                        for d in range(10)))
        print(f"  largest predicted class share: "
              f"{stats['largest_predicted_class_share'] * 100:.0f}% "
              f"(~10% = label respected, ~100% = label ignored)")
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
