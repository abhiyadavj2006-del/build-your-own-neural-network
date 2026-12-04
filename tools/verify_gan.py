"""tools/verify_gan.py -- independently re-verify GAN eval metrics from
saved weights (no retraining, no trust in the benchmark JSONs).

Re-scores the discriminator on the SAME 200 held-out MNIST test images
the benchmark runs used (seed 42: shuffle the 60,000 train indices,
take the first train_n, then shuffle the 10,000 test indices and take
the first eval_n -- the test shuffle depends on the RNG state after
the train shuffle, so both shuffles are replayed in order) and on 200
freshly generated images.

CAVEATS (read before trusting the fake-side numbers):
  * The benchmark's eval fakes came from the GAN's RNG *after* 12
    epochs of training. ``GAN.load_weights`` rebuilds the RNG fresh
    (``random.Random(seed + 1000)``), so this script's 200 fakes are a
    DIFFERENT draw of noise vectors. D(fake) / fool rate are therefore
    expected to agree only within sampling variation, not exactly.
    D(real) uses deterministic test images and MUST match exactly.
  * Training losses (final D/G loss, per-epoch curves) CANNOT be
    re-derived from weights alone -- only the eval metrics can.
  * A tiny diversity check (mean pairwise cosine similarity across
    generated samples vs across real images) is included as an
    independent mode-collapse signal.

Usage:
    python3 tools/verify_gan.py [--weights data/gan_model.json]
                                [--results benchmarks/gan_final.json]
                                [--train-n 2000] [--eval-n 200]
                                [--seed 42]
    Exit code 0 when D(real) matches exactly and the fake-side metrics
    are within tolerance (D(fake) +/-0.05, fool rate +/-0.10); 1 otherwise.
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

from gan import GAN  # noqa: E402
import run_gan  # noqa: E402


def held_out_test_images(seed, train_n, eval_n):
    """The exact 200 held-out test images the benchmark eval used."""
    x_train, _y_train, x_test, _y_test = run_gan.load_mnist_npz()
    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:eval_n]
    return [run_gan.scale_to_tanh(x_test[i]) for i in test_idx]


def evaluate(gan, x_real, n_fake):
    d_real = [gan.discriminate(x) for x in x_real]
    d_real_mean = sum(d_real) / len(d_real)
    real_called_real = sum(1 for p in d_real if p >= 0.5) / len(d_real)
    fakes = [gan.generate(z) for z in gan.sample_noise(n_fake)]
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
    """Mean pairwise cosine similarity among samples (1.0 = identical).

    Mode-collapsed generators produce near-identical outputs, so their
    mean pairwise similarity is far above that of real images.
    """
    def mean_pairwise(samples):
        n = len(samples)
        total, count = 0.0, 0
        for i in range(n):
            for j in range(i + 1, n):
                total += _cosine(samples[i], samples[j])
                count += 1
        return total / count if count else 0.0

    return mean_pairwise(fakes[:20]), mean_pairwise(reals[:20])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", default="data/gan_model.json")
    ap.add_argument("--results", default="benchmarks/gan_final.json")
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    weights_path = os.path.join(REPO_ROOT, args.weights)
    results_path = os.path.join(REPO_ROOT, args.results)
    with open(results_path) as f:
        claimed = json.load(f)

    print("=" * 64)
    print(f"verify_gan: {args.weights} vs {args.results}")
    print("=" * 64)
    gan = GAN.load_weights(weights_path)
    print(f"loaded: {gan.num_parameters():,} params "
          f"(claimed total {claimed.get('total_parameters'):,})")
    assert gan.num_parameters() == claimed.get("total_parameters"), \
        "parameter count mismatch"

    x_real = held_out_test_images(args.seed, args.train_n, args.eval_n)
    metrics, fakes = evaluate(gan, x_real, args.eval_n)
    fake_sim, real_sim = diversity(fakes, x_real)

    print(f"\nD(real) mean: {metrics['discriminator_mean_p_real_on_real']:.6f} "
          f"(claimed {claimed['discriminator_mean_p_real_on_real']:.6f})")
    print(f"D(fake) mean: {metrics['discriminator_mean_p_real_on_generated']:.6f} "
          f"(claimed {claimed['discriminator_mean_p_real_on_generated']:.6f})")
    print(f"fool rate:    {metrics['fraction_generated_called_real']:.3f} "
          f"(claimed {claimed['fraction_generated_called_real']:.3f})")
    print(f"real called real: {metrics['fraction_real_called_real']:.3f} "
          f"(claimed {claimed['fraction_real_called_real']:.3f})")
    print(f"\nmean pairwise cosine similarity (20 samples):")
    print(f"  generated: {fake_sim:.3f}   real: {real_sim:.3f}")
    if fake_sim > 0.9:
        print("  -> generated samples are near-identical: mode collapse")

    ok = True
    d_real_exact = abs(metrics["discriminator_mean_p_real_on_real"]
                       - claimed["discriminator_mean_p_real_on_real"]) < 1e-9
    print(f"\nD(real) exact match: {'YES' if d_real_exact else 'NO -- MISMATCH'}")
    ok &= d_real_exact
    if abs(metrics["discriminator_mean_p_real_on_generated"]
           - claimed["discriminator_mean_p_real_on_generated"]) > 0.05:
        print("D(fake) outside +/-0.05 tolerance -- MISMATCH")
        ok = False
    if abs(metrics["fraction_generated_called_real"]
           - claimed["fraction_generated_called_real"]) > 0.10:
        print("fool rate outside +/-0.10 tolerance -- MISMATCH")
        ok = False
    if abs(metrics["fraction_real_called_real"]
           - claimed["fraction_real_called_real"]) > 1e-9:
        print("real-called-real mismatch -- MISMATCH")
        ok = False

    print("\nNOTE: training losses (final D/G loss, per-epoch curves) cannot "
          "be re-derived from weights alone; only the eval metrics above "
          "were independently re-scored. Fake-side metrics use a fresh "
          "noise draw (the saved weights carry no RNG state), so they are "
          "expected to agree within sampling variation, not exactly.")
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
