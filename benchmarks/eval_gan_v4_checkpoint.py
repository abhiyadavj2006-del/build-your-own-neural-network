#!/usr/bin/env python3
"""eval_gan_v4_checkpoint.py -- mid-run eval of the GAN v4 full run.

Loads data/gan_v4_checkpoint.json (read-only -- never writes to the
checkpoint), generates 200 fakes, and scores them exactly like the
final eval in benchmarks/run_gan_v4.py:
  - D mean P(real) on real vs fake, fraction fake called real
  - mean pairwise cosine (fake vs real) -- diversity check
  - independent CNN recognizer histogram + mean top-1 confidence
  - ASCII samples for visual inspection

Writes ONLY new files:
  benchmarks/gan_v4_midrun_ep<N>.json   (numbers)
  examples/gan_v4_midrun_ep<N>.txt      (ASCII samples)

Usage:
    python3 benchmarks/eval_gan_v4_checkpoint.py [--epochs N]
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

import run_gan  # noqa: E402
from run_gan_v4 import _mean_pairwise, load_checkpoint  # noqa: E402
import verify_gan_v2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None,
                    help="expected epochs_done; warn (do not fail) if "
                         "the checkpoint differs")
    ap.add_argument("--checkpoint", default=None,
                    help="checkpoint to evaluate "
                         "(default: data/gan_v4_checkpoint.json)")
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--n-samples", type=int, default=8)
    args = ap.parse_args()

    ckpt = args.checkpoint or os.path.join(
        REPO_ROOT, "data", "gan_v4_checkpoint.json")
    gan, epochs_done, train_seconds = load_checkpoint(ckpt)
    print(f"checkpoint: {epochs_done} epochs done, "
          f"{train_seconds:.0f}s trained, D {gan.d_losses} "
          f"G {gan.g_losses}")
    if args.epochs is not None and args.epochs != epochs_done:
        print(f"WARNING: expected {args.epochs} epochs, checkpoint has "
              f"{epochs_done} -- evaluating the checkpoint as-is")

    # -- held-out real images, SAME selection as run_gan_v4.py ------------
    _, _, x_test, _ = run_gan.load_mnist_npz()
    rng = random.Random(42)
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:200]
    reals = [run_gan.scale_to_tanh(x_test[i]) for i in test_idx]

    eval_rng = random.Random(42 + 777)
    fakes = [gan.generate(gan.sample_noise(1)[0])
             for _ in range(args.eval_n)]
    p_real = [gan.discriminate(x) for x in reals]
    p_fake = [gan.discriminate(x) for x in fakes]
    frac_fake_real = sum(1 for p in p_fake if p > 0.5) / len(p_fake)
    frac_real_real = sum(1 for p in p_real if p > 0.5) / len(p_real)

    cos_fake = _mean_pairwise(fakes[:20])
    cos_real = _mean_pairwise(reals[:20])

    net = verify_gan_v2.load_cnn()
    cnn_stats = verify_gan_v2.cnn_score(net, fakes)

    results = {
        "model": "DCGAN v4 (mid-run checkpoint eval)",
        "epochs_done": epochs_done,
        "train_seconds": round(train_seconds, 1),
        "d_losses": gan.d_losses,
        "g_losses": gan.g_losses,
        "d_mean_p_real_on_real": round(sum(p_real) / len(p_real), 4),
        "d_mean_p_real_on_fake": round(sum(p_fake) / len(p_fake), 4),
        "fraction_fake_called_real": round(frac_fake_real, 4),
        "fraction_real_called_real": round(frac_real_real, 4),
        "mean_pairwise_cosine_fake": round(cos_fake, 4),
        "mean_pairwise_cosine_real": round(cos_real, 4),
        "cnn_recognizer": cnn_stats,
        "eval_n": args.eval_n,
    }
    out_json = os.path.join(
        HERE, f"gan_v4_midrun_ep{epochs_done}.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"results written: {out_json}")
    for k in ("d_mean_p_real_on_real", "d_mean_p_real_on_fake",
              "fraction_fake_called_real", "mean_pairwise_cosine_fake",
              "mean_pairwise_cosine_real"):
        print(f"  {k}: {results[k]}")
    print(f"  CNN recognizer: hist={cnn_stats['predicted_class_histogram']} "
          f"mean top-1 conf={cnn_stats['mean_top1_confidence']:.3f}")

    sample_imgs = [gan.generate(gan.sample_noise(1)[0])
                   for _ in range(args.n_samples)]
    out_txt = os.path.join(
        REPO_ROOT, "examples", f"gan_v4_midrun_ep{epochs_done}.txt")
    with open(out_txt, "w") as f:
        f.write("DCGAN v4 MID-RUN samples (tanh [-1, 1], ASCII art)\n")
        f.write(f"epochs_done={epochs_done} "
                f"D loss {gan.d_losses[-1]:.4f} "
                f"G loss {gan.g_losses[-1]:.4f}\n\n")
        for k, img in enumerate(sample_imgs):
            f.write(f"--- sample {k + 1} ---\n")
            f.write(run_gan.render_ascii(img) + "\n\n")
        f.write("--- real MNIST sample (for comparison) ---\n")
        f.write(run_gan.render_ascii(reals[0]) + "\n")
    print(f"samples written: {out_txt}")


if __name__ == "__main__":
    main()
