#!/usr/bin/env python3
"""
run_gan_v2.py -- batched GAN v2 benchmark, restart-proof edition.

Same pipeline shape as benchmarks/run_gan_resumable.py (same MNIST
loading, same held-out eval selection, same results-JSON / ASCII
samples / weights formats), but training the batched GAN v2 from
src/gan_v2.py: minibatch discrimination / minibatch stddev, feature
matching, and the C-accelerated batched matmul that makes a full
60,000-image run feasible at all.

Training proceeds ONE EPOCH AT A TIME and after every epoch a full
checkpoint is written (weights + Adam moments + rng state + losses +
train time). A runtime restart therefore loses at most the epoch in
progress; relaunch with the same arguments to resume. The resumed
trajectory is bit-identical to an uninterrupted run (same guarantee
as run_gan_resumable.py -- weights, Adam state AND rng state are all
restored; see tests/test_gan_v2.py).

OUTPUTS -- v2 files only, never the shipped v1 files. The driver
refuses to write to any protected v1 path (see PROTECTED_PATHS):
    --out-json      benchmarks/gan_v2_results.json
    --out-samples   examples/gan_v2_samples.txt
    --save-weights  data/gan_v2_model.json
    --checkpoint    data/gan_v2_checkpoint.json
    --log           benchmarks/gan_v2.log  (one line per epoch)

Usage (full run -- winner config from the small experiments):
    python3 benchmarks/run_gan_v2.py --train-n 60000 --epochs 12 \\
        --batch-size 256 --g-steps 3 --label-smoothing 0.1 \\
        --lr-g 3e-4 --lr-d 1e-4 --md-mode stddev --fm-lambda 1.0 \\
        --cnn-eval
Relaunch with the same arguments after a restart to resume.
"""

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "tools"))
import run_gan  # noqa: E402  (reuses MNIST loading, scaling, rendering)
from gan_v2 import GANv2, matmul_backend  # noqa: E402
import verify_gan_v2  # noqa: E402  (independent eval + CNN scoring)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")

CHECKPOINT_FORMAT = "gan-v2-checkpoint-v1"

# Shipped v1 files this driver must NEVER overwrite (the save guards
# exist because a --quick run once overwrote full-run files).
PROTECTED_PATHS = {
    "data/gan_model.json",
    "data/gan_final_checkpoint.json",
    "data/gan_A_weights.json",
    "data/gan_B_weights.json",
    "data/gan_baseline_weights.json",
    "benchmarks/gan_results.json",
    "benchmarks/gan_final.json",
    "examples/gan_samples.txt",
    "examples/gan_samples_final.txt",
    "examples/gan_samples_A.txt",
    "examples/gan_samples_B.txt",
    "examples/gan_samples_baseline.txt",
}


def _guard(path, what):
    """Refuse to write to a protected v1 file."""
    ap = os.path.abspath(path)
    rel = os.path.relpath(ap, REPO_ROOT)
    if rel in PROTECTED_PATHS:
        raise SystemExit(
            f"run_gan_v2: refusing to write {what} to protected v1 file "
            f"{rel} -- v2 outputs go to gan_v2_* files only")


# ---------------------------------------------------------------------------
# Checkpointing: full training state, so a resume is bit-identical
# ---------------------------------------------------------------------------

def _weights_dict(gan):
    """The G+D weights (+ minibatch T), same layout as save_weights()."""
    def layer_dict(layer, in_size, out_size):
        return {
            "W": [layer.W[i * in_size:(i + 1) * in_size]
                  for i in range(out_size)],
            "b": list(layer.b),
        }
    d = {
        "generator": {
            "fc1": layer_dict(gan.generator.fc1, gan.latent_dim,
                              gan.hidden_dim),
            "fc2": layer_dict(gan.generator.fc2, gan.hidden_dim,
                              gan.image_dim),
        },
        "discriminator": {
            "fc1": layer_dict(gan.discriminator.fc1, gan.image_dim,
                              gan.hidden_dim),
            "fc2": layer_dict(gan.discriminator.fc2,
                              gan.discriminator.feat_dim, 1),
        },
    }
    if gan.discriminator.md is not None:
        d["minibatch_T"] = list(gan.discriminator.md.W)
    return d


def _weights_restore(gan, saved):
    def restore_layer(layer, saved_layer, in_size, out_size):
        layer.W = [w for row in saved_layer["W"] for w in row]
        layer.b = list(saved_layer["b"])
        assert len(layer.W) == out_size * in_size
        assert len(layer.b) == out_size
        layer.mark_dirty()
    restore_layer(gan.generator.fc1, saved["generator"]["fc1"],
                  gan.latent_dim, gan.hidden_dim)
    restore_layer(gan.generator.fc2, saved["generator"]["fc2"],
                  gan.hidden_dim, gan.image_dim)
    restore_layer(gan.discriminator.fc1, saved["discriminator"]["fc1"],
                  gan.image_dim, gan.hidden_dim)
    restore_layer(gan.discriminator.fc2, saved["discriminator"]["fc2"],
                  gan.discriminator.feat_dim, 1)
    if gan.discriminator.md is not None:
        gan.discriminator.md.W = list(saved["minibatch_T"])


def save_checkpoint(path, gan, epochs_done, train_seconds):
    """Write the full resumable state (atomic: tmp file + rename)."""
    rng_state = gan.rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "latent_dim": gan.latent_dim,
        "hidden_dim": gan.hidden_dim,
        "image_dim": gan.image_dim,
        "seed": gan.seed,
        "alpha": gan.alpha,
        "lr": gan.lr,
        "lr_g": gan.lr_g,
        "lr_d": gan.lr_d,
        "md_mode": gan.md_mode,
        "md_kernels": gan.md_kernels,
        "md_dim": gan.md_dim,
        "fm_lambda": gan.fm_lambda,
        "epochs_done": epochs_done,
        "train_seconds": train_seconds,
        "d_losses": list(gan.d_losses),
        "g_losses": list(gan.g_losses),
        "fm_losses": list(gan.fm_losses),
        "weights": _weights_dict(gan),
        "adam_g": gan.opt_g.snapshot(gan.generator.adam_pairs()),
        "adam_d": gan.opt_d.snapshot(gan.discriminator.adam_pairs()),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    return path


def load_checkpoint(path):
    """Rebuild a GANv2 + progress counters from a checkpoint file."""
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    gan = GANv2(latent_dim=data["latent_dim"], hidden_dim=data["hidden_dim"],
                image_dim=data["image_dim"], seed=data["seed"],
                lr=data["lr"], alpha=data["alpha"],
                lr_g=data["lr_g"], lr_d=data["lr_d"],
                md_mode=data["md_mode"], md_kernels=data["md_kernels"],
                md_dim=data["md_dim"], fm_lambda=data["fm_lambda"])
    _weights_restore(gan, data["weights"])
    gan.opt_g.restore(gan.generator.adam_pairs(), data["adam_g"])
    gan.opt_d.restore(gan.discriminator.adam_pairs(), data["adam_d"])
    rng_state = data["rng_state"]
    gan.rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    gan.d_losses = list(data["d_losses"])
    gan.g_losses = list(data["g_losses"])
    gan.fm_losses = list(data["fm_losses"])
    return gan, data["epochs_done"], data["train_seconds"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(train_n=60000, epochs=12, batch_size=256, lr=2e-4, seed=42,
        latent_dim=100, hidden_dim=256, n_samples=8, eval_n=200,
        g_steps=3, d_steps=1, label_smoothing=0.1, lr_g=3e-4, lr_d=1e-4,
        md_mode="stddev", md_kernels=8, md_dim=5, fm_lambda=1.0,
        out_json=None, out_samples=None, save_weights=None,
        checkpoint=None, log_path=None, cnn_eval=False):
    for path, what in ((out_json, "results"), (out_samples, "samples"),
                       (save_weights, "weights"), (checkpoint, "checkpoint"),
                       (log_path, "log")):
        if path:
            _guard(path, what)
    t_start = time.time()
    print("=" * 64)
    print("GAN v2 benchmark (resumable) -- MNIST, from scratch")
    print(f"seed: {seed}  checkpoint: {checkpoint}  "
          f"matmul: {matmul_backend()}")
    print("=" * 64)

    # -- data (same selection as run_gan / verify_gan_v2) ------------------
    print("\n[1/4] data")
    print(f"  source URL: {run_gan.MNIST_URL}")
    run_gan.download_mnist()
    t0 = time.time()
    x_train, y_train, x_test, y_test = run_gan.load_mnist_npz()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s)")
    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:eval_n]
    # Keep only what training + eval need: raw uint8 rows (training
    # scales each batch on the fly) and the 200 held-out test images.
    Xtr = [x_train[i] for i in train_idx]
    Xte = [run_gan.scale_to_tanh(x_test[i]) for i in test_idx]
    yte = [y_test[i] for i in test_idx]
    del x_train, x_test, y_train, y_test  # free the unselected rows
    print(f"  using {len(Xtr)} train images (seeded shuffle, seed={seed})")
    print(f"  eval: {len(Xte)} held-out test images")

    # -- model / resume ------------------------------------------------------
    print("\n[2/4] model")
    train_seconds = 0.0
    if checkpoint and os.path.exists(checkpoint):
        gan, epochs_done, train_seconds = load_checkpoint(checkpoint)
        print(f"  RESUMED from {checkpoint}: {epochs_done}/{epochs} epochs "
              f"already done ({train_seconds:.1f}s training banked)")
        assert gan.seed == seed and gan.latent_dim == latent_dim \
            and gan.hidden_dim == hidden_dim, "checkpoint config mismatch"
        assert gan.md_mode == md_mode \
            and gan.md_kernels == md_kernels \
            and gan.md_dim == md_dim \
            and gan.fm_lambda == fm_lambda, "checkpoint v2 config mismatch"
        assert gan.lr_g == (lr if lr_g is None else lr_g) \
            and gan.lr_d == (lr if lr_d is None else lr_d), \
            "checkpoint lr mismatch"
    else:
        gan = GANv2(latent_dim=latent_dim, hidden_dim=hidden_dim,
                    image_dim=784, seed=seed, lr=lr, lr_g=lr_g, lr_d=lr_d,
                    md_mode=md_mode, md_kernels=md_kernels,
                    md_dim=md_dim, fm_lambda=fm_lambda)
        epochs_done = 0
        print("  fresh GANv2 (no checkpoint found)")
    print(gan.summary())
    print(f"  epochs={epochs}  batch_size={batch_size}  "
          f"train_n={train_n}  ({train_n * epochs} samples total)")
    print(f"  g_steps={g_steps}  d_steps={d_steps}  "
          f"label_smoothing={label_smoothing}  "
          f"lr_g={gan.lr_g}  lr_d={gan.lr_d}  "
          f"md_mode={md_mode} fm_lambda={fm_lambda}")

    # -- train, one epoch at a time, checkpoint after each ------------------
    print("\n[3/4] training (checkpoint after every epoch)")
    for epoch_no in range(epochs_done + 1, epochs + 1):
        t0 = time.time()
        gan.train(Xtr, epochs=1, batch_size=batch_size, verbose=True,
                  g_steps=g_steps, d_steps=d_steps,
                  label_smoothing=label_smoothing, lr_g=lr_g, lr_d=lr_d,
                  scaled=False)
        dt = time.time() - t0
        train_seconds += dt
        line = (f"epoch {epoch_no}/{epochs}  D loss {gan.d_losses[-1]:.4f}  "
                f"G loss {gan.g_losses[-1]:.4f}  "
                f"FM loss {gan.fm_losses[-1]:.4f}  "
                f"({dt:.0f}s this epoch, {dt / len(Xtr) * 1000:.0f} "
                f"ms/sample, {train_seconds:.0f}s banked)")
        print(f"  [global epoch {epoch_no}/{epochs}]  {line}")
        if log_path:
            with open(log_path, "a") as f:
                f.write(line + "\n")
        if checkpoint:
            t0 = time.time()
            save_checkpoint(checkpoint, gan, epoch_no, train_seconds)
            print(f"  checkpoint saved -> {checkpoint} "
                  f"({time.time() - t0:.1f}s)")
    d_losses, g_losses = gan.d_losses, gan.g_losses
    fm_losses = gan.fm_losses
    print(f"  training took {train_seconds:.1f}s "
          f"({train_seconds / (epochs * len(Xtr)) * 1000:.0f} ms/sample, "
          f"{train_seconds / epochs:.0f}s/epoch)")

    # -- evaluate (same held-out set as verify_gan_v2) -----------------------
    print("\n[4/4] evaluation (measured, not estimated)")
    t0 = time.time()
    metrics, fakes = verify_gan_v2.evaluate(gan, Xte, eval_n)
    fake_sim, real_sim = verify_gan_v2.diversity(fakes, Xte)
    d_real_mean = metrics["discriminator_mean_p_real_on_real"]
    d_fake_mean = metrics["discriminator_mean_p_real_on_generated"]
    fake_called_real = metrics["fraction_generated_called_real"]
    real_called_real = metrics["fraction_real_called_real"]
    print(f"  discriminator on {len(Xte)} held-out real images: "
          f"mean P(real) = {d_real_mean:.3f} "
          f"({real_called_real * 100:.0f}% called real)")
    print(f"  discriminator on {len(fakes)} generated images: "
          f"mean P(real) = {d_fake_mean:.3f} "
          f"({fake_called_real * 100:.0f}% called real)")
    print(f"  mean pairwise cosine similarity (20 samples): "
          f"generated {fake_sim:.3f} vs real {real_sim:.3f}")
    cnn_stats = None
    if cnn_eval:
        net = verify_gan_v2.load_cnn()
        cnn_stats = verify_gan_v2.cnn_score(net, fakes)
        hist = cnn_stats["predicted_class_histogram"]
        total = sum(hist.values())
        print(f"  CNN digit recognizer on {total} generated images:")
        print("    predicted classes: " +
              ", ".join(f"{d}:{hist[d]}" for d in range(10)))
        print(f"    largest single class: {max(hist.values())}/{total} "
              f"({max(hist.values()) / total * 100:.0f}%)")
        print(f"    mean top-1 confidence: "
              f"{cnn_stats['mean_top1_confidence']:.3f}")
        print(f"  evaluation took {time.time() - t0:.1f}s")

    # -- samples: ASCII art ---------------------------------------------------
    Z = gan.sample_noise(n_samples)
    samples = [gan.generate(Z[i * gan.latent_dim:(i + 1) * gan.latent_dim])
               for i in range(n_samples)]
    sample_lines = []
    sample_lines.append("=" * 64)
    sample_lines.append("GAN v2 on MNIST -- generated samples (ASCII art)")
    sample_lines.append(f"seed={seed}  train_n={train_n}  epochs={epochs}  "
                        f"batch_size={batch_size}  lr={lr}")
    sample_lines.append(f"g_steps={g_steps}  d_steps={d_steps}  "
                        f"label_smoothing={label_smoothing}  "
                        f"lr_g={gan.lr_g}  lr_d={gan.lr_d}")
    sample_lines.append(f"md_mode={md_mode} md_kernels={md_kernels} "
                        f"md_dim={md_dim} fm_lambda={fm_lambda}")
    sample_lines.append(f"D losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in d_losses))
    sample_lines.append(f"G losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in g_losses))
    sample_lines.append(f"FM losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in fm_losses))
    sample_lines.append(f"D mean P(real): real images {d_real_mean:.3f}, "
                        f"generated images {d_fake_mean:.3f}")
    sample_lines.append(f"mean pairwise cosine similarity: generated "
                        f"{fake_sim:.3f} vs real {real_sim:.3f}")
    if cnn_stats is not None:
        hist = cnn_stats["predicted_class_histogram"]
        sample_lines.append(
            "CNN digit recognizer on generated images: " +
            ", ".join(f"{d}:{hist[d]}" for d in range(10)) +
            f"; mean top-1 confidence "
            f"{cnn_stats['mean_top1_confidence']:.3f}")
    sample_lines.append("Each block is one generated 28x28 image, values in")
    sample_lines.append("[-1, 1] rendered as ' .:-=+*#%@' (darker = brighter).")
    sample_lines.append("=" * 64)
    for i, img in enumerate(samples):
        sample_lines.append(f"\n--- generated sample {i + 1}/{n_samples} "
                            f"(D says P(real) = "
                            f"{gan.discriminate(img):.3f}) ---")
        sample_lines.append(run_gan.render_ascii(img))
    sample_lines.append("\n" + "=" * 64)
    sample_lines.append("For comparison: two REAL MNIST test images, same "
                        "rendering")
    sample_lines.append("=" * 64)
    for i, x in enumerate(Xte[:2]):
        sample_lines.append(f"\n--- real test image {i + 1} "
                            f"(true label {yte[i]}, "
                            f"D says P(real) = "
                            f"{gan.discriminate(x):.3f}) ---")
        sample_lines.append(run_gan.render_ascii(x))
    samples_text = "\n".join(sample_lines) + "\n"
    out_dir = os.path.dirname(os.path.abspath(out_samples))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_samples, "w") as f:
        f.write(samples_text)
    print(f"\n  saved ASCII samples -> {out_samples}")

    # -- save results ---------------------------------------------------------
    total_time = time.time() - t_start
    results = {
        "model": "GAN v2 (batched, minibatch features + feature matching)",
        "dataset": "MNIST",
        "source_url": run_gan.MNIST_URL,
        "source_file": "data/mnist.npz",
        "full_dataset": {"train": 60000, "test": 10000,
                         "image_size": "28x28"},
        "seed": seed,
        "architecture": {
            "generator": [latent_dim, hidden_dim, 784],
            "generator_activations": ["leaky_relu(0.2)", "tanh"],
            "discriminator": [784, hidden_dim,
                              gan.discriminator.feat_dim, 1],
            "discriminator_activations": ["leaky_relu(0.2)", "sigmoid"],
            "minibatch_features": {
                "md_mode": md_mode,
                "md_kernels": md_kernels,
                "md_dim": md_dim,
            },
            "feature_matching_lambda": fm_lambda,
            "loss": "binary cross-entropy (+ feature matching on D hidden)",
            "optimizer": (f"Adam lr_g={gan.lr_g} (generator), "
                          f"lr_d={gan.lr_d} (discriminator)"),
            "matmul_backend": matmul_backend(),
        },
        "train_subset": train_n,
        "train_images_seen": train_n * epochs,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "lr_g": gan.lr_g,
        "lr_d": gan.lr_d,
        "g_steps": g_steps,
        "d_steps": d_steps,
        "label_smoothing": label_smoothing,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
        "preprocessing": "pixels scaled to [-1, 1] (tanh range), "
                         "per batch on the fly",
        "generator_parameters": gan.generator.num_parameters(),
        "discriminator_parameters": gan.discriminator.num_parameters(),
        "total_parameters": gan.num_parameters(),
        "d_losses_per_epoch": d_losses,
        "g_losses_per_epoch": g_losses,
        "fm_losses_per_epoch": fm_losses,
        "final_d_loss": d_losses[-1],
        "final_g_loss": g_losses[-1],
        "final_fm_loss": fm_losses[-1],
        "discriminator_mean_p_real_on_real": d_real_mean,
        "discriminator_mean_p_real_on_generated": d_fake_mean,
        "fraction_generated_called_real": fake_called_real,
        "fraction_real_called_real": real_called_real,
        "mean_pairwise_cosine_generated": fake_sim,
        "mean_pairwise_cosine_real": real_sim,
        "cnn_recognizer": cnn_stats,
        "eval_n": eval_n,
        "training_time_seconds": round(train_seconds, 2),
        "total_time_seconds": round(total_time, 2),
        "seconds_per_epoch": round(train_seconds / epochs, 1),
        "ms_per_sample": round(train_seconds / (epochs * len(Xtr)) * 1000, 1),
        "samples_file": run_gan._display_path(out_samples),
        "samples_note": "ASCII-art rendering of real generator outputs; "
                        "no PNG produced.",
        "weights_file": (run_gan._display_path(save_weights)
                         if save_weights else None),
        "log_file": (run_gan._display_path(log_path) if log_path else None),
        "checkpoint_file": (run_gan._display_path(checkpoint)
                            if checkpoint else None),
        "resume_note": ("Trained with run_gan_v2.py: one epoch at a time "
                        "with a full checkpoint (weights + Adam moments "
                        "+ rng state) after every epoch. The resumed "
                        "trajectory is bit-identical to an uninterrupted "
                        "run (see tests/test_gan_v2.py)."),
    }
    j_dir = os.path.dirname(os.path.abspath(out_json))
    os.makedirs(j_dir, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  saved results -> {out_json}")

    if save_weights:
        w_dir = os.path.dirname(os.path.abspath(save_weights))
        os.makedirs(w_dir, exist_ok=True)
        gan.save_weights(save_weights)
        print(f"  saved weights -> {save_weights}")

    print("\n" + "=" * 64)
    print(f"RESULT  D loss {d_losses[-1]:.4f} (start {d_losses[0]:.4f})  |  "
          f"G loss {g_losses[-1]:.4f} (start {g_losses[0]:.4f})  |  "
          f"D(real)={d_real_mean:.3f} D(fake)={d_fake_mean:.3f}  |  "
          f"cos gen={fake_sim:.3f} real={real_sim:.3f}  |  "
          f"{train_seconds:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Batched GAN v2 benchmark, resumable across restarts")
    ap.add_argument("--train-n", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--g-steps", type=int, default=3)
    ap.add_argument("--d-steps", type=int, default=1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lr-g", type=float, default=3e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--md-mode", default="stddev",
                    choices=["none", "md", "stddev", "md+stddev"])
    ap.add_argument("--md-kernels", type=int, default=8)
    ap.add_argument("--md-dim", type=int, default=5)
    ap.add_argument("--fm-lambda", type=float, default=1.0)
    ap.add_argument("--out-json", default=os.path.join(
        BENCH_DIR, "gan_v2_results.json"))
    ap.add_argument("--out-samples", default=os.path.join(
        EXAMPLES_DIR, "gan_v2_samples.txt"))
    ap.add_argument("--save-weights", default=os.path.join(
        DATA_DIR, "gan_v2_model.json"))
    ap.add_argument("--checkpoint", default=os.path.join(
        DATA_DIR, "gan_v2_checkpoint.json"))
    ap.add_argument("--log", default=os.path.join(
        BENCH_DIR, "gan_v2.log"))
    ap.add_argument("--cnn-eval", action="store_true",
                    help="score generated images with the CNN recognizer")
    args = ap.parse_args()
    run(train_n=args.train_n, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        n_samples=args.n_samples, eval_n=args.eval_n,
        g_steps=args.g_steps, d_steps=args.d_steps,
        label_smoothing=args.label_smoothing, lr_g=args.lr_g,
        lr_d=args.lr_d, md_mode=args.md_mode,
        md_kernels=args.md_kernels, md_dim=args.md_dim,
        fm_lambda=args.fm_lambda, out_json=args.out_json,
        out_samples=args.out_samples, save_weights=args.save_weights,
        checkpoint=args.checkpoint, log_path=args.log,
        cnn_eval=args.cnn_eval)


if __name__ == "__main__":
    main()
