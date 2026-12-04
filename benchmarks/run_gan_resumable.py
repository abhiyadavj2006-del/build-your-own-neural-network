#!/usr/bin/env python3
"""
run_gan_resumable.py -- vanilla GAN benchmark, restart-proof edition.

Same training, data, evaluation and outputs as benchmarks/run_gan.py
(same GAN class, same seed, same MNIST subset selection, same eval and
same results-JSON / ASCII-samples / weights formats), except training
proceeds ONE EPOCH AT A TIME and after every epoch a full checkpoint is
written to disk:

    weights (G+D) + both Adam optimisers' moment state (t, m, v)
    + the GAN rng state + per-epoch loss lists + accumulated train time

A runtime restart therefore loses at most the epoch in progress. On
relaunch the driver reloads the newest checkpoint and continues from the
next epoch. Because the checkpoint restores weights, Adam moments AND
rng state, the resumed trajectory is BIT-IDENTICAL to an uninterrupted
run -- verified by tests/test_gan_resume.py (checkpointed 2-epoch run
produces exactly the same weights and losses as an uninterrupted one).

Why this exists: the shared VM restarted four times during this GAN
retraining (killing config A at 7/10 epochs, config B at 4/10, and the
final run at 4/12 and again at 9/12). A plain 2.7h run is unlikely to
survive; this driver makes the final run completable anyway.

Usage (final run -- winner config B at larger scale):

    python3 benchmarks/run_gan_resumable.py --train-n 2000 --epochs 12 \
        --g-steps 3 --label-smoothing 0.1 --lr-g 3e-4 --lr-d 1e-4 \
        --out-json benchmarks/gan_final.json \
        --out-samples examples/gan_samples_final.txt \
        --save-weights data/gan_model.json
        [--checkpoint data/gan_final_checkpoint.json]

Relaunch with the same arguments after a restart to resume.
"""

import argparse
import copy
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
import run_gan  # noqa: E402  (reuses MNIST loading, scaling, rendering)
from gan import GAN  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")

CHECKPOINT_FORMAT = "gan-checkpoint-v1"


# ---------------------------------------------------------------------------
# Checkpointing: full training state, so a resume is bit-identical
# ---------------------------------------------------------------------------

def _adam_snapshot(opt, layers):
    """Adam state as plain JSON-able data, in trainable-layer order."""
    snap_layers = []
    for layer in layers:
        m_w, v_w, m_b, v_b = opt._state_for(layer)
        snap_layers.append({
            "m_w": [list(row) for row in m_w],
            "v_w": [list(row) for row in v_w],
            "m_b": list(m_b),
            "v_b": list(v_b),
        })
    return {"t": opt.t, "layers": snap_layers}


def _adam_restore(opt, layers, snap):
    """Restore Adam state saved by _adam_snapshot (keyed by layer order,
    not by id(), because ids change across processes)."""
    opt.t = snap["t"]
    opt._state.clear()
    for layer, ls in zip(layers, snap["layers"]):
        opt._state[id(layer)] = (
            [list(row) for row in ls["m_w"]],
            [list(row) for row in ls["v_w"]],
            list(ls["m_b"]),
            list(ls["v_b"]),
        )


def _weights_dict(gan):
    """The four FastDense layers' W/b, same layout as save_weights()."""
    return {
        "generator": {
            name: {"W": [list(row) for row in layer.W],
                   "b": list(layer.b)}
            for name, layer in (("fc1", gan.generator.fc1),
                                ("fc2", gan.generator.fc2))
        },
        "discriminator": {
            name: {"W": [list(row) for row in layer.W],
                   "b": list(layer.b)}
            for name, layer in (("fc1", gan.discriminator.fc1),
                                ("fc2", gan.discriminator.fc2))
        },
    }


def _weights_restore(gan, saved):
    for net_key, net in (("generator", gan.generator),
                         ("discriminator", gan.discriminator)):
        for layer_key, layer in (("fc1", net.fc1), ("fc2", net.fc2)):
            w = saved[net_key][layer_key]
            layer.W = [list(row) for row in w["W"]]
            layer.b = list(w["b"])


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
        "epochs_done": epochs_done,
        "train_seconds": train_seconds,
        "d_losses": list(gan.d_losses),
        "g_losses": list(gan.g_losses),
        "weights": _weights_dict(gan),
        "adam_g": _adam_snapshot(gan.opt_g, gan.generator.trainable_layers),
        "adam_d": _adam_snapshot(gan.opt_d,
                                 gan.discriminator.trainable_layers),
        # random.Random state: (version, internal-tuple, gauss_next)
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    return path


def load_checkpoint(path):
    """Rebuild a GAN + progress counters from a checkpoint file."""
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    gan = GAN(latent_dim=data["latent_dim"], hidden_dim=data["hidden_dim"],
              image_dim=data["image_dim"], seed=data["seed"],
              lr=data["lr"], alpha=data["alpha"],
              lr_g=data["lr_g"], lr_d=data["lr_d"])
    _weights_restore(gan, data["weights"])
    _adam_restore(gan.opt_g, gan.generator.trainable_layers, data["adam_g"])
    _adam_restore(gan.opt_d, gan.discriminator.trainable_layers,
                  data["adam_d"])
    rng_state = data["rng_state"]
    gan.rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    gan.d_losses = list(data["d_losses"])
    gan.g_losses = list(data["g_losses"])
    return gan, data["epochs_done"], data["train_seconds"]


# ---------------------------------------------------------------------------
# Main: same pipeline as run_gan.run(), epoch-by-epoch with checkpoints
# ---------------------------------------------------------------------------

def run(train_n=2000, epochs=12, batch_size=32, lr=2e-4, seed=42,
        latent_dim=100, hidden_dim=256, n_samples=8, eval_n=200,
        g_steps=3, d_steps=1, label_smoothing=0.1, lr_g=3e-4, lr_d=1e-4,
        out_json=None, out_samples=None, save_weights=None,
        checkpoint=None):
    t_start = time.time()
    segments = 1
    print("=" * 64)
    print("Vanilla GAN benchmark (resumable) -- MNIST, from scratch")
    print(f"seed: {seed}  checkpoint: {checkpoint}")
    print("=" * 64)

    # -- data (identical to run_gan.run) ------------------------------------
    print("\n[1/4] data")
    print(f"  source URL: {run_gan.MNIST_URL}")
    run_gan.download_mnist()
    t0 = time.time()
    x_train, y_train, x_test, y_test = run_gan.load_mnist_npz()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s)")
    print(f"  first train labels: {y_train[:10]}")

    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:eval_n]

    t0 = time.time()
    Xtr = [run_gan.scale_to_tanh(x_train[i]) for i in train_idx]
    ytr = [y_train[i] for i in train_idx]
    Xte = [run_gan.scale_to_tanh(x_test[i]) for i in test_idx]
    print(f"  pixels scaled to [-1, 1] (tanh range) ({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr)} train images (seeded shuffle, seed={seed})")
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(ytr).items()))}")

    # -- model / resume ------------------------------------------------------
    print("\n[2/4] model")
    train_seconds = 0.0
    if checkpoint and os.path.exists(checkpoint):
        gan, epochs_done, train_seconds = load_checkpoint(checkpoint)
        segments += 0  # segments counted below from checkpoint presence
        print(f"  RESUMED from {checkpoint}: {epochs_done}/{epochs} epochs "
              f"already done ({train_seconds:.1f}s training banked)")
        # sanity: checkpoint must match this run's config
        assert gan.seed == seed and gan.latent_dim == latent_dim \
            and gan.hidden_dim == hidden_dim, "checkpoint config mismatch"
        assert gan.lr_g == (lr if lr_g is None else lr_g) \
            and gan.lr_d == (lr if lr_d is None else lr_d), \
            "checkpoint lr mismatch"
    else:
        gan = GAN(latent_dim=latent_dim, hidden_dim=hidden_dim,
                  image_dim=784, seed=seed, lr=lr, lr_g=lr_g, lr_d=lr_d)
        epochs_done = 0
        print("  fresh GAN (no checkpoint found)")
    print(gan.summary())
    print(f"  epochs={epochs}  batch_size={batch_size}  "
          f"train_n={train_n}  ({train_n * epochs} samples total)")
    print(f"  g_steps={g_steps}  d_steps={d_steps}  "
          f"label_smoothing={label_smoothing}  "
          f"lr_g={gan.lr_g}  lr_d={gan.lr_d}")

    # -- train, one epoch at a time, checkpoint after each ------------------
    print("\n[3/4] training (checkpoint after every epoch)")
    for epoch_no in range(epochs_done + 1, epochs + 1):
        t0 = time.time()
        gan.train(Xtr, epochs=1, batch_size=batch_size, verbose=True,
                  g_steps=g_steps, d_steps=d_steps,
                  label_smoothing=label_smoothing, lr_g=lr_g, lr_d=lr_d)
        dt = time.time() - t0
        train_seconds += dt
        print(f"  [global epoch {epoch_no}/{epochs}]  "
              f"D loss {gan.d_losses[-1]:.4f}  "
              f"G loss {gan.g_losses[-1]:.4f}  ({dt:.0f}s this epoch, "
              f"{train_seconds:.0f}s banked)")
        if checkpoint:
            t0 = time.time()
            save_checkpoint(checkpoint, gan, epoch_no, train_seconds)
            print(f"  checkpoint saved -> {checkpoint} "
                  f"({time.time() - t0:.1f}s)")
    d_losses, g_losses = gan.d_losses, gan.g_losses
    print(f"  training took {train_seconds:.1f}s "
          f"({train_seconds / (epochs * len(Xtr)) * 1000:.0f} ms/sample)")

    # -- evaluate (identical to run_gan.run) --------------------------------
    print("\n[4/4] evaluation (measured, not estimated)")
    t0 = time.time()
    d_real = [gan.discriminate(x) for x in Xte]
    d_real_mean = sum(d_real) / len(d_real)
    fakes = [gan.generate(z) for z in gan.sample_noise(eval_n)]
    d_fake = [gan.discriminate(x) for x in fakes]
    d_fake_mean = sum(d_fake) / len(d_fake)
    fake_called_real = sum(1 for p in d_fake if p >= 0.5) / len(d_fake)
    real_called_real = sum(1 for p in d_real if p >= 0.5) / len(d_real)
    eval_time = time.time() - t0
    print(f"  discriminator on {len(Xte)} held-out real images: "
          f"mean P(real) = {d_real_mean:.3f} "
          f"({real_called_real * 100:.0f}% called real)")
    print(f"  discriminator on {len(fakes)} generated images: "
          f"mean P(real) = {d_fake_mean:.3f} "
          f"({fake_called_real * 100:.0f}% called real)")
    print(f"  (ideal at equilibrium: both means near 0.5; "
          f"D >> G means the discriminator is winning)")
    print(f"  evaluation took {eval_time:.1f}s")

    # -- samples: ASCII art (identical to run_gan.run) ----------------------
    samples = [gan.generate(z) for z in gan.sample_noise(n_samples)]
    sample_lines = []
    sample_lines.append("=" * 64)
    sample_lines.append("Vanilla GAN on MNIST -- generated samples (ASCII art)")
    sample_lines.append(f"seed={seed}  train_n={train_n}  epochs={epochs}  "
                        f"batch_size={batch_size}  lr={lr}")
    sample_lines.append(f"g_steps={g_steps}  d_steps={d_steps}  "
                        f"label_smoothing={label_smoothing}  "
                        f"lr_g={gan.lr_g}  lr_d={gan.lr_d}")
    sample_lines.append(f"D losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in d_losses))
    sample_lines.append(f"G losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in g_losses))
    sample_lines.append(f"D mean P(real): real images {d_real_mean:.3f}, "
                        f"generated images {d_fake_mean:.3f}")
    sample_lines.append("Each block is one generated 28x28 image, values in")
    sample_lines.append("[-1, 1] rendered as ' .:-=+*#%@' (darker = brighter).")
    sample_lines.append("These are the real generator outputs after a SHORT")
    sample_lines.append("run -- with only a few hundred training images")
    sample_lines.append("they are expected to look like blurry blobs, not")
    sample_lines.append("crisp digits. No PNG was produced or claimed.")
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
                            f"(true label {y_test[test_idx[i]]}, "
                            f"D says P(real) = "
                            f"{gan.discriminate(x):.3f}) ---")
        sample_lines.append(run_gan.render_ascii(x))
    samples_text = "\n".join(sample_lines) + "\n"
    out_dir = os.path.dirname(os.path.abspath(out_samples))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_samples, "w") as f:
        f.write(samples_text)
    print(f"\n  saved ASCII samples -> {out_samples}")

    # -- save results (identical fields to run_gan.run, plus provenance) ----
    total_time = time.time() - t_start
    results = {
        "model": "vanilla GAN (Goodfellow et al., 2014)",
        "dataset": "MNIST",
        "source_url": run_gan.MNIST_URL,
        "source_file": "data/mnist.npz",
        "full_dataset": {"train": len(x_train), "test": len(x_test),
                         "image_size": "28x28"},
        "seed": seed,
        "architecture": {
            "generator": [latent_dim, hidden_dim, 784],
            "generator_activations": ["leaky_relu(0.2)", "tanh"],
            "discriminator": [784, hidden_dim, 1],
            "discriminator_activations": ["leaky_relu(0.2)", "sigmoid"],
            "loss": "binary cross-entropy",
            "optimizer": (f"Adam lr_g={gan.lr_g} (generator), "
                          f"lr_d={gan.lr_d} (discriminator)"),
        },
        "train_subset": train_n,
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
        "preprocessing": "pixels scaled to [-1, 1] (tanh range)",
        "generator_parameters": gan.generator.num_parameters(),
        "discriminator_parameters": gan.discriminator.num_parameters(),
        "total_parameters": gan.num_parameters(),
        "d_losses_per_epoch": d_losses,
        "g_losses_per_epoch": g_losses,
        "final_d_loss": d_losses[-1],
        "final_g_loss": g_losses[-1],
        "discriminator_mean_p_real_on_real": d_real_mean,
        "discriminator_mean_p_real_on_generated": d_fake_mean,
        "fraction_generated_called_real": fake_called_real,
        "fraction_real_called_real": real_called_real,
        "eval_n": eval_n,
        "training_time_seconds": round(train_seconds, 2),
        "total_time_seconds": round(total_time, 2),
        "ms_per_sample": round(train_seconds / (epochs * len(Xtr)) * 1000, 1),
        "samples_file": run_gan._display_path(out_samples),
        "samples_note": "ASCII-art rendering of real generator outputs; "
                        "no PNG produced. Short run on a small subset, "
                        "so samples are expected to be blurry blobs.",
        "weights_file": (run_gan._display_path(save_weights)
                         if save_weights else None),
        "scale_note": "Subset kept small on purpose: pure-Python GAN "
                      "training costs ~2.7M multiply-adds per sample "
                      "(~0.5 s/sample measured on this shared machine), "
                      "so 2,000 images x 3 epochs would take ~1 hour.",
        "resume_note": ("Trained with run_gan_resumable.py: one epoch at a "
                        "time with a full checkpoint (weights + Adam "
                        "moments + rng state) after every epoch, because "
                        "the shared VM restarted four times during this "
                        "retraining and killed plain runs. The resumed "
                        "trajectory is bit-identical to an uninterrupted "
                        "run (see tests/test_gan_resume.py). "
                        "training_time_seconds is the sum of per-epoch "
                        "training time across segments; total_time_seconds "
                        "is this final segment's wall time only."),
    }
    j_dir = os.path.dirname(os.path.abspath(out_json))
    os.makedirs(j_dir, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  saved results -> {out_json}")

    # -- save weights (canonical gan-weights-v1 format) ---------------------
    if save_weights:
        w_dir = os.path.dirname(os.path.abspath(save_weights))
        os.makedirs(w_dir, exist_ok=True)
        gan.save_weights(save_weights)
        print(f"  saved weights -> {save_weights}")

    print("\n" + "=" * 64)
    print(f"RESULT  D loss {d_losses[-1]:.4f} (start {d_losses[0]:.4f})  |  "
          f"G loss {g_losses[-1]:.4f} (start {g_losses[0]:.4f})  |  "
          f"D(real)={d_real_mean:.3f} D(fake)={d_fake_mean:.3f}  |  "
          f"{train_seconds:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Vanilla GAN benchmark, resumable across restarts "
                    "(same training/outputs as run_gan.py)")
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--g-steps", type=int, default=3)
    ap.add_argument("--d-steps", type=int, default=1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lr-g", type=float, default=3e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--out-json", default=os.path.join(
        BENCH_DIR, "gan_final.json"))
    ap.add_argument("--out-samples", default=os.path.join(
        EXAMPLES_DIR, "gan_samples_final.txt"))
    ap.add_argument("--save-weights", default=os.path.join(
        DATA_DIR, "gan_model.json"))
    ap.add_argument("--checkpoint", default=os.path.join(
        DATA_DIR, "gan_final_checkpoint.json"))
    args = ap.parse_args()
    run(train_n=args.train_n, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        n_samples=args.n_samples, g_steps=args.g_steps,
        d_steps=args.d_steps, label_smoothing=args.label_smoothing,
        lr_g=args.lr_g, lr_d=args.lr_d, out_json=args.out_json,
        out_samples=args.out_samples, save_weights=args.save_weights,
        checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
