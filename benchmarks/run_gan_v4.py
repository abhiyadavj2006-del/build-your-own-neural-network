#!/usr/bin/env python3
"""
run_gan_v4.py -- DCGAN (v4) benchmark, restart-proof edition.

Same pipeline shape as benchmarks/run_gan_v2.py (same MNIST loading,
same held-out eval selection, same results-JSON / ASCII samples /
weights formats), but training the convolutional GAN from src/gan_v4.py:
upsample+conv generator, strided-conv discriminator, Adam beta1=0.5.

Training proceeds ONE EPOCH AT A TIME and after every epoch a full
checkpoint is written (weights + Adam moments + rng state + losses +
train time). A runtime restart therefore loses at most the epoch in
progress; relaunch with the same arguments to resume. The resumed
trajectory is bit-identical to an uninterrupted run (same guarantee
as run_gan_v2.py -- weights, Adam state AND rng state are all
restored).

Because one epoch takes ~2h and VM restarts hit every ~12-30 min,
per-epoch checkpointing alone never completes epoch 1. A MID-EPOCH
checkpoint (data/gan_v4_checkpoint_mid.json, default every 250
batches ~= 15 min) additionally saves the in-progress epoch's
shuffled data order, the batch offset and the partial loss sums, so
a relaunch resumes INSIDE the epoch and a restart loses at most one
save interval. The mid file is separate from the per-epoch file on
purpose: if it is missing, corrupt or from another run config it is
ignored and the run falls back to the epoch boundary.

OUTPUTS -- v4 files only, never v1/v2/v3 files. The driver refuses
to write to any protected path (see PROTECTED_PATHS):
    --out-json      benchmarks/gan_v4_results.json
    --out-samples   examples/gan_v4_samples.txt
    --save-weights  data/gan_v4_model.json
    --checkpoint    data/gan_v4_checkpoint.json
    --mid-checkpoint data/gan_v4_checkpoint_mid.json
    --mid-checkpoint.bak  previous mid checkpoint (fallback)
    --mid-checkpoint data/gan_v4_checkpoint_mid.json
    --mid-interval  50 (batches between mid-epoch saves, ~3 min)
    --log           benchmarks/gan_v4.log  (one line per epoch)

Usage (pilot -- the first real signal check):
    python3 benchmarks/run_gan_v4.py --train-n 2000 --epochs 3 \\
        --batch-size 32 --cnn-eval
Usage (full run, only if the pilot shows real signal):
    python3 benchmarks/run_gan_v4.py --train-n 60000 --epochs 10 \\
        --batch-size 64 --cnn-eval
Relaunch with the same arguments after a restart to resume.
"""

import argparse
import json
import math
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
from gan_v4 import GANv4, matmul_backend  # noqa: E402
import verify_gan_v2  # noqa: E402  (independent eval + CNN scoring)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")

CHECKPOINT_FORMAT = "gan-v4-checkpoint-v1"

# Shipped v1/v2/v3 files this driver must NEVER overwrite.
PROTECTED_PATHS = {
    "data/gan_model.json",
    "data/gan_final_checkpoint.json",
    "data/gan_A_weights.json",
    "data/gan_B_weights.json",
    "data/gan_baseline_weights.json",
    "data/gan_v2_model.json",
    "data/gan_v2_checkpoint.json",
    "data/gan_v3_model.json",
    "benchmarks/gan_results.json",
    "benchmarks/gan_final.json",
    "benchmarks/gan_v2_results.json",
    "benchmarks/gan_v3_results.json",
    "examples/gan_samples.txt",
    "examples/gan_samples_final.txt",
    "examples/gan_samples_A.txt",
    "examples/gan_samples_B.txt",
    "examples/gan_samples_baseline.txt",
    "examples/gan_v2_samples.txt",
    "examples/gan_v3_samples.txt",
}


def _guard(path, what):
    """Refuse to write to a protected v1/v2/v3 file."""
    ap = os.path.abspath(path)
    rel = os.path.relpath(ap, REPO_ROOT)
    if rel in PROTECTED_PATHS:
        raise SystemExit(
            f"run_gan_v4: refusing to write {what} to protected file "
            f"{rel} -- v4 outputs go to gan_v4_* files only")


# ---------------------------------------------------------------------------
# Checkpointing: full training state, so a resume is bit-identical
# ---------------------------------------------------------------------------

def _weights_dict(gan):
    d = {
        "generator": {
            "fc1": {"W": list(gan.generator.fc1.W),
                    "b": list(gan.generator.fc1.b)},
            "conv1": {"W": list(gan.generator.conv1.W),
                      "b": list(gan.generator.conv1.b)},
            "conv2": {"W": list(gan.generator.conv2.W),
                      "b": list(gan.generator.conv2.b)},
            "conv3": {"W": list(gan.generator.conv3.W),
                      "b": list(gan.generator.conv3.b)},
        },
        "discriminator": {
            "conv1": {"W": list(gan.discriminator.conv1.W),
                      "b": list(gan.discriminator.conv1.b)},
            "conv2": {"W": list(gan.discriminator.conv2.W),
                      "b": list(gan.discriminator.conv2.b)},
            "fc": {"W": list(gan.discriminator.fc.W),
                   "b": list(gan.discriminator.fc.b)},
        },
    }
    return d


def _weights_restore(gan, saved):
    for net_key, net, keys in (
            ("generator", gan.generator,
             ("fc1", "conv1", "conv2", "conv3")),
            ("discriminator", gan.discriminator,
             ("conv1", "conv2", "fc"))):
        for key in keys:
            layer = getattr(net, key)
            layer.W = list(saved[net_key][key]["W"])
            layer.b = list(saved[net_key][key]["b"])


def _gan_from_checkpoint_data(data):
    """Rebuild a GANv4 from a parsed checkpoint dict (epoch or mid).

    Restores weights, Adam moments (including the step counter),
    rng state and per-epoch losses, so the restored run continues
    bit-identically. Raises ValueError on an unknown format.
    """
    if data.get("format") not in (CHECKPOINT_FORMAT,
                                  MID_CHECKPOINT_FORMAT):
        raise ValueError(f"unknown checkpoint format "
                         f"{data.get('format')!r}")
    gan = GANv4(latent_dim=data["latent_dim"], seed=data["seed"],
                lr=data["lr"], alpha=data["alpha"],
                lr_g=data["lr_g"], lr_d=data["lr_d"],
                beta1=data.get("beta1", 0.5))
    _weights_restore(gan, data["weights"])
    gan.opt_g.restore(gan.generator.adam_pairs(), data["adam_g"])
    gan.opt_d.restore(gan.discriminator.adam_pairs(), data["adam_d"])
    rng_state = data["rng_state"]
    gan.rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    gan.d_losses = list(data["d_losses"])
    gan.g_losses = list(data["g_losses"])
    return gan


def save_checkpoint(path, gan, epochs_done, train_seconds):
    """Write the full resumable state (atomic: tmp file + rename)."""
    rng_state = gan.rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "latent_dim": gan.latent_dim,
        "seed": gan.seed,
        "alpha": gan.alpha,
        "lr": gan.lr,
        "lr_g": gan.lr_g,
        "lr_d": gan.lr_d,
        "beta1": gan.beta1,
        "epochs_done": epochs_done,
        "train_seconds": train_seconds,
        "d_losses": list(gan.d_losses),
        "g_losses": list(gan.g_losses),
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
    """Rebuild a GANv4 + progress counters from a checkpoint file."""
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    gan = _gan_from_checkpoint_data(data)
    return gan, data["epochs_done"], data["train_seconds"]


# ---------------------------------------------------------------------------
# Mid-epoch checkpointing: resume inside an epoch, not just between them
# ---------------------------------------------------------------------------
# A full epoch takes ~2h (60,000 images) but VM restarts hit every
# ~12-30 min, so per-epoch checkpointing alone never completes epoch 1:
# every restart loses the whole partial epoch. A mid-epoch checkpoint
# saves the same full state PLUS the in-progress epoch's shuffled data
# order (idx), the batch offset and the partial loss sums, so a resume
# continues bit-identically mid-epoch and a restart loses at most one
# save interval (~15 min at the default 250 batches).
#
# The mid checkpoint lives in a SEPARATE file from the per-epoch one
# on purpose: the epoch checkpoint is the known-good, validated resume
# path, and it must never depend on the newer mid-epoch code. If the
# mid file is missing, corrupt or from another run config, the driver
# ignores it and falls back to the epoch boundary (or a fresh start) --
# exactly the behaviour before mid-epoch checkpointing existed. The
# previous mid checkpoint is kept as <path>.bak as a second fallback.

MID_CHECKPOINT_FORMAT = "gan-v4-mid-checkpoint-v1"

# Batches between mid-epoch saves. 50 batches x 32 samples x ~118 ms
# per sample is ~3 min -- tightened from 100 on 2026-12-08 because
# two runs in a row died before reaching the 100-batch save (checkpoint
# stuck at 400/1875). A run that survives ~5 min past load now saves.
MID_CHECKPOINT_INTERVAL_BATCHES = 50


def save_mid_checkpoint(path, gan, epoch, batches_done, idx, d_sum, g_sum,
                        train_seconds, train_n, batch_size,
                        batches_per_epoch, epochs_done):
    """Write the full resumable mid-epoch state.

    Atomic (tmp file + rename) and keeps the previous mid checkpoint
    as <path>.bak: a restart mid-write can never corrupt the file
    being read back, and a bad new save still leaves the older one.
    """
    rng_state = gan.rng.getstate()
    data = {
        "format": MID_CHECKPOINT_FORMAT,
        "latent_dim": gan.latent_dim,
        "seed": gan.seed,
        "alpha": gan.alpha,
        "lr": gan.lr,
        "lr_g": gan.lr_g,
        "lr_d": gan.lr_d,
        "beta1": gan.beta1,
        "train_n": train_n,
        "batch_size": batch_size,
        "batches_per_epoch": batches_per_epoch,
        "epochs_done": epochs_done,
        "epoch": epoch,
        "batches_done": batches_done,
        "idx": list(idx),
        "d_sum": d_sum,
        "g_sum": g_sum,
        "train_seconds": train_seconds,
        "d_losses": list(gan.d_losses),
        "g_losses": list(gan.g_losses),
        "weights": _weights_dict(gan),
        "adam_g": gan.opt_g.snapshot(gan.generator.adam_pairs()),
        "adam_d": gan.opt_d.snapshot(gan.discriminator.adam_pairs()),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    if os.path.exists(path):
        os.replace(path, path + ".bak")
    os.replace(tmp, path)
    return path


def _check_mid_data(data, gan, train_n, batch_size, batches_per_epoch,
                    epochs_done):
    """Validate a parsed mid checkpoint against this run.

    Returns a resume dict, or raises ValueError with the reason it
    must be ignored. Every field that could silently change the
    trajectory is checked: run config, completed-epoch count, the
    epoch being resumed, the batch offset and the data order.
    """
    if data.get("format") != MID_CHECKPOINT_FORMAT:
        raise ValueError(f"unknown format {data.get('format')!r}")
    for key, want in (("seed", gan.seed),
                      ("latent_dim", gan.latent_dim),
                      ("lr", gan.lr), ("alpha", gan.alpha),
                      ("lr_g", gan.lr_g), ("lr_d", gan.lr_d),
                      ("beta1", gan.beta1),
                      ("train_n", train_n),
                      ("batch_size", batch_size),
                      ("batches_per_epoch", batches_per_epoch),
                      ("epochs_done", epochs_done)):
        if data.get(key) != want:
            raise ValueError(f"mismatch: {key} is {data.get(key)!r}, "
                             f"this run wants {want!r}")
    if data.get("epoch") != epochs_done + 1:
        raise ValueError(f"epoch is {data.get('epoch')!r}, expected "
                         f"{epochs_done + 1}")
    batches_done = data.get("batches_done")
    if not isinstance(batches_done, int):
        raise ValueError("batches_done is not an int")
    if not 0 < batches_done < batches_per_epoch:
        raise ValueError(f"batches_done {batches_done} out of range "
                         f"for {batches_per_epoch} batches/epoch")
    idx = data.get("idx")
    if not isinstance(idx, list) or len(idx) != train_n:
        raise ValueError(f"idx length is "
                         f"{len(idx) if isinstance(idx, list) else '?'}, "
                         f"expected {train_n}")
    if len(data.get("d_losses", [])) != epochs_done:
        raise ValueError("d_losses length does not match epochs_done")
    if len(data.get("g_losses", [])) != epochs_done:
        raise ValueError("g_losses length does not match epochs_done")
    return {
        "epoch": data["epoch"],
        "batches_done": batches_done,
        "idx": list(idx),
        "d_sum": float(data["d_sum"]),
        "g_sum": float(data["g_sum"]),
        "batches": batches_done,
    }


def load_mid_checkpoint(path, gan, train_n, batch_size,
                        batches_per_epoch, epochs_done):
    """Load + validate a mid checkpoint file.

    Returns (gan, train_seconds, mid_state) with a freshly restored
    GAN, or raises ValueError / OSError / json.JSONDecodeError if the
    file is missing, corrupt or not for this run.
    """
    with open(path) as f:
        data = json.load(f)
    mid_state = _check_mid_data(data, gan, train_n, batch_size,
                                batches_per_epoch, epochs_done)
    restored = _gan_from_checkpoint_data(data)
    return restored, data["train_seconds"], mid_state


def try_load_mid_checkpoint(path, gan, train_n, batch_size,
                            batches_per_epoch, epochs_done):
    """Best-effort mid resume: try <path>, then <path>.bak.

    Returns (gan, train_seconds, mid_state) or None. Never raises:
    an unusable mid file is reported and ignored, and the caller
    falls back to the epoch boundary (or a fresh start).
    """
    for candidate in (path, path + ".bak"):
        if not os.path.exists(candidate):
            continue
        try:
            loaded = load_mid_checkpoint(candidate, gan, train_n,
                                         batch_size, batches_per_epoch,
                                         epochs_done)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            print(f"  mid checkpoint {candidate} ignored: {exc}")
            continue
        print(f"  mid checkpoint {candidate} accepted")
        return loaded
    return None


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _mean_pairwise(samples):
    total, count = 0.0, 0
    n = len(samples)
    for i in range(n):
        for j in range(i + 1, n):
            total += _cosine(samples[i], samples[j])
            count += 1
    return total / count if count else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(train_n=2000, epochs=3, batch_size=32, lr=2e-4, seed=42,
        latent_dim=100, n_samples=8, eval_n=200,
        g_steps=1, d_steps=1, label_smoothing=0.1,
        lr_g=None, lr_d=None, beta1=0.5,
        out_json=None, out_samples=None, save_weights=None,
        checkpoint=None, log_path=None, cnn_eval=False,
        mid_checkpoint=None,
        mid_interval=MID_CHECKPOINT_INTERVAL_BATCHES):
    for path, what in ((out_json, "results"), (out_samples, "samples"),
                       (save_weights, "weights"),
                       (checkpoint, "checkpoint"),
                       (mid_checkpoint, "mid checkpoint")):
        if path:
            _guard(path, what)
    print(f"DCGAN v4 (Radford et al., 2015)  matmul backend: "
          f"{matmul_backend()}")
    print(f"seed: {seed}  train_n: {train_n}  epochs: {epochs}  "
          f"batch: {batch_size}  lr_g: {lr_g or lr}  lr_d: {lr_d or lr}  "
          f"beta1: {beta1}  g_steps: {g_steps}  d_steps: {d_steps}  "
          f"label_smoothing: {label_smoothing}")
    x_train, y_train, x_test, y_test = run_gan.load_mnist_npz()
    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:eval_n]
    X = [x_train[i] for i in train_idx]

    # -- model / resume ------------------------------------------------------
    epochs_done = 0
    train_seconds = 0.0
    if checkpoint and os.path.exists(checkpoint):
        gan, epochs_done, train_seconds = load_checkpoint(checkpoint)
        print(f"  RESUMED from {checkpoint}: {epochs_done}/{epochs} epochs "
              f"done, {train_seconds:.0f}s trained so far")
        assert gan.latent_dim == latent_dim, "checkpoint config mismatch"
    else:
        gan = GANv4(latent_dim=latent_dim, seed=seed, lr=lr,
                    lr_g=lr_g, lr_d=lr_d, beta1=beta1)
    print(gan.summary())

    # -- mid-epoch resume: prefer the mid file when it is a valid resume
    #    point for this exact run (same config, next epoch, batch offset
    #    inside it). Otherwise fall back to the epoch boundary above --
    #    a missing/corrupt/stale mid file costs at most the partial
    #    epoch, never the run.
    batches_per_epoch = -(-train_n // batch_size)
    mid_state = None
    if mid_checkpoint:
        loaded = try_load_mid_checkpoint(
            mid_checkpoint, gan, train_n, batch_size,
            batches_per_epoch, epochs_done)
        if loaded is not None:
            gan, train_seconds, mid_state = loaded
            print(f"  RESUMED MID-EPOCH from {mid_checkpoint}: "
                  f"epoch {mid_state['epoch']}, "
                  f"{mid_state['batches_done']}/{batches_per_epoch} "
                  f"batches done")

    # -- training (one epoch at a time, checkpoint after each) ---------------
    log_f = open(log_path, "a") if log_path else None

    def after_epoch(epoch, g):
        nonlocal train_seconds
        if checkpoint:
            save_checkpoint(checkpoint, g, epoch, train_seconds)
        # The epoch is complete: the mid file describing it is stale.
        # (If the run dies between the epoch save and this delete, the
        # stale mid file is rejected on the next launch because its
        # epochs_done no longer matches -- see _check_mid_data.)
        if mid_checkpoint:
            for stale in (mid_checkpoint, mid_checkpoint + ".bak"):
                try:
                    os.remove(stale)
                except OSError:
                    pass
        if log_f:
            log_f.write(f"epoch {epoch} D {g.d_losses[-1]:.4f} "
                        f"G {g.g_losses[-1]:.4f}\n")
            log_f.flush()

    def after_batch(epoch, batches_done_in_epoch, g, state):
        # Mid-epoch save every mid_interval batches. The last batch of
        # an epoch is skipped: after_epoch saves the epoch checkpoint
        # right after it, which supersedes any mid state.
        # NOTE: train_seconds here is the value at launch, same
        # staleness as the epoch checkpoints (cosmetic only -- it is
        # printed and stored, never used for training math).
        if (mid_checkpoint and mid_interval
                and batches_done_in_epoch % mid_interval == 0
                and batches_done_in_epoch < batches_per_epoch):
            # epochs_done here must be epoch - 1, NOT the launch-time
            # epochs_done: that value goes stale the moment an epoch
            # completes inside this process, so a mid checkpoint saved
            # during a later epoch used to record the launch-time
            # count -- the next launch then rejected it ("mismatch:
            # epochs_done is ...") and the partial epoch was lost.
            # The mid file for epoch N always describes N-1 completed
            # epochs, by construction.
            save_mid_checkpoint(
                mid_checkpoint, g, epoch, batches_done_in_epoch,
                state["idx"], state["d_sum"], state["g_sum"],
                train_seconds, train_n, batch_size,
                batches_per_epoch, epoch - 1)

    t0 = time.time()
    if epochs_done < epochs:
        gan.train(X, epochs=epochs - epochs_done, batch_size=batch_size,
                  g_steps=g_steps, d_steps=d_steps,
                  label_smoothing=label_smoothing,
                  lr_g=lr_g, lr_d=lr_d, callback=after_epoch,
                  mid_state=mid_state, batch_callback=after_batch)
    train_seconds += time.time() - t0
    if log_f:
        log_f.close()
    print(f"training time: {train_seconds:.1f}s total "
          f"({train_seconds / max(1, train_n * epochs):.3f}s/sample-epoch)")

    # -- evaluation ----------------------------------------------------------
    print("evaluating...")
    eval_rng = random.Random(seed + 777)
    fakes = [gan.generate(gan.sample_noise(1)[0]) for _ in range(eval_n)]
    reals = [run_gan.scale_to_tanh(x_test[i]) for i in test_idx]
    p_real = [gan.discriminate(x) for x in reals]
    p_fake = [gan.discriminate(x) for x in fakes]
    frac_fake_real = sum(1 for p in p_fake if p > 0.5) / len(p_fake)
    frac_real_real = sum(1 for p in p_real if p > 0.5) / len(p_real)
    cos_fake = _mean_pairwise(fakes[:20])
    cos_real = _mean_pairwise(reals[:20])
    print(f"  D mean P(real) on real: {sum(p_real) / len(p_real):.4f}")
    print(f"  D mean P(real) on fake: {sum(p_fake) / len(p_fake):.4f}")
    print(f"  fraction fake called real: {frac_fake_real:.2f}  "
          f"fraction real called real: {frac_real_real:.2f}")
    print(f"  mean pairwise cosine fake: {cos_fake:.4f}  "
          f"real: {cos_real:.4f}")

    cnn_stats = None
    if cnn_eval:
        net = verify_gan_v2.load_cnn()
        cnn_stats = verify_gan_v2.cnn_score(net, fakes)
        print(f"  CNN recognizer on {eval_n} fakes: "
              f"hist={cnn_stats['predicted_class_histogram']}  "
              f"mean top-1 conf={cnn_stats['mean_top1_confidence']:.3f}")

    # -- samples -------------------------------------------------------------
    sample_imgs = [gan.generate(gan.sample_noise(1)[0])
                   for _ in range(n_samples)]
    if out_samples:
        with open(out_samples, "w") as f:
            f.write("DCGAN v4 generated samples (tanh [-1, 1], ASCII art)\n")
            f.write(f"train_n={train_n} epochs={epochs} "
                    f"D loss {gan.d_losses[-1]:.4f} "
                    f"G loss {gan.g_losses[-1]:.4f}\n\n")
            for k, img in enumerate(sample_imgs):
                f.write(f"--- sample {k + 1} ---\n")
                f.write(run_gan.render_ascii(img) + "\n\n")
            f.write("--- real MNIST sample (for comparison) ---\n")
            f.write(run_gan.render_ascii(reals[0]) + "\n")

    if save_weights:
        gan.save_weights(save_weights)
        print(f"weights saved: {save_weights}")

    results = {
        "model": "DCGAN (Radford et al., 2015)",
        "dataset": "MNIST",
        "source_url": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        "source_file": "data/mnist.npz",
        "full_dataset": {"train": 60000, "test": 10000,
                         "image_size": "28x28"},
        "seed": seed,
        "architecture": {
            "generator": [
                "z(100) -> Dense 1568 (LeakyReLU 0.2) -> 32x7x7",
                "upsample x2 -> 32x14x14",
                "Conv 32->16 3x3 same (LeakyReLU 0.2)",
                "upsample x2 -> 16x28x28",
                "Conv 16->8 3x3 same (LeakyReLU 0.2)",
                "Conv 8->1 3x3 same -> tanh",
            ],
            "discriminator": [
                "Conv 1->16 3x3 stride 2 same (LeakyReLU 0.2)",
                "Conv 16->32 3x3 stride 2 same (LeakyReLU 0.2)",
                "flatten 1568 -> Dense 1 (sigmoid)",
            ],
            "loss": "binary cross-entropy",
            "optimizer": (f"Adam beta1={beta1} "
                          f"lr_g={lr_g or lr} lr_d={lr_d or lr}"),
            "matmul_backend": matmul_backend(),
        },
        "train_subset": train_n,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_g": lr_g or lr,
        "lr_d": lr_d or lr,
        "beta1": beta1,
        "g_steps": g_steps,
        "d_steps": d_steps,
        "label_smoothing": label_smoothing,
        "latent_dim": latent_dim,
        "generator_parameters": gan.generator.num_parameters(),
        "discriminator_parameters": gan.discriminator.num_parameters(),
        "total_parameters": gan.num_parameters(),
        "d_losses_per_epoch": list(gan.d_losses),
        "g_losses_per_epoch": list(gan.g_losses),
        "final_d_loss": gan.d_losses[-1],
        "final_g_loss": gan.g_losses[-1],
        "discriminator_mean_p_real_on_real": sum(p_real) / len(p_real),
        "discriminator_mean_p_real_on_generated": sum(p_fake) / len(p_fake),
        "fraction_generated_called_real": frac_fake_real,
        "fraction_real_called_real": frac_real_real,
        "mean_pairwise_cosine_generated": cos_fake,
        "mean_pairwise_cosine_real": cos_real,
        "cnn_recognizer": cnn_stats,
        "eval_n": eval_n,
        "training_time_seconds": train_seconds,
        "weights_file": (os.path.relpath(save_weights, REPO_ROOT)
                         if save_weights else None),
        "samples_file": (os.path.relpath(out_samples, REPO_ROOT)
                         if out_samples else None),
    }
    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=1)
        print(f"results written: {out_json}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-g", type=float, default=None)
    ap.add_argument("--lr-d", type=float, default=None)
    ap.add_argument("--beta1", type=float, default=0.5)
    ap.add_argument("--g-steps", type=int, default=1)
    ap.add_argument("--d-steps", type=int, default=1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json",
                    default=os.path.join(BENCH_DIR, "gan_v4_results.json"))
    ap.add_argument("--out-samples",
                    default=os.path.join(EXAMPLES_DIR, "gan_v4_samples.txt"))
    ap.add_argument("--save-weights",
                    default=os.path.join(DATA_DIR, "gan_v4_model.json"))
    ap.add_argument("--checkpoint",
                    default=os.path.join(DATA_DIR, "gan_v4_checkpoint.json"))
    ap.add_argument("--mid-checkpoint",
                    default=os.path.join(DATA_DIR,
                                         "gan_v4_checkpoint_mid.json"))
    ap.add_argument("--mid-interval", type=int,
                    default=MID_CHECKPOINT_INTERVAL_BATCHES)
    ap.add_argument("--log",
                    default=os.path.join(BENCH_DIR, "gan_v4.log"))
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--cnn-eval", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 200 images, 1 epoch, no CNN eval")
    args = ap.parse_args()
    if args.quick:
        args.train_n = 200
        args.epochs = 1
        args.cnn_eval = False
    run(train_n=args.train_n, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        g_steps=args.g_steps, d_steps=args.d_steps,
        label_smoothing=args.label_smoothing,
        lr_g=args.lr_g, lr_d=args.lr_d, beta1=args.beta1,
        out_json=args.out_json, out_samples=args.out_samples,
        save_weights=args.save_weights, checkpoint=args.checkpoint,
        log_path=args.log, eval_n=args.eval_n, cnn_eval=args.cnn_eval,
        mid_checkpoint=args.mid_checkpoint,
        mid_interval=args.mid_interval)


if __name__ == "__main__":
    main()
