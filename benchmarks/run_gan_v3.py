#!/usr/bin/env python3
"""
run_gan_v3.py -- conditional GAN v3 benchmark, restart-proof edition.

Same pipeline shape as benchmarks/run_gan_v2.py (same MNIST
selection, same held-out eval, same results-JSON / ASCII samples /
weights formats), but training the conditional GAN from src/gan_v3.py:
the generator and discriminator both see the digit class label
(one-hot), so the generator is forced to draw the requested digit
and the demo can ask for a chosen digit.

Training proceeds ONE EPOCH AT A TIME and after every epoch a full
checkpoint is written (weights + Adam moments + rng state + losses +
train time). A runtime restart therefore loses at most the epoch in
progress; relaunch with the same arguments to resume. The resumed
trajectory is bit-identical to an uninterrupted run (same guarantee
as run_gan_v2.py -- weights, Adam state AND rng state are all
restored; see tests/test_gan_v3.py).

Memory: MNIST is loaded as BYTES rows (one 784-byte object per
image, ~47 MB for 60,000), not lists of Python ints (~380 MB) --
the shared VM is short on free memory and the v2 loader's int
lists are the single biggest allocation in the pipeline. Training
scales each batch to [-1, 1] on the fly.

OUTPUTS -- v3 files only, never the shipped v1/v2 files. The driver
refuses to write to any protected v1/v2 path (see PROTECTED_PATHS):
    --out-json      benchmarks/gan_v3_results.json
    --out-samples   examples/gan_v3_samples.txt
    --save-weights  data/gan_v3_model.json
    --checkpoint    data/gan_v3_checkpoint.json
    --log           benchmarks/gan_v3.log  (one line per epoch)

Usage (small experiments -- prove conditioning first):
    python3 benchmarks/run_gan_v3.py --train-n 5000 --epochs 3 \\
        --batch-size 128 --g-steps 3 --label-smoothing 0.1 \\
        --lr-g 3e-4 --lr-d 1e-4 --md-mode none --cnn-eval \\
        --out-json benchmarks/gan_v3_experiments/E1_none.json \\
        --out-samples benchmarks/gan_v3_experiments/E1_none.txt \\
        --save-weights benchmarks/gan_v3_experiments/E1_none_weights.json \\
        --checkpoint benchmarks/gan_v3_experiments/E1_none_ckpt.json \\
        --log benchmarks/gan_v3_experiments/E1_none.log
Usage (full run -- winner config from the small experiments):
    python3 benchmarks/run_gan_v3.py --train-n 60000 --epochs 10 \\
        --batch-size 128 --g-steps 3 --label-smoothing 0.1 \\
        --lr-g 3e-4 --lr-d 1e-4 --md-mode stddev --cnn-eval
Relaunch with the same arguments after a restart to resume.
"""

import argparse
import json
import os
import random
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "tools"))
import run_gan  # noqa: E402  (reuses MNIST download, scaling, rendering)
from gan_v3 import GANv3, matmul_backend  # noqa: E402
import verify_gan_v2  # noqa: E402  (diversity + CNN loader)
import verify_gan_v3  # noqa: E402  (conditional eval)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")

CHECKPOINT_FORMAT = "gan-v3-checkpoint-v1"

# Shipped v1/v2 files this driver must NEVER overwrite (the save
# guards exist because a --quick run once overwrote full-run files).
PROTECTED_PATHS = {
    "data/gan_model.json",
    "data/gan_final_checkpoint.json",
    "data/gan_A_weights.json",
    "data/gan_B_weights.json",
    "data/gan_baseline_weights.json",
    "data/gan_v2_model.json",
    "data/gan_v2_checkpoint.json",
    "benchmarks/gan_results.json",
    "benchmarks/gan_final.json",
    "benchmarks/gan_v2_results.json",
    "benchmarks/gan_v2.log",
    "examples/gan_samples.txt",
    "examples/gan_samples_final.txt",
    "examples/gan_samples_A.txt",
    "examples/gan_samples_B.txt",
    "examples/gan_samples_baseline.txt",
    "examples/gan_v2_samples.txt",
}


def _guard(path, what):
    """Refuse to write to a protected v1/v2 file."""
    ap = os.path.abspath(path)
    rel = os.path.relpath(ap, REPO_ROOT)
    if rel in PROTECTED_PATHS:
        raise SystemExit(
            f"run_gan_v3: refusing to write {what} to protected file "
            f"{rel} -- v3 outputs go to gan_v3_* files only")


def load_mnist_bytes(path=None):
    """-> (x_train, y_train, x_test, y_test); images are 784-BYTE rows.

    Same .npy reader as run_gan.load_mnist_npz, but the rows stay
    bytes objects (~47 MB for 60,000 train images) instead of lists
    of Python ints (~380 MB) -- the shared VM is short on memory.
    Bytes rows index and iterate exactly like int lists, so the
    training code (which scales each batch on the fly) is unchanged.
    """
    path = path or run_gan.MNIST_NPZ
    with zipfile.ZipFile(path) as zf:
        (n_tr, h, w), x_tr = run_gan.read_npy(zf, "x_train.npy")
        (n_te, h2, w2), x_te = run_gan.read_npy(zf, "x_test.npy")
        _, y_tr = run_gan.read_npy(zf, "y_train.npy")
        _, y_te = run_gan.read_npy(zf, "y_test.npy")
    assert (h, w) == (28, 28) == (h2, w2)
    x_train = [x_tr[i * 784:(i + 1) * 784] for i in range(n_tr)]
    x_test = [x_te[i * 784:(i + 1) * 784] for i in range(n_te)]
    return x_train, list(y_tr), x_test, list(y_te)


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
            f"fc{i + 1}": layer_dict(layer, layer.in_size,
                                    layer.out_size)
            for i, layer in enumerate(gan.generator.fcs)
        },
        "discriminator": {
            "fc1": layer_dict(gan.discriminator.fc1,
                              gan.discriminator.in_dim,
                              gan.hidden_dim),
            "fc2": layer_dict(gan.discriminator.fc2,
                              gan.discriminator.feat_dim, 1),
        },
    }
    if gan.discriminator.md is not None:
        d["minibatch_T"] = list(gan.discriminator.md.W)
    if gan.discriminator.fc_cls is not None:
        layer = gan.discriminator.fc_cls
        d["classifier"] = {
            "W": [layer.W[i * gan.hidden_dim:(i + 1) * gan.hidden_dim]
                  for i in range(gan.num_classes)],
            "b": list(layer.b),
        }
    return d


def _weights_restore(gan, saved):
    def restore_layer(layer, saved_layer, in_size, out_size):
        layer.W = [w for row in saved_layer["W"] for w in row]
        layer.b = list(saved_layer["b"])
        assert len(layer.W) == out_size * in_size
        assert len(layer.b) == out_size
        layer.mark_dirty()
    for i, layer in enumerate(gan.generator.fcs):
        restore_layer(layer, saved["generator"][f"fc{i + 1}"],
                      layer.in_size, layer.out_size)
    restore_layer(gan.discriminator.fc1, saved["discriminator"]["fc1"],
                  gan.discriminator.in_dim, gan.hidden_dim)
    restore_layer(gan.discriminator.fc2, saved["discriminator"]["fc2"],
                  gan.discriminator.feat_dim, 1)
    if gan.discriminator.md is not None:
        gan.discriminator.md.W = list(saved["minibatch_T"])
    if gan.discriminator.fc_cls is not None:
        saved_cls = saved["classifier"]
        layer = gan.discriminator.fc_cls
        layer.W = [w for row in saved_cls["W"] for w in row]
        layer.b = list(saved_cls["b"])
        assert len(layer.W) == layer.out_size * layer.in_size
        assert len(layer.b) == layer.out_size
        layer.mark_dirty()


def save_checkpoint(path, gan, epochs_done, train_seconds):
    """Write the full resumable state (atomic: tmp file + rename)."""
    rng_state = gan.rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "latent_dim": gan.latent_dim,
        "num_classes": gan.num_classes,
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
        "label_scale": gan.label_scale,
        "hidden_dims_g": list(gan.hidden_dims_g),
        "acgan": gan.acgan,
        "cls_lambda": gan.cls_lambda,
        "lr_cls": gan.lr_cls,
        "epochs_done": epochs_done,
        "train_seconds": train_seconds,
        "d_losses": list(gan.d_losses),
        "g_losses": list(gan.g_losses),
        "cls_losses": list(gan.cls_losses),
        "cls_losses_g": list(gan.cls_losses_g),
        "weights": _weights_dict(gan),
        "adam_g": gan.opt_g.snapshot(gan.generator.adam_pairs()),
        "adam_d": gan.opt_d.snapshot(gan.discriminator.adam_pairs_bce()),
        "adam_cls": gan.opt_cls.snapshot(gan.discriminator.adam_pairs_cls()),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    return path


def load_checkpoint(path):
    """Rebuild a GANv3 + progress counters from a checkpoint file."""
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    gan = GANv3(latent_dim=data["latent_dim"],
                num_classes=data.get("num_classes", 10),
                hidden_dim=data["hidden_dim"],
                image_dim=data["image_dim"], seed=data["seed"],
                lr=data["lr"], alpha=data["alpha"],
                lr_g=data["lr_g"], lr_d=data["lr_d"],
                md_mode=data.get("md_mode", "none"),
                md_kernels=data.get("md_kernels", 8),
                md_dim=data.get("md_dim", 5),
                label_scale=data.get("label_scale", 1.0),
                acgan=data.get("acgan", False),
                cls_lambda=data.get("cls_lambda", 1.0),
                lr_cls=data.get("lr_cls", 1e-3),
                hidden_dims_g=tuple(data.get("hidden_dims_g", [256])))
    _weights_restore(gan, data["weights"])
    gan.opt_g.restore(gan.generator.adam_pairs(), data["adam_g"])
    gan.opt_d.restore(gan.discriminator.adam_pairs_bce(), data["adam_d"])
    if data.get("acgan"):
        gan.opt_cls.restore(gan.discriminator.adam_pairs_cls(),
                            data["adam_cls"])
    rng_state = data["rng_state"]
    gan.rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    gan.d_losses = list(data["d_losses"])
    gan.g_losses = list(data["g_losses"])
    gan.cls_losses = list(data.get("cls_losses", []))
    gan.cls_losses_g = list(data.get("cls_losses_g", []))
    return gan, data["epochs_done"], data["train_seconds"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(train_n=60000, epochs=10, batch_size=128, lr=2e-4, seed=42,
        latent_dim=100, num_classes=10, hidden_dim=256, n_samples=8,
        eval_n=200, g_steps=3, d_steps=1, label_smoothing=0.1,
        lr_g=3e-4, lr_d=1e-4, md_mode="none", md_kernels=8, md_dim=5,
        label_scale=1.0, acgan=False, cls_lambda=1.0, lr_cls=1e-3,
        hidden_dims_g=(256,),
        out_json=None, out_samples=None, save_weights=None,
        checkpoint=None, log_path=None, cnn_eval=False, per_class=20):
    for path, what in ((out_json, "results"), (out_samples, "samples"),
                       (save_weights, "weights"), (checkpoint, "checkpoint"),
                       (log_path, "log")):
        if path:
            _guard(path, what)
    t_start = time.time()
    print("=" * 64)
    print("GAN v3 benchmark (resumable, conditional) -- MNIST, from scratch")
    print(f"seed: {seed}  checkpoint: {checkpoint}  "
          f"matmul: {matmul_backend()}")
    print("=" * 64)

    # -- data (same selection as run_gan / verify_gan_v3) ------------------
    print("\n[1/4] data")
    print(f"  source URL: {run_gan.MNIST_URL}")
    run_gan.download_mnist()
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_mnist_bytes()
    print(f"  loaded: {len(x_train)} train / {len(x_test)} test images "
          f"({time.time() - t0:.1f}s, bytes rows)")
    rng = random.Random(seed)
    train_idx = list(range(len(x_train)))
    rng.shuffle(train_idx)
    train_idx = train_idx[:train_n]
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:eval_n]
    # Keep only what training + eval need: raw bytes rows (training
    # scales each batch on the fly) and the held-out test images.
    Xtr = [x_train[i] for i in train_idx]
    ytr = [y_train[i] for i in train_idx]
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
            and gan.md_dim == md_dim, "checkpoint md config mismatch"
        assert gan.label_scale == label_scale, \
            "checkpoint label_scale mismatch"
        assert gan.acgan == acgan and gan.cls_lambda == cls_lambda \
            and gan.lr_cls == lr_cls, "checkpoint acgan config mismatch"
        assert tuple(gan.hidden_dims_g) == tuple(hidden_dims_g), \
            "checkpoint hidden_dims_g mismatch"
        assert gan.lr_g == (lr if lr_g is None else lr_g) \
            and gan.lr_d == (lr if lr_d is None else lr_d), \
            "checkpoint lr mismatch"
    else:
        gan = GANv3(latent_dim=latent_dim, num_classes=num_classes,
                    hidden_dim=hidden_dim, image_dim=784, seed=seed,
                    lr=lr, lr_g=lr_g, lr_d=lr_d, md_mode=md_mode,
                    md_kernels=md_kernels, md_dim=md_dim,
                    label_scale=label_scale, acgan=acgan,
                    cls_lambda=cls_lambda, lr_cls=lr_cls,
                    hidden_dims_g=hidden_dims_g)
        epochs_done = 0
        print("  fresh GANv3 (no checkpoint found)")
    print(gan.summary())
    print(f"  epochs={epochs}  batch_size={batch_size}  "
          f"train_n={train_n}  ({train_n * epochs} samples total)")
    print(f"  g_steps={g_steps}  d_steps={d_steps}  "
          f"label_smoothing={label_smoothing}  "
          f"lr_g={gan.lr_g}  lr_d={gan.lr_d}  md_mode={md_mode} "
          f"md_kernels={md_kernels} md_dim={md_dim} "
          f"label_scale={label_scale}  acgan={acgan} "
          f"cls_lambda={cls_lambda} lr_cls={lr_cls} "
          f"hidden_dims_g={hidden_dims_g}")

    # -- train, one epoch at a time, checkpoint after each ------------------
    print("\n[3/4] training (checkpoint after every epoch)")
    for epoch_no in range(epochs_done + 1, epochs + 1):
        t0 = time.time()
        gan.train(Xtr, ytr, epochs=1, batch_size=batch_size, verbose=True,
                  g_steps=g_steps, d_steps=d_steps,
                  label_smoothing=label_smoothing, lr_g=lr_g, lr_d=lr_d,
                  scaled=False)
        dt = time.time() - t0
        train_seconds += dt
        line = (f"epoch {epoch_no}/{epochs}  D loss {gan.d_losses[-1]:.4f}  "
                f"G loss {gan.g_losses[-1]:.4f}  " +
                (f"CLS loss {gan.cls_losses[-1]:.4f} "
                 f"(G side {gan.cls_losses_g[-1]:.4f})  "
                 if gan.acgan else "") +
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
    cls_losses, cls_losses_g = gan.cls_losses, gan.cls_losses_g
    print(f"  training took {train_seconds:.1f}s "
          f"({train_seconds / (epochs * len(Xtr)) * 1000:.0f} ms/sample, "
          f"{train_seconds / epochs:.0f}s/epoch)")

    # -- evaluate (same held-out set as verify_gan_v3) -----------------------
    print("\n[4/4] evaluation (measured, not estimated)")
    t0 = time.time()
    metrics, fakes, _fake_labels = verify_gan_v3.evaluate(
        gan, Xte, yte, eval_n)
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
    cls_acc = None
    if gan.acgan:
        correct = 0
        for x, y in zip(Xte, yte):
            probs = gan.classify(x)
            if max(range(10), key=lambda i: probs[i]) == y:
                correct += 1
        cls_acc = correct / len(Xte)
        print(f"  AC-GAN classifier head on {len(Xte)} real test images: "
              f"{correct}/{len(Xte)} = {cls_acc * 100:.1f}% "
              f"(chance 10%; the head must learn shapes for G to get "
              f"a shape signal)")
    cnn_stats = None
    if cnn_eval:
        net = verify_gan_v2.load_cnn()
        cnn_stats = verify_gan_v3.cnn_score_conditional(
            net, gan, per_class=per_class)
        print(f"  CNN digit recognizer, per requested digit "
              f"({per_class} samples each, chance = 10%):")
        for c in range(10):
            s = cnn_stats["per_class"][c]
            print(f"    digit {c}: {s['correct']}/{s['n']} read as {c} "
                  f"({s['accuracy'] * 100:.0f}%, "
                  f"conf {s['mean_top1_confidence']:.2f})")
        print(f"  OVERALL conditional accuracy: "
              f"{cnn_stats['overall_conditional_accuracy'] * 100:.1f}%")
        print(f"  largest predicted class share: "
              f"{cnn_stats['largest_predicted_class_share'] * 100:.0f}%")
        print(f"  evaluation took {time.time() - t0:.1f}s")

    # -- samples: ASCII art, one per requested digit (same noise) -----------
    z_fixed = gan.sample_noise(1)
    cond_samples = [(c, gan.generate(z_fixed, c)) for c in range(10)]
    Z = gan.sample_noise(n_samples)
    rand_labels = gan.sample_labels(n_samples)
    rand_samples = [(rand_labels[i],
                     gan.generate(Z[i * gan.latent_dim:(i + 1) * gan.latent_dim],
                                  rand_labels[i]))
                    for i in range(n_samples)]
    sample_lines = []
    sample_lines.append("=" * 64)
    sample_lines.append("Conditional GAN v3 on MNIST -- generated samples "
                        "(ASCII art)")
    sample_lines.append(f"seed={seed}  train_n={train_n}  epochs={epochs}  "
                        f"batch_size={batch_size}  lr={lr}")
    sample_lines.append(f"g_steps={g_steps}  d_steps={d_steps}  "
                        f"label_smoothing={label_smoothing}  "
                        f"lr_g={gan.lr_g}  lr_d={gan.lr_d}")
    sample_lines.append(f"md_mode={md_mode} label_scale={label_scale} "
                      f"acgan={acgan} cls_lambda={cls_lambda} "
                      f"lr_cls={lr_cls} hidden_dims_g={hidden_dims_g}")
    sample_lines.append(f"D losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in d_losses))
    sample_lines.append(f"G losses per epoch: "
                        + ", ".join(f"{v:.4f}" for v in g_losses))
    if gan.acgan:
        sample_lines.append(f"CLS losses per epoch (D side): "
                            + ", ".join(f"{v:.4f}" for v in cls_losses))
        sample_lines.append(f"CLS losses per epoch (G side): "
                            + ", ".join(f"{v:.4f}" for v in cls_losses_g))
        sample_lines.append(f"classifier head on real test images: "
                            f"{cls_acc * 100:.1f}%" if cls_acc is not None else
                            "classifier head: not evaluated")
    sample_lines.append(f"D mean P(real): real images {d_real_mean:.3f}, "
                        f"generated images {d_fake_mean:.3f}")
    sample_lines.append(f"mean pairwise cosine similarity: generated "
                        f"{fake_sim:.3f} vs real {real_sim:.3f}")
    if cnn_stats is not None:
        sample_lines.append(
            "CNN conditional accuracy: "
            f"{cnn_stats['overall_conditional_accuracy'] * 100:.1f}% "
            f"({per_class} samples per requested digit); per digit: " +
            ", ".join(f"{c}:{cnn_stats['per_class'][c]['correct']}/"
                      f"{per_class}"
                      for c in range(10)))
    sample_lines.append("Each block is one generated 28x28 image, values in")
    sample_lines.append("[-1, 1] rendered as ' .:-=+*#%@' (darker = brighter).")
    sample_lines.append("The first 10 blocks share ONE noise vector -- only")
    sample_lines.append("the requested digit changes -- so they show whether")
    sample_lines.append("the label actually controls what is drawn.")
    sample_lines.append("=" * 64)
    for c, img in cond_samples:
        sample_lines.append(f"\n--- requested digit {c} "
                            f"(D says P(real|{c}) = "
                            f"{gan.discriminate(img, c):.3f}) ---")
        sample_lines.append(run_gan.render_ascii(img))
    sample_lines.append("\n" + "=" * 64)
    sample_lines.append("Random-label samples (fresh noise each)")
    sample_lines.append("=" * 64)
    for c, img in rand_samples:
        sample_lines.append(f"\n--- requested digit {c} "
                            f"(D says P(real|{c}) = "
                            f"{gan.discriminate(img, c):.3f}) ---")
        sample_lines.append(run_gan.render_ascii(img))
    sample_lines.append("\n" + "=" * 64)
    sample_lines.append("For comparison: two REAL MNIST test images, same "
                        "rendering")
    sample_lines.append("=" * 64)
    for i, x in enumerate(Xte[:2]):
        sample_lines.append(f"\n--- real test image {i + 1} "
                            f"(true label {yte[i]}, "
                            f"D says P(real|{yte[i]}) = "
                            f"{gan.discriminate(x, yte[i]):.3f}) ---")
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
        "model": "GAN v3 (conditional, Mirza & Osindero 2014)",
        "dataset": "MNIST",
        "source_url": run_gan.MNIST_URL,
        "source_file": "data/mnist.npz",
        "full_dataset": {"train": 60000, "test": 10000,
                         "image_size": "28x28"},
        "seed": seed,
        "architecture": {
            "generator": [latent_dim, num_classes, list(hidden_dims_g), 784],
            "generator_activations": ["leaky_relu(0.2)", "tanh"],
            "discriminator": [784, num_classes, hidden_dim,
                              gan.discriminator.feat_dim, 1],
            "discriminator_activations": ["leaky_relu(0.2)", "sigmoid"],
            "conditioning": "one-hot label concatenated to the "
                            "generator input (z + y) and to the "
                            "discriminator input (image + y)",
            "minibatch_features": {"md_mode": md_mode,
                                   "md_kernels": md_kernels,
                                   "md_dim": md_dim},
            "loss": "binary cross-entropy",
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
        "label_scale": label_scale,
        "hidden_dims_g": list(hidden_dims_g),
        "latent_dim": latent_dim,
        "num_classes": num_classes,
        "hidden_dim": hidden_dim,
        "preprocessing": "pixels scaled to [-1, 1] (tanh range), "
                         "per batch on the fly; images kept as bytes "
                         "rows in memory",
        "generator_parameters": gan.generator.num_parameters(),
        "discriminator_parameters": gan.discriminator.num_parameters(),
        "total_parameters": gan.num_parameters(),
        "d_losses_per_epoch": d_losses,
        "g_losses_per_epoch": g_losses,
        "cls_losses_per_epoch": cls_losses,
        "cls_losses_g_per_epoch": cls_losses_g,
        "acgan": acgan,
        "cls_lambda": cls_lambda,
        "lr_cls": lr_cls,
        "classifier_accuracy_on_real_test": cls_acc,
        "final_d_loss": d_losses[-1],
        "final_g_loss": g_losses[-1],
        "final_cls_loss": cls_losses[-1] if cls_losses else 0.0,
        "final_cls_loss_g": cls_losses_g[-1] if cls_losses_g else 0.0,
        "discriminator_mean_p_real_on_real": d_real_mean,
        "discriminator_mean_p_real_on_generated": d_fake_mean,
        "fraction_generated_called_real": fake_called_real,
        "fraction_real_called_real": real_called_real,
        "mean_pairwise_cosine_generated": fake_sim,
        "mean_pairwise_cosine_real": real_sim,
        "cnn_conditional": cnn_stats,
        "eval_n": eval_n,
        "per_class_n": per_class if cnn_eval else None,
        "training_time_seconds": round(train_seconds, 2),
        "total_time_seconds": round(total_time, 2),
        "seconds_per_epoch": round(train_seconds / epochs, 1),
        "ms_per_sample": round(train_seconds / (epochs * len(Xtr)) * 1000, 1),
        "samples_file": run_gan._display_path(out_samples),
        "samples_note": "ASCII-art rendering of real generator outputs; "
                        "the first 10 share one noise vector and differ "
                        "only in the requested digit. No PNG produced.",
        "weights_file": (run_gan._display_path(save_weights)
                         if save_weights else None),
        "log_file": (run_gan._display_path(log_path) if log_path else None),
        "checkpoint_file": (run_gan._display_path(checkpoint)
                            if checkpoint else None),
        "resume_note": ("Trained with run_gan_v3.py: one epoch at a time "
                        "with a full checkpoint (weights + Adam moments "
                        "+ rng state) after every epoch. The resumed "
                        "trajectory is bit-identical to an uninterrupted "
                        "run (see tests/test_gan_v3.py)."),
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
          + (f"CNN cond acc="
             f"{cnn_stats['overall_conditional_accuracy'] * 100:.1f}%  |  "
             if cnn_stats else "")
          + f"{train_seconds:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Conditional GAN v3 benchmark, resumable across restarts")
    ap.add_argument("--train-n", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--g-steps", type=int, default=3)
    ap.add_argument("--d-steps", type=int, default=1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--lr-g", type=float, default=3e-4)
    ap.add_argument("--lr-d", type=float, default=1e-4)
    ap.add_argument("--md-mode", default="none",
                    choices=["none", "md", "stddev", "md+stddev"])
    ap.add_argument("--md-kernels", type=int, default=8)
    ap.add_argument("--md-dim", type=int, default=5)
    ap.add_argument("--label-scale", type=float, default=1.0)
    ap.add_argument("--acgan", action="store_true",
                    help="auxiliary classifier head on D (Odena et al. 2017)")
    ap.add_argument("--cls-lambda", type=float, default=1.0)
    ap.add_argument("--lr-cls", type=float, default=1e-3,
                    help="Adam lr for the classifier head only")
    ap.add_argument("--hidden-dims-g", default="256",
                    help="generator hidden widths, comma-separated "
                         "(e.g. 512,512 for the deeper/wider generator)")
    ap.add_argument("--out-json", default=os.path.join(
        BENCH_DIR, "gan_v3_results.json"))
    ap.add_argument("--out-samples", default=os.path.join(
        EXAMPLES_DIR, "gan_v3_samples.txt"))
    ap.add_argument("--save-weights", default=os.path.join(
        DATA_DIR, "gan_v3_model.json"))
    ap.add_argument("--checkpoint", default=os.path.join(
        DATA_DIR, "gan_v3_checkpoint.json"))
    ap.add_argument("--log", default=os.path.join(
        BENCH_DIR, "gan_v3.log"))
    ap.add_argument("--cnn-eval", action="store_true",
                    help="score generated images with the CNN recognizer, "
                         "per requested digit")
    ap.add_argument("--per-class", type=int, default=20,
                    help="generated samples per requested digit for the "
                         "CNN conditional eval")
    args = ap.parse_args()
    run(train_n=args.train_n, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        n_samples=args.n_samples, eval_n=args.eval_n,
        g_steps=args.g_steps, d_steps=args.d_steps,
        label_smoothing=args.label_smoothing, lr_g=args.lr_g,
        lr_d=args.lr_d, md_mode=args.md_mode,
        md_kernels=args.md_kernels, md_dim=args.md_dim,
        label_scale=args.label_scale, acgan=args.acgan,
        cls_lambda=args.cls_lambda, lr_cls=args.lr_cls,
        hidden_dims_g=tuple(int(v) for v in args.hidden_dims_g.split(",")),
        out_json=args.out_json, out_samples=args.out_samples,
        save_weights=args.save_weights, checkpoint=args.checkpoint,
        log_path=args.log, cnn_eval=args.cnn_eval,
        per_class=args.per_class)


if __name__ == "__main__":
    main()
