"""
run_gan.py -- vanilla GAN benchmark on MNIST (from-scratch, stdlib only).

    python3 benchmarks/run_gan.py              # default: 300 images, 2 epochs
    python3 benchmarks/run_gan.py --quick      # smoke run: 100 images, 1 epoch
    python3 benchmarks/run_gan.py --train-n 500 --epochs 3

Balance knobs (all default to the original behaviour, so an old
command line reproduces the old run exactly):

    --g-steps N --d-steps N        G / D steps per batch (default 1 each)
    --label-smoothing S            D-step real target becomes 1 - S
                                   (G-step fool target stays 1.0)
    --lr-g R --lr-d R              per-network Adam rates (default: --lr)
    --out-json PATH --out-samples PATH
                                   where to write results / ASCII samples
    --save-weights PATH            save trained G+D weights as JSON
                                   (format documented in src/gan.py,
                                   GAN.save_weights)

What it does
------------
1. Loads MNIST from data/mnist.npz (already on disk; downloads it from
   the official tf-keras-datasets mirror if it is missing) with the
   same minimal pure-Python .npy reader as benchmarks/run_mnist.py.
2. Scales pixels to [-1, 1] to match the generator's tanh output.
3. Trains the vanilla GAN from src/gan.py (100 -> 256 -> 784 tanh
   generator, 784 -> 256 -> 1 sigmoid discriminator, BCE loss,
   Adam lr 2e-4, alternating D/G steps).
4. Prints the REAL per-epoch D/G loss curves, measures how well the
   discriminator separates real from generated images, and saves:
     benchmarks/gan_results_10ep.json -- config, seed, loss curves,
       wall-clock (the final 12-epoch record lives in
       benchmarks/gan_results.json, written by run_gan_resumable.py --
       this script must never overwrite it)
     examples/gan_samples.txt    -- generated 28x28 images as ASCII art
                                    (plus two real images for comparison)

Why the subset is small
-----------------------
Pure-Python training costs about 2.7M multiply-adds per sample
(three discriminator passes and two generator passes per image),
measured at roughly 0.5-0.6 s per sample on this shared machine --
so 2,000 images x 3 epochs would take about an hour, not minutes.
The default (300 images, 2 epochs = 600 samples) finishes in a few
minutes and still shows real GAN dynamics: the loss curves and the
samples are measured, not staged. Use --train-n / --epochs for a
longer run when the machine is free.

Deterministic: fixed seed (42) everywhere; the seed is printed.
"""

import argparse
import ast
import json
import math
import os
import random
import struct
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
from gan import GAN  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.join(REPO_ROOT, "examples")

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_NPZ = os.path.join(DATA_DIR, "mnist.npz")
RESULTS_JSON = os.path.join(BENCH_DIR, "gan_results_10ep.json")
SAMPLES_TXT = os.path.join(EXAMPLES_DIR, "gan_samples.txt")

SEED = 42
DEFAULTS = dict(train_n=300, epochs=2, batch_size=32, lr=2e-4,
                latent_dim=100, hidden_dim=256, n_samples=8,
                eval_n=200, g_steps=1, d_steps=1, label_smoothing=0.0,
                lr_g=None, lr_d=None)


# ---------------------------------------------------------------------------
# MNIST loading -- minimal .npy reader (stdlib only), as in run_mnist.py
# ---------------------------------------------------------------------------

def download_mnist(url=MNIST_URL, dest=MNIST_NPZ):
    """Fetch the .npz unless it is already on disk. Returns the path."""
    if os.path.exists(dest):
        print(f"  MNIST already present: {dest} "
              f"({os.path.getsize(dest):,} bytes)")
        return dest
    print(f"  downloading {url}")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(data)
    print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s -> {dest}")
    return dest


def read_npy(zf, name):
    """Read one array from an open ZipFile of .npy members.

    Only the format this file actually uses is supported: version 1.0,
    C order, unsigned byte ('|u1'). Returns (shape, bytes).
    """
    raw = zf.read(name)
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{name}: not a .npy file (bad magic)")
    major = raw[6]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        header_start, body_start = 10, 10 + hlen
    elif major in (2, 3):
        hlen = struct.unpack("<I", raw[8:12])[0]
        header_start, body_start = 12, 12 + hlen
    else:
        raise ValueError(f"{name}: unsupported .npy version {major}")
    header = ast.literal_eval(
        raw[header_start:body_start].decode("latin1").strip())
    if header["fortran_order"] or header["descr"] != "|u1":
        raise ValueError(f"{name}: unexpected header {header}")
    shape = tuple(header["shape"])
    body = raw[body_start:]
    n = 1
    for s in shape:
        n *= s
    if len(body) != n:
        raise ValueError(f"{name}: body {len(body)} bytes, expected {n}")
    return shape, body


def load_mnist_npz(path=MNIST_NPZ):
    """-> (x_train, y_train, x_test, y_test); images are flat 784-byte rows."""
    with zipfile.ZipFile(path) as zf:
        members = zf.namelist()
        for needed in ("x_train.npy", "y_train.npy",
                       "x_test.npy", "y_test.npy"):
            if needed not in members:
                raise ValueError(f"{path}: missing {needed} (has {members})")
        (n_tr, h, w), x_tr = read_npy(zf, "x_train.npy")
        (n_te, h2, w2), x_te = read_npy(zf, "x_test.npy")
        _, y_tr = read_npy(zf, "y_train.npy")
        _, y_te = read_npy(zf, "y_test.npy")
    assert (h, w) == (28, 28) == (h2, w2)
    x_train = [list(x_tr[i * 784:(i + 1) * 784]) for i in range(n_tr)]
    x_test = [list(x_te[i * 784:(i + 1) * 784]) for i in range(n_te)]
    return x_train, list(y_tr), x_test, list(y_te)


# ---------------------------------------------------------------------------
# Preprocessing + ASCII rendering
# ---------------------------------------------------------------------------

def _display_path(p):
    """Path as recorded in the results JSON: repo-relative when the file
    lives under the repo (keeps the default "examples/gan_samples.txt"
    spelling), otherwise the absolute path as given."""
    ap = os.path.abspath(p)
    if ap.startswith(REPO_ROOT + os.sep):
        return os.path.relpath(ap, REPO_ROOT)
    return ap


def scale_to_tanh(img28):
    """Pixel values 0-255 -> floats in [-1, 1] (matches tanh output)."""
    return [2.0 * (p / 255.0) - 1.0 for p in img28]


ASCII_CHARS = " .:-=+*#%@"


def render_ascii(img28):
    """A 28x28 image (values in [-1, 1]) as 28 lines of text characters.

    Darker characters = brighter pixels. This is the honest rendering
    of what the generator actually produced -- no PNG is involved.
    """
    lines = []
    for r in range(28):
        row = img28[r * 28:(r + 1) * 28]
        lines.append("".join(
            ASCII_CHARS[min(9, max(0, int((v + 1.0) / 2.0 * 10)))]
            for v in row))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run(train_n=DEFAULTS["train_n"], epochs=DEFAULTS["epochs"],
        batch_size=DEFAULTS["batch_size"], lr=DEFAULTS["lr"],
        latent_dim=DEFAULTS["latent_dim"],
        hidden_dim=DEFAULTS["hidden_dim"],
        n_samples=DEFAULTS["n_samples"], eval_n=DEFAULTS["eval_n"],
        seed=SEED, g_steps=DEFAULTS["g_steps"],
        d_steps=DEFAULTS["d_steps"],
        label_smoothing=DEFAULTS["label_smoothing"],
        lr_g=DEFAULTS["lr_g"], lr_d=DEFAULTS["lr_d"],
        out_json=RESULTS_JSON, out_samples=SAMPLES_TXT,
        save_weights=None):
    t_start = time.time()
    print("=" * 64)
    print("Vanilla GAN benchmark -- MNIST, from scratch (stdlib only)")
    print(f"seed: {seed}")
    print("=" * 64)

    # -- data ---------------------------------------------------------------
    print("\n[1/4] data")
    print(f"  source URL: {MNIST_URL}")
    download_mnist()
    t0 = time.time()
    x_train, y_train, x_test, y_test = load_mnist_npz()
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
    Xtr = [scale_to_tanh(x_train[i]) for i in train_idx]
    ytr = [y_train[i] for i in train_idx]
    Xte = [scale_to_tanh(x_test[i]) for i in test_idx]
    print(f"  pixels scaled to [-1, 1] (tanh range) ({time.time() - t0:.1f}s)")
    print(f"  using {len(Xtr)} train images (seeded shuffle, seed={seed})")
    from collections import Counter
    print(f"  train label counts: {dict(sorted(Counter(ytr).items()))}")

    # -- model --------------------------------------------------------------
    print("\n[2/4] model")
    gan = GAN(latent_dim=latent_dim, hidden_dim=hidden_dim, image_dim=784,
              seed=seed, lr=lr, lr_g=lr_g, lr_d=lr_d)
    print(gan.summary())
    print(f"  epochs={epochs}  batch_size={batch_size}  "
          f"train_n={train_n}  ({train_n * epochs} samples total)")
    print(f"  g_steps={g_steps}  d_steps={d_steps}  "
          f"label_smoothing={label_smoothing}  "
          f"lr_g={gan.lr_g}  lr_d={gan.lr_d}")

    # -- train --------------------------------------------------------------
    print("\n[3/4] training")
    t0 = time.time()
    d_losses, g_losses = gan.train(Xtr, epochs=epochs,
                                   batch_size=batch_size, verbose=True,
                                   g_steps=g_steps, d_steps=d_steps,
                                   label_smoothing=label_smoothing,
                                   lr_g=lr_g, lr_d=lr_d)
    train_time = time.time() - t0
    print(f"  training took {train_time:.1f}s "
          f"({train_time / (epochs * len(Xtr)) * 1000:.0f} ms/sample)")

    # -- evaluate -----------------------------------------------------------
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

    # -- samples: ASCII art -------------------------------------------------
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
        sample_lines.append(render_ascii(img))
    sample_lines.append("\n" + "=" * 64)
    sample_lines.append("For comparison: two REAL MNIST test images, same "
                        "rendering")
    sample_lines.append("=" * 64)
    for i, x in enumerate(Xte[:2]):
        sample_lines.append(f"\n--- real test image {i + 1} "
                            f"(true label {y_test[test_idx[i]]}, "
                            f"D says P(real) = "
                            f"{gan.discriminate(x):.3f}) ---")
        sample_lines.append(render_ascii(x))
    samples_text = "\n".join(sample_lines) + "\n"
    out_dir = os.path.dirname(os.path.abspath(out_samples))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_samples, "w") as f:
        f.write(samples_text)
    print(f"\n  saved ASCII samples -> {out_samples}")

    # -- save results -------------------------------------------------------
    total_time = time.time() - t_start
    results = {
        "model": "vanilla GAN (Goodfellow et al., 2014)",
        "dataset": "MNIST",
        "source_url": MNIST_URL,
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
        "training_time_seconds": round(train_time, 2),
        "total_time_seconds": round(total_time, 2),
        "ms_per_sample": round(train_time / (epochs * len(Xtr)) * 1000, 1),
        "samples_file": _display_path(out_samples),
        "samples_note": "ASCII-art rendering of real generator outputs; "
                        "no PNG produced. Short run on a small subset, "
                        "so samples are expected to be blurry blobs.",
        "weights_file": (_display_path(save_weights)
                         if save_weights else None),
        "scale_note": "Subset kept small on purpose: pure-Python GAN "
                      "training costs ~2.7M multiply-adds per sample "
                      "(~0.5 s/sample measured on this shared machine), "
                      "so 2,000 images x 3 epochs would take ~1 hour.",
    }
    j_dir = os.path.dirname(os.path.abspath(out_json))
    os.makedirs(j_dir, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  saved results -> {out_json}")

    # -- save weights -------------------------------------------------------
    if save_weights:
        w_dir = os.path.dirname(os.path.abspath(save_weights))
        os.makedirs(w_dir, exist_ok=True)
        gan.save_weights(save_weights)
        print(f"  saved weights -> {save_weights}")

    print("\n" + "=" * 64)
    print(f"RESULT  D loss {d_losses[-1]:.4f} (start {d_losses[0]:.4f})  |  "
          f"G loss {g_losses[-1]:.4f} (start {g_losses[0]:.4f})  |  "
          f"D(real)={d_real_mean:.3f} D(fake)={d_fake_mean:.3f}  |  "
          f"{train_time:.0f}s training")
    print("=" * 64)
    return results


def main():
    ap = argparse.ArgumentParser(
        description="Vanilla GAN benchmark on MNIST (stdlib only)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 100 train images, 1 epoch")
    ap.add_argument("--train-n", type=int, default=DEFAULTS["train_n"])
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-samples", type=int, default=DEFAULTS["n_samples"])
    ap.add_argument("--g-steps", type=int, default=DEFAULTS["g_steps"],
                    help="generator steps per discriminator step per batch "
                         "(default 1)")
    ap.add_argument("--d-steps", type=int, default=DEFAULTS["d_steps"],
                    help="discriminator steps per generator step per batch "
                         "(default 1)")
    ap.add_argument("--label-smoothing", type=float,
                    default=DEFAULTS["label_smoothing"],
                    help="real-image target in the D step becomes "
                         "1.0 - value; G step fool target stays 1.0 "
                         "(default 0.0)")
    ap.add_argument("--lr-g", type=float, default=DEFAULTS["lr_g"],
                    help="generator Adam lr (default: --lr)")
    ap.add_argument("--lr-d", type=float, default=DEFAULTS["lr_d"],
                    help="discriminator Adam lr (default: --lr)")
    ap.add_argument("--out-json", default=RESULTS_JSON,
                    help="results JSON path "
                         "(default benchmarks/gan_results_10ep.json)")
    ap.add_argument("--out-samples", default=SAMPLES_TXT,
                    help="ASCII samples path "
                         "(default examples/gan_samples.txt)")
    ap.add_argument("--save-weights", default=None,
                    help="save the trained G+D weights as JSON to this path")
    args = ap.parse_args()
    knobs = dict(g_steps=args.g_steps, d_steps=args.d_steps,
                 label_smoothing=args.label_smoothing,
                 lr_g=args.lr_g, lr_d=args.lr_d,
                 out_json=args.out_json, out_samples=args.out_samples,
                 save_weights=args.save_weights)
    if args.quick:
        run(train_n=100, epochs=1, batch_size=args.batch_size, lr=args.lr,
            n_samples=4, eval_n=50, seed=args.seed, **knobs)
    else:
        run(train_n=args.train_n, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, seed=args.seed,
            n_samples=args.n_samples, **knobs)


if __name__ == "__main__":
    main()
