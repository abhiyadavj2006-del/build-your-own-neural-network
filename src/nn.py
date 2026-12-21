"""
nn.py -- the easy front door to this repository.

One small API for every task, the same shape everywhere, so learning
one task teaches you the others::

    # (repo root se chalane ke liye pehle:
    #  import sys; sys.path.insert(0, "src")  -- nn.py src/ me hai)
    from nn import MLP, CNN, Text, ImageGen, load

    # classification -- XOR in 3 lines (verified: 4/4)
    m = MLP([2, 4, 1])
    m.fit([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0])
    m.predict([[0, 1], [1, 1]])   # -> [1, 0]

    # ... and the same 3 lines scale to real data (pass explicit
    # epochs for big datasets -- see examples/digit_example.py)
    m = MLP([784, 128, 10], hidden="relu")
    m.fit(X, y, epochs=5)
    m.predict(X)

    # image classification with a convolutional net (same 3 lines)
    c = CNN(num_classes=10)
    c.fit(X_images, y)
    c.predict(X_images)

    # regression -- predict a number instead of a class
    r = MLP([1, 16, 1], task="regression")
    r.fit(X, y)
    r.predict(X)

    # text -- a tiny GPT that learns to continue your writing
    t = Text("To be, or not to be, that is the question. "
             "To sleep, perchance to dream.")  # >= ~50 chars
    t.fit(steps=30)
    t.generate("To be", n_new=60)

    # generation -- a GAN that draws new images
    g = ImageGen()
    g.fit(X_images)
    g.generate(n=8)

    # pre-trained models, one line, zero training
    m = load("mnist")        # MLP digit classifier, test 96.31%
    m = load("mnist-cnn")    # CNN digit classifier, test 98.17%
    m = load("digit-cnn")    # live-demo digit CNN, canvas test 97.02%
    m = load("fashion")      # Fashion-MNIST MLP, test 84.85%
    m = load("fashion-cnn")  # Fashion-MNIST CNN, test 86.43%
    m = load("cifar10")      # CIFAR-10 CNN, test 52.18%
    t = load("gpt")          # tiny GPT, 300 steps, val loss 2.44
    t = load("gpt-long")     # tiny GPT, 3,250 steps, val loss 1.91
    t = load("gpt-lrdecay")  # tiny GPT, 5,250 steps, val loss 1.72
    t = load("gpt-longrun")  # tiny GPT, 15,000 steps, val loss
                             # 1.6178 (weights read from the in-repo
                             # demo/gpt_longrun_weights.js)
    g = load("gan")          # vanilla GAN, fools its discriminator 85%
                             # (eval_n=200, fresh draw 86%; weights
                             # local/HF only, not in repo)
    g = load("gan-v2")       # GAN v2, collapse fixed, still no digits
    g = load("gan-v6")       # conditional DCGAN, readable digits:
    g.generate(n=8, digit=7, seed=1)   # 8 images of digit 7
    m = load("letters")      # letter CNN, test 88.45% raw /
                             # 88.11% canvas (main model only --
                             # the demo's pair-specialist wrapper,
                             # 88.41% / 88.39%, is browser-only)
    w = load("words")        # word pipeline, 50.0% -- experimental

Classifiers (MLP/CNN) have .fit() / .predict(); generators
(Text/ImageGen) have .fit() / .generate(). Two disclosed exceptions:
Words is a fixed pipeline (.predict() only -- .fit() raises, and it
has no .save()), and the shipped gan-v6 is inference-only here
(.generate(); .fit() raises instead of pretending -- retraining
lives in src/gan_v6.py). Everything else has .save() / .load().
Nothing here uses anything beyond
the Python standard library -- the networks underneath are the same
hand-written ones in neuralnet.py, layers.py, sequence.py, gpt.py
and gan.py; this module only wraps them in a friendlier shape.

Design notes
------------
* A single flat module, not a package: this codebase is flat modules
  (neuralnet.py, layers.py, train.py, ...) and every example does
  ``sys.path.insert(0, "src")`` then a plain import. ``nn.py`` keeps
  that convention, so ``from nn import MLP`` works from any script
  that already imports the rest of the library.
* Models take plain Python lists (the same lists the library has
  always used): X is a list of input vectors, y a list of integer
  labels (classification) or numbers (regression). ``predict()``
  accepts one sample or a batch and returns one answer or a list.
* Shipped weights live in data/ and are loaded through the registry
  (``load()`` / ``list_models()``). Fresh-clone honesty, audited
  2026-12-21: every entry loads from repo files only EXCEPT one
  disclosed local-only one -- ``gan`` (data/gan_model.json is
  gitignored, hosted on Hugging Face). For it, load() in a fresh
  clone raises FileNotFoundError saying exactly what is missing
  and how to get it or what to use instead -- never a cryptic
  crash, and never a silent swap to a different model
  (``load("gan")`` stays v1). ``gan-v2`` ships in the repo
  (src/gan_v2.py + data/gan_v2_model.json, 9.64 MB), and
  ``gan-v6`` reads the in-repo demo/gan_v6_weights.js directly
  (its raw JSON is local/HF only); src/gan_v6.py imports
  src/gan_v2.py, which is in the repo too. ``gpt-longrun``
  likewise reads the in-repo
  demo/gpt_longrun_weights.js directly (weights + character
  vocab, so not even the corpus file is needed); its raw JSON
  (data/gpt_model_longrun_best.json) stays local and is only a
  fallback if the JS file is missing. A model
  still being trained is listed as ``pending`` so new ones plug in
  later without changing any caller's code -- ``load("name")``
  raises a clear error until the weights land, instead of
  pretending.

Run:  python3 quickstart.py            # from the repository root
Test: python3 tests/run_tests.py       (or python3 tests/test_nn_api.py)
"""

import difflib
import gzip
import hashlib
import json
import math
import os
import pickle
import random
import struct
import sys
import tarfile
import time
import urllib.request
import zipfile

try:
    from neuralnet import (Activation, Dense, NeuralNetwork,
                           cross_entropy_grad, cross_entropy_loss, softmax)
    from layers import Conv2D, MaxPool2D
    from optimizers import Adam
    from checkpoint import load_model as _ckpt_load
    from checkpoint import save_model as _ckpt_save
    from gpt import CharTokenizer, GPT, load_corpus, train_gpt
    from gan import GAN
except ImportError:  # imported as part of the src package
    from .neuralnet import (Activation, Dense, NeuralNetwork,
                            cross_entropy_grad, cross_entropy_loss, softmax)
    from .layers import Conv2D, MaxPool2D
    from .optimizers import Adam
    from .checkpoint import load_model as _ckpt_load
    from .checkpoint import save_model as _ckpt_save
    from .gpt import CharTokenizer, GPT, load_corpus, train_gpt
    from .gan import GAN

__all__ = [
    "MLP", "CNN", "Text", "ImageGen", "ImageGenV6", "Words",
    "load", "list_models",
    "load_mnist", "load_fashion", "load_cifar10",
    "show_image",
]


def __dir__():
    # Beginner-facing surface only: dir(nn) / tab-completion shows
    # the public API above, not every imported stdlib module and
    # internal class (gzip, os, NeuralNetwork, MODEL_REGISTRY...).
    # Attribute access is unchanged -- nn.MODEL_REGISTRY etc. still
    # work for the tests/tools that use them.
    return sorted(__all__)


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
SHAKESPEARE = os.path.join(DATA_DIR, "tiny_shakespeare.txt")

FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                   "dog", "frog", "horse", "ship", "truck"]


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def _is_single_sample(X):
    """True if X looks like one input vector (a flat list of numbers)
    rather than a batch (a list of vectors / images)."""
    return (isinstance(X, list) and len(X) > 0
            and isinstance(X[0], (int, float)))


def _as_batch(X):
    """One sample -> [sample]; a batch -> itself."""
    return [X] if _is_single_sample(X) else list(X)


def _cnn_is_single(X):
    """True if X is one image: a flat pixel list, or one [C][H][W]
    tensor. A batch is a list of such images."""
    if _is_single_sample(X):
        return True
    return (isinstance(X, list) and len(X) > 0
            and isinstance(X[0], list) and len(X[0]) > 0
            and isinstance(X[0][0], list))


def _require_positive_int(value, what):
    """Strict positive-int check for generate() counts.

    bool is rejected even though bool is an int subclass, and
    floats/strings are rejected instead of silently truncated
    (generate(n=2.9) drawing 2 images would be a quiet lie).
    """
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < 1:
        raise ValueError(
            f"{what} must be a positive int, got {value!r}")
    return value


def _require_digit(value):
    """Strict 0-9 int check (no silent int(7.9) -> 7 truncation)."""
    if isinstance(value, bool) or not isinstance(value, int) \
            or not 0 <= value <= 9:
        raise ValueError(f"digit must be an int 0-9, got {value!r}")
    return value


def _one_hot(label, n_classes):
    vec = [0.0] * n_classes
    vec[label] = 1.0
    return vec


def _r2_score(y_true, y_pred):
    """Coefficient of determination (1 is perfect, 0 means 'just guess
    the mean'). Used as MLP.score() for regression."""
    n = len(y_true)
    if n == 0:
        return 0.0
    mean = sum(y_true) / n
    ss_tot = sum((t - mean) ** 2 for t in y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot


def _downscale_2x2_flat(flat, channels, size):
    """Downscale a flat image by averaging 2x2 blocks -> [C][H][W].

    ``flat`` is channel-major (all of channel 0, then channel 1, ...),
    each channel ``size`` x ``size`` pixels already scaled to [0, 1].
    This is the same preprocessing as benchmarks/run_cnn.py (1 channel)
    and benchmarks/run_cifar10.py (3 channels).
    """
    down = size // 2
    out = []
    for c in range(channels):
        base_c = c * size * size
        ch = []
        for br in range(down):
            row = []
            for bc in range(down):
                s = 0.0
                for dr in (0, 1):
                    base = base_c + (2 * br + dr) * size + 2 * bc
                    s += flat[base] + flat[base + 1]
                row.append(s / 4.0)
            ch.append(row)
        out.append(ch)
    return out


def _downscale_14x14_flat(img28):
    """28x28 flat pixels (0-255 or 0-1) -> 196 floats in [0, 1].

    The preprocessing the shipped MNIST / Fashion MLPs were trained
    with (benchmarks/run_mnist.py, run_fashion.py): 2x2 block average.
    """
    flat = [float(v) for v in img28]
    if flat and max(flat) > 1.0:
        flat = [v / 255.0 for v in flat]
    small = _downscale_2x2_flat(flat, 1, 28)
    return [v for row in small[0] for v in row]


def _relu3d(x):
    return [[[v if v > 0.0 else 0.0 for v in row] for row in ch]
            for ch in x]


def _relu3d_backward(dout, out):
    return [[[g if o > 0.0 else 0.0 for g, o in zip(drow, orow)]
             for drow, orow in zip(dch, och)]
            for dch, och in zip(dout, out)]


def _flatten3d(x):
    return [v for ch in x for row in ch for v in row]


def _unflatten3d(vec, c, h, w):
    out = []
    i = 0
    for _ in range(c):
        ch = []
        for _ in range(h):
            ch.append(vec[i:i + w])
            i += w
        out.append(ch)
    return out


def _scale_grads_in_place(layer, scale):
    """Multiply a layer's accumulated grad_w / grad_b by ``scale``.

    Same helper as benchmarks/run_cnn.py: averages the batch gradient
    before the optimiser step, so the learning rate means the same
    thing whatever the batch size.
    """
    def rec(struct):
        for i, v in enumerate(struct):
            if isinstance(v, list):
                rec(v)
            else:
                struct[i] = v * scale
    rec(layer.grad_w)
    for j in range(len(layer.grad_b)):
        layer.grad_b[j] *= scale


def show_image(img, width=28, chars=" .:-=+*#%@"):
    """Render a flat image (values in [0, 1] or [-1, 1]) as ASCII art.

    Handy for seeing what a GAN generated without opening a file.
    Returns a multi-line string.
    """
    flat = [float(v) for v in img]
    lo = min(flat)
    if lo < 0.0:  # GAN output in [-1, 1] -> shift into [0, 1]
        flat = [(v + 1.0) / 2.0 for v in flat]
    height = len(flat) // width
    lines = []
    for r in range(height):
        row = flat[r * width:(r + 1) * width]
        lines.append("".join(
            chars[min(int(v * len(chars)), len(chars) - 1)] for v in row))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Datasets (stdlib only; downloaded on first use if missing)
# ---------------------------------------------------------------------------

# Pinned SHA-256 (fresh official download se verify, 21 Dec 2026 --
# benchmarks/checksum_verify_2026-12-21.md). Download ya cache ka hash
# mismatch = file accept nahi hogi (clear error / dobara download).
MNIST_SHA256 = ("731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc4846"
                "8fc17b673d1")
FASHION_SHA256 = {
    "train_images": ("3aede38d61863908ad78613f6a32ed271626dd12800ba263"
                     "6569512369268a84"),
    "train_labels": ("a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1"
                     "a3aa29af54cc90845"),
    "test_images": ("346e55b948d973a97e58d2351dde16a484bd415d45952976"
                    "33bb08f03db6a073"),
    "test_labels": ("67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35d"
                    "fb1850b086bf8dd5"),
}
# CIFAR abhi pin NAHI: fresh 170MB download se verify baki hai, isliye
# local-cache hash pin karna galat hoga. Verify ke baad yahan hash
# rakho aur load_cifar10() ke _download(...) me sha256=CIFAR_SHA256
# jodo -- tab tak None = checksum check band, format validator chalu.
CIFAR_SHA256 = None
MNIST_URL = ("https://storage.googleapis.com/tensorflow/"
             "tf-keras-datasets/mnist.npz")
FASHION_BASE = ("https://github.com/zalandoresearch/fashion-mnist"
                "/raw/master/data/fashion/")
FASHION_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

# The only members the CIFAR-10 loader reads. The official tarball
# also carries the directory entry and a readme.html; those two are
# tolerated (never extracted). Anything else means the tarball is
# not the official one and extraction is refused (see
# _extract_cifar_tar) -- a crafted tarball must not be able to write
# outside data/ via "../", absolute-path or symlink members.
_CIFAR_BATCH_NAMES = (["batches.meta", "test_batch"]
                      + [f"data_batch_{i}" for i in range(1, 6)])
_CIFAR_TAR_WANTED = [f"cifar-10-batches-py/{n}"
                     for n in _CIFAR_BATCH_NAMES]
_CIFAR_TAR_ALLOWED = (set(_CIFAR_TAR_WANTED)
                      | {"cifar-10-batches-py",
                         "cifar-10-batches-py/",
                         "cifar-10-batches-py/readme.html"})


def _remove_quietly(path):
    """Best-effort delete (cleanup of a partial download)."""
    try:
        os.remove(path)
    except OSError:
        pass


def _sha256_file(path):
    """File ka SHA-256 hex digest, ya None agar padh na sakein."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1024 * 256)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _download(url, dest, what, validate=None, sha256=None):
    """Fetch ``url`` to ``dest``, self-healing a corrupt cache file.

    - A valid existing file is kept (``validate(dest)`` decides; with
      no validator any existing file is kept, as before).
    - A corrupt/incomplete existing file (e.g. the first download was
      interrupted by Ctrl-C, a dropped connection or a full disk) is
      re-downloaded instead of crashing every later run with a
      cryptic zipfile/gzip error.
    - Bytes land in ``dest + ".part"`` first and move into place with
      ``os.replace`` only after the transfer finishes AND the
      validator accepts them, so an interruption can never leave a
      half-written ``dest`` behind. The ``.part`` file is removed on
      any failure; a corrupt old ``dest`` is replaced only by a
      fully validated new file.
    - Transfer failures raise RuntimeError with a clear
      Hinglish+English message (what to do next), not a raw
      urllib/zipfile traceback.
    - ``sha256`` diya ho to pinned hash se match zaroori hai: cache
      mismatch par dobara download, download mismatch par clear
      error aur file accept nahi (dest par kuch nahi likha jata).
    """
    if os.path.exists(dest):
        hash_ok = (sha256 is None
                   or _sha256_file(dest) == sha256.lower())
        if hash_ok and (validate is None or validate(dest)):
            return dest
        why = ("checksum mismatch" if not hash_ok
               else "kharab/adhoori")
        print(f"  {what}: maujooda file {why} hai ({dest})"
              f" -- dobara download kar raha hu ...")
        print(f"  {what}: existing file is corrupt/incomplete or"
              f" checksum-mismatched; re-downloading ...")
    print(f"  downloading {what} ...")
    t0 = time.time()
    part = dest + ".part"
    parent = os.path.dirname(dest)
    if parent:
        os.makedirs(parent, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    written = 0
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            headers = getattr(resp, "headers", None)
            expected = headers.get("Content-Length") if headers else None
            expected = int(expected) if expected else None
            with open(part, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
                f.flush()
                os.fsync(f.fileno())
        if expected is not None and written != expected:
            raise IOError(f"incomplete transfer: {written:,} of "
                          f"{expected:,} bytes aaye")
        if sha256 is not None:
            got = _sha256_file(part)
            if got != sha256.lower():
                raise IOError(
                    f"sha256 checksum mismatch: expected "
                    f"{sha256.lower()}, mila {got} -- file accept "
                    f"nahi ki gayi (galat/badli hui file ho sakti "
                    f"hai; dobara chalao, phir bhi aaye to source "
                    f"badal gaya hoga)")
        if validate is not None and not validate(part):
            raise IOError("downloaded file corrupt/incomplete hai "
                          "(validation fail)")
        os.replace(part, dest)
    except KeyboardInterrupt:
        _remove_quietly(part)
        print(f"  {what} download roka gaya (Ctrl-C); adhoori file "
              f"saaf kar di -- dobara chalane par download phir se "
              f"hoga.")
        raise
    except Exception as exc:
        _remove_quietly(part)
        raise RuntimeError(
            f"{what} download nahi ho paya ({url} -> {dest}): {exc}\n"
            f"  Internet check karke dobara chalao; adhoori (.part) "
            f"file saaf kar di gayi hai, isliye agli baar download "
            f"saaf-suthra phir se hoga. Agar purani file kharab thi "
            f"to woh bhi agli baar khud dobara download hogi -- "
            f"haath se kuch delete karne ki zaroorat nahi.\n"
            f"  ({what} download failed; check your internet and run "
            f"again -- the partial file was cleaned up and any "
            f"corrupt cached file will be re-downloaded "
            f"automatically.)") from exc
    print(f"  downloaded {written:,} bytes in {time.time() - t0:.1f}s")
    return dest


def _is_valid_mnist_npz(path):
    """True iff ``path`` is a readable MNIST .npz (members + zip CRC)."""
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            needed = {"x_train.npy", "y_train.npy",
                      "x_test.npy", "y_test.npy"}
            if not needed <= names:
                return False
            return zf.testzip() is None
    except Exception:
        return False


def _is_valid_idx_gz(path, magic_expected):
    """True iff ``path`` is a complete Fashion-MNIST IDX.gz file."""
    try:
        # _read_idx_gz is defined below; resolved at call time. It
        # reads the whole gzip stream, so truncation/CRC damage and
        # a wrong magic/shape all fail here.
        _read_idx_gz(path, magic_expected)
        return True
    except Exception:
        return False


def _is_valid_cifar_tar(path):
    """True iff ``path`` is the complete CIFAR-10 tar.gz.

    Reads the whole gzip stream (its CRC catches truncation/bit
    damage anywhere in the 170 MB file) and checks the expected
    batch members are present AND no unexpected member is hiding
    in the tarball (a poisoned tarball counts as corrupt, so it is
    re-downloaded instead of being kept and refused at extract
    time on every run).
    """
    try:
        with gzip.open(path, "rb") as f:
            while f.read(1024 * 1024):
                pass
        with tarfile.open(path, "r:gz") as tf:
            names = set(tf.getnames())
        return set(_CIFAR_TAR_WANTED) <= names <= _CIFAR_TAR_ALLOWED
    except Exception:
        return False


def _extract_cifar_tar(tar_path, dest_dir):
    """Extract ONLY the 7 known CIFAR-10 batch files into dest_dir.

    The member list is checked before anything is written: an
    unexpected member (extra file, "../" or absolute path, symlink,
    duplicate, or a wanted name that is not a plain file) refuses
    the whole extraction with a clear error and writes nothing, so
    a crafted/compromised tarball cannot write outside dest_dir.
    The official directory entry and readme.html are tolerated but
    not extracted. ``filter="data"`` is used where available
    (Python 3.12+ / patched releases); on older Python (README
    promises 3.8+) the exact-name allowlist above is what stops
    traversal, so the fallback extracts the same 7 members only.
    """
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        extra = sorted(set(names) - _CIFAR_TAR_ALLOWED)
        if extra:
            raise ValueError(
                f"CIFAR-10 tarball me unexpected member(s) hain "
                f"{extra} -- ye official tarball nahi lagta, isliye "
                f"extract roka gaya aur kuch bhi write nahi hua. "
                f"(Unexpected member(s) in the CIFAR-10 tarball; "
                f"extraction refused, nothing was written.)")
        if len(names) != len(set(names)):
            raise ValueError(
                "CIFAR-10 tarball me duplicate member(s) hain -- ye "
                "official tarball nahi lagta, isliye extract roka "
                "gaya aur kuch bhi write nahi hua. (Duplicate "
                "member(s) in the CIFAR-10 tarball; extraction "
                "refused, nothing was written.)")
        by_name = {m.name: m for m in members}
        missing = [n for n in _CIFAR_TAR_WANTED if n not in by_name]
        if missing:
            raise ValueError(
                f"CIFAR-10 tarball adhoora hai, member(s) gayab "
                f"hain {missing} -- extract roka gaya. "
                f"(Incomplete CIFAR-10 tarball, missing member(s); "
                f"extraction refused.)")
        selected = [by_name[n] for n in _CIFAR_TAR_WANTED]
        not_files = [m.name for m in selected if not m.isfile()]
        if not_files:
            raise ValueError(
                f"CIFAR-10 tarball me {not_files} plain file nahi "
                f"hai (symlink/dir/device) -- ye official tarball "
                f"nahi lagta, isliye extract roka gaya aur kuch bhi "
                f"write nahi hua. (CIFAR-10 member(s) are not plain "
                f"files; extraction refused, nothing was written.)")
        try:
            tf.extractall(dest_dir, members=selected, filter="data")
        except TypeError:
            # Very old Python without filter=: the exact-name
            # allowlist checked above still stops traversal.
            tf.extractall(dest_dir, members=selected)


def _read_npy(zf, name):
    """Read one array from an open ZipFile of .npy members.

    Only the format MNIST actually uses is supported: C order,
    unsigned byte ('|u1'). Adapted from benchmarks/run_cnn.py.
    Returns (shape, bytes).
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
    header = ast_literal_eval(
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


def ast_literal_eval(text):
    """ast.literal_eval, imported lazily to keep the import block short."""
    import ast
    return ast.literal_eval(text)


def load_mnist(n_train=None, n_test=None, path=None, download=True):
    """Load MNIST -> (X_train, y_train, X_test, y_test).

    Images are flat lists of 784 ints (0-255, row-major 28x28),
    labels are ints 0-9. ``n_train`` / ``n_test`` take a prefix of
    each split (None = the whole split). Downloads data/mnist.npz
    on first use unless ``download=False``.
    """
    path = path or os.path.join(DATA_DIR, "mnist.npz")
    if download:
        # Keeps a valid cached file; re-downloads a corrupt one.
        _download(MNIST_URL, path, "MNIST", validate=_is_valid_mnist_npz,
                  sha256=MNIST_SHA256)
    elif not os.path.exists(path):
        raise FileNotFoundError(
            f"MNIST not found at {path} (download=False)")
    elif not _is_valid_mnist_npz(path):
        raise ValueError(
            f"MNIST file kharab/adhoori hai: {path} "
            f"(download=False, isliye dobara download nahi kiya). "
            f"File delete karke dobara chalao, ya download=True "
            f"rakho -- tab kharab file khud dobara download ho "
            f"jayegi. (Corrupt/incomplete MNIST file; delete it, or "
            f"allow download=True to self-heal.)")
    with zipfile.ZipFile(path) as zf:
        for needed in ("x_train.npy", "y_train.npy",
                       "x_test.npy", "y_test.npy"):
            if needed not in zf.namelist():
                raise ValueError(f"{path}: missing {needed}")
        (n_tr, h, w), x_tr = _read_npy(zf, "x_train.npy")
        (n_te, h2, w2), x_te = _read_npy(zf, "x_test.npy")
        _, y_tr = _read_npy(zf, "y_train.npy")
        _, y_te = _read_npy(zf, "y_test.npy")
    assert (h, w) == (28, 28) == (h2, w2)
    x_train = [list(x_tr[i * 784:(i + 1) * 784]) for i in range(n_tr)]
    x_test = [list(x_te[i * 784:(i + 1) * 784]) for i in range(n_te)]
    y_train, y_test = list(y_tr), list(y_te)
    if n_train is not None:
        x_train, y_train = x_train[:n_train], y_train[:n_train]
    if n_test is not None:
        x_test, y_test = x_test[:n_test], y_test[:n_test]
    return x_train, y_train, x_test, y_test


def _read_idx_gz(path, magic_expected):
    """Read one gzip-compressed IDX file -> (shape, raw_bytes).

    Adapted from benchmarks/run_fashion.py.
    """
    with gzip.open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 4:
        raise ValueError(f"{path}: too short to be IDX")
    magic = struct.unpack(">I", raw[:4])[0]
    if magic != magic_expected:
        raise ValueError(f"{path}: bad IDX magic {magic:#x}, "
                         f"expected {magic_expected:#x}")
    ndims = magic & 0xFF
    if len(raw) < 4 + 4 * ndims:
        raise ValueError(f"{path}: truncated IDX header")
    shape = struct.unpack(">" + "I" * ndims, raw[4:4 + 4 * ndims])
    body = raw[4 + 4 * ndims:]
    n = 1
    for s in shape:
        n *= s
    if len(body) != n:
        raise ValueError(f"{path}: body {len(body)} bytes, expected {n}")
    return shape, body


def load_fashion(n_train=None, n_test=None, data_dir=None, download=True):
    """Load Fashion-MNIST -> (X_train, y_train, X_test, y_test).

    Same shape as load_mnist(): flat 784-int images, labels 0-9
    (see FASHION_CLASSES for the names). Downloads the four IDX.gz
    files on first use unless ``download=False``.
    """
    data_dir = data_dir or os.path.join(DATA_DIR, "fashion")
    for key, name in FASHION_FILES.items():
        dest = os.path.join(data_dir, name)
        magic = 0x803 if "images" in key else 0x801
        validate = lambda p, m=magic: _is_valid_idx_gz(p, m)  # noqa: E731
        if download:
            # Keeps a valid cached file; re-downloads a corrupt one.
            _download(FASHION_BASE + name, dest,
                      f"Fashion-MNIST {name}", validate=validate,
                      sha256=FASHION_SHA256[key])
        elif not os.path.exists(dest):
            raise FileNotFoundError(
                f"Fashion-MNIST file not found: {dest} "
                f"(download=False)")
        elif not validate(dest):
            raise ValueError(
                f"Fashion-MNIST file kharab/adhoori hai: {dest} "
                f"(download=False, isliye dobara download nahi "
                f"kiya). File delete karke dobara chalao, ya "
                f"download=True rakho -- tab kharab file khud "
                f"dobara download ho jayegi. (Corrupt/incomplete "
                f"Fashion-MNIST file; delete it, or allow "
                f"download=True to self-heal.)")
    (n_tr, h, w), x_tr = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["train_images"]), 0x803)
    (n_te, h2, w2), x_te = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["test_images"]), 0x803)
    (n_tr_l,), y_tr = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["train_labels"]), 0x801)
    (n_te_l,), y_te = _read_idx_gz(
        os.path.join(data_dir, FASHION_FILES["test_labels"]), 0x801)
    assert (h, w) == (28, 28) == (h2, w2)
    assert n_tr == n_tr_l and n_te == n_te_l
    assert n_tr == 60000 and n_te == 10000, \
        f"unexpected Fashion-MNIST sizes: {n_tr} / {n_te}"
    x_train = [list(x_tr[i * 784:(i + 1) * 784]) for i in range(n_tr)]
    x_test = [list(x_te[i * 784:(i + 1) * 784]) for i in range(n_te)]
    y_train, y_test = list(y_tr), list(y_te)
    if n_train is not None:
        x_train, y_train = x_train[:n_train], y_train[:n_train]
    if n_test is not None:
        x_test, y_test = x_test[:n_test], y_test[:n_test]
    return x_train, y_train, x_test, y_test


def _load_cifar_batch(path):
    """Load one pickled CIFAR-10 batch -> (images, labels).

    Images are plain lists of 3072 ints (channel-major: R 1024,
    G 1024, B 1024, each 32x32 row-major). Adapted from
    benchmarks/run_cifar10.py -- including its one exception to the
    stdlib-only rule: the official batches store numpy arrays, so
    unpickling them needs numpy installed (used only to reconstruct
    the arrays; the network itself is pure stdlib).
    """
    with open(path, "rb") as f:
        try:
            batch = pickle.load(f, encoding="bytes")
        except ImportError as exc:
            raise RuntimeError(
                "CIFAR-10 batches store images as numpy arrays, so "
                "unpickling them needs numpy installed (used ONLY to "
                "reconstruct the arrays in the official file -- the "
                "network itself is pure stdlib). Install numpy and "
                "retry; no data was faked.") from exc
    data = batch[b"data"]
    if hasattr(data, "tolist"):
        data = data.tolist()
    labels = batch[b"labels"]
    if hasattr(labels, "tolist"):
        labels = labels.tolist()
    return data, [int(y) for y in labels]


def load_cifar10(n_train=None, n_test=None, data_dir=None, download=True):
    """Load CIFAR-10 -> (X_train, y_train, X_test, y_test, class_names).

    Images are flat lists of 3072 ints (channel-major 32x32x3),
    labels are ints 0-9 (see CIFAR10_CLASSES). Downloads and
    extracts the official tarball on first use unless
    ``download=False``.
    """
    data_dir = data_dir or os.path.join(DATA_DIR, "cifar-10-batches-py")
    batch_names = list(_CIFAR_BATCH_NAMES)
    if not all(os.path.exists(os.path.join(data_dir, n))
               for n in batch_names):
        # Missing batch file(s): never extracted, or extraction was
        # interrupted. (Re-)download a validated tarball and extract.
        if not download:
            raise FileNotFoundError(
                f"CIFAR-10 batches not found in {data_dir} "
                f"(download=False)")
        tar_path = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
        _download(CIFAR_URL, tar_path, "CIFAR-10",
                  validate=_is_valid_cifar_tar)
        print("  extracting CIFAR-10 ...")
        try:
            _extract_cifar_tar(tar_path, DATA_DIR)
        except Exception as exc:
            raise RuntimeError(
                f"CIFAR-10 extract nahi ho paya ({tar_path}): {exc}\n"
                f"  {tar_path} aur {data_dir} delete karke dobara "
                f"chalao -- tarball phir se download+extract hoga. "
                f"(CIFAR-10 extraction failed; delete the tarball "
                f"and the batches folder and run again.)") from exc
    try:
        with open(os.path.join(data_dir, "batches.meta"), "rb") as f:
            meta = pickle.load(f, encoding="bytes")
        names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
                 for n in meta[b"label_names"]]
        assert names == CIFAR10_CLASSES, \
            f"unexpected class names: {names}"
        x_train, y_train = [], []
        for i in range(1, 6):
            data, labels = _load_cifar_batch(
                os.path.join(data_dir, f"data_batch_{i}"))
            x_train.extend(data)
            y_train.extend(labels)
        x_test, y_test = _load_cifar_batch(
            os.path.join(data_dir, "test_batch"))
    except RuntimeError:
        raise  # e.g. the clear "numpy needed" message: keep it as-is
    except Exception as exc:
        raise RuntimeError(
            f"CIFAR-10 batch file kharab/adhoori lagti hai "
            f"({data_dir}): {type(exc).__name__}: {exc}\n"
            f"  {data_dir} folder delete karke dobara chalao -- "
            f"tarball validate hokar phir se extract hoga (kharab "
            f"tarball khud dobara download hoga). "
            f"(Corrupt/incomplete CIFAR-10 batch; delete the "
            f"batches folder and run again.)") from exc
    assert len(x_train) == 50000 and len(x_test) == 10000, \
        f"unexpected CIFAR-10 sizes: {len(x_train)} / {len(x_test)}"
    if n_train is not None:
        x_train, y_train = x_train[:n_train], y_train[:n_train]
    if n_test is not None:
        x_test, y_test = x_test[:n_test], y_test[:n_test]
    return x_train, y_train, x_test, y_test, names


# ---------------------------------------------------------------------------
# MLP -- classification and regression with plain Dense layers
# ---------------------------------------------------------------------------

_LOSS_NAMES = {"cross-entropy": "ce", "ce": "ce",
               "binary cross-entropy": "bce", "bce": "bce",
               "mean squared error": "mse", "mse": "mse"}


class MLP:
    """A multi-layer perceptron: the beginner's neural network.

    ``MLP([784, 128, 10])`` builds 784 -> 128 (tanh) -> 10 (softmax),
    cross-entropy loss. One output (``[2, 4, 1]``) means binary
    classification (sigmoid + binary cross-entropy). With
    ``task="regression"`` the output is linear and the loss is mean
    squared error, so the network predicts a number instead of a class.

    The hidden default is tanh, not ReLU: tanh solves small problems
    reliably out of the box (XOR: 4/4 with the plain defaults),
    while a small ReLU net can fall into a dead-unit trap on XOR
    with this seed. For deeper nets on real data, pass
    hidden="relu" -- that is what the MNIST benchmarks use.

    Same engine as NeuralNetwork (src/neuralnet.py) underneath -- this
    class only picks sensible defaults and accepts plain labels::

        m = MLP([784, 128, 10])
        m.fit(X, y)            # y = integer labels 0..9
        m.predict(X)           # -> predicted labels
        m.score(X, y)          # -> accuracy (or R^2 for regression)
        m.save("model.json")   # MLP.load("model.json") brings it back
    """

    def __init__(self, sizes, hidden="tanh", task="classification",
                 seed=42, class_names=None):
        if task not in ("classification", "regression"):
            raise ValueError(
                f"task must be 'classification' or 'regression', "
                f"got {task!r}")
        if len(sizes) < 2:
            raise ValueError("need at least input and output sizes")
        self.sizes = list(sizes)
        self.hidden = hidden
        self.task = task
        self.seed = seed
        self.class_names = (list(class_names) if class_names is not None
                            else None)
        # The preprocessor turns raw inputs into what the network was
        # trained on. None = identity. The registry sets "mnist14" for
        # shipped MNIST / Fashion MLPs, which were trained on 28x28
        # images downscaled to 14x14 (196 inputs).
        self._preprocess = None
        if task == "regression":
            output, loss = "linear", "mse"
        elif sizes[-1] == 1:
            output, loss = "sigmoid", "bce"
        else:
            output, loss = "softmax", "ce"
        self.output = output
        self.loss = loss
        self.net = NeuralNetwork(sizes, hidden=hidden, output=output,
                                 loss=loss, seed=seed)

    # -- construction from an existing network ------------------------------
    @classmethod
    def _from_net(cls, net, preprocess=None, class_names=None):
        """Wrap an already-built NeuralNetwork (used by load())."""
        obj = cls.__new__(cls)
        obj.net = net
        obj.sizes = list(net.layer_sizes)
        obj.loss = net.loss
        obj.task = "regression" if net.loss == "mse" else "classification"
        hidden = output = None
        for layer in net.layers:
            if isinstance(layer, Activation):
                output = layer.name
                if hidden is None:
                    hidden = layer.name
        obj.hidden = hidden or "relu"
        obj.output = output or "softmax"
        obj.seed = 42
        obj.class_names = class_names
        obj._preprocess = preprocess
        return obj

    # -- input handling ------------------------------------------------------
    def _prepare(self, X):
        """Batch of raw inputs -> batch the network understands."""
        batch = _as_batch(X)
        if self._preprocess == "mnist14":
            return [_downscale_14x14_flat(x) for x in batch]
        return [list(map(float, x)) for x in batch]

    def _targets(self, y):
        """Plain labels -> the target vectors NeuralNetwork.fit needs."""
        if self.task == "regression":
            # y = numbers (or [number] lists)
            return [[float(v[0] if isinstance(v, list) else v)]
                    for v in y]
        if isinstance(y[0], list):  # already target vectors (one-hot,
            # or [0]/[1] for binary) -- use as-is
            return [[float(v) for v in row] for row in y]
        if self.sizes[-1] == 1:
            return [[float(v)] for v in y]
        return [_one_hot(int(v), self.sizes[-1]) for v in y]

    # -- the unified API -----------------------------------------------------
    def fit(self, X, y, epochs=1000, lr=0.1, batch_size=32, verbose=False):
        """Train on X (list of input vectors) and y (plain labels).

        Returns the list of per-epoch average losses. Defaults solve
        small problems out of the box (XOR: 4/4; a straight line:
        R^2 ~= 0.999 measured) and are a sane starting point for bigger ones --
        pass explicit epochs/lr for real datasets (see examples/:
        MNIST uses epochs=5, hidden="relu").
        """
        Xp = self._prepare(X)
        yt = self._targets(y)
        return self.net.fit(Xp, yt, epochs=epochs, lr=lr,
                            batch_size=batch_size,
                            log_every=epochs // 5 if verbose else 0,
                            verbose=verbose)

    def predict_proba(self, X):
        """Raw network outputs (probabilities for classification)."""
        single = _is_single_sample(X)
        batch = self._prepare(X)
        out = [self.net.predict_proba(x) for x in batch]
        return out[0] if single else out

    def predict(self, X):
        """Predicted label (classification) or number (regression).

        One sample in -> one answer out; a batch in -> a list out.
        """
        single = _is_single_sample(X)
        batch = self._prepare(X)
        if self.task == "regression":
            out = [self.net.predict_proba(x)[0] for x in batch]
        else:
            out = [self.net.predict(x) for x in batch]
        return out[0] if single else out

    def predict_name(self, X):
        """predict() with class names instead of numbers (when the
        model knows them -- registry models do)."""
        preds = self.predict(X)
        single = not isinstance(preds, list)
        preds = [preds] if single else preds
        if self.class_names is None:
            names = [str(p) for p in preds]
        else:
            names = [self.class_names[p] for p in preds]
        return names[0] if single else names

    def score(self, X, y):
        """Classification -> accuracy (fraction correct).
        Regression -> R^2 (1 is perfect, 0 means 'guess the mean')."""
        preds = self.predict(X)
        if isinstance(preds, (int, float)):
            preds = [preds]
        if self.task == "regression":
            return _r2_score([float(v) for v in y],
                             [float(p) for p in preds])
        labels = [int(v) for v in y]
        correct = sum(1 for p, t in zip(preds, labels) if p == t)
        return correct / len(labels) if labels else 0.0

    def summary(self):
        lines = [self.net.summary()]
        if self._preprocess == "mnist14":
            lines.append("  Input preprocessing: raw 28x28 image -> "
                         "14x14 (2x2 block average), pixels / 255")
        if self.class_names is not None:
            lines.append("  Classes: " + ", ".join(self.class_names))
        return "\n".join(lines)

    # -- persistence ---------------------------------------------------------
    def save(self, path):
        """Save the trained weights (the repo's standard checkpoint
        format -- also readable by checkpoint.load_model).

        Note: the file stores the network, not the registry's input
        preprocessing. A model saved from ``load("mnist")`` and
        reloaded with ``MLP.load()`` expects the 196-dim downscaled
        inputs; load it through the registry again to get the raw
        784-pixel behaviour back.
        """
        return _ckpt_save(self.net, path)

    @classmethod
    def load(cls, path):
        """Load a model saved by MLP.save() -- or one of the shipped
        MLP weight files (data/mnist_model.json,
        data/fashion_mlp_model.json), which use their own older
        format. Shipped files get their 28x28 -> 14x14 preprocessing
        attached, so predict() takes raw images.
        """
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("format") \
                == "neuralnet-checkpoint-v1":
            return cls._from_net(_ckpt_load(path))
        if isinstance(data, dict) and isinstance(
                data.get("layers"), list) \
                and isinstance(data.get("architecture"), list):
            return cls._from_shipped(data, path)
        raise ValueError(
            f"{path!r}: not a recognised MLP file "
            f"(expected the checkpoint format or the shipped "
            f"mnist/fashion MLP format)")

    @classmethod
    def _from_shipped(cls, data, path):
        arch = [int(s) for s in data["architecture"]]
        hidden = data.get("hidden_activation", "relu")
        output = data.get("output_activation", "softmax")
        loss = _LOSS_NAMES.get(str(data.get("loss", "ce")).lower(), "ce")
        net = NeuralNetwork(arch, hidden=hidden, output=output,
                            loss=loss, seed=int(data.get("seed", 42)))
        layers = data["layers"]
        dense_layers = [l for l in net.layers if isinstance(l, Dense)]
        if len(layers) != len(dense_layers):
            raise ValueError(
                f"{path!r}: expected {len(dense_layers)} Dense layers, "
                f"file has {len(layers)}")
        for layer, saved in zip(dense_layers, layers):
            layer.W = [[float(v) for v in row] for row in saved["W"]]
            layer.b = [float(v) for v in saved["b"]]
        preprocess = "mnist14" if arch[0] == 196 else None
        class_names = None
        if data.get("dataset") == "Fashion-MNIST":
            class_names = list(FASHION_CLASSES)
        return cls._from_net(net, preprocess=preprocess,
                             class_names=class_names)


# ---------------------------------------------------------------------------
# CNN -- image classification (MNIST digits, Fashion, CIFAR-10, letters)
# ---------------------------------------------------------------------------

class CNN:
    """A small convolutional network for square images.

    Architecture (the same one benchmarks/run_cnn.py measured, and
    run_cifar10.py for 3-channel images)::

        image -> Conv2D(filters, 3x3, ReLU) -> MaxPool2D(2x2)
              -> flatten -> Dense(hidden, ReLU) -> Dense(classes, softmax)

    The input is downscaled 2x for speed (28x28 -> 14x14, 32x32 ->
    16x16), exactly as the benchmarks do. ``channels`` / ``size``
    describe the RAW image: 1 channel / 28 for MNIST, Fashion and
    EMNIST letters; 3 channels / 32 for CIFAR-10::

        c = CNN(num_classes=10)                    # MNIST digits
        c = CNN(num_classes=10, channels=3, size=32)  # CIFAR-10
        c = CNN(num_classes=26)                    # letters (A-Z)
        c.fit(X_images, y)       # X = flat pixel lists (0-255 or 0-1)
        c.predict(X_images)      # -> labels
    """

    def __init__(self, num_classes=10, channels=1, size=28,
                 conv_filters=8, hidden=64, seed=42):
        if channels not in (1, 3):
            raise ValueError(f"channels must be 1 or 3, got {channels}")
        if size % 2 != 0:
            raise ValueError(f"size must be even, got {size}")
        down = size // 2
        pooled = (down - 2) // 2
        if pooled < 1:
            raise ValueError(f"size {size} is too small for this CNN")
        self.num_classes = num_classes
        self.channels = channels
        self.size = size
        self.conv_filters = conv_filters
        self.hidden = hidden
        self.seed = seed
        self.down = down
        self.pooled = pooled
        self.flat_size = conv_filters * pooled * pooled
        self.conv = Conv2D(channels, conv_filters, 3, padding="valid",
                           seed=seed)
        self.pool = MaxPool2D(2)
        rng = random.Random(seed)
        self.dense1 = Dense(self.flat_size, hidden, rng, init="he")
        self.act1 = Activation("relu")
        self.dense2 = Dense(hidden, num_classes, rng, init="xavier")
        self.trainable = [self.conv, self.dense1, self.dense2]
        self.class_names = None

    # -- input handling ------------------------------------------------------
    def _prepare(self, x):
        """One raw image -> [C][down][down] floats in [0, 1].

        Accepts a flat pixel list (0-255 ints or 0-1 floats, channel
        major for colour) or an already-downscaled [C][H][W] tensor.
        """
        if isinstance(x[0], list):
            if isinstance(x[0][0], list):
                return x  # already [C][H][W]
            return [x]    # [H][W] single channel
        flat = [float(v) for v in x]
        if len(flat) != self.channels * self.size * self.size:
            raise ValueError(
                f"CNN: expected a flat image of "
                f"{self.channels * self.size * self.size} pixels "
                f"({self.channels}x{self.size}x{self.size}), "
                f"got {len(flat)}")
        if flat and max(flat) > 1.0:
            flat = [v / 255.0 for v in flat]
        return _downscale_2x2_flat(flat, self.channels, self.size)

    # -- forward / backward (same maths as benchmarks/run_cnn.py) -----------
    def forward(self, x):
        """x: prepared [C][H][W] -> softmax probabilities."""
        c = self.conv.forward(x)
        a = _relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(_flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        return softmax(z)

    def _forward_train(self, x):
        c = self.conv.forward(x)
        a = _relu3d(c)
        p = self.pool.forward(a)
        h = self.dense1.forward(_flatten3d(p))
        ha = self.act1.forward(h)
        z = self.dense2.forward(ha)
        return softmax(z), a

    def _backward(self, probs, y_onehot, relu_out):
        grad = cross_entropy_grad(probs, y_onehot)
        grad = self.dense2.backward(grad)
        grad = self.act1.backward(grad)
        grad = self.dense1.backward(grad)
        grad3 = _unflatten3d(grad, self.conv_filters,
                             self.pooled, self.pooled)
        grad3 = self.pool.backward(grad3)
        grad3 = _relu3d_backward(grad3, relu_out)
        self.conv.backward(grad3)

    def zero_grad(self):
        for layer in self.trainable:
            layer.zero_grad()

    # -- the unified API -----------------------------------------------------
    def fit(self, X, y, epochs=1, lr=0.003, batch_size=32, verbose=False):
        """Train on flat images X and integer labels y (Adam).

        Returns the list of per-epoch average losses. Defaults match
        benchmarks/run_cnn.py. Pure-Python convolution is slow: one
        epoch on 200 MNIST images takes ~1 minute, so quickstart and
        tests use tiny subsets on purpose.
        """
        Xp = [self._prepare(x) for x in X]
        y_oh = [_one_hot(int(t), self.num_classes) for t in y]
        opt = Adam(lr=lr)
        rng = random.Random(self.seed)
        history = []
        n = len(Xp)
        for epoch in range(1, epochs + 1):
            idx = list(range(n))
            rng.shuffle(idx)
            epoch_loss = 0.0
            for start in range(0, n, batch_size):
                batch = idx[start:start + batch_size]
                self.zero_grad()
                batch_loss = 0.0
                for i in batch:
                    probs, relu_out = self._forward_train(Xp[i])
                    batch_loss += cross_entropy_loss(probs, y_oh[i])
                    self._backward(probs, y_oh[i], relu_out)
                for layer in self.trainable:
                    _scale_grads_in_place(layer, 1.0 / len(batch))
                opt.step(self.trainable)
                epoch_loss += batch_loss
            epoch_loss /= n
            history.append(epoch_loss)
            if verbose:
                print(f"  epoch {epoch:6d}  loss {epoch_loss:.6f}")
        return history

    def predict_proba(self, X):
        single = _cnn_is_single(X)
        batch = [X] if single else list(X)
        out = [self.forward(self._prepare(x)) for x in batch]
        return out[0] if single else out

    def predict(self, X):
        single = _cnn_is_single(X)
        batch = [X] if single else list(X)
        out = []
        for x in batch:
            # One forward pass per image (the argmax key must not
            # re-run forward() once per class -- that made batch
            # predict ~num_classes times slower for identical
            # results; caught 2026-12-21 timing a full letters eval).
            probs = self.forward(self._prepare(x))
            out.append(max(range(self.num_classes),
                           key=lambda i: probs[i]))
        return out[0] if single else out

    def predict_name(self, X):
        preds = self.predict(X)
        single = not isinstance(preds, list)
        preds = [preds] if single else preds
        if self.class_names is None:
            names = [str(p) for p in preds]
        else:
            names = [self.class_names[p] for p in preds]
        return names[0] if single else names

    def score(self, X, y):
        preds = self.predict(X)
        if isinstance(preds, int):
            preds = [preds]
        labels = [int(v) for v in y]
        correct = sum(1 for p, t in zip(preds, labels) if p == t)
        return correct / len(labels) if labels else 0.0

    def summary(self):
        conv_params = (self.conv_filters * self.channels * 3 * 3
                       + self.conv_filters)
        d1 = self.flat_size * self.hidden + self.hidden
        d2 = self.hidden * self.num_classes + self.num_classes
        lines = [
            f"CNN  {self.channels}x{self.size}x{self.size} "
            f"-> downscale {self.down}x{self.down} "
            f"-> Conv2D({self.conv_filters}, 3x3, ReLU) -> MaxPool2D(2x2)",
            f"     -> flatten ({self.flat_size}) -> Dense({self.hidden}, "
            f"ReLU) -> Dense({self.num_classes}, softmax)  loss=ce",
            f"  Conv2D  {self.channels} -> {self.conv_filters}  "
            f"({conv_params} params)",
            f"  Dense   {self.flat_size} -> {self.hidden}  ({d1} params)",
            f"  Dense   {self.hidden} -> {self.num_classes}  ({d2} params)",
            f"  Total trainable parameters: {conv_params + d1 + d2}",
        ]
        if self.class_names is not None:
            lines.append("  Classes: " + ", ".join(self.class_names))
        return "\n".join(lines)

    # -- persistence ---------------------------------------------------------
    def save(self, path):
        """Save the trained weights as JSON (format 'nn-cnn-v1')."""
        data = {
            "format": "nn-cnn-v1",
            "config": {
                "num_classes": self.num_classes,
                "channels": self.channels,
                "size": self.size,
                "conv_filters": self.conv_filters,
                "hidden": self.hidden,
                "seed": self.seed,
            },
            "layers": {
                "conv": {"W": self.conv.W, "b": self.conv.b},
                "dense1": {"W": self.dense1.W, "b": self.dense1.b},
                "dense2": {"W": self.dense2.W, "b": self.dense2.b},
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        return path

    @classmethod
    def load(cls, path):
        """Load a CNN saved by CNN.save() -- or one of the shipped
        CNN weight files (data/cnn_model.json,
        data/cnn_digit_model.json, data/fashion_cnn_model.json,
        data/cifar10_model.json), whose config is inferred from the
        weight shapes.
        """
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        layers = data.get("layers")
        if not isinstance(layers, dict) or not {"conv", "dense1",
                                                "dense2"} <= set(layers):
            raise ValueError(
                f"{path!r}: not a recognised CNN file "
                f"(expected 'nn-cnn-v1' or the shipped CNN format)")
        cfg = data.get("config")
        if isinstance(cfg, dict) and data.get("format") == "nn-cnn-v1":
            obj = cls(num_classes=int(cfg["num_classes"]),
                      channels=int(cfg["channels"]),
                      size=int(cfg["size"]),
                      conv_filters=int(cfg["conv_filters"]),
                      hidden=int(cfg["hidden"]),
                      seed=int(cfg.get("seed", 42)))
        else:
            obj = cls._from_shipped(data, path)
        obj.conv.W = layers["conv"]["W"]
        obj.conv.b = list(layers["conv"]["b"])
        obj.dense1.W = layers["dense1"]["W"]
        obj.dense1.b = list(layers["dense1"]["b"])
        obj.dense2.W = layers["dense2"]["W"]
        obj.dense2.b = list(layers["dense2"]["b"])
        return obj

    @classmethod
    def _from_shipped(cls, data, path):
        """Rebuild a CNN from a shipped weight file, inferring the
        config from the weight shapes (the file stores no channels /
        image size)."""
        conv_w = data["layers"]["conv"]["W"]
        filters = len(conv_w)
        channels = len(conv_w[0])
        hidden = len(data["layers"]["dense1"]["W"])
        flat = len(data["layers"]["dense1"]["W"][0])
        num_classes = len(data["layers"]["dense2"]["W"])
        pooled_sq, rem = divmod(flat, filters)
        pooled = math.isqrt(pooled_sq)
        if rem != 0 or pooled * pooled != pooled_sq or pooled < 1:
            raise ValueError(
                f"{path!r}: cannot infer the CNN shape from the "
                f"weights (flat={flat}, filters={filters})")
        size = (pooled * 2 + 2) * 2
        obj = cls(num_classes=num_classes, channels=channels, size=size,
                  conv_filters=int(data.get("conv_filters", filters)),
                  hidden=int(data.get("hidden", hidden)),
                  seed=int(data.get("seed", 42)))
        if data.get("dataset") == "Fashion-MNIST":
            obj.class_names = list(FASHION_CLASSES)
        elif channels == 3:
            obj.class_names = list(CIFAR10_CLASSES)
        elif isinstance(data.get("letters"), str) \
                and len(data["letters"]) == num_classes:
            obj.class_names = list(data["letters"])
        return obj


# ---------------------------------------------------------------------------
# Text -- a tiny GPT that learns to continue your writing
# ---------------------------------------------------------------------------

class Text:
    """A small character-level GPT (a transformer, from scratch).

    Give it text, train a few steps, ask it to continue a prompt::

        t = Text("To be, or not to be, that is the question. "
                 "To sleep, perchance to dream.")  # >= ~50 chars
        t.fit(steps=30)
        t.generate("To be", n_new=60)

    Honest warning, same as the rest of the repo: a tiny model trained
    for a few dozen steps writes mostly garbled text with real words
    scattered in it. The shipped model (``load("gpt")``, 300 steps,
    val loss 2.44) is better but still not coherent -- and neither is
    the long run (``load("gpt-long")``, 3,250 steps, val loss 1.91):
    ~69% real words (44/64, small sample) and working punctuation,
    but still no followable sentence. Even the longest run
    (``load("gpt-longrun")``, 15,000 steps, best-val weights at
    step 14,250, val loss 1.6178) still writes garbled text: on a
    big real-word eval (~1,200 words per model) it scored 83.19%
    vs 84.29% for ``gpt-lrdecay``, a difference that is not
    statistically significant (p ~ 0.47), despite the lower val
    loss (1.6178 vs 1.7238). A 200-step ultra-low-LR pilot from
    these weights (Dec 2026) did not meet its pre-registered bar
    (val 1.6193, real-word 83.97% (1011/1204)); the shipped
    weights are unchanged. Readable text needs a much lower val
    loss (see list_models(), entry "gpt-longrun").

    Defaults are deliberately tiny (1 layer, 32 wide, 32-token
    context) so ``fit()`` finishes in seconds. Pass explicit
    ``n_layer`` / ``n_embd`` / ``block_size`` for a bigger model.
    """

    def __init__(self, text=None, corpus_path=None, n_layer=1, n_embd=32,
                 n_head=2, block_size=32, d_ff=None, seed=42):
        if text is None and corpus_path is None:
            raise ValueError(
                "Text needs text=... or corpus_path=... (a string to "
                "learn from)")
        if text is None:
            text = load_corpus(corpus_path)
        self.text = text
        self.weights_source = None
        self.tok = CharTokenizer.from_text(text)
        self.model = GPT(self.tok.vocab_size, n_layer=n_layer,
                         n_embd=n_embd, n_head=n_head,
                         block_size=block_size, d_ff=d_ff, seed=seed)
        self.n_layer = n_layer
        self.n_embd = n_embd
        self.n_head = n_head
        self.block_size = block_size
        self.seed = seed

    @classmethod
    def _from_gpt(cls, model, tok, weights_source=None):
        """Wrap an already-built GPT + tokenizer (used by load()).

        ``weights_source`` records which file the weights were read
        from (registry loads that have a choice of source, e.g.
        gpt-longrun's demo JS vs local raw JSON); None when the
        caller did not say.
        """
        obj = cls.__new__(cls)
        obj.model = model
        obj.tok = tok
        obj.text = None
        obj.weights_source = weights_source
        obj.n_layer = model.n_layer
        obj.n_embd = model.n_embd
        obj.n_head = model.n_head
        obj.block_size = model.block_size
        obj.seed = model.seed
        return obj

    def fit(self, steps=30, lr=0.004, batch_size=4, verbose=False):
        """Train on the text for ``steps`` optimiser steps (Adam).

        Returns the history dict from gpt.train_gpt (per-log-step
        train losses, initial/final validation loss). A 90/10
        train/val split is used. Very short texts train with a
        shorter context window (the model needs more tokens than the
        window in both splits); texts under ~50 characters are
        rejected with a clear error.
        """
        ids = self.tok.encode(self.text)
        if len(ids) < 50:
            raise ValueError(
                f"Text.fit: text is too short ({len(ids)} characters); "
                f"give at least ~50 characters so there is something "
                f"to train on and something to validate on")
        n_val = max(1, len(ids) // 10)
        train_ids, val_ids = ids[:-n_val], ids[-n_val:]
        # train_gpt samples random windows of block_size from both
        # splits, so the window must fit inside the smaller split.
        eff_block = min(self.block_size,
                        max(4, len(ids) // 12),
                        len(val_ids) - 1, len(train_ids) - 1)
        return train_gpt(self.model, train_ids, val_ids, steps=steps,
                         batch_size=batch_size,
                         block_size=eff_block, lr=lr,
                         log_fn=print if verbose else None)

    def generate(self, prompt, n_new=50, temperature=1.0, top_k=None,
                 seed=1234):
        """Continue ``prompt`` with ``n_new`` new characters.

        temperature=0 is greedy (always the most likely next
        character). Every character of the prompt must appear in the
        training text -- otherwise the tokenizer raises ValueError.
        Returns the full text (prompt + continuation).
        """
        ids = self.tok.encode(prompt)
        out = self.model.generate(ids, n_new, temperature=temperature,
                                  top_k=top_k, seed=seed)
        return self.tok.decode(out)

    def summary(self):
        return (f"Text (tiny GPT)  vocab={self.tok.vocab_size} "
                f"n_layer={self.n_layer} n_embd={self.n_embd} "
                f"n_head={self.n_head} block_size={self.block_size}\n"
                f"  Total trainable parameters: "
                f"{self.model.num_parameters():,}")

    def save(self, path):
        """Save the tokenizer + trained weights as JSON
        (format 'nn-text-v1')."""
        data = {"format": "nn-text-v1",
                "chars": self.tok.chars,
                "model": self.model.get_weights()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    @classmethod
    def load(cls, path, corpus_path=None):
        """Load a Text model saved by Text.save() -- or a shipped GPT
        weight file (data/gpt_model.json, data/gpt_model_300.json),
        in which case the tokenizer is rebuilt from the Tiny
        Shakespeare corpus (or ``corpus_path`` if given) -- or the
        browser demo's JS weights (demo/gpt_longrun_weights.js:
        ``const GPT_WEIGHTS = {...}; const GPT_CHARS = [...];``),
        which carry their own character vocab, so no corpus file
        is needed for those. ``.weights_source`` records ``path``.
        """
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if _GPT_WEIGHTS_JS_MARKER in text:
            data, chars = _parse_gpt_weights_js(text, path)
            return _build_text_from_gpt_data(data, chars, path)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path!r}: not a recognised Text/GPT file "
                f"(not JSON, and no "
                f"{_GPT_WEIGHTS_JS_MARKER.strip()!r} assignment; "
                f"JSON error: {exc})") from exc
        if isinstance(data, dict) and data.get("format") == "nn-text-v1":
            tok = CharTokenizer(data["chars"])
            model = GPT(**data["model"]["config"])
            model.set_weights(data["model"])
            return cls._from_gpt(model, tok, weights_source=path)
        if isinstance(data, dict) and "config" in data:
            corpus = corpus_path or SHAKESPEARE
            if not os.path.exists(corpus):
                raise FileNotFoundError(
                    f"Text.load({path!r}): shipped GPT weights "
                    f"store no tokenizer, so it is rebuilt from "
                    f"the corpus -- but {corpus!r} is missing. "
                    f"data/tiny_shakespeare.txt ships in this "
                    f"repo (restore it with: git checkout -- "
                    f"data/tiny_shakespeare.txt), or pass "
                    f"corpus_path=... pointing at the same text")
            model = GPT(**data["config"])
            model.set_weights(data)
            tok = CharTokenizer.from_text(load_corpus(corpus))
            if tok.vocab_size != model.vocab_size:
                raise ValueError(
                    f"{path!r}: tokenizer vocab "
                    f"({tok.vocab_size}) does not match the model "
                    f"({model.vocab_size})")
            return cls._from_gpt(model, tok, weights_source=path)
        raise ValueError(
            f"{path!r}: not a recognised Text/GPT file "
            f"(expected 'nn-text-v1' or GPT weights)")


# ---------------------------------------------------------------------------
# gpt-longrun weights -- read from the in-repo demo JS file
# ---------------------------------------------------------------------------

# The shipped longrun weights in the repo are the browser demo's JS
# file: a header comment, ``const GPT_WEIGHTS = {...};`` (the same
# plain-JSON dict GPT.get_weights() writes, plus a
# "num_parameters" count), then ``const GPT_CHARS = [...];`` (the
# character vocab, in tokenizer order), then a small window shim.
# So the standard library can read it exactly like the gan-v6 demo
# weights: find each marker, raw_decode the JSON that follows. No
# JavaScript is executed.
#
# The full-precision raw JSON (data/gpt_model_longrun_best.json,
# best-val weights at step 14,250 of 15,000, val loss 1.6178) is
# kept local, NOT in the repo -- reading the JS file is what makes
# load("gpt-longrun") work in a fresh clone, and because the JS
# file also carries GPT_CHARS, not even data/tiny_shakespeare.txt
# is needed. Parity, measured 2026-12-21 against the local raw
# JSON (benchmarks/gpt_longrun_registry_2026-12-21.md): the JS
# export is NOT rounded or quantized -- all 107,461 numeric leaves
# are bit-exact vs the raw JSON (max abs diff 0.0; the only extra
# key is "num_parameters": 107453), logits are identical (max diff
# 0.0 on 3 prompts) and same-seed sampled/greedy generations are
# character-identical. One name, one model, everywhere.
_GPT_WEIGHTS_JS_MARKER = "const GPT_WEIGHTS = "
_GPT_CHARS_JS_MARKER = "const GPT_CHARS = "
_GPT_LONGRUN_FALLBACK_JSON = os.path.join(
    "data", "gpt_model_longrun_best.json")


def _gpt_param_count(cfg):
    """Trainable-parameter count implied by a GPT config dict."""
    vocab, embd = cfg["vocab_size"], cfg["n_embd"]
    d_ff, n_layer = cfg["d_ff"], cfg["n_layer"]
    per_block = (4 * embd * embd            # Wq/Wk/Wv/Wo
                 + 4 * embd                 # ln1/ln2 gamma+beta
                 + d_ff * embd + d_ff       # W1, b1
                 + embd * d_ff + embd)      # W2, b2
    return (vocab * embd                    # tok_emb
            + n_layer * per_block
            + 2 * embd                      # ln_f gamma+beta
            + vocab * embd + vocab)         # W_head, b_head


def _validate_gpt_weights_data(data, chars, path):
    """Check a parsed GPT weights dict + vocab really fit together.

    Raises ValueError with the exact mismatch instead of building
    a half-broken model from a truncated or wrong file (the same
    discipline as _validate_gan_v6_data). Shape checks matter
    here: GPT.set_weights() deep-copies without checking shapes,
    so a wrong-shaped file would otherwise crash later, inside
    forward(), with a cryptic IndexError.
    """
    def fail(msg):
        raise ValueError(f"{path!r}: {msg}")

    if not isinstance(data, dict) \
            or not isinstance(data.get("config"), dict):
        fail("not GPT weights (expected a dict with a 'config' "
             "dict, as GPT.get_weights() writes)")
    cfg = data["config"]
    for key in ("vocab_size", "n_layer", "n_embd", "n_head",
                "block_size", "d_ff"):
        value = cfg.get(key)
        if not isinstance(value, int) or isinstance(value, bool) \
                or value < 1:
            fail(f"config[{key!r}] must be a positive int, got "
                 f"{value!r}")
    if cfg["n_embd"] % cfg["n_head"] != 0:
        fail(f"config n_embd={cfg['n_embd']} is not divisible by "
             f"n_head={cfg['n_head']}")
    vocab, embd, d_ff = (cfg["vocab_size"], cfg["n_embd"],
                         cfg["d_ff"])
    if not isinstance(chars, list) or len(chars) != vocab \
            or any(not isinstance(c, str) or len(c) != 1
                   for c in chars):
        fail(f"character vocab must be {vocab} single-character "
             f"strings (config vocab_size), got "
             f"{chars!r:.120}")
    if len(set(chars)) != vocab:
        fail("character vocab contains duplicates")
    if chars != sorted(chars):
        # CharTokenizer sorts the vocab; the embedding rows are in
        # file order, so an unsorted vocab would silently map
        # every character to the wrong row.
        fail("character vocab is not in sorted (tokenizer) order; "
             "refusing to guess the row mapping")
    if "num_parameters" in data \
            and data["num_parameters"] != _gpt_param_count(cfg):
        fail(f"num_parameters={data['num_parameters']!r} does not "
             f"match the config ({_gpt_param_count(cfg)})")

    def check_vector(name, vec, length):
        if not isinstance(vec, list) or len(vec) != length \
                or any(not isinstance(v, (int, float))
                       or isinstance(v, bool)
                       or not math.isfinite(v) for v in vec):
            fail(f"{name} must be {length} finite numbers")

    def check_matrix(name, mat, rows, cols):
        if not isinstance(mat, list) or len(mat) != rows:
            fail(f"{name} must be a {rows}x{cols} matrix")
        for i, row in enumerate(mat):
            check_vector(f"{name}[{i}]", row, cols)

    check_matrix("tok_emb", data.get("tok_emb"), vocab, embd)
    check_matrix("W_head", data.get("W_head"), vocab, embd)
    check_vector("b_head", data.get("b_head"), vocab)
    check_vector("ln_f_gamma", data.get("ln_f_gamma"), embd)
    check_vector("ln_f_beta", data.get("ln_f_beta"), embd)
    blocks = data.get("blocks")
    if not isinstance(blocks, list) \
            or len(blocks) != cfg["n_layer"]:
        fail(f"blocks must be a list of {cfg['n_layer']} "
             f"transformer blocks")
    for i, blk in enumerate(blocks):
        if not isinstance(blk, dict):
            fail(f"blocks[{i}] is not a dict")
        for key in ("Wq", "Wk", "Wv", "Wo"):
            check_matrix(f"blocks[{i}].{key}", blk.get(key),
                         embd, embd)
        check_matrix(f"blocks[{i}].W1", blk.get("W1"), d_ff, embd)
        check_vector(f"blocks[{i}].b1", blk.get("b1"), d_ff)
        check_matrix(f"blocks[{i}].W2", blk.get("W2"), embd, d_ff)
        check_vector(f"blocks[{i}].b2", blk.get("b2"), embd)
        for key in ("ln1_gamma", "ln1_beta",
                    "ln2_gamma", "ln2_beta"):
            check_vector(f"blocks[{i}].{key}", blk.get(key), embd)
    return data, chars


def _parse_gpt_weights_js(text, path):
    """Demo GPT JS weights text -> validated (weights, chars).

    Pure stdlib: locate the GPT_WEIGHTS and GPT_CHARS assignments
    and JSON-decode what follows each (the trailing ``;`` and
    window shim are ignored). No JavaScript is executed.
    """
    parsed = {}
    for marker, label in ((_GPT_WEIGHTS_JS_MARKER, "GPT_WEIGHTS"),
                          (_GPT_CHARS_JS_MARKER, "GPT_CHARS")):
        idx = text.find(marker)
        if idx < 0:
            raise ValueError(
                f"{path!r}: no {marker.strip()!r} assignment "
                f"found -- not the GPT demo weights file")
        try:
            parsed[label], _end = json.JSONDecoder().raw_decode(
                text[idx + len(marker):])
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path!r}: {label} is not valid JSON ({exc})"
            ) from exc
    return _validate_gpt_weights_data(
        parsed["GPT_WEIGHTS"], parsed["GPT_CHARS"], path)


def _build_text_from_gpt_data(data, chars, weights_source):
    """Validated weights dict + vocab -> Text (the gpt-longrun API:
    generate(prompt, n_new=..., temperature=..., seed=...), the
    same shape as every other Text registry entry)."""
    cfg = {k: data["config"][k] for k in
           ("vocab_size", "n_layer", "n_embd", "n_head",
            "block_size", "d_ff", "seed", "dropout_p")
           if k in data["config"]}
    model = GPT(**cfg)
    model.set_weights(data)
    return Text._from_gpt(model, CharTokenizer(chars),
                          weights_source=weights_source)


def _load_gpt_longrun(js_path):
    """Registry loader for load("gpt-longrun").

    The model: tiny GPT (107,453 params) trained fresh on the
    FULL Tiny Shakespeare corpus for 15,000 total steps; these
    are the best-val weights (step 14,250, val loss 1.6178 vs
    1.7238 for gpt-lrdecay). Honest caveats, same as the demo
    page: text is still garbled, no coherent sentence, and the
    big-sample real-word fraction was 83.19% (995/1196) vs 84.29%
    (1030/1222) for gpt-lrdecay -- a -1.09pp difference that is not
    statistically significant (95% CI [-4.04, +1.85], p ~ 0.466).
    Lowest val loss (1.6178 vs 1.7238) does not mean readable text
    here.

    Order, deliberately (same rule as _load_gan_v6): the in-repo
    demo JS weights FIRST, the local raw JSON only as a fallback
    if the JS file is missing. Reason: the registry promise is
    "works from repo files", and one name must mean one model
    everywhere -- if the local JSON won where it exists, no local
    test would prove the fresh-clone path. (Measured parity is
    exact anyway: JS vs raw JSON max weight diff 0.0, identical
    logits and generations -- see the note above
    _GPT_WEIGHTS_JS_MARKER.) The object records which file it
    came from in .weights_source either way. The JS path needs
    no corpus file (GPT_CHARS carries the vocab); the raw-JSON
    fallback rebuilds the tokenizer from
    data/tiny_shakespeare.txt and says so if that is missing too.
    """
    if os.path.exists(js_path):
        with open(js_path, encoding="utf-8") as f:
            data, chars = _parse_gpt_weights_js(f.read(), js_path)
        return _build_text_from_gpt_data(data, chars, js_path)
    fallback = os.path.join(REPO_ROOT, _GPT_LONGRUN_FALLBACK_JSON)
    if os.path.exists(fallback):
        # Raw JSON stores no vocab: Text.load rebuilds it from
        # the corpus and raises a clear FileNotFoundError naming
        # the corpus if that is missing as well.
        return Text.load(fallback)
    raise FileNotFoundError(
        f"load('gpt-longrun'): weights not found -- neither the "
        f"in-repo demo weights {js_path!r} "
        f"(demo/gpt_longrun_weights.js, restore it with: "
        f"git checkout -- demo/gpt_longrun_weights.js) nor the "
        f"local raw JSON {fallback!r} "
        f"(data/gpt_model_longrun_best.json, kept local, not in "
        f"this repo) exists. Retrain with "
        f"benchmarks/run_gpt_longrun.py (writes the JSON), copy "
        f"either file from a machine that has it, or use "
        f"load('gpt-lrdecay') -- val loss 1.7238, ships in the "
        f"repo and loads in a fresh clone.")


# ---------------------------------------------------------------------------
# ImageGen -- a GAN that draws new images
# ---------------------------------------------------------------------------

class ImageGen:
    """A vanilla GAN (Goodfellow et al., 2014) that draws 28x28 images.

    The generator turns random noise into an image; the discriminator
    learns to tell real images from generated ones, and the two
    improve by competing::

        g = ImageGen()
        g.fit(X_images)        # X = images scaled to [-1, 1]
        g.generate(n=8)        # -> 8 new images (flat 784, in [-1, 1])

    ``fit()`` also accepts raw MNIST rows (0-255 ints) or [0, 1]
    floats and rescales them for you. Training a GAN in pure Python
    is slow -- the shipped model (``load("gan")``) is the fast way to
    generate images, and its honest limitation is on the tin: it
    fools its discriminator 85% of the time (eval_n=200; a fresh
    draw gave 86%) while drawing bright noise, not digits (mode
    collapse). A second generator with minibatch discrimination
    (``load("gan-v2")``) fixed the identical-output collapse
    (cosine 0.912 in v1 -> 0.65 in v2) but still draws no
    recognisable digits -- a negative result, see list_models().
    The conditional model that does draw readable digits is a
    different architecture and a different class: ``load("gan-v6")``
    returns ImageGenV6 (generate(n=8, digit=7)). ``load("gan")``
    stays this v1 model, unchanged.
    """

    def __init__(self, latent_dim=100, hidden_dim=256, seed=42,
                 alpha=0.2):
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.alpha = alpha
        self.gan = GAN(latent_dim=latent_dim, hidden_dim=hidden_dim,
                       seed=seed, alpha=alpha)

    @classmethod
    def _from_gan(cls, gan):
        obj = cls.__new__(cls)
        obj.gan = gan
        obj.latent_dim = gan.latent_dim
        obj.hidden_dim = gan.hidden_dim
        obj.seed = gan.seed
        obj.alpha = gan.alpha
        return obj

    def generate(self, n=1, seed=None):
        """Draw ``n`` new images from random noise.

        Returns a list of flat 784-float images in [-1, 1] (one image
        if n=1 -- still a list, so ``generate(n=8)`` always gives a
        list of 8). Pass ``seed`` for reproducible noise.
        """
        n = _require_positive_int(n, "n")
        rng = random.Random(seed) if seed is not None else self.gan.rng
        images = []
        for _ in range(n):
            z = [rng.gauss(0.0, 1.0) for _ in range(self.latent_dim)]
            images.append(self.gan.generate(z))
        return images

    def discriminate(self, x):
        """P(real) for one image -- what the discriminator thinks.

        x may be a raw MNIST row (0-255), [0, 1] floats, or [-1, 1]
        floats; it is rescaled the same way as in fit().
        """
        return self.gan.discriminate(self._scale_one(x))

    def _scale_one(self, img):
        """One image -> flat 784 floats in [-1, 1]."""
        flat = [float(v) for v in img]
        if flat and max(flat) > 1.0:      # 0-255 ints
            return [v / 127.5 - 1.0 for v in flat]
        if flat and min(flat) >= 0.0:     # [0, 1] floats
            return [2.0 * v - 1.0 for v in flat]
        return flat                        # already [-1, 1]

    def fit(self, X, epochs=1, batch_size=32, verbose=False, **kwargs):
        """Train on images X (see the class docstring for the accepted
        scales). Returns (d_losses, g_losses): per-epoch average
        discriminator / generator losses."""
        Xs = [self._scale_one(x) for x in X]
        return self.gan.train(Xs, epochs=epochs, batch_size=batch_size,
                              verbose=verbose, **kwargs)

    def summary(self):
        return self.gan.summary()

    def save(self, path):
        """Save the trained G+D weights (format 'gan-weights-v1',
        the same format GAN.save_weights uses)."""
        return self.gan.save_weights(path)

    @classmethod
    def load(cls, path):
        """Load an ImageGen saved by ImageGen.save() -- or a shipped
        GAN weight file (data/gan_model.json)."""
        return cls._from_gan(GAN.load_weights(path))


# ---------------------------------------------------------------------------
# ImageGenV6 -- the conditional DCGAN that draws readable digits
# ---------------------------------------------------------------------------

# The shipped v6 weights in the repo are the browser demo's JS file:
# a header comment, ``const GAN_V6_INFO = {...};``, then
# ``const GAN_V6_WEIGHTS = {...};`` where the weights object is plain
# JSON (tools/export_gan_v6_weights.py writes it, floats rounded to
# 6 decimals), then a small CommonJS export shim. So the standard
# library can read it: find the marker, raw_decode the JSON object.
# The full-precision raw JSON (data/gan_v6_full_model.json) is kept
# local / on Hugging Face, NOT in the repo -- reading the JS file is
# what makes load("gan-v6") work in a fresh clone.
_GAN_V6_JS_MARKER = "const GAN_V6_WEIGHTS = "
_GAN_V6_FALLBACK_JSON = os.path.join("data", "gan_v6_full_model.json")
# Training hyper-parameters of the shipped FULL run. The JS export
# does not carry them (only format/latent_dim/n_classes/alpha +
# weights), so without these the underlying GANv6 object would
# report its constructor defaults (lr_d=2e-4, fm_weight=0.1) --
# numbers this model was NOT trained with. Source:
# benchmarks/gan_v6_full_results.json (60,000 images, 10 epochs,
# lr_g 2e-4, lr_d 1e-4, beta1 0.5, fm_weight 0.25, seed 42). They
# affect only summary()/retraining, never generate().
_GAN_V6_TRAINED = {"seed": 42, "lr": 2e-4, "lr_g": 2e-4,
                   "lr_d": 1e-4, "beta1": 0.5, "fm_weight": 0.25}
# Exact flat weight lengths of the v6 architecture (186,274 params):
# generator fc1 (100+10)->1568, conv 32->16, 16->8, 8->1;
# discriminator conv 1->16, 16->32, fc 1568->1.
_GAN_V6_SHAPES = {
    "generator": {"fc1": (172480, 1568), "conv1": (4608, 16),
                  "conv2": (1152, 8), "conv3": (72, 1)},
    "discriminator": {"conv1": (144, 16), "conv2": (4608, 32),
                      "fc": (1568, 1)},
}


def _validate_gan_v6_data(data, path):
    """Check a parsed v6 weights dict really is the v6 architecture.

    Raises ValueError with the exact mismatch instead of building a
    half-broken model from a truncated or wrong file.
    """
    if not isinstance(data, dict) \
            or data.get("format") != "gan-v6-weights-v1":
        raise ValueError(
            f"{path!r}: not GAN v6 weights (expected format "
            f"'gan-v6-weights-v1', got "
            f"{data.get('format') if isinstance(data, dict) else type(data).__name__!r})")
    if data.get("latent_dim") != 100 or data.get("n_classes") != 10:
        raise ValueError(
            f"{path!r}: expected latent_dim=100, n_classes=10, got "
            f"latent_dim={data.get('latent_dim')!r}, "
            f"n_classes={data.get('n_classes')!r}")
    for net, layers in _GAN_V6_SHAPES.items():
        for layer, (n_w, n_b) in layers.items():
            saved = data.get(net, {}).get(layer, {})
            if len(saved.get("W", [])) != n_w \
                    or len(saved.get("b", [])) != n_b:
                raise ValueError(
                    f"{path!r}: {net}.{layer} has "
                    f"W={len(saved.get('W', []))}, "
                    f"b={len(saved.get('b', []))}; expected "
                    f"W={n_w}, b={n_b}")
    return data


def _parse_gan_v6_weights_js(text, path):
    """demo/gan_v6_weights.js text -> validated weights dict.

    Pure stdlib: locate the GAN_V6_WEIGHTS assignment and
    JSON-decode the object that follows it (the trailing ``;`` and
    CommonJS shim are ignored). No JavaScript is executed.
    """
    idx = text.find(_GAN_V6_JS_MARKER)
    if idx < 0:
        raise ValueError(
            f"{path!r}: no {_GAN_V6_JS_MARKER.strip()!r} assignment "
            f"found -- not the GAN v6 demo weights file")
    try:
        data, _end = json.JSONDecoder().raw_decode(
            text[idx + len(_GAN_V6_JS_MARKER):])
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path!r}: GAN_V6_WEIGHTS is not valid JSON ({exc})"
        ) from exc
    return _validate_gan_v6_data(data, path)


def _build_gan_v6(data, weights_source, trained_hyperparams=False):
    """Weights dict -> ImageGenV6 wrapping a src/gan_v6.py GANv6.

    The GANv6 constructor also loads the frozen digit-CNN critic
    (data/cnn_digit_model.json, the in-repo digit-cnn weights):
    generation does not need the critic, but the object is the real
    training class, so its summary()/critic stay truthful instead
    of half-built. That file is in the repo, so a fresh clone has
    it; if it is missing the constructor's FileNotFoundError says
    exactly which file is gone.
    """
    critic_path = os.path.join(REPO_ROOT, "data",
                               "cnn_digit_model.json")
    if not os.path.exists(critic_path):
        raise FileNotFoundError(
            f"gan-v6: missing frozen-critic weights "
            f"'data/cnn_digit_model.json' (looked at "
            f"{critic_path!r}). Generation needs only the v6 "
            f"weights in {weights_source!r}, but the GANv6 "
            f"object also loads its training critic; that file "
            f"ships in this repo (the digit-cnn weights), so "
            f"restore it with: git checkout -- "
            f"data/cnn_digit_model.json (or re-clone the repo)")
    try:
        from .gan_v6 import GANv6  # noqa: E402  (lazy: pulls gan_v2/v4/v5)
    except ImportError:  # imported as top-level nn (PYTHONPATH=src)
        from gan_v6 import GANv6  # noqa: E402
    kwargs = {
        "latent_dim": data["latent_dim"],
        "seed": data.get("seed", 42),
        "lr": data.get("lr", 2e-4),
        "alpha": data.get("alpha", 0.2),
        "lr_g": data.get("lr_g"),
        "lr_d": data.get("lr_d"),
        "beta1": data.get("beta1", 0.5),
        "fm_weight": data.get("fm_weight", 0.1),
    }
    if trained_hyperparams:
        kwargs.update(_GAN_V6_TRAINED)
    gan = GANv6(**kwargs)
    for net, layers in _GAN_V6_SHAPES.items():
        net_obj = getattr(gan, net)
        for layer in layers:
            layer_obj = getattr(net_obj, layer)
            saved = data[net][layer]
            layer_obj.W = [float(v) for v in saved["W"]]
            layer_obj.b = [float(v) for v in saved["b"]]
            # No hasattr guard: every _GAN_V6_SHAPES layer must
            # invalidate its weight cache here, so a renamed
            # mark_dirty must fail loudly (AttributeError), never
            # silently keep a stale transpose cache.
            layer_obj.mark_dirty()
    return ImageGenV6._from_gan(gan, weights_source)


def _load_gan_v6(js_path):
    """Registry loader for load("gan-v6").

    Order, deliberately: the in-repo demo JS weights FIRST, the
    local full-precision JSON only as a fallback if the JS file is
    missing. Reason: the registry promise is "works from repo
    files", and one name must mean one model everywhere -- if the
    local JSON won where it exists, Boss's machine would silently
    run full-precision weights while a fresh clone ran the
    6-decimal-rounded ones, and no local test would prove the
    fresh-clone path. The rounding cost is measured, not guessed:
    max pixel difference vs the raw JSON model was 4.13e-05 on the
    fixed-seed parity check in
    benchmarks/gan_v6_registry_2026-12-21.md. The object records
    which file it came from in .weights_source either way.
    """
    if os.path.exists(js_path):
        with open(js_path, encoding="utf-8") as f:
            data = _parse_gan_v6_weights_js(f.read(), js_path)
        return _build_gan_v6(data, js_path, trained_hyperparams=True)
    fallback = os.path.join(REPO_ROOT, _GAN_V6_FALLBACK_JSON)
    if os.path.exists(fallback):
        with open(fallback, encoding="utf-8") as f:
            data = _validate_gan_v6_data(json.load(f), fallback)
        return _build_gan_v6(data, fallback)
    raise FileNotFoundError(
        f"gan-v6 weights not found: neither the in-repo demo "
        f"weights {js_path!r} nor the local raw JSON "
        f"{fallback!r} exists")


class ImageGenV6:
    """Conditional DCGAN (GAN v6) that draws a chosen MNIST digit.

    This is the model behind the live demo, trained from scratch in
    pure Python (src/gan_v6.py) on the FULL 60,000-image MNIST set
    for 10 epochs with per-class feature matching on the frozen
    digit CNN's 64-dim hidden features::

        from nn import load, show_image
        g = load("gan-v6")
        imgs = g.generate(n=8, digit=7, seed=1)  # 8 sevens
        imgs = g.generate(digits=[0, 1, 2], seed=1)
        print(show_image(imgs[0]))

    Images are flat 784-float lists in [-1, 1] (28x28, row-major),
    same convention as ImageGen.

    Honest numbers (benchmarks/gan_v6_full_results.json,
    benchmarks/gan_v6_independent_eval.json): conditional accuracy
    198/200 = 99.0% on the frozen critic whose features training
    optimised -- partly teaching to the test; on a fresh 1,000
    samples that critic scores 98.2% and two classifiers never used
    in training score MLP 97.0% / CNN 96.2%. Digits are readable
    but thicker and noisier than real MNIST, digit 5 is weakest
    (~88-89% on the independent classifiers), and the
    discriminator stayed collapsed (mean P(real) 0.455 on real
    images, 0.431 on fakes), so discriminate() is NOT a realism
    score. The digit identity came from feature matching, not from
    the adversarial game.

    load("gan-v6") reads the in-repo demo/gan_v6_weights.js
    (floats rounded to 6 decimals), so it works in a fresh clone;
    the full-precision raw JSON stays local / on Hugging Face.
    .weights_source records the file actually read.
    """

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "ImageGenV6 is inference-only in this API: use "
            "load('gan-v6') or ImageGenV6.load(path). To train "
            "from scratch use src/gan_v6.py (GANv6) -- see "
            "benchmarks/run_gan_v6.py.")

    @classmethod
    def _from_gan(cls, gan, weights_source):
        obj = cls.__new__(cls)
        obj.gan = gan
        obj.latent_dim = gan.latent_dim
        obj.n_classes = 10
        obj.seed = gan.seed
        obj.alpha = gan.alpha
        obj.weights_source = weights_source
        return obj

    def generate(self, n=None, digit=None, digits=None, seed=None):
        """Draw images of a chosen digit (or random digits).

        ``digit=7`` draws only 7s; ``digits=[0, 1, 2]`` draws one
        image per listed digit (n defaults to len(digits));
        neither means a uniform random digit per image. Returns a
        list of flat 784-float images in [-1, 1] -- always a list,
        even for n=1. Pass ``seed`` for reproducible noise (and
        reproducible random digits): with digit/digits given, the
        noise is exactly random.Random(seed).gauss(0, 1) drawn in
        image order, the same convention as ImageGen.generate().
        Pure Python: roughly 0.04 s per image on this machine.
        """
        if digit is not None and digits is not None:
            raise ValueError("pass digit= or digits=, not both")
        if digits is not None:
            if isinstance(digits, (str, bytes)) \
                    or not hasattr(digits, "__iter__"):
                raise ValueError(
                    f"digits must be a list of ints 0-9, "
                    f"got {digits!r}")
            digits = [_require_digit(d) for d in digits]
            if n is None:
                n = len(digits)
            elif n != len(digits):
                raise ValueError(
                    f"n={n} but digits has {len(digits)} entries; "
                    f"they must agree")
        if n is None:
            n = 1
        n = _require_positive_int(n, "n")
        if digit is not None:
            digits = [_require_digit(digit)] * n
        rng = random.Random(seed) if seed is not None else self.gan.rng
        images = []
        for i in range(n):
            target = digits[i] if digits is not None \
                else rng.randrange(self.n_classes)
            z = [rng.gauss(0.0, 1.0) for _ in range(self.latent_dim)]
            images.append(self.gan.generate(z, target))
        return images

    def discriminate(self, x):
        """P(real) for one image, from the v6 discriminator.

        x may be a raw MNIST row (0-255), [0, 1] floats, or [-1, 1]
        floats. WARNING, measured: this discriminator collapsed
        during training (mean P(real) 0.455 real / 0.431 fake), so
        the score says almost nothing about realism -- it is kept
        only so the shipped weights can be inspected exactly.
        """
        flat = [float(v) for v in x]
        if flat and max(flat) > 1.0:      # 0-255 ints
            flat = [v / 127.5 - 1.0 for v in flat]
        elif flat and min(flat) >= 0.0:   # [0, 1] floats
            flat = [2.0 * v - 1.0 for v in flat]
        return self.gan.discriminate(flat)

    def fit(self, *args, **kwargs):
        """The shipped v6 is inference-only through this API.

        Training needs per-class feature centroids and the frozen
        critic (src/gan_v6.py, benchmarks/run_gan_v6.py); a generic
        .fit(X) here would silently train something else.
        """
        raise NotImplementedError(
            "load('gan-v6') is inference-only: retrain with "
            "src/gan_v6.py GANv6 + compute_class_centroids (see "
            "benchmarks/run_gan_v6.py), not ImageGenV6.fit().")

    def summary(self):
        return "\n".join([
            "ImageGenV6 (conditional DCGAN, GAN v6 FULL)  "
            f"latent={self.latent_dim}  n_classes={self.n_classes}  "
            f"seed={self.seed}",
            "  Generator:     z(100)+one-hot(10) -> Dense 1568 "
            "-> 32x7x7 -> up -> Conv 32->16 -> up -> Conv 16->8 "
            "-> Conv 8->1 (tanh)   179,905 params",
            "  Discriminator: 1x28x28 -> Conv 1->16 s2 -> "
            "Conv 16->32 s2 -> Dense 1568->1 (sigmoid)     "
            "6,369 params (collapsed -- see discriminate())",
            "  Total trainable parameters: 186,274",
            f"  Weights source: {self.weights_source}",
            "  Measured: independent MLP 97.0% / CNN 96.2% "
            "conditional accuracy (fresh 1,000); training critic "
            "198/200 = 99.0% (teaching-to-test caveat); readable "
            "digits, thicker/noisier than real MNIST",
        ])

    def save(self, path):
        """Save G+D weights as JSON (format 'gan-v6-weights-v1',
        the same format GANv6.save_weights uses).

        Note: if this model was loaded from the demo JS weights,
        the saved floats are those 6-decimal-rounded values, not
        the full-precision local JSON.
        """
        return self.gan.save_weights(path)

    @classmethod
    def load(cls, path):
        """Load v6 weights from a demo JS file
        (demo/gan_v6_weights.js) or a raw JSON file
        (data/gan_v6_full_model.json format)."""
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if _GAN_V6_JS_MARKER in text:
            data = _parse_gan_v6_weights_js(text, path)
            # The JS export format is produced only by
            # tools/export_gan_v6_weights.py, for the shipped FULL
            # model, so its trained hyper-parameters apply.
            return _build_gan_v6(data, path,
                                 trained_hyperparams=True)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path!r}: neither GAN v6 demo JS weights (no "
                f"{_GAN_V6_JS_MARKER.strip()!r} assignment) nor "
                f"raw JSON weights ({exc})") from exc
        data = _validate_gan_v6_data(parsed, path)
        return _build_gan_v6(data, path)


# ---------------------------------------------------------------------------
# Words -- the word-recognition pipeline (experimental, not a model)
# ---------------------------------------------------------------------------

class Words:
    """Read a drawn word by segmenting it into letters (Track 5).

    This is a *pipeline*, not a trainable model: a drawn word is
    split into letters at the empty columns between strokes, each
    segment is normalised exactly like a single letter and read by
    the Track 4 letter CNN (``load("letters")``), and the letters
    are joined into a word. Nothing here is trained -- so there is
    no ``fit()`` (it raises) and no ``save()``; ``load()`` just
    loads the letter model the pipeline reads with.

    Input to ``predict()`` is one word image: a flat list of 0-255
    pixel values, ``width`` pixels wide and ``height`` rows tall
    (28 rows for the synthetic strips ``wordrec.compose_word``
    builds; a list of rows is accepted too). Output is the word
    string (``""`` when no ink is found)::

        w = load("words")
        # strip = flat 28-row pixel list (0-255), width = uski chaudaai;
        # runnable asal strips: examples/word_example.py (SPEAK/CAUSE/HENCE)
        w.predict(strip, width=140)          # -> "HELLO" (hopefully)
        w.predict_detail(strip, width=140)   # -> ("HELLO", letters, segments)

    Honest headline, measured on 200 synthetic words built from
    held-out EMNIST Letters test images: **50.0% fully right**
    (87.4% of letters right). Letter errors multiply -- a 5-letter
    word at ~87% per letter is right about half the time even with
    perfect segmentation -- and touching letters break the
    segmentation outright (on the same 30 words, segmentation
    errors jump 0/30 -> 13/30 when letters overlap by 2-4 px, and
    whole-word accuracy falls 13/30 -> 2/30). Experimental: use it
    to explore, not to rely on.
    """

    def __init__(self):
        self._wordrec = None
        self._net = None

    @classmethod
    def load(cls, path):
        """Load the pipeline: checks the letters weights exist, then
        loads them through ``src/wordrec.py`` (lazy import -- the
        word pipeline pulls in the benchmark loaders, so it is only
        imported when a word model is actually loaded)."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"words pipeline needs the letters weights at {path!r}")
        try:
            from . import wordrec  # noqa: E402  (lazy: heavy benchmark imports)
        except ImportError:  # imported as top-level nn (PYTHONPATH=src)
            import wordrec  # noqa: E402
        obj = cls()
        obj._wordrec = wordrec
        obj._net = wordrec.load_letter_model()
        return obj

    def _flat_grid(self, grid, width, height):
        """Accept a flat pixel list or a list of rows -> (flat, w, h)."""
        if grid and isinstance(grid[0], list):
            rows = grid
            height = len(rows)
            width = len(rows[0])
            flat = [v for row in rows for v in row]
        else:
            flat = list(grid)
            if width is None:
                raise ValueError(
                    "predict() needs width= for a flat pixel list "
                    "(or pass a list of rows)")
            if height is None:
                height = len(flat) // width
        if len(flat) != width * height:
            raise ValueError(
                f"word image is {len(flat)} pixels, not "
                f"{width}x{height}={width * height}")
        return flat, width, height

    def predict(self, grid, width=None, height=28):
        """-> the recognised word string ("" when no ink is found)."""
        word, _, _ = self.predict_detail(grid, width, height)
        return word

    def predict_detail(self, grid, width=None, height=28):
        """-> (word, letters, segments): letters is a list of
        (letter, confidence) per segment, segments the [(x0, x1)]
        column ranges the prediction came from."""
        flat, width, height = self._flat_grid(grid, width, height)
        return self._wordrec.recognize_word(
            self._net, flat, width, height)

    def fit(self, *args, **kwargs):
        """Words is a fixed pipeline, not a trainable model."""
        raise NotImplementedError(
            "Words has nothing to train: it segments a word and reads "
            "each letter with the letters CNN (load('letters')).")

    def summary(self):
        return ("Words pipeline (experimental): column-gap segmentation "
                "+ letter CNN (EMNIST Letters, test 88.45% raw / "
                "88.11% canvas, main model only) -- word "
                "accuracy 50.0% on 200 synthetic words, touching "
                "letters break segmentation.")


# ---------------------------------------------------------------------------
# The model registry -- pre-trained models in one line
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    # Fresh-clone audit (2026-12-21): every entry loads from
    # repo files only except "gan", marked "local_only" with
    # "missing_help" -- load() raises a clear FileNotFoundError
    # for it in a fresh clone. Extra files an entry needs beyond
    # its weights are listed in "needs" and checked the same
    # way; a future need that is not in the repo yet can carry
    # "needs_help" with the honest text (no entry does today).
    # See _check_registry_files.
    # -- classifiers: weights in data/, repo files only -------------------
    "mnist": {
        "kind": "mlp",
        "path": "data/mnist_model.json",
        "what": "MLP digit classifier, 196 -> 64 -> 10 "
                "(28x28 downscaled to 14x14)",
        "measured": "test accuracy 96.31% (9,631/10,000 MNIST test)",
        "status": "ready",
    },
    "mnist-cnn": {
        "kind": "cnn",
        "path": "data/cnn_model.json",
        "what": "CNN digit classifier, 14x14x1 -> Conv2D(8, 3x3) "
                "-> MaxPool -> Dense(64) -> 10",
        "measured": "test accuracy 98.17% (9,817/10,000 MNIST test)",
        "status": "ready",
    },
    "digit-cnn": {
        "kind": "cnn",
        "path": "data/cnn_digit_model.json",
        "what": "CNN behind the live digit demo -- same architecture "
                "as mnist-cnn, trained on canvas-augmented digits",
        "measured": "full-10k raw 96.87% (9,687/10,000), "
                "canvas 97.02% (9,702/10,000), hand-drawn "
                "live-browser test 5/5",
        "status": "ready",
    },
    "fashion": {
        "kind": "mlp",
        "path": "data/fashion_mlp_model.json",
        "what": "MLP Fashion-MNIST classifier, 196 -> 64 -> 10 "
                "(T-shirt, trouser, pullover, ...)",
        "measured": "test accuracy 84.85% (8,485/10,000 Fashion test)",
        "status": "ready",
    },
    "fashion-cnn": {
        "kind": "cnn",
        "path": "data/fashion_cnn_model.json",
        "what": "CNN Fashion-MNIST classifier, same architecture as "
                "mnist-cnn",
        "measured": "test accuracy 86.43% (8,643/10,000 Fashion test)",
        "status": "ready",
    },
    "cifar10": {
        "kind": "cnn",
        "path": "data/cifar10_model.json",
        "what": "CNN CIFAR-10 classifier, 16x16x3 -> Conv2D(8, 3x3) "
                "-> MaxPool -> Dense(64) -> 10",
        "measured": "test accuracy 52.18% (5,218/10,000 CIFAR-10 test)",
        "status": "ready",
    },
    "gpt": {
        "kind": "text",
        "path": "data/gpt_model_300.json",
        # Tokenizer is rebuilt from the in-repo corpus.
        "needs": ["data/tiny_shakespeare.txt"],
        "what": "Tiny GPT (2-layer transformer, 107k params) trained "
                "300 steps on Tiny Shakespeare",
        "measured": "val loss 2.44 (8 val batches; from 4.63 "
                "untrained); text is "
                "still mostly garbled -- see the honest note in Text",
        "status": "ready",
    },
    "gan": {
        "kind": "imagegen",
        "path": "data/gan_model.json",
        # Fresh-clone audit 2026-12-21: this file is gitignored
        # (large local-only weights, hosted on Hugging Face), so
        # load("gan") does NOT work in a fresh clone until the
        # file is fetched. It stays v1 -- never silently swapped
        # for gan-v2/gan-v6.
        "local_only": True,
        "missing_help": "data/gan_model.json is gitignored (large "
                        "local-only weights) and is not in a fresh "
                        "clone. Download gan_model.json (9.42 MB) "
                        "from "
                        "https://huggingface.co/Abhi-yadav1/gan-mnist "
                        "and put it at data/gan_model.json, or "
                        "retrain with benchmarks/run_gan.py. For "
                        "readable digits from repo files only, use "
                        "load('gan-v6') instead. (load('gan-v2') "
                        "ships in the repo, but it is a negative "
                        "result with no recognisable digits -- "
                        "see its registry entry.)",
        "what": "Vanilla GAN generator on MNIST (latent 100 -> 256 "
                "-> 784); weights local/Hugging Face only, not in "
                "the repo (see missing-file message)",
        "measured": "fools its discriminator 85% of the time "
                "(eval_n=200, fresh draw 86%; trained on a "
                "2,000-image subset), but mode-collapsed: draws "
                "bright noise, not digits. "
                "NOTE: data/gan_model.json is gitignored -- a "
                "fresh clone must fetch it from Hugging Face "
                "(Abhi-yadav1/gan-mnist) before load('gan') works",
        "status": "ready",
    },
    # -- the "pending" mechanism still exists -- a future entry
    # with status "pending" makes load() raise a clear error
    # instead of pretending -- but no entry uses it today.
    # "ready" means the model is trained and loadable where its
    # files exist; the one entry whose weights are local-only
    # ("gan", above) says so with "local_only": True, and load()
    # explains exactly what is missing in a fresh clone.
    "letters": {
        "kind": "cnn",
        "path": "data/emnist_letter_model.json",
        "what": "CNN letter recogniser, A-Z (26 classes) on EMNIST "
                "Letters -- same API as the digit CNN",
        "measured": "test accuracy 88.45% raw (18,398/20,800 "
                "EMNIST Letters test), canvas 88.11% "
                "(18,327/20,800) -- main model only; the demo's "
                "pair-specialist + GQ-bias wrapper (88.41% raw "
                "(18,390/20,800) / 88.39% canvas "
                "(18,386/20,800), canvas G 71.4%, Q 74.0%; "
                "+0.75 GQ bias pilot-selected on this test set, "
                "not held-out-confirmed) is browser-only and "
                "NOT what load('letters') returns. "
                "(87.79%/87.40% was the older 3-epoch model.)",
        "status": "ready",
    },
    "words": {
        "kind": "pipeline",
        "path": "data/emnist_letter_model.json",
        # src/wordrec.py imports these repo code files at load
        # time (export_digit_model_aug in turn imports the last
        # two -- listed so a missing one fails with the clear
        # registry message, not a bare ImportError).
        "needs": ["src/wordrec.py",
                  "benchmarks/run_emnist_letters.py",
                  "benchmarks/run_cnn.py",
                  "tools/export_digit_model_aug.py",
                  "tools/export_digit_model.py",
                  "tools/synth_digits.py"],
        "what": "Word recognition pipeline (experimental): segment a "
                "drawn word into letters and read each one with the "
                "letters CNN -- load('words').predict(strip, width=...)",
        "measured": "word accuracy 50.0% (100/200 synthetic "
                "words, normal spacing), 87.4% of letters right "
                "(831/951, only in correctly-segmented words); "
                "touching letters break segmentation outright -- "
                "experimental, not reliable. (The browser demo's "
                "pair-specialist wrapper scores 51.5% (103/200) "
                "on the same 200 words; the "
                "Python pipeline here is the plain letter CNN.)",
        "status": "ready",
    },
    "gpt-long": {
        "kind": "text",
        "path": "data/gpt_model_long.json",
        "needs": ["data/tiny_shakespeare.txt"],
        "what": "Tiny GPT trained to its val-loss plateau (3,250 "
                "steps) -- same API as load('gpt'), better text",
        "measured": "val loss 1.91 (best 1.89), 3,250 steps; text "
                "improved but still not mostly-coherent (~69% "
                "real words (44/64, small sample), no followable "
                "sentence)",
        "status": "ready",
    },
    "gpt-lrdecay": {
        "kind": "text",
        "path": "data/gpt_model_lrdecay.json",
        "needs": ["data/tiny_shakespeare.txt"],
        "what": "Tiny GPT continued with cosine LR decay (5,250 "
                "steps) -- same API as load('gpt')",
        "measured": "val loss 1.7238 (final = best), 5,250 steps; "
                "text improved (big-sample real words 84.29% "
                "(1030/1222)) but still not mostly-coherent -- "
                "no followable sentence",
        "status": "ready",
    },
    "gpt-longrun": {
        "kind": "text",
        # In-repo demo weights (weights + character vocab), NOT
        # the raw JSON: data/gpt_model_longrun_best.json is kept
        # local, so reading demo/gpt_longrun_weights.js is what
        # makes this entry work in a fresh clone -- no corpus
        # file needed either, GPT_CHARS carries the vocab. The
        # loader falls back to that local JSON only if the JS
        # file is missing (then the corpus is needed for the
        # tokenizer). JS vs raw JSON parity is exact (max weight
        # diff 0.0, identical logits/generations, measured
        # 2026-12-21 -- benchmarks/gpt_longrun_registry_2026-12-21.md).
        # demo/gpt_longrun_weights.js is in the repo (the live
        # demo loads it) and this loader is src/nn.py itself, so
        # a fresh clone gets this behaviour as-is. The raw JSON
        # stays local and is NOT needed.
        "path": "demo/gpt_longrun_weights.js",
        "what": "Tiny GPT trained fresh on the FULL Tiny Shakespeare "
                "corpus for 15,000 total steps (best-val weights at "
                "step 14,250) -- same API as load('gpt'), lowest val "
                "loss yet; weights read from the in-repo demo JS "
                "file, raw JSON kept local",
        "measured": "val loss 1.6178 at step 14,250 (vs 1.7238 for "
                "gpt-lrdecay); big-sample real-word fraction "
                "83.19% (995/1196) vs 84.29% (1030/1222) for "
                "gpt-lrdecay -- difference -1.09pp, not "
                "statistically significant (95% CI [-4.04, "
                "+1.85]pp, p ~ 0.466; benchmarks/"
                "gpt_realword_big_eval_2026-12-21.md); text still "
                "garbled, no coherent sentence. Weights: demo JS export is "
                "bit-exact vs the local raw JSON (max diff 0.0, "
                "identical same-seed generations), so the "
                "fresh-clone model is the same model, not a "
                "rounded copy",
        "status": "ready",
    },
    "gan-v2": {
        "kind": "imagegen2",
        "path": "data/gan_v2_model.json",
        # Code + weights ship in the repo: src/gan_v2.py and
        # data/gan_v2_model.json (9.64 MB, 9,636,829 bytes).
        # src/gan_v6.py also imports src/gan_v2.py, so that file
        # is load-bearing for gan-v6 too -- do not remove it.
        "needs": ["src/gan_v2.py"],
        "what": "GAN with minibatch discrimination -- the generator "
                "that was supposed to draw real digits (it does "
                "not); negative result, kept for honesty",
        "measured": "minibatch discrimination fixed identical-output "
                "collapse (cosine 0.95 (E0 control) -> 0.65) but "
                "no recognisable "
                "digits -- stopped at epoch 6, negative result. "
                "Code+weights ship in the repo "
                "(src/gan_v2.py + data/gan_v2_model.json, "
                "9.64 MB), so load('gan-v2') works in a fresh "
                "clone; discriminate() is single-sample scoring "
                "where the minibatch features are degenerate, "
                "not a fool rate",
        "status": "ready",
    },
    "gan-v6": {
        "kind": "imagegen6",
        # In-repo demo weights (6-decimal rounded), NOT the raw
        # JSON: data/gan_v6_full_model.json is local / Hugging Face
        # only, so reading demo/gan_v6_weights.js is what makes
        # this entry work in a fresh clone. The loader falls back
        # to that local JSON only if the JS file is missing.
        "path": "demo/gan_v6_weights.js",
        # GANv6 construction also loads the frozen critic weights
        # (in-repo digit-cnn file); generation itself needs only
        # the demo JS weights above. src/gan_v6.py imports
        # gan_v2/gan_v4/gan_v5, so those code files are listed in
        # needs: if one is missing from a clone, load() names it
        # clearly instead of dying on a bare ImportError. All of
        # them ship in the repo.
        "needs": ["data/cnn_digit_model.json",
                  "src/gan_v6.py", "src/gan_v2.py",
                  "src/gan_v4.py", "src/gan_v5.py"],
        "what": "Conditional DCGAN v6 (per-class feature matching, "
                "FULL 60,000 MNIST, 10 epochs) -- draws a chosen "
                "digit: load('gan-v6').generate(n=8, digit=7, "
                "seed=1). Weights read from the in-repo demo JS "
                "file; raw full-precision JSON is local/HF only",
        "measured": "conditional accuracy: training critic "
                "198/200 = 99.0% (teaching-to-test caveat; fresh "
                "1,000 critic 98.2%), independent classifiers "
                "MLP 97.0% / CNN 96.2% on fresh 1,000; readable "
                "digits thicker/noisier than real MNIST, digit 5 "
                "weakest (~88-89% independent), discriminator "
                "collapsed (P(real) 0.455 real / 0.431 fake, "
                "eval_n=200) so "
                "discriminate() is not a realism score",
        "status": "ready",
    },
}


def _fresh_clone_status(entry):
    """One-line fresh-clone truth for a registry entry."""
    if entry.get("local_only"):
        return ("needs a local-only file: " + entry["path"]
                + " (not in a fresh clone -- load() explains how "
                  "to get it)")
    needs = entry.get("needs") or []
    # A need with needs_help is a file that is not in the repo
    # yet (no entry has one today; the mechanism stays for a
    # future entry): saying "repo files only" for it would lie.
    unshipped = [r for r in needs
                 if r in (entry.get("needs_help") or {})]
    if unshipped:
        return ("weights in repo (" + entry["path"] + "), but "
                "needs " + ", ".join(unshipped) + " -- not in a "
                "fresh clone yet; load() explains how to get it")
    if needs:
        return ("repo files only: " + entry["path"] + " + "
                + ", ".join(needs))
    return "repo files only: " + entry["path"]


def list_models():
    """All registry entries as dicts: name, kind, status, what, measured,
    fresh_clone.

    Prints a readable table and returns the list of dicts, so both
    humans and scripts can use it. Each row also carries
    "fresh_clone": whether load(name) works from repo files only
    (14 of the 15 entries), or which local-only file it needs
    first (only "gan": data/gan_model.json, on Hugging Face).
    """
    rows = []
    print("Pre-trained models (load(name) -- zero training needed):")
    for name, entry in MODEL_REGISTRY.items():
        status = entry["status"]
        rows.append({"name": name, "kind": entry["kind"],
                     "status": status, "what": entry["what"],
                     "measured": entry.get("measured"),
                     "fresh_clone": _fresh_clone_status(entry)})
        mark = "ready  " if status == "ready" else "pending"
        print(f"  {name:<12} [{mark}] {entry['what']}")
        if entry.get("measured"):
            print(f"  {'':<12}        measured: {entry['measured']}")
        elif entry.get("note"):
            print(f"  {'':<12}        {entry['note']}")
        if entry.get("local_only") or entry.get("needs_help"):
            print(f"  {'':<12}        fresh clone: "
                  f"{_fresh_clone_status(entry)}")
    print("Use one:  m = load('mnist')   "
          "(names ignore case/spaces, e.g. load(' MNIST '))")
    return rows


def _check_registry_files(name, entry, path):
    """Fail clearly, before any loader runs, if a file load(name)
    needs is missing -- what is missing, and how to get it.

    Repo files: the clone is incomplete, restore the file.
    The one local-only file ("gan"):
    entry["missing_help"] says where the weights live / how to
    retrain / what to use instead. A need listed in
    entry["needs_help"] (none today) would get that honest text
    instead of the generic "ships in this repo" line. gan-v6
    and gpt-longrun are exempt
    from the main-path check because their loaders fall back to
    a local raw JSON when the demo JS file is missing (and raise
    their own clear error if neither exists); gan-v6's
    critic/code needs are checked here like any other need.
    """
    if name not in ("gan-v6", "gpt-longrun") \
            and not os.path.exists(path):
        help_text = entry.get("missing_help") or (
            f"{entry['path']} ships in this repo, so this clone "
            f"is incomplete or the file was deleted -- restore it "
            f"with: git checkout -- {entry['path']} "
            f"(or re-clone the repo)")
        raise FileNotFoundError(
            f"load({name!r}): missing weights file "
            f"{entry['path']!r} (looked at {path!r}). {help_text}")
    for rel in entry.get("needs") or []:
        need_path = os.path.join(REPO_ROOT, rel)
        if not os.path.exists(need_path):
            help_text = (entry.get("needs_help") or {}).get(rel) or (
                f"It ships in this repo, so this clone is "
                f"incomplete or the file was deleted -- restore "
                f"it with: git checkout -- {rel} (or re-clone "
                f"the repo)")
            raise FileNotFoundError(
                f"load({name!r}): missing file {rel!r} "
                f"(looked at {need_path!r}), which this model "
                f"needs in addition to {entry['path']!r}. "
                f"{help_text}")


def load(name):
    """Load a pre-trained model in one line, no training needed.

    ``load("mnist")`` -> an MLP that reads handwritten digits.
    ``load("gpt")`` -> a tiny GPT. ``load("gan")`` -> a GAN that
    draws images. See list_models() for every name.

    Raises ValueError for an unknown name (the message lists the
    names that exist), RuntimeError for a model that is still
    being trained, and FileNotFoundError -- saying exactly which
    file is missing and how to get it -- when weights are absent.
    That last case is the fresh-clone reality for the one
    local-only entry, "gan" (see list_models()). Every other
    entry -- including "gan-v2" (code+weights in the repo),
    "gan-v6" (weights in demo/gan_v6_weights.js, code in
    src/gan_v2.py + src/gan_v4.py + src/gan_v5.py +
    src/gan_v6.py) and "gpt-longrun" (weights read from the
    in-repo demo/gpt_longrun_weights.js) -- loads from repo
    files only.
    The registry never pretends a model exists before its weights
    do, and never silently substitutes a different model.
    Names are forgiving about case and surrounding whitespace
    (``load(" MNIST ")`` works); anything else unknown -- or not
    a string at all -- raises the ValueError above, with a
    "did you mean ...?" hint when the name is a near-miss typo
    (``load("mnst")`` suggests ``'mnist'``).
    """
    if isinstance(name, str):
        name = name.strip().lower()
    if not isinstance(name, str) or name not in MODEL_REGISTRY:
        ready = [n for n, e in MODEL_REGISTRY.items()
                 if e["status"] == "ready"]
        pending = [n for n, e in MODEL_REGISTRY.items()
                   if e["status"] == "pending"]
        hint = ""
        if isinstance(name, str) and name:
            close = difflib.get_close_matches(
                name, MODEL_REGISTRY, n=3, cutoff=0.6)
            if close:
                hint = (" Did you mean "
                        + " or ".join(repr(c) for c in close) + "?")
        elif not isinstance(name, str):
            hint = (" (expected a string name like 'mnist', "
                    f"got {type(name).__name__})")
        else:
            hint = " (empty name; expected e.g. 'mnist')"
        msg = (f"unknown model {name!r}.{hint} Ready now: "
               f"{', '.join(ready)}.")
        if pending:
            msg += f" Still training: {', '.join(pending)}."
        raise ValueError(msg + " See list_models().")
    entry = MODEL_REGISTRY[name]
    if entry["status"] != "ready":
        raise RuntimeError(
            f"model {name!r} is not trained yet: "
            f"{entry.get('note', 'still in training')}")
    path = os.path.join(REPO_ROOT, entry["path"])
    _check_registry_files(name, entry, path)
    kind = entry["kind"]
    if kind == "mlp":
        model = MLP.load(path)
    elif kind == "cnn":
        model = CNN.load(path)
    elif kind == "text" and name == "gpt-longrun":
        # Same Text API as the other GPT entries, but the shipped
        # in-repo weights are the demo JS file at entry["path"]
        # (weights + vocab). _load_gpt_longrun reads that first
        # (fresh-clone proof) and only falls back to the local
        # raw JSON if it is missing.
        model = _load_gpt_longrun(path)
    elif kind == "text":
        model = Text.load(path)
    elif kind == "imagegen":
        model = ImageGen.load(path)
    elif kind == "imagegen2":
        # GAN v2: same generator as v1 (100 -> 256 -> 784), but the
        # discriminator has minibatch features, so the v1 reader
        # rejects the file (fc2 is 1x264, not 1x256 -- see
        # tests/test_gan_v2.py). Load through the v2 reader instead.
        # generate() works exactly; discriminate() is single-sample
        # scoring, where the minibatch features are degenerate -- the
        # registry's measured line says so, do not trust it as a
        # fool rate.
        try:
            from .gan_v2 import GANv2  # noqa: E402  (lazy: C-accelerated)
        except ImportError:  # imported as top-level nn (PYTHONPATH=src)
            from gan_v2 import GANv2  # noqa: E402
        model = ImageGen._from_gan(GANv2.load_weights(path))
    elif kind == "imagegen6":
        # GAN v6: conditional DCGAN, different architecture/API
        # from ImageGen (generate takes digit=), and its shipped
        # in-repo weights are the demo JS file at entry["path"].
        # _load_gan_v6 reads that first (fresh-clone proof) and
        # only falls back to the local raw JSON if it is missing.
        model = _load_gan_v6(path)
    elif kind == "pipeline":
        model = Words.load(path)
    else:  # pragma: no cover - registry kinds are fixed above
        raise ValueError(f"unknown registry kind {kind!r}")
    model._registry_name = name
    return model


if __name__ == "__main__":
    import sys as _sys

    _note = ("This is a library module: import it from your own code "
             "instead of running it directly. Running it directly only "
             "prints this help and does no training or file writing.")
    if _sys.argv[1:] and _sys.argv[1:] not in (["-h"], ["--help"]):
        print((__doc__ or "").strip(), file=_sys.stderr)
        print("\n" + _note, file=_sys.stderr)
        raise SystemExit(2)
    print((__doc__ or "").strip())
    print("\n" + _note)
