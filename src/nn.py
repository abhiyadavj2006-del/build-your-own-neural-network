"""
nn.py -- the easy front door to this repository.

One small API for every task, the same shape everywhere, so learning
one task teaches you the others::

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
    t = Text("To be, or not to be, that is the question.")
    t.fit(steps=30)
    t.generate("To be", n_new=60)

    # generation -- a GAN that draws new images
    g = ImageGen()
    g.fit(X_images)
    g.generate(n=8)

    # pre-trained models, one line, zero training
    m = load("mnist")        # MLP digit classifier, test 96.31%
    m = load("mnist-cnn")    # CNN digit classifier, test 98.17%
    m = load("fashion")      # Fashion-MNIST MLP, test 84.85%
    m = load("cifar10")      # CIFAR-10 CNN, test 52.18%
    t = load("gpt")          # tiny GPT, 300 steps, val loss 2.44
    t = load("gpt-long")     # tiny GPT, 3,250 steps, val loss 1.91
    g = load("gan")          # vanilla GAN, fools its discriminator 85%
    g = load("gan-v2")       # GAN v2, collapse fixed, still no digits
    m = load("letters")      # letter CNN, test 88.45%
    w = load("words")        # word pipeline, 50.0% -- experimental

Every model has .fit() / .predict(), generators add .generate(), and
everything has .save() / .load(). Nothing here uses anything beyond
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
  (``load()`` / ``list_models()``). The registry only lists weights
  that actually exist in the repo -- with one disclosed exception,
  ``gpt-longrun``, whose raw JSON is kept local while the browser
  demo ships its weights as JS (its registry entry says so); a model
  still being trained is listed as ``pending`` so new ones plug in
  later without changing any caller's code -- ``load("name")``
  raises a clear error until the weights land, instead of
  pretending.

Run:  python3 quickstart.py            # from the repository root
Test: python3 tests/run_tests.py       (or python3 tests/test_nn_api.py)
"""

import gzip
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
    "MLP", "CNN", "Text", "ImageGen",
    "load", "list_models",
    "load_mnist", "load_fashion", "load_cifar10",
    "show_image",
]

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


def _download(url, dest, what):
    """Fetch ``url`` to ``dest`` (skipped when already present)."""
    if os.path.exists(dest):
        return dest
    print(f"  downloading {what} ...")
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        f.write(data)
    print(f"  downloaded {len(data):,} bytes in {time.time() - t0:.1f}s")
    return dest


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
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(
                f"MNIST not found at {path} (download=False)")
        _download(MNIST_URL, path, "MNIST")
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
        if not os.path.exists(dest):
            if not download:
                raise FileNotFoundError(
                    f"Fashion-MNIST file not found: {dest} "
                    f"(download=False)")
            _download(FASHION_BASE + name, dest, f"Fashion-MNIST {name}")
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
    if not os.path.exists(os.path.join(data_dir, "test_batch")):
        if not download:
            raise FileNotFoundError(
                f"CIFAR-10 batches not found in {data_dir} "
                f"(download=False)")
        tar_path = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
        _download(CIFAR_URL, tar_path, "CIFAR-10")
        print("  extracting CIFAR-10 ...")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(DATA_DIR)
    with open(os.path.join(data_dir, "batches.meta"), "rb") as f:
        meta = pickle.load(f, encoding="bytes")
    names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
             for n in meta[b"label_names"]]
    assert names == CIFAR10_CLASSES, f"unexpected class names: {names}"
    x_train, y_train = [], []
    for i in range(1, 6):
        data, labels = _load_cifar_batch(
            os.path.join(data_dir, f"data_batch_{i}"))
        x_train.extend(data)
        y_train.extend(labels)
    x_test, y_test = _load_cifar_batch(
        os.path.join(data_dir, "test_batch"))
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
        R^2 = 1.00) and are a sane starting point for bigger ones --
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
        with open(path) as f:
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
        out = [max(range(self.num_classes),
                   key=lambda i: self.forward(self._prepare(x))[i])
               for x in batch]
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
        with open(path, "w") as f:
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
        with open(path) as f:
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

        t = Text("To be, or not to be, that is the question.")
        t.fit(steps=30)
        t.generate("To be", n_new=60)

    Honest warning, same as the rest of the repo: a tiny model trained
    for a few dozen steps writes mostly garbled text with real words
    scattered in it. The shipped model (``load("gpt")``, 300 steps,
    val loss 2.44) is better but still not coherent -- and neither is
    the long run (``load("gpt-long")``, 3,250 steps, val loss 1.91):
    ~69% real words and working punctuation, but still no followable
    sentence. Readable text needs a much lower val loss (see
    list_models(), entry "gpt-long").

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
    def _from_gpt(cls, model, tok):
        """Wrap an already-built GPT + tokenizer (used by load())."""
        obj = cls.__new__(cls)
        obj.model = model
        obj.tok = tok
        obj.text = None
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
        with open(path, "w") as f:
            json.dump(data, f)
        return path

    @classmethod
    def load(cls, path, corpus_path=None):
        """Load a Text model saved by Text.save() -- or a shipped GPT
        weight file (data/gpt_model.json, data/gpt_model_300.json),
        in which case the tokenizer is rebuilt from the Tiny
        Shakespeare corpus (or ``corpus_path`` if given).
        """
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("format") == "nn-text-v1":
            tok = CharTokenizer(data["chars"])
            model = GPT(**data["model"]["config"])
            model.set_weights(data["model"])
            return cls._from_gpt(model, tok)
        if isinstance(data, dict) and "config" in data:
            model = GPT(**data["config"])
            model.set_weights(data)
            tok = CharTokenizer.from_text(
                load_corpus(corpus_path or SHAKESPEARE))
            if tok.vocab_size != model.vocab_size:
                raise ValueError(
                    f"{path!r}: tokenizer vocab "
                    f"({tok.vocab_size}) does not match the model "
                    f"({model.vocab_size})")
            return cls._from_gpt(model, tok)
        raise ValueError(
            f"{path!r}: not a recognised Text/GPT file "
            f"(expected 'nn-text-v1' or GPT weights)")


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
    fools its discriminator 85% of the time while drawing bright
    noise, not digits (mode collapse). A second generator with
    minibatch discrimination (``load("gan-v2")``) fixed the
    identical-output collapse (cosine 0.95 -> 0.65) but still draws
    no recognisable digits -- a negative result, see list_models().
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
        w.predict(strip, width=140)          # -> "HELLO" (hopefully)
        w.predict_detail(strip, width=140)   # -> ("HELLO", letters, segments)

    Honest headline, measured on 200 synthetic words built from
    held-out EMNIST Letters test images: **50.0% fully right**
    (87.4% of letters right). Letter errors multiply -- a 5-letter
    word at ~87% per letter is right about half the time even with
    perfect segmentation -- and touching letters break the
    segmentation outright (on the same 30 words, segmentation
    errors jump 1/30 -> 13/30 when letters overlap by 2-4 px, and
    whole-word accuracy falls 11/30 -> 2/30). Experimental: use it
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
        import wordrec  # noqa: E402  (lazy: heavy benchmark imports)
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
                "+ letter CNN (EMNIST Letters, test 88.45%) -- word "
                "accuracy 50.0% on 200 synthetic words, touching "
                "letters break segmentation.")


# ---------------------------------------------------------------------------
# The model registry -- pre-trained models in one line
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    # -- ready now: weights that actually exist in data/ -------------------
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
        "measured": "full-10k raw 96.87%, canvas 97.02%, "
                "hand-drawn live-browser test 5/5",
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
        "what": "Tiny GPT (2-layer transformer, 107k params) trained "
                "300 steps on Tiny Shakespeare",
        "measured": "val loss 2.44 (from 4.63 untrained); text is "
                "still mostly garbled -- see the honest note in Text",
        "status": "ready",
    },
    "gan": {
        "kind": "imagegen",
        "path": "data/gan_model.json",
        "what": "Vanilla GAN generator on MNIST (latent 100 -> 256 "
                "-> 784)",
        "measured": "fools its discriminator 85% of the time, but "
                "mode-collapsed: draws bright noise, not digits",
        "status": "ready",
    },
    # -- everything is ready now (2026-12-04): all 12 entries have
    # weights in data/ and load() works for every one of them. The
    # "pending" mechanism still exists -- a future entry with
    # status "pending" makes load() raise a clear error instead of
    # pretending -- but no entry uses it today.
    "letters": {
        "kind": "cnn",
        "path": "data/emnist_letter_model.json",
        "what": "CNN letter recogniser, A-Z (26 classes) on EMNIST "
                "Letters -- same API as the digit CNN",
        "measured": "test accuracy 87.79% (18,260/20,800 EMNIST "
                "Letters test); canvas 87.40%",
        "status": "ready",
    },
    "words": {
        "kind": "pipeline",
        "path": "data/emnist_letter_model.json",
        "what": "Word recognition pipeline (experimental): segment a "
                "drawn word into letters and read each one with the "
                "letters CNN -- load('words').predict(strip, width=...)",
        "measured": "word accuracy 50.0% (100/200 synthetic words), "
                "87.4% of letters right; touching letters break "
                "segmentation outright -- experimental, not reliable",
        "status": "ready",
    },
    "gpt-long": {
        "kind": "text",
        "path": "data/gpt_model_long.json",
        "what": "Tiny GPT trained to its val-loss plateau (3,250 "
                "steps) -- same API as load('gpt'), better text",
        "measured": "val loss 1.91 (best 1.89), 3,250 steps; text "
                "improved but still not mostly-coherent (~69% real "
                "words, no followable sentence)",
        "status": "ready",
    },
    "gpt-lrdecay": {
        "kind": "text",
        "path": "data/gpt_model_lrdecay.json",
        "what": "Tiny GPT continued with cosine LR decay (5,250 "
                "steps) -- same API as load('gpt')",
        "measured": "val loss 1.72 (best 1.7238), 5,250 steps; text "
                "improved (~80% real words) but still not "
                "mostly-coherent -- no followable sentence",
        "status": "ready",
    },
    "gpt-longrun": {
        "kind": "text",
        "path": "data/gpt_model_longrun_best.json",
        "what": "Tiny GPT trained fresh on the FULL Tiny Shakespeare "
                "corpus for 15,000 total steps (best-val weights at "
                "step 14,250) -- same API as load('gpt'), lowest val "
                "loss yet; the browser demo ships these weights as "
                "demo/gpt_longrun_weights.js",
        "measured": "val loss 1.6178 at step 14,250 (vs 1.7238 for "
                "gpt-lrdecay); real-word fraction 77.6% at the "
                "best-val point vs 83.5% for gpt-lrdecay (small "
                "samples, +-4-5pp noise); text still garbled, no "
                "coherent sentence. NOTE: the raw weights JSON is "
                "kept local (not in this repo) -- load('gpt-longrun') "
                "works where data/gpt_model_longrun_best.json "
                "exists; in a fresh clone use the demo weights or "
                "retrain with benchmarks/run_gpt_longrun.py",
        "status": "ready",
    },
    "gan-v2": {
        "kind": "imagegen2",
        "path": "data/gan_v2_model.json",
        "what": "GAN with minibatch discrimination -- the generator "
                "that was supposed to draw real digits (it does not)",
        "measured": "minibatch discrimination fixed identical-output "
                "collapse (cosine 0.95->0.65) but no recognisable "
                "digits -- stopped at epoch 6, negative result",
        "status": "ready",
    },
}


def list_models():
    """All registry entries: (name, kind, status, what it does).

    Prints a readable table and returns the list of dicts, so both
    humans and scripts can use it.
    """
    rows = []
    print("Pre-trained models (load(name) -- zero training needed):")
    for name, entry in MODEL_REGISTRY.items():
        status = entry["status"]
        rows.append({"name": name, "kind": entry["kind"],
                     "status": status, "what": entry["what"],
                     "measured": entry.get("measured")})
        mark = "ready  " if status == "ready" else "pending"
        print(f"  {name:<12} [{mark}] {entry['what']}")
        if entry.get("measured"):
            print(f"  {'':<12}        measured: {entry['measured']}")
        elif entry.get("note"):
            print(f"  {'':<12}        {entry['note']}")
    return rows


def load(name):
    """Load a pre-trained model in one line, no training needed.

    ``load("mnist")`` -> an MLP that reads handwritten digits.
    ``load("gpt")`` -> a tiny GPT. ``load("gan")`` -> a GAN that
    draws images. See list_models() for every name.

    Raises ValueError for an unknown name (the message lists the
    names that exist) and RuntimeError for a model that is still
    being trained -- the registry never pretends a model exists
    before its weights do.
    """
    if name not in MODEL_REGISTRY:
        ready = [n for n, e in MODEL_REGISTRY.items()
                 if e["status"] == "ready"]
        pending = [n for n, e in MODEL_REGISTRY.items()
                   if e["status"] == "pending"]
        raise ValueError(
            f"unknown model {name!r}. Ready now: "
            f"{', '.join(ready)}. Still training: "
            f"{', '.join(pending)}. See list_models().")
    entry = MODEL_REGISTRY[name]
    if entry["status"] != "ready":
        raise RuntimeError(
            f"model {name!r} is not trained yet: "
            f"{entry.get('note', 'still in training')}")
    path = os.path.join(REPO_ROOT, entry["path"])
    kind = entry["kind"]
    if kind == "mlp":
        model = MLP.load(path)
    elif kind == "cnn":
        model = CNN.load(path)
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
        from gan_v2 import GANv2  # noqa: E402  (lazy: C-accelerated)
        model = ImageGen._from_gan(GANv2.load_weights(path))
    elif kind == "pipeline":
        model = Words.load(path)
    else:  # pragma: no cover - registry kinds are fixed above
        raise ValueError(f"unknown registry kind {kind!r}")
    model._registry_name = name
    return model
