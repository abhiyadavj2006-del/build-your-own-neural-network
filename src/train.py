"""
train.py -- train the from-scratch network on two problems.

    python3 src/train.py          # train XOR and Iris, print the results
    python3 -m src.train          # same, from the repository root

1. XOR: the classic non-linear problem. A single layer cannot solve it
   (the four points are not linearly separable), so a hidden layer is
   required. Architecture 2 -> 4 (tanh) -> 1 (sigmoid), BCE loss.
2. Iris: the real 150-row Iris dataset (data/iris.csv), 4 features,
   3 flower species. Architecture 4 -> 10 (ReLU) -> 3 (softmax),
   cross-entropy loss. Features are z-score normalised using the
   TRAINING set only; the split is stratified (10 of each class held
   out as the test set, so 120 train / 30 test).
"""

import csv
import math
import os
import sys

try:
    from .neuralnet import NeuralNetwork
except ImportError:  # running as `python3 src/train.py`
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from neuralnet import NeuralNetwork

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IRIS_CSV = os.path.join(REPO_ROOT, "data", "iris.csv")

SPECIES = ["setosa", "versicolor", "virginica"]


# ---------------------------------------------------------------------------
# XOR
# ---------------------------------------------------------------------------

XOR_X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
XOR_Y = [[0.0], [1.0], [1.0], [0.0]]


def train_xor(epochs=5000, lr=1.0, seed=42, verbose=True):
    """Train a 2-4-1 network on XOR. Returns (network, accuracy)."""
    net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                        loss="bce", seed=seed)
    if verbose:
        print("XOR -- 2 -> 4 (tanh) -> 1 (sigmoid), loss=bce")
        print(net.summary())
    net.fit(XOR_X, XOR_Y, epochs=epochs, lr=lr,
            log_every=epochs // 5 if verbose else 0, verbose=verbose)
    acc = net.accuracy(XOR_X, [int(t[0]) for t in XOR_Y])
    if verbose:
        print("  predictions:")
        for x, t in zip(XOR_X, XOR_Y):
            p = net.predict_proba(x)[0]
            print(f"    {x} -> {p:.4f}  (true {int(t[0])}, "
                  f"predicted {1 if p >= 0.5 else 0})")
        print(f"  XOR accuracy: {acc * 100:.1f}% ({round(acc * 4)}/4)")
    return net, acc


# ---------------------------------------------------------------------------
# Iris
# ---------------------------------------------------------------------------

def load_iris(path=IRIS_CSV):
    """Read data/iris.csv -> (X, y) with y as integer class labels."""
    X, y = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            X.append([float(row["sepal_length"]), float(row["sepal_width"]),
                      float(row["petal_length"]), float(row["petal_width"])])
            y.append(SPECIES.index(row["species"]))
    return X, y


def zscore_fit(X):
    """Mean and std of each feature column (computed on training data)."""
    n = len(X)
    means = [sum(col) / n for col in zip(*X)]
    stds = []
    for j, m in enumerate(means):
        var = sum((x[j] - m) ** 2 for x in X) / n
        stds.append(math.sqrt(var) or 1.0)
    return means, stds


def zscore_apply(X, means, stds):
    return [[(v - m) / s for v, m, s in zip(x, means, stds)] for x in X]


def stratified_split(X, y, test_per_class=10):
    """Hold out `test_per_class` samples of every class (deterministic:
    every 5th sample of each class). Returns X_train, y_train, X_test, y_test."""
    train_X, train_y, test_X, test_y = [], [], [], []
    by_class = {c: [] for c in range(3)}
    for x, t in zip(X, y):
        by_class[t].append(x)
    for c in range(3):
        rows = by_class[c]
        for i, x in enumerate(rows):
            if i % 5 == 4:
                test_X.append(x)
                test_y.append(c)
            else:
                train_X.append(x)
                train_y.append(c)
    return train_X, train_y, test_X, test_y


def one_hot(label, n_classes=3):
    if (not isinstance(label, int) or isinstance(label, bool)
            or not 0 <= label < n_classes):
        raise ValueError(
            f"one_hot: label must be an integer in "
            f"[0, {n_classes}), got {label!r}")
    vec = [0.0] * n_classes
    vec[label] = 1.0
    return vec


def confusion_matrix(net, X, y, n_classes=3):
    """rows = true class, columns = predicted class."""
    if len(X) != len(y):
        raise ValueError(
            f"confusion_matrix: X has {len(X)} samples but y has "
            f"{len(y)} -- they must match")
    cm = [[0] * n_classes for _ in range(n_classes)]
    for x, t in zip(X, y):
        cm[t][net.predict(x)] += 1
    return cm


def train_iris(epochs=300, lr=0.5, seed=42, verbose=True):
    """Train a 4-10-3 network on Iris. Returns (net, train_acc, test_acc)."""
    X, y = load_iris()
    Xtr, ytr, Xte, yte = stratified_split(X, y)
    means, stds = zscore_fit(Xtr)
    Xtr_n, Xte_n = zscore_apply(Xtr, means, stds), zscore_apply(Xte, means, stds)
    ytr_oh = [one_hot(t) for t in ytr]

    net = NeuralNetwork([4, 10, 3], hidden="relu", output="softmax",
                        loss="ce", seed=seed)
    if verbose:
        print(f"Iris -- 4 -> 10 (relu) -> 3 (softmax), loss=ce "
              f"({len(Xtr)} train / {len(Xte)} test)")
        print(net.summary())
    net.fit(Xtr_n, ytr_oh, epochs=epochs, lr=lr,
            log_every=epochs // 3 if verbose else 0, verbose=verbose)
    train_acc = net.accuracy(Xtr_n, ytr)
    test_acc = net.accuracy(Xte_n, yte)
    if verbose:
        # round(), not int(): count-from-accuracy truncates in float
        # (int(0.57 * 100) == 56), printing a count against its own %.
        print(f"  train accuracy: {train_acc * 100:.1f}% "
              f"({round(train_acc * len(ytr))}/{len(ytr)})")
        print(f"  test  accuracy: {test_acc * 100:.1f}% "
              f"({round(test_acc * len(yte))}/{len(yte)})")
        cm = confusion_matrix(net, Xte_n, yte)
        print("  confusion matrix (rows=true, cols=predicted):")
        print("           " + "  ".join(f"{s[:4]:>4}" for s in SPECIES))
        for name, row in zip(SPECIES, cm):
            print(f"  {name[:8]:<8} " + "  ".join(f"{v:>4}" for v in row))
    return net, train_acc, test_acc


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(__doc__.strip(), file=sys.stderr)
        print("\nUsage: python3 src/train.py"
              "  # trains XOR and Iris and prints the results;"
              " no arguments", file=sys.stderr)
        return 2
    print("=" * 60)
    print("Build Your Own Neural Network -- training from scratch")
    print("=" * 60)
    print()
    _, xor_acc = train_xor()
    print()
    _, train_acc, test_acc = train_iris()
    print()
    print("=" * 60)
    print(f"RESULTS  XOR accuracy: {xor_acc * 100:.1f}%  |  "
          f"Iris train: {train_acc * 100:.1f}%  |  Iris test: {test_acc * 100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    sys.exit(main())
