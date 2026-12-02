"""Iris example -- classify flowers from the real Iris dataset.

150 flowers, 4 measurements each (sepal/petal length and width),
3 species (setosa, versicolor, virginica). This script trains a
4 -> 10 (ReLU) -> 3 (softmax) network and prints train/test accuracy
plus a confusion matrix on the 30 held-out flowers.

Run:  python3 examples/iris_example.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import (SPECIES, confusion_matrix, load_iris,  # noqa: E402
                   stratified_split, train_iris, zscore_apply, zscore_fit)


def main():
    print("Iris -- classifying flowers with a from-scratch network")
    print()
    net, train_acc, test_acc = train_iris(epochs=300, lr=0.5, seed=42,
                                          verbose=True)
    print()
    print("Try it yourself: predict a flower from its measurements")
    X, y = load_iris()
    Xtr, _, Xte, yte = stratified_split(X, y)
    means, stds = zscore_fit(Xtr)  # same normalisation as training
    Xte_n = zscore_apply(Xte, means, stds)
    for x, xn, t in list(zip(Xte, Xte_n, yte))[:5]:
        probs = net.predict_proba(xn)
        pred = net.predict(xn)
        print(f"  {x} -> {SPECIES[pred]} "
              f"(probs: {['%.2f' % p for p in probs]}, true: {SPECIES[t]})")
    print()
    print(f"Test accuracy: {test_acc * 100:.1f}% "
          f"({int(test_acc * 30)}/30 flowers correct)")


if __name__ == "__main__":
    main()
