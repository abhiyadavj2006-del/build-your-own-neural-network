"""Regression example -- predict a number instead of a class.

Run:  python3 examples/regression_example.py

MLP with task="regression" uses a linear output and mean squared
error, so it learns a function like y = 2x + 1 instead of picking
a class. score() returns R^2 (1.00 is perfect).

Core (3 lines)::

    r = MLP([1, 16, 1], task="regression")
    r.fit(X, y)
    r.predict(X)               # -> numbers, not labels
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import MLP  # noqa: E402


def main():
    # The function to learn: y = 2x + 1, 20 points in [0, 1].
    X = [[i / 19.0] for i in range(20)]
    y = [2.0 * (i / 19.0) + 1.0 for i in range(20)]
    r = MLP([1, 16, 1], task="regression")
    history = r.fit(X, y)
    print(f"Trained: final loss {history[-1]:.6f}, "
          f"R^2 = {r.score(X, y):.3f}")
    print("Predictions (x -> predicted, true):")
    for x, t in [(X[0], y[0]), (X[5], y[5]), (X[10], y[10]),
                 (X[15], y[15]), (X[19], y[19])]:
        print(f"  x={x[0]:.2f} -> {r.predict(x):.3f} (true {t:.3f})")
    print()
    print("One sample in -> one number out; a batch in -> a list out,")
    print("exactly like classification.")


if __name__ == "__main__":
    main()
