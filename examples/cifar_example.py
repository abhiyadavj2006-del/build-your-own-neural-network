"""CIFAR example -- classify colour photos (CIFAR-10).

Run:  python3 examples/cifar_example.py

load("cifar10") is the pre-trained CNN (test 52.18% -- colour photos
at 16x16 are a genuinely hard problem for a tiny from-scratch net,
and the number is measured, not rounded up). It takes raw 32x32x3
images and answers with class names.

Core (3 lines)::

    m = load("cifar10")
    m.predict_name(X_test)     # -> "cat", "ship", ...
    m.score(X_test, y_test)    # -> accuracy

Note: reading the official CIFAR-10 batches needs numpy installed
(only to unpickle the arrays -- the network itself is pure stdlib).
See benchmarks/run_cifar10.py for the full story.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load, load_cifar10  # noqa: E402


def main():
    _, _, Xte, yte, names = load_cifar10(n_test=100)
    print("CIFAR-10 test set: 100 fresh colour photos (32x32x3)")
    print("Classes: " + ", ".join(names))

    m = load("cifar10")
    print("\nload('cifar10') predictions on 5 images:")
    for x, t in list(zip(Xte, yte))[:5]:
        print(f"  {m.predict_name(x):>10} (true: {names[t]})")
    print(f"  accuracy on 100 test images: "
          f"{m.score(Xte, yte) * 100:.1f}% "
          f"(full 10,000-image test: 52.18%)")


if __name__ == "__main__":
    main()
