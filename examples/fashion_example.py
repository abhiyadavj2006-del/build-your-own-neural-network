"""Fashion example -- classify clothes from Fashion-MNIST.

Run:  python3 examples/fashion_example.py

load("fashion-cnn") is the pre-trained CNN (test 86.43%), zero
training. load("fashion") is the pre-trained MLP (test 84.85%).
Both take raw 28x28 images and answer with class names.

Core (3 lines)::

    m = load("fashion-cnn")
    m.predict_name(X_test)     # -> "Ankle boot", "Bag", ...
    m.score(X_test, y_test)    # -> accuracy
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import FASHION_CLASSES, load, load_fashion  # noqa: E402


def main():
    _, _, Xte, yte = load_fashion(n_test=200)
    print("Fashion-MNIST test set: 200 fresh clothing images (28x28)")
    print("Classes: " + ", ".join(FASHION_CLASSES))

    cnn = load("fashion-cnn")
    print(f"\nload('fashion-cnn') predictions on 5 images:")
    for x, t in list(zip(Xte, yte))[:5]:
        print(f"  {cnn.predict_name(x):>12} (true: {FASHION_CLASSES[t]})")
    print(f"  accuracy on 200 test images: "
          f"{cnn.score(Xte, yte) * 100:.1f}%")

    mlp = load("fashion")
    print(f"\nload('fashion') accuracy on 200 test images: "
          f"{mlp.score(Xte, yte) * 100:.1f}%")


if __name__ == "__main__":
    main()
