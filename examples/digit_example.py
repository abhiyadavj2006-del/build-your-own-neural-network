"""Digit example -- recognise handwritten digits, three ways.

Run:  python3 examples/digit_example.py

1. load("mnist-cnn") -- the pre-trained CNN (test 98.17%), zero
   training, one line.
2. load("mnist") -- the pre-trained MLP (test 96.31%), for comparison.
3. Train your own tiny CNN on 200 images (1 epoch, a few seconds)
   -- the same 3 lines as the quickstart, to show the training path.

Core (3 lines each)::

    m = load("mnist-cnn")
    m.predict(X_test)          # -> predicted digits
    m.score(X_test, y_test)    # -> accuracy
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import CNN, load, load_mnist  # noqa: E402


def main():
    _, _, Xte, yte = load_mnist(n_test=200)
    print("MNIST test set: 200 fresh digit images (28x28)")

    cnn = load("mnist-cnn")
    print(f"\nload('mnist-cnn'): {cnn.summary().splitlines()[0]}")
    print(f"  predictions on 5 images: {cnn.predict(Xte[:5])} "
          f"(true: {yte[:5]})")
    print(f"  accuracy on 200 test images: "
          f"{cnn.score(Xte, yte) * 100:.1f}%")

    mlp = load("mnist")
    print(f"\nload('mnist'): {mlp.summary().splitlines()[0]}")
    print(f"  accuracy on 200 test images: "
          f"{mlp.score(Xte, yte) * 100:.1f}%")

    print("\nTrain your own (200 images, 1 epoch):")
    mine = CNN(num_classes=10)
    Xtr, ytr, _, _ = load_mnist(n_train=200)
    mine.fit(Xtr, ytr, epochs=1)
    print(f"  accuracy on 200 test images: "
          f"{mine.score(Xte, yte) * 100:.1f}% "
          f"(1 epoch is a smoke test -- the full CNN trains 4 epochs "
          f"on all 60,000 images for 98.17%)")


if __name__ == "__main__":
    main()
