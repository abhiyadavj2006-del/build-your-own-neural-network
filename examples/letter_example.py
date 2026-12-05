"""Letter example -- recognise handwritten letters A-Z.

Run:  python3 examples/letter_example.py

STATUS (2026-12-04): the letters model is still being trained
(Track 4, EMNIST Letters, 26 classes). The registry already has a
"letters" entry, so this file shows the exact code that will run
when the weights land -- and until then it runs the same code on
the digit CNN, which takes the same 28x28 images, so you can see
the pipeline working today.

When the model lands, the only change is one line::

    letters = load("letters")      # instead of load("mnist-cnn")
    letters.predict(X)             # -> 0..25 (A..Z)
    letters.predict_name(X)        # -> "A".."Z"
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load, load_mnist  # noqa: E402

LETTERS = [chr(ord("A") + i) for i in range(26)]


def main():
    try:
        letters = load("letters")
        print("Letters model is ready.")
    except RuntimeError as e:
        print(f"STATUS: {e}")
        print("Running the same pipeline on the digit CNN instead --")
        print("same 28x28 images, same 3 lines, 10 classes today:")
        letters = load("mnist-cnn")
    _, _, Xte, yte = load_mnist(n_test=5)
    print(f"  predictions: {letters.predict(Xte)} (true: {yte})")
    if letters.class_names is None and hasattr(letters, "num_classes") \
            and letters.num_classes == 26:
        print(f"  as letters: {letters.predict_name(Xte)}")
    print()
    print("When load('letters') works, this example will classify "
          "real EMNIST letter images A-Z with the same 3 lines.")


if __name__ == "__main__":
    main()
