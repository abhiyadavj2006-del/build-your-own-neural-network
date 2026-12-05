"""Word example -- recognise a drawn word by segmenting it into
letters and classifying each one.

Run:  python3 examples/word_example.py

STATUS (2026-12-04): word recognition is experimental (Track 5)
and the letters model is still training, so this demo runs the
real pipeline on digits instead: two MNIST digit images are placed
side by side into one wide "word" image, the image is split back
into 28x28 cells, and each cell is classified with load("mnist-cnn").

The code is the pipeline -- segment + classify each cell -- and it
does not change when the letters model lands; only the classifier
changes from load("mnist-cnn") to load("letters").

Core::

    cells = segment(word_image)          # split into 28x28 cells
    model.predict(cells)                 # -> one label per cell
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load, load_mnist  # noqa: E402


def make_word(images):
    """Place 28x28 images side by side -> one wide image (list of
    28 rows, each 28 * n pixels)."""
    rows = []
    for r in range(28):
        row = []
        for img in images:
            row.extend(img[r * 28:(r + 1) * 28])
        rows.append(row)
    return rows


def segment(word_rows):
    """Split a wide image (list of 28 rows) back into 28x28 cells."""
    width = len(word_rows[0])
    n = width // 28
    cells = []
    for k in range(n):
        cell = []
        for r in range(28):
            cell.extend(word_rows[r][k * 28:(k + 1) * 28])
        cells.append(cell)
    return cells


def main():
    _, _, Xte, yte = load_mnist(n_test=10)
    # A two-"letter" word, built from real test digits.
    word_images = [Xte[0], Xte[1]]
    word = make_word(word_images)
    print(f"Word image: {len(word[0])}x28 pixels, "
          f"true letters: {yte[0]}{yte[1]}")
    cells = segment(word)
    print(f"Segmented into {len(cells)} cells of 28x28.")

    model = load("mnist-cnn")
    preds = model.predict(cells)
    print(f"Classified: {''.join(str(p) for p in preds)} "
          f"(true: {yte[0]}{yte[1]})")
    print()
    print("Same pipeline with letters: segment the drawn word, "
          "classify each cell with load('letters') -- pending until "
          "the letters model lands (Track 4), then the word model "
          "follows (Track 5).")


if __name__ == "__main__":
    main()
