"""Letter example -- recognise handwritten letters A-Z.

Run:  python3 examples/letter_example.py  (Windows: py/python examples/letter_example.py)

load("letters") is the pre-trained letter CNN (EMNIST Letters,
26 classes, zero training). This example feeds it 10 real EMNIST
test letters shipped in this repo as check vectors
(tools/emnist_letter_routed_check_vectors.json, stored already
downscaled to 14x14, so they are upscaled back to 28x28 here --
the model downscales them again internally, same numbers).

Core (3 lines)::

    letters = load("letters")
    letters.predict(X)             # -> 0..25 (A..Z)
    letters.predict_name(X)        # -> "A".."Z"

Honest numbers: the main model alone scores 88.45% raw
(18,398/20,800) / 88.11% canvas (18,327/20,800) on the full
EMNIST Letters test set. The live demo adds a pair-specialist
wrapper on top (88.41% raw (18,390/20,800) / 88.39% canvas
(18,386/20,800)); load("letters") is the main model, so lookalikes like
I/L and G/Q are its weakest letters. No download is needed for
this example; benchmarks/run_emnist_letters.py downloads the full
EMNIST set (35.92 MB, first retrain only, then cached) if you
want to score or retrain it yourself.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def upscale_14_to_28(inp):
    """14x14 flat -> 28x28 flat (each pixel becomes a 2x2 block)."""
    out = []
    for r in range(14):
        row = []
        for v in inp[r * 14:(r + 1) * 14]:
            row += [v, v]
        out += [row, row]
    return [v for row in out for v in row]


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(f"usage: python3 {sys.argv[0]}  (Windows: py/python {sys.argv[0]}; no arguments; "
              f"got: {' '.join(sys.argv[1:])})", file=sys.stderr)
        raise SystemExit(2)
    letters = load("letters")
    print("load('letters'): letter CNN, A-Z (26 classes), "
          "full-test 88.45% raw / 88.11% canvas (main model)")

    path = os.path.join(REPO_ROOT, "tools",
                        "emnist_letter_routed_check_vectors.json")
    with open(path, encoding="utf-8") as f:
        vectors = json.load(f)["vectors"][:10]  # 10 real test letters
    images = [upscale_14_to_28(v["input"]) for v in vectors]
    true = [v["letter"] for v in vectors]
    preds = letters.predict_name(images)
    for t, p in zip(true, preds):
        mark = "ok  " if t == p else "MISS"
        print(f"  true {t} -> predicted {p}  [{mark}]")
    correct = sum(1 for t, p in zip(true, preds) if t == p)
    print(f"  {correct}/{len(true)} on these 10 letters "
          f"(full 20,800-image test: 88.45% raw)")
    print()
    print("Apni image par try karna hai? 28x28 flat pixel list "
          "(0-255) banao aur letters.predict_name(image) chalao -- "
          "ya browser demo me letter draw karo: "
          "https://abhiyadav.cv/demo/")


if __name__ == "__main__":
    sys.exit(main())
