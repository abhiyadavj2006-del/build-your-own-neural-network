"""Word example -- recognise a drawn word by segmenting it into
letters and classifying each one.

Run:  python3 examples/word_example.py  (Windows: py/python examples/word_example.py)

load("words") is the real word pipeline (experimental): it splits
a word image into letters at the empty columns between strokes and
reads each letter with the letter CNN. This example runs it on 3
real word strips shipped in this repo as check vectors
(tools/word_check_vectors.json -- built from held-out EMNIST
Letters test images). No download needed.

Core (2 lines)::

    w = load("words")
    w.predict(strip, width=151)    # -> "SPEAK" (hopefully)

Honest status: on 200 synthetic words built from held-out EMNIST
test letters it gets 51.5% (103/200) of words fully right (87.6%
of letters right) with the demo's pair-specialist wrapper,
50.0% (100/200) / 87.4% with the main letter model alone --
load("words") yahi main-model wala hai. Letter errors multiply, and
touching letters break the segmentation outright -- experimental,
use it to explore, not to rely on. The 3 strips below are check
vectors, not a benchmark.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(f"usage: python3 {sys.argv[0]}  (Windows: py/python {sys.argv[0]}; no arguments; "
              f"got: {' '.join(sys.argv[1:])})", file=sys.stderr)
        raise SystemExit(2)
    w = load("words")
    print("load('words'): segment + letter CNN "
          "(experimental, ~50% of synthetic words fully right)")

    path = os.path.join(REPO_ROOT, "tools", "word_check_vectors.json")
    with open(path, encoding="utf-8") as f:
        vectors = [v for v in json.load(f)["vectors"] if v.get("grid")]
    for v in vectors:
        pred = w.predict(v["grid"], width=v["width"])
        mark = "ok  " if pred == v["word"] else "MISS"
        print(f"  true {v['word']} -> predicted {pred}  [{mark}]")
    print()
    print("Browser me khud word draw karke dekho (Words mode, "
          "experimental): https://abhiyadav.cv/demo/")


if __name__ == "__main__":
    sys.exit(main())
