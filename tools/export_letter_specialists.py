#!/usr/bin/env python3
"""Export the letter pair specialists (LI, GQ) to demo JS weights.

The specialists are tiny binary LetterCNNs (same architecture as the
shipped letter model, 2 outputs instead of 26), trained by
benchmarks/pilot_letters_specialists.py on the pair classes only.
The demo (demo/cnn_letter.js) runs them alongside the main letter
model and redistributes probability inside each confused pair
(pair-mass routing, threshold 0.5); the GQ specialist's G logit
carries a +0.75 log-odds bias (benchmarks/pilot_gq_recalibration.py,
shipped 2026-12-11).

Output format mirrors benchmarks/run_emnist_letters.py's export_js
(_fmt 6 decimals, mat4/mat/vec, node module.exports), so the JS
forward pass needs no special casing beyond the output count.

Pure Python standard library only. Run:
    python3 tools/export_letter_specialists.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pilot_letters_specialists import load_specialist, spec_path  # noqa: E402

DEMO_DIR = os.path.join(ROOT, "demo")

# Pair-subset numbers (canvas, full 1,600-image G/Q or L/I test
# subset) from the pilot results -- LI from
# benchmarks/letters_specialists_pilot.json, GQ at the shipped bias
# +0.75 from benchmarks/gq_recalibration_pilot.json.
PAIR_INFO = {
    "LI": {"letters": ("L", "I"), "pair": (11, 8)},
    "GQ": {"letters": ("G", "Q"), "pair": (6, 16)},
}


def _fmt(f):
    return f"{f:.6f}"


def export_specialist(tag, out_path):
    net, data = load_specialist(spec_path(tag))
    assert data["n_classes"] == 2
    assert data["conv_filters"] == 8 and data["hidden"] == 64

    def mat4(w):
        return "[" + ",".join(
            "[" + ",".join(
                "[" + ",".join(
                    "[" + ",".join(_fmt(v) for v in row) + "]"
                    for row in kernel) + "]"
                for kernel in ch) + "]"
            for ch in w) + "]"

    def mat(rows):
        return "[" + ",".join(
            "[" + ",".join(_fmt(v) for v in row) + "]" for row in rows
        ) + "]"

    def vec(v):
        return "[" + ",".join(_fmt(x) for x in v) + "]"

    letters = PAIR_INFO[tag]["letters"]
    pilot = json.load(open(os.path.join(
        ROOT, "benchmarks",
        "letters_specialists_pilot.json" if tag == "LI"
        else "gq_recalibration_pilot.json")))
    if tag == "LI":
        pair = pilot["pair_subsets"]["LI"]["specialist"]
        pair_acc = pair["canvas"]
        pair_note = (f"pair-subset canvas accuracy "
                     f"{pair_acc * 100:.2f}% (specialist alone, "
                     f"n={pair['n']}) vs main model "
                     f"{pilot['pair_subsets']['LI']['main_model']['canvas'] * 100:.2f}%")
    else:
        pair = pilot["bias_sweep"]["0.75"]["pair_subset_canvas"]
        pair_acc = pair["pair_acc"]
        pair_note = (f"pair-subset canvas accuracy at the shipped "
                     f"bias +0.75: {pair_acc * 100:.2f}% "
                     f"(G {pair['g_acc'] * 100:.2f}%, "
                     f"Q {pair['q_acc'] * 100:.2f}%, n={pair['n']}) -- "
                     f"bias applied in demo/cnn_letter.js, not here")

    const_w = f"LETTER_SPECIALIST_{tag}_WEIGHTS"
    const_i = f"LETTER_SPECIALIST_{tag}_INFO"
    js = f"""/* letter_specialist_{tag.lower()}_weights.js -- weights for the
   {letters[0]}-vs-{letters[1]} pair specialist used by the "Draw a
   letter" demo. A tiny binary LetterCNN (14x14x1 -> Conv2D(8, 3x3,
   ReLU) -> MaxPool2D(2x2) -> flatten (288) -> Dense(64, ReLU) ->
   Dense(2, softmax)), trained by
   benchmarks/pilot_letters_specialists.py on the pair classes only
   (2 epochs, same augmentation as the main letter model). The demo
   (demo/cnn_letter.js) runs it alongside the main letter CNN and
   redistributes probability inside the pair when the main model's
   {letters[0]}+{letters[1]} mass reaches 0.5 (pair-mass routing).
   {pair_note}.
   Plain data, no code: demo/cnn_letter.js does the forward pass.
*/
const {const_i} = {{
  pair: "{tag}",
  letters: "{letters[0]}{letters[1]}",
  pairAccuracyCanvas: {pair_acc:.4f},
  classes: 2,
  hidden: 64,
  convFilters: 8,
  epochs: {data['epochs_done']},
  source: "EMNIST Letters pair subset (benchmarks/pilot_letters_specialists.py)"
}};

const {const_w} = {{
  convW: {mat4(net.conv.W)},
  convB: {vec(net.conv.b)},
  W1: {mat(net.dense1.W)},
  b1: {vec(net.dense1.b)},
  W2: {mat(net.dense2.W)},
  b2: {vec(net.dense2.b)}
}};

if (typeof module !== 'undefined' && module.exports) {{
  module.exports = {{ {const_w}, {const_i} }};
}}
"""
    with open(out_path, "w") as f:
        f.write(js)
    print(f"  exported {tag} -> {out_path} "
          f"({os.path.getsize(out_path)} bytes)")


def main():
    for tag in ("LI", "GQ"):
        out = os.path.join(
            DEMO_DIR, f"letter_specialist_{tag.lower()}_weights.js")
        export_specialist(tag, out)


if __name__ == "__main__":
    main()
