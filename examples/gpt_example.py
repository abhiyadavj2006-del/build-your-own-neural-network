"""GPT example -- generate text with a tiny transformer.

Run:  python3 examples/gpt_example.py

1. load("gpt") -- the pre-trained tiny GPT (300 steps on Tiny
   Shakespeare, val loss 2.44), zero training.
2. Train your own on one sentence (30 steps, a few seconds).

Core (3 lines each)::

    t = load("gpt")
    t.generate("To be, or not to be", n_new=60)

    t = Text("To be, or not to be, that is the question.")
    t.fit(steps=30)
    t.generate("To be", n_new=60)

Honest status: after 300 steps the shipped model's text has real
words and Shakespeare-like fragments but no coherent sentences.
Readable text needs the longer training run in progress (Track 2,
registry entry "gpt-long").
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import Text, load  # noqa: E402


def main():
    t = load("gpt")
    prompt = "To be, or not to be"
    print(f"load('gpt') continues {prompt!r}:")
    print(f"  {t.generate(prompt, n_new=80, temperature=0)!r}")
    print()
    print("Train your own on one sentence (30 steps):")
    mine = Text("To be, or not to be, that is the question. "
                "Whether tis nobler in the mind to suffer.")
    history = mine.fit(steps=30)
    print(f"  val loss {history['val_loss_initial']:.2f} -> "
          f"{history['val_loss_final']:.2f}")
    print(f"  {mine.generate('To be', n_new=60, temperature=1.0, seed=7)!r}")
    print()
    print("Both are garbled -- 30 steps buys letters, 300 steps buys")
    print("fragments. Coherent text needs thousands of steps (Track 2).")


if __name__ == "__main__":
    main()
