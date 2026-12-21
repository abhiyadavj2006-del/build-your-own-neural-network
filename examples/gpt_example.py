"""GPT example -- generate text with a tiny transformer.

Run:  python3 examples/gpt_example.py  (Windows: py/python examples/gpt_example.py)

1. load("gpt") -- the pre-trained tiny GPT (300 steps on Tiny
   Shakespeare, val loss 2.44), zero training.
2. Train your own on one sentence (30 steps).

Core (3 lines each)::

    t = load("gpt")
    t.generate("To be, or not to be", n_new=60, seed=7)

    t = Text("To be, or not to be, that is the question. "
             "Whether tis nobler in the mind to suffer.")  # seed=42 default
    t.fit(steps=30)   # text >= ~50 chars chahiye, warna fit() ValueError
    t.generate("To be", n_new=60, seed=7)

Seed note: Text.generate defaults to seed=1234, so even without
seed= the same prompt returns the same sampled text on every
call -- pass a different seed for a different sample
(temperature=0 is greedy and ignores the seed entirely).

Honest status: after 300 steps the shipped model's text has real
words and Shakespeare-like fragments but no coherent sentences.
Longer runs exist in the registry -- load("gpt-long") (3,250
steps, val 1.91), load("gpt-lrdecay") (5,250 steps, val 1.72)
and load("gpt-longrun") (15,000 total steps; best val 1.6178 at
step 14,250, final val 1.6269 -- the shipped weights are that
best-val point, read from the in-repo demo/gpt_longrun_weights.js,
so no local raw JSON is needed; fresh-clone caveat, 21 Dec 2026
audit: weights file pehle se repo me hai, par ye JS loader wala
src/nn.py us audit tak GitHub par push nahi hua tha, isliye
usse pehle ke fresh clone me load("gpt-longrun") nahi chalega --
push-ready src/nn.py land hote hi chalega). Big-sample
real-word check (~1,200 generated words per model):
gpt-longrun 83.19%
(995/1196) vs gpt-lrdecay 84.29% (1030/1222) -- farak -1.09pp,
statistically significant nahi; val loss me longrun aage hai,
real-word me dono barabar ke aas-paas hain. Even the longest run
still writes garbled text with invented words -- no coherent
sentences yet. Note: this example takes ~1-2 minutes in total
(pure Python generation + 30 training steps; measured 80 s in a
clean copy on this machine, 21 Dec 2026 -- slow laptop par zyada
time normal hai).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import Text, load  # noqa: E402


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(f"usage: python3 {sys.argv[0]}  (Windows: py/python {sys.argv[0]}; no arguments; "
              f"got: {' '.join(sys.argv[1:])})", file=sys.stderr)
        raise SystemExit(2)
    t = load("gpt")
    prompt = "To be, or not to be"
    print(f"load('gpt') continues {prompt!r}:")
    print(f"  {t.generate(prompt, n_new=40, temperature=0)!r}")
    print()
    print("Train your own on one sentence (30 steps):")
    mine = Text("To be, or not to be, that is the question. "
                "Whether tis nobler in the mind to suffer.")
    history = mine.fit(steps=30)
    print(f"  val loss {history['val_loss_initial']:.4f} -> "
          f"{history['val_loss_final']:.4f}")
    print(f"  {mine.generate('To be', n_new=60, temperature=1.0, seed=7)!r}")
    print()
    print("Both are garbled -- 30 steps buys letters, 300 steps buys")
    print("fragments. Longer runs (load('gpt-long'), load('gpt-lrdecay'),")
    print("load('gpt-longrun') -- best val 1.6178 at step 14,250 of")
    print("15,000) are better but still not coherent sentences;\n"
          "big-sample real words gpt-longrun 83.19% (995/1196) vs "
          "gpt-lrdecay 84.29% (1030/1222), farak significant nahi.")


if __name__ == "__main__":
    sys.exit(main())
