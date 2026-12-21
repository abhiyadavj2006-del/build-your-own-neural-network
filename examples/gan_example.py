"""GAN example -- draw new digit images with a generator.

Run:  python3 examples/gan_example.py  (Windows: py/python examples/gan_example.py)

load("gan-v6") is the conditional DCGAN that draws the digit you
ask for (zero training; its weights ship in this repo as
demo/gan_v6_weights.js, the same file the browser demo uses).
Fresh-clone note (21 Dec 2026 audit): src/gan_v6.py imports
src/gan_v2.py, src/gan_v4.py and src/gan_v5.py, and building it
also loads the frozen critic weights data/cnn_digit_model.json
-- sab files repo me hain, so a fresh clone loads it from repo
files alone. Registry ke 15 models me se 14 fresh clone me
chalte hain, sirf gan v1 local/Hugging Face-only hai. If a repo
file is missing or damaged, this script prints that gap honestly
instead of crashing.

Core (3 lines)::

    g = load("gan-v6")
    g.generate(n=8, digit=7, seed=1)   # -> 8 images of digit 7
    g.discriminate(image)              # -> P(real), see caveat below

Seed note: the script below uses seed=1 for both digits, so it
prints the same images on every run (and the digit-7 and digit-3
samples share the same noise vectors -- only the asked digit
differs). Pass a different seed for new samples; without seed=
the generator draws from its own advancing RNG instead.

Honest numbers: on 1,000 fresh samples, independent classifiers
that played no part in training recognise the asked digit
97.0% (MLP) / 96.2% (CNN) of the time; the frozen critic used in
training says 98.2% on that set (99.0% on the original 200 --
teaching-to-the-test, so trust the independent numbers). Digits
are readable but thicker/noisier than real MNIST, digit 5 is the
weakest (~88-89% independent), and the discriminator collapsed
(P(real) ~0.45 for real and fake alike), so discriminate() is
NOT a realism score.

The older generators are kept for honesty, not hidden:
load("gan") is the mode-collapsed vanilla GAN (bright noise, 85%
fool rate in the recorded eval (eval_n=200), 86% on a re-verify
noise draw)
whose weights are local/Hugging Face only
(data/gan_model.json is gitignored -- a fresh clone cannot load
it until that file is downloaded from Hugging Face, 9.42 MB),
and load("gan-v2") fixed the
collapse but still drew no digits (uske code+weights bhi repo
me hain -- upar wala note dekho).
gan-v6 is the one to use.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load, show_image  # noqa: E402


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(f"usage: python3 {sys.argv[0]}  (Windows: py/python {sys.argv[0]}; no arguments; "
              f"got: {' '.join(sys.argv[1:])})", file=sys.stderr)
        raise SystemExit(2)
    try:
        g = load("gan-v6")
    except (FileNotFoundError, ModuleNotFoundError) as e:
        print(f"load('gan-v6') nahi chala: {type(e).__name__}: {e}")
        print("Repo file missing/damaged lagti hai: gan-v6 ke "
              "weights repo me hain (demo/gan_v6_weights.js) aur "
              "src/gan_v6.py src/gan_v2.py, src/gan_v4.py aur "
              "src/gan_v5.py import karta hai (aur frozen critic "
              "weights data/cnn_digit_model.json load hote hain) "
              "-- sab files repo me honi chahiye; git status / "
              "fresh clone se restore karo. Tab tak browser demo "
              "dekho: https://abhiyadav.cv/demo/gan.html")
        return 1
    print("load('gan-v6'): conditional DCGAN, digit maango, "
          "digit milega (independent check 96-97%)")
    for digit in (7, 3):
        images = g.generate(n=2, digit=digit, seed=1)
        for i, img in enumerate(images):
            print(f"\nDigit {digit}, sample {i + 1} -- discriminator "
                  f"P(real) = {g.discriminate(img):.2f} "
                  f"(collapsed hai, realism score nahi):")
            print(show_image(img))
    print()
    print("Readable digits, real MNIST se mote/noisier -- yahi sach "
          "hai. Browser me digit picker ke saath: "
          "https://abhiyadav.cv/demo/gan.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
