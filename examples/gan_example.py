"""GAN example -- draw new images with a generator.

Run:  python3 examples/gan_example.py

load("gan") is the pre-trained vanilla GAN (zero training). It draws
28x28 images from random noise and its discriminator scores them.

Core (3 lines)::

    g = load("gan")
    g.generate(n=8)            # -> 8 new images
    g.discriminate(image)      # -> P(real), what the discriminator thinks

Honest status: this generator is mode-collapsed -- it fools its
discriminator 85% of the time while drawing bright noise, not
digits. The pictures below show that plainly. A generator that
draws real digits is being trained (Track 1, registry "gan-v2").
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from nn import load, show_image  # noqa: E402


def main():
    g = load("gan")
    print("load('gan'): vanilla GAN, generator 100 -> 256 -> 784")
    images = g.generate(n=4, seed=7)
    for i, img in enumerate(images):
        print(f"\nSample {i + 1} -- discriminator says "
              f"P(real) = {g.discriminate(img):.2f}:")
        print(show_image(img))
    print()
    print("Bright noise, not digits -- that is mode collapse, stated")
    print("honestly. The 85% fool rate measures the discriminator,")
    print("not the quality of the pictures.")


if __name__ == "__main__":
    main()
