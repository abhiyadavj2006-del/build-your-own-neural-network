"""Diagnostic: do batched and single-sample paths agree?

- generate(z) vs generate_batch([z], 1) vs generate_batch([z]*32, 32)[0]
- discriminate(x) vs discriminator.forward on a batch of 32 copies of x
- discriminate(x1) alone vs x1 inside a mixed batch [x1, x2]

If batched != single, the training fakes (batched) differ from the eval
fakes (single) -- which would explain the loss-vs-eval D discrepancy.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_gan  # noqa: E402
from run_gan_v4 import load_checkpoint  # noqa: E402

CKPT = os.path.join(HERE, "..", "data", "gan_v4_checkpoint.json")


def maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    gan, epochs_done, _ = load_checkpoint(CKPT)
    print(f"checkpoint: {epochs_done} epochs done")

    z = gan.sample_noise(1)[0]
    a = gan.generate(z)
    b = gan.generate_batch([z], 1)
    c = gan.generate_batch([z] * 32, 32)[:784]
    print(f"generate vs generate_batch([z],1): maxdiff {maxdiff(a, b):.3e}")
    print(f"generate vs generate_batch([z]*32,32)[0]: "
          f"maxdiff {maxdiff(a, c):.3e}")

    _, _, x_test, _ = run_gan.load_mnist_npz()
    x1 = run_gan.scale_to_tanh(x_test[0])
    x2 = run_gan.scale_to_tanh(x_test[1])
    d1 = gan.discriminate(x1)
    flat32 = [v for _ in range(32) for v in x1]
    d32 = gan.discriminator.forward(flat32, 32)[0]
    print(f"discriminate(x1)={d1:.6f} vs batched-32-copies[0]={d32:.6f} "
          f"diff {abs(d1 - d32):.3e}")
    mixed = [v for x in (x1, x2) for v in x]
    dm = gan.discriminator.forward(mixed, 2)
    print(f"mixed batch: x1={dm[0]:.6f} (alone {d1:.6f}), "
          f"x2={dm[1]:.6f} (alone {gan.discriminate(x2):.6f})")


if __name__ == "__main__":
    main()
