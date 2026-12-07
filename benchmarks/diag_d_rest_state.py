"""Diagnostic: is the epoch-4 checkpoint D genuinely weak at rest, or does
it self-heal in a few D-steps (as the epoch-1 checkpoint did)?

Also checks the BatchedDense _WT cache state on a fresh load.

Loads data/gan_v4_checkpoint.json, measures D(real)/D(fake) on 20 held-out
reals + 20 fresh fakes (same real selection as eval_gan_v4_checkpoint.py),
then runs 3 _train_discriminator_batch steps (the trainer's own D step,
real_target=0.9) and re-measures after each.
"""
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_gan  # noqa: E402
from run_gan_v4 import load_checkpoint  # noqa: E402

CKPT = os.path.join(HERE, "..", "data", "gan_v4_checkpoint.json")


def main():
    gan, epochs_done, _ = load_checkpoint(CKPT)
    print(f"checkpoint: {epochs_done} epochs done, "
          f"D {gan.d_losses} G {gan.g_losses}")
    fc = gan.discriminator.fc
    print(f"_WT is None right after load (before any forward): "
          f"{fc._WT is None}")

    _, _, x_test, _ = run_gan.load_mnist_npz()
    rng = random.Random(42)
    test_idx = list(range(len(x_test)))
    rng.shuffle(test_idx)
    test_idx = test_idx[:200]
    reals = [run_gan.scale_to_tanh(x_test[i]) for i in test_idx[:20]]
    fakes = [gan.generate(gan.sample_noise(1)[0]) for _ in range(20)]

    def means():
        pr = [gan.discriminate(x) for x in reals]
        pf = [gan.discriminate(x) for x in fakes]
        return sum(pr) / len(pr), sum(pf) / len(pf)

    dr, df = means()
    print(f"AT REST: D(real)={dr:.4f} D(fake)={df:.4f}")
    # implied losses from the at-rest means (label smoothing 0.9/0.0)
    d_impl = (-(0.9 * math.log(max(dr, 1e-9)) + 0.1 * math.log(max(1 - dr, 1e-9)))
              - math.log(max(1 - df, 1e-9))) / 2
    g_impl = -math.log(max(df, 1e-9))
    print(f"implied losses from at-rest means: D {d_impl:.4f} G {g_impl:.4f} "
          f"(recorded epoch-4: D {gan.d_losses[-1]:.4f} "
          f"G {gan.g_losses[-1]:.4f})")
    print(f"_WT is None after forwards: {fc._WT is None} "
          f"(expected False: cache built on first forward)")
    wt = fc.WT()
    w_t = [fc.W[r * fc.in_size + c] for c in range(fc.in_size)
           for r in range(fc.out_size)]
    print(f"WT() == transpose(W): {wt == w_t}")

    for step in range(3):
        batch_idx = test_idx[20 + step * 32: 20 + (step + 1) * 32]
        real_flat = [2.0 * (v / 255.0) - 1.0
                     for i in batch_idx for v in x_test[i]]
        fake_flat = gan.generate_batch(gan.sample_noise(32), 32)
        loss = gan._train_discriminator_batch(
            real_flat, fake_flat, real_target=0.9)
        dr, df = means()
        print(f"after D-step {step + 1}: batch loss {loss:.4f} -> "
              f"D(real)={dr:.4f} D(fake)={df:.4f}")


if __name__ == "__main__":
    main()
