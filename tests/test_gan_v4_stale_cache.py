"""tests/test_gan_v4_stale_cache.py -- regression test for the stale _WT bug.

Root cause (found 2026-12-07 at the epoch-7 mid-run eval): BatchedDense
caches W transposed (``_WT``) on first forward; BatchedAdam.step updates W
in place and never invalidates the cache; and the v4 training path never
called mark_dirty(). So both fc layers' forwards kept using the transpose
of their INITIAL weights for the whole run -- the recorded per-epoch
losses looked moderate (D ~0.55, G ~1.35) while the true checkpoint
discriminator was broken (epoch 1: collapsed to ~0; epoch 4:
D(real)~0.70/D(fake)~0.61; epoch 7: D(real)~0.12/D(fake)~0.13, i.e. it
rejected 98% of real images). The samples never became digits: the
generator's fc1 was frozen the same way, so only its conv layers could
learn. The grad checks never caught it: they call forward then backward
once, with no Adam step in between.

The tests pin the contract at the level that actually broke: after one
training step the fc forward, given the SAME input, must reflect the
updated weights (and the cache must be dropped by the step itself).
A whole-network output-change test would NOT catch this bug -- the conv
layers learn normally and would move the output anyway -- so the tests
drive each fc layer directly with a fixed input vector.
"""

import math
import os
import random
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

from gan_v4 import GANv4  # noqa: E402
from gan_v2 import BatchedDense  # noqa: E402


def _maxdiff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


class TestBatchedDenseCacheContract(unittest.TestCase):
    def test_forward_uses_current_weights_after_mark_dirty(self):
        # Explicit small weights so the expected output is hand-computed.
        W = [1.0, 0.0, 0.0,   # out 0 reads in 0
             0.0, 1.0, 0.0]   # out 1 reads in 1
        b = [0.5, -0.5]
        dense = BatchedDense(3, 2, W=list(W), b=list(b))
        x = [2.0, 3.0, 4.0]
        out1 = dense.forward(list(x), 1)
        self.assertEqual(out1, [2.5, 2.5])
        # Simulate BatchedAdam: weights move IN PLACE, cache untouched.
        dense.W[:] = [0.0, 0.0, 1.0,
                      1.0, 0.0, 0.0]
        dense.mark_dirty()
        out2 = dense.forward(list(x), 1)
        # out 0 now reads in 2 (4.0 + 0.5); out 1 reads in 0 (2.0 - 0.5).
        self.assertEqual(out2, [4.5, 1.5])


class TestFcLearnsAcrossStep(unittest.TestCase):
    def _tiny_batch(self, gan, bsz=4):
        rng = random.Random(0)
        real = [2.0 * (rng.randint(0, 255) / 255.0) - 1.0
                for _ in range(bsz * 784)]
        fake = gan.generate_batch(gan.sample_noise(bsz), bsz)
        return real, fake

    def test_discriminator_fc_moves_after_d_step(self):
        gan = GANv4(seed=42)
        real, fake = self._tiny_batch(gan)
        # Fixed fc input: the leaky2 activations of one real image.
        gan.discriminator.forward_logits(real[:784], 1)
        feat = list(gan.discriminator._leaky2_out)
        fc = gan.discriminator.fc
        before = fc.forward(list(feat), 1)
        gan._train_discriminator_batch(real, fake, real_target=0.9)
        # The step itself must have dropped the cached transpose.
        # (assertTrue, not assertIsNone: the cached list is 1568
        # floats and would flood a failure message.)
        self.assertTrue(fc._WT is None,
                        "discriminator fc cache was not dropped "
                        "by the training step")
        after = fc.forward(list(feat), 1)
        self.assertGreater(_maxdiff(before, after), 1e-6,
                           "fc forward unchanged after an Adam step: "
                           "the cached transpose was not invalidated")

    def test_generator_fc_moves_after_g_step(self):
        gan = GANv4(seed=42)
        z = gan.sample_noise(1)[0]
        fc1 = gan.generator.fc1
        before = fc1.forward(list(z), 1)
        gan._train_generator_batch(4)
        self.assertTrue(fc1._WT is None,
                        "generator fc1 cache was not dropped "
                        "by the training step")
        after = fc1.forward(list(z), 1)
        self.assertGreater(_maxdiff(before, after), 1e-6,
                           "fc1 forward unchanged after an Adam step: "
                           "the cached transpose was not invalidated")

if __name__ == "__main__":
    unittest.main()
