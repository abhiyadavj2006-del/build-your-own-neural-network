"""Tests for checkpoint/resume in benchmarks/run_gan_resumable.py.

A checkpointed run (train 1 epoch, save checkpoint, reload, train the
2nd epoch) must produce EXACTLY the same weights and per-epoch losses as
an uninterrupted 2-epoch run with the same seed and data -- weights,
Adam moments and rng state are all restored.

Run with:  python3 tests/run_tests.py
Or alone:  python3 tests/test_gan_resume.py
"""

import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "benchmarks"))

from gan import GAN  # noqa: E402
from run_gan_resumable import load_checkpoint, save_checkpoint  # noqa: E402


def _tiny_data(n=32, seed=7):
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(784)] for _ in range(n)]


def _weights_snapshot(gan):
    snap = {}
    for net_key, net in (("generator", gan.generator),
                         ("discriminator", gan.discriminator)):
        for layer_key, layer in (("fc1", net.fc1), ("fc2", net.fc2)):
            snap[(net_key, layer_key)] = (
                [list(row) for row in layer.W], list(layer.b))
    return snap


class TestGanResume(unittest.TestCase):
    def test_checkpoint_resume_is_bit_identical(self):
        X = _tiny_data()
        kw = dict(batch_size=8, g_steps=3, d_steps=1,
                  label_smoothing=0.1, lr_g=3e-4, lr_d=1e-4)

        # uninterrupted: 2 epochs in one go
        ref = GAN(seed=42, lr_g=3e-4, lr_d=1e-4)
        ref.train(X, epochs=2, verbose=False, **kw)

        # checkpointed: 1 epoch, save, reload, 1 more epoch
        gan = GAN(seed=42, lr_g=3e-4, lr_d=1e-4)
        gan.train(X, epochs=1, verbose=False, **kw)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.json")
            save_checkpoint(path, gan, 1, 12.5)
            gan2, done, banked = load_checkpoint(path)
        self.assertEqual(done, 1)
        self.assertEqual(banked, 12.5)
        gan2.train(X, epochs=1, verbose=False, **kw)

        self.assertEqual(gan2.d_losses, ref.d_losses)
        self.assertEqual(gan2.g_losses, ref.g_losses)
        self.assertEqual(_weights_snapshot(gan2), _weights_snapshot(ref))
        # rng state must also match (eval draws after training depend on it)
        self.assertEqual(gan2.rng.getstate(), ref.rng.getstate())
        # and the next noise draws agree exactly
        self.assertEqual(gan2.sample_noise(4), ref.sample_noise(4))

    def test_checkpoint_roundtrip_preserves_adam_state(self):
        X = _tiny_data()
        gan = GAN(seed=42, lr_g=3e-4, lr_d=1e-4)
        gan.train(X, epochs=1, batch_size=8, verbose=False,
                  g_steps=3, label_smoothing=0.1, lr_g=3e-4, lr_d=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.json")
            save_checkpoint(path, gan, 1, 1.0)
            gan2, _, _ = load_checkpoint(path)
        self.assertEqual(gan2.opt_g.t, gan.opt_g.t)
        self.assertEqual(gan2.opt_d.t, gan.opt_d.t)
        for net in ("generator", "discriminator"):
            for layer_key in ("fc1", "fc2"):
                l1 = getattr(getattr(gan, net), layer_key)
                l2 = getattr(getattr(gan2, net), layer_key)
                self.assertEqual(l1.W, l2.W)
                self.assertEqual(l1.b, l2.b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
