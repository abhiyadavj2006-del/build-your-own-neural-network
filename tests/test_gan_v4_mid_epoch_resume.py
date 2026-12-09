"""Tests for mid-epoch checkpointing in benchmarks/run_gan_v4.py.

A run interrupted mid-epoch (mid checkpoint saved, a fresh GAN
rebuilt from it, training continued) must produce EXACTLY the same
per-epoch losses, weights and rng state as an uninterrupted run with
the same seed and data -- the resume is bit-identical, not
approximate. A mid checkpoint from another run config, or for an
already-finished epoch, must be rejected, never silently applied.

Run with:  python3 tests/run_tests.py
Or alone:  python3 tests/test_gan_v4_mid_epoch_resume.py
"""

import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "benchmarks"))

from gan_v4 import GANv4  # noqa: E402
import run_gan_v4  # noqa: E402
from run_gan_v4 import (  # noqa: E402
    load_mid_checkpoint,
    save_mid_checkpoint,
)


class _Interrupt(Exception):
    """Raised by the test callback to simulate a restart mid-epoch."""


def _tiny_data(n=128, seed=3):
    rng = random.Random(seed)
    return [[rng.randint(0, 255) for _ in range(784)] for _ in range(n)]


def _weights_snapshot(gan):
    snap = {}
    for net_key, net, keys in (
            ("generator", gan.generator,
             ("fc1", "conv1", "conv2", "conv3")),
            ("discriminator", gan.discriminator,
             ("conv1", "conv2", "fc"))):
        for key in keys:
            layer = getattr(net, key)
            snap[(net_key, key)] = (list(layer.W), list(layer.b))
    return snap


class TestMidEpochResume(unittest.TestCase):
    def test_mid_epoch_resume_is_bit_identical(self):
        X = _tiny_data()
        train_n = len(X)
        batch_size = 32
        batches_per_epoch = -(-train_n // batch_size)
        kw = dict(batch_size=batch_size, g_steps=1, d_steps=1,
                  label_smoothing=0.1, lr_g=2e-4, lr_d=2e-4)

        # Uninterrupted: 2 epochs in one go.
        ref = GANv4(seed=42)
        ref.train(X, epochs=2, verbose=False, **kw)

        # Interrupted: stop mid-epoch 1 (after batch 2 of 4) by saving
        # a mid checkpoint and raising, exactly as a VM restart would.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mid.json")
            saved = {}

            def _cb(epoch, batches_done, gan, state):
                if epoch == 1 and batches_done == 2:
                    save_mid_checkpoint(
                        path, gan, epoch, batches_done, state["idx"],
                        state["d_sum"], state["g_sum"], 12.5,
                        train_n, batch_size, batches_per_epoch, 0)
                    saved["batches_done"] = batches_done
                    raise _Interrupt()

            gan = GANv4(seed=42)
            with self.assertRaises(_Interrupt):
                gan.train(X, epochs=2, verbose=False, batch_callback=_cb,
                          **kw)
            self.assertEqual(saved["batches_done"], 2)
            self.assertFalse(os.path.exists(path + ".tmp"),
                             "atomic save must not leave a .tmp file")

            # Fresh GAN rebuilt from the mid file, then continued.
            fresh = GANv4(seed=42)
            gan2, banked, mid_state = load_mid_checkpoint(
                path, fresh, train_n, batch_size, batches_per_epoch, 0)
            self.assertEqual(banked, 12.5)
            self.assertEqual(mid_state["epoch"], 1)
            self.assertEqual(mid_state["batches_done"], 2)
            gan2.train(X, epochs=2, verbose=False,
                       mid_state=mid_state, **kw)

        self.assertEqual(gan2.d_losses, ref.d_losses)
        self.assertEqual(gan2.g_losses, ref.g_losses)
        self.assertEqual(_weights_snapshot(gan2), _weights_snapshot(ref))
        # rng state must also match (eval draws after training depend
        # on it) and the next noise draws agree exactly.
        self.assertEqual(gan2.rng.getstate(), ref.rng.getstate())
        self.assertEqual(gan2.sample_noise(4), ref.sample_noise(4))
        # Adam step counters match too.
        self.assertEqual(gan2.opt_g.t, ref.opt_g.t)
        self.assertEqual(gan2.opt_d.t, ref.opt_d.t)

    def test_mid_checkpoint_epochs_done_follows_completed_epochs(self):
        """Regression: a mid checkpoint saved during epoch 2 must
        record epochs_done=1, not the launch-time 0.

        On 2026-12-08 the live run resumed epoch 1 from its mid file,
        completed it, then died mid-epoch-2: its epoch-2 mid saves
        still carried epochs_done=0, so the next launch rejected them
        ("mismatch: epochs_done is 0, this run wants 1") and epoch 2
        restarted from batch 0. run()'s batch callback now derives
        the count from the epoch being trained (epoch - 1).
        """
        real_save = run_gan_v4.save_mid_checkpoint
        calls = []

        def _spy(*args, **kwargs):
            # save_mid_checkpoint(path, gan, epoch, batches_done,
            # idx, d_sum, g_sum, train_seconds, train_n, batch_size,
            # batches_per_epoch, epochs_done)
            calls.append((args[2], args[11]))
            real_save(*args, **kwargs)
            if args[2] == 2:
                raise _Interrupt()

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            mid = os.path.join(tmp, "mid.json")
            run_gan_v4.save_mid_checkpoint = _spy
            try:
                with self.assertRaises(_Interrupt):
                    run_gan_v4.run(train_n=128, epochs=2, batch_size=32,
                                   checkpoint=ckpt, mid_checkpoint=mid,
                                   mid_interval=1, cnn_eval=False)
            finally:
                run_gan_v4.save_mid_checkpoint = real_save
            # The epoch-2 save must record 1 completed epoch...
            self.assertIn((2, 1), calls)
            # ...and the next launch (epochs_done=1) must accept it.
            fresh = GANv4(seed=42)
            _, _, mid_state = load_mid_checkpoint(
                mid, fresh, 128, 32, 4, 1)
            self.assertEqual(mid_state["epoch"], 2)
            self.assertEqual(mid_state["batches_done"], 1)

    def test_mid_checkpoint_rejected_on_mismatch(self):
        X = _tiny_data()
        train_n = len(X)
        batch_size = 32
        batches_per_epoch = -(-train_n // batch_size)
        gan = GANv4(seed=42)
        idx = list(range(train_n))
        random.Random(1).shuffle(idx)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mid.json")
            save_mid_checkpoint(path, gan, 1, 2, idx, 1.0, 1.0, 0.0,
                                train_n, batch_size, batches_per_epoch, 0)
            # Wrong train_n.
            with self.assertRaises(ValueError):
                load_mid_checkpoint(path, gan, 999, batch_size,
                                    batches_per_epoch, 0)
            # Wrong seed.
            with self.assertRaises(ValueError):
                load_mid_checkpoint(path, GANv4(seed=43), train_n,
                                    batch_size, batches_per_epoch, 0)
            # Wrong batch size.
            with self.assertRaises(ValueError):
                load_mid_checkpoint(path, gan, train_n, 16,
                                    -(-train_n // 16), 0)
            # Epoch already finished (epochs_done moved on).
            with self.assertRaises(ValueError):
                load_mid_checkpoint(path, gan, train_n, batch_size,
                                    batches_per_epoch, 1)
            # Corrupt file.
            with open(path, "w") as f:
                f.write("{not json")
            with self.assertRaises(ValueError):
                load_mid_checkpoint(path, gan, train_n, batch_size,
                                    batches_per_epoch, 0)

    def test_mid_save_keeps_backup_and_no_tmp(self):
        gan = GANv4(seed=42)
        train_n, batch_size = 128, 32
        batches_per_epoch = -(-train_n // batch_size)
        idx = list(range(train_n))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mid.json")
            save_mid_checkpoint(path, gan, 1, 1, idx, 1.0, 1.0, 0.0,
                                train_n, batch_size, batches_per_epoch, 0)
            save_mid_checkpoint(path, gan, 1, 2, idx, 2.0, 2.0, 1.0,
                                train_n, batch_size, batches_per_epoch, 0)
            self.assertFalse(os.path.exists(path + ".tmp"))
            self.assertTrue(os.path.exists(path + ".bak"))
            with open(path) as f:
                self.assertEqual(json.load(f)["batches_done"], 2)
            with open(path + ".bak") as f:
                self.assertEqual(json.load(f)["batches_done"], 1)

    def test_train_rejects_bad_mid_state(self):
        X = _tiny_data()
        gan = GANv4(seed=42)
        # Mid state for a later epoch than the next one.
        with self.assertRaises(ValueError):
            gan.train(X, epochs=1, verbose=False, mid_state={
                "epoch": 5, "batches_done": 1,
                "idx": list(range(len(X))), "d_sum": 1.0,
                "g_sum": 1.0, "batches": 1})
        # Idx length does not match the dataset.
        with self.assertRaises(ValueError):
            gan.train(X, epochs=1, verbose=False, mid_state={
                "epoch": 1, "batches_done": 1, "idx": [0, 1],
                "d_sum": 1.0, "g_sum": 1.0, "batches": 1})
        # Batch offset outside the epoch.
        with self.assertRaises(ValueError):
            gan.train(X, epochs=1, verbose=False, mid_state={
                "epoch": 1, "batches_done": 99,
                "idx": list(range(len(X))), "d_sum": 1.0,
                "g_sum": 1.0, "batches": 99})


if __name__ == "__main__":
    unittest.main(verbosity=2)
