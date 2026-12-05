"""Tests for the batched GAN v2 (src/gan_v2.py, benchmarks/run_gan_v2.py).

The v2 fixes (minibatch discrimination, minibatch stddev, feature
matching) all change gradients, so the core of this file is gradient
checking: every new backward path is verified against central finite
differences on tiny networks (max error ~1e-10 in every case). The
rest pins the contracts the project relies on: batched forward == v1
per-sample forward for the same seed, save/load round-trips (including
v1-reader compatibility for md_mode="none"), checkpoint resume is
bit-identical, and the driver refuses to write to protected v1 files.

Pure standard library only. Run: python3 tests/run_tests.py
Or alone: python3 tests/test_gan_v2.py
"""

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from gan import GAN  # noqa: E402  (v1 reference)
from gan_v2 import (  # noqa: E402
    BatchedAdam,
    BatchedDense,
    Discriminator2,
    GANv2,
    Generator2,
    MinibatchDiscrimination,
    MinibatchStddev,
    _matmul,
    _transpose,
)
from neuralnet import Dense  # noqa: E402
import run_gan_v2  # noqa: E402


def _num_grad(fn, xs, eps=1e-6):
    """Central finite differences of a scalar fn over a flat list."""
    out = []
    for i in range(len(xs)):
        xp = list(xs)
        xm = list(xs)
        xp[i] += eps
        xm[i] -= eps
        out.append((fn(xp) - fn(xm)) / (2.0 * eps))
    return out


def _max_err(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


class TestMatmulBackend(unittest.TestCase):
    def test_transpose(self):
        flat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]  # 2x3
        self.assertEqual(_transpose(flat, 2, 3), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
        self.assertEqual(_transpose(_transpose(flat, 2, 3), 3, 2), flat)

    def test_matmul_matches_reference(self):
        from fastmath import FlatMatrix, flat_matmul
        rng = random.Random(5)
        a = [rng.uniform(-1, 1) for _ in range(3 * 4)]
        b = [rng.uniform(-1, 1) for _ in range(4 * 5)]
        got = _matmul(a, b, 3, 4, 5)
        want = flat_matmul(FlatMatrix(a, 3, 4),
                           FlatMatrix(b, 4, 5)).data
        self.assertEqual(len(got), 15)
        self.assertLess(_max_err(got, want), 1e-9)


class TestBatchedDense(unittest.TestCase):
    def test_forward_matches_neuralnet_dense(self):
        rng = random.Random(9)
        ref = Dense(4, 3, random.Random(9), init="he")
        layer = BatchedDense(4, 3, random.Random(9), init="he")
        x = [rng.uniform(-1, 1) for _ in range(4)]
        # C kernel (i-k-j) vs sum(map(mul)) differ by ~1 ulp.
        self.assertLess(_max_err(layer.forward(x, 1), ref.forward(x)),
                        1e-12)

    def test_backward_gradients(self):
        rng = random.Random(7)
        layer = BatchedDense(4, 3, rng, init="he")
        bsz = 2
        X = [rng.uniform(-1, 1) for _ in range(bsz * 4)]
        Z = layer.forward(X, bsz)
        dZ = [2.0 * v + 1.0 for v in Z]  # loss = sum(Z^2 + Z)
        layer.zero_grad()
        dX = layer.backward(dZ, bsz)

        def loss_w(w):
            old = layer.W
            layer.W = list(w)
            layer.mark_dirty()
            out = layer.forward(X, bsz)
            layer.W = old
            layer.mark_dirty()
            return sum(v * v + v for v in out)
        self.assertLess(_max_err(_num_grad(loss_w, layer.W),
                                layer.grad_W), 1e-6)

        def loss_b(bb):
            old, layer.b = layer.b, list(bb)
            out = layer.forward(X, bsz)
            layer.b = old
            return sum(v * v + v for v in out)
        self.assertLess(_max_err(_num_grad(loss_b, layer.b),
                                layer.grad_b), 1e-6)

        def loss_x(fx):
            out = layer.forward(fx, bsz)
            return sum(v * v + v for v in out)
        self.assertLess(_max_err(_num_grad(loss_x, X), dX), 1e-6)


class TestForwardMatchesV1(unittest.TestCase):
    def test_generator_and_discriminator_match_v1(self):
        """Same seed -> same weights -> same outputs (tolerance 1e-9)."""
        g1 = GAN(seed=42)
        g2 = GANv2(seed=42, md_mode="none")
        rng = random.Random(0)
        for _ in range(3):
            z = [rng.gauss(0, 1) for _ in range(100)]
            a, b = g1.generate(z), g2.generate(z)
            self.assertLess(_max_err(a, b), 1e-9)
            x = [rng.uniform(-1, 1) for _ in range(784)]
            self.assertAlmostEqual(g1.discriminate(x),
                                   g2.discriminate(x), places=9)

    def test_generator_param_count_unchanged(self):
        self.assertEqual(Generator2().num_parameters(), 227344)


class TestMinibatchDiscrimination(unittest.TestCase):
    def test_backward_gradients(self):
        rng = random.Random(11)
        md = MinibatchDiscrimination(4, num_kernels=2, kernel_dim=3,
                                     rng=rng, init_std=0.3)
        bsz = 3
        H = [rng.uniform(-1, 1) for _ in range(bsz * 4)]
        w = [rng.uniform(-1, 1) for _ in range(bsz * 2)]
        o = md.forward(H, bsz)
        self.assertEqual(len(o), bsz * 2)
        dH = md.backward(list(w), bsz, accumulate=True)

        def loss_h(fH):
            oo = md.forward(fH, bsz)
            return sum(a * b for a, b in zip(w, oo))
        self.assertLess(_max_err(_num_grad(loss_h, H), dH), 1e-6)

        def loss_t(fT):
            old, md.W = md.W, list(fT)
            oo = md.forward(H, bsz)
            md.W = old
            return sum(a * b for a, b in zip(w, oo))
        self.assertLess(_max_err(_num_grad(loss_t, md.W),
                                md.grad_W), 1e-6)

    def test_collapsed_batch_scores_high(self):
        """Identical images in a batch must score ~num_kernels each."""
        rng = random.Random(1)
        md = MinibatchDiscrimination(4, num_kernels=2, kernel_dim=3,
                                     rng=rng, init_std=0.3)
        same = [0.5, -0.3, 0.8, 0.1] * 4  # 4 identical rows
        o = md.forward(same, 4)
        for v in o:
            self.assertAlmostEqual(v, 4.0, places=9)


class TestMinibatchStddev(unittest.TestCase):
    def test_backward_gradients(self):
        rng = random.Random(11)
        sd = MinibatchStddev()
        bsz = 3
        H = [rng.uniform(-1, 1) for _ in range(bsz * 4)]
        w = [rng.uniform(-1, 1) for _ in range(bsz)]
        col = sd.forward(H, bsz, 4)
        self.assertEqual(len(col), bsz)
        dH = sd.backward(list(w), bsz)

        def loss_h(fH):
            cc = sd.forward(fH, bsz, 4)
            return sum(a * b for a, b in zip(w, cc))
        self.assertLess(_max_err(_num_grad(loss_h, H), dH), 1e-6)

    def test_constant_batch_has_zero_spread(self):
        sd = MinibatchStddev()
        H = [0.7] * (4 * 4)
        col = sd.forward(H, 4, 4)
        self.assertTrue(all(abs(v) < 1e-12 for v in col))


class TestFeatureMatching(unittest.TestCase):
    def test_fm_gradient_through_discriminator(self):
        """dL/d(fake) for L = ||mean h(fake) - mean_real||^2, all modes."""
        rng = random.Random(3)
        for mode in ("none", "stddev", "md"):
            D = Discriminator2(image_dim=12, hidden_dim=5, seed=43,
                               md_mode=mode, md_kernels=2, md_dim=3)
            bsz = 3
            X = [rng.uniform(-1, 1) for _ in range(bsz * 12)]
            mean_real = [rng.uniform(-0.5, 0.5) for _ in range(5)]
            D.forward(X, bsz)
            mean_fake = D.hidden_mean()
            diff = [mf - mr for mf, mr in zip(mean_fake, mean_real)]
            extra_dh = [2.0 * d / bsz for d in diff] * bsz
            dX = D.backward_from_logits([0.0] * bsz, bsz, need_dx=True,
                                        accumulate=False,
                                        extra_dh=extra_dh)

            def loss_fx(fX):
                D.forward(fX, bsz)
                mf = D.hidden_mean()
                return sum((a - b) ** 2 for a, b in zip(mf, mean_real))
            self.assertLess(_max_err(_num_grad(loss_fx, X), dX), 1e-6,
                            f"FM gradient wrong for md_mode={mode}")


class TestTrainSmoke(unittest.TestCase):
    def test_each_mode_trains_and_stays_in_range(self):
        rng = random.Random(0)
        X = [[rng.uniform(-1, 1) for _ in range(784)] for _ in range(32)]
        for mode, fm in (("none", 0.0), ("stddev", 1.0),
                         ("md", 1.0), ("md+stddev", 1.0)):
            gan = GANv2(seed=42, md_mode=mode, fm_lambda=fm)
            gan.train(X, epochs=1, batch_size=8, verbose=False,
                      g_steps=2, d_steps=1, label_smoothing=0.1)
            self.assertTrue(all(math.isfinite(v)
                                for v in gan.d_losses + gan.g_losses),
                            f"non-finite loss for mode={mode}")
            img = gan.generate(gan.sample_noise(1)[0:100])
            self.assertEqual(len(img), 784)
            self.assertTrue(all(-1.0 <= v <= 1.0 for v in img),
                            f"generator left [-1, 1] for mode={mode}")

    def test_adam_step_moves_weights(self):
        gan = GANv2(seed=42, md_mode="stddev", fm_lambda=1.0)
        before = list(gan.generator.fc1.W)
        rng = random.Random(0)
        X = [[rng.uniform(-1, 1) for _ in range(784)] for _ in range(16)]
        gan.train(X, epochs=1, batch_size=8, verbose=False)
        self.assertNotEqual(before, gan.generator.fc1.W)


class TestSaveLoad(unittest.TestCase):
    def test_roundtrip_is_exact(self):
        for mode in ("none", "md", "stddev"):
            gan = GANv2(seed=42, md_mode=mode, fm_lambda=1.0)
            rng = random.Random(0)
            X = [[rng.uniform(-1, 1) for _ in range(784)]
                 for _ in range(16)]
            gan.train(X, epochs=1, batch_size=8, verbose=False)
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "w.json")
                gan.save_weights(path)
                back = GANv2.load_weights(path)
            self.assertEqual(back.md_mode, mode)
            z = [rng.gauss(0, 1) for _ in range(100)]
            self.assertEqual(gan.generate(z), back.generate(z))
            self.assertEqual(gan.discriminate([0.1] * 784),
                             back.discriminate([0.1] * 784))

    def test_md_none_file_loads_in_v1_reader(self):
        """The generator is unchanged, so a v2 md-none file is a valid
        v1 weights file (demo/gan.js likewise accepts it)."""
        gan = GANv2(seed=42, md_mode="none")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.json")
            gan.save_weights(path)
            v1 = GAN.load_weights(path)
        self.assertEqual(v1.num_parameters(), gan.num_parameters())

    def test_md_file_rejected_by_v1_reader(self):
        """With minibatch features on, D's fc2 is (1 x hidden+B) --
        a v1 reader must refuse it rather than mis-score."""
        gan = GANv2(seed=42, md_mode="md")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.json")
            gan.save_weights(path)
            with self.assertRaises(ValueError):
                GAN.load_weights(path)


class TestCheckpointResume(unittest.TestCase):
    def test_resume_is_bit_identical(self):
        """2 epochs with a checkpoint after epoch 1 == 2 uninterrupted
        epochs: same weights and same losses (covers Adam + rng + T)."""
        rng = random.Random(0)
        X = [[rng.randint(0, 255) for _ in range(784)] for _ in range(64)]
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "ckpt.json")
            # Interrupted run: epoch 1, checkpoint, resume epoch 2.
            gan = GANv2(seed=42, md_mode="md", fm_lambda=1.0,
                        lr_g=3e-4, lr_d=1e-4)
            gan.train(X, epochs=1, batch_size=16, verbose=False,
                      g_steps=2, d_steps=1, label_smoothing=0.1,
                      scaled=False)
            run_gan_v2.save_checkpoint(ckpt, gan, 1, 12.5)
            gan2, done, banked = run_gan_v2.load_checkpoint(ckpt)
            self.assertEqual((done, banked), (1, 12.5))
            gan2.train(X, epochs=1, batch_size=16, verbose=False,
                       g_steps=2, d_steps=1, label_smoothing=0.1,
                       scaled=False)
            # Uninterrupted run (fresh RNG stream, same seed).
            gan3 = GANv2(seed=42, md_mode="md", fm_lambda=1.0,
                         lr_g=3e-4, lr_d=1e-4)
            gan3.train(X, epochs=2, batch_size=16, verbose=False,
                       g_steps=2, d_steps=1, label_smoothing=0.1,
                       scaled=False)
        # The checkpoint restores weights, Adam moments AND rng state,
        # so the resumed second epoch replays exactly: same shuffle,
        # same noise, same updates.
        self.assertEqual(gan2.d_losses, gan3.d_losses)
        self.assertEqual(gan2.g_losses, gan3.g_losses)
        self.assertEqual(gan2.generator.fc1.W, gan3.generator.fc1.W)
        self.assertEqual(gan2.generator.fc2.W, gan3.generator.fc2.W)
        self.assertEqual(gan2.discriminator.fc1.W,
                         gan3.discriminator.fc1.W)
        self.assertEqual(gan2.discriminator.md.W,
                         gan3.discriminator.md.W)


class TestSaveGuard(unittest.TestCase):
    def test_driver_defaults_are_v2_files(self):
        import inspect
        src = inspect.getsource(run_gan_v2.main)
        for v1 in ("gan_final.json", "gan_results.json",
                   "gan_model.json", "gan_samples_final.txt"):
            self.assertNotIn(v1, src.split("PROTECTED")[0],
                             f"driver default still points at v1 file {v1}")

    def test_driver_refuses_protected_v1_paths(self):
        for bad in ("benchmarks/gan_final.json",
                    "benchmarks/gan_results.json",
                    "data/gan_model.json",
                    "data/gan_final_checkpoint.json",
                    "examples/gan_samples_final.txt"):
            with self.assertRaises(SystemExit, msg=bad):
                run_gan_v2._guard(os.path.join(ROOT, bad), "test")


NODE = shutil.which("node")


@unittest.skipIf(NODE is None, "node not installed")
class TestGeneratorJsCompatible(unittest.TestCase):
    def test_v2_md_none_weights_work_in_demo_gan_js(self):
        """The generator forward pass is unchanged, so demo/gan.js
        must reproduce a v2 md-none model exactly -- no JS port is
        needed for generation. (D scoring likewise matches, since
        md_mode=none leaves the discriminator unchanged.)"""
        gan = GANv2(seed=42, md_mode="none")
        rng = random.Random(0)
        X = [[rng.uniform(-1, 1) for _ in range(784)] for _ in range(16)]
        gan.train(X, epochs=1, batch_size=8, verbose=False)
        noise = [[rng.gauss(0.0, 1.0) for _ in range(100)]
                 for _ in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            w_path = os.path.join(tmp, "w.json")
            gan.save_weights(w_path)
            noise_path = os.path.join(tmp, "noise.json")
            with open(noise_path, "w") as f:
                json.dump({"noise": noise}, f)
            out = subprocess.run(
                [NODE, os.path.join(ROOT, "tools", "gan_demo_check.js"),
                 w_path, noise_path],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr)
            js = json.loads(out.stdout)
        self.assertEqual(js["params"], gan.num_parameters())
        for z in noise:
            img = gan.generate(z)
            py_pixels = [max(0, min(255, round((v + 1) / 2 * 255)))
                         for v in img]
            py_d = gan.discriminate(img)
            js_pixels = js["pixels"].pop(0)
            js_d = js["d_scores"].pop(0)
            self.assertEqual(js_pixels, py_pixels)
            self.assertAlmostEqual(js_d, py_d, places=9)


if __name__ == "__main__":
    unittest.main()
