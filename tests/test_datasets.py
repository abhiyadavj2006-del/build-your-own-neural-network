"""Tests for the Fashion-MNIST and CIFAR-10 dataset loaders.

    python3 tests/run_tests.py            # whole suite
    python3 -m unittest tests.test_datasets -v   # just this file

These tests work on a TINY slice of the real downloaded data -- the
first few records of each file -- so they stay fast. They never fake
data: if a dataset was not downloaded (download failed, or the files
are absent), the affected tests SKIP with a clear message saying so.

Data layout (created by benchmarks/run_fashion.py and
benchmarks/run_cifar10.py):
    data/fashion/train-images-idx3-ubyte.gz   etc. (4 IDX.gz files)
    data/cifar-10-batches-py/data_batch_1     etc. (pickled batches)
"""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))

from run_fashion import (_read_idx_gz, FASHION_DIR, FASHION_FILES,  # noqa: E402
                         downscale_14x14, CLASSES as FASHION_CLASSES)
from run_cifar10 import (_load_batch, CIFAR_DIR,  # noqa: E402
                         downscale_16x16_3d, flip_horizontal,
                         SmallCifarCNN, CLASSES as CIFAR_CLASSES)
from neuralnet import NeuralNetwork  # noqa: E402

FASHION_TRAIN_IMG = os.path.join(FASHION_DIR,
                                 FASHION_FILES["train_images"])
FASHION_TRAIN_LBL = os.path.join(FASHION_DIR,
                                 FASHION_FILES["train_labels"])
FASHION_TEST_IMG = os.path.join(FASHION_DIR,
                                FASHION_FILES["test_images"])
FASHION_TEST_LBL = os.path.join(FASHION_DIR,
                                FASHION_FILES["test_labels"])
CIFAR_BATCH_1 = os.path.join(CIFAR_DIR, "data_batch_1")
CIFAR_TEST_BATCH = os.path.join(CIFAR_DIR, "test_batch")
CIFAR_META = os.path.join(CIFAR_DIR, "batches.meta")

FASHION_MISSING = ("Fashion-MNIST files not downloaded "
                   "(run benchmarks/run_fashion.py first); skipping -- "
                   "no data faked")
CIFAR_MISSING = ("CIFAR-10 files not downloaded/extracted "
                 "(run benchmarks/run_cifar10.py first); skipping -- "
                 "no data faked")


def fashion_available():
    return all(os.path.exists(p) for p in
               (FASHION_TRAIN_IMG, FASHION_TRAIN_LBL,
                FASHION_TEST_IMG, FASHION_TEST_LBL))


def cifar_available():
    return all(os.path.exists(p) for p in
               (CIFAR_BATCH_1, CIFAR_TEST_BATCH, CIFAR_META))


class TestFashionMnistLoader(unittest.TestCase):
    """IDX.gz parsing + shapes/counts/labels on a tiny real slice."""

    def test_idx_headers(self):
        """All four files parse as IDX with the canonical shapes."""
        if not fashion_available():
            self.skipTest(FASHION_MISSING)
        shape, _ = _read_idx_gz(FASHION_TRAIN_IMG, 0x803)
        self.assertEqual(shape, (60000, 28, 28))
        shape, _ = _read_idx_gz(FASHION_TRAIN_LBL, 0x801)
        self.assertEqual(shape, (60000,))
        shape, _ = _read_idx_gz(FASHION_TEST_IMG, 0x803)
        self.assertEqual(shape, (10000, 28, 28))
        shape, _ = _read_idx_gz(FASHION_TEST_LBL, 0x801)
        self.assertEqual(shape, (10000,))

    def test_first_slice_shapes_and_ranges(self):
        """First 100 images: 784 bytes each, pixels 0..255; labels 0..9."""
        if not fashion_available():
            self.skipTest(FASHION_MISSING)
        _, x_body = _read_idx_gz(FASHION_TRAIN_IMG, 0x803)
        _, y_body = _read_idx_gz(FASHION_TRAIN_LBL, 0x801)
        self.assertEqual(len(x_body), 60000 * 784)
        self.assertEqual(len(y_body), 60000)
        for i in range(100):
            img = list(x_body[i * 784:(i + 1) * 784])
            self.assertEqual(len(img), 784)
            self.assertTrue(all(0 <= p <= 255 for p in img),
                            f"train image {i}: pixel out of 0..255")
            self.assertIn(y_body[i], range(10),
                          f"train label {i}: {y_body[i]} out of 0..9")

    def test_first_test_labels_in_range(self):
        if not fashion_available():
            self.skipTest(FASHION_MISSING)
        _, y_body = _read_idx_gz(FASHION_TEST_LBL, 0x801)
        self.assertEqual(len(y_body), 10000)
        self.assertTrue(all(y in range(10) for y in y_body[:1000]))

    def test_label_coverage(self):
        """First 1,000 train labels cover all 10 classes."""
        if not fashion_available():
            self.skipTest(FASHION_MISSING)
        _, y_body = _read_idx_gz(FASHION_TRAIN_LBL, 0x801)
        self.assertEqual(set(y_body[:1000]), set(range(10)))
        self.assertEqual(len(FASHION_CLASSES), 10)

    def test_downscale_14x14(self):
        """A real image downscales to 196 floats in [0, 1]."""
        if not fashion_available():
            self.skipTest(FASHION_MISSING)
        _, x_body = _read_idx_gz(FASHION_TRAIN_IMG, 0x803)
        img = list(x_body[:784])
        out = downscale_14x14(img)
        self.assertEqual(len(out), 196)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in out))
        # a non-blank garment image has some non-zero pixels
        self.assertGreater(sum(out), 0.0)

    def test_mlp_forward_on_real_image(self):
        """MLP 196->64->10 forward on a real image: 10 probs, sum ~ 1."""
        if not fashion_available():
            self.skipTest(FASHION_MISSING)
        _, x_body = _read_idx_gz(FASHION_TRAIN_IMG, 0x803)
        net = NeuralNetwork([196, 64, 10], hidden="relu",
                            output="softmax", loss="ce", seed=42)
        probs = net.predict_proba(downscale_14x14(list(x_body[:784])))
        self.assertEqual(len(probs), 10)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))


class TestCifar10Loader(unittest.TestCase):
    """Pickled-batch loading + shapes/counts/labels on a tiny real slice."""

    def test_meta_class_names(self):
        """batches.meta lists the 10 canonical CIFAR-10 class names."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        import pickle
        with open(CIFAR_META, "rb") as f:
            meta = pickle.load(f, encoding="bytes")
        names = [n.decode("utf-8") if isinstance(n, bytes) else str(n)
                 for n in meta[b"label_names"]]
        self.assertEqual(names, CIFAR_CLASSES)
        self.assertEqual(len(names), 10)

    def test_batch_shapes_and_ranges(self):
        """data_batch_1: 10,000 images of 3072 bytes, labels 0..9."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        data, labels = _load_batch(CIFAR_BATCH_1)
        self.assertEqual(len(data), 10000)
        self.assertEqual(len(labels), 10000)
        for i in range(50):
            self.assertEqual(len(data[i]), 3072)
            self.assertTrue(all(0 <= p <= 255 for p in data[i][:3072]),
                            f"batch image {i}: pixel out of 0..255")
            self.assertIn(labels[i], range(10))

    def test_test_batch_shape(self):
        """test_batch: 10,000 images, labels 0..9."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        data, labels = _load_batch(CIFAR_TEST_BATCH)
        self.assertEqual(len(data), 10000)
        self.assertEqual(len(labels), 10000)
        self.assertTrue(all(y in range(10) for y in labels[:1000]))

    def test_label_coverage(self):
        """First 1,000 train labels cover all 10 classes."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        _, labels = _load_batch(CIFAR_BATCH_1)
        self.assertEqual(set(labels[:1000]), set(range(10)))

    def test_downscale_16x16_3d(self):
        """A real image downscales to [3][16][16] floats in [0, 1]."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        data, _ = _load_batch(CIFAR_BATCH_1)
        out = downscale_16x16_3d(data[0])
        self.assertEqual(len(out), 3)
        self.assertTrue(all(len(ch) == 16 for ch in out))
        self.assertTrue(all(len(row) == 16 for ch in out for row in ch))
        flat = [v for ch in out for row in ch for v in row]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in flat))
        self.assertGreater(sum(flat), 0.0)

    def test_flip_horizontal(self):
        """Flip is shape-preserving and its own inverse."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        data, _ = _load_batch(CIFAR_BATCH_1)
        img = downscale_16x16_3d(data[0])
        flipped = flip_horizontal(img)
        self.assertEqual(len(flipped), 3)
        self.assertEqual(flip_horizontal(flipped), img)
        # first row of channel 0 is reversed, not identical
        self.assertEqual(flipped[0][0], list(reversed(img[0][0])))

    def test_cnn_forward_on_real_image(self):
        """SmallCifarCNN forward on a real image: 10 probs, sum ~ 1."""
        if not cifar_available():
            self.skipTest(CIFAR_MISSING)
        data, _ = _load_batch(CIFAR_BATCH_1)
        net = SmallCifarCNN(conv_filters=8, hidden=64, seed=42)
        probs = net.forward(downscale_16x16_3d(data[0]))
        self.assertEqual(len(probs), 10)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in probs))
        self.assertIn(net.predict(downscale_16x16_3d(data[0])),
                      range(10))


if __name__ == "__main__":
    unittest.main()
