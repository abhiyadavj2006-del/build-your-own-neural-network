"""Regression tests: interrupted/corrupt dataset downloads self-heal.

    python3 -m unittest tests.test_download_recovery -v

Bug (beginner audit, 21 Dec 2026): if the first MNIST download was
interrupted (Ctrl-C / dropped connection / full disk), a truncated
data/mnist.npz stayed behind; _download skipped any existing file,
so every later run crashed with a cryptic
``zipfile.BadZipFile: File is not a zip file`` and never recovered.

Fix (src/nn.py): download to ``dest + ".part"``, validate, then
os.replace into place; validate the cached file and re-download it
when corrupt; clear Hinglish+English error when a download fails.

No network here: urllib.request.urlopen is mocked with tiny
in-memory MNIST/Fashion/CIFAR-shaped payloads built in this file.

NOTE: the src/nn.py patch has landed (see
benchmarks/download_fix_2026-12-21.md), so there is no skip guard
any more: if the patch markers regress, setUp FAILS loudly
(round 121) instead of skipping -- a regression must never hide
as a skip in a green suite.
"""

import gzip
import inspect
import io
import os
import pickle
import struct
import sys
import tarfile
import tempfile
import unittest
import zipfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import nn  # noqa: E402

PATCHED = (hasattr(nn, "_is_valid_mnist_npz")
           and hasattr(nn, "_download")
           and "validate" in inspect.signature(nn._download).parameters)
PATCH_MISSING_MSG = ("download-recovery patch markers missing from "
                     "src/nn.py (see "
                     "benchmarks/download_fix_2026-12-21.md); the "
                     "patch landed, so this is a regression -- "
                     "failing, not skipping")


# ---------------------------------------------------------------------------
# Tiny payload builders (real formats, tiny sizes, no network)
# ---------------------------------------------------------------------------

def _npy_bytes(shape, body):
    header = ("{'descr': '|u1', 'fortran_order': False, "
              f"'shape': {shape!r}, }}")
    # .npy v1.0: magic + version + <H header len; total prefix+header
    # padded to a multiple of 64, header ends with newline.
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    return (b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header))
            + header.encode("latin1") + body)


def tiny_mnist_npz():
    """2 train + 1 test image, labels [3, 7] / [5]."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x_train.npy",
                    _npy_bytes((2, 28, 28), bytes([10]) * 784
                               + bytes([20]) * 784))
        zf.writestr("y_train.npy", _npy_bytes((2,), bytes([3, 7])))
        zf.writestr("x_test.npy", _npy_bytes((1, 28, 28),
                                             bytes([30]) * 784))
        zf.writestr("y_test.npy", _npy_bytes((1,), bytes([5])))
    return buf.getvalue()


def tiny_idx_gz(magic, shape, body):
    raw = struct.pack(">I", magic)
    raw += struct.pack(">" + "I" * len(shape), *shape) + body
    return gzip.compress(raw)


def tiny_cifar_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        names = (["batches.meta", "test_batch"]
                 + [f"data_batch_{i}" for i in range(1, 6)])
        for name in names:
            info = tarfile.TarInfo(f"cifar-10-batches-py/{name}")
            info.size = 0
            tf.addfile(info, io.BytesIO(b""))
    return buf.getvalue()


class FakeResponse:
    """urlopen() stand-in: context manager with read(n) + headers."""

    def __init__(self, body=b"", fail_after=None, exc=None,
                 content_length=None):
        self._buf = io.BytesIO(body)
        self._fail_after = fail_after
        self._exc = exc
        self._sent = 0
        length = len(body) if content_length is None else content_length
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        if (self._exc is not None and self._fail_after is not None
                and self._sent >= self._fail_after):
            raise self._exc
        chunk = self._buf.read(n)
        self._sent += len(chunk)
        return chunk


def mock_urlopen(response):
    """Patch urlopen to return ``response``; returns the mock."""
    fake = mock.Mock(return_value=response)
    patcher = mock.patch.object(nn.urllib.request, "urlopen", fake)
    patcher.start()
    return fake, patcher


class TestMnistRecovery(unittest.TestCase):
    def setUp(self):
        self.assertTrue(PATCHED, PATCH_MISSING_MSG)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "mnist.npz")
        # Tiny payload asli pinned SHA-256 se match nahi karega;
        # yahan pin band (pin ki testing test_checksum_pin.py me).
        # Unconditional (round 121): MNIST_SHA256 is shipped, so if
        # it ever disappears patch.object errors loudly here instead
        # of the pin silently going untested.
        patcher = mock.patch.object(nn, "MNIST_SHA256", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_corrupt_existing_file_is_redownloaded(self):
        good = tiny_mnist_npz()
        with open(self.path, "wb") as f:
            f.write(good[:len(good) // 3])  # interrupted download
        fake, patcher = mock_urlopen(FakeResponse(good))
        self.addCleanup(patcher.stop)
        x_tr, y_tr, x_te, y_te = nn.load_mnist(path=self.path)
        self.assertEqual(fake.call_count, 1)
        self.assertEqual(y_tr, [3, 7])
        self.assertEqual(y_te, [5])
        self.assertEqual(x_tr[0][0], 10)
        self.assertEqual(x_te[0][0], 30)
        self.assertFalse(os.path.exists(self.path + ".part"))

    def test_valid_existing_file_skips_download(self):
        with open(self.path, "wb") as f:
            f.write(tiny_mnist_npz())
        fake = mock.Mock(side_effect=AssertionError("network used!"))
        with mock.patch.object(nn.urllib.request, "urlopen", fake):
            _, y_tr, _, _ = nn.load_mnist(path=self.path)
        self.assertEqual(y_tr, [3, 7])
        self.assertEqual(fake.call_count, 0)

    def test_corrupt_file_download_false_clear_error(self):
        with open(self.path, "wb") as f:
            f.write(b"half a zip, honest")
        with self.assertRaises(ValueError) as cm:
            nn.load_mnist(path=self.path, download=False)
        msg = str(cm.exception)
        self.assertIn("kharab", msg)
        self.assertIn("download=True", msg)
        # file untouched (no silent delete)
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), b"half a zip, honest")

    def test_missing_file_download_false_still_fnf(self):
        with self.assertRaises(FileNotFoundError):
            nn.load_mnist(path=self.path, download=False)

    def test_interrupted_download_leaves_nothing_behind(self):
        resp = FakeResponse(tiny_mnist_npz(), fail_after=10,
                            exc=ConnectionResetError("dropped"))
        _, patcher = mock_urlopen(resp)
        self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError) as cm:
            nn.load_mnist(path=self.path)
        self.assertIn("download nahi ho paya", str(cm.exception))
        self.assertIn("dobara chalao", str(cm.exception))
        self.assertFalse(os.path.exists(self.path))
        self.assertFalse(os.path.exists(self.path + ".part"))

    def test_ctrl_c_cleans_part_and_reraises(self):
        resp = FakeResponse(tiny_mnist_npz(), fail_after=10,
                            exc=KeyboardInterrupt())
        _, patcher = mock_urlopen(resp)
        self.addCleanup(patcher.stop)
        with self.assertRaises(KeyboardInterrupt):
            nn.load_mnist(path=self.path)
        self.assertFalse(os.path.exists(self.path))
        self.assertFalse(os.path.exists(self.path + ".part"))

    def test_truncated_transfer_rejected(self):
        good = tiny_mnist_npz()
        resp = FakeResponse(good, content_length=len(good) + 100)
        _, patcher = mock_urlopen(resp)
        self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError) as cm:
            nn.load_mnist(path=self.path)
        self.assertIn("incomplete transfer", str(cm.exception))
        self.assertFalse(os.path.exists(self.path))
        self.assertFalse(os.path.exists(self.path + ".part"))

    def test_corrupt_download_does_not_replace_old_file(self):
        with open(self.path, "wb") as f:
            f.write(b"old corrupt cache")
        _, patcher = mock_urlopen(FakeResponse(b"not a zip" * 50))
        self.addCleanup(patcher.stop)
        with self.assertRaises(RuntimeError):
            nn.load_mnist(path=self.path)
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), b"old corrupt cache")
        self.assertFalse(os.path.exists(self.path + ".part"))

    def test_stale_part_file_is_cleaned_on_success(self):
        with open(self.path + ".part", "wb") as f:
            f.write(b"leftover from a hard kill")
        _, patcher = mock_urlopen(FakeResponse(tiny_mnist_npz()))
        self.addCleanup(patcher.stop)
        _, y_tr, _, _ = nn.load_mnist(path=self.path)
        self.assertEqual(y_tr, [3, 7])
        self.assertFalse(os.path.exists(self.path + ".part"))


class TestFashionAndCifarValidators(unittest.TestCase):
    def setUp(self):
        self.assertTrue(PATCHED, PATCH_MISSING_MSG)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, data):
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def test_idx_gz_validator(self):
        good = tiny_idx_gz(0x803, (2, 28, 28), bytes(2 * 784))
        path = self._write("train-images-idx3-ubyte.gz", good)
        self.assertTrue(nn._is_valid_idx_gz(path, 0x803))
        self.assertFalse(nn._is_valid_idx_gz(path, 0x801))  # wrong magic
        trunc = self._write("trunc.gz", good[:len(good) // 2])
        self.assertFalse(nn._is_valid_idx_gz(trunc, 0x803))

    def test_download_replaces_corrupt_gz(self):
        good = tiny_idx_gz(0x801, (3,), bytes([1, 2, 3]))
        dest = self._write("train-labels-idx1-ubyte.gz", b"garbage")
        _, patcher = mock_urlopen(FakeResponse(good))
        self.addCleanup(patcher.stop)
        nn._download("https://example.invalid/x.gz", dest, "Fashion",
                     validate=lambda p: nn._is_valid_idx_gz(p, 0x801))
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), good)
        self.assertFalse(os.path.exists(dest + ".part"))

    def test_fashion_corrupt_download_false_clear_error(self):
        self._write("train-images-idx3-ubyte.gz", b"garbage")
        with self.assertRaises(ValueError) as cm:
            nn.load_fashion(data_dir=self.tmp.name, download=False)
        self.assertIn("kharab", str(cm.exception))

    def test_cifar_tar_validator(self):
        good = tiny_cifar_tar()
        path = self._write("cifar-10-python.tar.gz", good)
        self.assertTrue(nn._is_valid_cifar_tar(path))
        trunc = self._write("trunc.tar.gz", good[:len(good) // 2])
        self.assertFalse(nn._is_valid_cifar_tar(trunc))
        # valid gzip+tar but wrong members -> not CIFAR
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo("something-else.txt")
            info.size = 0
            tf.addfile(info, io.BytesIO(b""))
        wrong = self._write("wrong.tar.gz", buf.getvalue())
        self.assertFalse(nn._is_valid_cifar_tar(wrong))

    def test_cifar_corrupt_batch_clear_error(self):
        meta = {b"label_names": [c.encode() for c in nn.CIFAR10_CLASSES]}
        self._write("batches.meta", pickle.dumps(meta))
        for name in (["test_batch"]
                     + [f"data_batch_{i}" for i in range(1, 6)]):
            self._write(name, b"not a pickle at all")
        with self.assertRaises(RuntimeError) as cm:
            nn.load_cifar10(data_dir=self.tmp.name, download=False)
        self.assertIn("kharab", str(cm.exception))
        self.assertIn("delete karke dobara chalao", str(cm.exception))

    def test_cifar_missing_batch_download_false_fnf(self):
        self._write("test_batch", b"x")  # only one of seven present
        with self.assertRaises(FileNotFoundError):
            nn.load_cifar10(data_dir=self.tmp.name, download=False)


if __name__ == "__main__":
    unittest.main()
