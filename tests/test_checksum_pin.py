"""Pinned SHA-256 for dataset downloads (21 Dec 2026).

MNIST/Fashion hashes fresh official download se verify hue
(benchmarks/checksum_verify_2026-12-21.md). CIFAR/EMNIST pin
local maujood files se liye gaye hain (format jaanch pass);
fresh download par verify hona baaki hai -- ye test pin ka
code aur wiring jaanchta hai, fresh-download sach nahi.
No network: urlopen mocked.

Run: python3 tests/test_checksum_pin.py
(or: python3 tests/run_tests.py)
"""
import hashlib
import inspect
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
import nn  # noqa: E402

PATCHED = (hasattr(nn, "_download")
           and "sha256" in inspect.signature(nn._download).parameters
           and hasattr(nn, "MNIST_SHA256"))
PATCH_MISSING_MSG = ("checksum-pin patch markers missing from "
                     "src/nn.py; the patch landed, so this is a "
                     "regression -- failing, not skipping")

CIFAR_EXPECTED = ("6d958be074577803d12ecdefd02955f39262c83c16fe9348"
                  "329d7fe0b5c001ce")
EMNIST_EXPECTED = {
    "emnist-letters-train-images-idx3-ubyte.gz":
        "6288f418a917e007bf5fddb823a2dc7a5c6a35031401b93292a539cb12bd881f",
    "emnist-letters-train-labels-idx1-ubyte.gz":
        "9759af91ea6bccdf07a6040fd085861f2ec88e37f7c3f5760f6feb57106fbe5c",
    "emnist-letters-test-images-idx3-ubyte.gz":
        "50f0e93d75b99b463e9760b8345866f22587fa2c2fba472730a5ba09c693412d",
    "emnist-letters-test-labels-idx1-ubyte.gz":
        "924955c31fe7fd809b7303b5c0141282955f4b8390c74cdfd5d80435e0f4b4cb",
}
EXPECTED = {
    "MNIST": "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1",
    "train_images": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train_labels": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "test_images": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "test_labels": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


class FakeResponse:
    def __init__(self, body):
        self._buf = io.BytesIO(body)
        self.headers = {"Content-Length": str(len(body))}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        return self._buf.read(n)


class TestChecksumPin(unittest.TestCase):
    def setUp(self):
        self.assertTrue(PATCHED, PATCH_MISSING_MSG)
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = os.path.join(self.tmp.name, "f.bin")

    def tearDown(self):
        self.tmp.cleanup()

    def test_pinned_constants_exact(self):
        self.assertEqual(nn.MNIST_SHA256, EXPECTED["MNIST"])
        for key in ("train_images", "train_labels",
                    "test_images", "test_labels"):
            self.assertEqual(nn.FASHION_SHA256[key], EXPECTED[key], key)
        self.assertEqual(nn.CIFAR_SHA256, CIFAR_EXPECTED)

    def test_good_download_accepted(self):
        body = b"hello-dataset"
        digest = hashlib.sha256(body).hexdigest()
        with mock.patch.object(nn.urllib.request, "urlopen",
                               return_value=FakeResponse(body)):
            nn._download("https://x/f", self.dest, "T", sha256=digest)
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), body)

    def test_mismatch_download_rejected_clear_error(self):
        body = b"tampered"
        want = hashlib.sha256(b"original").hexdigest()
        with mock.patch.object(nn.urllib.request, "urlopen",
                               return_value=FakeResponse(body)):
            with self.assertRaises(RuntimeError) as cm:
                nn._download("https://x/f", self.dest, "T", sha256=want)
        msg = str(cm.exception)
        self.assertIn("sha256 checksum mismatch", msg)
        self.assertIn(want, msg)
        self.assertIn(hashlib.sha256(body).hexdigest(), msg)
        self.assertFalse(os.path.exists(self.dest))
        self.assertFalse(os.path.exists(self.dest + ".part"))

    def test_cache_mismatch_redownloads_cache_match_kept(self):
        body = b"good-bytes"
        digest = hashlib.sha256(body).hexdigest()
        with open(self.dest, "wb") as f:
            f.write(b"bad-cache")
        with mock.patch.object(nn.urllib.request, "urlopen",
                               return_value=FakeResponse(body)) as m:
            nn._download("https://x/f", self.dest, "T", sha256=digest)
            self.assertEqual(m.call_count, 1)
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), body)
        # Ab cache sahi hai: network bilkul nahi chhuna chahiye.
        with mock.patch.object(nn.urllib.request, "urlopen",
                               side_effect=AssertionError("network!")):
            nn._download("https://x/f", self.dest, "T", sha256=digest)

    def test_loaders_pass_pinned_hashes(self):
        calls = []

        def fake_download(url, dest, what, validate=None, sha256=None):
            calls.append((what, sha256))
            raise RuntimeError("stop-here")

        with mock.patch.object(nn, "_download", fake_download):
            with self.assertRaises(RuntimeError):
                nn.load_mnist(path=self.dest)
            self.assertEqual(calls[-1], ("MNIST", EXPECTED["MNIST"]))
            with self.assertRaises(RuntimeError):
                nn.load_fashion(data_dir=self.tmp.name)
            self.assertEqual(
                calls[-1][1], EXPECTED["train_images"])
            with self.assertRaises(RuntimeError):
                nn.load_cifar10(data_dir=self.tmp.name)
            self.assertEqual(calls[-1], ("CIFAR-10", CIFAR_EXPECTED))

    def test_emnist_pin_constants_and_verify(self):
        # run_emnist_letters benchmarks/ me hai; import ke liye uske
        # padosi modules (run_cnn aadi) bhi path par chahiye.
        bench = os.path.join(os.path.dirname(HERE), "benchmarks")
        tools = os.path.join(os.path.dirname(HERE), "tools")
        for d in (bench, tools):
            if d not in sys.path:
                sys.path.insert(0, d)
        import run_emnist_letters as em
        self.assertEqual(em.EMNIST_SHA256, EMNIST_EXPECTED)
        name = em.EMNIST_FILES[0]
        # Galat bytes -> saaf mismatch error.
        with open(self.dest, "wb") as f:
            f.write(b"not-the-real-emnist")
        with self.assertRaises(ValueError) as cm:
            em._verify_emnist_checksum(self.dest, name)
        self.assertIn("sha256 checksum mismatch", str(cm.exception))
        self.assertIn(EMNIST_EXPECTED[name], str(cm.exception))
        # Local asal file maujood ho to pin usi se milna chahiye
        # (fresh-download verify ka daava NAHI hai).
        real = os.path.join(em.EMNIST_DIR, name)
        if os.path.exists(real):
            self.assertEqual(
                em._verify_emnist_checksum(real, name),
                EMNIST_EXPECTED[name])


if __name__ == "__main__":
    unittest.main()
