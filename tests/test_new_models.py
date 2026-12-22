"""Tests for the new full-run models (Fashion-MNIST, CIFAR-10, GPT 300).

    python3 tests/run_tests.py            # whole suite
    python3 -m unittest tests.test_new_models -v   # just this file

Covers, on the REAL saved files (no faked data):
  * Fashion-MNIST MLP/CNN weight save/load round-trip: loading the
    saved weights into two fresh models gives identical predictions
    on real test images, and the files carry the expected
    architecture/seed/shapes.
  * benchmarks/fashion_results.json weights_file fields point at the
    actual weight files.
  * CIFAR-10 compact float32 loader equivalence: the values in the
    array('f') store built by benchmarks/run_cifar10_full.py match
    the reference downscale on real test images (float32 rounding
    only, max abs diff <= 1e-6).
  * GPT JS exporter format (tools/export_gpt_weights.py): the
    exported demo/gpt_weights.js carries GPT_WEIGHTS with
    num_parameters, GPT_CHARS, and the window wrapper the demo page
    needs, and the exported weights parse back to the source
    weights within the 5-decimal export rounding (max diff 5e-6).
    Also checks the checked-in live export's format.

Skip: demo/gpt_weights.js.bak30 is a local backup, not in the repo
(gitignored; moved outside the repo 21 Dec 2026) -- when it is absent
that one test skips (on a machine with the datasets present, this is
the suite's one expected skip). The Fashion-MNIST / CIFAR-10 tests
also skip when their gitignored data files are absent (fresh clone).
"""

import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tools"))

from neuralnet import Dense, NeuralNetwork  # noqa: E402
from run_fashion import load_fashion, downscale_14x14  # noqa: E402
from run_cnn import TinyCNN, downscale_14x14_3d  # noqa: E402
from run_cifar10 import _load_batch, downscale_16x16_3d, CIFAR_DIR  # noqa: E402
from run_cifar10_full import load_cifar10_compact, get_image  # noqa: E402
from gpt import CharTokenizer, GPT, load_corpus  # noqa: E402

FASHION_MLP_JSON = os.path.join(REPO_ROOT, "data", "fashion_mlp_model.json")
FASHION_CNN_JSON = os.path.join(REPO_ROOT, "data", "fashion_cnn_model.json")
CIFAR_MODEL_JSON = os.path.join(REPO_ROOT, "data", "cifar10_model.json")
FASHION_RESULTS_JSON = os.path.join(REPO_ROOT, "benchmarks",
                                    "fashion_results.json")
GPT_WEIGHTS_JS = os.path.join(REPO_ROOT, "demo", "gpt_weights.js")
GPT_WEIGHTS_BAK30 = os.path.join(REPO_ROOT, "demo", "gpt_weights.js.bak30")
CORPUS_PATH = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")

# load_fashion() / load_cifar10_compact() read gitignored dataset
# files and raise if absent (neither loader downloads), so their
# tests skip -- with these reasons -- in a fresh clone instead of
# erroring. Fetch Fashion via benchmarks/run_fashion.py
# download_fashion() (github.com/zalandoresearch/fashion-mnist) and
# CIFAR-10 via benchmarks/run_cifar10.py download_cifar()
# (~170 MB tar from cs.toronto.edu, extracted to data/).
FASHION_DATA_FILES = [
    os.path.join(REPO_ROOT, "data", "fashion", name) for name in (
        "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")]
FASHION_DATA_PRESENT = all(os.path.exists(p)
                           for p in FASHION_DATA_FILES)
FASHION_SKIP_REASON = (
    "Fashion-MNIST data files not present (data/fashion/*.gz, "
    "gitignored dataset; fetch via benchmarks/run_fashion.py "
    "download_fashion()) -- absent in a fresh clone")
CIFAR_DATA_FILES = [os.path.join(CIFAR_DIR, name) for name in (
    "batches.meta", "data_batch_1", "data_batch_2", "data_batch_3",
    "data_batch_4", "data_batch_5", "test_batch")]
CIFAR_DATA_PRESENT = all(os.path.exists(p) for p in CIFAR_DATA_FILES)
CIFAR_SKIP_REASON = (
    "CIFAR-10 batch files not present "
    "(data/cifar-10-batches-py/{batches.meta,data_batch_1..5,"
    "test_batch}, gitignored dataset; fetch via "
    "benchmarks/run_cifar10.py download_cifar()) -- absent in a "
    "fresh clone")


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _max_numeric_diff(a, b):
    """Max abs diff over numeric leaves (structures must match)."""
    if isinstance(a, dict):
        assert set(a) == set(b), set(a) ^ set(b)
        return max((_max_numeric_diff(a[k], b[k]) for k in a),
                   default=0.0)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((_max_numeric_diff(x, y) for x, y in zip(a, b)),
                   default=0.0)
    if isinstance(a, (int, float)):
        return abs(a - b)
    assert a == b
    return 0.0


def _build_mlp(model):
    net = NeuralNetwork(model["architecture"],
                        hidden=model["hidden_activation"],
                        output=model["output_activation"],
                        loss=model["loss"], seed=model["seed"])
    dense = [l for l in net.layers if isinstance(l, Dense)]
    assert len(dense) == len(model["layers"])
    for layer, w in zip(dense, model["layers"]):
        layer.W = [row[:] for row in w["W"]]
        layer.b = list(w["b"])
    return net


def _build_cnn(model):
    net = TinyCNN(conv_filters=model["conv_filters"],
                  hidden=model["hidden"], seed=model["seed"])
    layers = model["layers"]
    net.conv.W = layers["conv"]["W"]
    net.conv.b = list(layers["conv"]["b"])
    net.dense1.W = [row[:] for row in layers["dense1"]["W"]]
    net.dense1.b = list(layers["dense1"]["b"])
    net.dense2.W = [row[:] for row in layers["dense2"]["W"]]
    net.dense2.b = list(layers["dense2"]["b"])
    return net


def _extract_js_weights(path):
    """Parse a demo/gpt_weights.js export without executing it."""
    raw = open(path, encoding="utf-8").read()
    marker = "const GPT_WEIGHTS = "
    weights, _ = json.JSONDecoder().raw_decode(
        raw[raw.index(marker) + len(marker):])
    marker2 = "const GPT_CHARS = "
    chars, _ = json.JSONDecoder().raw_decode(
        raw[raw.index(marker2) + len(marker2):])
    return weights, chars, raw


class TestFashionWeightsRoundTrip(unittest.TestCase):
    """Saved Fashion weights load into fresh models, deterministically."""

    def test_mlp_file_shape_and_seed(self):
        model = _load_json(FASHION_MLP_JSON)
        self.assertEqual(model["architecture"], [196, 64, 10])
        self.assertEqual(model["seed"], 42)
        self.assertEqual(model["dataset"], "Fashion-MNIST")
        self.assertEqual(len(model["layers"]), 2)
        self.assertEqual(len(model["layers"][0]["W"]), 64)
        self.assertEqual(len(model["layers"][0]["W"][0]), 196)
        self.assertEqual(len(model["layers"][1]["W"]), 10)
        self.assertEqual(len(model["layers"][1]["W"][0]), 64)

    @unittest.skipUnless(FASHION_DATA_PRESENT, FASHION_SKIP_REASON)
    def test_mlp_load_twice_identical_predictions(self):
        model = _load_json(FASHION_MLP_JSON)
        _, _, x_test, y_test = load_fashion()
        sample = [downscale_14x14(im) for im in x_test[:20]]
        net1, net2 = _build_mlp(model), _build_mlp(model)
        preds1 = [net1.predict(x) for x in sample]
        preds2 = [net2.predict(x) for x in sample]
        self.assertEqual(preds1, preds2)
        self.assertTrue(all(p in range(10) for p in preds1))
        # The loaded weights must actually be the file's weights:
        # rebuilding from the same file twice is only a round-trip if
        # the first load already reproduces the file.
        dense1 = [l for l in net1.layers if isinstance(l, Dense)]
        self.assertEqual(dense1[0].W, model["layers"][0]["W"])
        self.assertEqual(dense1[0].b, model["layers"][0]["b"])
        self.assertEqual(dense1[1].W, model["layers"][1]["W"])
        self.assertEqual(dense1[1].b, model["layers"][1]["b"])

    def test_cnn_file_shape_and_seed(self):
        model = _load_json(FASHION_CNN_JSON)
        self.assertEqual(model["conv_filters"], 8)
        self.assertEqual(model["hidden"], 64)
        self.assertEqual(model["seed"], 42)
        self.assertEqual(model["dataset"], "Fashion-MNIST")
        self.assertEqual(len(model["layers"]["conv"]["W"]), 8)
        self.assertEqual(len(model["layers"]["dense1"]["W"]), 64)
        self.assertEqual(len(model["layers"]["dense1"]["W"][0]), 288)
        self.assertEqual(len(model["layers"]["dense2"]["W"]), 10)
        self.assertEqual(len(model["layers"]["dense2"]["W"][0]), 64)

    @unittest.skipUnless(FASHION_DATA_PRESENT, FASHION_SKIP_REASON)
    def test_cnn_load_twice_identical_predictions(self):
        model = _load_json(FASHION_CNN_JSON)
        _, _, x_test, _ = load_fashion()
        sample = [downscale_14x14_3d(im) for im in x_test[:5]]
        cnn1, cnn2 = _build_cnn(model), _build_cnn(model)
        preds1 = [cnn1.predict(x) for x in sample]
        preds2 = [cnn2.predict(x) for x in sample]
        self.assertEqual(preds1, preds2)
        self.assertTrue(all(p in range(10) for p in preds1))

    def test_results_weights_file_fields(self):
        results = _load_json(FASHION_RESULTS_JSON)
        self.assertEqual(results["mlp"]["weights_file"],
                         "data/fashion_mlp_model.json")
        self.assertEqual(results["cnn"]["weights_file"],
                         "data/fashion_cnn_model.json")
        self.assertTrue(os.path.exists(os.path.join(
            REPO_ROOT, results["mlp"]["weights_file"])))
        self.assertTrue(os.path.exists(os.path.join(
            REPO_ROOT, results["cnn"]["weights_file"])))


class TestCifarCompactLoader(unittest.TestCase):
    """Compact float32 store == reference downscale (float32 rounding)."""

    @unittest.skipUnless(CIFAR_DATA_PRESENT, CIFAR_SKIP_REASON)
    def test_compact_matches_reference_on_real_test_images(self):
        _, _, x_test_flat, y_test, _ = load_cifar10_compact()
        self.assertEqual(len(y_test), 10000)
        raw_test, raw_labels = _load_batch(
            os.path.join(CIFAR_DIR, "test_batch"))
        worst = 0.0
        for i in range(5):
            self.assertEqual(raw_labels[i], y_test[i])
            ref = downscale_16x16_3d(raw_test[i])
            got = get_image(x_test_flat, i)
            for c in range(3):
                for r in range(16):
                    for col in range(16):
                        worst = max(worst,
                                    abs(ref[c][r][col] - got[c][r][col]))
        self.assertLessEqual(worst, 1e-6,
                             f"compact loader deviates by {worst:.3e}")

    def test_cifar_model_file_shape(self):
        model = _load_json(CIFAR_MODEL_JSON)
        self.assertEqual(model["conv_filters"], 8)
        self.assertEqual(model["hidden"], 64)
        self.assertEqual(model["seed"], 42)
        self.assertEqual(len(model["layers"]["dense1"]["W"][0]), 392)


class TestGptJsExporter(unittest.TestCase):
    """Exported demo/gpt_weights.js format: weights, chars, wrapper."""

    def test_live_export_format(self):
        weights, chars, raw = _extract_js_weights(GPT_WEIGHTS_JS)
        self.assertEqual(weights["num_parameters"], 107453)
        self.assertEqual(weights["config"]["vocab_size"], 61)
        text = load_corpus(CORPUS_PATH)
        self.assertEqual(chars, CharTokenizer.from_text(text).chars)
        self.assertEqual(len(chars), 61)
        self.assertIn("window.GPT_WEIGHTS = GPT_WEIGHTS", raw)
        self.assertIn("window.GPT_CHARS = GPT_CHARS", raw)
        self.assertIn("const GPT_WEIGHTS = ", raw)
        self.assertIn("const GPT_CHARS = ", raw)

    def test_live_export_weights_match_saved_300_step_model(self):
        weights, _, _ = _extract_js_weights(GPT_WEIGHTS_JS)
        saved = _load_json(os.path.join(REPO_ROOT, "data",
                                        "gpt_model_300.json"))
        n_params = weights.pop("num_parameters")
        self.assertEqual(n_params, 107453)
        # 5-decimal export rounding: max per-weight diff 5e-6.
        self.assertLessEqual(_max_numeric_diff(weights, saved), 5e-6)

    @unittest.skipUnless(
        os.path.exists(GPT_WEIGHTS_BAK30),
        "demo/gpt_weights.js.bak30 is a local backup, not in the "
        "repo (gitignored; moved outside the repo 21 Dec 2026) -- "
        "absent in a fresh clone")
    def test_bak30_export_format_and_old_weights(self):
        weights, chars, raw = _extract_js_weights(GPT_WEIGHTS_BAK30)
        self.assertEqual(weights["num_parameters"], 107453)
        self.assertIn("window.GPT_WEIGHTS = GPT_WEIGHTS", raw)
        text = load_corpus(CORPUS_PATH)
        self.assertEqual(chars, CharTokenizer.from_text(text).chars)
        saved = _load_json(os.path.join(REPO_ROOT, "data", "gpt_model.json"))
        weights.pop("num_parameters")
        # The .bak30 export rounded floats to 6 decimals.
        self.assertEqual(set(weights), set(saved))
        worst = 0.0

        def _walk(a, b):
            nonlocal worst
            if isinstance(a, list):
                for x, y in zip(a, b):
                    _walk(x, y)
            elif isinstance(a, dict):
                for k in a:
                    _walk(a[k], b[k])
            elif isinstance(a, (int, float)):
                worst = max(worst, abs(float(a) - float(b)))

        _walk(weights, saved)
        self.assertLessEqual(worst, 5e-7,
                             f".bak30 deviates by {worst:.3e}")

    def test_exporter_writes_expected_format(self):
        import tempfile
        import export_gpt_weights
        text = load_corpus(CORPUS_PATH)
        tok = CharTokenizer.from_text(text)
        model = GPT(tok.vocab_size, n_layer=1, n_embd=16, n_head=2,
                    block_size=16, d_ff=64, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "model.json")
            dst = os.path.join(tmp, "gpt_weights.js")
            model.save(src)
            old_argv = sys.argv
            try:
                # Reference file: the live export, whose GPT_CHARS must
                # match this model's (same corpus) chars.
                sys.argv = ["export_gpt_weights.py", src, dst,
                            GPT_WEIGHTS_JS]
                export_gpt_weights.main()
            finally:
                sys.argv = old_argv
            weights, chars, raw = _extract_js_weights(dst)
            self.assertEqual(chars, tok.chars)
            self.assertIn("window.GPT_WEIGHTS = GPT_WEIGHTS", raw)
            self.assertIn("window.GPT_CHARS = GPT_CHARS", raw)
            n_params = weights.pop("num_parameters")
            self.assertEqual(n_params, model.num_parameters())
            saved = _load_json(src)
            self.assertLessEqual(
                _max_numeric_diff(weights, saved), 5e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
