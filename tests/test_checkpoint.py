"""Unit tests for checkpoint.py: JSON save/load roundtrips and corruption
handling.

Run:  python3 -m unittest discover -s tests -v
   or python3 tests/test_checkpoint.py
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from neuralnet import Dense, NeuralNetwork  # noqa: E402
from checkpoint import save_model, load_model, CHECKPOINT_FORMAT  # noqa: E402

try:
    # src/layers.py is written by a parallel workstream; these tests
    # only run when it is present.
    from layers import (  # noqa: E402
        BatchNorm, Conv2D, Dropout, MaxPool2D, ResidualBlock)
    HAS_LAYERS = True
except ImportError:
    HAS_LAYERS = False

try:
    # Same for src/sequence.py.
    from sequence import (  # noqa: E402
        LayerNorm, LSTMCell, MultiHeadAttention, RNNCell,
        TransformerEncoderBlock)
    HAS_SEQUENCE = True
except ImportError:
    HAS_SEQUENCE = False

XOR_X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]


def _manual_net(layers):
    """A bare network object holding an arbitrary layer stack.

    Used for layer stacks the NeuralNetwork constructor cannot build
    (e.g. Conv2D / ResidualBlock); save/load only need ``.layers``.
    """
    net = NeuralNetwork.__new__(NeuralNetwork)
    net.layers = list(layers)
    return net


def max_output_diff(net_a, net_b, inputs):
    """Largest absolute output difference between two nets on inputs."""
    worst = 0.0
    for x in inputs:
        for a, b in zip(net_a.forward(x), net_b.forward(x)):
            worst = max(worst, abs(a - b))
    return worst


class TestRoundtrip(unittest.TestCase):
    def test_dense_network_roundtrip_is_exact(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "xor.json")
            save_model(net, path)
            loaded = load_model(path)
        # JSON round-trips Python floats exactly: outputs must match
        # to < 1e-9 (in practice they are bit-identical, diff == 0.0).
        diff = max_output_diff(net, loaded, XOR_X)
        self.assertLess(diff, 1e-9, f"roundtrip output diff: {diff}")
        self.assertEqual(loaded.layer_sizes, [2, 4, 1])
        self.assertEqual(loaded.loss, "bce")

    def test_multiclass_softmax_network_roundtrip(self):
        net = NeuralNetwork([4, 10, 3], hidden="relu", output="softmax",
                            loss="ce", seed=3)
        inputs = [[5.1, 3.5, 1.4, 0.2], [6.0, 2.2, 4.0, 1.0],
                  [7.7, 3.0, 6.1, 2.3]]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "iris.json")
            save_model(net, path)
            loaded = load_model(path)
        diff = max_output_diff(net, loaded, inputs)
        self.assertLess(diff, 1e-9, f"roundtrip output diff: {diff}")
        self.assertEqual(loaded.layer_sizes, [4, 10, 3])
        self.assertEqual(loaded.loss, "ce")
        self.assertEqual([loaded.predict(x) for x in inputs],
                         [net.predict(x) for x in inputs])

    def test_weights_are_preserved_exactly(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "w.json")
            save_model(net, path)
            loaded = load_model(path)
        for orig, new in zip(net.layers, loaded.layers):
            if isinstance(orig, Dense):
                self.assertEqual(new.W, orig.W)
                self.assertEqual(new.b, orig.b)

    def test_loaded_model_can_keep_training(self):
        # A checkpointed model is a real network, not a frozen copy:
        # one more SGD step must change its weights.
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train.json")
            save_model(net, path)
            loaded = load_model(path)
        before = [row[:] for row in loaded.layers[0].W]
        loaded.zero_grad()
        out = loaded.forward(XOR_X[1])
        loaded.backward(loaded.loss_grad(out, [1.0]))
        loaded.step(0.1)
        self.assertNotEqual(loaded.layers[0].W, before)

    def test_original_is_untouched_by_save_and_load(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        before = [net.forward(x) for x in XOR_X]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "orig.json")
            save_model(net, path)
            load_model(path)
        after = [net.forward(x) for x in XOR_X]
        self.assertEqual(before, after)


class TestJsonFormat(unittest.TestCase):
    def test_file_is_valid_json_and_human_readable(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "readable.json")
            save_model(net, path)
            with open(path) as f:
                text = f.read()
        data = json.loads(text)  # must parse as valid JSON
        self.assertEqual(data["format"], CHECKPOINT_FORMAT)
        self.assertEqual(data["architecture"]["layer_sizes"], [2, 4, 1])
        self.assertEqual(data["architecture"]["hidden"], "tanh")
        self.assertEqual(data["architecture"]["output"], "sigmoid")
        self.assertEqual(data["architecture"]["loss"], "bce")
        types = [layer["type"] for layer in data["layers"]]
        self.assertEqual(types, ["Dense", "Activation", "Dense",
                                 "Activation"])
        # Human-readable: indented, with recognisable keys in plain text.
        self.assertIn("\n  ", text)            # indentation present
        self.assertIn('"Dense"', text)
        self.assertIn('"Activation"', text)
        self.assertIn('"layer_sizes"', text)

    def test_save_returns_the_path(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ret.json")
            self.assertEqual(save_model(net, path), path)
            self.assertTrue(os.path.exists(path))


class TestCorruption(unittest.TestCase):
    def _write(self, tmp, name, text):
        path = os.path.join(tmp, name)
        with open(path, "w") as f:
            f.write(text)
        return path

    def _good_json_text(self, net):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "good.json")
            save_model(net, path)
            with open(path) as f:
                return f.read()

    def test_truncated_file_raises(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        text = self._good_json_text(net)
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "cut.json", text[: len(text) // 2])
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("not valid JSON", str(ctx.exception))

    def test_garbage_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "junk.json", "this is not json at all")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_empty_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "empty.json", "")
            with self.assertRaises(ValueError):
                load_model(path)

    def test_missing_file_raises_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_model(os.path.join(tmp, "nope.json"))

    def test_wrong_format_field_raises(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        data = json.loads(self._good_json_text(net))
        data["format"] = "something-else-v9"
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "fmt.json", json.dumps(data))
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("format", str(ctx.exception))

    def test_missing_layers_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(
                tmp, "nolayers.json",
                json.dumps({"format": CHECKPOINT_FORMAT}))
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("layers", str(ctx.exception))

    def test_weight_shape_mismatch_raises(self):
        # Tamper: declare out_size 4 but store only 2 rows of weights.
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        data = json.loads(self._good_json_text(net))
        data["layers"][0]["W"] = data["layers"][0]["W"][:2]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "shape.json", json.dumps(data))
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("4x2", str(ctx.exception))

    def test_bias_length_mismatch_raises(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        data = json.loads(self._good_json_text(net))
        data["layers"][0]["b"] = data["layers"][0]["b"][:1]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "bias.json", json.dumps(data))
            with self.assertRaises(ValueError):
                load_model(path)

    def test_layer_sizes_do_not_chain_raises(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        data = json.loads(self._good_json_text(net))
        # Second Dense: declare in_size 3 (previous layer outputs 4)
        # and shrink its weight matrix to match, so only the chaining
        # check can catch it.
        data["layers"][2]["in_size"] = 3
        data["layers"][2]["W"] = [[0.01, 0.02, 0.03]]
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "chain.json", json.dumps(data))
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("chain", str(ctx.exception))

    def test_unknown_activation_raises(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        data = json.loads(self._good_json_text(net))
        data["layers"][1]["name"] = "swish"
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "act.json", json.dumps(data))
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("swish", str(ctx.exception))

    def test_unknown_layer_type_raises(self):
        net = NeuralNetwork([2, 4, 1], hidden="tanh", output="sigmoid",
                            loss="bce", seed=7)
        data = json.loads(self._good_json_text(net))
        data["layers"][0]["type"] = "TransformerBlock"
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, "layer.json", json.dumps(data))
            with self.assertRaises(ValueError) as ctx:
                load_model(path)
        self.assertIn("TransformerBlock", str(ctx.exception))


@unittest.skipUnless(HAS_LAYERS, "src/layers.py not present")
class TestAdvancedLayersRoundtrip(unittest.TestCase):
    """Checkpoints must also roundtrip the layers.py stack."""

    def _roundtrip(self, net):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "adv.json")
            save_model(net, path)
            return load_model(path)

    def test_conv2d_and_maxpool_roundtrip_is_exact(self):
        conv = Conv2D(2, 2, 3, padding="same", seed=1)
        net = _manual_net([conv, MaxPool2D(2)])
        x = [[[0.1 * i + 0.01 * j for j in range(4)] for i in range(4)],
             [[-0.2 * i + 0.03 * j for j in range(4)] for i in range(4)]]
        loaded = self._roundtrip(net)
        self.assertEqual([type(l).__name__ for l in loaded.layers],
                         ["Conv2D", "MaxPool2D"])
        self.assertEqual(loaded.layers[0].W, conv.W)
        self.assertEqual(loaded.layers[0].b, conv.b)

        def flat(t):
            if isinstance(t, list):
                return [v for row in t for v in flat(row)]
            return [t]
        diff = max(abs(a - b) for a, b in
                   zip(flat(net.forward(x)), flat(loaded.forward(x))))
        self.assertLess(diff, 1e-9, f"Conv2D roundtrip diff: {diff}")

    def test_batchnorm_roundtrip_preserves_params_and_mode(self):
        bn = BatchNorm(3)
        bn.training = False  # eval mode: deterministic, uses running stats
        bn.gamma = [2.0, 0.5, 1.0]
        bn.beta = [0.1, -0.2, 0.3]
        bn.running_mean = [0.5, -0.5, 0.0]
        bn.running_var = [1.5, 0.25, 2.0]
        net = _manual_net([bn])
        batch = [[1.0, 2.0, 3.0], [0.5, -1.0, 2.5]]
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        self.assertEqual(layer.gamma, bn.gamma)
        self.assertEqual(layer.beta, bn.beta)
        self.assertEqual(layer.running_mean, bn.running_mean)
        self.assertEqual(layer.running_var, bn.running_var)
        self.assertFalse(layer.training)
        diff = max(abs(a - b)
                   for ra, rb in zip(bn.forward(batch),
                                     layer.forward(batch))
                   for a, b in zip(ra, rb))
        self.assertLess(diff, 1e-9, f"BatchNorm roundtrip diff: {diff}")

    def test_dropout_roundtrip(self):
        drop = Dropout(0.3)
        drop.training = False  # eval mode: identity, deterministic
        net = _manual_net([drop])
        loaded = self._roundtrip(net)
        self.assertEqual(loaded.layers[0].p, 0.3)
        self.assertFalse(loaded.layers[0].training)
        self.assertEqual(loaded.forward([1.0, -2.0, 0.5]),
                         net.forward([1.0, -2.0, 0.5]))

    def test_residual_block_roundtrip_is_exact(self):
        block = ResidualBlock(4, hidden=3, seed=5)
        net = _manual_net([block])
        x = [0.1, -0.2, 0.3, 0.4]
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        self.assertEqual(layer.dense1.W, block.dense1.W)
        self.assertEqual(layer.dense2.W, block.dense2.W)
        self.assertEqual(layer.dense1.b, block.dense1.b)
        diff = max(abs(a - b) for a, b in
                   zip(net.forward(x), loaded.forward(x)))
        self.assertLess(diff, 1e-9, f"ResidualBlock roundtrip diff: {diff}")

    def test_tampered_conv2d_kernel_raises(self):
        conv = Conv2D(2, 2, 3, padding="same", seed=1)
        net = _manual_net([conv])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "conv.json")
            save_model(net, path)
            with open(path) as f:
                data = json.load(f)
        # Drop one kernel row: shape no longer matches 2x2x3x3.
        data["layers"][0]["W"][0] = data["layers"][0]["W"][0][:1]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "convbad.json")
            with open(path, "w") as f:
                json.dump(data, f)
            with self.assertRaises(ValueError):
                load_model(path)


def _flat(nested):
    if isinstance(nested, list):
        return [v for item in nested for v in _flat(item)]
    return [nested]


@unittest.skipUnless(HAS_SEQUENCE, "src/sequence.py not present")
class TestSequenceLayersRoundtrip(unittest.TestCase):
    """Checkpoints must also roundtrip the sequence.py stack."""

    def _roundtrip(self, net):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "seq.json")
            save_model(net, path)
            return load_model(path)

    def test_rnn_cell_roundtrip_is_exact(self):
        cell = RNNCell(3, 4, seed=2)
        net = _manual_net([cell])
        xs = [[0.1, -0.2, 0.3], [0.4, 0.0, -0.1], [-0.3, 0.2, 0.5]]
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        self.assertEqual(layer.Wxh, cell.Wxh)
        self.assertEqual(layer.Whh, cell.Whh)
        self.assertEqual(layer.b, cell.b)
        diff = max(abs(a - b) for a, b in
                   zip(_flat(cell.forward(xs)), _flat(layer.forward(xs))))
        self.assertLess(diff, 1e-9, f"RNNCell roundtrip diff: {diff}")

    def test_lstm_cell_roundtrip_is_exact(self):
        cell = LSTMCell(3, 4, seed=2)
        net = _manual_net([cell])
        xs = [[0.1, -0.2, 0.3], [0.4, 0.0, -0.1]]
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        self.assertEqual(layer.Wx, cell.Wx)
        self.assertEqual(layer.Wh, cell.Wh)
        self.assertEqual(layer.b, cell.b)
        diff = max(abs(a - b) for a, b in
                   zip(_flat(cell.forward(xs)), _flat(layer.forward(xs))))
        self.assertLess(diff, 1e-9, f"LSTMCell roundtrip diff: {diff}")

    def test_layernorm_roundtrip(self):
        ln = LayerNorm(4)
        ln.gamma = [1.5, 0.5, 2.0, 1.0]
        ln.beta = [0.1, -0.1, 0.0, 0.2]
        net = _manual_net([ln])
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        self.assertEqual(layer.gamma, ln.gamma)
        self.assertEqual(layer.beta, ln.beta)
        x = [1.0, 2.0, -1.0, 0.5]
        diff = max(abs(a - b) for a, b in
                   zip(ln.forward(x), layer.forward(x)))
        self.assertLess(diff, 1e-9, f"LayerNorm roundtrip diff: {diff}")

    def test_multihead_attention_roundtrip_is_exact(self):
        attn = MultiHeadAttention(4, 2, seed=3)
        net = _manual_net([attn])
        X = [[0.1, 0.2, -0.1, 0.3], [0.4, -0.2, 0.0, 0.1],
             [-0.3, 0.1, 0.2, -0.4]]
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        for attr in ("Wq", "Wk", "Wv", "Wo"):
            self.assertEqual(getattr(layer, attr), getattr(attn, attr))
        diff = max(abs(a - b) for a, b in
                   zip(_flat(attn.forward(X)), _flat(layer.forward(X))))
        self.assertLess(diff, 1e-9, f"Attention roundtrip diff: {diff}")

    def test_transformer_block_roundtrip_is_exact(self):
        block = TransformerEncoderBlock(4, 2, 8, seed=3)
        net = _manual_net([block])
        X = [[0.1, 0.2, -0.1, 0.3], [0.4, -0.2, 0.0, 0.1]]
        loaded = self._roundtrip(net)
        layer = loaded.layers[0]
        self.assertEqual(layer.W1, block.W1)
        self.assertEqual(layer.W2, block.W2)
        self.assertEqual(layer.b1, block.b1)
        self.assertEqual(layer.attn.Wq, block.attn.Wq)
        self.assertEqual(layer.ln1.gamma, block.ln1.gamma)
        diff = max(abs(a - b) for a, b in
                   zip(_flat(block.forward(X)), _flat(layer.forward(X))))
        self.assertLess(diff, 1e-9, f"Transformer roundtrip diff: {diff}")


if __name__ == "__main__":
    unittest.main()
