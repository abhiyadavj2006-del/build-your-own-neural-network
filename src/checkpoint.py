"""
checkpoint.py -- save and load a network to/from a human-readable JSON file.

    from checkpoint import save_model, load_model

    save_model(net, "xor.json")      # architecture + all weights/biases
    net2 = load_model("xor.json")    # an equivalent network

Roundtrip guarantee: ``save_model(net)`` followed by ``load_model()``
reproduces the network's outputs bit-identically (JSON round-trips
Python floats exactly), so a checkpointed model behaves exactly like
the original on the same inputs.

Format (``neuralnet-checkpoint-v1``)::

    {
      "format": "neuralnet-checkpoint-v1",
      "architecture": {
        "layer_sizes": [2, 4, 1],
        "hidden": "tanh", "output": "sigmoid", "loss": "bce"
      },
      "layers": [
        {"type": "Dense", "in_size": 2, "out_size": 4,
         "W": [[...], ...], "b": [...]},
        {"type": "Activation", "name": "tanh"},
        ...
      ]
    }

The ``architecture`` block is informational (and lets a reader see at
a glance what the model is); loading rebuilds the layers from the
``layers`` list and validates that they chain together.

Advanced layers: ``src/layers.py`` is imported defensively -- if it
is present, its layer classes are checkpointed too: Conv2D (4-D
kernels), BatchNorm (gamma/beta + running statistics), MaxPool2D,
Dropout and ResidualBlock (with its two Dense sub-layers). The same
goes for ``src/sequence.py``: RNNCell, LSTMCell, LayerNorm,
MultiHeadAttention and TransformerEncoderBlock (with its attention
and normalisation sub-layers). If a later module adds another layer
class with ``.W`` / ``.b``, ``save_model`` records it generically by
class name; ``load_model`` rebuilds it when the class can be found in
``layers`` or ``sequence``, and otherwise raises a clear error.
Unknown layer types on load are a hard error, never a silent skip.
A *missing* layers.py/sequence.py is fine (checkpoint.py copied on
its own still checkpoints Dense/Activation networks), but a module
that is present and fails to import -- or imports without one of the
expected layer classes -- is NOT swallowed: a warning naming the
original error is issued at import time, and save/load of an affected
layer type repeats that error instead of claiming the type is simply
unknown or weightless.

A corrupted file is also a hard error: truncated JSON, a wrong
top-level shape, a missing weight matrix, or a weight matrix whose
shape does not match its layer all raise ``ValueError`` with a message
saying what is wrong, instead of silently producing a broken network.
"""

import json
import math
import os
import random
import sys
import warnings

try:
    from .neuralnet import ACTIVATIONS, Dense, Activation, NeuralNetwork
except ImportError:  # running as `python3 src/checkpoint.py`
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from neuralnet import ACTIVATIONS, Dense, Activation, NeuralNetwork

__all__ = ["save_model", "load_model", "CHECKPOINT_FORMAT"]

CHECKPOINT_FORMAT = "neuralnet-checkpoint-v1"


# ---------------------------------------------------------------------------
# Defensive imports of the (optional) advanced-layer modules.
# A module that is simply absent is fine -- those layer types are
# unavailable and core Dense/Activation checkpointing still works.
# A module that is present but broken (its own imports fail) is a
# different thing: swallowing that would silently drop shipped layer
# types and leave the user with misleading "unknown type" errors, so
# the original error is recorded in _OPTIONAL_PROBLEMS, warned about
# here, and repeated by save/load when an affected type is used.
# ---------------------------------------------------------------------------

# Advanced layer class -> module that is supposed to provide it.
_ADVANCED_MODULE_OF = {
    "Conv2D": "layers", "MaxPool2D": "layers", "BatchNorm": "layers",
    "Dropout": "layers", "ResidualBlock": "layers",
    "RNNCell": "sequence", "LSTMCell": "sequence",
    "LayerNorm": "sequence", "MultiHeadAttention": "sequence",
    "TransformerEncoderBlock": "sequence",
}

# module name -> why its advanced layers are unavailable, when the
# module was found but broken (absent modules are not recorded).
_OPTIONAL_PROBLEMS = {}


def _optional_modules():
    modules = {}
    for name in ("layers", "sequence"):
        broken = None
        for candidate in (name, f"src.{name}"):
            try:
                __import__(candidate)
            except ImportError as exc:
                # Truly absent (the candidate itself, or the src
                # package around it, does not exist): try the other
                # spelling, then accept the module as optional.
                if exc.name in (candidate, "src"):
                    continue
                # Present but its own imports failed: remember the
                # first such error instead of swallowing it.
                if broken is None:
                    broken = exc
                continue
            modules[name] = sys.modules[candidate]
            break
        if name not in modules and broken is not None:
            detail = (f"src/{name}.py is present but failed to "
                      f"import: {type(broken).__name__}: {broken}")
            _OPTIONAL_PROBLEMS[name] = detail
            warnings.warn(
                f"checkpoint: {detail} -- its layer types cannot be "
                "checkpointed or loaded until that import is fixed "
                "(core Dense/Activation checkpointing still works)",
                RuntimeWarning, stacklevel=2)
    return modules


_OPTIONAL_MODULES = _optional_modules()


def _find_layer_class(type_name):
    """Look up a non-core layer class by name in the optional modules."""
    for module in _OPTIONAL_MODULES.values():
        cls = getattr(module, type_name, None)
        if isinstance(cls, type):
            return cls
    return None


# Advanced layer classes from layers.py / sequence.py, when present.
_ADVANCED_CLASSES = {
    name: _find_layer_class(name) for name in _ADVANCED_MODULE_OF
}
_ADVANCED_CLASSES = {k: v for k, v in _ADVANCED_CLASSES.items() if v}

# A module that imported but no longer provides an expected class
# (renamed/removed) is broken, not optional: say so, with the class
# name, instead of letting that type quietly vanish.
for _cls_name, _mod_name in _ADVANCED_MODULE_OF.items():
    if (_mod_name in _OPTIONAL_MODULES
            and _cls_name not in _ADVANCED_CLASSES):
        _detail = (f"src/{_mod_name}.py imported but provides no "
                   f"{_cls_name} class (renamed or removed?)")
        _OPTIONAL_PROBLEMS.setdefault(_mod_name, _detail)
        warnings.warn(
            f"checkpoint: {_detail} -- {_cls_name} layers cannot be "
            "checkpointed or loaded until that is fixed",
            RuntimeWarning, stacklevel=2)
del _cls_name, _mod_name


def _advanced_unavailable_detail(type_name):
    """Why an advanced layer type is unavailable, for error messages."""
    mod_name = _ADVANCED_MODULE_OF.get(type_name)
    if mod_name is None:
        return ""
    problem = _OPTIONAL_PROBLEMS.get(mod_name)
    if problem:
        return f" ({problem})"
    return (f" (src/{mod_name}.py is not present here, so "
            f"{type_name} is unavailable)")


def _to_floats(value):
    """Recursively convert a nested list of numbers to floats.

    Works for vectors, matrices and deeper nests (Conv2D kernels
    are 4-D). Raises ValueError on anything non-numeric.
    """
    if isinstance(value, list):
        return [_to_floats(v) for v in value]
    if isinstance(value, bool):
        raise ValueError(f"non-numeric weight {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"non-numeric weight {value!r}") from None
    if not math.isfinite(out):
        raise ValueError(
            f"non-finite weight {value!r} (NaN/Inf in a checkpoint "
            "means the file is corrupted or training diverged)")
    return out


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def _serialise_layer(layer):
    if isinstance(layer, Dense):
        return {
            "type": "Dense",
            "in_size": layer.in_size,
            "out_size": layer.out_size,
            "W": [[float(v) for v in row] for row in layer.W],
            "b": [float(v) for v in layer.b],
        }
    if isinstance(layer, Activation):
        return {"type": "Activation", "name": layer.name}
    if type(layer).__name__ in _ADVANCED_CLASSES:
        return _serialise_advanced(layer)
    if type(layer).__name__ in _ADVANCED_MODULE_OF:
        # A known advanced type whose class could not be imported:
        # refuse here, with the real reason, instead of writing a
        # generic entry load_model could never rebuild (or claiming
        # the layer has no weights).
        raise ValueError(
            f"cannot checkpoint layer of type "
            f"{type(layer).__name__!r}: that advanced layer type is "
            f"unavailable here"
            f"{_advanced_unavailable_detail(type(layer).__name__)}")
    # Any other layer with weights/biases: record it generically so a
    # future load can rebuild it by class name (see _find_layer_class).
    if hasattr(layer, "W") and hasattr(layer, "b"):
        entry = {
            "type": type(layer).__name__,
            "module": type(layer).__module__,
            "W": _to_floats(layer.W),
            "b": [float(v) for v in layer.b],
        }
        for attr in ("in_size", "out_size"):
            if hasattr(layer, attr):
                entry[attr] = getattr(layer, attr)
        return entry
    raise ValueError(
        f"cannot checkpoint layer of type {type(layer).__name__!r}: "
        "it has no weights (.W/.b) and is not a known layer type")


def _serialise_advanced(layer):
    """Serialise one of the layers.py classes (Conv2D, BatchNorm, ...)."""
    name = type(layer).__name__
    if name == "Conv2D":
        return {
            "type": "Conv2D",
            "in_channels": layer.in_channels,
            "out_channels": layer.out_channels,
            "kernel_size": [layer.kh, layer.kw],
            "stride": layer.stride,
            "padding": layer.padding,
            "W": _to_floats(layer.W),
            "b": [float(v) for v in layer.b],
        }
    if name == "BatchNorm":
        return {
            "type": "BatchNorm",
            "num_features": layer.num_features,
            "momentum": layer.momentum,
            "eps": layer.eps,
            "training": layer.training,
            "gamma": [float(v) for v in layer.gamma],
            "beta": [float(v) for v in layer.beta],
            "running_mean": [float(v) for v in layer.running_mean],
            "running_var": [float(v) for v in layer.running_var],
        }
    if name == "MaxPool2D":
        return {"type": "MaxPool2D",
                "kernel_size": [layer.kh, layer.kw],
                "stride": layer.stride}
    if name == "Dropout":
        return {"type": "Dropout", "p": layer.p,
                "training": layer.training}
    if name == "ResidualBlock":
        return {
            "type": "ResidualBlock",
            "size": layer.size,
            "hidden": layer.hidden,
            "activation": layer.activation,
            "dense1": _serialise_layer(layer.dense1),
            "dense2": _serialise_layer(layer.dense2),
        }
    if name == "RNNCell":
        return {
            "type": "RNNCell",
            "input_size": layer.input_size,
            "hidden_size": layer.hidden_size,
            "Wxh": _to_floats(layer.Wxh),
            "Whh": _to_floats(layer.Whh),
            "b": [float(v) for v in layer.b],
        }
    if name == "LSTMCell":
        return {
            "type": "LSTMCell",
            "input_size": layer.input_size,
            "hidden_size": layer.hidden_size,
            "Wx": _to_floats(layer.Wx),
            "Wh": _to_floats(layer.Wh),
            "b": [float(v) for v in layer.b],
        }
    if name == "LayerNorm":
        return {
            "type": "LayerNorm",
            "size": layer.size,
            "eps": layer.eps,
            "gamma": [float(v) for v in layer.gamma],
            "beta": [float(v) for v in layer.beta],
        }
    if name == "MultiHeadAttention":
        return {
            "type": "MultiHeadAttention",
            "d_model": layer.d_model,
            "num_heads": layer.num_heads,
            "Wq": _to_floats(layer.Wq),
            "Wk": _to_floats(layer.Wk),
            "Wv": _to_floats(layer.Wv),
            "Wo": _to_floats(layer.Wo),
        }
    if name == "TransformerEncoderBlock":
        return {
            "type": "TransformerEncoderBlock",
            "d_model": layer.d_model,
            "num_heads": layer.num_heads,
            "d_ff": layer.d_ff,
            "max_len": len(layer.pe),
            "attn": _serialise_layer(layer.attn),
            "ln1": _serialise_layer(layer.ln1),
            "ln2": _serialise_layer(layer.ln2),
            "W1": _to_floats(layer.W1),
            "b1": [float(v) for v in layer.b1],
            "W2": _to_floats(layer.W2),
            "b2": [float(v) for v in layer.b2],
        }
    raise ValueError(f"cannot checkpoint advanced layer {name!r}")


def save_model(net, path):
    """Save ``net`` (a ``NeuralNetwork``) to ``path`` as readable JSON.

    Returns the path written. Raises ``ValueError`` if a layer cannot
    be serialised.
    """
    if not hasattr(net, "layers"):
        raise ValueError(
            f"cannot checkpoint {type(net).__name__!r}: no .layers attribute")
    data = {
        "format": CHECKPOINT_FORMAT,
        "layers": [_serialise_layer(layer) for layer in net.layers],
    }
    # Architecture block: informational, and a quick sanity check for
    # anyone reading the file. Only present for standard networks.
    if hasattr(net, "layer_sizes") and hasattr(net, "loss"):
        arch = {"layer_sizes": list(net.layer_sizes), "loss": net.loss}
        hidden = output = None
        for layer in net.layers:
            if isinstance(layer, Activation):
                output = layer.name          # last one wins
                if hidden is None:
                    hidden = layer.name
        if hidden is not None:
            arch["hidden"] = hidden
        if output is not None:
            arch["output"] = output
        data["architecture"] = arch
    # A diverged (NaN/Inf) model must fail HERE, loudly, instead of
    # writing a checkpoint that load_model would then reject.
    def _assert_finite(value):
        if isinstance(value, dict):
            for v in value.values():
                _assert_finite(v)
        elif isinstance(value, list):
            for v in value:
                _assert_finite(v)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError(
                "cannot checkpoint non-finite weights (NaN/Inf -- "
                "training diverged?); no file written")
    _assert_finite(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    return path


# ---------------------------------------------------------------------------
# Loading -- every structural problem is a ValueError, never a guess.
# ---------------------------------------------------------------------------

def _fail(msg):
    raise ValueError(f"corrupted checkpoint: {msg}")


def _check_matrix(value, rows, cols, where):
    if (not isinstance(value, list) or len(value) != rows
            or any(not isinstance(row, list) or len(row) != cols
                   for row in value)):
        _fail(f"{where} must be a {rows}x{cols} matrix of numbers")
    try:
        return _to_floats(value)
    except ValueError as exc:
        _fail(f"{where} contains a bad weight: {exc}")


def _check_vector(value, length, where):
    if not isinstance(value, list) or len(value) != length:
        _fail(f"{where} must be a vector of {length} numbers")
    try:
        return _to_floats(value)
    except ValueError as exc:
        _fail(f"{where} contains a bad bias: {exc}")


def _load_dense(entry, i):
    where = f"layers[{i}] (Dense)"
    for key in ("in_size", "out_size", "W", "b"):
        if key not in entry:
            _fail(f"{where} is missing {key!r}")
    in_size, out_size = entry["in_size"], entry["out_size"]
    if not isinstance(in_size, int) or not isinstance(out_size, int) \
            or in_size < 1 or out_size < 1:
        _fail(f"{where} has invalid sizes "
              f"in_size={in_size!r} out_size={out_size!r}")
    W = _check_matrix(entry["W"], out_size, in_size, f"{where} 'W'")
    b = _check_vector(entry["b"], out_size, f"{where} 'b'")
    layer = Dense(in_size, out_size, random.Random(0))
    layer.W, layer.b = W, b
    return layer


def _load_activation(entry, i):
    where = f"layers[{i}] (Activation)"
    if "name" not in entry:
        _fail(f"{where} is missing 'name'")
    if entry["name"] not in ACTIVATIONS:
        _fail(f"{where} has unknown activation {entry['name']!r}")
    return Activation(entry["name"])


def _check_4d(value, d0, d1, d2, d3, where):
    if (not isinstance(value, list) or len(value) != d0
            or any(not isinstance(a, list) or len(a) != d1
                   or any(not isinstance(b, list) or len(b) != d2
                          or any(not isinstance(c, list) or len(c) != d3
                                 for c in b)
                          for b in a)
                   for a in value)):
        _fail(f"{where} must be a {d0}x{d1}x{d2}x{d3} tensor of numbers")
    try:
        return _to_floats(value)
    except ValueError:
        _fail(f"{where} contains a non-numeric weight")


def _load_advanced(entry, i):
    """Rebuild one of the layers.py classes."""
    name = entry["type"]
    where = f"layers[{i}] ({name})"
    cls = _ADVANCED_CLASSES.get(name)
    if cls is None:
        _fail(f"{where}: layer type {name!r} needs "
              f"src/{_ADVANCED_MODULE_OF[name]}.py, which is not "
              f"importable here{_advanced_unavailable_detail(name)}")
    if name == "Conv2D":
        for key in ("in_channels", "out_channels", "kernel_size",
                    "stride", "padding", "W", "b"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        ks = entry["kernel_size"]
        if (not isinstance(ks, list) or len(ks) != 2
                or not all(isinstance(v, int) and v >= 1 for v in ks)):
            _fail(f"{where} has invalid kernel_size {ks!r}")
        W = _check_4d(entry["W"], entry["out_channels"],
                      entry["in_channels"], ks[0], ks[1], f"{where} 'W'")
        b = _check_vector(entry["b"], entry["out_channels"],
                          f"{where} 'b'")
        layer = cls(entry["in_channels"], entry["out_channels"],
                    (ks[0], ks[1]), stride=entry["stride"],
                    padding=entry["padding"], seed=0)
        layer.W, layer.b = W, b
        return layer
    if name == "BatchNorm":
        for key in ("num_features", "momentum", "eps", "training", "gamma",
                    "beta", "running_mean", "running_var"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        n = entry["num_features"]
        layer = cls(n, momentum=entry["momentum"], eps=entry["eps"])
        if not isinstance(entry["training"], bool):
            _fail(f"{where} has invalid 'training' flag "
                  f"{entry['training']!r}")
        layer.training = entry["training"]
        for attr in ("gamma", "beta", "running_mean", "running_var"):
            setattr(layer, attr,
                    _check_vector(entry[attr], n, f"{where} {attr!r}"))
        return layer
    if name == "MaxPool2D":
        for key in ("kernel_size", "stride"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        ks = entry["kernel_size"]
        if (not isinstance(ks, list) or len(ks) != 2
                or not all(isinstance(v, int) and v >= 1 for v in ks)):
            _fail(f"{where} has invalid kernel_size {ks!r}")
        return cls((ks[0], ks[1]), stride=entry["stride"])
    if name == "Dropout":
        if "p" not in entry:
            _fail(f"{where} is missing 'p'")
        layer = cls(p=entry["p"], seed=0)
        if "training" in entry:
            if not isinstance(entry["training"], bool):
                _fail(f"{where} has invalid 'training' flag "
                      f"{entry['training']!r}")
            layer.training = entry["training"]
        return layer
    if name == "ResidualBlock":
        for key in ("size", "hidden", "activation", "dense1", "dense2"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        layer = cls(entry["size"], hidden=entry["hidden"],
                    activation=entry["activation"], seed=0)
        layer.dense1 = _load_dense(entry["dense1"], f"{i}.dense1")
        layer.dense2 = _load_dense(entry["dense2"], f"{i}.dense2")
        if (layer.dense1.in_size != entry["size"]
                or layer.dense1.out_size != entry["hidden"]
                or layer.dense2.in_size != entry["hidden"]
                or layer.dense2.out_size != entry["size"]):
            _fail(f"{where}: sub-layer sizes do not match "
                  f"size={entry['size']} hidden={entry['hidden']}")
        return layer
    if name == "RNNCell":
        for key in ("input_size", "hidden_size", "Wxh", "Whh", "b"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        n_in, n_h = entry["input_size"], entry["hidden_size"]
        layer = cls(n_in, n_h, seed=0)
        layer.Wxh = _check_matrix(entry["Wxh"], n_h, n_in,
                                  f"{where} 'Wxh'")
        layer.Whh = _check_matrix(entry["Whh"], n_h, n_h,
                                  f"{where} 'Whh'")
        layer.b = _check_vector(entry["b"], n_h, f"{where} 'b'")
        return layer
    if name == "LSTMCell":
        for key in ("input_size", "hidden_size", "Wx", "Wh", "b"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        n_in, n_h = entry["input_size"], entry["hidden_size"]
        layer = cls(n_in, n_h, seed=0)
        layer.Wx = _check_matrix(entry["Wx"], 4 * n_h, n_in,
                                 f"{where} 'Wx'")
        layer.Wh = _check_matrix(entry["Wh"], 4 * n_h, n_h,
                                 f"{where} 'Wh'")
        layer.b = _check_vector(entry["b"], 4 * n_h, f"{where} 'b'")
        return layer
    if name == "LayerNorm":
        for key in ("size", "eps", "gamma", "beta"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        layer = cls(entry["size"], eps=entry["eps"])
        layer.gamma = _check_vector(entry["gamma"], entry["size"],
                                    f"{where} 'gamma'")
        layer.beta = _check_vector(entry["beta"], entry["size"],
                                   f"{where} 'beta'")
        return layer
    if name == "MultiHeadAttention":
        for key in ("d_model", "num_heads", "Wq", "Wk", "Wv", "Wo"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        d = entry["d_model"]
        layer = cls(d, entry["num_heads"], seed=0)
        for attr in ("Wq", "Wk", "Wv", "Wo"):
            setattr(layer, attr,
                    _check_matrix(entry[attr], d, d, f"{where} {attr!r}"))
        return layer
    if name == "TransformerEncoderBlock":
        for key in ("d_model", "num_heads", "d_ff", "max_len", "attn",
                    "ln1", "ln2", "W1", "b1", "W2", "b2"):
            if key not in entry:
                _fail(f"{where} is missing {key!r}")
        d, d_ff = entry["d_model"], entry["d_ff"]
        layer = cls(d, entry["num_heads"], d_ff, seed=0,
                    max_len=entry["max_len"])
        layer.attn = _deserialise_layer(entry["attn"], f"{i}.attn")
        layer.ln1 = _deserialise_layer(entry["ln1"], f"{i}.ln1")
        layer.ln2 = _deserialise_layer(entry["ln2"], f"{i}.ln2")
        layer.W1 = _check_matrix(entry["W1"], d_ff, d, f"{where} 'W1'")
        layer.b1 = _check_vector(entry["b1"], d_ff, f"{where} 'b1'")
        layer.W2 = _check_matrix(entry["W2"], d, d_ff, f"{where} 'W2'")
        layer.b2 = _check_vector(entry["b2"], d, f"{where} 'b2'")
        return layer
    _fail(f"{where}: no loader for advanced layer type {name!r}")


def _load_generic(entry, i):
    where = f"layers[{i}] ({entry.get('type', '?')})"
    cls = _find_layer_class(entry["type"])
    if cls is None:
        detail = ""
        if _OPTIONAL_PROBLEMS:
            detail = ("; note: " + "; ".join(
                _OPTIONAL_PROBLEMS.values()))
        _fail(f"{where}: unknown layer type {entry['type']!r} -- "
              f"no such class in neuralnet, layers or sequence{detail}")
    for key in ("W", "b"):
        if key not in entry:
            _fail(f"{where} is missing {key!r}")
    kwargs = {}
    for attr in ("in_size", "out_size"):
        if attr in entry:
            kwargs[attr] = entry[attr]
    try:
        layer = cls(random.Random(0), **kwargs) if kwargs else cls()
    except Exception as exc:  # noqa: BLE001 -- report, don't guess
        _fail(f"{where}: could not rebuild {entry['type']}: {exc}")
    try:
        layer.W = _to_floats(entry["W"])
        layer.b = [float(v) for v in entry["b"]]
    except (TypeError, ValueError):
        _fail(f"{where} contains non-numeric weights/biases")
    return layer


def _deserialise_layer(entry, i):
    if not isinstance(entry, dict) or "type" not in entry:
        _fail(f"layers[{i}] must be an object with a 'type' field")
    if entry["type"] == "Dense":
        return _load_dense(entry, i)
    if entry["type"] == "Activation":
        return _load_activation(entry, i)
    if entry["type"] in ("Conv2D", "MaxPool2D", "BatchNorm", "Dropout",
                         "ResidualBlock", "RNNCell", "LSTMCell",
                         "LayerNorm", "MultiHeadAttention",
                         "TransformerEncoderBlock"):
        return _load_advanced(entry, i)
    return _load_generic(entry, i)


def load_model(path):
    """Load a network saved by :func:`save_model` from ``path``.

    Returns a ``NeuralNetwork`` equivalent to the saved one. Raises
    ``FileNotFoundError`` if the file does not exist and ``ValueError``
    with a clear message if the file is truncated, is not valid JSON,
    or has the wrong structure -- it never silently returns a broken
    or half-loaded network.
    """
    try:
        with open(path, encoding="utf-8") as f:
            raw = f.read()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"cannot read checkpoint {path!r}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"corrupted checkpoint: {path!r} is not valid JSON "
            f"(truncated or damaged file?) -- {exc}") from exc
    if not isinstance(data, dict):
        _fail(f"top level must be a JSON object, got "
              f"{type(data).__name__}")
    if data.get("format") != CHECKPOINT_FORMAT:
        _fail(f"unsupported or missing 'format' field "
              f"(expected {CHECKPOINT_FORMAT!r}, "
              f"got {data.get('format')!r})")
    entries = data.get("layers")
    if not isinstance(entries, list) or not entries:
        _fail("'layers' must be a non-empty list")
    layers = [_deserialise_layer(entry, i)
              for i, entry in enumerate(entries)]

    # Validate the chain: every Dense layer's input must match the
    # previous Dense layer's output, so a mismatched file cannot load.
    # (Conv2D / ResidualBlock stacks have no Dense chain to check;
    # their own loaders validate their shapes.)
    layer_sizes = []
    prev_out = None
    for layer in layers:
        if isinstance(layer, Dense):
            if prev_out is not None and layer.in_size != prev_out:
                _fail(f"Dense layer sizes do not chain: a layer with "
                      f"in_size={layer.in_size} follows one with "
                      f"out_size={prev_out}")
            if not layer_sizes:
                layer_sizes.append(layer.in_size)
            layer_sizes.append(layer.out_size)
            prev_out = layer.out_size
        elif hasattr(layer, "in_size") and hasattr(layer, "out_size"):
            if prev_out is not None and layer.in_size != prev_out:
                _fail("layer sizes do not chain")
            if not layer_sizes:
                layer_sizes.append(layer.in_size)
            layer_sizes.append(layer.out_size)
            prev_out = layer.out_size
    # A stack of only parameter-free layers (Dropout / MaxPool2D) is
    # unusual but valid -- 'layers' being non-empty was checked above.

    loss = "bce"
    arch = data.get("architecture")
    if isinstance(arch, dict) and isinstance(arch.get("loss"), str):
        if arch["loss"] not in ("mse", "bce", "ce"):
            _fail(f"unknown loss {arch['loss']!r} in 'architecture'")
        loss = arch["loss"]
    if isinstance(arch, dict) and isinstance(arch.get("layer_sizes"), list):
        if arch["layer_sizes"] != layer_sizes:
            _fail(f"'architecture.layer_sizes' {arch['layer_sizes']} "
                  f"does not match the layers {layer_sizes}")

    net = NeuralNetwork.__new__(NeuralNetwork)
    net.layers = layers
    net.layer_sizes = layer_sizes
    net.loss = loss
    net.rng = random.Random(0)
    return net


if __name__ == "__main__":
    import sys as _sys

    _note = ("This is a library module: import it from your own code "
             "instead of running it directly. Running it directly only "
             "prints this help and does no training or file writing.")
    if _sys.argv[1:] and _sys.argv[1:] not in (["-h"], ["--help"]):
        print((__doc__ or "").strip(), file=_sys.stderr)
        print("\n" + _note, file=_sys.stderr)
        raise SystemExit(2)
    print((__doc__ or "").strip())
    print("\n" + _note)
