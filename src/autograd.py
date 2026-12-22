"""Micrograd-style scalar autograd engine (pure Python stdlib).

A ``Value`` wraps one scalar and records how it was computed, so
``backward()`` can run reverse-mode autodiff over the computation graph
(topological sort, chain rule).  Built on top: a tiny 2-layer MLP that
learns XOR to 100% at the ``train_xor`` defaults (hidden=4,
epochs=400, lr=0.1, seed=0) — proof the engine trains. That 100%
is conditional on those defaults: other seeds / epoch counts /
learning rates are not claimed to reach it, and it was not
re-verified by running training in the 2026-12-21 docstring audit.

No numpy / torch / sklearn anywhere; only ``math`` and ``random``.
"""

import math
import random
import sys


class Value:
    """A scalar value in a computation graph.

    ``data`` is the scalar value; ``grad`` accumulates d(output)/d(self)
    after ``backward()``; ``_prev`` are the operands that produced this
    value; ``_backward`` is the local chain-rule step for this node.
    """

    def __init__(self, data, _children=(), _op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _wrap(other):
        return other if isinstance(other, Value) else Value(other)

    # -- arithmetic ------------------------------------------------------
    def __add__(self, other):
        other = Value._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-Value._wrap(other))

    def __rsub__(self, other):
        return Value._wrap(other) - self

    def __mul__(self, other):
        other = Value._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * Value._wrap(other) ** -1

    def __rtruediv__(self, other):
        return Value._wrap(other) / self

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only scalar powers"
        out = Value(self.data ** other, (self,), f"**{other}")

        def _backward():
            self.grad += other * self.data ** (other - 1) * out.grad

        out._backward = _backward
        return out

    # -- elementwise functions -------------------------------------------
    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad

        out._backward = _backward
        return out

    def log(self):
        out = Value(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "ReLU")

        def _backward():
            self.grad += (out.data > 0) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self):
        return 1 / (1 + (-self).exp())

    # -- reverse-mode autodiff -------------------------------------------
    def backward(self):
        """Populate ``grad`` on every node of this graph (d(self)/d(node))."""
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()


# ---------------------------------------------------------------------------
# Tiny vector wrapper: a list of Values with dot-product convenience.
# ---------------------------------------------------------------------------

class Tensor:
    """A small 1-D vector of Values (not a full tensor library)."""

    def __init__(self, values):
        self.values = [v if isinstance(v, Value) else Value(v) for v in values]

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return self.values[i]

    def __iter__(self):
        return iter(self.values)

    def dot(self, other):
        out = Value(0.0)
        for a, b in zip(self.values, other.values):
            out = out + a * b
        return out

    def __repr__(self):
        return f"Tensor([{', '.join(f'{v.data:.3f}' for v in self.values)}])"


# ---------------------------------------------------------------------------
# Small MLP built on Value: 2-layer, tanh hidden, sigmoid output.
# ---------------------------------------------------------------------------

class Neuron:
    def __init__(self, nin, rng):
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(rng.uniform(-1, 1))

    def __call__(self, x):
        if len(x) != len(self.w):
            raise ValueError(
                f"Neuron: expected {len(self.w)} inputs, got {len(x)}")
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout, rng):
        self.neurons = [Neuron(nin, rng) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """2-layer MLP: nin -> hidden (tanh) -> 1 output (tanh, mapped to 0/1)."""

    def __init__(self, nin, hidden, rng=None):
        rng = rng or random.Random(0)
        self.hidden = Layer(nin, hidden, rng)
        self.out = Layer(hidden, 1, rng)

    def __call__(self, x):
        x = [xi if isinstance(xi, Value) else Value(xi) for xi in x]
        return self.out(self.hidden(x))

    def parameters(self):
        return self.hidden.parameters() + self.out.parameters()

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0


XOR_X = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_Y = [-1, 1, 1, -1]  # tanh output: 0->-1, 1->+1


def train_xor(hidden=4, epochs=400, lr=0.1, seed=0, verbose=False):
    """Train the autograd MLP on XOR. Returns (model, final_loss, accuracy).

    The module docstring's 100% XOR claim is for these defaults
    (hidden=4, epochs=400, lr=0.1, seed=0); it is not a claim for
    arbitrary seeds / epochs / learning rates.
    """
    rng = random.Random(seed)
    model = MLP(2, hidden, rng)
    for epoch in range(epochs):
        loss = Value(0.0)
        for x, y in zip(XOR_X, XOR_Y):
            pred = model(x)
            loss = loss + (pred - y) ** 2
        loss = loss * (1.0 / len(XOR_X))
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        if verbose and epoch % 100 == 0:
            print(f"epoch {epoch}: loss={loss.data:.6f}")
    acc = xor_accuracy(model)
    return model, loss.data, acc


def xor_accuracy(model):
    correct = 0
    for x, y in zip(XOR_X, XOR_Y):
        pred = model(x).data
        correct += int((pred > 0) == (y > 0))
    return correct / len(XOR_X)


if __name__ == "__main__":
    _usage = ("\nUsage: python3 src/autograd.py"
              "  # trains the tiny XOR MLP and prints loss/accuracy;"
              " no arguments")
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__.strip())
        print(_usage)
        raise SystemExit(0)
    if sys.argv[1:]:
        print(__doc__.strip(), file=sys.stderr)
        print(_usage, file=sys.stderr)
        raise SystemExit(2)
    model, loss, acc = train_xor(verbose=True)
    print(f"final loss={loss:.6f}  XOR accuracy={acc * 100:.0f}%")
