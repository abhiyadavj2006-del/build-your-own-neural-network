# Build Your Own Neural Network — in Python, From Scratch

A neural network implemented **entirely from scratch** in pure Python
(standard library only — no NumPy, no PyTorch, no scikit-learn).
Every matrix multiply, every activation, every gradient is written by
hand, so you can read the code and actually understand how learning works.

It sits next to the other from-scratch projects in this collection:
a Redis in Java, a database from scratch, and a C compiler in C.

## What it can do

| Problem | Architecture | Result (measured) |
|---|---|---|
| **XOR** — the classic non-linear problem | 2 → 4 (tanh) → 1 (sigmoid), BCE loss, 5,000 epochs | **100% (4/4)**, final loss 0.000412 |
| **Iris flower classification** — the real 150-row Iris dataset | 4 → 10 (ReLU) → 3 (softmax), cross-entropy, 300 epochs | **train 98.3% (118/120), test 100% (30/30)** |

The Iris test set is a perfect 30/30 — the confusion matrix has all
30 flowers on the diagonal. (The train set is 118/120: two versicolor
flowers sit very close to the virginica boundary.)

## The maths, simply

A neural network is three ideas stacked together:

**1. Forward pass — the network guesses.**
Each layer computes `z = W·x + b` (weights times inputs, plus a bias)
and then an activation squashes it: `a = f(z)`. Data flows in one end
and a prediction comes out the other.

**2. Loss — the network is told how wrong it was.**
For a yes/no output we use binary cross-entropy; for three flowers we
use cross-entropy over softmax probabilities. One number: lower is better.

**3. Backpropagation + gradient descent — the network learns.**
The chain rule sends the error backwards through the layers. Each
weight learns exactly how much it contributed to the mistake:
`dL/dW = (dL/dz) · xᵀ`, `dL/db = dL/dz`, `dL/dx = Wᵀ · dL/dz`.
Then every weight takes a small step downhill: `W = W − lr · dL/dW`.
Two pairings make the gradient beautifully simple:
- sigmoid + binary cross-entropy → `dL/dz = a − y`
- softmax + cross-entropy → `dL/dz = p − y`

Repeat a few thousand times and the network goes from random guesses
to 100% on XOR.

The gradient check in `tests/test_training.py` proves the backprop is
correct: it compares every analytic gradient against finite differences
(perturbing each weight by ±0.00001) and they agree to within 1e-5.

## How to run

```bash
# Train on both problems (XOR + Iris)
python3 src/train.py
# or, from the repository root:
python3 -m src.train

# Run the examples
python3 examples/xor_example.py
python3 examples/iris_example.py

# Run the test suite (28 tests)
python3 tests/run_tests.py
```

Requirements: Python 3.8+ — nothing else. No packages to install.

## Browser demo

`demo/` is a pure-JavaScript version of the same XOR network — no build
step, no libraries. Open `demo/index.html` (it is also the GitHub Pages
site for this repo) and:

- see the decision boundary the network learned,
- **click anywhere** to classify that point live,
- hit **Retrain** to train a fresh network with a new random seed.

The JS training was verified with Node: seed 42 reaches 100% accuracy
(loss 0.000468), and 10 out of 10 tested seeds reach 100%.

## Project structure

```
build-your-own-neural-network/
├── src/
│   ├── neuralnet.py    # the library: matrices, Dense layers, activations,
│   │                   # losses, backprop, SGD. ~400 lines, heavily commented.
│   └── train.py        # training loop + XOR and Iris experiments
├── data/
│   └── iris.csv        # the real Iris dataset (150 rows, R. A. Fisher 1936,
│                       # public domain; copy from the seaborn-data mirror)
├── tests/
│   ├── test_matrix.py       # matrix helpers
│   ├── test_activations.py  # activations + losses
│   ├── test_training.py     # gradient check, XOR 100%, Iris training
│   └── run_tests.py         # run the whole suite
├── examples/
│   ├── xor_example.py       # train XOR, print predictions + learned weights
│   └── iris_example.py      # train Iris, print accuracy + confusion matrix
├── demo/
│   ├── index.html      # the demo page
│   ├── nn.js           # the XOR network in JavaScript (node-verifiable)
│   └── script.js       # canvas UI: decision boundary + click to classify
└── README.md
```

## Design notes

- **Reproducibility:** every run uses a fixed seed (42) unless you pass
  another one, so the numbers above are exactly reproducible.
- **Features are normalised** for Iris (z-score, using training-set
  statistics only) and the split is stratified: 10 flowers of each
  species are held out as the test set (120 train / 30 test).
- **Why no NumPy?** Because the point is learning. A 17-parameter XOR
  network trains in under a second even in pure Python — and you can
  read every line that makes it learn.
