# Build Your Own Neural Network — in Python, From Scratch

A neural network implemented **entirely from scratch** in pure Python
(standard library only — no NumPy, no PyTorch, no scikit-learn).
Every matrix multiply, every activation, every gradient is written by
hand, so you can read the code and actually understand how learning works.

It sits next to the other from-scratch projects in this collection:
a Redis in Java, a database from scratch, and a C compiler in C.

This is not a toy MLP. It now covers the full modern deep-learning
stack — convolutions, recurrence, attention, adaptive optimizers and
real benchmarks — all in plain Python lists, all gradient-checked,
all measured. **130/130 tests pass.**

## What it can do — measured results

Every number below was actually measured in this repository (seed 42
unless stated). Nothing is estimated or copied from a paper.

### Classic problems

| Problem | Architecture | Result (measured) |
|---|---|---|
| **XOR** — the classic non-linear problem | 2 → 4 (tanh) → 1 (sigmoid), BCE loss, 5,000 epochs | **100% (4/4)**, final loss 0.000412 |
| **Iris flower classification** — the real 150-row Iris dataset | 4 → 10 (ReLU) → 3 (softmax), cross-entropy, 300 epochs | **train 98.3% (118/120), test 100% (30/30)** |

The Iris test set is a perfect 30/30 — the confusion matrix has all
30 flowers on the diagonal. (The train set is 118/120: two versicolor
flowers sit very close to the virginica boundary.)

### MNIST — real handwritten digits (60,000 train / 10,000 test)

Downloaded from the official tf-keras-datasets mirror
(`storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz`,
verified: canonical first train labels `5, 0, 4, 1, 9, 2, 1, 3, 1, 4`).
Images downscaled 28×28 → 14×14 by 2×2 block average, pixels / 255.

| Model | Architecture | Data | Result (measured) |
|---|---|---|---|
| **MLP** (`benchmarks/run_mnist.py`) | 196 → 64 (ReLU) → 10 (softmax), CE, SGD lr 0.1, batch 32, 5 epochs | 5,000 train / 1,000 test | **test 91.90% (919/1000), train 91.30%**, 106.8 s |
| **CNN** (`benchmarks/run_cnn.py`) | 14×14×1 → Conv2D(8, 3×3, ReLU) → MaxPool2D(2×2) → flatten (288) → Dense(64, ReLU) → Dense(10, softmax), CE, Adam lr 0.003, batch 32, 4 epochs | 2,000 train / 500 test | **test 95.20% (476/500), train 94.90%**, 68.2 s |
| **Digit demo model** (`tools/export_digit_model.py`) | 196 → 48 (tanh) → 10 (softmax), SGD lr 0.5, batch 64, 5 epochs | 20,000 train / 2,000 test | **test 93.10% (1,862/2,000), train 94.99%** |

The CNN beats the MLP by **+3.30 percentage points while training on
60% fewer samples and one fewer epoch** — the win comes from the
architecture (local 3×3 features + pooling), not from more data.
Note the two models were evaluated on different test subsets (500 vs
1,000 images, both seeded shuffles of the same 10,000-image pool), so
the gap is indicative, not a paired comparison. Both result files are
in `benchmarks/` with full confusion matrices and per-class accuracy.

The digit demo model is the one shipped in the browser demo below.
Its JavaScript port was independently verified: on a **disjoint** 500
fresh test digits it scores **91.40% (457/500)** — the small gap vs
93.10% is the JS canvas preprocessing, not the weights.

### Sequence learning

| Problem | Architecture | Result (measured) |
|---|---|---|
| **4-bit parity** | RNN (hidden 8) + Dense head, BCE, 1,200 full-batch epochs, lr 1.0 | **16/16 correct**, mean loss < 0.2 |

### Optimizers — measured on an ill-conditioned bowl

`f(w) = (w₀−3)² + 100·(w₁+2)²`, real `Dense(2,1)` layer, start (0,0):

| Optimizer | Loss after 300 steps | Steps to loss < 1e-4 |
|---|---|---|
| SGD lr=0.005 | 0.0216 | 568 |
| **Adam lr=0.1** | **3.1e-12** | **82** |
| **RMSprop lr=0.05** | **0.0** | **83** |

(SGD at lr=0.01 oscillates at loss ~400 and lr=0.05 diverges — the
bowl is what makes the adaptive win measurable. XOR end-to-end with
Adam lr=0.05 reaches 100% in 500 epochs, loss 0.0085.)

## What is inside

### Core (`src/neuralnet.py`)
Matrix helpers on plain lists, `Dense` layers, activations (sigmoid,
tanh, ReLU, softmax), losses (MSE, binary cross-entropy,
cross-entropy), and a `NeuralNetwork` that stacks layers, runs a
forward pass, backpropagates, and updates with SGD.

### Convolutional & regularisation layers (`src/layers.py`)
- **Conv2D** — multi-channel 2D convolution, stride, `valid`/`same`
  padding; backward gives gradients for weights, bias **and** input.
- **MaxPool2D** — forward stores the argmax mask; backward routes the
  gradient only to the winning positions.
- **BatchNorm** — per-feature normalisation across the batch, running
  mean/var for inference, train/eval modes.
- **Dropout** — inverted dropout; eval mode is exact identity.
- **ResidualBlock** — Dense → activation → Dense with a skip
  connection; the gradient flows through the skip as well as the block.

### Sequence & attention (`src/sequence.py`)
- **RNNCell** — vanilla tanh RNN with backpropagation through time.
- **LSTMCell** — full LSTM (input / forget / output gates + cell
  state) with BPTT.
- **LayerNorm**, **MultiHeadAttention** and **TransformerEncoderBlock**
  — scaled dot-product attention with optional causal masking,
  sinusoidal positional encoding, and a position-wise feed-forward
  network.

### Optimizers & training (`src/optimizers.py`, `src/checkpoint.py`)
- **Adam** (bias-corrected moments) and **RMSprop**, plus plain SGD.
- **LR schedules** — step decay and cosine annealing (with warm
  restarts).
- **Gradient clipping** by global norm, and **early stopping** with
  patience / min-delta, reporting the best epoch.
- **Save / load to JSON** — architecture + weights in a human-readable
  file. Roundtrips are **bit-identical (diff 0.0)** for every layer
  type in the project, including BatchNorm running stats, Dropout's
  mode flag, and full Transformer blocks. Corrupt files raise a clear
  error instead of loading silently.

## The maths, simply

A neural network is three ideas stacked together:

**1. Forward pass — the network guesses.**
Each layer computes `z = W·x + b` (weights times inputs, plus a bias)
and then an activation squashes it: `a = f(z)`. Data flows in one end
and a prediction comes out the other.

**2. Loss — the network is told how wrong it was.**
For a yes/no output we use binary cross-entropy; for three flowers or
ten digits we use cross-entropy over softmax probabilities. One
number: lower is better.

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

### Convolution, backward
A convolution is a small weight matrix slid across the image: each
output pixel is a dot product of the kernel with one patch of input.
Backward is two more convolutions: the weight gradient is the
correlation of the input with the output gradient, and the input
gradient is the output gradient convolved with the *flipped* kernel.
Max-pooling backward is simpler — the gradient goes back only to the
pixel that won the max.

### Attention, in one paragraph
Attention lets every position in a sequence look at every other
position and decide what matters. For each position we build a query,
a key and a value; the score is `softmax(Q·Kᵀ / √d)`, and the output
is the score-weighted sum of values. Multiple heads do this in
parallel in different subspaces. The causal mask sets future scores
to −∞ so a position can never peek at what comes after it — verified
by test: changing only the last token leaves earlier outputs exactly
unchanged. Positional encoding (sines and cosines of different
frequencies) is added to the input because attention itself has no
sense of order.

### Adam, in one paragraph
Adam keeps two running averages per weight: `m` (the mean gradient —
momentum) and `v` (the mean squared gradient — a per-weight scale).
Both are bias-corrected for the early steps (`m̂ = m / (1 − β₁ᵗ)`),
and the update is `W = W − lr · m̂ / (√v̂ + ε)`. Weights with noisy,
large gradients get small steps; weights with steady, small gradients
get larger ones. That is why Adam reaches loss < 1e-4 on the bowl in
82 steps while SGD needs 568.

### How we know the gradients are right
Every layer has a **numerical gradient check** in `tests/`: each
analytic gradient is compared against central finite differences
(perturbing each weight by ±1e-5) and they agree to within 1e-4
(1e-5 for the core network). The Transformer block alone is checked
across all 12 of its parameter tensors, in plain and causal-mask
modes. If backprop were wrong anywhere, a test would catch it.

## How it compares

Typical from-scratch neural network tutorials stop at an MLP on XOR.
This project goes further, in pure Python with no dependencies:

| Feature | Typical tutorial | This project |
|---|---|---|
| MLP + backprop | ✅ | ✅ (XOR 100%, Iris 100% test) |
| Convolutional layers | ❌ | ✅ Conv2D + MaxPool2D, gradient-checked |
| Recurrence | ❌ | ✅ RNN + LSTM with BPTT |
| Transformer / attention | ❌ | ✅ multi-head self-attention, causal mask, positional encoding |
| BatchNorm / Dropout / Residual | ❌ | ✅ all three |
| Adam / RMSprop / schedules | ❌ | ✅ + clipping + early stopping |
| Model save / load | ❌ | ✅ JSON, bit-identical roundtrip |
| Real benchmarks | ❌ | ✅ MNIST MLP 91.9%, CNN 95.2% (measured) |
| Tests | few | **130, all passing, incl. gradient checks** |
| Browser demo | ❌ | ✅ XOR visualizer + handwritten-digit canvas |

## How to run

```bash
# Train on both classic problems (XOR + Iris)
python3 src/train.py
# or, from the repository root:
python3 -m src.train

# Run the examples
python3 examples/xor_example.py
python3 examples/iris_example.py

# MNIST benchmarks (downloads MNIST once, ~11.5 MB, then caches it)
python3 benchmarks/run_mnist.py          # MLP: ~2 min
python3 benchmarks/run_mnist.py --quick  # smoke run: ~5 s
python3 benchmarks/run_cnn.py           # tiny CNN: ~80 s
python3 benchmarks/run_cnn.py --quick   # smoke run: ~2 s

# Run the test suite (130 tests)
python3 tests/run_tests.py
```

Requirements: Python 3.8+ — nothing else. No packages to install.
(Node is only needed to verify the demo's JavaScript, not to run the
Python code.)

## Browser demo

`demo/` is a pure-JavaScript version of the same networks — no build
step, no libraries. Open `demo/index.html` (it is also the GitHub
Pages site for this repo) and:

- **XOR visualizer** — see the decision boundary the network learned,
  **click anywhere** to classify that point live, hit **Retrain** to
  train a fresh network with a new random seed.
- **Draw a digit** — draw a digit (0–9) on the canvas and a tiny
  trained MLP (196 → 48 → 10, trained on 20,000 real MNIST digits)
  classifies it live, with top-3 probabilities and a 14×14 preview of
  what the network actually sees.

The JS was verified with Node: `node --check` passes on every JS file,
the digit model's JS predictions match the Python model 20/20 (max
probability difference 8.7e-7), the XOR trainer reaches 100% on seed
42 (loss 0.000468) and on 10/10 tested seeds, and every DOM id the
scripts reference exists in the page. The demo has not been opened in
a real browser yet — hand-drawn digits differ from MNIST digits, so
live accuracy will be below the 91–93% MNIST figures.

## Project structure

```
build-your-own-neural-network/
├── src/
│   ├── neuralnet.py     # core: matrices, Dense, activations, losses,
│   │                    # backprop, SGD. Heavily commented.
│   ├── layers.py        # Conv2D, MaxPool2D, BatchNorm, Dropout,
│   │                    # ResidualBlock
│   ├── sequence.py      # RNNCell, LSTMCell, LayerNorm,
│   │                    # MultiHeadAttention, TransformerEncoderBlock
│   ├── optimizers.py    # SGD, Adam, RMSprop, LR schedules,
│   │                    # gradient clipping, early stopping
│   ├── checkpoint.py    # save / load models as JSON
│   └── train.py         # training loop + XOR and Iris experiments
├── data/
│   ├── iris.csv         # the real Iris dataset (150 rows, R. A. Fisher
│   │                    # 1936, public domain; copy from seaborn-data)
│   ├── mnist.npz        # MNIST, downloaded once by the benchmark scripts
│   │                    # (11.5 MB, not needed to run the core examples)
│   ├── mnist_model.json # trained MLP weights (91.90% test)
│   └── cnn_model.json   # trained CNN weights (95.20% test)
├── benchmarks/
│   ├── run_mnist.py       # MLP on MNIST, reproducible, seeded
│   ├── mnist_results.json # full results: confusion matrix, per-class
│   ├── run_cnn.py         # tiny CNN on MNIST, reproducible, seeded
│   └── cnn_results.json   # full results + MLP comparison
├── tools/
│   ├── export_digit_model.py    # trains the demo digit model, exports
│   │                            # weights to demo/digit_weights.js
│   ├── digit_check_vectors.json # 20 MNIST test vectors + Python
│   │                            # predictions for the JS cross-check
│   └── verify_digit_model.js    # headless JS-vs-Python verification
├── tests/
│   ├── test_matrix.py       # matrix helpers
│   ├── test_activations.py  # activations + losses
│   ├── test_training.py     # gradient check, XOR 100%, Iris training
│   ├── test_layers.py       # Conv2D / Pool / BatchNorm / Dropout /
│   │                        # ResidualBlock gradient checks
│   ├── test_sequence.py     # RNN / LSTM gradient checks + parity
│   ├── test_transformer.py  # attention gradient checks, causal mask
│   ├── test_optimizers.py   # Adam / RMSprop convergence, schedules,
│   │                        # clipping, early stopping
│   ├── test_checkpoint.py   # save / load roundtrip, corruption errors
│   └── run_tests.py         # run the whole suite (130 tests)
├── examples/
│   ├── xor_example.py       # train XOR, print predictions + weights
│   └── iris_example.py      # train Iris, print accuracy + confusion
├── demo/
│   ├── index.html      # the demo page (XOR + draw-a-digit)
│   ├── nn.js           # the XOR network in JavaScript
│   ├── script.js       # XOR canvas UI
│   ├── digit.js        # digit canvas UI + JS inference
│   └── digit_weights.js # trained digit-model weights (exported)
└── README.md
```

## Design notes & honest caveats

- **Reproducibility:** every run uses a fixed seed (42) unless you
  pass another one, so the numbers above are exactly reproducible.
  The MNIST and CNN reloads were independently re-verified from the
  saved weight files (MLP 91.90%, CNN 95.20% — exact matches).
- **Features are normalised** for Iris (z-score, using training-set
  statistics only) and the split is stratified: 10 flowers of each
  species are held out as the test set (120 train / 30 test).
- **Why no NumPy?** Because the point is learning. A 17-parameter XOR
  network trains in under a second even in pure Python — and you can
  read every line that makes it learn.
- **Pure Python is slow.** That is the honest price of from-scratch:
  the MLP runs at ~4.3 ms/sample and the CNN at ~8.5 ms/sample, so
  benchmarks deliberately use subsets (5,000 / 2,000 train images).
  The scripts take `--train-n` / `--epochs` flags, so a full 60,000
  image run is reproducible — it would take roughly 20 minutes for
  the MLP. Larger models and datasets are where NumPy earns its keep;
  here the code is the lesson.
- **The demo has not been opened in a real browser yet.** It is
  verified with Node (syntax, math, DOM wiring, JS-vs-Python
  predictions) — a live browser smoke test is still on the list.
