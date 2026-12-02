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
all measured. **249/249 tests pass.**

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
| **MLP** (`benchmarks/run_mnist.py`) | 196 → 64 (ReLU) → 10 (softmax), CE, SGD lr 0.1, batch 32, 5 epochs | 60,000 train / 10,000 test (full dataset) | **test 96.31% (9,631/10,000), train 96.60%**, 1,935 s |
| **CNN** (`benchmarks/run_cnn.py`) | 14×14×1 → Conv2D(8, 3×3, ReLU) → MaxPool2D(2×2) → flatten (288) → Dense(64, ReLU) → Dense(10, softmax), CE, Adam lr 0.003, batch 32, 4 epochs | 60,000 train / 10,000 test (full dataset) | **test 98.17% (9,817/10,000), train 98.62%**, 1,857 s |
| **Digit demo model** (`tools/export_digit_model_aug.py`) | 196 → 48 (tanh) → 10 (softmax), SGD lr 0.5, batch 64, 4 epochs | 14,763 augmented train examples | **raw test 91.75% (9,175/10,000), canvas-transformed test 93.75% (9,375/10,000)** |

The CNN beats the MLP by **+1.86 percentage points on the exact same
10,000 test images** — a paired comparison (both models trained on the
full 60,000-image training set), so the win comes from the architecture
(local 3×3 features + pooling), not from more data. Both result files
are in `benchmarks/` with full confusion matrices and per-class
accuracy, and both models were independently re-verified from their
saved weight files (`tools/verify_full_models.py`): exact matches.

The digit demo model is the one shipped in the browser demo below.
Its JavaScript port was measured on the **full 10,000-image test set**
(`tools/measure_digit_full.py` + `tools/eval_js_digits.js`):
**91.75% (9,175/10,000)** on plain downscaled images and **93.75%
(9,375/10,000)** after the canvas bbox transform — the transform the
browser actually applies to a hand-drawn digit. The earlier real-browser
defect (a hand-drawn 7 read as 3) is fixed in this model: 7 scores
**90.3% raw and 96.2% canvas-transformed** on the full test set. The
JS predictions also match the Python model exactly (20/20 check
vectors, max probability difference 8.7e-7).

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
| Real benchmarks | ❌ | ✅ MNIST MLP 96.31%, CNN 98.17% (full 10,000-image test set, measured) |
| Tests | few | **249, all passing, incl. gradient checks** |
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
# Full dataset by default (60,000 train / 10,000 test)
python3 benchmarks/run_mnist.py          # MLP: ~35 min full run
python3 benchmarks/run_mnist.py --quick  # smoke run: ~5 s
python3 benchmarks/run_cnn.py           # tiny CNN: ~35 min full run
python3 benchmarks/run_cnn.py --quick   # smoke run: ~2 s

# Run the test suite (249 tests)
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
  trained MLP (196 → 48 → 10, trained on 14,763 augmented MNIST
  examples) classifies it live, with top-3 probabilities and a 14×14
  preview of what the network actually sees.

The JS was verified with Node: `node --check` passes on every JS file,
the digit model's JS predictions match the Python model on the 20
check vectors (see `tools/verify_digit_model.js`), the XOR trainer
reaches 100% on seed 42 (loss 0.000468) and on 10/10 tested seeds, and
every DOM id the scripts reference exists in the page. The demo was
also opened in a real browser: the XOR visualizer worked perfectly,
and a real-browser test caught a digit defect (a hand-drawn 7 read as
3 at 99.6%) that the augmented retraining fixed — 7 now scores 96.2%
on canvas-transformed test digits. Hand-drawn digits still differ
from MNIST digits, so live accuracy will be below the 91.75–93.75%
full-test figures.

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
│   ├── mnist_model.json # trained MLP weights (96.31% test, full 10k)
│   └── cnn_model.json   # trained CNN weights (98.17% test, full 10k)
├── benchmarks/
│   ├── run_mnist.py       # MLP on MNIST, reproducible, seeded
│   ├── mnist_results.json # full results: confusion matrix, per-class
│   ├── run_cnn.py         # tiny CNN on MNIST, reproducible, seeded
│   └── cnn_results.json   # full results + MLP comparison
├── tools/
│   ├── export_digit_model.py    # trains the demo digit model, exports
│   │                            # weights to demo/digit_weights.js
│   ├── export_digit_model_aug.py # augmented retrain (canvas-matched)
│   │                            # that fixed the hand-drawn-7 defect
│   ├── digit_check_vectors.json # 20 MNIST test vectors + Python
│   │                            # predictions for the JS cross-check
│   ├── verify_digit_model.js    # headless JS-vs-Python verification
│   ├── measure_digit_full.py    # exports the full 10k test vectors
│   │                            # (raw + canvas-transformed) for the
│   │                            # JS accuracy measurement
│   ├── eval_js_digits.js        # scores the JS digit model on a
│   │                            # vector file, headlessly with node
│   ├── digit_full_test.json     # full-test JS results: raw 91.75%,
│   │                            # canvas 93.75% (10,000 images each)
│   └── verify_full_models.py    # re-verifies the MLP + CNN from
│                                # their saved weights on the full
│                                # 10,000-image test set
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
│   └── run_tests.py         # run the whole suite (249 tests)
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
  The MNIST and CNN models were independently re-verified from the
  saved weight files (MLP 96.31%, CNN 98.17% — exact matches on the
  full 10,000-image test set; see `tools/verify_full_models.py`). The
  digit demo model was measured the same way in JavaScript
  (`tools/measure_digit_full.py` + `tools/eval_js_digits.js`):
  91.75% raw / 93.75% canvas-transformed on the full test set.
- **Features are normalised** for Iris (z-score, using training-set
  statistics only) and the split is stratified: 10 flowers of each
  species are held out as the test set (120 train / 30 test).
- **Why no NumPy?** Because the point is learning. A 17-parameter XOR
  network trains in under a second even in pure Python — and you can
  read every line that makes it learn.
- **Pure Python is slow.** That is the honest price of from-scratch:
  the MLP runs at ~6.45 ms/sample and the CNN at ~7.74 ms/sample
  (measured on the full runs). The benchmarks run on the FULL dataset
  by default (60,000 train / 10,000 test): ~1,935 s for the MLP,
  ~1,857 s for the CNN. The scripts take `--train-n` / `--test-n` /
  `--epochs` flags for smaller, faster runs. Larger models and
  datasets are where NumPy earns its keep; here the code is the
  lesson.
- **The demo has been opened in a real browser.** The XOR visualizer
  worked perfectly, and the live test caught a real defect (a
  hand-drawn 7 read as 3 at 99.6%) that the augmented retraining
  fixed. It is also verified with Node (syntax, math, DOM wiring,
  JS-vs-Python predictions).
