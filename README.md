# Build Your Own Neural Network — in Python, From Scratch

A neural network implemented **entirely from scratch** in pure Python
(standard library only — no NumPy, no PyTorch, no scikit-learn).
Every matrix multiply, every activation, every gradient is written by
hand, so you can read the code and actually understand how learning works.

It sits next to the other from-scratch projects in this collection:
a Redis in Java, a database from scratch, and a C compiler in C.

This is not a toy MLP. It now covers the full modern deep-learning
stack — convolutions, recurrence, attention, adaptive optimizers,
a micrograd-style autograd engine, a working GPT, a GAN, real
benchmarks on four datasets, and an optional hand-written C
accelerator — all in plain Python lists, all gradient-checked,
all measured. **288/288 tests pass.**

## Try it live — no install

- **Browser demos:** https://abhiyadavj2006-del.github.io/build-your-own-neural-network/demo/
  — draw a digit and watch a tiny CNN read it, click the XOR visualizer,
  generate GPT text, and generate GAN images, all in your browser.
- **Trained GAN weights:** https://huggingface.co/Abhi-yadav1/gan-mnist
  (the GAN demo fetches them from here at runtime).
- **Clone and run it yourself:**
  ```bash
  git clone https://github.com/abhiyadavj2006-del/build-your-own-neural-network.git
  cd build-your-own-neural-network
  python3 src/train.py   # XOR 100% + Iris 100% test, a few seconds
  ```
  Python 3.8+ — nothing to install (standard library only; see the
  CIFAR-10 note below for the one exception).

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
| **Digit demo model** (`tools/export_cnn_digit_model.py`) | Tiny CNN 14×14×1 → Conv2D(8, 3×3, ReLU) → MaxPool2D(2×2) → Dense(64, ReLU) → Dense(10, softmax), Adam lr 0.003, 3 epochs | 32,570 augmented train examples (20,000 MNIST + mouse-style synthetic) | **raw test 96.87% (9,687/10,000), canvas-transformed test 97.02% (9,702/10,000)** |

The benchmark CNN beats the benchmark MLP by **+1.86 percentage
points on the exact same 10,000 test images** — a paired comparison
(both models trained on the full 60,000-image training set), so the
win comes from the architecture (local 3×3 features + pooling), not
from more data. Both result files are in `benchmarks/` with full
confusion matrices and per-class accuracy, and both models were
independently re-verified from their saved weight files
(`tools/verify_full_models.py`): exact matches.

The CNN replaced the old 196 → 48 MLP demo model after the MLP
failed a real-browser test 0/6 on hand-drawn digits (4→3, 8→5, 6→0,
3→0, 7→3) despite scoring 99.0% on a synthetic mouse-style test —
the synthetic test was circular (trained and tested on strokes from
the same generator). The CNN wins where it matters: **96.87% raw /
97.02% canvas on the full 10,000-image test set** (the MLP scored
92.46% / 92.50%), **99.3% (298/300)** on the mouse-style set and
**99.2% (496/500)** on a held-out mouse-style set through the real
JS pipeline. One honest regression on a small 113-variant stroke
check: the CNN scores 106/113 vs the MLP's 108/113 (a flagged 1
read as 3, one 4-variant read as 2) — the check is small and noisy,
and the CNN wins decisively on every large evaluation. Worst digit
on canvas is 9 at 93.1%.

### More datasets — Fashion-MNIST & CIFAR-10

Same code, harder problems. Fashion-MNIST comes from the official
GitHub IDX files (the tf-keras mirror returns 404 for it — verified);
CIFAR-10 from the official toronto.edu tarball. Both now run on the
FULL datasets — 60,000 train / 10,000 test for Fashion-MNIST,
50,000 train / 10,000 test for CIFAR-10. Pure Python is slow (the
CIFAR run took ~2.5 hours), and the numbers below are the full
measured results, independently re-verified from the saved weights
(see `tools/verify_new_models.py`).

| Dataset | Model | Data | Result (measured) |
|---|---|---|---|
| **Fashion-MNIST** (`benchmarks/run_fashion.py`) | MLP 196 → 64 → 10, SGD, 5 epochs | 60,000 train / 10,000 test (full dataset) | **test 84.85% (8,485/10,000), train 86.25% (51,748/60,000)**, 3,112 s |
| **Fashion-MNIST** | CNN Conv2D(8, 3×3) → Pool → Dense(64) → 10, Adam, 3 epochs | 60,000 train / 10,000 test (full dataset) | **test 86.43% (8,643/10,000), train 88.12% (52,873/60,000)**, 4,912 s |
| **CIFAR-10** (`benchmarks/run_cifar10_full.py`) | CNN Conv2D(8, 3×3) → Pool → Dense(64) → 10, Adam, 3 epochs, flip augmentation | 50,000 train / 10,000 test (full dataset, 32×32×3 downscaled to 16×16×3) | **test 52.18% (5,218/10,000), train 53.32% (26,660/50,000)**, 7,897 s — strongest class: ship 84.1%; weakest: dog 20.2% (mostly confused with cat) |

### Sequence learning

| Problem | Architecture | Result (measured) |
|---|---|---|
| **4-bit parity** | RNN (hidden 8) + Dense head, BCE, 1,200 full-batch epochs, lr 1.0 | **16/16 correct**, mean loss < 0.2 |

### Generative models — a GPT and a GAN

| Model | Architecture | Result (measured) |
|---|---|---|
| **Tiny GPT** (`src/gpt.py`, `benchmarks/run_gpt.py`, `benchmarks/run_gpt_300.py`) | Char-level Transformer, 2 layers, n_embd 64, 4 heads, block 64, vocab 61, **107,453 params**, Adam lr 0.004, 300 steps (~2 h 7 m) | Train loss **4.5294 → 2.4195**, val loss **4.6256 → 2.4438** on a 160 KB Tiny Shakespeare excerpt (public domain). Samples are clearly better than the 30-step run — real words and Shakespeare-like fragments appear — but still mostly garbled, and greedy decoding repeats itself ("thar thar thar"). Honest, not hidden. |
| **Vanilla GAN** (`src/gan.py`, `benchmarks/run_gan_resumable.py`) | Generator 100 → 256 → 784, Discriminator 784 → 256 → 1, **428,561 params**, Adam lr_g 3e-4 / lr_d 1e-4, g_steps 3, label smoothing 0.1, 12 epochs on 2,000 MNIST images (~2 h 40 m training) | D loss **1.5644 → 0.7329**, G loss **0.1059 → 0.6973**, D(real) **0.816**, D(fake) **0.685** — **85% of generated images fool the discriminator** (was 44% after the old 10-epoch run on 300 images). Equilibrium reached, but the samples are mode-collapsed bright-noise textures with no recognisable digit — fooling the discriminator is not the same as learning digits. A 3-config search (baseline / A / B) picked these balance knobs; the next lever is architectural / diversity, not more epochs. Re-verified from the saved weights (`tools/verify_gan.py`: D(real) exact, fool 86% on a fresh noise draw). Sample images are saved as ASCII art in `examples/gan_samples_final.txt`. The generator also runs in the browser: `demo/gan.html` fetches the real trained weights from [Hugging Face](https://huggingface.co/Abhi-yadav1/gan-mnist) and generates live, with the mode-collapse caveat stated on the page. |

The GPT also runs in the browser: `demo/gpt.html` ships the real
trained weights (`demo/gpt_weights.js`, re-exported from the 300-step
model) and generates text live, verified with Node
(`tools/verify_gpt_demo.py`: logits match the Python model to
1.3e-15, greedy 20-token continuation identical).

### Optimizers — measured on an ill-conditioned bowl

`f(w) = (w₀−3)² + 100·(w₁+2)²`, real `Dense(2,1)` layer, start (0,0):

| Optimizer | Loss after 300 steps | Steps to loss < 1e-4 |
|---|---|---|
| SGD lr=0.005 | 0.0216 | 568 |
| **Adam lr=0.1** | **3.1e-12** | **82** |
| **RMSprop lr=0.05** | **0.0** | **83** |
| AdamW lr=0.1, wd=0.01 | 0.00367 | — |
| Muon lr=0.05 (best) | 1.30 | 380 |

(SGD at lr=0.01 oscillates at loss ~400 and lr=0.05 diverges — the
bowl is what makes the adaptive win measurable. XOR end-to-end with
Adam lr=0.05 reaches 100% in 500 epochs, loss 0.0085.)

**AdamW and Muon are included, and the verdict is honest: Muon does
not beat Adam on small tasks.** On the bowl, Muon's best run needs
380 steps to Adam's 82; on XOR, Muon needs 454 epochs (lr 0.1) to
Adam's 300. Muon (Newton–Schulz orthogonalization) is implemented by
no from-scratch tutorial we could find, so it is here as a genuine
differentiator — with its real numbers, not a sales pitch. Full
results in `benchmarks/optimizer_results.json`.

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

### Autograd engine (`src/autograd.py`)
A micrograd-style reverse-mode autograd engine: a `Value` type with
add/sub/mul/div/pow, exp/log, tanh/ReLU/sigmoid, a `backward()` pass
via topological sort, a `Tensor` wrapper, and a small MLP built on top
of it. Gradient checks against finite differences agree to a max
error of **2.1e-10**, and the autograd MLP solves XOR at **100%**.
This is the one piece every famous from-scratch project has that we
were missing — now it is here, in 264 lines.

### Optimizers & training (`src/optimizers.py`, `src/checkpoint.py`)
- **Adam** (bias-corrected moments) and **RMSprop**, plus plain SGD.
- **AdamW** (decoupled weight decay) and **Muon** (Newton–Schulz
  orthogonalization) — see the measured verdict above.
- **LR schedules** — step decay and cosine annealing (with warm
  restarts).
- **Gradient clipping** by global norm, and **early stopping** with
  patience / min-delta, reporting the best epoch.
- **Save / load to JSON** — architecture + weights in a human-readable
  file. Roundtrips are **bit-identical (diff 0.0)** for every layer
  type in the project, including BatchNorm running stats, Dropout's
  mode flag, and full Transformer blocks. Corrupt files raise a clear
  error instead of loading silently.

### Generative models (`src/gpt.py`, `src/gan.py`)
- **GPT** — character tokenizer, a 2-layer Transformer language
  model, training loop, and sampling (greedy / temperature).
  107,453 parameters, trained on Tiny Shakespeare.
- **GAN** — vanilla generator/discriminator pair with BCE loss,
  trained on MNIST.

### Speed — stdlib-only tricks + an optional C tier
- **`src/fastmath.py`** — flat `array('d')` matmul + im2col
  convolution, bit-identical results (max diff ~1e-13). Measured
  on this machine: MLP step **2.32× faster** (4.3 ms → 1.8 ms),
  convolution **1.56× faster**. No dependencies, no behaviour change.
- **`src/accel/`** — an optional, hand-written C99 matmul (via
  ctypes) with a build script (`build.sh`). Pure Python stays the
  default reference; the C tier is clearly labelled optional, and
  every test passes both ways. Measured speedups vary with machine
  load: **~40–105×** on 200×200 matmul, **~65–106×** on 500×500.
  A single tiny MLP step is only ~1.3× faster — ctypes overhead
  dominates at that size, and the README says so. The `.so` is a
  build artifact, never committed. The algorithm is ours, the C is
  ours — still from scratch.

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
| Adam / RMSprop / schedules | ❌ | ✅ + clipping + early stopping + AdamW + Muon |
| Model save / load | ❌ | ✅ JSON, bit-identical roundtrip |
| Autograd engine | ❌ (except micrograd) | ✅ `Value` + `backward()`, max grad-check error 2.1e-10 |
| GPT text generation | ❌ | ✅ 107k-param char GPT, train loss 2.42, val loss 2.44 (300 steps), browser demo |
| GAN | ❌ | ✅ vanilla GAN, equilibrium reached (85% fool rate) but samples mode-collapsed — no digits yet, honest verdict |
| More datasets | ❌ | ✅ Fashion-MNIST 86.43%, CIFAR-10 52.18% (full datasets, measured) |
| C accelerator | ❌ | ✅ optional hand-written C matmul, ~40–105× |
| Real benchmarks | ❌ | ✅ MNIST MLP 96.31%, CNN 98.17% (full 10,000-image test set, measured) |
| Tests | few | **288, all passing, incl. gradient checks** |
| Browser demo | ❌ | ✅ XOR visualizer + handwritten-digit canvas + GPT text demo |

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

# More datasets (full runs — pure Python is slow, see the caveats)
# NOTE: run_fashion.py defaults to a subset; the full run needs the
# flags below. Smoke runs (--quick, or smaller --train-n) print their
# results but never overwrite the shipped models or results files —
# only a full run with default settings saves. (A smoke run once wiped
# the shipped 96.31% MNIST model; the guard exists so it cannot
# happen again.)
python3 benchmarks/run_fashion.py --mlp-train-n 60000 --cnn-train-n 60000 --test-n 10000  # Fashion-MNIST MLP + CNN,
                                        # full 60,000 / 10,000 (~2.5 h)
python3 benchmarks/run_fashion.py --quick  # smoke run (fast, nothing saved)
python3 benchmarks/run_cifar10_full.py  # CIFAR-10 CNN, full 50,000 /
                                        # 10,000 (~2.5 h; needs numpy
                                        # importable ONLY to unpickle the
                                        # official batches; no numpy code
                                        # runs in the model)
python3 benchmarks/run_cifar10.py       # subset version (2,000 / 500),
                                        # kept for quick smoke runs

# Generative models
python3 benchmarks/run_gpt.py           # tiny GPT, 30 steps
python3 benchmarks/run_gpt_300.py       # tiny GPT, 300 steps (~2 h)
python3 benchmarks/run_gan.py           # vanilla GAN, 10 epochs on
                                        # 300 MNIST images (~25 min)
python3 benchmarks/run_gan_resumable.py # vanilla GAN, resumable:
                                        # 12 epochs on 2,000 images
                                        # (~2 h 40 m training)

# Verify the demo GPT weights against the Python model
python3 tools/verify_gpt_demo.py       # JS vs Python logits (1.3e-15)

# Verify the demo GAN weights against the Python model (JS vs Python:
# pixels exact, D scores identical on fixed noise)
python3 tests/test_demo_gan.py         # also checks demo/gan.html

# Re-verify the final GAN from its saved weights (no retraining)
python3 tools/verify_gan.py           # D(real) exact, fool rate,
                                        # mode-collapse check

# Optional C accelerator (pure Python stays the default)
bash src/accel/build.sh                 # builds src/accel/_matmul.so
python3 benchmarks/accel_bench.py       # measure the speedup yourself

# Run the test suite (288 tests)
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
  CNN (Conv2D + pooling + Dense, trained on 32,570 augmented MNIST
  examples) classifies it live, with top-3 probabilities and a 14×14
  preview of what the network actually sees.
- **Tiny GPT** (`demo/gpt.html`) — the 107,453-parameter Transformer
  from `src/gpt.py`, with its real trained weights, generating text
  live in your browser. Samples are weak after only 30 training
  steps — the page says so.
- **Vanilla GAN** (`demo/gan.html`) — the generator from `src/gan.py`,
  generating 28&times;28 images live in your browser with its real
  trained weights, fetched at runtime from
  [Hugging Face](https://huggingface.co/Abhi-yadav1/gan-mnist) (the
  9.4 MB weights file is not in this repo). The page states the honest
  caveat: the generator is mode-collapsed and draws bright noise, not
  digits — it fools the discriminator 85% of the time without learning
  digit shapes.

The JS was verified with Node: `node --check` passes on every JS file,
the digit model's JS predictions match the Python model on the 20
check vectors (see `tools/verify_digit_model.js`), the XOR trainer
reaches 100% on seed 42 (loss 0.000468) and on 10/10 tested seeds, and
every DOM id the scripts reference exists in the page. The demo was
also opened in a real browser: the XOR visualizer worked perfectly,
and live tests caught real defects in the old MLP demo model (a
hand-drawn 7 read as 3 at 99.6%, then 4 and 8 read as 5, then 0/6
on a final test) that the CNN model replaced — the CNN first scored
2/5 live (4→3, 6→8, 3→8), which exposed the real culprit: a
preprocessing bug in the page itself, where the 28×28 normalization
grid was filled black and the input formula turned the border around
every digit into ink. After that one-line fix the live re-test
passed **5/5**: 4 at 99.4%, 8 at 99.5%, 6 at 99.9%, 3 and 7 at
100.0%. Hand-drawn digits still differ from MNIST digits, so live
accuracy will be below the 96.87–97.02% full-test figures — five
digits is a small sample, but every previously failing shape now
passes.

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
│   ├── autograd.py      # micrograd-style Value + backward(),
│   │                    # Tensor wrapper, MLP on top
│   ├── gpt.py           # char GPT: tokenizer, 2-layer Transformer
│   │                    # LM, training loop, sampling
│   ├── gan.py           # vanilla GAN (generator + discriminator)
│   ├── fastmath.py      # flat-array matmul + im2col (stdlib-only
│   │                    # speed, bit-identical results)
│   ├── accel/           # optional hand-written C99 matmul
│   │                    # (build.sh, matmul.c; .so is a build artifact)
│   ├── optimizers.py    # SGD, Adam, RMSprop, AdamW, Muon,
│   │                    # LR schedules, gradient clipping, early stopping
│   ├── checkpoint.py    # save / load models as JSON
│   └── train.py         # training loop + XOR and Iris experiments
├── data/
│   ├── iris.csv         # the real Iris dataset (150 rows, R. A. Fisher
│   │                    # 1936, public domain; copy from seaborn-data)
│   ├── mnist.npz        # MNIST, downloaded once by the benchmark scripts
│   │                    # (11.5 MB, not needed to run the core examples)
│   ├── mnist_model.json # trained MLP weights (96.31% test, full 10k)
│   ├── cnn_model.json   # trained CNN weights (98.17% test, full 10k)
│   ├── fashion_mlp_model.json # Fashion MLP weights (84.85% test, full 10k)
│   ├── fashion_cnn_model.json # Fashion CNN weights (86.43% test, full 10k)
│   ├── cifar10_model.json # CIFAR-10 CNN weights (52.18% test, full 10k)
│   ├── gpt_model.json   # trained GPT weights, 30 steps (107,453 params)
│   ├── gpt_model_300.json # trained GPT weights, 300 steps (val 2.44)
│   └── tiny_shakespeare.txt # Tiny Shakespeare excerpt (public domain)
├── benchmarks/
│   ├── run_mnist.py       # MLP on MNIST, reproducible, seeded
│   ├── mnist_results.json # full results: confusion matrix, per-class
│   ├── run_cnn.py         # tiny CNN on MNIST, reproducible, seeded
│   ├── cnn_results.json   # full results + MLP comparison
│   ├── run_fashion.py     # Fashion-MNIST MLP + CNN (full 60k/10k)
│   ├── fashion_results.json
│   ├── run_cifar10.py     # CIFAR-10 CNN, subset version (2,000/500)
│   ├── run_cifar10_full.py # CIFAR-10 CNN, full 50,000/10,000
│   ├── cifar10_results.json
│   ├── run_gpt.py         # tiny GPT training, 30 steps
│   ├── run_gpt_300.py     # tiny GPT training, 300 steps
│   ├── gpt_results.json
│   ├── run_gan.py         # vanilla GAN training, 10 epochs
│   ├── run_gan_resumable.py # vanilla GAN, resumable checkpoints
│   │                        # (12 epochs on 2,000 images)
│   ├── gan_results.json
│   ├── gan_final.json       # final 12-epoch run (main result)
│   ├── gan_config_baseline.json  # config search: baseline / A / B
│   ├── gan_config_A.json
│   ├── gan_config_B.json
│   ├── run_optimizers.py  # Adam / AdamW / Muon comparison
│   ├── optimizer_results.json
│   ├── speed_bench.py     # fastmath speedup measurement
│   └── accel_bench.py     # C accelerator speedup measurement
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
│   ├── eval_mouse_style.js      # scores the mouse-style set through
│   │                            # the real JS digit pipeline (node)
│   ├── eval_cnn_mouse_style.js  # same, for the CNN demo model
│   ├── verify_all_digits.js     # canvas bbox transform shared by
│   │                            # the JS digit evaluators
│   ├── mouse_style_test.py      # Python scorer for the mouse-style
│   │                            # sets (the suite runs the JS one too)
│   ├── synth_digits.py          # synthetic mouse-style digit generator
│   ├── mouse_style_vectors.json # 300 synthetic stroke digits
│   ├── mouse_style_heldout_vectors.json # 500 held-out stroke digits
│   ├── cnn_digit_check_vectors.json # 20 vectors for the JS↔Python
│   │                            # CNN forward check
│   ├── digit_all_digits_vectors.json # check vectors for the old
│   │                            # MLP demo model
│   ├── digit_full_test.json     # full-test JS results for the old
│   │                            # MLP demo model: raw 92.46%,
│   │                            # canvas 92.50% (10,000 images each)
│   ├── cnn_digit_full_test.json # full-test JS results for the CNN
│   │                            # demo model: raw 96.87%,
│   │                            # canvas 97.02% (10,000 images each)
│   ├── export_cnn_digit_model.py # trains the CNN demo model,
│   │                            # exports weights to
│   │                            # demo/cnn_digit_weights.js
│   ├── eval_cnn_digits.js       # scores the JS CNN digit model
│   │                            # on a vector file, headlessly
│   ├── export_gpt_weights.py # GPT weights -> demo/gpt_weights.js
│   │                            # (full format: weights + GPT_CHARS +
│   │                            # num_parameters + window wrapper)
│   ├── verify_gpt_js.js     # Node check: demo weights == Python model
│   ├── verify_gpt_demo.py   # JS vs Python GPT logits (1.3e-15) +
│   │                            # greedy continuation check
│   ├── gpt_demo_check.js    # Node side of the GPT demo logits check
│   ├── verify_new_models.py # re-verifies Fashion MLP/CNN, CIFAR CNN
│   │                            # and GPT from saved weights on the
│   │                            # full test sets
│   ├── verify_gan.py        # re-verifies the final GAN from its
│   │                            # saved weights (D(real) exact, fool
│   │                            # rate + mode-collapse check)
│   ├── gan_demo_check.js    # Node side of the GAN demo check
│   │                            # (JS vs Python pixels + D scores)
│   └── verify_full_models.py    # re-verifies the MLP + CNN from
│                                # their saved weights on the full
│                                # 10,000-image test set
├── research/
│   └── RESEARCH.md      # deep research: how this project compares to
│                        # the world's best from-scratch implementations,
│                        # with sources for every claim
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
│   ├── test_optimizers2.py  # AdamW / Muon
│   ├── test_autograd.py     # autograd gradient checks, XOR 100%
│   ├── test_gpt.py          # GPT forward, sampling, loss decrease
│   ├── test_gan.py          # GAN losses, parameter counts,
│   │                        # saved-weights re-verification
│   ├── test_gan_resume.py   # resumable GAN training: bit-identical
│   │                        # resume (2 tests)
│   ├── test_demo_gan.py     # GAN demo page + JS port vs Python
│   ├── test_datasets.py     # Fashion-MNIST / CIFAR-10 loaders
│   ├── test_digit_demo.py   # digit demo model accuracy + JS checks
│   ├── test_cnn_digit.py    # CNN demo model: forward vs Python,
│   │                        # full-test + mouse-style accuracy
│   ├── test_fastmath.py     # flat matmul / im2col equivalence + speed
│   ├── test_accel.py        # C accelerator (skipped without .so)
│   ├── test_checkpoint.py   # save / load roundtrip, corruption errors
│   ├── test_new_models.py   # full-run models: Fashion/CIFAR weight
│   │                        # files, CIFAR compact loader, GPT JS
│   │                        # exporter format
│   ├── test_save_guard.py   # --quick / subset runs must never
│   │                        # overwrite the shipped full-run models
│   │                        # + results (regression test for a real
│   │                        # incident: a smoke run once wiped the
│   │                        # 96.31% MNIST model)
│   └── run_tests.py         # run the whole suite (288 tests)
├── examples/
│   ├── xor_example.py       # train XOR, print predictions + weights
│   ├── iris_example.py      # train Iris, print accuracy + confusion
│   ├── gan_samples.txt      # GAN samples as ASCII art (honest: blobs)
│   └── gan_samples_final.txt # final 12-epoch GAN samples (honest:
│                             # mode-collapsed bright textures,
│                             # no recognisable digit)
├── demo/
│   ├── index.html      # the demo page (XOR + draw-a-digit)
│   ├── gpt.html        # tiny GPT text-generation demo
│   ├── gpt.js          # GPT inference in JavaScript
│   ├── gpt_weights.js  # trained GPT weights (exported, 300-step model;
│   │                    # 30-step weights kept locally at
│   │                    # gpt_weights.js.bak30 — local backup, not in the repo)
│   ├── nn.js           # the XOR network in JavaScript
│   ├── script.js       # XOR canvas UI
│   ├── digit.js        # digit canvas UI + JS inference (CNN)
│   ├── cnn_digit.js    # CNN forward pass in JavaScript
│   ├── cnn_digit_weights.js # trained CNN demo weights (exported)
│   ├── gan.html        # vanilla GAN demo (weights fetched from
│   │                    # Hugging Face at runtime)
│   ├── gan.js          # GAN generator + discriminator in JavaScript
│   └── digit_weights.js # old MLP demo weights (kept, no longer
│                        # used by the canvas)
└── README.md
```

## Design notes & honest caveats

- **Reproducibility:** every run uses a fixed seed (42) unless you
  pass another one, so the numbers above are exactly reproducible.
  The MNIST and CNN models were independently re-verified from the
  saved weight files (MLP 96.31%, CNN 98.17% — exact matches on the
  full 10,000-image test set; see `tools/verify_full_models.py`).
  The Fashion (MLP 84.85%, CNN 86.43%), CIFAR (52.18%) and GPT
  (val loss 2.4438) models were re-verified the same way from their
  saved weights (`tools/verify_new_models.py`); the GPT demo weights
  were additionally checked in Node against the Python model
  (`tools/verify_gpt_demo.py`: logits 1.3e-15, greedy identical).
  The digit demo model was measured the same way in JavaScript
  (`tools/measure_digit_full.py` + `tools/eval_js_digits.js`):
  96.87% raw / 97.02% canvas-transformed on the full test set.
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
- **Generative models are honestly weak.** The GPT trained for 300
  steps — its samples now contain real words and Shakespeare-like
  fragments, but are still mostly garbled, and greedy decoding
  repeats itself. The GAN was retrained for 12 epochs on 2,000
  images after a 3-config balance search, and reached near-equilibrium
  (D loss 0.7329, G loss 0.6973, 85% of generated images fool the
  discriminator) — but its samples are mode-collapsed bright-noise
  textures with no recognisable digit, so the score is not the
  story. Both are real, measured, and labelled as what they are: a
  working start, not a finished generator. More data (and, for the
  GAN, architectural / diversity changes rather than more epochs)
  would fix both; pure-Python speed is what limits them here.
- **CIFAR-10's loader needs NumPy importable** — only to unpickle
  the official batches (they store images as NumPy arrays). The
  arrays are converted to plain Python lists immediately, and no
  NumPy code runs in the model, training, or evaluation. Everything
  else in this project is standard library only.
- **C accelerator speedups vary with machine load.** Matmul
  speedups of ~40–105× (200×200) and ~65–106× (500×500) were
  measured on different runs of the same machine; a single tiny
  MLP step gains only ~1.3×. Run `benchmarks/accel_bench.py`
  yourself — it prints the numbers for your machine.

## License

MIT — see [LICENSE](LICENSE). Free to use, copy, modify and share;
keep the copyright notice.
