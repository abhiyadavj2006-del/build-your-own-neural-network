# Research: How to Leave No Limitations in `build-your-own-neural-network`

> **Historical note (added 2026-12-21):** This is the original 2 Dec 2026 research note; its numbers describe that date, not today.
> For the current state, see the README and the model registry.
> Jo kaam neeche present tense me "gap / in progress / not yet"
> likha hai, woh 2 Dec 2026 ki haalat thi. Uske baad woh kaam
> poora ho chuka hai: full 60k MNIST run, CIFAR-10, Fashion-MNIST,
> EMNIST Letters, char-GPT (15,000 steps, val 1.6178), GAN v6
> (readable digits, independent MLP 97.0% / CNN 96.2%), autograd,
> C accelerator aur live browser demo (https://abhiyadav.cv/demo/)
> sab ho chuke hain — current numbers README me hain, is file ke
> present-tense daave aaj ke daave NAHI hain.

Date: 2026-12-02. Researcher note: every factual claim below comes from a source
actually read during this research (URLs in §7). Numbers attributed to other
projects are their authors' own reported numbers, not ours. Where a source is a
content-farm style page (notably johal.in), that is flagged and its numbers are
treated as low-confidence.

## Our position then (verified 2026-12-02; historical, aaj ki haalat nahi)

Pure Python, standard library only — no NumPy, no PyTorch, no scikit-learn.
130/130 tests pass. Measured: XOR 100%, Iris test 100% (30/30), MNIST MLP
91.90% (5k/1k subset), MNIST CNN 95.20% (2k/500 subset), 4-bit parity 16/16.
Layers: Dense, Conv2D, MaxPool2D, BatchNorm, Dropout, ResidualBlock, RNNCell,
LSTMCell, LayerNorm, MultiHeadAttention, TransformerEncoderBlock. Optimizers:
SGD, Adam, RMSprop + step/cosine schedules, gradient clipping, early stopping,
JSON checkpoints (bit-identical roundtrips). Browser demo: XOR visualizer +
handwritten-digit canvas (JS port verified via Node only, not a real browser
yet). Full 60k MNIST run was in progress separately then (baad me
poora ho gaya). Known limits then: pure Python
is slow (~4.3 ms/sample MLP, ~8.5 ms/sample CNN); images downscaled to 14×14;
small models only; MNIST only; no CIFAR-10; no ResNet/GAN/seq2seq; no GPU;
demo untested in a real browser.

## 1. The competitive landscape — what the world's best cover

### 1.1 Karpathy's ladder (the gold standard for "from scratch")

- **micrograd** (https://github.com/karpathy/micrograd) — a tiny scalar-valued
  autograd engine (~100 lines) plus a small NN library (~50 lines), PyTorch-like
  API. Trains a 2-layer MLP binary classifier on the moon dataset with SGD and
  an SVM-style max-margin loss. That is ALL it does: no CNN, no RNN, no
  Transformer, no MNIST benchmark, no optimizer beyond SGD. Its power is
  conceptual minimalism, not breadth. Its tests use PyTorch as a gradient
  reference. Our project already exceeds micrograd on every axis except one:
  **we have no general autograd engine** — every layer hand-writes its own
  backward pass. Adding one is the single most Karpathy-shaped gap.
- **microgpt** (https://karpathy.ai/microgpt.html) — published 12 Feb 2026 by
  Karpathy: a complete GPT-2-style transformer in **199 lines, zero
  dependencies** (imports only `os`, `math`, `random`). Downloads 32,033 names,
  character-tokenizes them, builds a 4,192-parameter GPT (1 layer, n_embd 16,
  4 heads, block size 16), trains 1,000 Adam steps, loss 3.3 → 2.37, samples
  new names, runs in ~1 minute on a MacBook. Its docstring: "The most atomic
  way to train and run inference for a GPT in pure, dependency-free Python.
  This file is the complete algorithm. Everything else is just efficiency."
  Gap for us: **we have a TransformerEncoderBlock but no end-to-end GPT** —
  no tokenizer, no causal language-model training loop, no text generation.
  A tiny Shakespeare GPT built on our own blocks is the highest-profile gap.
- **nanoGPT** (https://github.com/karpathy/nanoGPT) — ~300-line `model.py` +
  ~300-line `train.py`; reproduces GPT-2 (124M) on OpenWebText on a single
  8×A100 node in ~4 days, val loss ≈ 2.85. Baby GPT on Shakespeare:
  6 layers, 6 heads, 384 channels, context 256, best val loss 1.4697, ~3 min
  on one A100. **Uses PyTorch + NumPy** — not from-scratch in our sense.
  (48,000+ GitHub stars, per its own skill page.) Now marked deprecated in
  favour of nanochat. Lesson: the *benchmark to quote* for a tiny Shakespeare
  GPT is val loss ≈ 1.47 (6-layer, 384-dim, GPU). A pure-Python version will
  be far smaller/slower; the honest target is a small char-GPT with measured
  val loss and real samples, not parity with nanoGPT.

### 1.2 tinygrad (https://github.com/tinygrad/tinygrad — via skillhub/johal.in summaries)

A minimalist deep-learning framework in ~1,000 lines of pure Python, built
around lazy tensors, a UOp graph IR, a scheduler/JIT compiler and device
abstraction (CPU/GPU/LLVM/Metal/CUDA). Modules: Linear, Conv2d, BatchNorm,
LayerNorm, RMSNorm, Embedding, GroupNorm, LSTMCell. Optimizers: SGD, Adam,
**AdamW, LARS, LAMB, Muon**. Ships MNIST examples and JIT compilation.
What it has that we don't: a **tensor/autograd abstraction** (so new ops
don't need hand-written backward), **AdamW/LARS/LAMB/Muon**, GPU backends,
JIT. What we have that it doesn't: a strict stdlib-only, no-dependency
claim (tinygrad is pure Python too, but it is a *framework*, not a
from-scratch teaching repo — and it is far harder to read end-to-end).
Gap for us: **AdamW** (trivial: Adam + decoupled weight decay) and **Muon**
(2024–25 optimizer, a genuine differentiator — no from-scratch tutorial
implements it yet, as far as this research found).

### 1.3 ML-From-Scratch — eriklindernoren (https://github.com/eriklindernoren/ML-From-Scratch)

The most-starred "from scratch" collection. **Uses NumPy throughout** — that
is the key difference from us. Breadth is its weapon: linear/logistic
regression, trees, CNN, **GAN (1,489,936-param generator)**, Deep Q-Network
(CartPole), RBM, DBSCAN, neuroevolution, genetic algorithms. Reported
benchmarks (their README, per ramdi.fr review): CNN **0.987 accuracy on a
digit dataset**, neuroevolution **96.7% on MNIST after 3,000 generations**.
Gaps for us: **GAN, DQN reinforcement learning, autoencoder/RBM** — whole
domains we don't touch. All are feasible in pure Python at small scale.

### 1.4 TzurSoffer/Neural-Networks-From-Scratch (https://github.com/TzurSoffer/Neural-Networks-From-Scratch)

Read directly (3 stars, 45 commits, created 2025-06-05). Pure Python AND
pure C++ engines, no NumPy/PyTorch/TensorFlow. One demo: a shape classifier
(square vs not-square) with a Hilbert-curve image mapping, 1024-feature
input, 32-neuron hidden layer. Claims **21× speedup** from the C++ engine.
Includes hand-written derivative proofs (images) for activations, losses and
neurons. What it proves: **a hand-written C/C++ accelerator tier is accepted
as "100% from scratch" by the community** — the author markets the project
exactly that way while shipping a C++ engine. It has no CNN/RNN/Transformer,
no MNIST, no optimizer beyond gradient descent. Our breadth already dwarfs
it; the lesson is the *precedent* for the C-accelerator option (§3.5).

### 1.5 QuackNet (https://pypi.org/project/QuackNet/0.1.1/)

A pure-Python deep-learning library (NumPy used for vectorisation). Dense,
Conv, Max/Average/GlobalAverage pooling, activations, Adam etc. Benchmark
(their PyPI page): MNIST MLP 784→128→64→10, 10 epochs — **QuackNet 96.26%,
PyTorch 93.58%, TensorFlow 94.88%** (authors note the gap is likely init /
shuffling noise). Lesson: **a 784→128→64→10 MLP on full 28×28 MNIST at
~96% is the published bar for a from-scratch MLP** — our 91.90% is on
14×14 downscaled images and a 5k subset. Going full-resolution + full data
should close most of that gap; target ≥95% MLP, ≥98% CNN.

### 1.6 WriteRHand (https://github.com/TranTrinhNhan1/WriteRHand — via Hugging Face model card)

A university Pattern Recognition course project: mathematical core
implemented from scratch in **NumPy** (PyTorch only as a tensor library —
no autograd, no nn.Module, no F.conv2d). Six classifiers on MNIST,
Fashion-MNIST and EMNIST-Digits, with a hand-written **im2col**
convolution. Measured on CPU (i7-13620H), test reported once from a
50k/10k/10k split (seed 42): **MNIST MLP 98.24% test, CNN 98.80% test
(143 s fit); Fashion-MNIST models also measured**. This is the best
methodological template found: validation-split tuning, test evaluated
once, per-class metrics, latency reported. Lesson: **98.80% CNN on MNIST
is what a careful from-scratch CNN reaches** — our 95.20% (14×14, 500
test images) has ~3.5 points of headroom from resolution + data + depth.

### 1.7 Deep-Learning-From-Scratch — Mohammad Norizadeh Cherloo (https://github.com/Mohammad-Norizadeh-Cherloo/Deep-Learning-From-Scratch)

Manual math derivations + hand-written forward/backward for MLP, CNN, RNN,
**LSTM and GRU**, followed by PyTorch implementations. Note: **GRU is the
one recurrent cell we lack** (we have RNN + LSTM). Transformers listed as
"coming soon" there — we already have them, which is an edge.

### 1.8 yusiwen/dl-from-scratch (https://huggingface.co/yusiwen/dl-from-scratch)

PyTorch-based breadth showcase: ResNet-18/34/50, MobileNet, ViT, BERT, GPT,
DDPM diffusion, BYOL, GCN, autoencoder. Not pure-Python — but it defines
the *breadth frontier*: the models a "complete" from-scratch collection
eventually covers. Realistic pure-Python subset: ResNet-style blocks
(we have ResidualBlock), ViT (patch embedding + our Transformer block),
autoencoder, BERT-style masked-language modelling on tiny text (too heavy
in pure Python — P2/skip with reasoning), DDPM (skip — needs GPU-scale
compute; honest P2).

### 1.9 The IVUS 2025 pure-Python paper (https://mygithub.libinneed.workers.dev/Mondonno/nns/raw/refs/heads/main/article/main.pdf)

A peer-reviewed-style writeup of a pure-Python NN library (dense, conv,
pooling, serialization, MNIST IDX parser). It validates a CNN on a subset
and a full-dataset softmax baseline. Its own conclusion: the system is "not
positioned as a high-performance alternative to industrial frameworks, but
rather as a transparent environment for understanding how neural networks
operate internally." That framing is exactly the honest positioning we
should keep — and beat on breadth.

## 2. Comparison table — us vs the best

| Feature | micrograd | microgpt | nanoGPT | tinygrad | ML-From-Scratch | TzurSoffer | QuackNet | WriteRHand | **Ours** |
|---|---|---|---|---|---|---|---|---|---|
| Stdlib-only (no NumPy/torch) | ✅ | ✅ | ❌ torch | ✅* | ❌ NumPy | ✅ (+C++) | ❌ NumPy | ❌ NumPy | ✅ |
| Autograd engine | ✅ scalar | ✅ scalar | ❌ | ✅ tensor | ❌ | ❌ | ❌ | ❌ | ❌ **GAP** |
| MLP + backprop | ✅ | — | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| CNN | ❌ | ❌ | ❌ | ✅ | ✅ 98.7% | ❌ | ✅ | ✅ 98.80% | ✅ 95.2% subset |
| RNN / LSTM / GRU | ❌ | ❌ | ❌ | LSTM only | ❌ | ❌ | ❌ | ❌ | ✅ RNN+LSTM (no GRU) |
| Transformer / attention | ❌ | ✅ GPT | ✅ GPT | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ block, no GPT |
| End-to-end GPT / text gen | ❌ | ✅ names | ✅ Shakespeare | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ **GAP** |
| GAN | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ **GAP** |
| RL (DQN) | ❌ | ❌ | ❌ | ❌ | ✅ CartPole | ❌ | ❌ | ❌ | ❌ **GAP** |
| ResNet / deep CNN | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ ResidualBlock only |
| Adam / AdamW / Muon | SGD only | Adam | AdamW | ✅ all | ✅ | SGD only | ✅ | ✅ | ✅ Adam/RMSprop (no AdamW/Muon) |
| CIFAR-10 / Fashion-MNIST | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ Fashion | ❌ **GAP** |
| MNIST benchmark (full) | ❌ | ❌ | ❌ | ✅ | ✅ 98.7% CNN | ❌ | ✅ 96.26% MLP | ✅ 98.80% CNN | subset only |
| Browser demo | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ draw-a-shape | ❌ | ✅ live demo | ✅ XOR + digit canvas |
| Tests incl. gradient checks | ✅ | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ✅ | ✅ 130 |
| Save/load checkpoints | ❌ | ❌ | ✅ | ✅ | ❌ | ✅ JSON | ✅ | ❌ | ✅ JSON bit-identical |

\* tinygrad is pure Python but a framework with backends, not a teaching repo.
**Net assessment:** no other project combines stdlib-only strictness with
CNN + RNN + LSTM + Transformer + Adam + real MNIST benchmarks + a browser
demo. Our breadth is already the best in the strict-stdlib class. The gaps
that matter are: (1) no autograd engine, (2) no end-to-end GPT, (3) no GAN /
RL / CIFAR-10 / Fashion-MNIST, (4) MNIST numbers still on subsets and 14×14
images, (5) speed.

## 3. Speed without breaking "from scratch" — verdicts

Baseline: MLP ~4.3 ms/sample, CNN ~8.5 ms/sample (pure Python, CPython 3.12).

### 3.1 Zero-risk, stays 100% stdlib (do first)

| Idea | How | Honest speedup estimate | Verdict |
|---|---|---|---|
| Flat arrays (`array('d')` / flat lists) | Replace nested lists with one flat `array('d')` per tensor; index arithmetic `i*cols+j`. Contiguous memory, fewer pointer indirections, fewer Python objects. | 1.5–3× on matmul-heavy code (estimate; must measure — no source found that isolates this exact change) | ✅ DO. Stays stdlib. Keep list API as the readable reference; flat path as `src/fastmath.py`. |
| Loop reordering + transpose-B caching + local binding | In matmul, iterate `i,k,j` (not `i,j,k`) so B's row stays hot; pre-transpose B once; bind `append`/locals outside loops. Classic, zero-risk. | 1.3–2× (standard loop-tuning lore; measure) | ✅ DO. Pure code hygiene. |
| im2col for Conv2D | Rewrite convolution as one matmul over an unfolded patch matrix (the exact technique WriteRHand hand-implemented for its CNN). Reuses the optimised matmul path; fewer Python-level loops per output. | 2–4× on conv forward+backward (estimate from structure, not a measured source claim) | ✅ DO. Still pure Python, still from scratch. |
| Batch parallelism via `multiprocessing` | Split a mini-batch across processes (each computes forward+backward for its slice, gradients averaged). GIL-free because processes, stdlib only. | ~0.7× core count (e.g. ~2.5–3× on 4 cores) for batch work, minus pickling overhead; measure. | ✅ DO. Document CPU count. |
| Run on CPython 3.11+ | 3.11's specialising adaptive interpreter is ~25% faster than 3.10 on the pyperformance suite (multiple sources agree: engineersofai.com table; odbms.org interview with Diego Russo; pythoncodecrack.com: ~25% in 3.11, ~4–5% in 3.12, ~7% in 3.13, cumulative 3.10→3.14 ≈ 20–40%). 3.13 adds an experimental JIT (PEP 744, ~5–10% on some workloads) and a free-threaded build (3.13t, potentially >2× for multithreaded CPU-bound code). | ~25% free by moving 3.10→3.11; another ~5–10% per release after. | ✅ DO. Pin/document "Python 3.11+ recommended; 3.13+ best". Zero code change. |
| PyPy | Drop-in alternate interpreter; JIT compiles hot loops. Sources claim 2–7× on long-running pure-Python loops (johal.in — low-confidence source; treat as indicative, not measured). NumPy/C extensions don't work well under PyPy, which is irrelevant here since we use neither. | Estimate 2–5× on training loops; MUST measure empirically before claiming. | ✅ DO as documented option (`pypy3`). Zero code change. Verify the test suite passes under PyPy first. |

Combined realistic end-to-end estimate for 3.1 alone: **5–15×** (multiplicative
parts don't fully stack, hence the range, not a sum). That turns the ~20-min
full-MLP run into ~2–4 min and makes full 28×28 CNN training practical.

### 3.2 The big one — a hand-written C accelerator tier (optional, labelled)

| Idea | How | Measured precedents | Verdict |
|---|---|---|---|
| Own C extension (`src/_caccel/`, CPython C API, `setup.py` build) for matmul + conv + elementwise ops only; pure-Python fallback is the reference; both paths must pass the same tests. | Cython with typed memoryviews measured **163× on 200×200 matmul** and **210× on a rolling-sum microbenchmark** (engineersofai.com, same algorithm, same loops). A 2004 Pyrex talk measured **10.6–12.3×** on small (20–50) matrices (scribd.com/Pyrex, W. Stein). A Numba/Cython comparison (pythontutorials.net) measured Cython **85×**, Numba **100×**, NumPy **65×** on matmul vs pure Python. Mypyc claims 50–200× (johal.in — low confidence). | **50–200× on the matmul kernel; realistically 10–30× end-to-end training speedup** (matmul dominates but Python-side overhead remains). | ✅ DO as an **optional, clearly labelled** tier. Still honestly "from scratch": the algorithm is ours, the C is ours, the pure-Python implementation remains the default and the reference, and the README must say exactly that. Precedent: TzurSoffer markets a C++ hybrid engine as "100% from scratch" (21× claimed). Costs: a compile step, platform binaries, and the `.so` must never be committed to the repo (build on install). Keep `pip install -e .` optional; `python3 tests/run_tests.py` must pass with and without it. |

### 3.3 Rejected — would break the claim

- **NumPy**: the single most common thing every competitor uses. Adopting it
  would erase our differentiator and make us "just another NumPy tutorial".
  NO — not even as an optional backend (it would muddy the claim; the C tier
  is ours, NumPy is someone else's).
- **Cython / Numba / Mypyc**: third-party compilers. Same problem as NumPy,
  plus a build toolchain dependency. NO. (Hand-written C via the CPython C
  API is different: it is our code, stdlib toolchain only — `gcc` + stdlib
  headers.)
- **GPU (CUDA/Metal)**: physically impossible in stdlib-only Python. NO.
  State it honestly in the README (§6).
- **PyTorch/TensorFlow for "reference"**: micrograd uses PyTorch in its
  tests as a gradient reference. We already do better: finite-difference
  gradient checks need no framework. NO.

### 3.4 The single biggest speedup idea

**The hand-written C accelerator tier (§3.2): ~50–200× on the matmul kernel
(measured precedents above), realistically ~10–30× end-to-end training
speedup.** It is the only option that changes the order of magnitude, and it
is the only one that makes full 28×28 ResNet-style CIFAR-10 training
conceivable in this project. Biggest *free* idea (zero code change): **PyPy,
estimated 2–5×** — do that first, measure it, then do the C tier.

## 4. Architectures & benchmarks worth adding

| Addition | Feasibility in pure Python | Target (honest, sourced where possible) | Priority |
|---|---|---|---|
| Full 28×28 MNIST, full 60k/10k, deeper CNN (2×Conv+Pool, 32/64 filters) | Feasible once §3.1 lands; ~hours today, minutes with C tier | CNN **≥98%** (WriteRHand 98.80%, ML-From-Scratch 98.7%); MLP **≥95%** (QuackNet 96.26% on 784→128→64→10) | P0 |
| ResNet-8/ResNet-18-mini (stack existing ResidualBlock + BatchNorm) | Feasible on MNIST/Fashion; heavy on CIFAR-10 | MNIST ≥98.5%; CIFAR-10 subset 70–80% (see below) | P0 |
| Fashion-MNIST (drop-in MNIST replacement, same IDX format, 60k/10k, 28×28) | Same loader as MNIST; reuse everything | CNN **~90–92%** (their benchmark table: 2-conv nets 0.876–0.925; Keras CNN baseline 92%) | P0 |
| EMNIST Digits (240k train, 40k test, same format) | Same loader; bigger — subset or C tier | ~98%+ (their float MLP baseline 98.6% in the log-domain paper) | P1 |
| Character-level GPT on Tiny Shakespeare (1 MB text) using our TransformerEncoderBlock + new tokenizer + causal LM loop | Feasible at small scale (n_layer 2–4, n_embd 64–128, block 64–128); nanoGPT's baby-GPT val loss 1.4697 is the GPU reference for a 6-layer/384-dim model — ours will be smaller, so report val loss + samples honestly, don't chase 1.47 | Val loss measured + readable samples; microgpt's names task (loss 3.3→2.37, 4,192 params, ~1 min) is the realistic pure-Python reference point | P0 |
| Vanilla GAN on MNIST (Goodfellow 2014 pattern: G 100→256→784 tanh, D 784→256→1, BCE, Adam lr 2e-4 — the exact recipe in the Kaggle notebook read) | Feasible at 14×14 or 28×28, small epochs; needs LeakyReLU (new, trivial) + Tanh (have it) | Generated digit grid + training curve; qualitative + a simple metric (e.g. classifier-based score using our own CNN) | P0 |
| GRU cell | Trivial (LSTM minus one gate); Deep-Learning-From-Scratch covers it | Gradient check + parity/sequence task parity with LSTM | P1 |
| AdamW + Muon optimizers | AdamW trivial; Muon is a 2024–25 optimizer (Newton-Schulz orthogonalisation) — implementable in pure Python on small matrices | AdamW: match Adam on bowl + MNIST; Muon: report vs Adam on same task | P1 |
| Seq2seq / attention for text (copy task, tiny translation) | Feasible at toy scale with existing attention + LSTM | Toy task accuracy measured (e.g. copy/reverse 95%+) | P1 |
| DQN on CartPole (ML-From-Scratch precedent) | Very feasible: tiny state space, MLP Q-network, replay buffer, ε-greedy | Solved (avg reward ≥195/200 over 100 episodes, the standard CartPole solve criterion — cite Gym's threshold, don't invent) | P1 |
| Autoencoder (MNIST reconstruction) | Feasible; reuse Dense stack | Reconstruction MSE + sample grid | P1 |
| CIFAR-10 with ResNet-style CNN + augmentation (random crop/flip — the recipe that reaches 94% with ResNet-18 in the ml.harshithvarma.in lesson; a plain CNN stalls ~70%, a 2-layer MLP ~50%) | Heavy: 50k RGB 32×32 in pure Python. Realistic: subset (10k) + small ResNet, or C tier for full. Must report subset size honestly. | Subset target **70–80%**; full-run target 85%+ only with C tier | P1 |
| ViT (patch embedding + our Transformer block) on CIFAR-10/MNIST | Feasible on MNIST (patches of 14×14); CIFAR-10 heavy | MNIST ViT ~97%+; CIFAR-10 subset only | P2 |
| DDPM diffusion / BERT MLM | Not feasible at meaningful scale in pure Python; would be a demo of the idea only | Skip, or toy-scale with honest labelling | P2 (skip) |
| RBM / neuroevolution | Feasible but low impact vs the above | P2 | P2 |

What makes the benchmark table unbeatable: full-data MNIST (MLP + CNN +
ResNet) + Fashion-MNIST + EMNIST-Digits + CIFAR-10 subset + a GPT val-loss
row + a GAN sample grid — **no other stdlib-only project has more than two
of these**, and every number measured with seed, split, wall-clock and a
saved-weights re-verification, the way WriteRHand does it.

## 5. Demo & verification — how to make it bulletproof

What the best do: the standard production pattern is **train in Python,
export, run in the browser** — ONNX Runtime Web (Wasm/WebGPU backends) or
TensorFlow.js (WebGL/WebGPU/Wasm backends), per friendlyuser.github.io and
muhammadzubair.com. ONNX needs a torch/TF exporter, which we don't have and
won't add (it would break stdlib-only). Our hand-written JS port is the
correct from-scratch analogue — it is *more* on-brand than ONNX, not less.
What to do instead:

1. **Real-browser test (parent runs it):** open the Pages demo in a real
   browser, draw digits 0–9, screenshot the predictions, record per-digit
   results. That closes the last "not tested in a real browser" caveat.
2. **Automated headless smoke test:** add `tools/smoke_test_demo.js`
   (Node + a headless browser if available in the sandbox, else jsdom-free
   DOM stubs) that loads `demo/index.html`, asserts every canvas/button
   works, runs the JS inference on the 20 check vectors and asserts the
   20/20 match. Run it in CI-style on every change (document the command).
3. **Second demo — GPT text generator in the browser:** port the tiny
   Shakespeare GPT to JS the same way the digit model was ported
   (weights → `demo/gpt_weights.js`, forward pass in JS). A visitor types a
   seed and the page completes Shakespeare-style text live. Nothing else in
   the from-scratch world has this.
4. **Demo upgrades:** confusion-matrix heatmap on the demo page (from the
   saved results JSON), per-class accuracy bars, a "train live in the
   browser" button that trains the XOR net in JS (already exists — surface
   its loss curve), and a Fashion-MNIST clothing demo reusing the digit
   canvas.
5. **Verification discipline (copy WriteRHand):** tune on validation only,
   evaluate test once, record seed + split fingerprint + wall-clock +
   hardware in every results JSON, re-verify from saved weights, and publish
   a `benchmarks/REPRODUCE.md` with the exact commands. Add an
   `examples/verify_all.py` one-command script that re-checks every
   published number from the saved weights.

## 6. Honest limits — what is physically inherent, and how to say it

Inherent limits (cannot be engineered away inside stdlib-only Python):

- **Wall-clock vs GPU frameworks.** A GPU trains ResNet-18 on CIFAR-10 in
  ~22 min (pengzhao-ai.github.io reference run: 1,338 s on Apple M3 Max
  MPS); the same in pure Python would take days. The honest README line:
  *"This project trades speed for transparency. The algorithms are
  identical to the frameworks'; the runtime is not competitive with
  BLAS/CUDA. Every benchmark states its wall-clock time so the trade-off
  is visible — and the optional C accelerator (§3.2) closes part of the
  gap without changing a line of the Python."*
- **Model size.** Pure Python caps practical models at ~1M parameters
  (ML-From-Scratch's GAN generator is 1.49M params — in NumPy). State a
  parameter count for every model in the README.
- **Dataset scale.** Full CIFAR-10 / ImageNet-scale training is not
  realistic in pure Python; subsets + honest disclosure, or the C tier.
- **The 14×14 downscale** is a speed compromise, not a feature: the P0
  full-28×28 work removes it, and the README should say so.

Limits that are NOT inherent (fixable — these are the P0s): no autograd,
no GPT, subset-only MNIST numbers, untested demo, no Fashion/CIFAR-10.

## 7. Sources (every major claim above traces to one of these)

- https://github.com/karpathy/micrograd — scalar autograd ~100 lines, MLP,
  SGD, moon dataset; tests use PyTorch as gradient reference.
- https://karpathy.ai/microgpt.html — microgpt, 199 lines, zero deps,
  32,033 names, 4,192 params, loss 3.3→2.37, ~1 min on a MacBook, 12 Feb 2026.
- https://github.com/karpathy/nanoGPT — README: GPT-2 124M on OpenWebText,
  8×A100 ~4 days, val loss ≈2.85; Shakespeare baby GPT val loss 1.4697,
  ~3 min on one A100; 48,000+ stars (per skill page).
- https://www.skillhub.club/skills/av-skills-tinygrad-19de5d4098 and
  https://instagit.com/tinygrad/tinygrad/what-are-the-main-components-of-the-tinygrad-architecture/
  — tinygrad architecture, nn modules (Linear, Conv2d, BatchNorm, LayerNorm,
  RMSNorm, Embedding, GroupNorm, LSTMCell), optimizers (SGD, Adam, AdamW,
  LARS, LAMB, Muon), JIT, multi-backend.
- https://ramdi.fr/github-stars/ml-from-scratch-exploring-machine-learning-fundamentals-with-pure-python-and-numpy/
  — ML-From-Scratch review: NumPy-only, CNN 0.987 on digits, GAN generator
  1,489,936 params, neuroevolution 96.7% MNIST after 3,000 generations, DQN
  CartPole.
- https://github.com/TzurSoffer/Neural-Networks-From-Scratch — read directly:
  3 stars, pure Python + pure C++ engines, shape classifier, "21x speed"
  claim, Hilbert-curve mapping, hand-written derivative proofs.
- https://pypi.org/project/QuackNet/0.1.1/ — QuackNet benchmark: MNIST MLP
  784→128→64→10, QuackNet 96.26% vs PyTorch 93.58% vs TensorFlow 94.88%.
- https://huggingface.co/TranTrinhNhan1111/WriteRHand-MNIST — WriteRHand:
  hand-written im2col CNN, MNIST CNN test 98.80% (143 s, i7-13620H), MLP
  98.24%, 50k/10k/10k split seed 42, test evaluated once.
- https://github.com/Mohammad-Norizadeh-Cherloo/Deep-Learning-From-Scratch —
  manual MLP/CNN/RNN/LSTM/GRU + PyTorch part; Transformer "coming soon".
- https://huggingface.co/yusiwen/dl-from-scratch — breadth frontier (ResNet,
  ViT, BERT, GPT, DDPM, BYOL, GCN, autoencoder; PyTorch).
- https://mygithub.libinneed.workers.dev/Mondonno/nns/raw/refs/heads/main/article/main.pdf
  — IVUS 2025 pure-Python NN library paper.
- https://ml.harshithvarma.in/learn/cnns-and-vision/image-classifier —
  CIFAR-10 recipe: 2-layer MLP ~50%, plain CNN ~70%, ResNet-18 + augmentation
  + label smoothing + cosine LR → 94%; augmentation worth 5–10 points.
- https://pengzhao-ai.github.io/cnn-classifier/case_studies/cifar10/ —
  residual CNN 7.8M params, CIFAR-10 test 92.25%, 1,338 s on M3 Max MPS.
- https://www.softono.com/software/fashion-mnist — Fashion-MNIST: drop-in
  MNIST replacement, 60k/10k, 28×28; benchmark table (2-conv nets
  0.876–0.925); MNIST "too easy", CNNs reach 99.7%.
- https://arnabsanyal.com/icassp2020/lnsdnn.html — log-domain MLP baselines:
  MNIST 97.4% float, Fashion-MNIST 87.1%, EMNIST-Digits 98.6%.
- https://engineersofai.com/docs/python/python-production-engineering/python-performance-engineering/cython-and-native-extensions
  — Cython typed memoryviews 210× (rolling sum), 163× (200×200 matmul);
  NumPy BLAS 11,400× vs pure Python on same matmul.
- https://engineersofai.com/docs/python/python-systems-and-internals/cpython-internals/cpython-in-python-313
  — CPython 3.11 ~25% faster than 3.10; 3.12 ~5–10%; 3.13 ~5%; 3.13t
  potentially >2× multithreaded.
- https://www.odbms.org/2025/12/on-the-evolution-of-python-qa-with-diego-russo/
  — 3.11 ~25% (PEP 659), 3.12/3.13 continued gains, 3.13 experimental JIT
  (PEP 744) + free-threaded build, 3.14 tail-calling interpreter.
- https://pythoncodecrack.com/faster-cpython-cancelled.html — 3.11 ~25%,
  3.12 ~4–5%, 3.13 ~7%, 3.14 tail-calling +3–5%; cumulative 3.10→3.14
  ≈20–40%.
- https://www.scribd.com/document/253574823/Pyrex — Pyrex talk (W. Stein,
  2004): matrix multiply 10.6–12.3× speedup vs pure Python, measured.
- https://pythontutorials.net/blog/comparing-python-accelerators-cython-numba-f2py-to-numpy-einsum/
  — measured: NumPy 65×, Cython 85×, Numba 100×, f2py 90× on matmul.
- https://friendlyuser.github.io/posts/tech/2023/Using_WebAssembly_for_Machine_Learning_A_Comprehensive_Guide/
  — ONNX Runtime Web / TF.js / Transformers.js browser runtimes; "train in
  Python, export; browser runtimes are built for inference".
- https://www.muhammadzubair.com/articles/webgpu-on-device-ai-how-to-build-fast-private-offline-apps-in-the-browser
  — ONNX Runtime Web (WebGPU) recommended stack, 2025.
- https://www.kaggleusercontent.com/kf/359603555/... (Kaggle GAN notebook) —
  vanilla GAN recipe: latent 100, hidden 256, lr 2e-4, Tanh output, MNIST.
- Low-confidence sources (used only where flagged): johal.in benchmark
  pages (PyPy 2–7×, Cython 56×, Mypyc 50–200×, "68% of MLPerf edge") —
  content-farm style, round numbers, no reproducible methodology shown;
  treat as indicative only and verify empirically before quoting.

## 8. PRIORITISED IMPLEMENTATION CHECKLIST

### P0 — do first (biggest impact, all feasible)

**P0-1. Full-resolution, full-data MNIST.**
File: `benchmarks/run_mnist.py`, `run_cnn.py` (+ new `run_resnet.py`).
What: remove the 14×14 downscale (train on 28×28 = 784 inputs); run the
full 60k/10k for MLP and CNN; add a ResNet-style model (stack
`ResidualBlock` + `BatchNorm` + `MaxPool2D`) on MNIST.
Verify: `python3 benchmarks/run_mnist.py` etc.; re-verify accuracy from
saved weights; update `benchmarks/*_results.json` + README table.
Expected: MLP ≥95%, CNN ≥98%, ResNet ≥98.5% (targets from §4; report the
real numbers even if lower).

**P0-2. Autograd engine.**
File: new `src/autograd.py` (+ `tests/test_autograd.py`).
What: scalar `Value` class (add/sub/mul/div/pow, exp/log, tanh/ReLU) with
reverse-mode autodiff via topological sort — the micrograd pattern — plus
a tiny `MLP` built on it as proof, trained on XOR + moons.
Verify: gradients vs central finite differences (<1e-6); the autograd MLP
reaches 100% on XOR; all existing tests still pass.
Expected: a second, independent way to build networks in the repo; README
section "Two engines, one maths".

**P0-3. Tiny Shakespeare GPT.**
Files: new `src/gpt.py` (tokenizer + causal LM training loop on top of
`TransformerEncoderBlock`), `benchmarks/run_gpt.py`, `data/tiny_shakespeare.txt`
(1 MB, public-domain text, same source nanoGPT uses).
What: char-level GPT, n_layer 2–4, n_embd 64–128, block 64–128, Adam,
cosine schedule; train, report val loss + generated samples.
Verify: val loss measured on a held-out split; samples printed in the
results JSON; gradient check passes through the block.
Expected: a real val-loss number + readable samples (microgpt's names-task
loss 3.3→2.37 is the pure-Python reference; Shakespeare will be higher).

**P0-4. Speed package (stdlib only).**
Files: new `src/fastmath.py` (flat `array('d')` matmul + im2col conv +
transposed-B caching), `benchmarks/speed_bench.py`.
What: implement §3.1 (flat arrays, im2col, loop reordering, `multiprocessing`
batch-parallel training flag `--jobs N`), measure each optimisation
separately and combined on the MNIST MLP/CNN; document Python 3.11+
and PyPy as the recommended runtimes (verify the suite passes on PyPy).
Verify: identical results (same seed → same accuracy within 1e-9) with
and without the fast path; `speed_bench.py` prints a table.
Expected: **5–15× end-to-end** (estimate; report the measured table).

**P0-5. Fashion-MNIST benchmark.**
Files: new `benchmarks/run_fashion.py` (reuse the MNIST IDX loader —
Fashion-MNIST is the same format), `benchmarks/fashion_results.json`.
What: same MLP + CNN on 60k/10k Fashion-MNIST.
Verify: same re-verification discipline as MNIST.
Expected: CNN ~90–92% (their table: 0.876–0.925 for 2-conv nets).

**P0-6. Vanilla GAN on MNIST.**
Files: new `src/gan.py`, `benchmarks/run_gan.py`, `examples/gan_sample.png`
(or a generated grid saved as PGM/PPM — no new dependencies).
What: G 100→256→784 (tanh), D 784→256→1, BCE, Adam lr 2e-4 (Kaggle
recipe, §4); add LeakyReLU to `src/neuralnet.py`.
Verify: generator outputs a visible digit grid after training; D loss
and G loss curves recorded; samples saved.
Expected: recognisable digits in the grid (qualitative) + losses logged.

**P0-7. Real-browser demo test + headless smoke test.**
Files: new `tools/smoke_test_demo.js`; parent runs the real-browser test.
What: script that loads `demo/index.html` headlessly (or with DOM stubs),
asserts canvases/buttons work, runs the 20 check vectors and asserts
20/20; document the command in README.
Verify: smoke test passes; real-browser screenshots recorded.
Expected: the "not tested in a real browser" caveat is deleted.

**P0-8. One-command verification + reproducibility pack.**
Files: new `examples/verify_all.py`, `benchmarks/REPRODUCE.md`.
What: a script that re-checks every published number from saved weights
and prints PASS/FAIL per row; the doc lists exact commands, seeds,
splits, hardware and wall-clock for every benchmark.
Verify: `python3 examples/verify_all.py` prints all PASS.
Expected: any visitor can audit every claim in one command.

### P1 — do next

**P1-1. AdamW + Muon optimizers** (`src/optimizers.py`,
`tests/test_optimizers.py`). AdamW: Adam + decoupled decay; verify it
matches Adam on the bowl and beats it with weight decay on MNIST.
Muon: Newton-Schulz orthogonalisation for 2-D params; report vs Adam on
the same task. Expected: AdamW in the README table; Muon as a
differentiator no other from-scratch repo has.

**P1-2. GRU cell** (`src/sequence.py`, `tests/test_sequence.py`). LSTM
minus the output gate; gradient check + parity task at LSTM parity.

**P1-3. CIFAR-10 subset benchmark** (`benchmarks/run_cifar10.py`).
Download from `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`;
small ResNet (stem + 2–3 residual stages) + augmentation (random crop
pad-4 + horizontal flip); 10k train / 2k test subset, honest labelling.
Expected: 70–80% (plain CNN stalls ~70% per the recipe source; ResNet +
aug should beat it).

**P1-4. DQN on CartPole** (`src/rl.py`, `benchmarks/run_dqn.py`).
MLP Q-network + replay buffer + ε-greedy, no gym dependency (implement
CartPole physics in ~50 lines — it is a standard textbook system — or
document the tiny physics file). Expected: solved, avg reward ≥195/200
over 100 episodes.

**P1-5. EMNIST Digits** (`benchmarks/run_emnist.py`). Same IDX loader,
240k train / 40k test; subset or C tier. Expected: ~98%+.

**P1-6. Autoencoder** (`examples/autoencoder.py`). Dense encoder/decoder
on MNIST; report reconstruction MSE + a sample grid.

**P1-7. Seq2seq copy/reverse task** (`src/seq2seq.py`). Encoder-decoder
with attention over our LSTM + attention blocks; toy task ≥95%.

**P1-8. GPT in the browser** (`demo/gpt.js`, `demo/gpt_weights.js`).
Port the P0-3 Shakespeare GPT to JS the way the digit model was ported;
visitor types a seed, page completes text live. Verify with Node
(JS-vs-Python samples match).

**P1-9. Demo upgrades:** confusion-matrix heatmap + per-class bars on
the demo page from the saved results JSONs; Fashion-MNIST clothing demo
reusing the digit canvas.

### P2 — later / only if the C tier lands

**P2-1. Optional C accelerator tier** (`src/_caccel/` + `setup.py`).
Hand-written C (CPython C API) matmul/conv/elementwise; pure-Python
fallback is the reference; same tests pass both ways; README labels it
an optional accelerator; never commit `.so` files. Expected: 10–30×
end-to-end (measured; §3.2 precedents).

**P2-2. Full CIFAR-10 (50k) with the C tier.** Expected: 85%+.

**P2-3. ViT on MNIST** (patch embedding + Transformer block).
Expected: ~97%+.

**P2-4. Model zoo:** one-command `python3 -m src.eval --model <name>`
for every benchmark + all pretrained weights in `data/`.

**P2-5. Training-curve + filter visualisation** (emit SVG/HTML plots
from pure Python, no matplotlib): loss curves, first-layer filters,
attention heatmaps.

**P2-6. RBM / neuroevolution / DDPM toy.** Only after P0–P1; DDPM stays
toy-scale with honest labelling.
