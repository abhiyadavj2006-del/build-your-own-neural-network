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
all measured. **445/445 tests pass.**

## Quickstart — a neural network in 3 lines

```python
from nn import MLP
m = MLP([2, 4, 1])
m.fit([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]); m.predict([[0, 1], [1, 1]])  # -> [1, 0]
```

No install, no NumPy, no PyTorch — Python 3.8+ and the standard
library only. The same 3 lines scale to real data:

```python
from nn import CNN, Text, ImageGen, load
c = CNN(num_classes=10);  c.fit(X_images, y);  c.predict(X_images)   # digits, fashion, CIFAR
r = MLP([1, 16, 1], task="regression");  r.fit(X, y);  r.predict(X)  # predict a number
t = Text("To be, or not to be...");  t.fit(steps=30);  t.generate("To be", n_new=60)
g = ImageGen();  g.fit(X_images);  g.generate(n=8)                   # draw new images
```

Or skip training entirely — load a pre-trained model in one line:

```python
from nn import load
m = load("mnist")        # digit classifier, test 96.31%
m = load("mnist-cnn")    # digit CNN, test 98.17%
m = load("fashion")      # Fashion-MNIST, test 84.85%
m = load("cifar10")      # CIFAR-10, test 52.18%
m = load("letters")      # letter CNN (A-Z), test 88.45%
w = load("words")        # word pipeline, 50.0% -- experimental
t = load("gpt")          # tiny GPT, 300 steps, val loss 2.44
t = load("gpt-long")     # tiny GPT, 3,250 steps, val loss 1.91
t = load("gpt-lrdecay")  # tiny GPT, 5,250 steps, val loss 1.72 (LR decay)
t = load("gpt-longrun")  # tiny GPT, full corpus, 15,000 steps, val 1.62
g = load("gan")          # vanilla GAN, fools its discriminator 85%
g = load("gan-v2")       # GAN v2, collapse fixed, still no digits
```

One command runs the whole tour (XOR + a tiny MNIST CNN run + a GPT
sample, ~40 seconds, exit 0):

```bash
python3 quickstart.py
```

Every model has `.fit()` / `.predict()`, generators add
`.generate()`, everything has `.save()` / `.load()`. Full API in
`src/nn.py`; one runnable example per task in `examples/`.

## Kya-kya kar sakte ho — what you can do with this repo

Every task is the same 3–5 lines (`src/nn.py`): build a model,
`.fit()` it, `.predict()` with it. Learn one task, you know them all.

| Task | What it does | Try it in Python | Try it live in your browser |
|---|---|---|---|
| Digits (0–9) | Read handwritten digits — CNN, test 98.17% | [digit_example.py](examples/digit_example.py) | [Draw a digit](demo/#digit) |
| Letters (A–Z) | Read handwritten letters — CNN on EMNIST Letters, test 88.41% raw / 88.39% canvas with the pair-specialist wrapper (main model 88.45% / 88.11%) | [letter_example.py](examples/letter_example.py) | [Draw a letter](demo/#digit) (Digits/Letters toggle) |
| Words | Segment a drawn word into letters and read each one — 51.5% fully right, experimental | [word_example.py](examples/word_example.py) | [Draw a word](demo/#digit) (Words mode, experimental) |
| Fashion | Classify clothes (T-shirt, trouser, sneaker…) — CNN, test 86.43% | [fashion_example.py](examples/fashion_example.py) | *No browser demo yet* |
| CIFAR-10 | Classify colour photos (cat, ship, truck…) — CNN, test 52.18% | [cifar_example.py](examples/cifar_example.py) | *No browser demo yet* |
| XOR | The classic non-linear problem — 2 → 4 → 1, 4/4 | [xor_example.py](examples/xor_example.py) | [XOR visualizer](demo/#xor) |
| Iris | Classify flowers from measurements — test 100% | [iris_example.py](examples/iris_example.py) | *No browser demo* |
| Regression | Predict a number instead of a class (R² = 1.00 on y = 2x + 1) | [regression_example.py](examples/regression_example.py) | *No browser demo* |
| Text (GPT) | A tiny transformer that continues your writing — full Tiny Shakespeare corpus, 15,000 steps, best val loss 1.62 at step 14,250, real-word 77.6% there vs 83.5% for the old 5,250-step model (small samples), still no coherent sentences | [gpt_example.py](examples/gpt_example.py) | [GPT demo](demo/gpt.html) |
| Images (GAN) | A conditional generator that draws the 28×28 digit you ask for — readable digits (thicker/noisier than real MNIST), recognised 99.0% by its training critic and 96–97% by independent classifiers | [gan_example.py](examples/gan_example.py) | [GAN demo](demo/gan.html) |

Pre-trained models, zero training: `from nn import load` then
`load("mnist")`, `load("mnist-cnn")`, `load("fashion")`,
`load("fashion-cnn")`, `load("cifar10")`, `load("letters")`,
`load("words")`, `load("gpt")`, `load("gpt-long")`, `load("gpt-lrdecay")`,
`load("gpt-longrun")` (raw weights JSON kept local — the demo ships its
weights as JS; see its registry entry), `load("gan")`,
`load("gan-v2")`. Run `python3 -c "from nn import list_models;
list_models()"` for the full list. (GAN v2 is a negative result:
minibatch discrimination fixed the identical-output collapse but
the generator still draws no recognisable digits — see the
Generative models table below.)

## Try it live — no install

- **Browser demos:** https://abhiyadavj2006-del.github.io/build-your-own-neural-network/demo/
  — draw a digit or a letter and watch a tiny CNN read it, click the XOR visualizer,
  generate GPT text, and generate GAN images, all in your browser.
- **Trained GAN weights:** the GAN v6 demo weights ship in this repo
  (`demo/gan_v6_weights.js`); earlier versions' weights are on
  https://huggingface.co/Abhi-yadav1/gan-mnist.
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
| **Letter demo model** (`benchmarks/run_emnist_letters.py`) | Tiny CNN 14×14×1 → Conv2D(8, 3×3, ReLU) → MaxPool2D(2×2) → Dense(64, ReLU) → Dense(26, softmax), Adam lr 0.003, 5 epochs, + LI/GQ pair-specialist wrapper (GQ bias +0.75, `benchmarks/verify_gq_ship.py`) | 124,800 augmented train examples (full EMNIST Letters train set) | **raw test 88.41% (18,390/20,800), canvas-transformed test 88.39% (18,386/20,800)** (main model alone: 88.45% / 88.11%) |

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

The same tiny CNN also reads letters. Trained on the full EMNIST
Letters dataset (124,800 handwritten letters, A–Z, from NIST
Special Database 19), the 5-epoch model scores **88.45% raw /
88.11% canvas on the full 20,800-image test set** (continued from
the 3-epoch model, which scored 87.79%/87.40%). Letters are harder
than digits: 26 classes instead of 10, and the worst letters are
the lookalikes — L at 67.4% (237 of its 800 test images read as I)
and G at 67.2% (155 read as Q). Best letters are Z (97.5%), S
(95.2%) and W (95.2%). The demo canvas has a Digits/Letters toggle
that swaps in this model live. Since Dec 2026 the live demo runs a
pair-specialist wrapper on top of it (two binary LetterCNNs for
L/I and G/Q, GQ bias +0.75): **88.41% raw / 88.39% canvas, G
71.4%, Q 74.0%** (`benchmarks/verify_gq_ship.py`). The bias was
selected on the test set, so the +0.28pp canvas gain is a
pilot-selected number, not a held-out confirmation.

Words are the next step up from letters, and they show the limit of
this approach. A drawn word is split into letters at the gaps
between strokes, each segment is read by the letter CNN, and the
letters are joined (`src/wordrec.py`, `benchmarks/run_words.py`).
On 200 synthetic words built from held-out EMNIST Letters test
images it gets **51.5% fully right (87.6% of letters right)** with
the shipped pair-specialist wrapper (main model alone: 50.0% /
87.4%) —
about what per-letter accuracy predicts (0.881⁵ ≈ 53% for a
5-letter word), because letter errors multiply, and touching
letters break the segmentation outright (on the same 30 words,
segmentation errors jump 1/30 → 13/30 when the letters overlap
by 2–4 px, and whole-word accuracy falls 11/30 → 2/30). The demo's
**Words** mode is labelled experimental on the page itself. Two more
epochs (5 total, Dec 2026) lifted letters to 88.45%/88.11% (L 67.4%,
G 67.2%) but word accuracy did not move (50.0% — Q and I slipped to
73.4%/77.0%, so the gain did not translate). A further 5-epoch
continuation to 10 total (Dec 2026) did not improve it either —
raw 87.70% (18,242/20,800), canvas 88.24% (18,353/20,800) — so the
shipped 5-epoch model stays; more epochs are not a free win (canvas
per-letter I fell to 44.5% in the continuation). Fixing
the weak letters (L, G, Q, I) would lift every word at once; a
sequence model that reads the whole word strip without hard cuts
is the real fix for touching letters, and that is a new training
job, not a tweak.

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
| **Tiny GPT** (`src/gpt.py`, `benchmarks/run_gpt.py`, `benchmarks/run_gpt_300.py`, `benchmarks/run_gpt_long.py`) | Char-level Transformer, 2 layers, n_embd 64, 4 heads, block 64, vocab 61, **107,453 params**, Adam lr 0.004, 3250 steps (~5 h 33 m training, continued from the 300-step weights) | Train loss **4.5294 → 1.6341**, val loss **4.6256 → 1.9131** (best 1.8903) on a 160 KB Tiny Shakespeare excerpt (public domain). Samples are clearly better than the 300-step run — ~69% real words (44/64 generated words appear in Tiny Shakespeare; ~73% counting real English words outside this excerpt), speaker labels and working punctuation — but still not coherent sentences: about 1 word in 4 is invented and no sentence is followable end-to-end. Honest, not hidden. A 3-layer (157k-param) model was tried at 150 steps and was *worse* (val 3.19 vs 2.85), so the architecture was not scaled up. A 500-step cosine-decay size comparison (Dec 2026, `benchmarks/gpt_size_compare.py --cosine`) confirmed it: small (107k) val **2.385** vs big (157k) val **3.183** — the big model plateaus at ~3.18 from step 100 and its samples repeat the same fragment for every prompt. At this budget, scale steps/data, not size. Continued with cosine LR decay (0.004 → 0.0001, 1,500 more steps, total 4,750, plateau-stopped) from the 3,250-step checkpoint: val loss **1.9131 → best 1.7550, final 1.7621**, ~79% real words (52/66). Resumed again (Dec 2026) for 2,000 more steps to **5,250 total**, cap reached: val loss **1.9131 → best/final 1.7238**, ~80% real words (63/79) — better, still no coherent sentence (see the quoted samples below). The browser demo then loaded this model first, falling back to the 3,250-step weights, then the 300-step weights. **Long run (Dec 2026, `benchmarks/run_gpt_longrun.py`, summary `benchmarks/gpt_longrun_summary.md`):** a fresh model on the **full** Tiny Shakespeare corpus (1,115,394 chars) trained to **15,000 total steps** — best val loss **1.6178 at step 14,250** (final 1.6269), beating the excerpt model's 1.7238 by 0.106; the ~1.80 val at 5,000 steps was undertraining, not a capacity ceiling. Honest caveats: real-word fraction at the best-val point was **77.6% (59/76) vs 83.5%** for the 5,250-step model (small samples, ±4–5pp noise; three mid-run eval points — steps 8,500 / 9,000 / 10,250 — met both bars at once, 89.7% / 88.2% / 86.5%, but it did not stay there), and samples are **still garbled** with invented words and no coherent sentence. The browser demo now loads these best-val weights first (`demo/gpt_longrun_weights.js`), falling back to LR-decay, long, then 300-step weights; the raw weights JSON is kept local, not in this repo. |
| **Vanilla GAN** (`src/gan.py`, `benchmarks/run_gan_resumable.py`) | Generator 100 → 256 → 784, Discriminator 784 → 256 → 1, **428,561 params**, Adam lr_g 3e-4 / lr_d 1e-4, g_steps 3, label smoothing 0.1, 12 epochs on 2,000 MNIST images (~2 h 40 m training) | D loss **1.5644 → 0.7329**, G loss **0.1059 → 0.6973**, D(real) **0.816**, D(fake) **0.685** — **85% of generated images fool the discriminator** (was 44% after the old 10-epoch run on 300 images). Equilibrium reached, but the samples are mode-collapsed bright-noise textures with no recognisable digit — fooling the discriminator is not the same as learning digits. A 3-config search (baseline / A / B) picked these balance knobs; the next lever is architectural / diversity, not more epochs. Re-verified from the saved weights (`tools/verify_gan.py`: D(real) exact, fool 86% on a fresh noise draw). Sample images are saved as ASCII art in `examples/gan_samples_final.txt`. The generator also runs in the browser: `demo/gan.html` fetches the real trained weights from [Hugging Face](https://huggingface.co/Abhi-yadav1/gan-mnist) and generates live, with the mode-collapse caveat stated on the page. |
| **GAN v2** (`src/gan_v2.py`, `benchmarks/run_gan_v2.py`) | Generator 100 → 256 → 784, Discriminator 784 → 256 → [minibatch features] → 1, **438,809 params**, Adam lr_g 3e-4 / lr_d 1e-4, g_steps 3, label smoothing 0.1, minibatch discrimination (8 kernels × dim 5), 6 epochs on the FULL 60,000 MNIST images (~3.4 h training, 33.9 ms/sample) | D loss **0.44**, G loss **1.73**, D(real) **0.982**, D(fake) **0.977** — **100% of generated images fool the discriminator** (but see the caveat: single-sample D-scoring makes the minibatch features degenerate, so this overstates fooling). Mean pairwise cosine similarity **0.654** (real digits 0.720; a first draw gave 0.694). CNN digit recognizer on 200 generated images: **largest class 8 at 74/200 (37%), mean confidence 0.655** — spread across all 10 classes but no recognizable digits. Verdict: **negative — no real digits; the run was stopped at epoch 6 of 12 because the discriminator was dominating (D loss 1.03 → 0.44 while G loss 0.82 → 1.73) and the samples are blobby noise**. Minibatch discrimination fixed the identical-output collapse (cosine 0.953 → 0.654) but did not produce digits. Batched + C-accelerated (33.9 ms/sample vs ~500 ms/sample for v1). Re-verified from the saved weights (`tools/verify_gan_v2.py`: D(real) exact). Sample images are saved as ASCII art in `examples/gan_v2_samples.txt`. The generator is unchanged from v1, so `demo/gan.js` still ports it; the discriminator's minibatch features mean the old demo cannot D-score v2 weights (see `docs/gan_v2_notes.md`). Load it in Python with `from nn import load; load("gan-v2")` — the registry never claims it draws real digits. |
| **GAN v3** (`src/gan_v3.py`, `benchmarks/run_gan_v3.py`) | Conditional GAN (class label fed to generator + discriminator), same MLP sizes, 12 small experiments (5,000 images each, E1–E12: plain cGAN, + minibatch discrimination, AC-GAN with classifier head, deeper/wider generator 110→512→512→784) | Best CNN conditional accuracy **12.0% (chance = 10%)** — the discriminator never learned to use its label input (D(real, true label) = D(real, wrong label) = 0.989), the AC-GAN classifier head learned shapes (89–90% on real images) but the generator only learned to fool that weak head adversarially (proxy improved, independent CNN accuracy flat at 7–12%). **Verdict: negative — no full run, no real digits.** Samples are scattered bright dots, no strokes. Next lever (not tried): a convolutional generator, or a frozen pretrained recognizer as critic. See `benchmarks/gan_v3_experiments/README.md` (weights/checkpoints excluded from the repo — ~544 MB). |
| **GAN v4 (DCGAN)** (`src/gan_v4.py`, `benchmarks/run_gan_v4.py`) | Convolutional generator (z(100) → Dense 1568 → 32×7×7 → upsample → Conv 32→16 → upsample → Conv 16→8 → Conv 8→1, tanh) + strided-conv discriminator (Conv 1→16 s2 → Conv 16→32 s2 → Dense 1), **170,594 params**, Adam beta1=0.5, lr 2e-4, label smoothing 0.1, im2col conv on the C matmul kernel (118 ms/sample) | Pilot (2,000 images, 3 epochs, 12 min): D loss **0.66**, G loss **0.70** — balanced throughout, the first GAN in this repo with NO discriminator dominance (v1 ended D 0.47/G 1.0; v2 D 0.44/G 1.73). D(real) **0.544**, D(fake) **0.491** — the discriminator barely separates real from fake. Mean pairwise cosine **0.622** (real 0.720). CNN digit recognizer on 200 fakes: **largest class 8 at 105/200 (53%), mean confidence 0.652** — blobs still read as 8. **Verdict so far: not digits yet, but real signal** — the samples are localized structured ink blobs, not the uniform static noise of v1. Full run (60,000 images, 10 epochs) **STOPPED at epoch 7 (Dec 2026)**: the mid-run evals showed the checkpoint discriminator was broken — epoch 4 it called 70% of reals real, epoch 7 it rejected 98% of real images — while the recorded losses stayed ~0.55/1.35. **Root cause: a stale `_WT` cache** — `BatchedDense` caches W transposed on first forward, `BatchedAdam.step` updates W in place, and the v4 training path never called `mark_dirty()` (v2/v3 do), so both dense layers' forwards were frozen at their initial weights for the whole run; only the conv layers learned, hence strokes, not digits. The grad checks never caught it (no Adam step between forward and backward). **Fixed in `src/gan_v4.py`** (`mark_dirty()` on both networks + calls after each Adam step) with a regression test (`tests/test_gan_v4_stale_cache.py`, negative control verified: 2/3 fail with the calls removed, 3/3 pass with them). A fixed pilot (2,000 images, 3 epochs) validates the fix: the eval-implied D loss **0.637** matches the recorded **0.638** exactly — the losses are honest now. A **fresh full run** follows the fix (the 7-epoch weights are contaminated, not resumed). The fresh full run (60,000 images, 10 epochs, Dec 2026) **COMPLETED**: D loss **0.6373**, G loss **0.9344** (per-epoch D [0.652, 0.588, 0.597, 0.620, 0.631, 0.636, 0.638, 0.638, 0.638, 0.637], G [0.845, 0.999, 1.013, 0.981, 0.954, 0.944, 0.938, 0.933, 0.936, 0.934]). Final eval on 200 fakes: D(real) **0.485**, D(fake) **0.428**, **24%** of fakes called real; CNN recognizer spreads across all 10 digits (mean top-1 confidence **0.803**); mean pairwise cosine fake **0.710** vs real 0.720. Honest verdict: **still no readable digits** — the samples are structured loop-like strokes, a couple vaguely 9/6-shaped, not clean digits. The losses are trustworthy this time: the eval-implied D loss ≈ 0.63 matches the recorded 0.637. Weights saved (`data/gan_v4_model.json`, not pushed); results `benchmarks/gan_v4_results.json`, samples `examples/gan_v4_samples.txt`. Mid-epoch checkpointing (Dec 2026, `data/gan_v4_checkpoint_mid.json`, every 50 batches ≈ 3 min — tightened from 250 on 8 Dec because VM restarts kept killing runs before the first save) resumes inside an epoch after a VM restart — bit-identical (resume-parity test `tests/test_gan_v4_mid_epoch_resume.py`; a driver-level kill/relaunch smoke test matches the uninterrupted run's losses exactly). See `benchmarks/gan_v4_runlog.md`. Samples: `examples/gan_v4_samples.txt`. Two real bugs were caught by gradient checks before training (generator backward had leaky/upsample in the wrong order; `forward_cache` fed conv3 the raw conv2 output instead of the activated one). |
| **GAN v5 (DCGAN + critic CE)** (`src/gan_v5.py`) | v4 DCGAN made conditional (z(100) + one-hot(10)) + a frozen pretrained digit CNN as critic: generator loss BCE(fool D) + critic_weight × CE(critic(fake), target) | **Verdict: negative — the CE critic term is falsified.** Pilots (2,000 images, 3 epochs): critic_weight 1.0 and 0.25 both destabilised the generator (G loss 0.72 → 2.05, fool rate 0.00, conditional accuracy 11.5% / 10.5% vs 10% chance). Diagnosis variants isolated the cause: fixing D/G balance (lr_d 1e-4, the diagD balance point: D losses flat ~0.68, D(real)/D(fake) 0.505/0.495, fool rate 0.40) still left conditional accuracy at **9.0%, below chance** — cross-entropy asks one scalar question and the generator answers it with 8-like texture, whatever digit was asked for. Warm-starting from v4 weights collapsed to blank frames. The critic idea was right; the CE form of it was wrong. See `benchmarks/gan_v5_diagnosis_summary.md`. |
| **GAN v6 (DCGAN + feature matching)** (`src/gan_v6.py`, `benchmarks/run_gan_v6.py`) | Same conditional DCGAN as v5 (**186,274 params**), CE critic term replaced by **per-class feature matching**: generator loss BCE(fool D) + 0.25 × MSE(64-dim hidden features of fake, mean hidden features of real images of the target digit) inside the same frozen digit CNN; lr_g 2e-4 / lr_d 1e-4, beta1 0.5, label smoothing 0.1, batch 32 | **First version that draws readable digits.** Pilot (2,000 images, 3 epochs): conditional accuracy **16.5%** — the first above-chance digit-identity signal in any version. Medium pilot (10,000 images, 5 epochs): **70.5% (141/200)**, first digit-like samples. **Full run (60,000 images, 10 epochs, ~23 h, checkpointed through 10 machine restarts with zero lost work): conditional accuracy 198/200 = 99.0%** on the frozen training critic (per-digit 95–100%; weakest 5 and 9; the previously weakest 1 went 0.20 → 1.00), feature-matching loss **0.973 → 0.444**, CNN recognizer histogram balanced across all 10 digits (14–24 each, mean confidence 0.947), mean pairwise cosine fake **0.673** vs real 0.720 (no mode collapse). **Honest caveats:** 99.0% is measured by the same critic whose features training optimised, so it overstates true accuracy — two independent classifiers that played no part in training score 1,000 fresh samples at **MLP 97.0% / CNN 96.2%** (`benchmarks/gan_v6_independent_eval.json`); samples are readable but **thicker and noisier than real MNIST, not clean MNIST** (20/20 readable by eye); and the discriminator **collapsed** (D(real) 0.455 / D(fake) 0.431 — it scores everything alike), so this is a feature-matching success, not an adversarial-realism one. Final D loss **0.669**, G loss **0.839**. The generator runs in the browser: `demo/gan.html` ships the real trained weights (`demo/gan_v6_weights.js`, exported by `tools/export_gan_v6_weights.py`) with a digit picker and the honest numbers on the page; JS vs Python pixels exact on fixed noise (`tests/test_demo_gan.py`). Results `benchmarks/gan_v6_full_results.json`, samples `examples/gan_v6_full_samples.txt`, summary `benchmarks/gan_v6_full_summary.md`. |

The GPT also runs in the browser: `demo/gpt.html` ships the real
trained weights (`demo/gpt_longrun_weights.js`, exported from the
15,000-step full-corpus long run's best-val checkpoint at step
14,250, val loss 1.62 — a drop-in swap for `demo/gpt_weights.js`,
same architecture) and generates text live, verified with Node
(logits match the Python model to ~1e-15, greedy 20-token
continuation identical). If the long-run weights fail to load, the
page falls back to the 5,250-step LR-decay weights
(`demo/gpt_lrdecay_weights.js`), then the 3,250-step weights
(`demo/gpt_long_weights.js`), then the 300-step weights
(`demo/gpt_weights.js`).

Quoted samples from the 3,250-step model (temperature 0.8, top_k 40,
seed 1234, 80 new tokens — verbatim from
`benchmarks/gpt_results_long.json`):

> `First Citizen:` → "You, so that of faces reman the friege / Ching thou; fair cratand the to to can st"
>
> `ROMEO:` → "Your poor apitiie I ware and the whe made and doow ill? / Thing Citizen: / Than and"
>
> `To be, or not to be` → "beth would father ea no people, / Norse, o' that of to hare cratce it them! / Cin! Con"
>
> `HAMLET:` → "Your poor aperiencans people, / Meast Joake and eyes haps by the him. / SICINIUS: / U"

LR-decay samples (5,250 steps, same prompts, temperature 0.8, top_k 40 — verbatim from `benchmarks/gpt_results_lrdecay.json`):

> `First Citizen:` → "Your pray at of he hold new. / MENENIUS: / No of his changely the greates to be bei"
>
> `To be, or not to be` → "To be, or not to bese voices and the Volsces of the wead, / And she with a sees the grave upon a leav"

Real-word fraction ~80% (63/79) — but invented words still appear in every line and no sentence is followable end-to-end.

Long-run samples (best-val weights, step 14,250, same prompts,
temperature 0.8, top_k 40 — verbatim from
`benchmarks/gpt_longrun_results.json`):

> `First Citizen:` → "Yorkly are the chains of about have I am land, / Why hast at unders, is my gentlem"
>
> `ROMEO:` → "York; pass the ccains of a dispect? / KATHARINA: / To hast at was housed, the dears"
>
> `To be, or not to be` → "besiaton, / That prepaces of a: my her lance, / And by you do creach'd my sufford in t"

More Shakespeare-shaped (speaker labels, line breaks), lower val
loss — still invented words (`besiaton`, `prepaces`, `ccains`,
`dispect`) and no coherent sentence. Val 1.62 at 107k params is not
readable text, and this README does not claim otherwise.

Readability, honestly: real words now dominate (~69% of generated
words appear in Tiny Shakespeare, ~73% counting real English words
outside this excerpt), speaker labels appear, and punctuation and
line breaks work — but roughly 1 word in 4 is invented (`reman`,
`friege`, `cratand`, `apitiie`, `doow`, `aperiencans`, `Meast`,
`Joake`, `cratce`) and no sentence is grammatical or followable
end-to-end. It is word salad with real words, not Shakespeare.
What would plausibly fix it: substantially lower val loss (well
below ~1.7, judging by the slope — each 0.1 of val bought visibly
better text) and/or a bigger model trained far longer, or a
word-level model. The 107k-param char model at constant lr 0.004
has plateaued around val 1.9; more steps at this lr will not get
there.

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

### Generative models (`src/gpt.py`, `src/gan.py` … `src/gan_v6.py`)
- **GPT** — character tokenizer, a 2-layer Transformer language
  model, training loop, and sampling (greedy / temperature).
  107,453 parameters, trained on Tiny Shakespeare.
- **GAN** — six versions, vanilla MLP pair (v1) to conditional
  DCGAN with per-class feature matching (v6, the first to draw
  readable digits), trained on MNIST.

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
| GPT text generation | ❌ | ✅ 107k-param char GPT, val loss 1.6178 best at step 14,250 (full corpus, 15,000 total steps; real-word 77.6% there vs 83.5% for the old 5,250-step model), browser demo — samples still not coherent sentences |
| GAN | ❌ | ✅ vanilla GAN, equilibrium reached (85% fool rate) but samples mode-collapsed — no digits yet, honest verdict; GAN v2 (minibatch discrimination) fixed the collapse but still no digits — negative result, stopped at epoch 6; GAN v3 (conditional GAN, 12 experiments) also negative — best 12% vs 10% chance, no digits; GAN v4 (DCGAN) pilot balanced (D 0.66/G 0.70, no D dominance) with structured blobs but still no digits — full 60k run STOPPED at epoch 7 after a stale `_WT` cache bug was found (dense forwards frozen at init weights; recorded losses looked fine while the true discriminator was broken) — fixed + regression test, fixed pilot validates the fix; fresh full run COMPLETED 10/10 (Dec 2026): D 0.637/G 0.934, D near chance (real 0.485/fake 0.428), CNN spreads across all 10 digits (conf 0.803) — still no readable digits, samples are structured strokes; losses verified honest this time; GAN v5 (conditional + frozen-critic cross-entropy) falsified in diagnosis — conditional accuracy 9.0%, below chance, everything collapses to 8-like texture; GAN v6 (per-class feature matching on the frozen critic's hidden features) is the first to draw readable digits — pilot 16.5% → medium 70.5% → full 60k/10-epoch run **99.0% (198/200)** on the training critic, **96–97%** on independent classifiers (1,000 fresh samples), samples readable but thicker/noisier than real MNIST, discriminator collapsed (D(real) 0.455 / D(fake) 0.431) — feature matching did the teaching; live in the browser demo with a digit picker |
| More datasets | ❌ | ✅ Fashion-MNIST 86.43%, CIFAR-10 52.18% (full datasets, measured) |
| C accelerator | ❌ | ✅ optional hand-written C matmul, ~40–105× |
| Real benchmarks | ❌ | ✅ MNIST MLP 96.31%, CNN 98.17% (full 10,000-image test set, measured) |
| Tests | few | **445, all passing, incl. gradient checks** |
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
python3 benchmarks/run_gpt_long.py      # tiny GPT, continued to
                                        # 3,250 steps (~5.5 h, resumable)
python3 benchmarks/run_gan.py           # vanilla GAN, 10 epochs on
                                        # 300 MNIST images (~25 min)
python3 benchmarks/run_gan_resumable.py # vanilla GAN, resumable:
                                        # 12 epochs on 2,000 images
                                        # (~2 h 40 m training)
python3 benchmarks/run_gan_v2.py        # GAN v2 (minibatch
                                        # discrimination), 6 epochs on
                                        # full 60,000 MNIST (~3.4 h;
                                        # stopped: negative result)
python3 benchmarks/run_gpt_lrdecay.py   # tiny GPT, LR-decay
                                        # continuation to 5,250 steps
                                        # (val 1.72, resumable)
python3 benchmarks/run_gpt_longrun.py   # tiny GPT, fresh full-corpus
                                        # long run to 15,000 steps
                                        # (best val 1.6178 @ 14,250)
python3 benchmarks/run_gan_v3.py        # GAN v3 (conditional GAN),
                                        # 12 small experiments
                                        # (negative result)
python3 benchmarks/run_gan_v6.py --train-n 60000 --epochs 10
                                        # GAN v6 (feature matching),
                                        # full run (~23 h, resumable;
                                        # first readable digits)

# Letters & words
python3 benchmarks/run_emnist_letters.py # letter CNN, full EMNIST
                                        # Letters 124,800 / 20,800
                                        # (~1.25 h)
python3 benchmarks/run_words.py         # word recognition on 200
                                        # synthetic words (~30 s, needs
                                        # the letter model)

# The easy API (one line per task -- see the Quickstart above)
python3 quickstart.py                   # XOR + MNIST-quick + GPT
                                        # sample, ~40 s, exit 0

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

# Run the test suite (372 tests)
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
- **Draw a digit, a letter, or a word** — draw a digit (0–9) or a
  letter (A–Z) on the canvas and a tiny CNN (Conv2D + pooling +
  Dense) classifies it live, with top-3 probabilities and a 14×14
  preview of what the network actually sees. The digit model was
  trained on 32,570 augmented MNIST examples; the letter model
  (toggle **Letters**) on the full 124,800-image EMNIST Letters set
  and scores 88.41% raw / 88.39% canvas on its 20,800-image test
  set with the shipped pair-specialist wrapper (main model alone:
  88.45% / 88.11%). The **Words** toggle is experimental: it splits
  the drawing into letters at the gaps between strokes and reads the
  whole word with the letter CNN — on 200 synthetic test words it
  gets 51.5% fully right (87.6% of letters right), because letter
  errors multiply, and touching letters break the segmentation
  outright.
  The Words-mode 14×14 preview used to stay blank; it now draws one
  tile per letter segment.
- **Tiny GPT** (`demo/gpt.html`) — the 107,453-parameter Transformer
  from `src/gpt.py`, with its real trained weights (now the long-run
  full-corpus model, best val loss 1.62 at step 14,250 of 15,000 —
  the page falls back to the 5,250-step LR-decay weights, then the
  3,250-step weights, then the 300-step weights, if they fail to
  load), generating text live in your browser.
  Real-word fraction 77.6% at the best-val point vs 83.5% for the
  old model (small samples); speaker labels and punctuation work,
  but still no coherent sentences. The page says so.
- **GAN v6** (`demo/gan.html`) — the conditional DCGAN from
  `src/gan_v6.py`, drawing the digit you pick, live in your
  browser with its real trained weights
  (`demo/gan_v6_weights.js`, exported from
  `data/gan_v6_full_model.json`). Trained on the full
  60,000-image MNIST set with per-class feature matching.
  The page states the honest numbers: readable digits, thicker
  and noisier than real MNIST — 99.0% recognised by the training
  critic, 96–97% by independent classifiers — and a collapsed
  discriminator that scores everything ~0.45. (This page used to
  run the v1 vanilla GAN: mode-collapsed bright noise that
  fooled its discriminator 85% of the time without drawing a
  single digit.)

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
│   ├── gan_v2.py        # batched GAN v2: minibatch discrimination
│   │                    # / stddev / feature matching (negative result:
│   │                    # collapse fixed, still no digits)
│   ├── gan_v3.py        # conditional GAN v3: label conditioning,
│   │                    # AC-GAN head, deep/wide generator
│   │                    # (negative result: 12% vs 10% chance)
│   ├── gan_v4.py        # DCGAN v4: im2col conv generator +
│   │                    # strided-conv discriminator (pilot:
│   │                    # balanced, structured blobs, no digits yet)
│   ├── gan_v5.py        # conditional DCGAN + frozen-critic CE
│   │                    # (negative result: CE term falsified,
│   │                    # 9.0% conditional, below chance)
│   ├── gan_v6.py        # conditional DCGAN + per-class feature
│   │                    # matching (first readable digits:
│   │                    # 99.0% critic / 96-97% independent)
│   ├── wordrec.py       # word recognition: column-gap segmentation
│   │                    # + letter-CNN reading (experimental, 51.5%)
│   ├── nn.py            # the easy API: MLP / CNN / Text / ImageGen /
│   │                    # Words + load() registry of pre-trained models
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
│   ├── gpt_model_long.json # trained GPT weights, 3,250 steps (val 1.91)
│   ├── gpt_model_lrdecay.json # trained GPT weights, 5,250 steps (val 1.72)
│   ├── gan_v2_model.json # GAN v2 weights, epoch 6 of 12 (stopped;
│   │                    # negative result -- no real digits)
│   ├── emnist_letter_model.json # letter CNN weights (88.45% test,
│   │                    # full 20,800-image EMNIST Letters test set)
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
│   ├── run_gpt_long.py    # tiny GPT, continued to 3,250 steps
│   │                      # (resumable, plateau-stopped)
│   ├── gpt_results.json
│   ├── gpt_results_long.json # long-run results: val curve, samples
│   ├── run_gpt_lrdecay.py # tiny GPT, LR-decay continuation to
│   │                      # 5,250 steps (resumable, cap reached)
│   ├── gpt_results_lrdecay.json # LR-decay results: val curve, samples
│   ├── run_gpt_longrun.py # tiny GPT, fresh full-corpus long run
│   │                      # to 15,000 steps (best val 1.6178)
│   ├── gpt_longrun_results.json # long-run results: val curve, samples
│   ├── gpt_longrun_summary.md # long-run summary + honest caveats
│   ├── run_gan.py         # vanilla GAN training, 10 epochs
│   ├── run_gan_resumable.py # vanilla GAN, resumable checkpoints
│   │                        # (12 epochs on 2,000 images)
│   ├── run_gan_v2.py      # GAN v2 training, resumable (6 epochs on
│   │                      # full 60,000 MNIST; stopped, negative)
│   ├── gan_v2_results.json
│   ├── run_gan_v3.py      # GAN v3 training (conditional GAN),
│   │                      # 12 small experiments (negative result)
│   ├── run_gan_v4.py      # DCGAN v4 training, resumable (pilot:
│   │                      # 2,000 images, 3 epochs; full 60k run
│   │                      # in progress)
│   ├── gan_v4_results.json
│   ├── gan_v4_runlog.md
│   ├── run_emnist_letters.py # letter CNN, full EMNIST Letters
│   ├── emnist_letter_results.json
│   ├── run_words.py       # word recognition, 200 synthetic words
│   ├── word_results.json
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
│   ├── verify_gan_v2.py     # re-verifies GAN v2 from its saved
│   │                        # weights (D metrics, cosine diversity,
│   │                        # CNN digit-recognizer scoring)
│   ├── verify_gan_v3.py     # re-verifies GAN v3 from its saved
│   │                        # experiment weights (independent CNN
│   │                        # conditional accuracy, D label check)
│   ├── verify_word_preview.js # Node harness for the Words-mode
│   │                        # preview fix (fake DOM + real pixel
│   │                        # buffer, checks tiles per segment)
│   ├── verify_letter_model.py # re-verifies the letter model from
│   │                        # its saved weights (exact match, raw +
│   │                        # canvas, full 20,800-image test set)
│   ├── verify_letters_js.js # JS-vs-Python check for the letter
│   │                        # demo (max |diff| 4.72e-6)
│   ├── verify_words_js.js   # JS-vs-Python check for the word demo
│   │                        # (segments exact, max prob |diff|
│   │                        # 3.10e-6)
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
│   ├── test_gan_v2.py       # GAN v2: gradient checks, v1
│   │                        # equivalence, save/load, bit-identical
│   │                        # resume, save guards, JS compatibility
│   ├── test_gan_v3.py       # GAN v3: label conditioning, AC-GAN
│   │                        # head, deep generator, save guards
│   ├── test_gan_v4.py       # DCGAN v4: conv grad checks vs
│   │                        # reference + finite differences,
│   │                        # full-generator dL/dz check, smoke test
│   ├── test_gpt_long.py     # long GPT: architecture unchanged,
│   │                        # recorded val loss reproduces, sample
│   │                        # reproduces
│   ├── test_emnist_letters.py # letter CNN: full-test accuracy,
│   │                        # canvas accuracy, JS parity
│   ├── test_words.py        # word pipeline: segmentation,
│   │                        # normalisation, touching-letters limit
│   ├── test_nn_api.py       # the easy API + registry (12 models,
│   │                        # all ready) + dataset loaders
│   ├── test_quickstart.py   # quickstart.py runs clean, exit 0
│   └── run_tests.py         # run the whole suite (372 tests)
├── examples/
│   ├── xor_example.py       # train XOR, print predictions + weights
│   ├── iris_example.py      # train Iris, print accuracy + confusion
│   ├── digit_example.py     # digit CNN / MLP in 3 lines
│   ├── letter_example.py    # letter CNN in 3 lines
│   ├── word_example.py      # word pipeline (digits until the
│   │                        # letters model landed; now letters)
│   ├── fashion_example.py   # Fashion-MNIST in 3 lines
│   ├── cifar_example.py     # CIFAR-10 in 3 lines
│   ├── gpt_example.py       # tiny GPT in 3 lines
│   ├── gan_example.py       # vanilla GAN in 3 lines
│   ├── regression_example.py # predict a number (R² = 1.00)
│   ├── quickstart_example.py # thin wrapper over quickstart.py
│   ├── gan_samples.txt      # GAN samples as ASCII art (honest: blobs)
│   ├── gan_samples_final.txt # final 12-epoch GAN samples (honest:
│   │                         # mode-collapsed bright textures,
│   │                         # no recognisable digit)
│   ├── gan_v2_samples.txt   # GAN v2 epoch-6 samples (honest: blobby
│   │                        # noise, no recognisable digit)
│   └── gan_v4_samples.txt   # DCGAN v4 pilot samples (honest:
│                            # structured blobs, no digits yet)
├── demo/
│   ├── index.html      # the demo page (XOR + draw a digit, letter,
│   │                    # or word -- one page, one honest line each)
│   ├── gpt.html        # tiny GPT text-generation demo
│   ├── gpt.js          # GPT inference in JavaScript
│   ├── gpt_weights.js  # trained GPT weights (exported, 300-step model;
│   │                    # 30-step weights kept locally at
│   │                    # gpt_weights.js.bak30 — local backup, not in the repo)
│   ├── gpt_long_weights.js # trained GPT weights, 3,250-step model
│   │                    # (the demo falls back to these if the
│   │                    # LR-decay weights fail to load)
│   ├── gpt_lrdecay_weights.js # trained GPT weights, 5,250-step
│   │                    # LR-decay model (first fallback)
│   ├── gpt_longrun_weights.js # trained GPT weights, long-run
│   │                    # full-corpus best-val model (the demo
│   │                    # loads these first, then LR-decay, then
│   │                    # the 3,250-step file, then 300-step)
│   ├── nn.js           # the XOR network in JavaScript
│   ├── script.js       # XOR canvas UI
│   ├── digit.js        # digit/letter/word canvas UI + JS inference
│   ├── cnn_digit.js    # CNN forward pass in JavaScript
│   ├── cnn_digit_weights.js # trained CNN demo weights (exported)
│   ├── cnn_letter.js   # letter CNN forward pass (26 outputs)
│   ├── letter_weights.js # trained letter demo weights (exported)
│   ├── word.js         # word segmentation + normalisation in JS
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
  The long GPT (val loss 1.9131, best 1.8903) was re-verified the
  same way from its saved weights (`tests/test_gpt_long.py`), and
  its demo weights in Node (logits 3.6e-15, greedy identical). The
  LR-decay GPT (val loss 1.7238, best 1.7238) was re-verified the
  same way (`tests/test_gpt_lrdecay.py`, `tests/test_nn_api.py`),
  and its demo weights in Node (logits 3.6e-15, greedy identical). The
  letter model (88.45% raw / 88.11% canvas) was re-verified from
  its saved weights on the full 20,800-image test set
  (`tools/verify_letter_model.py`: exact match). GAN v2 was
  re-verified from its saved weights (`tools/verify_gan_v2.py`:
  D(real) exact).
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
- **Generative models are honestly weak.** The GPT trained for 3,250
  steps (val loss 1.91, down from 2.44 at 300 steps) — its samples
  now contain ~69% real words with speaker labels and working
  punctuation, but still no coherent sentences, and greedy decoding
  repeats itself. The GAN was retrained for 12 epochs on 2,000
  images after a 3-config balance search, and reached near-equilibrium
  (D loss 0.7329, G loss 0.6973, 85% of generated images fool the
  discriminator) — but its samples are mode-collapsed bright-noise
  textures with no recognisable digit, so the score is not the
  story. GAN v2 (minibatch discrimination, 6 epochs on the full
  60,000 MNIST images) fixed the identical-output collapse but
  still drew no recognisable digits, and was stopped as a negative
  result. All three are real, measured, and labelled as what they
  are: a working start, not a finished generator. More data (and,
  for the GAN, architectural / diversity changes rather than more
  epochs) would fix both; pure-Python speed is what limits them here.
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
