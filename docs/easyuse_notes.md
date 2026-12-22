# Easy-use notes (Track 3) — integration fragments (historical)

> **Status 2026-12-21 (current truth; the rest of this file is the
> 2026-12-04 record and is kept as history — do NOT apply its
> fragments again):** integration is DONE. README has the
> quickstart + "Kya-kya kar sakte ho" sections (since updated:
> 15-model registry incl. `gan-v6`, `gpt-longrun`, `letters`,
> `words`; demo URL https://abhiyadav.cv/demo/; regression
> R² = 0.999, not 1.00), `quickstart.py` and `examples/` are
> shipped and re-verified in a fresh-clone copy on 2026-12-21
> (`benchmarks/use_ready_fresh_clone_2026-12-21.md` +
> `benchmarks/registry_sweep_pushready_2026-12-21.md`: registry
> **14/15** load+predict in a fresh clone (push ho chuka hai) — `gan-v6` and
> `gpt-longrun` both load fresh-clone from their demo JS weights
> (`demo/gan_v6_weights.js`, `demo/gpt_longrun_weights.js`; raw JSON
> stays local-only). `src/nn.py` + `src/gan_v2.py` +
> `data/gan_v2_model.json` teeno ab repo me hain, isliye 14/15
> fresh clone ka sach hai. Only `gan` (v1) remains
> local-only/HF by design). Push se pehle ki haalat (purani):
> 21 Dec 2026 audit par GitHub clone 11/15 tha aur beech wali
> simulation 12/15 thi — woh number ab laagu nahi hain.
> The registry status
> in §5 below (letters/words/gpt-long/gan-v2 "pending", letters
> "still training", 347-test counts, github.io URL) is superseded
> (test suite ab 590 tests / 45 files hai, 21 Dec 2026 static
> ginati; poori suite ki shartein README me hain)
> — README is the current source of truth. Public API ab 12 naam
> hai (`MLP`, `CNN`, `Text`, `ImageGen`, `ImageGenV6`, `Words`,
> `load`, `list_models`, `load_mnist`, `load_fashion`,
> `load_cifar10`, `show_image` — `dir(nn)` wahi dikhata hai);
> §5 wali 10-naam list 2026-12-04 ki historical hai.
> GPT ka current haal bhi neeche ke fragments se alag hai:
> shipped model `gpt-longrun` hai (15,000 total steps, best val
> 1.6178 step 14,250 par; big-sample real-word 83.19%
> (995/1196) vs purana baseline 84.29% (1030/1222), farak
> significant nahi p≈0.466, text ab bhi garbled — coherent
> sentences nahi). Continuation pilots dono pehle se tay bar
> (val8 < 1.6178 AUR real-word > 84.29%) par NOT MET rahe:
> pilot-1 val8 1.6221, real-word 83.87% (1014/1209); pilot-2
> val8 1.6193, real-word 83.97% (1011/1204). Badi training
> nahi hui, koi naya GPT model ship nahi hua. Temperature/
> decoding sweep 21 Dec 2026 ko complete ho chuka hai (round 231,
> `benchmarks/gpt_final_summary_2026-12-21.md`):
> temperature-confirm me T0.6 par real-word 89.77% (1123/1251)
> vs purane demo default T0.8 par 83.19% (995/1196), +6.57pp;
> text T0.6 par bhi garbled hai. Boss ne 21 Dec 2026 09:27 IST
> haan kaha: demo default 0.8 se 0.6 kar diya gaya hai
> (demo/gpt.html + demo/gpt.js, page par number/caveat update),
> push abhi pending hai — live page push tak 0.8 wala hi hai.
> Neeche §2 wala 300-step /
> val 2.44 GPT fragment 2026-12-04 ka hai, current demo model
> ka varnan nahi hai (poora current record
> `docs/gpt_long_notes.md` ke status banner me hai).
>
> Original 2026-12-04 notes follow. All numbers below were
> measured live on 2026-12-04; nothing was estimated.
>
> Windows note (21 Dec 2026): neeche ke historical fragments me
> jahan `python3 ...` command hai, Windows par wahan `python`
> (ya `py` launcher) chalao — `python3` aksar Microsoft Store
> khol deta hai. `PYTHONPATH` set karne ka cmd/PowerShell tareeka
> aur Store-stub ka ilaaj README ke "How to run" hisse ke Windows
> note me hai; historical command yahan badle nahi gaye hain.

Contents: (§1) the "3-line quickstart" README block, (§2) the README
"Kya-kya kar sakte ho" (What you can do) section, (§3) the exact
`demo/index.html` unification changes, (§4) the quickstart command +
its actual output, (§5) what Track 3 built + verification + the
registry status (ready vs pending) the integrator needs to know.

---

## 1. README block: the 3-line quickstart (add at the top of README.md)

Insert this block right after the intro paragraph (after "...all
measured." / before `## Try it live — no install`). It is the first
thing a new user should see. The usage is quoted verbatim from code
that was run and verified on 2026-12-04 (XOR 4/4 with the plain
defaults; see §4).

```markdown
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
t = load("gpt")          # tiny GPT, 300 steps, val loss 2.44
g = load("gan")          # vanilla GAN, fools its discriminator 85%
```

One command runs the whole tour (XOR + a tiny MNIST CNN run + a GPT
sample, ~45 seconds — first run downloads MNIST — exit 0):

```bash
python3 quickstart.py
```

Every model has `.fit()` / `.predict()`, generators add
`.generate()`, everything has `.save()` / `.load()`. Full API in
`src/nn.py`; one runnable example per task in `examples/`.
```

Notes for the integrator:
- The README intro currently says "**288/288 tests pass.**" — after
  Track 3 the suite is bigger, so update that line to the final
  count when merging. At Track 3 handover (2026-12-04): **347 tests,
  345 passing, 2 errors** — the 2 errors are Track 4's
  `tests/test_emnist_letters.py` (its `setUpClass` needs
  `data/emnist_letter_model.json`, which does not exist yet because
  the letters model is still training). Not a Track 3 issue: Track
  3's 35 new tests all pass and the original 288 all pass. Once
  Track 4's weights land, the honest line should be 347/347.
- The XOR line is the verified 3-liner (plain defaults, no extra
  arguments). The `MLP([784, 128, 10])` form from the original brief
  is intentionally NOT the headline example: with the plain defaults
  (1000 epochs) it would be far too slow on 60,000 MNIST images.
  The digit example uses `MLP([784, 128, 10], hidden="relu")` with
  `epochs=5` instead — see `examples/digit_example.py`.
- The `MLP` hidden default is `tanh`, not ReLU. Reason (measured):
  a small ReLU net falls into a dead-unit trap on XOR with seed 42
  (0.75 accuracy at any epoch count / learning rate tried), while
  tanh solves it 4/4 with the plain defaults. ReLU is still the
  right choice for deeper nets — the MNIST benchmarks use it, and
  the examples pass it explicitly.

---

## 2. README section: "Kya-kya kar sakte ho" (What you can do)

Insert this section right after the quickstart block from §1 (before
`## Try it live — no install`). One line per task: what it does +
example link + live demo link. Links are relative (they work on
GitHub); the live demo base URL was (2026-12-04)
`https://abhiyadavj2006-del.github.io/build-your-own-neural-network/demo/`
— now https://abhiyadav.cv/demo/ (the github.io URL 301-redirects
there; verified 2026-12-21).

```markdown
## Kya-kya kar sakte ho — what you can do with this repo

Every task is the same 3–5 lines (`src/nn.py`): build a model,
`.fit()` it, `.predict()` with it. Learn one task, you know them all.

| Task | What it does | Try it in Python | Try it live in your browser |
|---|---|---|---|
| Digits (0–9) | Read handwritten digits — CNN, test 98.17% | [digit_example.py](examples/digit_example.py) | [Draw a digit](demo/#digit) |
| Letters (A–Z) | Read handwritten letters — CNN on EMNIST Letters | [letter_example.py](examples/letter_example.py) | [Draw a letter](demo/#digit) (Digits/Letters toggle) |
| Words | Segment a drawn word into letters and read each one | [word_example.py](examples/word_example.py) | *No browser demo yet — Track 5, experimental* |
| Fashion | Classify clothes (T-shirt, trouser, sneaker…) — CNN, test 86.43% | [fashion_example.py](examples/fashion_example.py) | *No browser demo yet* |
| CIFAR-10 | Classify colour photos (cat, ship, truck…) — CNN, test 52.18% | [cifar_example.py](examples/cifar_example.py) | *No browser demo yet* |
| XOR | The classic non-linear problem — 2 → 4 → 1, 4/4 | [xor_example.py](examples/xor_example.py) | [XOR visualizer](demo/#xor) |
| Iris | Classify flowers from measurements — test 100% | [iris_example.py](examples/iris_example.py) | *No browser demo* |
| Regression | Predict a number instead of a class (R² = 1.00 on y = 2x + 1) | [regression_example.py](examples/regression_example.py) | *No browser demo* |
| Text (GPT) | A tiny transformer that continues your writing — 300 steps, val loss 2.44, still mostly garbled | [gpt_example.py](examples/gpt_example.py) | [GPT demo](demo/gpt.html) |
| Images (GAN) | A generator that draws 28×28 images — fools its discriminator 85%, but draws bright noise, not digits (mode collapse) | [gan_example.py](examples/gan_example.py) | [GAN demo](demo/gan.html) |

Pre-trained models, zero training: `from nn import load` then
`load("mnist")`, `load("mnist-cnn")`, `load("fashion")`,
`load("fashion-cnn")`, `load("cifar10")`, `load("gpt")`,
`load("gan")`. Run `python3 -c "from nn import list_models;
list_models()"` for the full list, including models still training
(`letters`, `words`, `gpt-long`, `gan-v2` — the registry says so
clearly instead of pretending they exist).
```

Notes for the integrator:
- "Letters" demo link points at the Digits/Letters toggle on the
  main demo page. That toggle and its text were added by Track 4 on
  2026-12-04 (the page already says "Draw a digit or a letter").
  Track 3 did **not** verify the letters toggle live (no live
  browser in this track) — Track 4 owns that verification. If the
  letters weights are not live yet when this section is merged, keep
  the row but change the demo cell to "*Letters demo landing with
  Track 4*" rather than linking it.
- The CIFAR-10 52.18% and GAN mode-collapse lines are deliberately
  honest: the small numbers are the measured results, not failures
  to hide. Do not round them up.
- The "Words" row has no browser demo: word recognition is
  experimental (Track 5) and has no demo page yet.

---

## 3. demo/index.html unification changes (exact edits)

Goal: every demo reachable from the one page, one honest line each.
The page already contains the XOR visualizer (top), the digit canvas
with the Digits/Letters toggle (Track 4, 2026-12-04), and a "More
demos" section linking GPT + GAN. Do **not** rebuild those sections
and do **not** touch the Letters toggle — only add navigation, anchor
ids, and one-line descriptions around them.

### Edit 1 — page title (line 6)

Old:
```html
<title>Build Your Own Neural Network — XOR Visualizer &amp; Digit Recognizer</title>
```
New:
```html
<title>Build Your Own Neural Network — Demos: XOR, Digits, Letters, GPT, GAN</title>
```

### Edit 2 — add anchor ids

- `<h1>Build Your Own Neural Network — XOR Visualizer</h1>` →
  `<h1 id="xor">Build Your Own Neural Network — Demos</h1>` and keep
  the existing XOR intro paragraph under it. (The h1 text change is
  optional; the `id="xor"` is what the README links need.)
- `<h2>Draw a digit or a letter</h2>` →
  `<h2 id="digit">Draw a digit or a letter</h2>`
- `<h2>More demos</h2>` → `<h2 id="more-demos">More demos</h2>`

### Edit 3 — add a demo index directly under the h1 intro paragraph

Insert after the first `<p>` under the h1 (the "trained entirely
from scratch" paragraph), before the XOR `<canvas>`:

```html
<p><b>All demos on one page:</b>
<a href="#xor">XOR</a> ·
<a href="#digit">Digits &amp; Letters</a> ·
<a href="gpt.html">GPT</a> ·
<a href="gan.html">GAN</a> ·
<a href="https://github.com/abhiyadavj2006-del/build-your-own-neural-network/blob/main/quickstart.py">Python quickstart</a></p>
```

### Edit 4 — replace the "More demos" section with the unified list

Old (from `<h2>More demos</h2>` to the "Back to the repository" link):
```html
<h2>More demos</h2>
<p><a href="gpt.html">Try the tiny GPT demo →</a> — a 107k-parameter Transformer trained from scratch that generates text in your browser. Honest status: after only 300 training steps the text is still mostly garbled, with real words and Shakespeare-like fragments — the page says so.</p>

<p><a href="gan.html">Try the vanilla GAN demo →</a> — the generator from
<code>src/gan.py</code> draws 28&times;28 images live in your browser
(weights fetched from
<a href="https://huggingface.co/Abhi-yadav1/gan-mnist">Hugging Face</a>).
Honest warning on the page: the generator is mode-collapsed, so what it
draws is bright noise, not digits — it fools the discriminator 85% of
the time without learning digit shapes.</p>

<p><a href="https://github.com/abhiyadavj2006-del/build-your-own-neural-network">Back to the repository →</a></p>
```
New:
```html
<h2 id="more-demos">More demos</h2>
<p><a href="#xor">XOR visualizer ↑</a> — click the canvas: a tiny 2 → 4 → 1 network, trained from scratch in plain JavaScript, classifies every point live. Retrain with a new seed and watch a different network solve the same problem.</p>

<p><a href="#digit">Digits &amp; Letters ↑</a> — draw a digit (0–9) or a letter (A–Z) and a small CNN reads it live. Digits: 96.87% raw / 97.02% canvas on the full 10,000-image MNIST test set, 5/5 on hand-drawn digits in a live browser test.</p>

<p><a href="gpt.html">Tiny GPT demo →</a> — a 107k-parameter Transformer trained from scratch that generates text in your browser. Honest status: after only 300 training steps the text is still mostly garbled, with real words and Shakespeare-like fragments — the page says so.</p>

<p><a href="gan.html">Vanilla GAN demo →</a> — the generator from
<code>src/gan.py</code> draws 28&times;28 images live in your browser
(weights fetched from
<a href="https://huggingface.co/Abhi-yadav1/gan-mnist">Hugging Face</a>).
Honest warning on the page: the generator is mode-collapsed, so what it
draws is bright noise, not digits — it fools the discriminator 85% of
the time without learning digit shapes.</p>

<p><b>Prefer Python?</b> Every demo above has a 3-line Python twin:
<code>python3 quickstart.py</code> runs XOR + MNIST + GPT in ~40&nbsp;seconds,
and <code>examples/</code> has one runnable script per task
(digits, letters, words, fashion, CIFAR-10, GPT, GAN, regression).
Pre-trained models load in one line: <code>from nn import load;
load("mnist")</code>.</p>

<p><a href="https://github.com/abhiyadavj2006-del/build-your-own-neural-network">Back to the repository →</a></p>
```

Notes for the integrator:
- The GPT and GAN paragraphs are unchanged from the current page —
  only the XOR / Digits / Python paragraphs are new.
- The Digits &amp; Letters line quotes the digit numbers only. The
  letters numbers belong to Track 4: add the EMNIST Letters accuracy
  here only when Track 4 reports a measured number; until then the
  toggle's own section text (already on the page) is the source of
  truth for letters.
- No Fashion / CIFAR / word demo exists in the browser, so none is
  linked — the Python paragraph covers them via `examples/`.

---

## 4. Quickstart command + actual output

Command (from the repository root, fresh checkout, Python 3.8+,
nothing to install; downloads `data/mnist.npz` once if missing):

```bash
python3 quickstart.py
```

Actual output, measured 2026-12-04 (exit 0, 37.6 s wall clock):

```
================================================================
Build Your Own Neural Network -- quickstart (stdlib only)
================================================================

[1/3] XOR -- can a tiny network learn exclusive-or?
NeuralNetwork [2, 4, 1]  loss=bce
  Dense 2 -> 4 (8 weights + 4 biases)
  Activation(tanh)
  Dense 4 -> 1 (4 weights + 1 biases)
  Activation(sigmoid)
  Total trainable parameters: 17
  trained in 0.2s, final loss 0.0476
    [0, 0] -> 0.0143 (true 0, predicted 0)
    [0, 1] -> 0.9391 (true 1, predicted 1)
    [1, 0] -> 0.9572 (true 1, predicted 1)
    [1, 1] -> 0.0669 (true 0, predicted 0)
  XOR accuracy: 100% (4/4)

[2/3] MNIST-quick -- a small CNN, 200 train / 100 test, 1 epoch
  loaded MNIST: 200 train / 100 test images
CNN  1x28x28 -> downscale 14x14 -> Conv2D(8, 3x3, ReLU) -> MaxPool2D(2x2)
     -> flatten (288) -> Dense(64, ReLU) -> Dense(10, softmax)  loss=ce
  Conv2D  1 -> 8  (80 params)
  Dense   288 -> 64  (18496 params)
  Dense   64 -> 10  (650 params)
  Total trainable parameters: 19226
  trained in 3.6s, final loss 2.2376
  train accuracy: 58.0% (115/200)
  test  accuracy: 57.0% (56/100)
  (1 epoch on 200 images is a smoke test, not a benchmark -- the full CNN scores 98.17% on all 10,000 test images.)

[3/3] GPT sample -- a tiny transformer, 30 training steps
Text (tiny GPT)  vocab=49 n_layer=1 n_embd=16 n_head=2 block_size=16
  Total trainable parameters: 4,865
  trained in 5.5s, val loss 4.24 -> 3.37
  prompt: 'To be, or not to be'
  generated: 'To be, or not to beY!l ga e d  ds Akvhby tN  Ts,ilah  :ndSidRsnBhftoRy do!e nph'
  (30 steps on a tiny model: real letters and punctuation, no coherent words yet -- that is what 30 steps buys. The shipped model, load('gpt'), trained 300 steps.)

================================================================
QUICKSTART DONE in 37.6s -- XOR 4/4, MNIST-quick ok, GPT sample ok
Next steps: python3 examples/digit_example.py, examples/gpt_example.py, examples/gan_example.py -- or from nn import load; load('mnist') in your own script.
================================================================
```

What it prints, in short: XOR 4/4 (0.2 s), MNIST-quick CNN 1 epoch on
200 images → 57.0% test (56/100, honest smoke-test number), GPT 30
steps → val loss 4.24 → 3.37 and a garbled-but-real-letters sample.
Timings vary a little run to run (MNIST train 3.6–5.1 s, GPT 5.5–8 s);
the accuracies are deterministic for the fixed seeds (XOR 4/4,
MNIST-quick 57.0%, GPT sample text as above with seed 7).

---

## 5. What Track 3 built, verification, registry status

### Files created

- `src/nn.py` — the unified API (single flat module, not a package:
  this codebase is flat modules and every example does
  `sys.path.insert(0, "src")`; a package would have changed the
  import convention for no benefit). `MLP`, `CNN`, `Text`,
  `ImageGen`, `load`, `list_models`, `load_mnist`, `load_fashion`,
  `load_cifar10`, `show_image`.
- `quickstart.py` — one-command demo (repo root).
- `examples/quickstart_example.py` — thin wrapper (`python3
  examples/quickstart_example.py` runs the same demo).
- `examples/digit_example.py`, `examples/letter_example.py`,
  `examples/word_example.py`, `examples/fashion_example.py`,
  `examples/cifar_example.py`, `examples/gpt_example.py`,
  `examples/gan_example.py`, `examples/regression_example.py` —
  one runnable example per task, core under 10 lines each.
- `tests/test_nn_api.py` (33 tests), `tests/test_quickstart.py`
  (2 tests).
- `docs/easyuse_notes.md` — this file.

### Files changed (one, additive only)

- `src/neuralnet.py` — added a `"linear"` activation (identity +
  derivative 1) and its entry in `ACTIVATIONS`, so regression is
  possible. No existing line changed; no existing behaviour changed.
  Needed because the vision requires regression and the old outputs
  were only sigmoid/softmax (+tanh/relu, both squashing).

### Files NOT touched (per brief)

`README.md`, `demo/index.html` (fragments for both are in §1–§3
above). No push to GitHub or Hugging Face. No long training runs.

### Design: the unified API

Every model has `.fit()` / `.predict()` (+ `.predict_proba()` where
it means something, `.score()`, `.summary()`), generators add
`.generate()`, everything has `.save()` / `.load()`. `predict()`
takes one sample or a batch and returns one answer or a list.
- `MLP(sizes, hidden="tanh", task="classification"|"regression")` —
  wraps `NeuralNetwork`. 1 output → sigmoid/BCE, >1 → softmax/CE,
  regression → linear/MSE. `fit()` accepts int labels, one-hot
  lists, or plain numbers. `score()` = accuracy (classification)
  or R² (regression).
- `CNN(num_classes=10, channels=1, size=28, ...)` — wraps the exact
  TinyCNN architecture from `benchmarks/run_cnn.py` (Conv2D 8×3×3 →
  MaxPool → Dense 64 → softmax), Adam. `size`/`channels` describe
  the raw image (28×28×1 MNIST/Fashion/letters, 32×32×3 CIFAR-10);
  the 2× downscale matches the benchmarks.
- `Text(text=...|corpus_path=..., n_layer=1, n_embd=32, ...)` —
  wraps `gpt.GPT` + `CharTokenizer`. Tiny defaults so `fit()` takes
  seconds; `generate()` returns the full text.
- `ImageGen(latent_dim=100, hidden_dim=256, ...)` — wraps `gan.GAN`.
  `generate(n, seed)` returns images in [-1, 1];
  `discriminate(x)` returns P(real). `fit()` accepts raw MNIST rows
  (0–255), [0, 1] floats, or [-1, 1] floats and rescales.
- `load(name)` / `list_models()` — the registry. Loaders understand
  both the repo's checkpoint format and the older shipped formats
  (`data/mnist_model.json`, `data/cnn_model.json`,
  `data/cifar10_model.json`, `data/gpt_model_300.json`,
  `data/gan_model.json` — config inferred from weight shapes where
  the file stores none). Shipped MNIST/Fashion MLPs were trained on
  14×14 downscaled inputs, so the registry attaches that
  preprocessing and `predict()` still takes raw 784-pixel rows.

### Registry status (2026-12-04) — ready vs pending

Ready now (weights exist in `data/`, verified by loading +
predicting in tests): `mnist` (MLP, test 96.31%), `mnist-cnn`
(98.17%), `digit-cnn` (live-demo CNN, raw 96.87% / canvas 97.02%),
`fashion` (MLP, 84.85%), `fashion-cnn` (86.43%), `cifar10` (CNN,
52.18%), `gpt` (GPT-300, val loss 2.44), `gan` (GAN v1, fool rate
85%, mode-collapsed — stated on the tin).

Pending (registry entries exist, `load()` raises a clear
`RuntimeError` instead of pretending — no code changes needed when
the weights land, only the entry flips to ready):
- `letters` — Track 4, EMNIST Letters CNN in training.
- `words` — Track 5, experimental word pipeline; needs `letters`.
- `gpt-long` — Track 2, GPT trained to its val-loss plateau.
- `gan-v2` — Track 1, GAN with minibatch discrimination / feature
  matching.

### Verification (all run 2026-12-04, this VM)

- Baseline before Track 3: **288 tests, OK** (276 s).
- New tests: `tests/test_nn_api.py` **33/33 OK** (~54 s),
  `tests/test_quickstart.py` **2/2 OK** (~73 s, two real
  quickstart subprocess runs).
- Full suite at the end: **347 tests, 345 passing, 2 errors**
  (594 s). The 2 errors are Track 4's new
  `tests/test_emnist_letters.py` — both `setUpClass` fail with
  `FileNotFoundError: data/emnist_letter_model.json` because the
  letters weights are still training. Track 3's 35 new tests all
  pass and the original 288 all pass (0 failures anywhere). Note the
  count grew while Track 3 worked: Track 4 added 24 letters tests
  mid-session, so the suite went 288 → 347, not 288 → 323.
- All 9 examples run clean (exit 0), real measured results:
  digit CNN 99.5% / MLP 98.5% on 200 test images (own 1-epoch CNN
  51.0%, honestly labelled a smoke test); letter example shows the
  pending status then the same pipeline on digits (5/5); word
  example segments "72" and classifies it "72"; fashion CNN+MLP
  87.0% on 200; CIFAR-10 CNN 63.0% on 100 (subset; full test is
  52.18%); GPT-300 sample is Shakespeare-like fragments; GAN
  samples are honest bright noise; regression R² = 0.999.
- `python3 quickstart.py`: exit 0, ~38 s, output in §4.
- `__pycache__` cleaned at the end (see below).
- No existing API or shipped file broken: the only change to an
  existing file is the additive `linear` activation, and every
  pre-existing test passes (the suite's only 2 errors are Track 4's
  missing letters weights, above).

### Things the integrator / other tracks should know

- Track 4 already edited `demo/index.html` (Digits/Letters toggle
  + text claiming EMNIST Letters training). Track 3 did not verify
  the letters toggle live and did not touch it — see §2/§3 notes.
- `load("mnist")` models re-apply their 14×14 preprocessing on
  every registry load. A model saved from one with `MLP.save()` and
  reloaded with `MLP.load()` expects 196-dim inputs — documented in
  `MLP.save()`'s docstring; load through the registry again to get
  raw-image behaviour back.
- `load_cifar10()` needs numpy installed to unpickle the official
  batches (same documented exception as `benchmarks/run_cifar10.py`;
  the network itself is pure stdlib). It is installed in this VM.
- The quickstart's MNIST-quick accuracy (57.0%) and the GPT sample
  text are deterministic for the fixed seeds; timings vary.
