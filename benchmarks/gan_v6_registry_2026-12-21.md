# GAN v6 registry + fresh-clone honesty audit — 2026-12-21

Boss: "Neural network wala aage karo" + "Puri tarah se isko use ke
liye taiyar karo". Local work only: **nothing pushed to GitHub,
nothing uploaded to Hugging Face, live demo untouched.** This note
is the push-ready record; the push decision is Boss's.

## Kya banaya

`load("gan-v6")` ab registry me hai (`src/nn.py`), aur fresh clone
me sirf repo files se chalta hai:

```python
import sys; sys.path.insert(0, "src")
from nn import load, show_image
g = load("gan-v6")
imgs = g.generate(n=8, digit=7, seed=1)   # 8 images of digit 7
imgs = g.generate(digits=[0, 1, 2], seed=1)
print(show_image(imgs[0]))
print(g.summary())
```

- Return type naya `ImageGenV6` hai (ImageGen se alag, kyunki v6
  conditional hai: `generate(n, digit= / digits=, seed=)`; images
  flat 784 floats in [-1, 1], ImageGen wali hi convention).
  `load("gan")` **unchanged v1** hai, `load("gan-v2")` bhi waisa
  hi hai — koi silent model swap nahi.
- `discriminate(x)`, `summary()`, `save(path)` /
  `ImageGenV6.load(path)` (demo JS ya raw JSON, dono) hain.
  `fit()` jaan-bujh kar `NotImplementedError` deta hai: shipped v6
  is API me inference-only hai, retraining `src/gan_v6.py` +
  `benchmarks/run_gan_v6.py` se hota hai (centroids + frozen
  critic chahiye; generic `.fit(X)` kuch aur hi train kar deta).
- Seed convention ImageGen jaisi: digit/digits diye hon to noise
  exactly `random.Random(seed).gauss(0, 1)` image order me.
- Load time measured ~0.59 s, generation ~0.04 s/image (C kernel
  wali is machine par; pure-Python fallback slower hai, neeche).

## Weights kahan se aate hain (conversion path)

`demo/gan_v6_weights.js` (1,750,418 bytes, repo me hai) ka format:
header comment, `const GAN_V6_INFO = {...};`, phir
`const GAN_V6_WEIGHTS = {...};` jahan weights object plain JSON hai
(`tools/export_gan_v6_weights.py` likhta hai, floats 6 decimals
rounded), phir CommonJS shim. Isliye stdlib se parse hota hai:
marker dhoondo, `json.JSONDecoder().raw_decode(...)` — koi
JavaScript execute nahi hota. Parsed dict ke layer shapes exact
validate hote hain (186,274 params: generator fc1 172480+1568,
conv1 4608+16, conv2 1152+8, conv3 72+1; discriminator conv1
144+16, conv2 4608+32, fc 1568+1), galat/truncated file par clear
`ValueError`.

**Order: demo JS pehle, local raw JSON sirf fallback** (agar JS
file missing ho). Wajah: registry ka vaada hai "repo files se
chale", aur ek naam ka matlab har jagah ek hi model hona chahiye.
Agar local `data/gan_v6_full_model.json` (local/HF only, repo me
nahi) pehle jeet-ta, to Boss ki machine full-precision weights
chalati aur fresh clone rounded wale — aur local test fresh-clone
path ko prove hi nahi karta. Object `.weights_source` me record
karta hai ki file kaunsi padhi gayi.

Ek sach aur: JS export training hyper-parameters carry nahi karta
(sirf format/latent_dim/n_classes/alpha + weights). Bina fix ke
underlying object constructor defaults report karta (lr_d 2e-4,
fm_weight 0.1) — jinse ye model train **nahi** hua tha. Isliye
registry loader trained values set karta hai
(`benchmarks/gan_v6_full_results.json` se: seed 42, lr_g 2e-4,
lr_d 1e-4, beta1 0.5, fm_weight 0.25). Ye sirf
summary/retraining ko affect karte hain, generate ko nahi.

Dependency jo chhupayi nahi gayi: `GANv6` construction frozen
critic weights `data/cnn_digit_model.json` bhi load karta hai
(repo file, digit-cnn wali). Generation ko critic nahi chahiye,
lekin object asli training class hai isliye aadha-bana nahi
chhoda; file missing ho to error exactly batata hai kaunsi file
aur `git checkout -- data/cnn_digit_model.json` se restore.

## Parity numbers (measured 2026-12-21, fixed seeds)

JS-rounded weights (registry path) vs full-precision raw JSON
(`data/gan_v6_full_model.json`, local present tha):

| check | protocol | result |
|---|---|---|
| max weight diff | saare 186,274 params | 5.00e-07 (6-decimal rounding ki hadd) |
| max pixel diff | seed 123 noise, digits 0/1/5/9/3 (demo-check cases) | **4.13e-05** |
| max discriminator diff | wahi 5 cases | 6.62e-06 |

Matlab rounding ka cost measured hai, guessed nahi: pixel scale
[-1, 1] par 4e-05 — dikhai dene wala farak nahi, lekin zero bhi
nahi, isliye registry entry aur docstring "6-decimal rounded"
saaf kehte hain. `save()` JS-loaded model se rounded values hi
save karega, ye bhi docstring me likha hai.

## Conditional accuracy — naya chhota check + purane numbers

Naya check, registry-loaded (JS-rounded) model par, seed 20261221,
20/digit = **200 samples** (digits block order 0..9):

| classifier | correct | per-digit (0..9) |
|---|---|---|
| frozen critic (training wala) | **197/200 = 98.5%** | 19,20,20,20,20,19,20,20,20,19 |
| independent MLP (`load("mnist")`) | **195/200 = 97.5%** | 19,20,20,20,20,18,20,20,20,18 |
| independent CNN (`load("mnist-cnn")`) | **194/200 = 97.0%** | 18,19,20,19,20,18,20,20,20,20 |

Ye 200-sample sanity check hai, headline nahi — headline purana
verified fresh-1,000 independent eval hi rehta hai: **MLP 97.0% /
CNN 96.2%**, critic 98.2% usi set par, original 200 par critic
198/200 = 99.0% (teaching-to-test caveat ke saath;
`benchmarks/gan_v6_independent_eval.json`). Naya check sirf ye
prove karta hai ki JS-rounded registry path bhi wahi digit banata
hai. Digit 5 ab bhi sabse kamzor hai (18-19/20 yahan, ~88-89%
fresh-1,000 par). Digits readable hain lekin real MNIST se mote /
noisier — clean MNIST nahi. Discriminator collapsed hai
(P(real) real 0.455 / fake 0.431), isliye `discriminate()` realism
score nahi hai; ye registry entry, class docstring aur summary
teeno me likha hai.

## Fresh-clone proof (method)

`tests/test_gan_v6_registry.py::TestFreshCloneSimulation` temp dir
me **sirf ye repo files** copy karta hai: `src/*.py`,
`demo/gan_v6_weights.js`, `data/cnn_digit_model.json`. Explicitly
**nahi** copy hote: `data/gan_v6_full_model.json` (local raw
weights), `data/gan_model.json`, `data/gpt_model_longrun_best.json`
(dono local-only registry weights), aur `src/accel/*.so`
(gitignored C kernel). Phir subprocess (cwd=temp, PYTHONPATH
hataya hua) `load("gan-v6")` karke digit 7 seed 1 generate karta
hai; image ka sum local (C-kernel) image se 1e-4 ke andar match
karta hai, aur `weights_source` demo JS hi hota hai.

### Isi proof ne ek asli bug pakda (fix bhi kiya)

Pehli baar fresh-clone simulation **fail** hua:
`flat_matmul_T: inner sizes differ (110 != 1568)`.
`src/gan_v2.py::_matmul` ka pure-Python fallback galat tha — wo
`flat_matmul_T(FlatMatrix(a, m, k), FlatMatrix(b, k, n))` bulata
tha, jabki `flat_matmul_T` ko already-transposed `Bt (n x k)`
chahiye; `b` yahan B khud hai `(k x n)`. Har non-square multiply
par error. C kernel wali machine par ye bug chhupa raha, lekin
fresh clone me `.so` gitignored hai — matlab **gan-v2, aur v4/v5/v6
chain, bina C kernel ke toote hue the**. Fix ek line hai:
`flat_matmul(FlatMatrix(a, m, k), FlatMatrix(b, k, n))`
(`src/gan_v2.py`, comment ke saath; C path bilkul untouched).
Ye file meri original ownership (src/nn.py) se bahar thi, lekin
bina iske gan-v6 fresh-clone vaada jhootha rehta, isliye minimal
fix karke yahan aur report me saaf flag kiya hai.

## Registry fresh-clone audit (saare 15 entries)

Har entry ab ya to repo files se chalta hai, ya registry me
`local_only` + `missing_help` ke saath saaf likha hai ki kya
missing hai aur kaise milega. `list_models()` har row me
`fresh_clone` status deta hai aur local-only entries ke neeche
print bhi karta hai. `load()` koi bhi loader chalane se pehle
weights file + `needs` files check karta hai; missing ho to
`FileNotFoundError` exact file, wajah aur remedy ke saath —
cryptic crash nahi, silent model-swap nahi.

| entry | fresh clone | files |
|---|---|---|
| mnist | repo only | data/mnist_model.json |
| mnist-cnn | repo only | data/cnn_model.json |
| digit-cnn | repo only | data/cnn_digit_model.json |
| fashion | repo only | data/fashion_mlp_model.json |
| fashion-cnn | repo only | data/fashion_cnn_model.json |
| cifar10 | repo only | data/cifar10_model.json |
| gpt | repo only | data/gpt_model_300.json + data/tiny_shakespeare.txt (tokenizer corpus) |
| **gan** | **local-only** | data/gan_model.json gitignored hai; HF `Abhi-yadav1/gan-mnist` se download karke wahi rakho, ya benchmarks/run_gan.py se retrain; digits ke liye load("gan-v6") |
| letters | repo only | data/emnist_letter_model.json |
| words | repo only | data/emnist_letter_model.json + benchmarks/run_emnist_letters.py, benchmarks/run_cnn.py, tools/export_digit_model_aug.py (wordrec imports) |
| gpt-long | repo only | data/gpt_model_long.json + corpus |
| gpt-lrdecay | repo only | data/gpt_model_lrdecay.json + corpus |
| **gpt-longrun** | **local-only** | data/gpt_model_longrun_best.json local hai; demo/gpt_longrun_weights.js browser ke liye hai, **Python loader use abhi nahi padhta** — error me retrain (benchmarks/run_gpt_longrun.py) / copy / load("gpt-lrdecay") (val 1.7238, repo me hai) saaf likha hai |
| gan-v2 | repo only | data/gan_v2_model.json (upar wale fallback fix ke baad bina C kernel ke bhi) |
| gan-v6 | repo only | demo/gan_v6_weights.js + data/cnn_digit_model.json (critic) |

`Text.load()` ka corpus-missing error bhi saaf kiya gaya (shipped
GPT weights tokenizer store nahi karte). README/quickstart is
round me dusra agent sambhal raha hai — yahan se README edit nahi
kiya gaya.

## Tests (measured)

- `python3 tests/test_gan_v6_registry.py` — **15 tests, OK**
  (~9.2 s): registry entry honesty, list_models fresh-clone
  status, JS-first loading, shape/range/determinism, seed-noise
  convention, bad-args, discriminate/summary, fit refusal,
  save/load round-trip, wrong-file rejection, 20-sample
  conditional sanity (critic 20/20, MLP 19/20 measured; thresholds
  17/16 floor ke saath), raw-JSON parity (local ho tab), load("gan")
  v1 unchanged, fresh-clone simulation (gan-v6 works; gan aur
  gpt-longrun ke error messages me HF/retrain/alternative).
- `python3 tests/test_nn_api.py` — **40 tests, OK** (~113.7 s
  parallel load ke saath). Isme sirf registry count 14 -> 15 aur
  ready-list me "gan-v6" joda gaya, warna naya entry us test ko
  fail karta.
- `tests.test_gan_v2.TestMatmulBackend + TestBatchedDense` —
  4 tests, OK (fallback fix ke baad; C path par bhi koi regression
  nahi).

## Caveats (sach, chhupaya nahi)

- Is workspace me `.git` nahi hai, isliye "repo me hai" ka saboot
  `.gitignore` + registry + demo/task record se hai, `git ls-files`
  se verify nahi ho paya. Push se pehle ek baar tracked-files
  check kar lena: khaas taur par `demo/gan_v6_weights.js`,
  `data/cnn_digit_model.json`, `data/gan_v2_model.json`,
  `data/tiny_shakespeare.txt`.
- JS weights 6-decimal rounded hain (max pixel diff 4.13e-05,
  upar). Full-precision chahiye to local/HF raw JSON
  `ImageGenV6.load("data/gan_v6_full_model.json")` se padho.
- `gpt-longrun` ka Python JS-loader abhi bhi nahi banaya gaya —
  gan-v6 wala parse pattern wahan bhi lag sakta hai, lekin GPT
  track dusre agent ke paas tha; is round me sirf error/documentation
  honest kiya gaya hai. Ye agla natural kaam hai.
- `load("gan")` fresh clone me ab bhi nahi chalega jab tak HF se
  file na aaye — ye jaan-bujh kar hai (v1 hi rahega, swap nahi),
  lekin ab error aur registry dono pehle se bata dete hain.
- Ek purani inconsistency dikhi, chhua nahi (letters track mera
  nahi tha): `src/nn.py` module docstring aur Words summary
  letters test 88.45% kehte hain, registry entry 87.79% kehta hai.
  Kaunsa sahi hai, letters wale round ko verify karna chahiye.
- "Perfect/final" claim nahi hai: 200-sample check chhota hai,
  digit 5 kamzor hai, strokes mote/noisy hain, discriminator
  collapsed hai.

## Files changed (push-ready list)

- `src/nn.py` — ImageGenV6 + JS weights parser/validator +
  registry `gan-v6` entry + fresh-clone audit (`local_only`,
  `needs`, `missing_help`, `_check_registry_files`,
  `list_models` fresh_clone status) + Text.load corpus error.
- `src/gan_v2.py` — **ek-line pure-Python matmul fallback fix**
  (fresh-clone bug, upar) + docstring shabd.
- `tests/test_gan_v6_registry.py` — naya, 15 tests.
- `tests/test_nn_api.py` — registry count 14 -> 15, ready-list me
  gan-v6 (sirf itna).
- `benchmarks/gan_v6_registry_2026-12-21.md` — ye note.

Nahi chhua: `demo/*.html`, `demo/gan_v6_weights.js`, README,
quickstart, examples, `src/gpt.py`, `src/sequence.py`, GPT
benchmarks. Backups (repo ke bahar):
`~/workspace/backups-neural-network-2026-12-21/` (nn.py,
test_nn_api.py, gan_v2.py originals).
