# GAN v6 FULL — independent-classifier check: 99% wala number kitna sach hai? — 2026-12-12

Local work only. Kuch push nahi, kuch upload nahi, demo change nahi,
koi existing file modify nahi (md5 before/after same, JSON me record
hai). Ye check sirf isliye kiya gaya taaki demo-weights / HF-upload
ka faisla sahi number par ho — ye un dono options ko pre-empt nahi
karta.

## Sawaal kya tha

Full run ka headline tha **99.0% (198/200) conditional accuracy** —
lekin ye usi frozen critic (`data/cnn_digit_model.json`) par measure
hua tha jiske 64-dim hidden features ko feature-matching loss
optimise karta tha. Matlab kuch had tak "teaching to the test": jo
teacher padha raha tha, wahi exam le raha tha.

Is check me generated samples ko **do aise classifiers** se score
kiya gaya jinka GAN training me koi role nahi tha:

- **Independent CNN** — `data/cnn_model.json`, plain MNIST par trained
  TinyCNN, reported **98.17%** full test. Architecture critic jaisi
  hi hai, lekin weights aur training alag hain (koi augmentation
  nahi; critic canvas/augmented data par trained tha).
- **Independent MLP** — `data/mnist_model.json`, 196→64→10 MLP,
  reported **96.31%** full test. Ye architecture ke hisaab se sabse
  zyada independent hai.

Teeno classifiers ka input format code se verify karke match kiya
gaya: 28×28 tanh image → `(v+1)/2` se [0,1] → 2×2 block-average
downscale → flat 14×14 (196 values). Yehi format original
conditional eval aur dono classifiers ki training me use hua tha.

## Pehle classifiers khud verify kiye (real MNIST par)

First 1,000 real MNIST test images par:

| classifier | first-1000 accuracy | reported full-test |
|---|---|---|
| critic (cnn_digit) | 960/1000 = 96.0% | 96.87% |
| independent CNN | 984/1000 = 98.4% | 98.17% |
| independent MLP | 964/1000 = 96.4% | 96.31% |

Teeno apne reported number ke aas-paas reproduce hue — matlab
loading/preprocessing sahi hai, aur inke GAN numbers bharose ke
laayak hain.

## Sample sets

- **Set A — original 200 ka exact replay.** Checkpoint
  (`data/gan_v6_full_checkpoint.json`) me epoch-10 ke end ka RNG
  state saved tha. Use restore karke driver ka exact eval order
  replay kiya: pehle 200 unconditional fakes, phir digit 0..9 ke
  order me 20-20 conditional samples. Critic ne bilkul wahi result
  diya jo original run me tha — **198/200, sirf 5 aur 9 par 19/20**
  — isse confirm hai ki ye wahi original 200 images hain, koi nayi
  sampling nahi.
- **Set B — fresh bada set.** 100 per digit = **1,000 samples**,
  fixed seed 20261213, digit 0..9 order me. Ye batata hai ki number
  sirf us ek 200-wale set ki kismat tha ya general hai.

## Results

| sample set | critic (training wala) | independent CNN | independent MLP |
|---|---|---|---|
| A: original 200 (exact replay) | **198/200 = 99.0%** (conf 0.979) | **195/200 = 97.5%** (conf 0.979) | **197/200 = 98.5%** (conf 0.959) |
| B: fresh 1,000 | 982/1000 = 98.2% (conf 0.977) | **962/1000 = 96.2%** (conf 0.972) | **970/1000 = 97.0%** (conf 0.959) |

95% confidence interval (fresh 1,000 par): critic 97.2–98.9%,
independent CNN 94.8–97.2%, independent MLP 95.7–97.9%.

## Per-digit weak spots (fresh 1,000)

- **Digit 5 sabse kamzor hai, teeno classifiers par** — critic
  89/100, CNN 88/100, MLP 89/100. Generated 5 aksar 9, 8 ya 3 padha
  jata hai (CNN: 5→9 aath baar; MLP: 5→8 saat baar; critic: 5→3
  paanch baar).
- Uske baad 3 aur 9: CNN par 3 = 92/100 (3→8, 3→9), MLP par
  9 = 90/100 (9→4 dus baar — sabse bada single confusion).
- 0, 2, 6 lagbhag perfect hain (99–100/100 teeno par). Medium pilot
  ke kamzor 1 aur 9 ab 1 = 96–100/100 aur 9 = 90–99/100 par hain.
- Predicted-class histogram balanced hai (koi ek digit dominate
  nahi karta) — mode collapse ka koi sign nahi. Teeno classifiers
  aapas me 94.8–95.9% predictions par agree karte hain (fresh set).

## Verdict — 99% hold karta hai ya nahi?

**Lagbhag haan, thoda sa inflated tha.** Sach ye hai:

1. Independent classifiers par bhi accuracy **96–98.5%** hai. Ye
   "teaching to the test" wala dhokha nahi nikla — generator sach
   me sahi digit banata hai, sirf critic ko khush karne wale
   texture nahi. Agar aisa hota to independent number bahut neeche
   girta.
2. Lekin **99.0% headline thoda optimistic hai**, do wajah se:
   (a) wahi critic exam le raha tha — same fresh set par critic
   independent CNN se 2.0 points aur MLP se 1.2 points upar hai;
   (b) original 200 wala set thoda lucky tha — critic khud fresh
   1,000 par 98.2% deta hai, 99.0% nahi.
3. **Honest number jo bahar bolna chahiye: "independent classifiers
   par ~96–97% conditional accuracy (1,000 fresh samples), critic
   par 98.2%; original 200 par 99.0%."** Ye ab bhi ek strong result
   hai — real MNIST par khud classifiers 96–98% par hain, aur
   generated digits unke liye lagbhag utne hi readable hain jitne
   real digits.

## Caveats (ye bhi sach hai)

- Dono independent classifiers bhi **usi MNIST distribution** par
  trained hain jispar GAN trained tha. Ye check "critic ko fool
  kiya ya nahi" ka jawab deta hai, "insaan ko digit dikhta hai ya
  nahi" ka final jawab visual samples hi hain (20/20 readable,
  full-run summary me).
- Independent CNN ki architecture critic jaisi hi hai (weights/
  training alag). MLP architecture bhi alag hai aur wo bhi 97.0%
  deta hai, isliye conclusion ek hi architecture par tika nahi hai.
- Teeno classifiers 14×14 downscaled image dekhte hain — 28×28 ki
  kuch noise/thickness downscale me chhup jati hai. Generated
  strokes real MNIST se mote/noisy hain, ye baat is check se
  badalti nahi.
- Digit 5 ki kamzori real hai (~88–89%): agar aage kabhi aur
  training ho to 5 sabse pehle sudharne wala digit hai.

## Files (new, local only)

- `benchmarks/eval_gan_v6_independent.py` — reproducible script
  (stdlib only, ~47s runtime; sirf JSON likhta hai)
- `benchmarks/gan_v6_independent_eval.json` — saare numbers:
  protocol, seeds, classifier validation, per-digit, confusions,
  histograms, agreement, md5 before/after
- Ye summary: `benchmarks/gan_v6_independent_eval_summary.md`

Demo me v6 weights lagana hai ya HF par upload karna hai — wo
faisla ab bhi Boss ka hai; is check ne sirf ye pakka kiya ki
weights ke peeche wala number asli hai (~96–97% independent),
sirf critic ka diya hua 99% nahi.
