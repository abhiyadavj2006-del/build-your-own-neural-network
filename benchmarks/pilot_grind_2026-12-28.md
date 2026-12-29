# Neural-network chhote pilot grind — 28 Dec 2026

Boss order 28 Dec 2026 ~00:45 IST: "Phir bhi ek chhota pilot chalao"
phir "Kal 10 am tak karte rahna" (Monday 28 Dec 2026 subah 10:00 IST
tak samjha gaya). Har run queue se agla EK chhota pilot; bar eval se
pehle yahin likha jayega; NOT MET ko NOT MET hi kahenge. Demo/weights/
code ship nahi, push/HF upload nahi, purane best weights overwrite
nahi. Koi pilot MET ho tab bhi ship nahi — faisla Boss ka.

## Pehla pilot (alag se chala tha) — GAN weight-averaging (soup)

Poora record: `benchmarks/gan_soup_pilot_2026-12-28.md` (dobara nahi
chalaya gaya; neeche sirf saar hai).

- Soup = (1-alpha)*v6 + alpha*ep17. Bar (eval se pehle likha tha):
  fresh-1000 (seed 20261213) independent MLP >= 970/1000 AUR CNN
  >= 962/1000 AUR |ink gap| < 0.0113 AUR |stroke gap| < 0.0836.
- Alpha 0.25: MLP 975, CNN 966, ink gap +0.0089, stroke gap +0.0830
  — **MET**.
- Alpha 0.5: MLP 975, CNN 965, ink gap +0.0062, stroke gap +0.0583
  — **MET**.
- Alpha 0.75: MLP 971, CNN 960 — **NOT MET** (CNN).
- Fresh seed 20261226 par disha wahi rahi, par margin chhote hain
  (1000 samples par kuch points) — "pakka behtar" ka daava nahi.
  Alpha 0.5 dono seed par zyada pakka candidate hai.
- Ship/push nahi hua; demo ab bhi v6 par hai. Faisla Boss ka pending.

## Queue

1. GAN soup alpha finer sweep — **ho gaya (01:07 IST run)**; result
   neeche hai. Agla pilot queue #2 (Letters G/Q) hai.
2. Letters G/Q bias+threshold sweep — **ho gaya (01:37 IST run,
   NOT MET)**; result neeche hai. Agla pilot queue #3 (GPT decoding
   finer sweep) hai.
3. GPT decoding finer sweep — **ho gaya (02:07 IST run,
   NOT MET)**; result neeche hai. Agla pilot queue #4 (Words
   recognition) hai.
4. Words recognition me sasta sudhaar — **ho gaya (02:37 IST run,
   5-view shift TTA, bar MET)**; result neeche hai. Agla pilot
   queue #5 hai.
5. Queue khatm ho to repo ki koi asal kami verify karna (test/demo
   numbers README se milana) — **chaudah check ho gaye (03:07, 03:37,
   04:07, 04:37, 05:07, 05:37, 06:07, 06:37, 07:07, 07:37, 08:07,
   08:37, 09:07 aur 09:37 IST runs)**; result neeche hai. 09:07 check se
   saabit hua ki grind ke tukdon me saare 591 tests chal chuke hain
   (590 pass, 1 wajah-wala skip, 0 fail). Agla run 10:00 IST ke
   baad ka hoga to final summary + watchdog remove hoga; usse pehle
   ka run ho to queue #5 ka agla verification hoga (naya kaam
   invent nahi).

---

## Run 01:07 IST — Pilot 1: GAN soup alpha finer sweep

### Bar (eval se PEHLE likha gaya)

Alphas: 0.35, 0.40, 0.45, 0.55, 0.60 (alpha 0.5 ke aas-paas finer).
Protocol pehle soup wala hi: 100/digit = 1000 samples, digits 0..9
order, z~N(0,1); primary seed 20261213, fresh confirmation seed
20261226. Independent MLP (`data/mnist_model.json`) + independent CNN
(`data/cnn_model.json`), 14x14 downscale par. Stroke gaps real MNIST
test (10,000) se: ink 0.13251, stroke 2.07402. Sirf generator weights
average honge (generation wahi use karta hai); averaged weights
scratch (/tmp) me, asal files sha256 se untouched verify hongi.

Do star pehle se tay hain:

1. **Original bar MET** (primary seed 20261213 par): MLP >= 970/1000
   AUR CNN >= 962/1000 AUR |ink gap| < 0.0113 AUR |stroke gap| < 0.0836.
2. **Alpha 0.5 se behtar candidate** tabhi kahenge jab koi finer alpha
   dono seed par alpha 0.5 ko Pareto-haraaye ya barabar rahe:
   - seed 20261213: MLP >= 975, CNN >= 965, |ink gap| <= 0.0062,
     |stroke gap| <= 0.0583, aur kam se kam ek me sakht behtar;
   - seed 20261226: MLP+CNN >= 1951 (978+973), |ink gap| <= 0.0089,
     |stroke gap| <= 0.1030.
   Warna imaandaar verdict: finer alpha alpha 0.5 se behtar saabit
   nahi hua (chahe original bar MET ho jaye).

Anchor check: isi script/code-path se v6 aur alpha 0.5 dono seed par
dobara naape jayenge; pehle soup ke numbers (v6: 970/962, +0.0113/
+0.0836 aur fresh 983/965, +0.0135/+0.1201; alpha 0.5: 975/965,
+0.0062/+0.0583 aur fresh 978/973, +0.0089/+0.1030) reproduce na hon
to finer numbers par daava nahi hoga, mismatch hi report hoga.

### Result (01:17 IST, runtime 376s)

Anchor check **pass**: v6 aur alpha 0.5 ke numbers dono seed par
pehle soup report se bilkul reproduce hue (v6 970/962, +0.0113/
+0.0836 aur fresh 983/965, +0.0135/+0.1201; alpha 0.5 975/965,
+0.0062/+0.0583 aur fresh 978/973, +0.0089/+0.1030). Asal v6/ep17/
classifier files ke sha256 pehle/baad same — kuch overwrite nahi hua.
Blended weights + raw results scratch me: `/tmp/gan-soup-finer/`
(ephemeral; dobara banana minuteon ka kaam hai).

Primary seed 20261213:

| alpha | MLP /1000 | CNN /1000 | ink gap | stroke gap | original bar |
|---|---|---|---|---|---|
| 0 (v6 live) | 970 | 962 | +0.0113 | +0.0836 | baseline |
| 0.35 | 977 | 967 | +0.0078 | +0.0791 | **MET** |
| 0.40 | 976 | 965 | +0.0073 | +0.0720 | **MET** |
| 0.45 | 975 | 966 | +0.0067 | +0.0655 | **MET** |
| 0.50 | 975 | 965 | +0.0062 | +0.0583 | **MET** (anchor) |
| 0.55 | 975 | 966 | +0.0056 | +0.0494 | **MET** |
| 0.60 | 975 | 965 | +0.0050 | +0.0427 | **MET** |

Fresh seed 20261226 (confirmation; absolute bar is seed par laagu
nahi, tulna usi seed ke v6/alpha 0.5 se):

| alpha | MLP /1000 | CNN /1000 | ink gap | stroke gap |
|---|---|---|---|---|
| 0 (v6 live) | 983 | 965 | +0.0135 | +0.1201 |
| 0.35 | 980 | 971 | +0.0105 | +0.1206 |
| 0.40 | 980 | 973 | +0.0100 | +0.1169 |
| 0.45 | 978 | 973 | +0.0094 | +0.1102 |
| 0.50 | 978 | 973 | +0.0089 | +0.1030 |
| 0.55 | 975 | 972 | +0.0084 | +0.0961 |
| 0.60 | 975 | 973 | +0.0078 | +0.0880 |

### Verdict

- **Original bar: saare finer alpha (0.35–0.60) MET.** Ye pehle soup
  ke MET ki pushti hai, koi nayi khoj nahi.
- **Alpha 0.5 se behtar candidate: NOT MET.** Pehle se tay dono-seed
  Pareto shart koi finer alpha poori nahi karta: 0.35/0.40/0.45 ke
  stroke gap primary seed par alpha 0.5 se bade hain; 0.55 aur 0.60
  primary seed par alpha 0.5 ko Pareto-haraate hain (identity barabar/
  +1, dono gap chhote), par fresh seed par unka MLP+CNN jod 1947 aur
  1948 hai, alpha 0.5 ke 1951 se neeche — shart wahi tooti.
- Tasveer trade-off ki hai, jeet ki nahi: alpha badhne se stroke
  lagataar asal ke paas aata hai, identity fresh seed par halki si
  girti hai. Margin chhote hain (1000 samples par kuch points), isliye
  "0.55/0.60 pakka behtar" ya "pakka kharab" dono daave galat honge.
  Alpha 0.5 hi santulit candidate rehta hai.
- Ship/push/HF upload kuch nahi hua; demo ab bhi v6 par hai.
  Ship-or-keep-v6 faisla Boss ka pending hai.

---

## Run 01:37 IST — Pilot 2: Letters G/Q bias+threshold sweep (validation par)

### Bar aur design (eval se PEHLE likha gaya)

Shipped point: GQ bias +0.75, pair-mass threshold 0.5 (LI+GQ dono);
canvas baseline 18,386/20,800 = 88.39%, G 571/800, Q 592/800
(`gq_ship_results.json`). Dhyaan: bias +0.75 Dec me test set par hi
chuna gaya tha (pilot_gq_recalibration.py ki honesty note) — is
pilot ka kaam hai wahi do knob (bias, GQ threshold) test se hatkar
validation par naapna.

- **Validation hissa:** EMNIST *train* set se stratified 400/class =
  10,400 images, seed 20261228 (per-class shuffle, pehle 400).
  Test set sweep me bilkul nahi chhuega. Canvas transform wahi jo
  test canvas ka hai (`canvas_transform`, jitter=False), rng seed
  20261228, 14x14 downscale.
- **Grid:** bias {0, 0.25, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25} x
  GQ threshold {0.3, 0.4, 0.5, 0.6, 0.7} = 40 point. LI threshold
  0.5 par fixed (sirf GQ knob badlega). Shipped point (0.75, 0.5)
  grid me shamil hai.
- **Selection rule (pehle se tay):** sirf woh point jinke validation
  G aur Q dono shipped point ke validation G/Q se neeche na hon;
  unme sabse zyada validation overall correct; tie par bada
  min(G,Q), phir shipped point se sabse paas. Shipped point khud
  hamesha eligible hai, isliye selection kabhi khaali nahi hoga.
- **Final check:** chuna point EK baar full test canvas (20,800) par.
  **Bar MET** tabhi jab test canvas correct > 18,386 (88.39% se
  upar) AUR G >= 571 AUR Q >= 592. Warna **NOT MET** — chahe
  validation par kuch bhi dikha ho. Selection shipped point hi nikle
  to bhi NOT MET (koi sudhaar saabit nahi).
- **Anchor check:** shipped point test canvas par 18,386 / G 571 /
  Q 592 exact reproduce na kare to koi daava nahi, mismatch hi
  report hoga. Weights (main/LI/GQ) sha256 pehle/baad same verify.
- **Caveat pehle se:** validation images train set ki hain — main
  model aur specialists inhi par (augmented roop me) train hue the,
  isliye validation accuracy inflated hogi aur selection ka test par
  transfer pakka nahi. Aur test set bhi bilkul pristine nahi hai
  (bias +0.75 wahi chuna gaya tha). Is pilot me test par tuning
  nahi hogi, bas itna hi imaandaar daava hai.
- Ship/push/HF kuch nahi; MET ho tab bhi faisla Boss ka.

### Result (01:43 IST, runtime 88s)

Anchor check **pass**: shipped point (bias 0.75, th 0.5) test canvas
par 18,386/20,800, G 571, Q 592 exact reproduce hua. Main/LI/GQ
weights ke sha256 pehle/baad same — kuch overwrite nahi hua.
Script + raw grid scratch me: `/tmp/gq_val_sweep_2026-12-28.py/.json`
(ephemeral).

Validation (train se 400/class, kul 10,400, canvas) par shipped
point: 9,139/10,400 = 87.88%, G 291/400, Q 290/400. (In-sample
caveat ke bawjood validation numbers test ke paas hi rahe — canvas
transform train images ko bhi mushkil banata hai; phir bhi ye
held-out saboot nahi hai.)

- 40 grid point me sirf **3 eligible** nikle (validation G/Q dono
  shipped se neeche na hon): (0.75, 0.3) 9,143 G292/Q290;
  (0.75, 0.4) 9,141 G292/Q290; shipped (0.75, 0.5) 9,139 G291/Q290.
  Matlab bias 0.75 hi ekmatra bias hai jo validation par G aur Q
  dono ko ek saath shipped star par rakhta hai — Dec me test par
  chuna gaya bias validation par bhi sahi baithta hai.
- Selection rule se chuna point: **bias 0.75, GQ threshold 0.3**
  (validation par +4 overall, G +1, Q barabar).
- Bias curve (th 0.5, validation): bias 0 par G246/Q323, 0.625 par
  G285/Q300 (overall sabse zyada 9,141 par G shipped se neeche),
  0.75 par G291/Q290, 1.25 par G317/Q259. Saaf trade-off hai, muft
  ki jeet nahi — bias G ko Q ki keemat par badhata hai.

Final check, chuna point (0.75, 0.3) full test canvas par ek baar:
**18,386/20,800 = 88.39%, G 572/800, Q 588/800.**

### Verdict

**NOT MET.** Test canvas baseline 18,386 se upar nahi gaya (barabar
raha) aur Q 588 baseline 592 se neeche gaya; G 572 baseline se +1
hai, par bar ki teeno shartein ek saath chahiye thi. Validation par
dikhne wala chhota fayda (+4/10,400) test par transfer nahi hua —
margin itne chhote hain ki ye "threshold 0.3 pakka kharab" ka bhi
saboot nahi, bas sudhaar saabit nahi hua. Shipped point (0.75, 0.5)
hi rehta hai; ship/push/HF kuch nahi hua, demo untouched hai.

---

## Run 02:07 IST — Pilot 3: GPT decoding finer sweep (temperature x top-p)

### Bar aur design (eval se PEHLE likha gaya)

Shipped/demo default: temperature 0.6, top-p 0.95, top-k nahi
(`demo/gpt.js`); pilot baseline real-word **91.95% (2353/2559)** do
seed-set mila ke (21 Dec, `improvement_model_levers_2026-12-21.md`),
SE ~1.2pp, text garbled. Weights wahi shipped longrun-best
(`data/gpt_model_longrun_best.json`), context 32, 80 char/sample,
wahi 4 prompt, real-word wahi purani definition (prompt samet
primary, generated-only secondary), unique ratio per-sample average.

- **Grid:** temperature {0.5, 0.55, 0.6, 0.65} x top-p
  {0.90, 0.95, 0.97} = 12 config; shipped anchor (0.6, 0.95) grid
  me shamil hai. Top-k kisi config me nahi (demo default jaisa).
- **Sample:** fresh seeds 41000–41031 har prompt par (purane
  1234/31000s/32000s seed-set se alag) = 128 sample/config,
  ~2,550 shabd/config apekshit — pooled baseline (n=2559) ke barabar
  bada sample. Har config par wahi (prompt, seed) jode.
- **Bar MET** tabhi jab koi non-anchor config teeno shartein ek
  saath poori kare: (1) fresh-sample real-word >= **93.95%**
  (91.95% baseline + 2.00pp, "saaf upar" ki pehle se tay paribhasha),
  (2) isi fresh sample ke anchor (0.6, 0.95) se bhi >= **+2.00pp**
  upar (seed-set badalne ka fayda jeet na bane), (3) unique ratio
  anchor se **0.05 se zyada na gire**. Warna **NOT MET** — chahe koi
  config 91.95% se thoda upar hi kyun na dikhe.
- **Multiple-comparison caveat pehle se:** 11 non-anchor config me
  se best chunna noise ko bhi chun sakta hai; +2pp ki shart isiliye
  hai. MET ho tab bhi woh sirf candidate hoga, ship nahi — faisla
  Boss ka, aur ship se pehle naye seed par confirm banta hai.
- **Anchor/method check:** generation numpy se tez ki jayegi (pure
  Python ~5 min/config tha), par pehle do jaanch pass honi chahiye,
  warna koi daava nahi: (a) numpy logits `gpt_big_eval_lib` ke
  `last_logits_fast` se max diff < 1e-9; (b) anchor config purane
  seed-set par pilot ke number exact reproduce kare — lib seeds par
  1167/1271 (91.82%) aur confirm seeds 32000–32015 par 1186/1288
  (92.08%). Sampling kram pilot wala hi: softmax -> top-p nucleus
  (cum >= p tak) -> renormalize -> vocab order me cumulative draw,
  har sample ka apna `random.Random(seed)`.
- Weights file sha256 pehle/baad same verify hogi. Ship/push/HF
  kuch nahi. **Text har config par garbled rehne ki seema pehle se
  likhi hai** — real-word sirf shabd-pehchan naapta hai, matlab nahi.

### Result (02:16 IST, runtime 324s)

Method check **pass**: numpy logits ka max diff
`last_logits_fast` se 5.3e-15, aur anchor (0.6, 0.95) purane dono
seed-set par exact reproduce hua — lib seeds 1167/1271 (91.82%),
confirm seeds 1186/1288 (92.08%). Weights sha256 pehle/baad same.
Script + raw JSON scratch me: `/tmp/gpt_decoding_finer_2026-12-28.py/.json`
(ephemeral).

Fresh seeds 41000–41031, 128 sample/config:

| T | top-p | real-word | anchor se farak | unique | generated-only |
|---|---|---|---|---|---|
| 0.5 | 0.90 | **93.30% (2465/2642)** | +1.99pp | 0.799 | 93.76% |
| 0.55 | 0.90 | **93.05% (2410/2590)** | +1.74pp | 0.828 | 93.48% |
| 0.6 | 0.90 | 91.89% (2346/2553) | +0.58pp | 0.850 | 92.13% |
| 0.55 | 0.95 | 91.58% (2339/2554) | +0.27pp | 0.843 | 91.77% |
| 0.55 | 0.97 | 91.43% (2335/2554) | +0.11pp | 0.845 | 91.64% |
| 0.65 | 0.90 | 91.36% (2348/2570) | +0.05pp | 0.862 | 91.56% |
| 0.5 | 0.95 | 91.36% (2347/2569) | +0.05pp | 0.819 | 91.55% |
| 0.6 | 0.95 | 91.31% (2333/2555) | anchor | 0.856 | 91.51% |
| 0.5 | 0.97 | 91.18% (2357/2585) | -0.13pp | 0.820 | 91.35% |
| 0.65 | 0.95 | 90.92% (2273/2500) | -0.39pp | 0.869 | 90.94% |
| 0.6 | 0.97 | 90.74% (2274/2506) | -0.57pp | 0.869 | 90.77% |
| 0.65 | 0.97 | 89.05% (2205/2476) | -2.26pp | 0.884 | 88.77% |

Dhyaan: anchor khud fresh seeds par 91.31% aaya, purane pooled
91.95% se neeche — seed-set badalne se hi ~0.6pp hilta hai, isliye
bar me isi-sample anchor wali shart rakhi thi. Farak ka rough
(unpaired) SE ~0.75pp hai; 11 config me best chunne ka
multiple-comparison risk bhi hai.

### Verdict

**NOT MET.** Koi config bar ki teeno shartein poori nahi karta.
Sabse achha T0.5/top-p0.90 (93.30%) teeno par atka: 93.95% se
neeche, anchor se farak +1.99pp (shart +2.00pp), aur unique ratio
girawat 0.057 (shart <= 0.05) — matlab shabd zyada asal, par
dohraav bhi zyada. T0.55/top-p0.90 (93.05%, +1.74pp, girawat
0.028) pehli do sharton par atka. Disha dilchasp hai (kam
temperature + top-p 0.90), par pehle se tay bar par ye sudhaar
saabit nahi hua, aur 21 Dec ko T0.6 par top-p 0.90 top-p 0.95 se
halka neeche tha (91.70% vs 91.82%) — tasveer abhi pakki nahi.
Text sabse achhe config par bhi garbled hai (namuna: "When the
shall be a sate me that I may shall be a me like to the shall
proud the") — real-word badha, samajhdaar text nahi bana.
Ship/push/HF kuch nahi hua; demo T0.6/top-p0.95 par hi hai.

---

## Run 02:37 IST — Pilot 4: Words recognition, 5-view shift TTA

### Bar aur design (eval se PEHLE likha gaya)

Code dekhkar chuna gaya sudhaar: shipped words (routed wrapper,
bias +0.75, th 0.5, merge_gap 1, min_width 2, threshold 10) me
segmentation galti sirf 1/200 (normal) aur 2/200 (tight) hai —
spacing/threshold knob ka headroom wahi 1-2 shabd hai. Asal nuksaan
per-letter classification ka hai (normal 833/951, tight 823/947).
Isliye sasta sudhaar = test-time augmentation (TTA): har segment ke
routed probs 5 view par average — centre + (dx,dy) in
{(+1,0),(-1,0),(0,+1),(0,-1)} 28-scale source pixel me
(segment_to_input ke bbox centre ko offset karke; baaki sab shipped
jaisa). Koi training nahi, koi naya weight nahi; demo me lagana ho
to inference 5x hoga (JS me ab bhi sasta), par ship ka faisla
Boss ka hai. Sirf EK TTA variant hai, chunne ke liye grid nahi.

- **Anchor/method check:** purana shipped protocol (200 shabd,
  seed 2026, normal+tight, centre view only) exact reproduce hona
  chahiye — normal 103/200, letter 833/951, seg galti 1; tight
  101/200, letter 823/947, seg galti 2 — warna koi daava nahi,
  mismatch hi report hoga. Offset (0,0) wala input asal
  `segment_to_input` se bit-barabar bhi verify hoga.
- **Fresh primary sample:** top-500 shabd-soochi se seed 20261228
  par 300 shabd, letter pools seed 20261228, rng_eval seed
  20261229, normal (gap 2-6) phir tight (gap 0-1), wahi kram jo
  shipped word_eval ka hai. Centre view hi fresh anchor hai
  (alag se dobara nahi chalega). Tasveerein EMNIST test ki hain
  (training se held-out), par purane pilot me bhi istemal hui
  hain — ye bilkul pristine set nahi hai, caveat rahega.
- **Bar MET** tabhi jab fresh sample par teeno shartein ek saath:
  (1) TTA combined whole-word (normal+tight, 600) anchor combined
  se kam se kam **+12 shabd (2pp)** upar; (2) koi spacing anchor
  se neeche na ho; (3) combined per-letter (sahi-segmented
  shabdon par) anchor se neeche na ho. Warna **NOT MET** — chahe
  TTA thoda upar hi kyun na dikhe.
- Segmentation TTA se badalti nahi, isliye seg galti dono me
  barabar hogi; woh bhi report hogi. Weights (main/LI/GQ) sha256
  pehle/baad same verify. Ship/push/HF kuch nahi; MET ho tab bhi
  faisla Boss ka, aur ship se pehle naye seed par confirm banta hai.

### Result (02:45 IST, runtime 246s)

Anchor check **pass**: purana shipped protocol exact reproduce hua
— normal 103/200, letter 833/951, seg galti 1; tight 101/200,
letter 823/947, seg galti 2. Offset (0,0) input asal
`segment_to_input` se bit-barabar. Main/LI/GQ weights ke sha256
pehle/baad same — kuch overwrite nahi hua. Script + raw JSON
scratch me: `/tmp/words_tta_2026-12-28.py/.json` (ephemeral).

Fresh sample (300 shabd, mean length 4.73; anchor = centre view,
TTA = 5-view average, wahi strips/segments dono ke liye):

| spacing | anchor shabd | TTA shabd | anchor letter | TTA letter | seg galti |
|---|---|---|---|---|---|
| normal | 183/300 (61.0%) | **194/300 (64.7%)** | 1259/1403 (89.74%) | **1285/1403 (91.59%)** | 3 |
| tight | 161/300 (53.7%) | **170/300 (56.7%)** | 1235/1399 (88.28%) | **1246/1399 (89.06%)** | 4 |
| combined | 344/600 (57.33%) | **364/600 (60.67%)** | 2494/2802 (89.01%) | **2531/2802 (90.33%)** | 7 |

Dhyaan: fresh anchor ke absolute number shipped 51.5%/50.5% se
upar hain — ye sample ka farak hai (shabd/tasveer chunaav), TTA ka
fayda paired tulna me hai: wahi strips par +20 shabd combined.

### Verdict

**Bar MET.** Teeno shartein poori: combined +20 shabd (shart
>= +12), dono spacing anchor se upar (normal +11, tight +9), aur
combined per-letter +37 (2531 vs 2494). Ek hi variant pehle se tay
tha, grid me se best nahi chuna gaya, isliye multiple-comparison
ka risk kam hai; phir bhi tasveerein EMNIST test ki hi hain
(training se held-out, par purane pilot me istemal-shuda), isliye
ship se pehle naye seed par confirm banta hai. Keemat: demo
inference 5x (har segment 5 forward) — JS me ab bhi sasta, par
ye Boss ko tay karna hai. Ship/push/HF kuch nahi hua; demo ab bhi
centre-only shipped path par hai. **Faisla Boss ka pending hai:
TTA demo me lagana hai ya nahi.**

---

## Run 03:07 IST — Queue #5: repo ki asal kami verify (test count + demo numbers)

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 ho chuke hain, isliye ye queue #5 wala verification hai —
naya pilot invent nahi kiya gaya. Poori suite README ke hisaab se
~21-26 minute ki hai, isliye is chhote run me poori suite NAHI
chalegi; uski jagah do saste, asal check honge:

1. **Test count milaan:** `unittest` discovery se asal test ginati
   aur `tests/test_*.py` file ginati, README ke dated daave
   (590 tests / 45 files, 21 Dec 2026) se milayi jayegi. Farak
   mile to woh asal kami ke roop me likha jayega — README me
   tareekh aur "baad me tests jud sakte hain" note hai ya nahi,
   ye bhi check hoga, taaki dated count ko jhootha daava na kaha
   jaye.
2. **Demo numbers milaan + targeted tests:** demo pages
   (`demo/index.html`, `demo/gan.html`, `demo/gpt.html`) par likhe
   headline numbers (digit 96.87/97.02, letters 88.41/88.39,
   words 103/200, GAN 99.0 + MLP 97.0/CNN 96.2, GPT T0.6/top-p
   0.95 aur 91.95%) README ke unhi numbers se milaye jayenge, aur
   demo se jude targeted test files chalaye jayenge
   (`test_demo_gan.py`, `test_digit_demo.py`).

**Bar:** check tabhi "saaf" kahlayega jab (a) targeted tests pass
hon (skip wajah ke saath chalega, fail nahi), (b) demo/README
headline numbers me koi bina-tareekh wala farak na mile, aur
(c) test-count farak mile to woh dated-note ke saath samjhaya ja
sake. Warna jo kami milegi wahi imaandaari se likhi jayegi.
Ship/push/HF kuch nahi; koi file README/demo me badli nahi jayegi
— sudhaar ka faisla Boss ka hai.

### Result (03:07 IST run)

- **Test count:** discovery se **591 tests, 45 files** mile.
  README teeno jagah (line 578, 778, 803) **590 tests / 45 files,
  21 Dec 2026** likhta hai, aur line 778-779 par saaf note hai
  ki ye 21 Dec ka count hai, baad me tests jud sakte hain.
  Matlab ek test 21 Dec ke baad juda hai aur README ka dated
  count ab purana hai — ye jhootha daava nahi hai (tareekh saath
  hai), par agli README update par 591 karna banta hai. File
  ginati 45 bilkul sahi hai.
- **Demo numbers milaan:** headline numbers demo aur README me
  ek jaise hain — digit 96.87% raw / 97.02% canvas, letters
  88.41% raw / 88.39% canvas, GAN 99.0% critic + MLP 97.0% /
  CNN 96.2% independent, GPT default T0.6/top-p 0.95 aur
  91.95% pilot number. Words par demo 103/200 (51.5%) likhta
  hai, README 51.5% aur 833/951 likhta hai — wahi number,
  sirf fraction README me nahi likha. Koi bina-tareekh wala
  farak nahi mila.
- **Targeted tests:** `test_demo_gan.py` 5/5 pass (1.0s),
  `test_digit_demo.py` 4/4 pass (11.1s, held-out canvas
  pipeline 914/1000 is chhote sample par — ye headline
  97.02% wala full-test number nahi hai, usse milana galat
  hoga). Poori suite is run me nahi chali (~21-26 min),
  isliye "poori suite green" ka daava is run se nahi banta.

### Verdict

**Check saaf, ek chhoti purani ginati ke saath.** Demo/README
headline numbers me koi farak nahi, targeted demo tests pass
hain. Ek asal kami mili: README ka test count 590 (21 Dec,
dated note ke saath) asal 591 se ek peeche hai — agli README
chhoone par update banta hai, par is run me kuch badla/ship/
push nahi hua. Faisla Boss ka hai ki ye ginati abhi update
karni hai ya agli badi README update ke saath.

---

## Run 03:37 IST — Queue #5: demo/README referenced files aur links verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur pehla #5 check (test count + demo numbers) ho chuke
hain; ye #5 ka agla verification hai — naya pilot invent nahi.
Is baar check: repo ke woh references jo tootne par demo/README
chup-chaap kharab karte hain.

1. **Demo references:** `demo/*.html` aur `demo/*.js` me aaye saare
   local references (href/src/fetch/import wale path) asal file ke
   roop me maujood hon. External URL (http/https) is check se bahar
   hain — unki live jaanch is run me nahi hogi, daava bhi nahi.
2. **README local links:** README ke relative markdown links
   (benchmarks/, demo/, data/ aadi) asal file/folder ki taraf
   ishara karte hon.
3. **Weights JSON loadable:** demo jo weight JSON load karta hai,
   woh parse ho jayein (sirf parse, koi eval nahi).

**Bar:** check tabhi "saaf" kahlayega jab koi toota local reference
na mile aur saare demo weight JSON parse hon. Toota reference mile
to woh asal kami ke roop me file:line ke saath likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi — sudhaar ka
faisla Boss ka hai.

### Result (03:37 IST run)

- **Demo local references:** 19 checked, **0 toote**. 15 external
  URL skip hue — unki live jaanch is run me nahi hui, isliye
  "saare external link zinda hain" ka daava nahi hai.
- **README relative links:** 17 checked, **0 toote**.
- **Weights:** design me JSON parse likha tha, asal me demo weights
  `.js` files hain (10 weight files, 96KB–1.75MB) — isliye usse
  sakht jaanch ki gayi: saari 18 demo `.js` files `node --check`
  syntax pass, aur 10 ki 10 weight files kisi na kisi demo page
  se referenced hain (koi orphan weight file nahi; GPT ke 4
  variant gpt.html ke fallback chain me hain).

### Verdict

**Check saaf.** Koi toota local reference nahi mila, demo JS
syntax saaf hai, koi orphan weight file nahi. Caveat: external
URLs ki live jaanch nahi hui aur JS ka asal browser-runtime
behaviour is check se saabit nahi hota — sirf references aur
syntax verify hue. Ship/push/HF kuch nahi hua, koi file badli
nahi gayi.

---

## Run 04:07 IST — Queue #5: words/letters numbers + targeted tests verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur do #5 check (03:07 test count/demo numbers, 03:37
references/links) ho chuke hain; ye #5 ka agla verification hai —
naya pilot invent nahi. Pichhle do pilots (G/Q, Words TTA) jin
numbers par khade the, unhi ki kagzi pushti is baar:

1. **Words numbers teen jagah milaan:** `benchmarks/word_results.json`
   (main-model-only: normal 100/200, 831/951, seg 1; tight 100/200,
   823/947, seg 2 — `tests/test_words.py` docstring ka daava) aur
   `benchmarks/gq_ship_results.json` (shipped routed wrapper: normal
   103/200, 833/951; tight 101/200, 823/947; canvas 18,386/20,800,
   G 571, Q 592) asal JSON files me wahi hon, aur demo
   (`demo/word.js` WORD_MODEL_INFO) shipped numbers se mile.
2. **Targeted tests:** `tests/test_words.py` aur
   `tests/test_emnist_letters.py` chalaye jayenge (poori suite
   ~21-26 min hai, is chhote run me nahi).

**Bar:** check tabhi "saaf" kahlayega jab (a) upar ke numbers JSON
aur demo me bilkul wahi milein jo pilots/README me likhe hain, aur
(b) dono targeted test files pass hon (skip wajah ke saath chalega,
fail nahi). Koi farak/fail mile to woh asal kami ke roop me likha
jayega. Ship/push/HF kuch nahi; koi file badli nahi jayegi.

### Result (04:07 IST run)

- **Words numbers:** `word_results.json` (main-model-only) normal
  100/200, 831/951, seg 1; tight 100/200, 823/947, seg 2 —
  `test_words.py` docstring se bilkul milta hai.
  `gq_ship_results.json` (shipped routed wrapper) normal 103/200,
  833/951, seg 1; tight 101/200, 823/947, seg 2; canvas
  18,386/20,800, per-class se G 571/800, Q 592/800 — pilots 2 aur 4
  ke anchor numbers se bilkul milta hai. Demo `word.js`
  WORD_MODEL_INFO bhi shipped numbers (103/101, 833/951, 823/947)
  hi likhta hai. Dhyaan: main-model-only letters 88.45% raw /
  88.11% canvas hai, shipped wrapper 88.41% / 88.39% — dono alag
  cheezein hain, kagaz par ye farak saaf likha hai, koi ghotala
  nahi mila.
- **Targeted tests:** `test_words.py` 12/12 pass (9.8s, koi skip
  nahi; WORD_MODEL_INFO vs gq_ship_results milaan test ke andar bhi
  hai), `test_emnist_letters.py` 10/10 pass (24.5s, koi skip nahi;
  JS-vs-Python letter forward max diff 3.68e-06). Poori suite is
  run me nahi chali, isliye "poori suite green" ka daava nahi.

### Verdict

**Check saaf.** Words/letters ke headline numbers JSON, demo aur
pilots teeno jagah ek jaise hain, aur dono targeted test file bina
skip pass hain. Koi kami nahi mili. Ship/push/HF kuch nahi hua,
koi file badli nahi gayi (sirf ye progress file).

---

## Run 04:37 IST — Queue #5: GPT/GAN shipped-weights registry verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur teen #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers) ho chuke hain; ye #5
ka agla verification hai — naya pilot invent nahi. Is baar woh
registry jaanch jo galat hone par demo chup-chaap galat weights
load karega: shipped GPT longrun-best aur GAN v6 ke registry test.

1. **Targeted tests:** `tests/test_gpt_longrun_registry.py` aur
   `tests/test_gan_v6_registry.py` chalaye jayenge (poori suite
   ~21-26 min hai, is chhote run me nahi).
2. **Registry files maujood:** dono test jin registry/weights files
   ki taraf ishara karte hain, woh asal me maujood hon — test pass
   hi iska saboot hoga; koi test skip ho to wajah likhi jayegi,
   skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab dono targeted test file
bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (04:37 IST run, runtime 140s)

- **Targeted tests:** `test_gpt_longrun_registry.py` +
  `test_gan_v6_registry.py` mila ke **35/35 pass, koi skip nahi**
  (`Ran 35 tests in 139.995s — OK`). Isme GAN v6 ka demo-JS-first
  load, raw JSON se parity, seed/noise convention, generate
  shape/range/determinism aur galat-file rejection shamil hai;
  GPT longrun registry bhi bina fail chala.
- Registry summary me likhe numbers pilots se milte hain: GPT
  longrun val 1.6178 (step 14,250), text garbled caveat saath;
  GAN v6 critic 99.0% caveat ke saath, independent MLP 97.0% /
  CNN 96.2%. Koi purana/bina-caveat wala number nahi dikha.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi.

### Verdict

**Check saaf.** Shipped GPT/GAN registry aur unke weights-load
path dono targeted test file me bina skip pass hain; koi kami
nahi mili. Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 05:07 IST — Queue #5: core math (autograd/activations/layers/matrix) verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur chaar #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry) ho chuke hain; ye #5 ka agla verification hai — naya
pilot invent nahi. Is baar woh neev jaanchi jayegi jis par poora
"from-scratch, gradient-checked" daava khada hai aur jo is grind
me abhi tak nahi chali: core math ke targeted tests.

1. **Targeted tests:** `tests/test_autograd.py` (15),
   `tests/test_activations.py` (12), `tests/test_layers.py` (27),
   `tests/test_matrix.py` (8) — kul 62 tests (ginati discovery se,
   check se pehle). Poori suite ~21-26 min hai, is chhote run me
   nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab chaaron targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (05:07 IST run, runtime 0.36s)

- **Targeted tests:** `test_autograd.py` + `test_activations.py` +
  `test_layers.py` + `test_matrix.py` mila ke **62/62 pass, koi
  skip nahi** (`Ran 62 tests in 0.274s — OK`). Isme layers ke
  gradient-check tests (MaxPool2D grad-check, ResidualBlock
  backward grad-check relu/tanh dono) bhi shamil hain.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Optimizers/sequence/transformer wale targeted
  tests bhi is run me nahi chale — woh agle #5 run ke liye bache
  hain, is check ka hissa nahi the.

### Verdict

**Check saaf.** Core math ki neev (autograd, activations, layers,
matrix) chaaron targeted file me bina skip pass hai; koi kami
nahi mili. Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 05:37 IST — Queue #5: optimizers/sequence/transformer verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur paanch #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math) ho chuke hain; ye #5 ka agla
verification hai — naya pilot invent nahi. Pichhle run me bache
hue targeted tests is baar chalenge: training ki neev
(optimizers) aur sequence/transformer path.

1. **Targeted tests:** `tests/test_optimizers.py` (26),
   `tests/test_optimizers2.py` (21), `tests/test_sequence.py` (12),
   `tests/test_transformer.py` (9) — kul 68 tests (ginati discovery
   se, check se pehle). Poori suite ~21-26 min hai, is chhote run
   me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab chaaron targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (05:37 IST run, runtime 3.6s)

- **Targeted tests:** `test_optimizers.py` + `test_optimizers2.py` +
  `test_sequence.py` + `test_transformer.py` mila ke **68/68 pass,
  koi skip nahi** (`Ran 68 tests in 3.501s — OK`). Isme RNN cell
  grad-check (chhoti aur lambi sequence dono), transformer block
  grad-check (causal mask ke saath bhi) aur attention weights ka
  sum-to-one shamil hai.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Baaki targeted files (GAN variants, GPT variants,
  datasets, checkpoint/save-guard, edge cases aadi) is grind me
  abhi tak nahi chali — woh agle #5 runs ke liye bachi hain, is
  check ka hissa nahi thi.

### Verdict

**Check saaf.** Optimizers, sequence (RNN) aur transformer ki
neev chaaron targeted file me bina skip pass hai; koi kami nahi
mili. Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 06:07 IST — Queue #5: checkpoint/save-guard/checksum/download safety verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur chhah #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math, 05:37 optimizers/sequence/transformer)
ho chuke hain; ye #5 ka agla verification hai — naya pilot invent
nahi. Is baar woh safety path jaanche jayenge jo kharab hon to
weights/data chup-chaap bigad sakte hain: checkpoint, save-guard,
checksum pin, CIFAR tar safety aur download recovery.

1. **Targeted tests:** `tests/test_checkpoint.py` (28),
   `tests/test_save_guard.py` (6), `tests/test_checksum_pin.py` (6),
   `tests/test_cifar_tar_safety.py` (7),
   `tests/test_download_recovery.py` (15) — kul 62 tests (ginati
   discovery se, check se pehle; kul suite 591/45 files bhi wahi
   mila jo 03:07 run me mila tha). Poori suite ~21-26 min hai, is
   chhote run me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab paanchon targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (06:07 IST run, runtime 34.2s)

- **Targeted tests:** `test_checkpoint.py` + `test_save_guard.py` +
  `test_checksum_pin.py` + `test_cifar_tar_safety.py` +
  `test_download_recovery.py` mila ke **62/62 pass, koi skip nahi**
  (`Ran 62 tests in 34.035s — OK`). Isme corrupt/checksum-mismatch
  file par dobara download, adhoori download ki safai aur tar
  safety wale path shamil hain (test output me wohi recovery
  messages dikhe, asal data files nahi chhui gayin — temp files
  par chale).
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Baaki targeted files (GAN/GPT variants, datasets,
  edge cases, nn_api, fastmath/accel aadi) is grind me abhi tak
  nahi chali — woh agle #5 runs ke liye bachi hain, is check ka
  hissa nahi thi.

### Verdict

**Check saaf.** Checkpoint/save-guard/checksum/tar/download safety
ke paanchon targeted file bina skip pass hain; koi kami nahi mili.
Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 06:37 IST — Queue #5: nn_api/edge-cases/quickstart/encoding verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur saat #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math, 05:37 optimizers/sequence/transformer,
06:07 checkpoint/save-guard/checksum/download safety) ho chuke
hain; ye #5 ka agla verification hai — naya pilot invent nahi.
Is baar woh user-facing surface jaanchi jayegi jo is grind me
abhi tak nahi chali: public `nn_api`, edge cases, quickstart
path aur UTF-8 encoding.

1. **Targeted tests:** `tests/test_nn_api.py` (40),
   `tests/test_edge_cases.py` (42), `tests/test_quickstart.py` (2),
   `tests/test_encoding_utf8.py` (1) — kul 85 tests (ginati
   discovery se, check se pehle; kul suite 591/45 files bhi wahi
   mila jo pichhle runs me mila tha). Poori suite ~21-26 min hai,
   is chhote run me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab chaaron targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (06:37 IST run, runtime 58.6s)

- **Targeted tests:** `test_nn_api.py` + `test_edge_cases.py` +
  `test_quickstart.py` + `test_encoding_utf8.py` mila ke
  **85/85 pass, koi skip nahi** (`Ran 85 tests in 58.603s — OK`,
  exit 0). Isme `test_load_ready_models` ka 15/15 ready models
  load check bhi shamil hai, aur registry ke measured numbers
  caveat ke saath dikhe (GPT text garbled, GAN v6 critic 99.0%
  teaching-to-test caveat ke saath) — koi bina-caveat wala purana
  daava nahi dikha.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Baaki targeted files (GAN/GPT variants,
  datasets, accel/fastmath, cnn_digit, letters_registry_edge,
  mouse_style, new_models, training) is grind me abhi tak nahi
  chali — woh agle #5 runs ke liye bachi hain, is check ka hissa
  nahi thi.

### Verdict

**Check saaf.** Public nn_api, edge cases, quickstart aur UTF-8
encoding ke chaaron targeted file bina skip pass hain; koi kami
nahi mili. Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 07:07 IST — Queue #5: accel/fastmath/cnn_digit/datasets verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur aath #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math, 05:37 optimizers/sequence/transformer,
06:07 checkpoint/save-guard/checksum/download safety, 06:37
nn_api/edge-cases/quickstart/encoding) ho chuke hain; ye #5 ka agla
verification hai — naya pilot invent nahi. Is baar woh hisse
jaanche jayenge jo is grind me abhi tak nahi chale aur jin par
speed ke daave aur data-loading khade hain: acceleration/fastmath
path, CNN digit path aur datasets.

1. **Targeted tests:** `tests/test_accel.py` (15),
   `tests/test_fastmath.py` (29), `tests/test_cnn_digit.py` (5),
   `tests/test_datasets.py` (13) — kul 62 tests (ginati discovery
   se, check se pehle; kul suite 591/45 files bhi wahi mila jo
   pichhle runs me mila tha). Poori suite ~21-26 min hai, is
   chhote run me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab chaaron targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (07:07 IST run, runtime 20.0s)

- **Targeted tests:** `test_accel.py` + `test_fastmath.py` +
  `test_cnn_digit.py` + `test_datasets.py` mila ke **62/62 pass,
  koi skip nahi** (`Ran 62 tests in 19.979s — OK`, exit 0).
  Test output me CNN canvas subset 964/1000 (96.4%) aur
  JS-vs-Python CNN forward max diff 6.82e-06 dikha — ye chhote
  subset ke number hain, headline full-test numbers se milana
  galat hoga.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Baaki targeted files (GAN/GPT variants,
  letters_registry_edge, mouse_style, new_models, training)
  is grind me abhi tak nahi chali — woh agle #5 runs ke liye
  bachi hain, is check ka hissa nahi thi.

### Verdict

**Check saaf.** Accel/fastmath, CNN digit aur datasets ke chaaron
targeted file bina skip pass hain; koi kami nahi mili.
Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 07:37 IST — Queue #5: letters_registry_edge/mouse_style/new_models/training verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur nau #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math, 05:37 optimizers/sequence/transformer,
06:07 checkpoint/save-guard/checksum/download safety, 06:37
nn_api/edge-cases/quickstart/encoding, 07:07
accel/fastmath/cnn_digit/datasets) ho chuke hain; ye #5 ka agla
verification hai — naya pilot invent nahi. Is baar woh hisse
jaanche jayenge jo is grind me abhi tak nahi chale: letters
registry ke edge case, mouse-style path, new models aur training
loop.

1. **Targeted tests:** `tests/test_letters_registry_edge.py` (17),
   `tests/test_mouse_style.py` (3), `tests/test_new_models.py` (11),
   `tests/test_training.py` (8) — kul 39 tests (ginati discovery
   se, check se pehle; kul suite 591/45 files bhi wahi mila jo
   pichhle runs me mila tha). Poori suite ~21-26 min hai, is
   chhote run me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab chaaron targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (07:37 IST run, runtime 40.9s)

- **Targeted tests:** `test_letters_registry_edge.py` +
  `test_mouse_style.py` + `test_new_models.py` + `test_training.py`
  mila ke **39 chale, 38 pass, 1 skip, 0 fail**
  (`Ran 39 tests in 40.665s — OK (skipped=1)`, exit 0).
  Skip wajah ke saath hai, pass nahi kaha gaya:
  `test_bak30_export_format_and_old_weights` isliye skip hai kyunki
  `demo/gpt_weights.js.bak30` ek local backup hai jo repo me nahi
  hai (gitignored; 21 Dec 2026 ko repo se bahar hataya gaya tha) —
  fresh clone me woh maujood nahi hota, ye test khud likhta hai.
- Test output me mouse-style overall 297/300 = 99.0% dikha
  (per-digit 28-30/30) — ye synthetic mouse-style subset ka number
  hai, headline full-test numbers se milana galat hoga.
- Ek chhoti safai-wali kami dikhi: GPT JS exporter wale tests me
  2 `ResourceWarning: unclosed file` aaye
  (`tools/export_gpt_weights.py:196` aur
  `tests/test_new_models.py:136`) — file band kiye bina padhi
  gayi hai. Isse result galat nahi hota, par agli safai par
  `with open(...)` karna banta hai. Is run me kuch badla nahi gaya.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Baaki targeted files (GAN variants, GPT variants)
  is grind me abhi tak nahi chali — woh agle #5 runs ke liye
  bachi hain, is check ka hissa nahi thi.

### Verdict

**Check saaf, ek wajah-wale skip aur ek chhoti warning ke saath.**
Letters registry edge, mouse-style, new models aur training ke
chaaron targeted file bina fail chale; ek skip local-backup file
ke repo me na hone ki wajah se hai (fresh clone me bhi wahi hoga,
test me likha hai), aur exporter tests me 2 unclosed-file
ResourceWarning mili jo agli safai me theek karni banti hai.
Ship/push/HF kuch nahi hua, koi file badli nahi gayi
(sirf ye progress file).

---

## Run 08:07 IST — Queue #5: GPT variants (gpt/dropout/long/lrdecay/size_compare) verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur das #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math, 05:37 optimizers/sequence/transformer,
06:07 checkpoint/save-guard/checksum/download safety, 06:37
nn_api/edge-cases/quickstart/encoding, 07:07
accel/fastmath/cnn_digit/datasets, 07:37
letters_registry_edge/mouse_style/new_models/training) ho chuke
hain; ye #5 ka agla verification hai — naya pilot invent nahi.
Is baar GPT ke woh variant path jaanche jayenge jo is grind me
abhi tak nahi chale: base GPT, dropout/weight-decay (default-off),
long-run, lr-decay aur size-compare.

1. **Targeted tests:** `tests/test_gpt.py` (12),
   `tests/test_gpt_dropout.py` (8), `tests/test_gpt_long.py` (4),
   `tests/test_gpt_lrdecay.py` (15),
   `tests/test_gpt_size_compare.py` (6) — kul 45 tests (ginati
   discovery se, check se pehle; kul suite 591/45 files bhi wahi
   mila jo pichhle runs me mila tha). Poori suite ~21-26 min hai,
   is chhote run me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab paanchon targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (08:07 IST run, runtime 66.8s)

- **Targeted tests:** `test_gpt.py` + `test_gpt_dropout.py` +
  `test_gpt_long.py` + `test_gpt_lrdecay.py` +
  `test_gpt_size_compare.py` mila ke **45/45 pass, koi skip nahi**
  (`Ran 45 tests in 66.765s — OK`, exit 0). Isme dropout=0 ka
  bit-identical hona, frozen-mask finite-difference grad-check,
  long/lrdecay recorded val loss aur recorded sample ka exact
  reproduce hona, aur cosine LR schedule ke band-form milaan
  shamil hain.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Baaki targeted files (GAN variants:
  test_gan, test_gan_resume, test_gan_v2–v6 aadi) is grind me
  abhi tak nahi chali — woh agle #5 runs ke liye bachi hain, is
  check ka hissa nahi thi.

### Verdict

**Check saaf.** GPT ke paanchon variant file bina skip pass hain;
koi kami nahi mili. Ship/push/HF kuch nahi hua, koi file badli
nahi gayi (sirf ye progress file).

---

## Run 08:37 IST — Queue #5: GAN variants (gan/resume/v2–v6) verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur gyarah #5 check (03:07 test count/demo numbers, 03:37
references/links, 04:07 words/letters numbers, 04:37 GPT/GAN
registry, 05:07 core math, 05:37 optimizers/sequence/transformer,
06:07 checkpoint/save-guard/checksum/download safety, 06:37
nn_api/edge-cases/quickstart/encoding, 07:07
accel/fastmath/cnn_digit/datasets, 07:37
letters_registry_edge/mouse_style/new_models/training, 08:07 GPT
variants) ho chuke hain; ye #5 ka agla verification hai — naya
pilot invent nahi. Is baar GAN ke woh variant path jaanche jayenge
jo is grind me abhi tak nahi chale. `test_gan_v6_registry.py` 04:37
run me ho chuka hai, isliye dobara nahi chalega.

1. **Targeted tests:** `tests/test_gan.py` (18),
   `tests/test_gan_resume.py` (2), `tests/test_gan_v2.py` (20),
   `tests/test_gan_v3.py` (35), `tests/test_gan_v4.py` (6),
   `tests/test_gan_v4_mid_epoch_resume.py` (5),
   `tests/test_gan_v4_stale_cache.py` (3),
   `tests/test_gan_v5.py` (6), `tests/test_gan_v6.py` (7)
   — kul 102 tests (ginati discovery se, check se pehle; kul suite
   591/45 files bhi wahi mila jo pichhle runs me mila tha). Poori
   suite ~21-26 min hai, is chhote run me nahi chalegi.
2. Skip mile to wajah likhi jayegi; skip ko pass nahi kaha jayega.

**Bar:** check tabhi "saaf" kahlayega jab nauon targeted test
file bina fail pass hon (skip sirf wajah ke saath chalega). Koi
fail/skip mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (08:37 IST run, runtime 422s)

- **Targeted tests:** `test_gan.py` + `test_gan_resume.py` +
  `test_gan_v2.py` + `test_gan_v3.py` + `test_gan_v4.py` +
  `test_gan_v4_mid_epoch_resume.py` +
  `test_gan_v4_stale_cache.py` + `test_gan_v5.py` +
  `test_gan_v6.py` mila ke **102/102 pass, koi skip nahi**
  (`Ran 102 tests in 421.965s — OK`, exit 0). Isme v5/v6 ke
  frozen-critic bit-identical check, critic/FM gradient finite-
  difference milaan (max farak 1e-9 ke order ka), v4 mid-epoch
  resume ka bit-identical hona aur stale-cache contract shamil
  hain.
- Poori suite is run me nahi chali, isliye "poori suite green"
  ka daava nahi. Iske saath is grind me targeted roop se chale
  test files ki list lagbhag poori ho gayi hai; agla #5 run bachi
  hui koi asal kami dhoondhkar verify karega, naya kaam invent
  nahi karega.

### Verdict

**Check saaf.** GAN ke nauon variant file bina skip pass hain;
koi kami nahi mili. Ship/push/HF kuch nahi hua, koi file badli
nahi gayi (sirf ye progress file).

---

## Run 09:07 IST — Queue #5: poori suite ki tukdon-wali coverage ka hisaab verify

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur baarah #5 check (03:07 se 08:37 IST tak) ho chuke
hain; ye #5 ka agla verification hai — naya pilot invent nahi.
08:37 run ke baad targeted roop se chale test files ki list
lagbhag poori dikhi, isliye is baar wahi daava kagaz par jaancha
jayega: kya is grind ke runs me asal me saare 45 test files aur
saare 591 tests ek-ek baar chal chuke hain, ya koi file chhooti /
do baar gini gayi hai?

1. **File coverage:** `tests/test_*.py` ki har file ka naam is
   progress file ke kisi run me aaya ho (03:37 references wala run
   test file nahi chalata, woh ginati me nahi).
2. **Ginati milaan:** har run me likhi test ginati ka jod asal
   discovery total (591) ke barabar ho, aur per-file discovery
   ginati jahan run me alag se likhi hai wahan usse mile.
3. Ye tukdon-wali coverage hai, ek saath chali poori suite nahi —
   "poori suite ek run me green" ka daava isse bhi nahi banega,
   kyunki files ke beech ka interaction (shared state, order)
   tukdon me nahi jaancha gaya.

**Bar:** check tabhi "saaf" kahlayega jab (a) koi test file
chhooti na ho, (b) runs ki ginati ka jod 591 exact aaye, aur
(c) per-file ginati me koi farak na mile. Koi chhooti file ya
ginati farak mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (09:07 IST run)

- **File coverage:** 45/45 test files is progress file ke 09:07 se
  pehle wale runs me naam se aayi hain — koi file chhooti nahi
  (jaanch is run ke apne section ko chhodkar ki gayi, taaki ye run
  khud ko saboot na banaye).
- **Ginati milaan:** runs me likhi ginati ka jod
  9+22+35+62+68+62+85+62+39+45+102 = **591 exact**, jo asal
  discovery total (591 tests / 45 files) ke barabar hai. Per-file
  discovery ginati har us jagah mili jahan run me alag se likhi
  thi; jahan sirf jod likha tha (04:37: 35) wahan bhi hisaab
  milta hai — `test_gpt_longrun_registry.py` 20 +
  `test_gan_v6_registry.py` 15 = 35.
- Matlab is grind ke tukdon me **saare 591 tests chal chuke hain:
  590 pass, 1 skip (07:37 wala local-backup skip, wajah ke saath),
  0 fail.** Dhyaan: 590 pass ki ye ginati README ke purane
  "590 tests" wale dated count se alag cheez hai — woh 21 Dec ki
  kul ginati thi, ye aaj ke pass hue tests hain; dono ko milana
  galat hoga.

### Verdict

**Check saaf.** Koi test file chhooti nahi, ginati ka jod exact
591 aaya, per-file ginati me koi farak nahi. Caveat wahi jo bar
me likha tha: ye tukdon-wali coverage hai — poori suite ek saath
ek run me is grind me nahi chali, isliye files ke beech ke
interaction/order wali galti isse pakdi nahi jayegi aur "poori
suite ek run me green" ka daava nahi banta. Ship/push/HF kuch
nahi hua, koi file badli nahi gayi (sirf ye progress file).

---

## Run 09:37 IST — Queue #5: repo git haalat verify (grind me kuch ship/overwrite to nahi)

### Bar aur design (check se PEHLE likha gaya)

Queue 1-4 aur terah #5 check (03:07 se 09:07 IST tak) ho chuke
hain; ye #5 ka agla verification hai — naya pilot invent nahi.
Poore grind ka rule tha: demo/weights/code ship nahi, push/HF
upload nahi, purane best weights overwrite nahi — sirf ye progress
file badlegi. Is run me wahi daava repo ki asal git haalat se
jaancha jayega:

1. **Working tree:** `git status --porcelain` me sirf ye progress
   file (aur pehle se maujood, grind se pehle ke untracked pilot
   record) dikhne chahiye; koi tracked weights/code/demo file
   modified nahi honi chahiye.
2. **Push:** local HEAD aur uski upstream (agar set hai) ke beech
   grind ke dauraan bana koi naya commit nahi hona chahiye —
   ahead/behind ginati aur aakhri commit ka samay likha jayega.
   Remote se fetch nahi hoga (network jaanch is check se bahar
   hai), isliye daava sirf local record tak seemit rahega.

**Bar:** check tabhi "saaf" kahlayega jab (a) koi tracked
weights/code/demo file modified na mile, aur (b) aakhri commit
grind shuru hone (28 Dec ~00:45 IST) se pehle ka ho. Koi farak
mile to woh asal kami ke roop me likha jayega.
Ship/push/HF kuch nahi; koi file badli nahi jayegi (sirf ye
progress file).

### Result (09:37 IST run)

- **Git haalat wala design chal hi nahi paya:** is working copy
  (`~/workspace/neural-network`) me `.git` folder hi nahi hai —
  `git status`/`git log` dono "not a git repository" dete hain.
  Matlab push/commit ki haalat is copy se verify nahi ho sakti;
  woh jaanch is run me nahi hui aur uska daava bhi nahi hai.
  Ye khud ek jaankari hai: grind ke "push nahi hua" wale daave
  is copy ke git record se saabit nahi hote, sirf har run ke
  apne record se hain.
- **Uski jagah mtime jaanch (wahi daava, dusra raasta):** grind
  shuru hone ke samay (28 Dec ~00:45 IST = 27 Dec 19:15 UTC) ke
  baad badli files poori repo copy me sirf **2** hain, dono
  benchmark record hain: `benchmarks/gan_soup_pilot_2026-12-28.md`
  (00:48 IST, pehla pilot) aur ye progress file khud. Koi tracked
  weights/code/demo file grind ke dauraan modify nahi hui
  (`__pycache__`/`.pyc` chhodkar gina gaya).
- Caveat: mtime jaanch ye saabit nahi karti ki koi file mtime
  bachakar badli nahi gayi, aur push ki haalat upar wali wajah
  se is copy se jaanchi hi nahi ja sakti. Weights ke liye har
  pilot run me sha256 pehle/baad same verify hua tha — woh
  saboot is jaanch se alag aur mazboot hai.

### Verdict

**Check saaf, ek seema ke saath.** Grind ke dauraan repo copy me
sirf do benchmark record file badli hain; koi weights/code/demo
file modify nahi hui. Seema ye hai ki is copy me `.git` na hone
se push/commit ki haalat yahan se verify nahi hoti — final
summary me ye seema saaf likhni hogi, "push nahi hua" ka daava
sirf runs ke apne record par hai. Ship/push/HF is run me kuch
nahi hua, koi file badli nahi gayi (sirf ye progress file).
Agla run 10:00 IST ke baad ka hoga to final summary + watchdog
remove hoga; usse pehle ka run ho to queue #5 ka agla
verification hoga (naya kaam invent nahi).

---

## Final summary — 10:07 IST run (10:00 IST ke baad, naya pilot nahi chala)

Boss ke order wala samay (Monday 28 Dec 2026 subah 10:00 IST) poora
ho gaya, isliye is run me koi naya pilot shuru nahi kiya gaya.
Poora grind ka saar:

1. **GAN soup (pehla pilot + finer sweep):** alpha 0.25 aur 0.5
   original bar par **MET** (alpha 0.5: MLP 975/1000, CNN 965/1000,
   ink gap +0.0062, stroke gap +0.0583; v6 baseline 970/962,
   +0.0113/+0.0836). Finer alphas 0.35–0.60 bhi original bar MET,
   par alpha 0.5 se behtar candidate ka dono-seed Pareto bar
   **NOT MET** — alpha 0.5 hi santulit candidate hai. Margin chhote
   hain (1000 samples par kuch points), "pakka behtar" ka daava
   nahi. Demo ab bhi v6 par hai; ship-or-keep-v6 faisla Boss ka
   pending hai.
2. **Letters G/Q bias+threshold sweep:** **NOT MET.** Validation
   (train se 400/class) par chuna point (bias 0.75, threshold 0.3)
   test canvas par 18,386/20,800 = 88.39% (baseline barabar),
   G 572/800, Q 588/800 (Q baseline 592 se neeche). Shipped point
   (0.75, 0.5) hi rehta hai.
3. **GPT decoding finer sweep:** **NOT MET.** Sabse achha config
   T0.5/top-p0.90 fresh sample par real-word 93.30% (2465/2642),
   anchor se +1.99pp, unique ratio girawat 0.057 — teeno shartein
   (>=93.95%, anchor se >=+2.00pp, girawat <=0.05) poori nahi huin.
   Text har config par garbled hai; demo T0.6/top-p0.95 par hi hai.
4. **Words 5-view shift TTA:** bar **MET.** Fresh sample par
   combined whole-word 364/600 (60.67%) vs anchor 344/600
   (57.33%), +20 shabd (shart >=+12); normal +11, tight +9;
   per-letter 2531/2802 vs 2494/2802. Keemat demo inference 5x
   hogi; ship se pehle naye seed par confirm banta hai. Demo ab
   bhi centre-only shipped path par hai; TTA lagana hai ya nahi,
   faisla Boss ka pending hai.
5. **Queue #5 verification (chaudah check, 03:07–09:37 IST):**
   demo/README headline numbers me koi bina-tareekh wala farak
   nahi; koi toota local reference/orphan weight nahi; grind ke
   tukdon me saare 591 tests chal chuke hain — 590 pass, 1
   wajah-wala skip (local backup file repo me nahi), 0 fail
   (tukdon-wali coverage hai, ek saath chali poori suite nahi).
   Do chhoti kami mili: README ka dated test count 590 (21 Dec)
   asal 591 se ek peeche hai, aur GPT JS exporter tests me 2
   unclosed-file `ResourceWarning` hain — dono agli safai/README
   update par theek karne bante hain, is grind me kuch badla nahi
   gaya.

Poore grind me demo/weights/code ship nahi hua, push/HF upload
nahi hua, purane best weights overwrite nahi hue — repo copy me
sirf do benchmark record file badli hain (09:37 mtime jaanch).
Seema: is copy me `.git` na hone se push/commit ki haalat yahan
se verify nahi hoti; "push nahi hua" ka daava har run ke apne
record par hai. MET hue dono candidate (GAN soup alpha 0.5,
Words TTA) ship nahi hue hain — dono faisle Boss ke pending hain.
Ye watchdog job (`nn-pilot-grind-watchdog`) final summary ke saath
remove kiya ja raha hai.
