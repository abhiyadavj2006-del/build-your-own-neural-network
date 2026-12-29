# GAN weight-averaging (model soup) pilot — 28 Dec 2026

Boss order: "Phir bhi ek chhota pilot chalao" (Luna ki salah ke baad bhi
ki aur training faydemand nahi). Ye training NAHI hai — sirf do maujood
weights ka average + eval hai, minuteon ka kaam.

## Idea

- v6 (live): identity mazboot — independent MLP 970/1000, CNN 962/1000 —
  par stroke mote: ink gap +0.0113, stroke gap +0.0836.
- ep17 snapshot (teeno training): stroke saaf — ink gap +0.0002,
  stroke gap -0.0399 — par identity kam: MLP 962/1000, CNN 951/1000.
- Soup: `soup = (1 - alpha) * v6 + alpha * ep17`, alpha = 0.25, 0.5, 0.75.
  Beech ka average dono ka behtar hissa de sakta hai — ya nahi, naap kar
  pata chalega.

## Bar (eval se pehle likha gaya)

Koi alpha tabhi **MET** jab teeno shartein ek saath poori hon:

- fresh-1000 independent MLP >= 970/1000, AUR
- fresh-1000 independent CNN >= 962/1000, AUR
- |ink gap| < 0.0113 AUR |stroke gap| < 0.0836 (v6 se dono stroke gap chhote)

Warna **NOT MET**, v6 hi rahega. MET ho tab bhi ship/push nahi hoga —
Boss ka faisla hoga.

## Protocol (snapshot-check wala hi)

Fresh-1000: 100/digit, digits 0..9 order, z~N(0,1) seed 20261213
(wahi latent set jis par v6/ep17 ke upar wale numbers naape gaye the).
Independent MLP (data/mnist_model.json) + independent CNN
(data/cnn_model.json), 14x14 downscale par. Stroke gaps real MNIST test
(10,000) se: ink 0.13251, stroke 2.07402.
Weights: v6 = data/gan_v6_full_model.json,
ep17 = data/gan_v7_teeno_2026-12-24_ep17_model.json.
Averaged weights scratch me banege; asal files hash se untouched verify
hongi.

## Results — seed 20261213 (bar wala set)

| model | MLP /1000 | CNN /1000 | ink gap | stroke gap | verdict |
|---|---|---|---|---|---|
| v6 (live) | 970 | 962 | +0.0113 | +0.0836 | baseline |
| soup alpha 0.25 | 975 | 966 | +0.0089 | +0.0830 | **MET** |
| soup alpha 0.5 | 975 | 965 | +0.0062 | +0.0583 | **MET** |
| soup alpha 0.75 | 971 | 960 | +0.0032 | +0.0186 | NOT MET (CNN) |
| ep17 | 962 | 951 | +0.0002 | -0.0399 | NOT MET |

## Fresh seed 20261226 confirmation (bar is set par nahi bana tha)

| model | MLP /1000 | CNN /1000 | ink gap | stroke gap |
|---|---|---|---|---|
| v6 (live) | 983 | 965 | +0.0135 | +0.1201 |
| soup alpha 0.25 | 983 | 970 | +0.0115 | +0.1263 |
| soup alpha 0.5 | 978 | 973 | +0.0089 | +0.1030 |
| soup alpha 0.75 | 966 | 972 | +0.0061 | +0.0635 |
| ep17 | 961 | 961 | +0.0030 | +0.0136 |

Dhyaan: stroke gap seed ke saath hilta hai — fresh seed par v6 khud
+0.1201 hai, isliye absolute bar-threshold fresh seed par laagu nahi
hota; tulna usi seed ke v6 se karni chahiye. Us hisaab se alpha 0.5
dono seed par v6 se behtar ya barabar-ke-paas hai: seed 20261213 par
chaaron number v6 se behtar, fresh seed par CNN aur dono gap behtar,
MLP 978 vs 983 thoda neeche. Alpha 0.25 ka stroke fresh seed par v6
se bada (+0.1263 vs +0.1201) nikla, isliye alpha 0.5 zyada pakka hai.

## Verdict

**Bar MET — alpha 0.25 aur 0.5 dono.** Alpha 0.5 sochne layak hai:
identity v6 jaisi ya behtar, stroke asal ke zyada paas. Margin chhote
hain (1000 samples par kuch points), isliye ye "pakka behtar" ka daava
nahi hai — par do seed par disha ek hi hai. Ship/push NAHI kiya gaya;
demo ab bhi v6 par hai. Faisla Boss ka hai.

Averaged weights scratch me hain: /tmp/gan-soup-pilot/gan_soup_alpha*.json
(yeh ephemeral hai; ship karna ho to dobara banana minute ka kaam hai).
Asal v6/ep17/classifier files ke sha256 pehle/baad same verify hue —
kuch overwrite nahi hua.
