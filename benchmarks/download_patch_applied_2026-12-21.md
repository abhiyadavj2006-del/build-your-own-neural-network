# Download patch applied + verified (hissa 2, ROUND 5) — 21 Dec 2026, ~01:39 IST

**Status: patch `src/nn.py` me LAG GAYA hai aur repo me hi verify ho
gaya hai.** Truncated/kharab cached download ab har run par
`BadZipFile` me nahi fasenga — khud dobara download hokar theek ho
jayega. Local push-ready only. **NO push/HF** (push Boss ki haan ke
baad, main chat se).

Source patch/report (hissa 4 ROUND 7):
`benchmarks/download_fix_2026-12-21.patch` +
`benchmarks/download_fix_2026-12-21.md` (bug reproduce, design,
/tmp-copy proof aur caveats wahan detail me hain — yahan repeat
nahi).

## Apply proof

- Apply se pehle current `src/nn.py` sha256 check kiya:
  `6a5610234582f48d4623ca6c4ba755efa3b00d6abe8e0c7699a8612547fa76ca`
  — patch base se **exact match**, isliye koi adapt/hand-edit nahi
  karna pada.
- Backup repo ke bahar (edit se pehle):
  `~/workspace/backups-neural-network-2026-12-21/pre-download-patch-r5-hissa2/nn.py`
  (sha256 upar wala hi, copy ke baad match verify kiya).
- `patch -p1 --dry-run < benchmarks/download_fix_2026-12-21.patch`
  repo root se: saaf (`checking file src/nn.py`, exit 0).
- `patch -p1 < benchmarks/download_fix_2026-12-21.patch`:
  `patching file src/nn.py`, exit 0. Koi `.orig`/`.rej` nahi bana.
- Nayi `src/nn.py`: sha256
  `11f06879f88eee181752e2f8697a470b54ba5e26d12d10ba3ce64fb4967496d9`,
  118,829 bytes, 2,704 lines (pehle 111,393 B / 2,537 lines;
  +204/−37 lines, net +167). `python3 -m py_compile src/nn.py` OK.
- Stdlib only (patch koi naya import nahi jodta — `os`, `time`,
  `urllib`, `zipfile`, `gzip`, `tarfile` pehle se imported the).

## Kya badla (summary, detail source report me)

- `_download(url, dest, what, validate=None)`: valid cache rakhta
  hai; kharab/adhoori cache par saaf Hinglish+English print karke
  dobara download; bytes `dest + ".part"` me chunked (256 KB) +
  `fsync` + Content-Length check + validator check, phir atomic
  `os.replace`; failure/Ctrl-C par `.part` saaf, purani file sirf
  validated nayi file se replace; transfer failure par saaf
  Hinglish+English `RuntimeError`, raw traceback nahi.
- Validators: `_is_valid_mnist_npz` (4 members + zip CRC),
  `_is_valid_idx_gz` (poora gzip + IDX magic/shape),
  `_is_valid_cifar_tar` (poora gzip CRC + 7 batch members).
- `load_mnist` / `load_fashion` / `load_cifar10` validator ke saath
  jud gaye; `download=False` + kharab file = saaf `ValueError`,
  missing file par purana `FileNotFoundError` waisa hi. CIFAR me
  saato batch files check (interrupted extract bhi pakda jata hai).

## Tests (repo me, patch lagne ke baad — sab exit 0)

| Command | Result |
|---|---|
| `python3 -m unittest tests.test_download_recovery -v` | **15/15 PASS, 0 skip**, 0.014s |
| `python3 -m unittest tests.test_nn_api -v` | **40/40 PASS**, 82.587s |
| `python3 -m unittest tests.test_gan_v6_registry -v` | **15/15 PASS**, 7.009s |
| `python3 -m unittest tests.test_gpt_longrun_registry -v` | **20/20 PASS**, 282.103s |

- Download-recovery ke 15 me **ek bhi skip nahi** — skip-guard tabhi
  trigger hota tha jab patch nahi laga tha, isliye ye PASS asal
  proof hai ki fix repo me zinda hai (mock urlopen, network nahi;
  cases: kharab mnist/fashion re-download, valid cache par network
  nahi, `download=False` saaf error + file untouched, interrupted/
  Ctrl-C/truncated/corrupt download par dest+`.part` saaf, stale
  `.part` cleanup, CIFAR tar validator + kharab batch saaf error).
- Registry tests (gan-v6 15 + gpt-longrun 20) aur nn_api 40 pass =
  registry state (15 entries, gan-v6/gpt-longrun JS-first, gan
  local-only, gan-v2 push candidates) patch se tooti nahi.
- Wall times parallel health-suite/GPT CPU contention ke saath hain,
  idle machine ke number nahi — khaaskar gpt-longrun 282s.

## Real cache sanity (network band karke)

`urllib.request.urlopen` ko raise karne wala stub laga kar
(network call hota to test wahin fail hota):

```
cache: .../data/mnist.npz 11490434 bytes
_is_valid_mnist_npz(real cache)=True in 0.57s
load_mnist(n_train=5, n_test=5)  # download=True default
  OK in 6.10s, shapes 5x784 / 5x784
y_train[:5]=[5, 0, 4, 1, 9]  y_test[:5]=[7, 2, 1, 0, 4]
urlopen calls: 0
cache unchanged (size, mtime): True
.part exists: False
SANITY PASS
```

Yani sahi cache par **network bilkul nahi** hota aur file chhui
bhi nahi jaati. (6.10s me purana full-parse-to-lists behaviour +
0.57s CRC validation + parallel contention sab shaamil hai;
validation ka apna cost ~0.6s hai.)

## Caveats (honest, source report se aage ke)

- **Full suite is round me maine nahi chalayi** — health hissa
  parallel full suite chala raha hai; upar ke 4 files (90 tests)
  mere scope ke the. Final manifest se pehle health suite ka result
  dekhna hoga, aur agar health/GPT hisse baad me `src/nn.py` badlein
  to naya hash + `tests.test_download_recovery` re-run zaroor —
  is report ka hash (11f06879…) 01:39 IST ki haalat hai.
- Happy-path cost jaan-boojh kar hai: har `load_mnist` zip CRC
  (~0.6s measured), har `load_fashion` 4 gz validate (extra
  decompress pass). Kharab cache pakadne ka yahi tareeka hai.
- Windows par asli test nahi hua (Linux proof hai); `os.replace` +
  same-folder `.part` Windows-safe design hai, Boss ke laptop par
  pehla asli download hi final proof hoga.
- CIFAR batches extracted-but-kharab hon to saaf error milta hai,
  auto-repair nahi (folder delete karke dobara chalana hoga —
  message yahi kehta hai). Tar kharab ho to auto re-download hai.
- `benchmarks/run_*.py` + `tools/export_digit_model.py` me purana
  download pattern ab bhi hai (beginner path nahi) — alag round ka
  kaam, is patch ke scope se bahar.
- Do parallel downloads ek hi dest par `.part` takra sakte hain
  (purane code me bhi race thi).

## Changed paths (is round me)

- `src/nn.py` — download patch applied (upar hash/size).
- `benchmarks/download_patch_applied_2026-12-21.md` — ye report.
- `benchmarks/use_ready_progress_2026-12-21.md` — progress lines.
- Backup (repo ke bahar):
  `~/workspace/backups-neural-network-2026-12-21/pre-download-patch-r5-hissa2/nn.py`
- README/demo/tests/benchmarks-gpt — touch nahi. NO push/HF.

## Push-ready note (coordinator ke liye)

Push list me `src/nn.py` (naya hash upar) +
`tests/test_download_recovery.py` (15 tests, ab PASS — skip-guard
rakha hai, patch ke saath kabhi skip nahi hoga) +
ye report + source patch/report. Push se pehle final hash dobara
check karna (parallel hisse nn.py badal sakte hain).
