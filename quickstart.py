"""quickstart.py -- the one-command demo for this repository.

    python3 quickstart.py
    (Windows par python3 ki jagah `python quickstart.py` chalao,
    ya `py quickstart.py` -- wahan python3 aksar Microsoft Store
    khol deta hai.)

Runs a full tiny end-to-end demo with zero setup beyond Python 3.8+
(plus internet on the first run only, for the MNIST download below).
Time expectation: ~20-26 s measured with MNIST already cached,
~45 s measured on a fresh clone including the download -- a slower
or busier laptop, or slow internet, will take longer, that is
normal.
  1. XOR -- a tiny MLP learns exclusive-or (4/4 with the fixed seed;
     the printed accuracy is the live result either way).
  2. MNIST-quick -- a small CNN trains 1 epoch on the first 200
     training digit images and is tested on the first 100 held-out
     test images (the same 200/100 every run, not fresh samples --
     a smoke test, so its % will be far below the full CNN's).
  3. GPT sample -- a tiny transformer trains 30 steps on a slice of
     Tiny Shakespeare and continues a prompt (honest: after 30 steps
     the text is garbled -- that is what 30 steps buys you).

Everything is measured live, nothing is faked. The script exits 0
only if XOR really scored 4/4 and the other two parts ran to
completion -- "MNIST-quick ok / GPT sample ok" in the final line
means those parts ran, not that they scored well; the accuracies
and losses printed above that line are the honest result. It needs
data/mnist.npz (11.49 MB, downloaded automatically on first use --
internet chahiye pehli baar -- then cached, baad me download nahi
hoga) and data/tiny_shakespeare.txt (shipped in the repo). Pure
standard library -- nothing to install.

Rokna / dobara chalana surakshit hai: beech me Ctrl-C dabao ya
internet kat jaye to adhoori download file khud saaf ho jati hai
aur kharab cache agli baar khud dobara download ho jata hai --
haath se kuch delete karne ki zaroorat nahi, bas dobara chalao.
Pehli baar internet hi na ho to part 2 par script ek saaf
Hinglish message ke saath rukega (koi traceback nahi dikhega)
aur exit code 1 dega; internet jod kar dobara chalao -- script
shuru se chalega, par part 1 (XOR) sirf kuch second ka hai aur
download phir se hoga.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "src"))

from nn import CNN, Text, MLP, load_corpus, load_mnist  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def part_xor():
    print("[1/3] XOR -- can a tiny network learn exclusive-or?")
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [0, 1, 1, 0]
    m = MLP([2, 4, 1])
    print(m.summary())
    t0 = time.time()
    history = m.fit(X, y)
    print(f"  trained in {time.time() - t0:.1f}s, "
          f"final loss {history[-1]:.4f}")
    for x, t in zip(X, y):
        print(f"    {x} -> {m.predict_proba(x)[0]:.4f} "
              f"(true {t}, predicted {m.predict(x)})")
    acc = m.score(X, y)
    print(f"  XOR accuracy: {acc * 100:.0f}% ({round(acc * 4)}/4)")
    return acc == 1.0


def part_mnist_quick():
    print("[2/3] MNIST-quick -- a small CNN, 200 train / 100 test, "
          "1 epoch")
    print("  MNIST load ho raha hai (pehli baar 11.49 MB download, "
          "internet chahiye; phir cache se, download nahi hoga)...")
    Xtr, ytr, Xte, yte = load_mnist(n_train=200, n_test=100)
    print(f"  loaded MNIST: {len(Xtr)} train / {len(Xte)} test images")
    c = CNN(num_classes=10)
    print(c.summary())
    t0 = time.time()
    history = c.fit(Xtr, ytr, epochs=1)
    print(f"  trained in {time.time() - t0:.1f}s, "
          f"final loss {history[-1]:.4f}")
    train_acc = c.score(Xtr, ytr)
    test_acc = c.score(Xte, yte)
    # round(), not int(): int(0.57 * 100) is 56 in floating point,
    # which would print a count that contradicts the % beside it.
    print(f"  train accuracy: {train_acc * 100:.1f}% "
          f"({round(train_acc * len(ytr))}/{len(ytr)})")
    print(f"  test  accuracy: {test_acc * 100:.1f}% "
          f"({round(test_acc * len(yte))}/{len(yte)})")
    print("  (1 epoch on the first 200 train / first 100 test images "
          "-- same subset every run -- is a smoke test, not a "
          "benchmark: on only 100 test images each image is 1%, so "
          "do not compare this % with the full CNN, which trained "
          "4 epochs on all 60,000 train images and scores 98.17% "
          "(9,817/10,000) on the full test set.)")
    return True


def part_gpt_sample():
    print("[3/3] GPT sample -- a tiny transformer, 30 training steps")
    text = load_corpus(os.path.join(REPO_ROOT, "data",
                                    "tiny_shakespeare.txt"))[:2000]
    # Deliberately the smallest model that still learns something:
    # 1 layer, 16 wide, 16-token context -- 30 steps are part of
    # the ~20-26 s cached total quoted in the docstring above.
    t = Text(text, n_layer=1, n_embd=16, n_head=2, block_size=16)
    print(t.summary())
    t0 = time.time()
    history = t.fit(steps=30)
    print(f"  trained in {time.time() - t0:.1f}s, val loss "
          f"{history['val_loss_initial']:.4f} -> "
          f"{history['val_loss_final']:.4f}")
    prompt = "To be, or not to be"
    sample = t.generate(prompt, n_new=60, temperature=1.0, seed=7)
    print(f"  prompt: {prompt!r}")
    print(f"  generated: {sample!r}  (prompt + 60 new characters)")
    print("  (30 steps on a tiny model: real letters and punctuation, "
          "no coherent words yet -- that is what 30 steps buys. For "
          "comparison load('gpt') trained 300 steps (val loss 2.44) "
          "and the best shipped model load('gpt-longrun') from a "
          "15,000-step run (best val loss 1.6178 at step 14,250; "
          "shipped weights wahi point; big-sample real words "
          "83.19% (995/1196) vs gpt-lrdecay 84.29% (1030/1222), "
          "farak significant nahi) -- even that text is "
          "still garbled, no coherent sentences.)")
    return True


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return 0
    if sys.argv[1:]:
        print(f"usage: python3 {sys.argv[0]}  (Windows: python/py; "
              f"no arguments; got: {' '.join(sys.argv[1:])})",
              file=sys.stderr)
        raise SystemExit(2)
    print("=" * 64)
    print("Build Your Own Neural Network -- quickstart (stdlib only)")
    print("Expect ~20-26s with MNIST cached, ~45s first run "
          "(11.49 MB download); slow/busy laptop ya slow internet "
          "= zyada time, normal hai.")
    print("=" * 64)
    print()
    t0 = time.time()
    ok_xor = part_xor()
    print()
    try:
        ok_mnist = part_mnist_quick()
    except RuntimeError as exc:
        # Sirf download/network galti saaf message me badlo: src/nn.py
        # ka _download har transfer failure ko isi pehchan wale
        # RuntimeError me lapet-ta hai. Koi aur RuntimeError asal bug
        # ho sakta hai -- use traceback ke saath waisa hi jaane do.
        if "download nahi ho paya" not in str(exc):
            raise
        print(file=sys.stderr)
        print("=" * 64, file=sys.stderr)
        print("RUKA / STOPPED: MNIST download nahi ho paya -- pehli "
              "baar internet chahiye.", file=sys.stderr)
        print("  Download sirf 11.49 MB hai (data/mnist.npz); ek "
              "baar ho jaye to cache se chalega aur phir internet "
              "nahi chahiye.", file=sys.stderr)
        print("  Internet jod/check karke wahi command dobara "
              "chalao -- dobara chalana surakshit hai: adhoori "
              "file khud saaf ho gayi hai, haath se kuch delete "
              "mat karo. Script shuru se chalega, par part 1 "
              "(XOR) sirf kuch second ka hai.", file=sys.stderr)
        print(f"  Asal wajah / details: {exc}", file=sys.stderr)
        print("=" * 64, file=sys.stderr)
        return 1
    print()
    ok_gpt = part_gpt_sample()
    print()
    print("=" * 64)
    total = time.time() - t0
    print(f"QUICKSTART DONE in {total:.1f}s -- XOR {'4/4' if ok_xor else 'FAILED'}, "
          f"MNIST-quick {'ok' if ok_mnist else 'FAILED'}, "
          f"GPT sample {'ok' if ok_gpt else 'FAILED'}")
    print("Next steps (repo folder se chalao; Windows par python3 ki "
          "jagah python/py):")
    print("  python3 examples/digit_example.py   -- pre-trained digit "
          "CNN/MLP + tiny training, MNIST cache reuse hoga")
    print("  python3 examples/letter_example.py  -- pre-trained A-Z "
          "letters, koi download nahi")
    print("  python3 examples/gpt_example.py     -- pre-trained GPT "
          "samples + 30-step training (~1-2 minute lagega)")
    print("  python3 examples/gan_example.py     -- generated digits "
          "(gan-v6, fresh clone me chalta hai)")
    print("  Ya Python me pre-trained model load karo: "
          "import sys; sys.path.insert(0, 'src'); "
          "from nn import load; print(load('mnist-cnn').summary())")
    print("  Registry me kul 15 models hain; fresh clone me 14/15 "
          "chalte hain, sirf gan v1 local/Hugging Face-only hai "
          "(push se pehle GitHub clone 11/15 tha, woh number ab "
          "purana hai -- list_models() har ek ki fresh-clone "
          "haalat khud batata hai):")
    print("    import sys; sys.path.insert(0, 'src'); "
          "from nn import list_models; list_models()")
    print("=" * 64)
    return 0 if (ok_xor and ok_mnist and ok_gpt) else 1


if __name__ == "__main__":
    sys.exit(main())
