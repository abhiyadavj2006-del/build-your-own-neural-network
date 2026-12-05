"""quickstart.py -- the one-command demo for this repository.

    python3 quickstart.py

Runs a full tiny end-to-end demo with zero setup beyond Python 3.8+:
  1. XOR -- a tiny MLP learns exclusive-or (4/4).
  2. MNIST-quick -- a small CNN trains 1 epoch on 200 digit images
     and is tested on 100 fresh ones (a few seconds).
  3. GPT sample -- a tiny transformer trains 30 steps on a slice of
     Tiny Shakespeare and continues a prompt (honest: after 30 steps
     the text is garbled -- that is what 30 steps buys you).

Everything is measured live, nothing is faked, and the script exits
0 when all three parts ran. It needs data/mnist.npz (downloaded
automatically on first use) and data/tiny_shakespeare.txt (shipped
in the repo). Pure standard library -- nothing to install.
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
    print(f"  XOR accuracy: {acc * 100:.0f}% ({int(acc * 4)}/4)")
    return acc == 1.0


def part_mnist_quick():
    print("[2/3] MNIST-quick -- a small CNN, 200 train / 100 test, "
          "1 epoch")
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
    print(f"  train accuracy: {train_acc * 100:.1f}% "
          f"({int(train_acc * len(ytr))}/{len(ytr)})")
    print(f"  test  accuracy: {test_acc * 100:.1f}% "
          f"({int(test_acc * len(yte))}/{len(yte)})")
    print("  (1 epoch on 200 images is a smoke test, not a benchmark -- "
          "the full CNN scores 98.17% on all 10,000 test images.)")
    return True


def part_gpt_sample():
    print("[3/3] GPT sample -- a tiny transformer, 30 training steps")
    text = load_corpus(os.path.join(REPO_ROOT, "data",
                                    "tiny_shakespeare.txt"))[:2000]
    # Deliberately the smallest model that still learns something:
    # 1 layer, 16 wide, 16-token context -- 30 steps take ~8 seconds.
    t = Text(text, n_layer=1, n_embd=16, n_head=2, block_size=16)
    print(t.summary())
    t0 = time.time()
    history = t.fit(steps=30)
    print(f"  trained in {time.time() - t0:.1f}s, val loss "
          f"{history['val_loss_initial']:.2f} -> "
          f"{history['val_loss_final']:.2f}")
    prompt = "To be, or not to be"
    sample = t.generate(prompt, n_new=60, temperature=1.0, seed=7)
    print(f"  prompt: {prompt!r}")
    print(f"  generated: {sample!r}")
    print("  (30 steps on a tiny model: real letters and punctuation, "
          "no coherent words yet -- that is what 30 steps buys. The "
          "shipped model, load('gpt'), trained 300 steps.)")
    return True


def main():
    print("=" * 64)
    print("Build Your Own Neural Network -- quickstart (stdlib only)")
    print("=" * 64)
    print()
    t0 = time.time()
    ok_xor = part_xor()
    print()
    ok_mnist = part_mnist_quick()
    print()
    ok_gpt = part_gpt_sample()
    print()
    print("=" * 64)
    total = time.time() - t0
    print(f"QUICKSTART DONE in {total:.1f}s -- XOR {'4/4' if ok_xor else 'FAILED'}, "
          f"MNIST-quick {'ok' if ok_mnist else 'FAILED'}, "
          f"GPT sample {'ok' if ok_gpt else 'FAILED'}")
    print("Next steps: python3 examples/digit_example.py, "
          "examples/gpt_example.py, examples/gan_example.py -- or "
          "from nn import load; load('mnist') in your own script.")
    print("=" * 64)
    return 0 if (ok_xor and ok_mnist and ok_gpt) else 1


if __name__ == "__main__":
    sys.exit(main())
