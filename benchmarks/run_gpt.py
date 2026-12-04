"""
run_gpt.py -- Tiny Shakespeare GPT benchmark for the from-scratch network.

    python3 benchmarks/run_gpt.py           # full benchmark (default)
    python3 benchmarks/run_gpt.py --quick   # tiny smoke run (fast)

What it does
------------
1. Loads data/tiny_shakespeare.txt (a ~160 KB excerpt of the Tiny
   Shakespeare corpus, public domain) and builds a character
   tokenizer from it (61 characters).
2. Splits the encoded corpus 90/10 into train/validation.
3. Trains a small causal GPT from src/gpt.py -- token embedding +
   2 TransformerEncoderBlock layers (d_model=64, 4 heads, d_ff=256)
   + final LayerNorm + linear lm_head -- with Adam, mini-batches of
   random 64-token windows, gradient clipping. Pure Python, no
   numpy/torch/sklearn.
4. Reports REAL measured initial/final train and validation loss,
   wall-clock time and generated text samples, and saves:
     data/gpt_model.json          -- trained weights (plain JSON)
     benchmarks/gpt_results_30step.json -- every number + the exact
       config (the 300-step record lives in benchmarks/gpt_results.json,
       written by run_gpt_300.py -- this script must never overwrite it)

Deterministic: fixed seed (42) everywhere; the seed is printed.

Default config: 30 steps, batch size 4, lr 0.004, block size 64.
Pure-Python training takes roughly 10 minutes on this machine; use
--steps / --batch-size for a smaller run, or --quick for a smoke test.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gpt import CharTokenizer, GPT, load_corpus, train_gpt  # noqa: E402


DEFAULT_CONFIG = {
    "n_layer": 2,
    "n_embd": 64,
    "n_head": 4,
    "block_size": 64,
    "d_ff": 256,
    "steps": 30,
    "batch_size": 4,
    "lr": 0.004,
    "clip": 1.0,
    "seed": 42,
    "val_batches": 8,
}

PROMPTS = [
    "First Citizen:\n",
    "ROMEO:\n",
    "To be, or not to be",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--quick", action="store_true",
                        help="tiny smoke run: 3 steps, batch 2, short samples")
    args = parser.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.quick:
        cfg["steps"] = 3
        cfg["batch_size"] = 2

    corpus_path = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")
    text = load_corpus(corpus_path)
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train_ids, val_ids = data[:split], data[split:]

    print("=== Tiny Shakespeare GPT benchmark ===")
    print(f"corpus: {corpus_path}")
    print(f"  chars: {len(text)}, tokens: {len(data)}, "
          f"vocab: {tok.vocab_size}")
    print(f"  train tokens: {len(train_ids)}, val tokens: {len(val_ids)}")
    print(f"config: {cfg}")
    print(f"seed: {cfg['seed']}")

    model = GPT(tok.vocab_size, n_layer=cfg["n_layer"],
                n_embd=cfg["n_embd"], n_head=cfg["n_head"],
                block_size=cfg["block_size"], d_ff=cfg["d_ff"],
                seed=cfg["seed"])
    print(f"model parameters: {model.num_parameters()}")

    t0 = time.time()
    history = train_gpt(model, train_ids, val_ids,
                        steps=cfg["steps"], batch_size=cfg["batch_size"],
                        block_size=cfg["block_size"], lr=cfg["lr"],
                        seed=cfg["seed"], clip=cfg["clip"],
                        val_batches=cfg["val_batches"])
    train_seconds = time.time() - t0

    # -- generation (context window 32 keeps each step cheap) -------------
    n_new = 20 if args.quick else 80
    samples = []
    print("generated samples (temperature=0.8, top_k=40):")
    for prompt in PROMPTS:
        ids = model.generate(tok.encode(prompt), n_new, temperature=0.8,
                             top_k=40, seed=1234, context=32)
        sample = tok.decode(ids)
        samples.append({"prompt": prompt, "text": sample,
                        "temperature": 0.8, "top_k": 40})
        print(f"--- prompt {prompt!r} ---")
        print(sample)
        print("---")

    wall_seconds = time.time() - t0

    # -- save weights + results --------------------------------------------
    weights_path = os.path.join(REPO_ROOT, "data", "gpt_model.json")
    model.save(weights_path)
    print(f"saved weights to {weights_path}")

    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "corpus": "data/tiny_shakespeare.txt (Tiny Shakespeare excerpt, "
                  "public domain, via "
                  "https://raw.githubusercontent.com/karpathy/char-rnn/"
                  "master/data/tinyshakespeare/input.txt)",
        "chars": len(text),
        "tokens": len(data),
        "vocab_size": tok.vocab_size,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "config": cfg,
        "seed": cfg["seed"],
        "parameters": model.num_parameters(),
        "train_loss_initial": history["train_losses"][0],
        "train_loss_final": history["final_train_loss"],
        "train_losses": history["train_losses"],
        "train_steps_logged": history["steps"],
        "val_loss_initial": history["val_loss_initial"],
        "val_loss_final": history["val_loss_final"],
        "val_batches": cfg["val_batches"],
        "train_wall_seconds": round(train_seconds, 1),
        "total_wall_seconds": round(wall_seconds, 1),
        "samples": samples,
    }
    results_path = os.path.join(HERE, "gpt_results_30step.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}")
    print(f"train loss: {history['train_losses'][0]:.4f} "
          f"-> {history['final_train_loss']:.4f}")
    print(f"val loss:   {history['val_loss_initial']:.4f} "
          f"-> {history['val_loss_final']:.4f}")
    print(f"wall clock: {wall_seconds:.1f}s "
          f"(training {train_seconds:.1f}s)")


if __name__ == "__main__":
    main()
