"""
run_gpt_300.py -- 300-step Tiny Shakespeare GPT run (10x the 30-step run).

Same config as benchmarks/run_gpt.py (2 layers, n_embd 64, 4 heads,
block_size 64, d_ff 256, batch 4, lr 0.004, seed 42, val_batches 8),
same corpus/splits, same prompts plus one fresh prompt ("HAMLET:\n").

Differences from run_gpt.py (deliberate, to protect the 30-step run):
  * saves weights to data/gpt_model_300.json (NOT data/gpt_model.json)
  * writes raw results to benchmarks/gpt_300_run.json (NOT gpt_results.json)
    -- the merge into gpt_results.json (keeping the 30-step numbers under
    "previous_30_step_run") is a separate, manual step after verification.

Run detached: nohup python3 benchmarks/run_gpt_300.py > benchmarks/gpt_300.log 2>&1 &
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gpt import CharTokenizer, GPT, load_corpus, train_gpt  # noqa: E402

CONFIG = {
    "n_layer": 2,
    "n_embd": 64,
    "n_head": 4,
    "block_size": 64,
    "d_ff": 256,
    "steps": 300,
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
    "HAMLET:\n",  # fresh prompt, not in the 30-step run
]


def main():
    corpus_path = os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt")
    text = load_corpus(corpus_path)
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train_ids, val_ids = data[:split], data[split:]

    print("=== Tiny Shakespeare GPT benchmark -- 300 steps ===", flush=True)
    print(f"corpus: {corpus_path}", flush=True)
    print(f"  chars: {len(text)}, tokens: {len(data)}, "
          f"vocab: {tok.vocab_size}", flush=True)
    print(f"  train tokens: {len(train_ids)}, val tokens: {len(val_ids)}",
          flush=True)
    print(f"config: {CONFIG}", flush=True)

    model = GPT(tok.vocab_size, n_layer=CONFIG["n_layer"],
                n_embd=CONFIG["n_embd"], n_head=CONFIG["n_head"],
                block_size=CONFIG["block_size"], d_ff=CONFIG["d_ff"],
                seed=CONFIG["seed"])
    print(f"model parameters: {model.num_parameters()}", flush=True)

    t0 = time.time()
    history = train_gpt(model, train_ids, val_ids,
                        steps=CONFIG["steps"], batch_size=CONFIG["batch_size"],
                        block_size=CONFIG["block_size"], lr=CONFIG["lr"],
                        seed=CONFIG["seed"], clip=CONFIG["clip"],
                        val_batches=CONFIG["val_batches"])
    train_seconds = time.time() - t0

    samples = []
    print("generated samples (temperature=0.8, top_k=40):", flush=True)
    for prompt in PROMPTS:
        ids = model.generate(tok.encode(prompt), 80, temperature=0.8,
                             top_k=40, seed=1234, context=32)
        sample = tok.decode(ids)
        samples.append({"prompt": prompt, "text": sample,
                        "temperature": 0.8, "top_k": 40})
        print(f"--- prompt {prompt!r} ---", flush=True)
        print(sample, flush=True)
        print("---", flush=True)

    wall_seconds = time.time() - t0

    weights_path = os.path.join(REPO_ROOT, "data", "gpt_model_300.json")
    model.save(weights_path)
    print(f"saved weights to {weights_path}", flush=True)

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
        "config": CONFIG,
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "train_loss_initial": history["train_losses"][0],
        "train_loss_final": history["final_train_loss"],
        "train_losses": history["train_losses"],
        "train_steps_logged": history["steps"],
        "val_loss_initial": history["val_loss_initial"],
        "val_loss_final": history["val_loss_final"],
        "val_batches": CONFIG["val_batches"],
        "train_wall_seconds": round(train_seconds, 1),
        "total_wall_seconds": round(wall_seconds, 1),
        "samples": samples,
    }
    results_path = os.path.join(HERE, "gpt_300_run.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"train loss: {history['train_losses'][0]:.4f} "
          f"-> {history['final_train_loss']:.4f}", flush=True)
    print(f"val loss:   {history['val_loss_initial']:.4f} "
          f"-> {history['val_loss_final']:.4f}", flush=True)
    print(f"wall clock: {wall_seconds:.1f}s "
          f"(training {train_seconds:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
