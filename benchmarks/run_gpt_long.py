"""run_gpt_long.py -- long Tiny Shakespeare GPT run, restart-proof.

Continues the 300-step model (data/gpt_model_300.json, val 2.4438) with
the SAME config (2 layers, n_embd 64, 4 heads, block_size 64, d_ff 256,
batch 4, lr 0.004, clip 1.0, seed 42, val_batches 8, val seed 43) until
the val loss genuinely plateaus, then saves the long-run model.

Training proceeds in chunks (default 50 steps). After every chunk the
val loss is evaluated and a FULL checkpoint is written (atomic tmp +
rename) to data/gpt_long_checkpoint.json:

    model weights + Adam moments (t, m, v, in parameters() order)
    + the batch rng state + step counters + val/train histories
    + accumulated train seconds

A VM restart therefore loses at most the chunk in progress. Relaunch
with the same command to resume; the resumed trajectory continues the
same Adam/rng state (bit-identical to an uninterrupted run from the
same checkpoint, modulo float JSON roundtrip, which is exact for
Python repr floats).

Plateau rule: val loss is evaluated every chunk; an improvement only
counts if val < best_val - 0.02 (the val estimate over 8 batches is
noisy, so sub-0.02 wiggles do not reset the clock). Stop when no such
improvement has happened for --plateau-window steps (default 500),
with at least that many additional steps run. Hard cap:
--max-additional-steps (default 3000, i.e. 3300 total).

NOTE on the first resume: data/gpt_model_300.json carries no Adam
state, so the continuation starts with a fresh Adam (t=0). Expect a
small transient val bump in the first chunk or two; the log will show
it. Checkpoints written by THIS driver do carry Adam state.

Outputs (NEW files only; shipped files are never overwritten):
    data/gpt_long_checkpoint.json   -- resumable checkpoint
    data/gpt_model_long.json        -- final weights
    benchmarks/gpt_results_long.json -- full results + val curve + samples
    benchmarks/gpt_long.log         -- this script's stdout (redirect)

Usage:
    nohup python3 benchmarks/run_gpt_long.py > benchmarks/gpt_long.log 2>&1 &
    # after a restart, relaunch the same command to resume
    python3 benchmarks/run_gpt_long.py --finalize-only   # write final
        # model + results from the checkpoint without training
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gpt import Adam, CharTokenizer, GPT, evaluate, load_corpus, random_batch  # noqa: E402

CONFIG = {
    "n_layer": 2,
    "n_embd": 64,
    "n_head": 4,
    "block_size": 64,
    "d_ff": 256,
    "batch_size": 4,
    "lr": 0.004,
    "clip": 1.0,
    "seed": 42,
    "val_batches": 8,
}
START_TOTAL_STEPS = 300  # steps already banked in gpt_model_300.json
START_WEIGHTS = os.path.join(REPO_ROOT, "data", "gpt_model_300.json")
CHECKPOINT_FORMAT = "gpt-long-checkpoint-v1"

PROMPTS = [
    "First Citizen:\n",
    "ROMEO:\n",
    "To be, or not to be",
    "HAMLET:\n",
]


# ---------------------------------------------------------------------------
# Checkpointing: full training state
# ---------------------------------------------------------------------------

def _adam_snapshot(opt, pairs):
    layers = []
    for param, _grad in pairs:
        state = opt._state.get(id(param))
        if state is None:
            from gpt import _zeros_like
            layers.append({"m": _zeros_like(param), "v": _zeros_like(param)})
        else:
            m, v = state
            layers.append({"m": m, "v": v})
    return {"t": opt.t, "layers": layers}


def _adam_restore(opt, pairs, snap):
    opt.t = snap["t"]
    opt._state.clear()
    assert len(snap["layers"]) == len(pairs), "adam snapshot size mismatch"
    for (param, _grad), layer in zip(pairs, snap["layers"]):
        opt._state[id(param)] = (layer["m"], layer["v"])


def save_checkpoint(path, model, opt, rng, steps_done, train_seconds,
                    val_curve, train_curve):
    rng_state = rng.getstate()
    data = {
        "format": CHECKPOINT_FORMAT,
        "config": dict(CONFIG),
        "start_total_steps": START_TOTAL_STEPS,
        "steps_done": steps_done,  # additional steps beyond the 300-step run
        "total_steps": START_TOTAL_STEPS + steps_done,
        "train_seconds": train_seconds,
        "val_curve": val_curve,
        "train_curve": train_curve,
        "weights": model.get_weights(),
        "adam": _adam_snapshot(opt, model.parameters()),
        # random.Random state: (version, internal tuple, gauss_next)
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def load_checkpoint(path):
    with open(path) as f:
        data = json.load(f)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: unknown checkpoint format "
                         f"{data.get('format')!r}")
    assert data["config"] == CONFIG, "checkpoint config mismatch"
    model = GPT(**data["weights"]["config"])
    model.set_weights(data["weights"])
    opt = Adam(lr=CONFIG["lr"])
    _adam_restore(opt, model.parameters(), data["adam"])
    rng_state = data["rng_state"]
    rng = random.Random()
    rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    return (model, opt, rng, data["steps_done"], data["train_seconds"],
            data["val_curve"], data["train_curve"])


# ---------------------------------------------------------------------------
# Finalisation: weights + samples + results JSON from a trained model
# ---------------------------------------------------------------------------

def finalize(model, tok, val_curve, train_curve, train_seconds,
             steps_done, stop_reason):
    weights_path = os.path.join(REPO_ROOT, "data", "gpt_model_long.json")
    model.save(weights_path)
    print(f"saved weights to {weights_path}", flush=True)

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

    results = {
        "model": "char GPT (2-layer transformer, from scratch, pure Python)",
        "corpus": "data/tiny_shakespeare.txt (Tiny Shakespeare excerpt, "
                  "public domain, via "
                  "https://raw.githubusercontent.com/karpathy/char-rnn/"
                  "master/data/tinyshakespeare/input.txt)",
        "continued_from": {
            "weights_file": "data/gpt_model_300.json",
            "steps": START_TOTAL_STEPS,
            "val_loss": 2.443832242520285,
            "results_file": "benchmarks/gpt_results.json",
        },
        "config": dict(CONFIG, steps_total=START_TOTAL_STEPS + steps_done,
                       steps_additional=steps_done),
        "seed": CONFIG["seed"],
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "train_curve": train_curve,
        "val_loss_start": val_curve[0]["val_loss"],
        "val_loss_final": val_curve[-1]["val_loss"],
        "val_loss_best": min(v["val_loss"] for v in val_curve),
        "val_batches": CONFIG["val_batches"],
        "train_wall_seconds": round(train_seconds, 1),
        "stop_reason": stop_reason,
        "samples": samples,
        "weights_file": "data/gpt_model_long.json",
        "checkpoint_file": "data/gpt_long_checkpoint.json",
        "note": ("Continuation of the 300-step run with a fresh Adam "
                 "(the 300-step weights carry no optimiser state); see "
                 "docs/gpt_long_notes.md. Val loss uses the same 8 "
                 "batches (seed 43) as the 300-step run, so the curve "
                 "is directly comparable to 2.4438."),
    }
    results_path = os.path.join(HERE, "gpt_results_long.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT long run: val {val_curve[0]['val_loss']:.4f} -> "
          f"{val_curve[-1]['val_loss']:.4f} "
          f"(best {results['val_loss_best']:.4f}) over "
          f"{steps_done} additional steps ({train_seconds:.0f}s)",
          flush=True)
    print(f"stop reason: {stop_reason}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--max-additional-steps", type=int, default=3000)
    ap.add_argument("--plateau-window", type=int, default=500)
    ap.add_argument("--plateau-eps", type=float, default=0.02)
    ap.add_argument("--checkpoint", default=os.path.join(
        REPO_ROOT, "data", "gpt_long_checkpoint.json"))
    ap.add_argument("--finalize-only", action="store_true",
                    help="write final model + results from the checkpoint "
                         "without training")
    args = ap.parse_args()

    text = load_corpus(os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt"))
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train_ids, val_ids = data[:split], data[split:]

    if os.path.exists(args.checkpoint):
        (model, opt, rng, steps_done, train_seconds,
         val_curve, train_curve) = load_checkpoint(args.checkpoint)
        print(f"RESUMED from {args.checkpoint}: {steps_done} additional "
              f"steps already done (total {START_TOTAL_STEPS + steps_done}), "
              f"{train_seconds:.0f}s banked, last val "
              f"{val_curve[-1]['val_loss']:.4f}", flush=True)
    else:
        model = GPT.load(START_WEIGHTS)
        print(f"loaded {START_WEIGHTS}: {model.num_parameters()} params, "
              f"300-step run val 2.4438", flush=True)
        print("NOTE: fresh Adam (300-step weights carry no optimiser "
              "state); expect a small transient bump in chunk 1.",
              flush=True)
        opt = Adam(lr=CONFIG["lr"])
        rng = random.Random(CONFIG["seed"])
        steps_done = 0
        train_seconds = 0.0
        val_curve = []
        train_curve = []
        t0 = time.time()
        v0 = evaluate(model, val_ids, CONFIG["val_batches"],
                      CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        print(f"  val before training (must reproduce 2.4438): {v0:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        val_curve.append({"step": START_TOTAL_STEPS, "val_loss": v0})

    if args.finalize_only:
        print("finalize-only: writing model + results from checkpoint",
              flush=True)
        finalize(model, tok, val_curve, train_curve, train_seconds,
                 steps_done, stop_reason="finalize-only from checkpoint")
        return

    best_val = min(v["val_loss"] for v in val_curve)
    best_step = max(v["step"] for v in val_curve
                    if v["val_loss"] <= best_val + 1e-12)
    print(f"=== long GPT run: chunk={args.chunk} steps, plateau: no "
          f">={args.plateau_eps} val improvement for "
          f"{args.plateau_window} steps, cap "
          f"{args.max_additional_steps} additional steps ===", flush=True)
    print(f"  starting at total step {START_TOTAL_STEPS + steps_done}, "
          f"best val so far {best_val:.4f} at step {best_step}", flush=True)

    stop_reason = None
    while steps_done < args.max_additional_steps:
        chunk_steps = min(args.chunk,
                          args.max_additional_steps - steps_done)
        t0 = time.time()
        for _ in range(chunk_steps):
            batch = random_batch(train_ids, CONFIG["batch_size"],
                                 CONFIG["block_size"], rng)
            loss = model.train_step(batch, opt, clip=CONFIG["clip"])
        dt = time.time() - t0
        train_seconds += dt
        steps_done += chunk_steps
        total = START_TOTAL_STEPS + steps_done
        train_curve.append({"step": total, "train_loss": loss})
        t0 = time.time()
        v = evaluate(model, val_ids, CONFIG["val_batches"],
                     CONFIG["block_size"], seed=CONFIG["seed"] + 1)
        val_curve.append({"step": total, "val_loss": v})
        if v < best_val - args.plateau_eps:
            best_val = v
            best_step = total
        print(f"  total step {total:4d} (+{steps_done:4d}): train {loss:.4f} "
              f"val {v:.4f} (best {best_val:.4f} @ {best_step})  "
              f"chunk {dt:.0f}s + val {time.time()-t0:.0f}s, "
              f"{train_seconds:.0f}s banked", flush=True)
        save_checkpoint(args.checkpoint, model, opt, rng, steps_done,
                        train_seconds, val_curve, train_curve)
        print(f"  checkpoint saved -> {args.checkpoint}", flush=True)
        if (steps_done >= args.plateau_window
                and total - best_step >= args.plateau_window):
            stop_reason = (f"plateau: no >={args.plateau_eps} val "
                           f"improvement for {args.plateau_window} steps "
                           f"(best {best_val:.4f} at step {best_step})")
            print(f"STOP: {stop_reason}", flush=True)
            break
    if stop_reason is None:
        stop_reason = (f"cap reached: {args.max_additional_steps} "
                       f"additional steps")
        print(f"STOP: {stop_reason}", flush=True)

    finalize(model, tok, val_curve, train_curve, train_seconds,
             steps_done, stop_reason)


if __name__ == "__main__":
    main()
