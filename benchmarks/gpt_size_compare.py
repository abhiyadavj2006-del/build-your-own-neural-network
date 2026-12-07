"""gpt_size_compare.py -- small fresh-vs-fresh size comparison for Track 2.

Trains ONE architecture fresh (seed 42) for a fixed number of steps and
records the val-loss curve + generated samples. Run twice (small vs big)
with the same steps/seed/batch/lr and compare val loss at equal steps.

    python3 benchmarks/gpt_size_compare.py --which small   # 2 layers, 64-dim
    python3 benchmarks/gpt_size_compare.py --which big     # 3 layers, 64-dim
    python3 benchmarks/gpt_size_compare.py --which both    # small, then big
    python3 benchmarks/gpt_size_compare.py --which both --steps 500 --cosine
        # 500 steps each with cosine LR decay 0.004 -> 0.0001; writes
        # _cos checkpoint/weights/results files, old files untouched

Outputs (NEW files only; never touches gpt_model*.json / gpt_results*.json):
    data/gpt_compare_small.json / data/gpt_compare_big.json   (weights)
    benchmarks/gpt_size_compare_small.json / _big.json         (results)

Val loss uses MORE batches (16, seed 43) than the 300-step run's 8, so
the comparison is less noisy; the numbers are therefore NOT directly
comparable to the published 2.4438 -- compare small-vs-big only.

Restart-proof: after every val evaluation (every 50 steps) a full
checkpoint (weights + Adam moments + batch rng + curves) is written
to data/gpt_compare_{small,big}_checkpoint.json; relaunching the same
command resumes from the last checkpoint instead of starting over.
"""
import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gpt import Adam, CharTokenizer, GPT, evaluate, load_corpus, random_batch  # noqa: E402
from gpt import _zeros_like  # noqa: E402

CONFIGS = {
    "small": {"n_layer": 2, "n_embd": 64, "n_head": 4, "block_size": 64,
              "d_ff": 256},
    "big": {"n_layer": 3, "n_embd": 64, "n_head": 4, "block_size": 64,
            "d_ff": 256},
}

PROMPTS = [
    "First Citizen:\n",
    "ROMEO:\n",
    "To be, or not to be",
    "HAMLET:\n",
]

LR0 = 0.004
LR_MIN = 0.0001


def cosine_lr(step, total, lr0=LR0, lr_min=LR_MIN):
    """Cosine LR decay: lr0 at step 0, lr_min at step == total.

    Same schedule family as the LR-decay continuation (run_gpt_lrdecay.py):
    it lets Adam settle into the basin instead of bouncing around it at a
    constant rate. Pure function of (step, total), so a resume reproduces
    the schedule exactly.
    """
    if total <= 0:
        return lr0
    s = min(max(step, 0), total)
    return lr_min + 0.5 * (lr0 - lr_min) * (1.0 + math.cos(math.pi * s / total))


def _adam_snapshot(opt, pairs):
    layers = []
    for param, _grad in pairs:
        state = opt._state.get(id(param))
        if state is None:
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


def _save_checkpoint(path, which, cfg, model, opt, rng, steps_done,
                     train_seconds, val_curve, train_curve):
    rng_state = rng.getstate()
    data = {
        "format": "gpt-compare-checkpoint-v1",
        "which": which,
        "config": dict(cfg),
        "steps_done": steps_done,
        "train_seconds": train_seconds,
        "val_curve": val_curve,
        "train_curve": train_curve,
        "weights": model.get_weights(),
        "adam": _adam_snapshot(opt, model.parameters()),
        "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _load_checkpoint(path, tok):
    with open(path) as f:
        data = json.load(f)
    assert data.get("format") == "gpt-compare-checkpoint-v1"
    model = GPT(**data["weights"]["config"])
    model.set_weights(data["weights"])
    opt = Adam(lr=0.004)
    _adam_restore(opt, model.parameters(), data["adam"])
    rng_state = data["rng_state"]
    rng = random.Random()
    rng.setstate((rng_state[0], tuple(rng_state[1]), rng_state[2]))
    return (model, opt, rng, data["steps_done"], data["train_seconds"],
            data["val_curve"], data["train_curve"], data["config"])


def run_one(which, steps, val_batches, log_every, cosine=False):
    cfg = CONFIGS[which]
    tag = "_cos" if cosine else ""
    schedule = ("cosine %.4g->%.4g over %d steps" % (LR0, LR_MIN, steps)
                if cosine else "constant 0.004")
    print(f"=== size comparison: {which} {cfg} steps={steps} "
          f"lr={schedule} ===", flush=True)
    text = load_corpus(os.path.join(REPO_ROOT, "data", "tiny_shakespeare.txt"))
    tok = CharTokenizer.from_text(text)
    data = tok.encode(text)
    split = int(0.9 * len(data))
    train_ids, val_ids = data[:split], data[split:]

    ckpt_path = os.path.join(REPO_ROOT, "data",
                             f"gpt_compare{tag}_{which}_checkpoint.json")
    if os.path.exists(ckpt_path):
        (model, opt, rng, steps_done, train_seconds, val_curve,
         train_curve, saved_cfg) = _load_checkpoint(ckpt_path, tok)
        assert saved_cfg == cfg, "checkpoint config mismatch"
        print(f"  RESUMED from {ckpt_path}: {steps_done}/{steps} steps "
              f"done, last val {val_curve[-1]['val_loss']:.4f}, "
              f"{train_seconds:.0f}s banked", flush=True)
    else:
        model = GPT(tok.vocab_size, seed=42, **cfg)
        print(f"parameters: {model.num_parameters()}", flush=True)
        opt = Adam(lr=0.004)
        rng = random.Random(42)
        steps_done = 0
        train_seconds = 0.0
        val_curve = []
        train_curve = []
        t0 = time.time()
        v0 = evaluate(model, val_ids, val_batches, cfg["block_size"],
                      seed=43)
        val_curve.append({"step": 0, "val_loss": v0})
        print(f"  step    0: val loss {v0:.4f} ({time.time()-t0:.0f}s)",
              flush=True)
        _save_checkpoint(ckpt_path, which, cfg, model, opt, rng,
                         steps_done, train_seconds, val_curve, train_curve)

    t_start = time.time()
    for step in range(steps_done + 1, steps + 1):
        batch = random_batch(train_ids, 4, cfg["block_size"], rng)
        lr = cosine_lr(step, steps) if cosine else None
        loss = model.train_step(batch, opt, clip=1.0, lr=lr)
        if step % log_every == 0:
            train_curve.append({"step": step, "train_loss": loss,
                                "lr": lr if lr is not None else LR0})
            dt_train = time.time() - t_start
            train_seconds += dt_train
            t0 = time.time()
            v = evaluate(model, val_ids, val_batches, cfg["block_size"],
                         seed=43)
            val_curve.append({"step": step, "val_loss": v})
            t_start = time.time()
            print(f"  step {step:4d}: train {loss:.4f}  val {v:.4f}  "
                  f"({train_seconds:.0f}s)", flush=True)
            _save_checkpoint(ckpt_path, which, cfg, model, opt, rng,
                             step, train_seconds, val_curve, train_curve)
            print(f"  checkpoint saved -> {ckpt_path}", flush=True)
    train_seconds += time.time() - t_start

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

    weights_path = os.path.join(REPO_ROOT, "data", f"gpt_compare{tag}_{which}.json")
    model.save(weights_path)
    print(f"saved weights to {weights_path}", flush=True)

    results = {
        "experiment": f"gpt size comparison ({which})",
        "lr_schedule": schedule,
        "config": dict(cfg, steps=steps, batch_size=4, lr=LR0, clip=1.0,
                       seed=42, val_batches=val_batches),
        "parameters": model.num_parameters(),
        "val_curve": val_curve,
        "train_curve": train_curve,
        "val_loss_initial": val_curve[0]["val_loss"],
        "val_loss_final": val_curve[-1]["val_loss"],
        "train_wall_seconds": round(train_seconds, 1),
        "samples": samples,
        "weights_file": f"data/gpt_compare{tag}_{which}.json",
    }
    results_path = os.path.join(HERE, f"gpt_size_compare{tag}_{which}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved results to {results_path}", flush=True)
    print(f"RESULT {which}: val {val_curve[0]['val_loss']:.4f} -> "
          f"{val_curve[-1]['val_loss']:.4f} in {train_seconds:.0f}s",
          flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["small", "big", "both"],
                    default="both")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--cosine", action="store_true",
                    help="cosine LR decay 0.004 -> 0.0001 over --steps; "
                         "writes _cos checkpoint/weights/results files "
                         "so the constant-LR comparison is untouched")
    args = ap.parse_args()
    whiches = ["small", "big"] if args.which == "both" else [args.which]
    outs = {}
    for which in whiches:
        outs[which] = run_one(which, args.steps, args.val_batches,
                              args.log_every, cosine=args.cosine)
    if len(outs) == 2:
        s, b = outs["small"]["val_loss_final"], outs["big"]["val_loss_final"]
        print(f"COMPARISON at {args.steps} steps: small val {s:.4f} vs "
              f"big val {b:.4f} (big - small = {b - s:+.4f})", flush=True)
        combined = {"small": outs["small"], "big": outs["big"],
                    "val_diff_big_minus_small": b - s}
        name = ("gpt_size_compare_cos.json" if args.cosine
                else "gpt_size_compare.json")
        with open(os.path.join(HERE, name), "w") as f:
            json.dump(combined, f, indent=2)


if __name__ == "__main__":
    main()
