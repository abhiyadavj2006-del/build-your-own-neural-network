"""gpt_big_eval_lib_2026_12_21.py -- big-sample real-word eval helpers.

METHOD (identical definition to every earlier GPT run, only the sample
is bigger):
- Prompts: the original 4 (run_gpt_long.PROMPTS).
- Generation: temperature 0.8, top_k 40, context 32, 80 new chars --
  exactly gen_samples() in run_gpt_longrun.py / run_gpt_adamcarry_pilot.py.
- Seeds: 16 per prompt. Seed 1234 (the original single seed) is first,
  then 31000..31014. The SAME (prompt, seed) list is used for every
  model, so models are compared on identical sampling conditions.
  4 prompts x 16 seeds x 80 chars = 5,120 generated chars per model,
  expected ~1,200 scored word tokens (original eval: ~72-87).
- Real-word: real_word_fraction() / build_word_set() imported unchanged
  from run_gpt_adamcarry_pilot.py -- fraction of alphabetic tokens
  (regex [A-Za-z]+, lowercased) present in the set of words occurring
  >=5 times in data/tiny_shakespeare_full.txt (3,225 words).
  PRIMARY score follows the original exactly: scored over the full
  sample text INCLUDING the prompt (that is what gen_samples +
  real_word_fraction did). A generated-only score (prompt stripped)
  is also reported as a sensitivity check.
- Val: gpt.evaluate() unchanged, fixed excerpt val split from
  build_texts(), 8 batches, block 64, seed 43 (the historical number),
  plus a 32-batch version (seed 43; first 8 batches identical) as a
  lower-noise secondary.

SPEED: generation uses a mathematically equivalent fast forward
(sum(map(mul,...)) matvecs; last-position-only through the final block,
which is exact under causal attention because generate() only reads
the last logits row). It is NOT trusted blindly: verify_fast() checks
logits against GPT.forward and full 80-char generated text against
GPT.generate for each model before any big-eval number is produced.
Stdlib only. No existing checkpoint is written by this module.
"""
import math
import os
import random
import sys
import time
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

from gpt import GPT, evaluate, load_corpus  # noqa: E402
from neuralnet import softmax  # noqa: E402
import run_gpt_long as _long  # noqa: E402
from run_gpt_adamcarry_pilot import (  # noqa: E402
    build_texts, build_word_set, real_word_fraction)

PROMPTS = _long.PROMPTS
SEEDS = [1234] + [31000 + i for i in range(15)]
N_NEW = 80
TEMPERATURE = 0.8
TOP_K = 40
CONTEXT = 32
FULL_CORPUS = os.path.join(REPO_ROOT, "data", "tiny_shakespeare_full.txt")


# ---------------------------------------------------------------------------
# Fast (equivalent) forward: last-position logits only
# ---------------------------------------------------------------------------

def _matvec(M, x):
    return [sum(map(mul, row, x)) for row in M]


def _ln(x, gamma, beta, eps=1e-5):
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + eps)
    return [gamma[j] * (x[j] - mean) * inv + beta[j] for j in range(n)]


def _attn_full(blk, x_pe):
    a = blk.attn
    T = len(x_pe)
    dk = a.dk
    scale = 1.0 / math.sqrt(dk)
    Q = [_matvec(a.Wq, row) for row in x_pe]
    K = [_matvec(a.Wk, row) for row in x_pe]
    V = [_matvec(a.Wv, row) for row in x_pe]
    O = [[0.0] * a.d_model for _ in range(T)]
    for hd in range(a.num_heads):
        lo, hi = hd * dk, (hd + 1) * dk
        for i in range(T):
            qi = Q[i][lo:hi]
            scores = [sum(map(mul, qi, K[j][lo:hi])) * scale
                      if j <= i else -1e9 for j in range(T)]
            w = softmax(scores)
            oi = O[i]
            for j in range(i + 1):
                wj = w[j]
                if wj == 0.0:
                    continue
                vj = V[j]
                for k in range(lo, hi):
                    oi[k] += wj * vj[k]
    return [_matvec(a.Wo, row) for row in O]


def _ffn(blk, x):
    h = [v if v > 0.0 else 0.0
         for v in (s + b for s, b in zip(_matvec(blk.W1, x), blk.b1))]
    return [s + b for s, b in zip(_matvec(blk.W2, h), blk.b2)]


def _block_full(blk, x):
    T = len(x)
    x_pe = [[v + p for v, p in zip(x[t], blk.pe[t])] for t in range(T)]
    attn = _attn_full(blk, x_pe)
    n1 = [_ln([a + b for a, b in zip(x_pe[t], attn[t])],
              blk.ln1.gamma, blk.ln1.beta) for t in range(T)]
    return [_ln([a + b for a, b in zip(n1[t], _ffn(blk, n1[t]))],
                blk.ln2.gamma, blk.ln2.beta) for t in range(T)]


def _block_last(blk, x):
    """Last position's block output; exact under causal attention."""
    a = blk.attn
    T = len(x)
    dk = a.dk
    scale = 1.0 / math.sqrt(dk)
    x_pe = [[v + p for v, p in zip(x[t], blk.pe[t])] for t in range(T)]
    q = _matvec(a.Wq, x_pe[-1])
    K = [_matvec(a.Wk, row) for row in x_pe]
    V = [_matvec(a.Wv, row) for row in x_pe]
    o = [0.0] * a.d_model
    for hd in range(a.num_heads):
        lo, hi = hd * dk, (hd + 1) * dk
        qh = q[lo:hi]
        scores = [sum(map(mul, qh, K[j][lo:hi])) * scale
                  for j in range(T)]
        w = softmax(scores)
        for j in range(T):
            wj = w[j]
            vj = V[j]
            for k in range(lo, hi):
                o[k] += wj * vj[k]
    attn_last = _matvec(a.Wo, o)
    n1 = _ln([u + v for u, v in zip(x_pe[-1], attn_last)],
             blk.ln1.gamma, blk.ln1.beta)
    return _ln([u + v for u, v in zip(n1, _ffn(blk, n1))],
               blk.ln2.gamma, blk.ln2.beta)


def last_logits_fast(model, ids):
    x = [list(model.tok_emb[t]) for t in ids]
    for blk in model.blocks[:-1]:
        x = _block_full(blk, x)
    last = _block_last(model.blocks[-1], x)
    h = _ln(last, model.ln_f.gamma, model.ln_f.beta)
    return [b + s for b, s in zip(model.b_head, _matvec(model.W_head, h))]


def generate_fast(model, prompt_ids, n_new=N_NEW, temperature=TEMPERATURE,
                  top_k=TOP_K, seed=1234, context=CONTEXT):
    """Replica of GPT.generate sampling, using last_logits_fast."""
    rng = random.Random(seed)
    ids = list(prompt_ids)
    for _ in range(n_new):
        ctx = ids[-context:]
        logits = last_logits_fast(model, ctx)
        scaled = [v / temperature for v in logits]
        if top_k is not None and top_k < model.vocab_size:
            keep = sorted(range(model.vocab_size),
                          key=lambda c: scaled[c], reverse=True)[:top_k]
            keep_set = set(keep)
            scaled = [v if c in keep_set else -1e9
                      for c, v in enumerate(scaled)]
        probs = softmax(scaled)
        r = rng.random()
        cum = 0.0
        nxt = model.vocab_size - 1
        for c, p in enumerate(probs):
            cum += p
            if r < cum:
                nxt = c
                break
        ids.append(nxt)
    return ids


def verify_fast(model, tok):
    """Check fast forward vs the shipped GPT.forward / GPT.generate."""
    model.training = False
    max_diff = 0.0
    for prompt in PROMPTS:
        ids = tok.encode(prompt)
        ref = model.forward(ids)[-1]
        fast = last_logits_fast(model, ids)
        max_diff = max(max_diff,
                       max(abs(a - b) for a, b in zip(ref, fast)))
    # one full 80-char generation, original vs fast, must match exactly
    prompt = PROMPTS[0]
    ref_ids = model.generate(tok.encode(prompt), N_NEW,
                             temperature=TEMPERATURE, top_k=TOP_K,
                             seed=1234, context=CONTEXT)
    fast_ids = generate_fast(model, tok.encode(prompt), seed=1234)
    return {
        "max_abs_logit_diff_vs_GPT_forward": max_diff,
        "generate_text_identical_prompt0_seed1234": ref_ids == fast_ids,
        "verified_text_prompt0_seed1234": tok.decode(ref_ids),
    }


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def wilson_ci(ok, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = ok / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [centre - half, centre + half]


def score_block(ok, n):
    p = ok / n if n else 0.0
    se = math.sqrt(p * (1 - p) / n) if n else None
    return {"ok": ok, "n": n, "fraction": p, "percent": 100.0 * p,
            "binomial_se_pp": 100.0 * se if se is not None else None,
            "wilson95": wilson_ci(ok, n)}


def diff_stats(a, b):
    """Difference a-b for two score_blocks (unpaired two-proportion z)."""
    pa, pb = a["fraction"], b["fraction"]
    se = math.sqrt(pa * (1 - pa) / a["n"] + pb * (1 - pb) / b["n"])
    d = pa - pb
    z = d / se if se else None
    # two-sided p from normal approx
    pval = math.erfc(abs(z) / math.sqrt(2)) if z is not None else None
    return {"diff_pp": 100.0 * d, "se_pp": 100.0 * se, "z": z,
            "p_two_sided_normal_approx": pval,
            "ci95_pp": [100.0 * (d - 1.959964 * se),
                        100.0 * (d + 1.959964 * se)]}


# ---------------------------------------------------------------------------
# Big eval of one model
# ---------------------------------------------------------------------------

_WORKER = {}


def _worker_init(weights, chars, word_set):
    m = GPT(**weights["config"])
    m.set_weights(weights)
    m.training = False
    _WORKER["model"] = m
    _WORKER["chars"] = chars
    _WORKER["word_set"] = word_set


def _worker_sample(task):
    prompt, seed = task
    chars = _WORKER["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    ids = generate_fast(_WORKER["model"],
                        [stoi[c] for c in prompt], seed=seed)
    text = "".join(chars[i] for i in ids)
    return _score_sample(prompt, seed, text, _WORKER["word_set"])


def _score_sample(prompt, seed, text, word_set):
    gen_only = text[len(prompt):]
    _, ok_all, n_all = real_word_fraction(text, word_set)
    _, ok_gen, n_gen = real_word_fraction(gen_only, word_set)
    return {
        "prompt": prompt, "seed": seed, "text": text,
        "real_word_ok_incl_prompt": ok_all,
        "real_word_n_incl_prompt": n_all,
        "real_word_ok_generated_only": ok_gen,
        "real_word_n_generated_only": n_gen,
    }


def big_eval(model, tok, word_set, val_ids, label, weights_file,
             do_val=True, progress=True, workers=1):
    """workers>1 parallelises the 64 independent samples across
    processes. Each sample is deterministic in (prompt, seed), results
    are collected in the original order, so numbers are identical to
    workers=1 -- only wall time changes."""
    t_start = time.time()
    ver = verify_fast(model, tok)
    if progress:
        print(f"[{label}] fast-forward verify: max logit diff "
              f"{ver['max_abs_logit_diff_vs_GPT_forward']:.3e}, "
              f"generate identical: "
              f"{ver['generate_text_identical_prompt0_seed1234']}",
              flush=True)
    assert ver["max_abs_logit_diff_vs_GPT_forward"] < 1e-9, ver
    assert ver["generate_text_identical_prompt0_seed1234"], ver

    val = {}
    if do_val:
        for batches in (8, 32):
            t0 = time.time()
            v = evaluate(model, val_ids, batches, 64, seed=43)
            val[f"val_loss_{batches}batches_seed43"] = v
            if progress:
                print(f"[{label}] val {batches} batches seed43: {v:.6f} "
                      f"({time.time()-t0:.1f}s)", flush=True)

    tasks = [(prompt, seed) for prompt in PROMPTS for seed in SEEDS]
    t0 = time.time()
    if workers and workers > 1:
        import multiprocessing as mp
        with mp.Pool(processes=workers, initializer=_worker_init,
                     initargs=(model.get_weights(), tok.chars,
                               word_set)) as pool:
            samples = []
            # Per-result timeout (_it.next(t); builtin next(it,t) timeout NAHI hai) (600s), upar wale scripts jaisa.
            _it = pool.imap(_worker_sample, tasks, chunksize=1)  # chunksize>1: imap=generator, _it.next(t) tootega
            for i in range(1, len(tasks) + 1):
                try:
                    s = _it.next(600)
                except mp.TimeoutError:
                    raise SystemExit("worker se 600s me agla result nahi aaya -- run roka gaya (pool timeout, 21 Dec 2026); purani output file par bharosa mat karo, dobara chalao")
                samples.append(s)
                if progress and i % 16 == 0:
                    print(f"[{label}] generated {i}/{len(tasks)} samples "
                          f"({time.time()-t0:.0f}s, workers={workers})",
                          flush=True)
    else:
        samples = []
        for prompt, seed in tasks:
            ids = generate_fast(model, tok.encode(prompt), seed=seed)
            samples.append(_score_sample(prompt, seed, tok.decode(ids),
                                         word_set))
            if progress and len(samples) % 16 == 0:
                print(f"[{label}] generated {len(samples)}/{len(tasks)} "
                      f"samples ({time.time()-t0:.0f}s)", flush=True)
    assert [(s["prompt"], s["seed"]) for s in samples] == tasks
    gen_seconds = time.time() - t0

    ok_all = sum(s["real_word_ok_incl_prompt"] for s in samples)
    n_all = sum(s["real_word_n_incl_prompt"] for s in samples)
    ok_gen = sum(s["real_word_ok_generated_only"] for s in samples)
    n_gen = sum(s["real_word_n_generated_only"] for s in samples)
    # per-sample (cluster) spread of the primary fraction
    fracs = [s["real_word_ok_incl_prompt"] / s["real_word_n_incl_prompt"]
             for s in samples if s["real_word_n_incl_prompt"]]
    mean_f = sum(fracs) / len(fracs)
    var_f = sum((f - mean_f) ** 2 for f in fracs) / (len(fracs) - 1)
    cluster_se = math.sqrt(var_f / len(fracs))

    # original-size subset: seed 1234 only, 4 prompts (historical method)
    sub = [s for s in samples if s["seed"] == 1234]
    sub_ok = sum(s["real_word_ok_incl_prompt"] for s in sub)
    sub_n = sum(s["real_word_n_incl_prompt"] for s in sub)

    result = {
        "label": label,
        "weights_file": weights_file,
        "parameters": model.num_parameters(),
        "fast_forward_verification": ver,
        "val": val,
        "real_word_primary_incl_prompt": score_block(ok_all, n_all),
        "real_word_generated_only": score_block(ok_gen, n_gen),
        "real_word_original_subset_seed1234_only": score_block(sub_ok, sub_n),
        "per_sample_fraction_mean": mean_f,
        "per_sample_cluster_se_pp": 100.0 * cluster_se,
        "n_samples": len(samples),
        "generated_chars": len(samples) * N_NEW,
        "generation_seconds": round(gen_seconds, 1),
        "eval_wall_seconds": round(time.time() - t_start, 1),
        "samples": samples,
    }
    if progress:
        r = result["real_word_primary_incl_prompt"]
        print(f"[{label}] REAL-WORD primary {r['percent']:.2f}% "
              f"({r['ok']}/{r['n']}), generated-only "
              f"{result['real_word_generated_only']['percent']:.2f}% "
              f"({ok_gen}/{n_gen}), seed1234 subset "
              f"{result['real_word_original_subset_seed1234_only']['percent']:.2f}% "
              f"({sub_ok}/{sub_n}); gen {gen_seconds:.0f}s", flush=True)
    return result


def load_eval_context():
    train_ids, val_ids, tok, info = build_texts()
    word_set = build_word_set(load_corpus(FULL_CORPUS))
    return train_ids, val_ids, tok, info, word_set


METHOD = {
    "prompts": PROMPTS,
    "seeds_per_prompt": SEEDS,
    "n_new_chars_per_sample": N_NEW,
    "temperature": TEMPERATURE,
    "top_k": TOP_K,
    "context": CONTEXT,
    "samples_per_model": len(PROMPTS) * len(SEEDS),
    "real_word_definition": "fraction of alphabetic tokens "
                            "(regex [A-Za-z]+, lowercased) present in "
                            "the set of words occurring >=5 times in "
                            "data/tiny_shakespeare_full.txt; primary "
                            "score includes the prompt text, exactly "
                            "as the historical gen_samples + "
                            "real_word_fraction method did",
    "word_set_size": None,  # filled by caller
    "val_definition": "gpt.evaluate() on the fixed excerpt val split "
                      "(last 10% of data/tiny_shakespeare.txt, removed "
                      "from training text), block 64, seed 43; 8 "
                      "batches = historical number, 32 batches = "
                      "lower-noise secondary (first 8 identical)",
    "fast_forward_note": "generation used a mathematically equivalent "
                         "fast forward (last-position-only through the "
                         "final block); verified per model against "
                         "GPT.forward logits (<1e-9) and GPT.generate "
                         "80-char text (identical) before scoring",
    "ci_note": "binomial/Wilson CIs treat word tokens as independent; "
               "tokens inside one sample are correlated, so true "
               "uncertainty is somewhat larger -- per-sample cluster "
               "SE is reported alongside",
}


if __name__ == "__main__":
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__.strip())
    elif sys.argv[1:]:
        print("Usage: python benchmarks/gpt_big_eval_lib_2026_12_21.py "
              "[--help]  (library module; takes no other arguments)",
              file=sys.stderr)
        sys.exit(2)
