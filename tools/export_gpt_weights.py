"""
export_gpt_weights.py -- export a trained GPT model JSON to demo/gpt_weights.js.

Usage:
    python3 tools/export_gpt_weights.py data/gpt_model_300.json demo/gpt_weights.js

Replicates the exact format of the original demo/gpt_weights.js
(30-step weights), because demo/gpt.html depends on all of it:
  * header comments
  * const GPT_WEIGHTS = {<weights>, "num_parameters": N};
    (num_parameters is appended at export time; gpt.html reads it)
  * const GPT_CHARS = [...];  (sorted vocab from the corpus tokenizer)
  * if (typeof window !== 'undefined') { window.GPT_WEIGHTS = ...;
    window.GPT_CHARS = ...; }

The chars list is derived from data/tiny_shakespeare.txt via
CharTokenizer (sorted distinct chars) and must match the old file's
GPT_CHARS exactly -- the script asserts that when a reference file is
given as the third argument.

Does NOT back up the destination -- the caller must back it up first.

Optional env GPT_EXPORT_HEADER: extra header comment lines (one per
line, without the leading "// ") inserted after the first line, for
exports whose training run differs from the default results file
(e.g. the long-run weights). When set, the default "see
benchmarks/gpt_results.json" line is replaced by these lines.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gpt import CharTokenizer, load_corpus  # noqa: E402


def count_params(x):
    if isinstance(x, list):
        return sum(count_params(v) for v in x)
    if isinstance(x, dict):
        return sum(count_params(v) for v in x.values())
    return 1


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ref = sys.argv[3] if len(sys.argv) > 3 else None
    with open(src) as f:
        weights = json.load(f)
    cfg = weights["config"]
    # parameter count excludes the config dict (it holds 7 plain ints)
    n_params = sum(count_params(v) for k, v in weights.items()
                   if k != "config")

    text = load_corpus(os.path.join(REPO_ROOT, "data",
                                    "tiny_shakespeare.txt"))
    chars = CharTokenizer.from_text(text).chars
    assert len(chars) == cfg["vocab_size"], (
        f"vocab mismatch: {len(chars)} chars vs {cfg['vocab_size']}")

    if ref:
        ref_src = open(ref).read()
        ref_chars = json.loads(
            ref_src[ref_src.index("const GPT_CHARS = ")
                    + len("const GPT_CHARS = "):].split(";\n")[0])
        assert ref_chars == chars, "GPT_CHARS differs from reference file"

    weights_out = dict(weights)
    weights_out["num_parameters"] = n_params

    extra_header = os.environ.get("GPT_EXPORT_HEADER", "").strip()
    if extra_header:
        header = (
            f"// {os.path.basename(dst)} -- trained Tiny Shakespeare "
            "GPT weights.\n"
            + "".join(f"// {line}\n"
                      for line in extra_header.splitlines())
            + f"// {n_params} parameters, vocab {cfg['vocab_size']}.\n"
        )
    else:
        header = (
            "// gpt_weights.js -- trained Tiny Shakespeare GPT weights.\n"
            f"// Exported from {src} (see benchmarks/gpt_results.json "
            "for the training run).\n"
            f"// {n_params} parameters, vocab {cfg['vocab_size']}.\n"
        )
    body = (
        "const GPT_WEIGHTS = " + json.dumps(weights_out) + ";\n"
        + "const GPT_CHARS = " + json.dumps(chars) + ";\n"
        + "if (typeof window !== 'undefined') {\n"
        + "  window.GPT_WEIGHTS = GPT_WEIGHTS;\n"
        + "  window.GPT_CHARS = GPT_CHARS;\n"
        + "}\n"
    )
    with open(dst, "w") as f:
        f.write(header + body)
    print(f"exported {src} -> {dst} ({n_params} params, "
          f"vocab {cfg['vocab_size']})")


if __name__ == "__main__":
    main()
