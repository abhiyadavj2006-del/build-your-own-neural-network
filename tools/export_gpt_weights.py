#!/usr/bin/env python3
"""
export_gpt_weights.py -- export a trained GPT model JSON to demo/gpt_weights.js.

Usage:
    python3 tools/export_gpt_weights.py data/gpt_model_300.json \
        demo/gpt_weights.js --overwrite-shipped
    python3 tools/export_gpt_weights.py <src.json> <dst.js> [reference.js]
        [--overwrite-shipped]

This exporter is generic and makes all four shipped demo/gpt*_weights.js
files. The known correct src -> dst pairings (from the shipped files'
headers; matched by basename, so src may live in any folder) are:
  * data/gpt_model_300.json          -> demo/gpt_weights.js
  * data/gpt_model_long.json         -> demo/gpt_long_weights.js
  * data/gpt_model_lrdecay.json      -> demo/gpt_lrdecay_weights.js
  * data/gpt_model_longrun_best.json -> demo/gpt_longrun_weights.js
      (custom header via GPT_EXPORT_HEADER, see below)

Overwrite guard (baaki exporters ke --overwrite-shipped pattern
jaisa): agar dst ka basename un chaar shipped naamon me se hai aur
dst file pehle se maujood hai, to sahi jodi par bhi bina
--overwrite-shipped flag ke script WARNING ke saath exit 2 karti
hai, kuch padhne/likhne se pehle -- shipped demo file chup-chaap
overwrite nahi hogi. Mismatch par bhi wahi, lekin sirf jab dst
asal shipped jagah par ho (repo ke demo/ folder me) ya dst file
pehle se maujood ho: wahan src uski maloom jodi na ho to bina flag
ke exit 2. Flag sirf tab do jab overwrite sach me chahiye ho.
Shipped-naam wala dst jo demo/ se bahar kisi naye scratch folder
me hai aur abhi maujood NAHI hai (maslan test ka temp export) aur
gair-shipped naam wala dst (maslan /tmp/out.js) bina flag ke
chalega -- scratch export shipped file ko chhoo hi nahi raha.

Replicates the exact format of the shipped demo/gpt_weights.js
(300-step weights, exported from data/gpt_model_300.json; the format
itself dates from the original 30-step export), because demo/gpt.html
depends on all of it:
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

Weights are rounded to 5 decimal places in the JS export (pilot
21 Dec 2026: ~56% smaller file, val/real-word lagbhag wahi);
the source JSON keeps full precision, so the export is NOT
bit-exact vs the source (max per-weight error 5e-6).

Does NOT back up the destination -- the caller must back it up first.

Default header (no env): the first line names dst's basename and the
"Exported from <src> (see ... for the training run)" pointer follows
the shipped pairing -- gpt_weights.js -> benchmarks/gpt_results.json,
gpt_long_weights.js -> benchmarks/gpt_results_long.json,
gpt_lrdecay_weights.js -> benchmarks/gpt_results_lrdecay.json,
gpt_longrun_weights.js -> benchmarks/gpt_longrun_results.json (any
other dst name keeps the gpt_results.json pointer). So re-exporting a
known correct pairing reproduces the shipped name/pointer lines.

Optional env GPT_EXPORT_HEADER: extra header comment lines (one per
line, without the leading "// ") inserted after the first line, for
exports whose header needs more than the default two lines (e.g. the
long-run weights, whose shipped header carries extra caveat lines the
default header does NOT reproduce -- GPT_EXPORT_HEADER is required to
match that shipped header). When set, the default "Exported from ..."
line is replaced by these lines.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from gpt import CharTokenizer, load_corpus  # noqa: E402

# Known correct pairings for the shipped demo files, by basename:
# dst basename -> the src basename that shipped file was exported from
# (verified from each shipped file's header). See module docstring.
SHIPPED_PAIRS = {
    "gpt_weights.js": "gpt_model_300.json",
    "gpt_long_weights.js": "gpt_model_long.json",
    "gpt_lrdecay_weights.js": "gpt_model_lrdecay.json",
    "gpt_longrun_weights.js": "gpt_model_longrun_best.json",
}


# Demo weights 5 decimal par round hote hain (pilot 21 Dec 2026,
# benchmarks/improvement_model_levers_2026-12-21.md): file ~56%
# chhoti (2,300,071 -> 1,013,132 B longrun par), val loss
# 1.636052 -> 1.636053, real-word 89.77% -> 89.70% -- bar MET.
# Source data/*.json full precision par hi rehta hai; rounding
# sirf demo JS export par hai. Max per-weight error 5e-6.
ROUND_DP = 5


def round_floats(o, dp=ROUND_DP):
    if isinstance(o, float):
        return round(o, dp)
    if isinstance(o, list):
        return [round_floats(v, dp) for v in o]
    if isinstance(o, dict):
        return {k: round_floats(v, dp) for k, v in o.items()}
    return o


def count_params(x):
    if isinstance(x, list):
        return sum(count_params(v) for v in x)
    if isinstance(x, dict):
        return sum(count_params(v) for v in x.values())
    return 1


def main():
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__.strip())
        return
    args = sys.argv[1:]
    overwrite_shipped = "--overwrite-shipped" in args
    args = [a for a in args if a != "--overwrite-shipped"]
    if len(args) not in (2, 3) or any(a.startswith("-") for a in args):
        print("usage: python3 tools/export_gpt_weights.py "
              "<src.json> <dst.js> [reference.js] "
              "[--overwrite-shipped]", file=sys.stderr)
        raise SystemExit(2)
    src, dst = args[0], args[1]
    ref = args[2] if len(args) > 2 else None
    # Mismatch guard (see module docstring): a shipped dst name with a
    # src basename that is not its known pairing stops here, before
    # anything is read or written, unless --overwrite-shipped is given.
    # Sirf tab jab dst asal shipped jagah (repo demo/) par ho ya dst
    # file pehle se maujood ho -- demo/ se bahar scratch folder me
    # naya shipped-naam dst shipped file ko chhoota hi nahi, wo
    # bina flag chalega (test_exporter_writes_expected_format yahi
    # temp-folder export karta hai).
    expected_src = SHIPPED_PAIRS.get(os.path.basename(dst))
    dst_abs = os.path.abspath(dst)
    in_demo = os.path.dirname(dst_abs) == os.path.join(REPO_ROOT, "demo")
    if (expected_src is not None
            and os.path.basename(src) != expected_src
            and (in_demo or os.path.exists(dst))
            and not overwrite_shipped):
        print(
            f"WARNING: dst {dst} ek SHIPPED demo file ka naam hai, "
            f"lekin src {src} uski maloom sahi jodi nahi hai.\n"
            f"Shipped {os.path.basename(dst)} asal me "
            f"{expected_src} se export hua tha (uske header me wahi "
            f"likha hai); {os.path.basename(src)} se export karne par "
            "wo shipped file galat weights se overwrite ho jayegi.\n"
            "Sahi jodiyan: "
            + ", ".join(f"{s} -> {d}"
                        for d, s in SHIPPED_PAIRS.items())
            + ".\n"
            "Agar sach me ye overwrite karna hai to saaf taur par "
            "--overwrite-shipped flag ke saath chalao.\n"
            "Bina flag: kuch nahi padha/likha gaya.",
            file=sys.stderr)
        raise SystemExit(2)
    # Maujooda shipped dst guard: sahi jodi par bhi bina flag ke
    # shipped file overwrite nahi hogi (baaki exporters wala
    # --overwrite-shipped pattern). Shipped-naam wala naya dst aur
    # gair-shipped dst bina flag ke chalega (module docstring dekho).
    if (expected_src is not None and os.path.exists(dst)
            and not overwrite_shipped):
        print(
            f"WARNING: dst {dst} pehle se maujood SHIPPED demo "
            "file hai; chalane se wo overwrite ho jayegi.\n"
            "Agar sach me overwrite karna hai to saaf taur par "
            "--overwrite-shipped flag ke saath chalao, ya naya/"
            "gair-shipped dst path do.\n"
            "Bina flag: kuch nahi padha/likha gaya.",
            file=sys.stderr)
        raise SystemExit(2)
    with open(src, encoding="utf-8") as f:
        weights = json.load(f)
    cfg = weights["config"]
    # parameter count excludes the config dict (plain scalars only)
    n_params = sum(count_params(v) for k, v in weights.items()
                   if k != "config")

    text = load_corpus(os.path.join(REPO_ROOT, "data",
                                    "tiny_shakespeare.txt"))
    chars = CharTokenizer.from_text(text).chars
    assert len(chars) == cfg["vocab_size"], (
        f"vocab mismatch: {len(chars)} chars vs {cfg['vocab_size']}")

    if ref:
        ref_src = open(ref, encoding="utf-8").read()
        ref_chars = json.loads(
            ref_src[ref_src.index("const GPT_CHARS = ")
                    + len("const GPT_CHARS = "):].split(";\n")[0])
        assert ref_chars == chars, "GPT_CHARS differs from reference file"

    weights_out = round_floats(dict(weights))
    weights_out["num_parameters"] = n_params

    extra_header = os.environ.get("GPT_EXPORT_HEADER", "").strip()
    if extra_header:
        header = (
            f"// {os.path.basename(dst)} -- trained Tiny Shakespeare "
            "GPT weights.\n"
            + "".join(f"// {line}\n"
                      for line in extra_header.splitlines())
            + "// Weights rounded to 5 decimal places at export "
            "(source JSON keeps full precision).\n"
            + f"// {n_params} parameters, vocab {cfg['vocab_size']}.\n"
        )
    else:
        # Header text only: name dst itself and point at the results
        # file of its shipped pairing (see module docstring), so a
        # re-export of gpt_long/gpt_lrdecay does not fall back to the
        # gpt_weights.js / gpt_results.json lines.
        results_pointer = {
            "gpt_weights.js": "benchmarks/gpt_results.json",
            "gpt_long_weights.js": "benchmarks/gpt_results_long.json",
            "gpt_lrdecay_weights.js":
                "benchmarks/gpt_results_lrdecay.json",
            "gpt_longrun_weights.js":
                "benchmarks/gpt_longrun_results.json",
        }.get(os.path.basename(dst), "benchmarks/gpt_results.json")
        header = (
            f"// {os.path.basename(dst)} -- trained Tiny Shakespeare "
            "GPT weights.\n"
            f"// Exported from {src} (see {results_pointer} "
            "for the training run).\n"
            "// Weights rounded to 5 decimal places at export "
            "(source JSON keeps full precision).\n"
            + f"// {n_params} parameters, vocab {cfg['vocab_size']}.\n"
        )
    body = (
        "const GPT_WEIGHTS = " + json.dumps(weights_out) + ";\n"
        + "const GPT_CHARS = " + json.dumps(chars) + ";\n"
        + "if (typeof window !== 'undefined') {\n"
        + "  window.GPT_WEIGHTS = GPT_WEIGHTS;\n"
        + "  window.GPT_CHARS = GPT_CHARS;\n"
        + "}\n"
    )
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(header + body)
    print(f"exported {src} -> {dst} ({n_params} params, "
          f"vocab {cfg['vocab_size']})")


if __name__ == "__main__":
    main()
