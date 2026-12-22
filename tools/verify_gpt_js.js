// verify_gpt_js.js -- parse the demo GPT weight exports in Node and
// confirm each one matches its source data/*.json within the
// 5-decimal export rounding (max per-weight error 5e-6):
//   demo/gpt_longrun_weights.js  == data/gpt_model_longrun_best.json
//   demo/gpt_lrdecay_weights.js  == data/gpt_model_lrdecay.json
//   demo/gpt_long_weights.js     == data/gpt_model_long.json
//   demo/gpt_weights.js          == data/gpt_model_300.json
// (the load order / fallback chain in demo/gpt.html).
//
// demo/gpt_weights.js.bak30 is an old local backup (moved out of the
// repo, gitignored, absent in a fresh clone): if it happens to be
// present it is also checked against data/gpt_model.json (within the
// 6-decimal rounding that export used); if absent that one check is
// SKIPped, not failed. Likewise a source data/*.json that is absent
// (some are gitignored local files, e.g. gpt_model_longrun_best.json)
// SKIPs only its own comparison. A missing *current* demo weights
// file is a real FAIL -- the demo would have nothing to load.
//
// Usage:
//   node tools/verify_gpt_js.js
//
// Each demo file is evaluated in a vm sandbox with a `window` object
// so its window-assignment wrapper runs exactly as in the browser;
// the script never modifies any file. Exit 0 = no FAILs (SKIPs are
// reported but do not fail the run), 1 = at least one FAIL.

if (require.main === module &&
    (process.argv.includes('-h') || process.argv.includes('--help'))) {
  console.log('usage: node tools/verify_gpt_js.js');
  console.log('check each demo GPT weight export matches its source data/*.json within 5-decimal rounding (5e-6) (absent optional files SKIP, missing current demo file FAILs). Read-only, no arguments; exit 1 on any FAIL.');
  process.exit(0);
}
if (require.main === module && process.argv.length > 2) {
  console.error('usage: node tools/verify_gpt_js.js  (no arguments; got: ' +
    process.argv.slice(2).join(' ') + ')');
  process.exit(2);
}

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const ROOT = path.dirname(__dirname);

function loadExport(jsPath) {
  const src = fs.readFileSync(jsPath, "utf8");
  const sandbox = { window: {}, console };
  vm.createContext(sandbox);
  vm.runInContext(src, sandbox, { filename: jsPath });
  // `const` bindings live in the context's lexical scope, not as
  // properties of the sandbox object, so read them back out of it.
  const weights = vm.runInContext("GPT_WEIGHTS", sandbox);
  const chars = vm.runInContext("GPT_CHARS", sandbox);
  return {
    weights,
    chars,
    windowWeights: sandbox.window.GPT_WEIGHTS,
    windowChars: sandbox.window.GPT_CHARS,
    raw: src,
  };
}

function maxAbsDiff(a, b, trail) {
  if (typeof a === "number" && typeof b === "number") {
    return { diff: Math.abs(a - b), at: trail };
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) {
      throw new Error(`length mismatch at ${trail}: ${a.length} vs ${b.length}`);
    }
    let worst = { diff: 0, at: trail };
    for (let i = 0; i < a.length; i++) {
      const d = maxAbsDiff(a[i], b[i], `${trail}[${i}]`);
      if (d.diff > worst.diff) worst = d;
    }
    return worst;
  }
  if (a && b && typeof a === "object" && typeof b === "object") {
    const ka = Object.keys(a).sort();
    const kb = Object.keys(b).sort();
    if (JSON.stringify(ka) !== JSON.stringify(kb)) {
      throw new Error(`key mismatch at ${trail || "root"}`);
    }
    let worst = { diff: 0, at: trail };
    for (const k of ka) {
      const d = maxAbsDiff(a[k], b[k], trail ? `${trail}.${k}` : k);
      if (d.diff > worst.diff) worst = d;
    }
    return worst;
  }
  if (a !== b) throw new Error(`value mismatch at ${trail}: ${a} vs ${b}`);
  return { diff: 0, at: trail };
}

// Returns { status: "PASS" | "FAIL" | "SKIP", chars? }.
function check(jsRel, jsonRel, roundingTol, { optionalJs = false } = {}) {
  const jsPath = path.join(ROOT, jsRel);
  const jsonPath = path.join(ROOT, jsonRel);
  console.log(`\n[${jsRel}]`);
  if (!fs.existsSync(jsPath)) {
    if (optionalJs) {
      console.log("  SKIP (optional local backup not present -- moved out of the repo / fresh clone)");
      return { status: "SKIP" };
    }
    console.log("  FAIL (current demo weights file missing)");
    return { status: "FAIL" };
  }
  const exp = loadExport(jsPath);
  const nParams = exp.weights.num_parameters;
  const windowOk =
    exp.windowWeights === exp.weights && exp.windowChars === exp.chars;
  console.log(`  num_parameters in JS: ${nParams}`);
  console.log(`  window.GPT_WEIGHTS === GPT_WEIGHTS: ${exp.windowWeights === exp.weights}`);
  console.log(`  window.GPT_CHARS === GPT_CHARS: ${exp.windowChars === exp.chars}`);
  console.log(`  GPT_CHARS length: ${exp.chars.length}`);
  if (!fs.existsSync(jsonPath)) {
    // The JS export itself parsed and self-checks above; only the
    // byte-for-byte comparison needs the (possibly gitignored) JSON.
    const selfOk = windowOk && nParams === 107453;
    console.log(`  SKIP comparison (${jsonRel} not present -- local/gitignored file)`);
    console.log(`  ${selfOk ? "SKIP (JS self-checks ok, comparison skipped)" : "FAIL (JS self-checks failed)"}`);
    return { status: selfOk ? "SKIP" : "FAIL", chars: exp.chars };
  }
  const saved = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
  const weights = { ...exp.weights };
  delete weights.num_parameters;
  const d = maxAbsDiff(weights, saved, "");
  console.log(`  max abs diff vs ${jsonRel}: ${d.diff} (at ${d.at || "root"})`);
  const pass = d.diff <= roundingTol && nParams === 107453 && windowOk;
  console.log(`  ${pass ? "PASS" : "FAIL"} (tolerance ${roundingTol})`);
  return { status: pass ? "PASS" : "FAIL", diff: d.diff, at: d.at, numParams: nParams, chars: exp.chars };
}

const CHECKS = [
  // Current demo weights, in demo/gpt.html load/fallback order.
  ["demo/gpt_longrun_weights.js", "data/gpt_model_longrun_best.json", 5e-6],
  ["demo/gpt_lrdecay_weights.js", "data/gpt_model_lrdecay.json", 5e-6],
  ["demo/gpt_long_weights.js", "data/gpt_model_long.json", 5e-6],
  ["demo/gpt_weights.js", "data/gpt_model_300.json", 5e-6],
  // Old backup export; rounded floats to 6 decimals: tolerance 5e-7.
  ["demo/gpt_weights.js.bak30", "data/gpt_model.json", 5e-7, { optionalJs: true }],
];

function main() {
  let failures = 0;
  let skips = 0;
  const checkedChars = [];
  for (const [jsRel, jsonRel, tol, opts] of CHECKS) {
    const r = check(jsRel, jsonRel, tol, opts);
    if (r.status === "FAIL") failures += 1;
    if (r.status === "SKIP") skips += 1;
    if (r.chars) checkedChars.push([jsRel, r.chars]);
  }

  // GPT_CHARS must equal the corpus tokenizer's sorted chars, in every
  // export that was present.
  const corpusPath = path.join(ROOT, "data", "tiny_shakespeare.txt");
  if (fs.existsSync(corpusPath) && checkedChars.length > 0) {
    const corpus = fs.readFileSync(corpusPath, "utf8");
    const expectedChars = [...new Set(corpus)].sort();
    const charsOk = checkedChars.every(
      ([, chars]) => JSON.stringify(chars) === JSON.stringify(expectedChars)
    );
    console.log(
      `\nGPT_CHARS == sorted corpus chars (${expectedChars.length}) in ${checkedChars.length} present export(s): ${charsOk}`
    );
    if (!charsOk) failures += 1;
  } else {
    skips += 1;
    console.log("\nGPT_CHARS check: SKIP (corpus or all exports absent)");
  }

  console.log(
    failures === 0
      ? `\nALL GPT JS CHECKS PASSED (${skips} skip${skips === 1 ? "" : "s"})`
      : `\n${failures} GPT JS CHECK(S) FAILED (${skips} skip${skips === 1 ? "" : "s"})`
  );
  process.exit(failures === 0 ? 0 : 1);
}

if (require.main === module) main();
