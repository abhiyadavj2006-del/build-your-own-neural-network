// verify_gpt_js.js -- parse demo/gpt_weights.js in Node and confirm the
// weight arrays match data/gpt_model_300.json exactly, and that
// demo/gpt_weights.js.bak30 matches data/gpt_model.json (within the
// 6-decimal rounding that export used).
//
// Usage:
//   node tools/verify_gpt_js.js
//
// The demo file is evaluated in a vm sandbox with a `window` object so
// its window-assignment wrapper runs exactly as in the browser; the
// script never modifies any file.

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

function check(jsPath, jsonPath, roundingTol) {
  const exp = loadExport(jsPath);
  const saved = JSON.parse(fs.readFileSync(jsonPath, "utf8"));
  const nParams = exp.weights.num_parameters;
  const weights = { ...exp.weights };
  delete weights.num_parameters;
  const d = maxAbsDiff(weights, saved, "");
  console.log(`\n[${path.relative(ROOT, jsPath)}]`);
  console.log(`  num_parameters in JS: ${nParams}`);
  console.log(`  window.GPT_WEIGHTS === GPT_WEIGHTS: ${exp.windowWeights === exp.weights}`);
  console.log(`  window.GPT_CHARS === GPT_CHARS: ${exp.windowChars === exp.chars}`);
  console.log(`  GPT_CHARS length: ${exp.chars.length}`);
  console.log(`  max abs diff vs ${path.relative(ROOT, jsonPath)}: ${d.diff} (at ${d.at || "root"})`);
  const pass = d.diff <= roundingTol && nParams === 107453;
  console.log(`  ${pass ? "PASS" : "FAIL"} (tolerance ${roundingTol})`);
  return { pass, diff: d.diff, at: d.at, numParams: nParams, chars: exp.chars };
}

let failures = 0;
const live = check(
  path.join(ROOT, "demo", "gpt_weights.js"),
  path.join(ROOT, "data", "gpt_model_300.json"),
  0
);
if (!live.pass) failures += 1;
// The .bak30 export rounded floats to 6 decimals: tolerance 5e-7.
const bak = check(
  path.join(ROOT, "demo", "gpt_weights.js.bak30"),
  path.join(ROOT, "data", "gpt_model.json"),
  5e-7
);
if (!bak.pass) failures += 1;

// GPT_CHARS must equal the corpus tokenizer's sorted chars.
const corpus = fs.readFileSync(path.join(ROOT, "data", "tiny_shakespeare.txt"), "utf8");
const expectedChars = [...new Set(corpus)].sort();
const charsOk =
  JSON.stringify(live.chars) === JSON.stringify(expectedChars) &&
  JSON.stringify(bak.chars) === JSON.stringify(expectedChars);
console.log(`\nGPT_CHARS == sorted corpus chars (61): ${charsOk}`);
if (!charsOk) failures += 1;

console.log(failures === 0 ? "\nALL GPT JS CHECKS PASSED" : `\n${failures} GPT JS CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
