/* gpt_demo_check.js -- Node side of the GPT demo logits check.
 *
 * Loads demo/gpt_weights.js + demo/gpt.js, runs the JS model forward on
 * a fixed prompt, and prints the last-position logits plus a 20-token
 * greedy continuation as JSON. Used by tools/verify_gpt_demo.py, which
 * compares this against the Python model (data/gpt_model_300.json).
 *
 * Usage: node tools/gpt_demo_check.js [prompt] [weights-file]
 *   weights-file defaults to demo/gpt_weights.js (the 300-step
 *   weights); pass e.g. gpt_lrdecay_weights.js to check another
 *   exported weights file.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const root = path.join(__dirname, "..");
const prompt = process.argv[2] || "First Citizen:\n";
const weightsFile = process.argv[3] || "gpt_weights.js";

// Load the weights file in a sandbox with `window` defined, exactly
// like the browser does. Note: `const` declarations in the file do not
// become properties of the sandbox object, so the weights are read back
// with a second runInContext call in the same context.
const sandbox = { window: {}, console: console };
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(path.join(root, "demo", weightsFile), "utf8"), sandbox);
const GPT_WEIGHTS = vm.runInContext("GPT_WEIGHTS", sandbox);
const GPT_CHARS = vm.runInContext("GPT_CHARS", sandbox);

const gptjs = require(path.join(root, "demo", "gpt.js"));
const model = new gptjs.GPT(GPT_WEIGHTS, GPT_CHARS);
const ids = model.encode(prompt);
const logits = model.forward(ids);
const last = logits[logits.length - 1];
const greedy = model.generate(ids, 20, { temperature: 0 });

console.log(JSON.stringify({
  prompt: prompt,
  ids: ids,
  logits_last: last,
  greedy_ids: greedy,
  greedy_text: model.decode(greedy),
}));
