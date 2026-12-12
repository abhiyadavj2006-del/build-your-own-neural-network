/* gan_demo_check.js -- Node side of the GAN demo check.
 *
 * Loads demo/gan.js and a gan-v6-weights-v1 JSON file, runs the JS
 * conditional generator (and discriminator) on fixed noise vectors
 * + target digits given as a JSON file, and prints the generated
 * pixels plus D scores as JSON. Used by tests/test_demo_gan.py,
 * which compares this against the Python model
 * (data/gan_v6_full_model.json) on the same inputs.
 *
 * Usage: node tools/gan_demo_check.js <weights.json> <cases.json>
 *   cases.json: {"cases": [{"z": [...100 floats...], "digit": 7}, ...]}
 */
"use strict";
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const weightsPath = process.argv[2] ||
  path.join(root, "data", "gan_v6_full_model.json");
const casesPath = process.argv[3];
if (!casesPath) {
  console.error("usage: node tools/gan_demo_check.js <weights.json> <cases.json>");
  process.exit(2);
}

const ganjs = require(path.join(root, "demo", "gan.js"));
const weights = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const model = ganjs.loadWeights(weights);
const cases = JSON.parse(fs.readFileSync(casesPath, "utf8")).cases;

const pixels = [];
const dScores = [];
for (const c of cases) {
  const img = ganjs.generate(model, c.z, c.digit);
  pixels.push(ganjs.toPixels(img));
  dScores.push(ganjs.discriminate(model, img));
}

console.log(JSON.stringify({
  params: model.params,
  latent_dim: model.latentDim,
  pixels: pixels,
  d_scores: dScores,
}));
