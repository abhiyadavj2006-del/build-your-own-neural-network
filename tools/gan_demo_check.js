/* gan_demo_check.js -- Node side of the GAN demo check.
 *
 * Loads demo/gan.js and a gan-weights-v1 JSON file, runs the JS
 * generator (and discriminator) on fixed noise vectors given as a
 * JSON file, and prints the generated pixels plus D scores as JSON.
 * Used by tests/test_demo_gan.py, which compares this against the
 * Python model (data/gan_model.json) on the same noise.
 *
 * Usage: node tools/gan_demo_check.js <weights.json> <noise.json>
 *   noise.json: {"noise": [[...100 floats...], ...]}
 */
"use strict";
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const weightsPath = process.argv[2] || path.join(root, "data", "gan_model.json");
const noisePath = process.argv[3];
if (!noisePath) {
  console.error("usage: node tools/gan_demo_check.js <weights.json> <noise.json>");
  process.exit(2);
}

const ganjs = require(path.join(root, "demo", "gan.js"));
const weights = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const model = ganjs.loadWeights(weights);
const noise = JSON.parse(fs.readFileSync(noisePath, "utf8")).noise;

const pixels = [];
const dScores = [];
for (const z of noise) {
  const img = ganjs.generate(model, z);
  pixels.push(ganjs.toPixels(img));
  dScores.push(ganjs.discriminate(model, img));
}

console.log(JSON.stringify({
  params: model.params,
  latent_dim: model.latentDim,
  pixels: pixels,
  d_scores: dScores,
}));
