/* nn.js -- the same 2-4-1 XOR network as src/neuralnet.py,
   re-implemented in plain JavaScript (no libraries, no build step).

   Architecture: 2 inputs -> 4 hidden (tanh) -> 1 output (sigmoid),
   binary cross-entropy loss, full-batch SGD. The maths mirrors the
   Python code exactly: dL/dz for sigmoid+BCE is simply (a - y).

   This file has no DOM code, so it can be verified with node:
       node -e "const {trainXOR} = require('./demo/nn.js');
                console.log(trainXOR(42))"
   In the browser it is loaded before script.js, which draws the UI.
*/

'use strict';

// Seeded pseudo-random generator (mulberry32) so training is
// reproducible: the same seed always gives the same network.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

class XORNet {
  // seed: any integer; init: Xavier uniform, like the Python version.
  constructor(seed = 42) {
    const rand = mulberry32(seed);
    const xavier = (fanIn, fanOut) => {
      const limit = Math.sqrt(6 / (fanIn + fanOut));
      return () => rand() * 2 * limit - limit;
    };
    const r1 = xavier(2, 4), r2 = xavier(4, 1);
    this.W1 = Array.from({ length: 4 }, () => [r1(), r1()]); // 4x2
    this.b1 = [0, 0, 0, 0];
    this.W2 = [r2(), r2(), r2(), r2()];                     // 1x4
    this.b2 = 0;
  }

  // Forward pass. Returns { a, h } where a is the output probability
  // and h the hidden activations (needed for backprop).
  forward(x) {
    const h = this.W1.map((row, i) =>
      Math.tanh(row[0] * x[0] + row[1] * x[1] + this.b1[i]));
    const z2 = this.W2.reduce((s, w, i) => s + w * h[i], this.b2);
    return { a: sigmoid(z2), h };
  }

  predict(x) {
    return this.forward(x).a;
  }

  classify(x) {
    return this.predict(x) >= 0.5 ? 1 : 0;
  }

  // Full-batch SGD on XOR. Returns { loss, accuracy, epochs }.
  train(epochs = 5000, lr = 1.0) {
    const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
    const Y = [0, 1, 1, 0];
    let loss = 0;
    for (let ep = 0; ep < epochs; ep++) {
      // Gradients accumulated over the whole batch, then one step.
      const gW1 = Array.from({ length: 4 }, () => [0, 0]);
      const gb1 = [0, 0, 0, 0];
      const gW2 = [0, 0, 0, 0];
      let gb2 = 0;
      loss = 0;
      for (let s = 0; s < 4; s++) {
        const { a, h } = this.forward(X[s]);
        const y = Y[s];
        loss += -(y * Math.log(Math.max(a, 1e-15)) +
                  (1 - y) * Math.log(Math.max(1 - a, 1e-15)));
        const dz2 = a - y;                 // dL/dz, sigmoid + BCE
        for (let i = 0; i < 4; i++) {
          gW2[i] += dz2 * h[i];            // dL/dW2
        }
        gb2 += dz2;                        // dL/db2
        for (let i = 0; i < 4; i++) {
          // dL/dh = dz2 * W2, then through tanh: *(1 - h^2)
          const dh = dz2 * this.W2[i] * (1 - h[i] * h[i]);
          gW1[i][0] += dh * X[s][0];       // dL/dW1
          gW1[i][1] += dh * X[s][1];
          gb1[i] += dh;                    // dL/db1
        }
      }
      loss /= 4;
      const step = lr / 4;                 // average over the batch
      for (let i = 0; i < 4; i++) {
        this.W1[i][0] -= step * gW1[i][0];
        this.W1[i][1] -= step * gW1[i][1];
        this.b1[i] -= step * gb1[i];
        this.W2[i] -= step * gW2[i];
      }
      this.b2 -= step * gb2;
    }
    const accuracy = X.filter((x, i) => this.classify(x) === Y[i]).length / 4;
    return { loss, accuracy, epochs };
  }
}

// Train a fresh network with the given seed and return it + results.
function trainXOR(seed = 42, epochs = 5000, lr = 1.0) {
  const net = new XORNet(seed);
  const result = net.train(epochs, lr);
  return { net, ...result };
}

// Node.js export (ignored by browsers).
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { XORNet, trainXOR, mulberry32, sigmoid };
}
