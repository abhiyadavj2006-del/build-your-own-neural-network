/* gpt.js -- the from-scratch char GPT, running in plain JavaScript.
 *
 * This is a faithful port of src/gpt.py + src/sequence.py: token
 * embedding, two causal TransformerEncoderBlock layers (multi-head
 * self-attention with a causal mask, feed-forward net, layer norms,
 * sinusoidal positional encodings) and a linear language-model head.
 * No libraries, no WebAssembly, no network calls -- the weights load
 * from gpt_longrun_weights.js first, falling back to
 * gpt_lrdecay_weights.js, gpt_long_weights.js, then gpt_weights.js
 * (see demo/gpt.html), and every operation below is a plain loop, in the
 * same order as the Python code, so the logits match Python to
 * within float rounding.
 *
 * Works in the browser (window.GPTJS) and under node
 * (module.exports) -- the node path is how the port is verified
 * against the Python model.
 */
(function (root) {
  "use strict";

  // -- matrix helpers (same loop order as src/neuralnet.py) --------------
  function matmul(A, B) {
    // A: m x k, B: k x n -> m x n. Python loops i, p, j; so do we.
    var m = A.length, k = B.length, n = B[0].length;
    var out = new Array(m);
    for (var i = 0; i < m; i++) {
      var row = new Array(n).fill(0);
      var Ai = A[i];
      for (var p = 0; p < k; p++) {
        var a = Ai[p];
        if (a === 0) continue;
        var Bp = B[p];
        for (var j = 0; j < n; j++) row[j] += a * Bp[j];
      }
      out[i] = row;
    }
    return out;
  }

  function transpose(A) {
    var m = A.length, n = A[0].length;
    var out = new Array(n);
    for (var j = 0; j < n; j++) {
      var row = new Array(m);
      for (var i = 0; i < m; i++) row[i] = A[i][j];
      out[j] = row;
    }
    return out;
  }

  function matvec(M, v) {
    // M: m x n, v: n -> m. Python: sum(M[i][j] * v[j] for j).
    var out = new Array(M.length);
    for (var i = 0; i < M.length; i++) {
      var s = 0, row = M[i];
      for (var j = 0; j < v.length; j++) s += row[j] * v[j];
      out[i] = s;
    }
    return out;
  }

  function softmax(z) {
    var m = -Infinity;
    for (var i = 0; i < z.length; i++) if (z[i] > m) m = z[i];
    var exps = new Array(z.length), total = 0;
    for (var j = 0; j < z.length; j++) {
      exps[j] = Math.exp(z[j] - m);
      total += exps[j];
    }
    for (var k = 0; k < z.length; k++) exps[k] /= total;
    return exps;
  }

  // Nucleus (top-p) sampling, exactly as measured in the pilot
  // (benchmarks/pilot_model_levers_2026_12_21.py): sort tokens by
  // probability descending, keep the smallest set whose cumulative
  // probability reaches topP (the token that crosses the line is
  // kept), zero the rest, renormalise. topP null/0/>=1 = off.
  function nucleusProbs(probs, topP) {
    if (topP === null || topP === undefined || topP === 0 ||
        topP >= 1) {
      return probs;
    }
    if (!(topP > 0)) {
      throw new Error("topP must be in (0, 1], got " + topP);
    }
    var order = probs.map(function (v, idx) { return idx; })
      .sort(function (a, b) { return probs[b] - probs[a]; });
    var keep = {}, cum = 0;
    for (var i = 0; i < order.length; i++) {
      keep[order[i]] = true;
      cum += probs[order[i]];
      if (cum >= topP) break;
    }
    var out = new Array(probs.length), total = 0;
    for (var j = 0; j < probs.length; j++) {
      out[j] = keep[j] ? probs[j] : 0;
      total += out[j];
    }
    for (var k = 0; k < out.length; k++) out[k] /= total;
    return out;
  }

  function layerNorm(x, gamma, beta, eps) {
    var n = x.length, mean = 0;
    for (var i = 0; i < n; i++) mean += x[i];
    mean /= n;
    var variance = 0;
    for (var j = 0; j < n; j++) {
      var d = x[j] - mean;
      variance += d * d;
    }
    variance /= n;
    var invStd = 1 / Math.sqrt(variance + eps);
    var out = new Array(n);
    for (var k = 0; k < n; k++) {
      out[k] = gamma[k] * (x[k] - mean) * invStd + beta[k];
    }
    return out;
  }

  function positionalEncoding(maxLen, dModel) {
    // Identical to sequence._positional_encoding.
    var pe = new Array(maxLen);
    for (var pos = 0; pos < maxLen; pos++) {
      var row = new Array(dModel);
      for (var i = 0; i < dModel; i++) {
        var denom = Math.pow(10000, (2 * Math.floor(i / 2)) / dModel);
        row[i] = (i % 2 === 0) ? Math.sin(pos / denom)
                               : Math.cos(pos / denom);
      }
      pe[pos] = row;
    }
    return pe;
  }

  // -- attention + block --------------------------------------------------
  function attention(X, attn, dModel, numHeads, causal) {
    var T = X.length, dk = dModel / numHeads;
    var Q = matmul(X, transpose(attn.Wq));
    var K = matmul(X, transpose(attn.Wk));
    var V = matmul(X, transpose(attn.Wv));
    var scale = 1 / Math.sqrt(dk);
    var headsOut = [];
    for (var hd = 0; hd < numHeads; hd++) {
      var lo = hd * dk, hi = (hd + 1) * dk;
      var Qh = [], Kh = [], Vh = [];
      for (var t = 0; t < T; t++) {
        Qh.push(Q[t].slice(lo, hi));
        Kh.push(K[t].slice(lo, hi));
        Vh.push(V[t].slice(lo, hi));
      }
      var S = matmul(Qh, transpose(Kh));
      for (var i = 0; i < T; i++) {
        for (var j = 0; j < T; j++) {
          if (causal && j > i) S[i][j] = -1e9;
          else S[i][j] *= scale;
        }
      }
      var A = S.map(softmax);
      headsOut.push(matmul(A, Vh));
    }
    var O = new Array(T);
    for (var t2 = 0; t2 < T; t2++) {
      var row = [];
      for (var h = 0; h < numHeads; h++) {
        for (var k = 0; k < dk; k++) row.push(headsOut[h][t2][k]);
      }
      O[t2] = row;
    }
    return matmul(O, transpose(attn.Wo));
  }

  function blockForward(x, blk, pe, dModel) {
    var T = x.length;
    var xPe = new Array(T);
    for (var t = 0; t < T; t++) {
      var row = new Array(dModel);
      for (var j = 0; j < dModel; j++) row[j] = x[t][j] + pe[t][j];
      xPe[t] = row;
    }
    var attnOut = attention(xPe, blk, dModel, blk.numHeads, true);
    var n1 = new Array(T);
    for (var t1 = 0; t1 < T; t1++) {
      var r1 = new Array(dModel);
      for (var j1 = 0; j1 < dModel; j1++) r1[j1] = xPe[t1][j1] + attnOut[t1][j1];
      n1[t1] = layerNorm(r1, blk.ln1_gamma, blk.ln1_beta, 1e-5);
    }
    var out = new Array(T);
    for (var t2 = 0; t2 < T; t2++) {
      // FFN: relu(W1 x + b1) then W2 h + b2
      var h = matvec(blk.W1, n1[t2]);
      for (var a = 0; a < h.length; a++) h[a] = Math.max(0, h[a] + blk.b1[a]);
      var f = matvec(blk.W2, h);
      for (var b = 0; b < f.length; b++) f[b] += blk.b2[b];
      var r2 = new Array(dModel);
      for (var j2 = 0; j2 < dModel; j2++) r2[j2] = n1[t2][j2] + f[j2];
      out[t2] = layerNorm(r2, blk.ln2_gamma, blk.ln2_beta, 1e-5);
    }
    return out;
  }

  // -- weights shape guard --------------------------------------------------
  // A weights file can load yet be corrupt (truncated rows, a
  // missing block, NaN/string entries). Without this check the
  // constructor succeeds, the page says Ready, and Generate then
  // throws or emits NaN-driven text. Validating every shape (and
  // that every entry is a finite number) up front makes the
  // constructor throw instead, which the page already turns into
  // its did-not-load status naming the weights file.
  function finiteVec(v, n) {
    if (!Array.isArray(v) || v.length !== n) return false;
    for (var i = 0; i < n; i++) {
      if (typeof v[i] !== "number" || !Number.isFinite(v[i])) return false;
    }
    return true;
  }

  function finiteMat(v, rows, cols) {
    if (!Array.isArray(v) || v.length !== rows) return false;
    for (var i = 0; i < rows; i++) {
      if (!finiteVec(v[i], cols)) return false;
    }
    return true;
  }

  function validateWeights(weights, chars) {
    function bad(what) {
      throw new Error("gpt.js: corrupt weights: " + what +
        " shape mismatch");
    }
    if (!weights || typeof weights !== "object") bad("weights");
    var cfg = weights.config;
    if (!cfg || typeof cfg !== "object") bad("config");
    var fields = ["vocab_size", "n_layer", "n_embd", "n_head",
                  "block_size", "d_ff"];
    for (var f = 0; f < fields.length; f++) {
      if (!Number.isInteger(cfg[fields[f]]) || cfg[fields[f]] <= 0) {
        bad("config." + fields[f]);
      }
    }
    if (cfg.n_embd % cfg.n_head !== 0) bad("config.n_head");
    var V = cfg.vocab_size, d = cfg.n_embd, ff = cfg.d_ff;
    if (!Array.isArray(chars) || chars.length !== V) bad("chars");
    var seen = {};
    for (var c = 0; c < V; c++) {
      if (typeof chars[c] !== "string" || chars[c].length !== 1 ||
          seen[chars[c]]) bad("chars");
      seen[chars[c]] = true;
    }
    if (!finiteMat(weights.tok_emb, V, d)) bad("tok_emb");
    if (!Array.isArray(weights.blocks) ||
        weights.blocks.length !== cfg.n_layer) bad("blocks");
    for (var b = 0; b < cfg.n_layer; b++) {
      var blk = weights.blocks[b];
      if (!blk || typeof blk !== "object") bad("blocks[" + b + "]");
      var mats = [["Wq", d, d], ["Wk", d, d], ["Wv", d, d],
                  ["Wo", d, d], ["W1", ff, d], ["W2", d, ff]];
      for (var m = 0; m < mats.length; m++) {
        if (!finiteMat(blk[mats[m][0]], mats[m][1], mats[m][2])) {
          bad("blocks[" + b + "]." + mats[m][0]);
        }
      }
      var vecs = [["ln1_gamma", d], ["ln1_beta", d], ["b1", ff],
                  ["b2", d], ["ln2_gamma", d], ["ln2_beta", d]];
      for (var v = 0; v < vecs.length; v++) {
        if (!finiteVec(blk[vecs[v][0]], vecs[v][1])) {
          bad("blocks[" + b + "]." + vecs[v][0]);
        }
      }
    }
    if (!finiteVec(weights.ln_f_gamma, d)) bad("ln_f_gamma");
    if (!finiteVec(weights.ln_f_beta, d)) bad("ln_f_beta");
    if (!finiteMat(weights.W_head, V, d)) bad("W_head");
    if (!finiteVec(weights.b_head, V)) bad("b_head");
    if (typeof weights.num_parameters !== "number" ||
        !Number.isFinite(weights.num_parameters) ||
        weights.num_parameters <= 0) bad("num_parameters");
  }

  // -- the model ----------------------------------------------------------
  function GPT(weights, chars) {
    validateWeights(weights, chars);
    this.cfg = weights.config;
    this.weights = weights;
    this.chars = chars;
    this.stoi = {};
    for (var i = 0; i < chars.length; i++) this.stoi[chars[i]] = i;
    this.vocabSize = chars.length;
    this.pe = positionalEncoding(this.cfg.block_size, this.cfg.n_embd);
    // Annotate each saved block with its head count for attention().
    for (var b = 0; b < weights.blocks.length; b++) {
      weights.blocks[b].numHeads = this.cfg.n_head;
    }
  }

  GPT.prototype.encode = function (text) {
    var ids = [];
    for (var i = 0; i < text.length; i++) {
      var c = text[i];
      if (!(c in this.stoi)) throw new Error("character not in vocab: " + JSON.stringify(c));
      ids.push(this.stoi[c]);
    }
    return ids;
  };

  GPT.prototype.decode = function (ids) {
    var s = "";
    for (var i = 0; i < ids.length; i++) s += this.chars[ids[i]];
    return s;
  };

  GPT.prototype.forward = function (ids) {
    var w = this.weights, d = this.cfg.n_embd, V = this.vocabSize;
    var x = [];
    for (var t = 0; t < ids.length; t++) x.push(w.tok_emb[ids[t]].slice());
    for (var b = 0; b < w.blocks.length; b++) {
      x = blockForward(x, w.blocks[b], this.pe, d);
    }
    var logits = new Array(ids.length);
    for (var t2 = 0; t2 < ids.length; t2++) {
      var h = layerNorm(x[t2], w.ln_f_gamma, w.ln_f_beta, 1e-5);
      var row = new Array(V);
      for (var r = 0; r < V; r++) {
        var s = w.b_head[r];
        var Wr = w.W_head[r];
        for (var j = 0; j < d; j++) s += Wr[j] * h[j];
        row[r] = s;
      }
      logits[t2] = row;
    }
    return logits;
  };

  GPT.prototype.generate = function (promptIds, nNew, opts) {
    opts = opts || {};
    var temperature = (opts.temperature === undefined) ? 0.6 : opts.temperature;
    var topK = opts.topK || null;
    // Default top-p 0.95 (pilot 21 Dec 2026: real-word 91.95%
    // (2353/2559) vs 89.52% (2246/2509) bina top-p, T0.6, bina
    // top-k; +2.43pp, SE ~1.2pp, pakka saboot nahi, text garbled).
    // topP: null/0 band karne ke liye.
    var topP = (opts.topP === undefined) ? 0.95 : opts.topP;
    var context = opts.context || this.cfg.block_size;
    var ids = promptIds.slice();
    for (var step = 0; step < nNew; step++) {
      var ctx = ids.slice(-context);
      var next = this.forward(ctx)[ctx.length - 1];
      var nxt;
      if (temperature === 0) {
        nxt = 0;
        for (var c = 1; c < next.length; c++) {
          if (next[c] > next[nxt]) nxt = c;
        }
      } else {
        var scaled = new Array(next.length);
        for (var i = 0; i < next.length; i++) scaled[i] = next[i] / temperature;
        if (topK !== null && topK < next.length) {
          var order = scaled.map(function (v, idx) { return idx; })
            .sort(function (a, b) { return scaled[b] - scaled[a]; });
          var keep = {};
          for (var k = 0; k < topK; k++) keep[order[k]] = true;
          for (var j = 0; j < scaled.length; j++) {
            if (!keep[j]) scaled[j] = -1e9;
          }
        }
        // Pilot wala kram: top-k mask (upar) -> softmax -> top-p.
        var probs = nucleusProbs(softmax(scaled), topP);
        var r = Math.random(), cum = 0;
        nxt = next.length - 1;
        for (var p = 0; p < probs.length; p++) {
          cum += probs[p];
          if (r < cum) { nxt = p; break; }
        }
      }
      ids.push(nxt);
    }
    return ids;
  };

  var api = { GPT: GPT, matmul: matmul, softmax: softmax,
              nucleusProbs: nucleusProbs,
              layerNorm: layerNorm,
              positionalEncoding: positionalEncoding };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.GPTJS = api;
})(typeof window !== "undefined" ? window : globalThis);
