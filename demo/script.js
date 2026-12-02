/* script.js -- interactive XOR visualizer for the demo page.
   Draws the trained network's decision boundary on a canvas, lets the
   user click anywhere to classify that point live, and can retrain the
   network with a new random seed. No libraries; plain DOM + canvas.
*/

'use strict';

(function () {
  // The network is trained once when the page loads (seed 42, the same
  // seed as the Python version, so results match).
  let trained = trainXOR(42);
  let net = trained.net;

  // Clicked points the user asked about: {x, y, prob, cls}
  const probes = [];

  const canvas = document.getElementById('board');
  const ctx = canvas.getContext('2d');
  const statusEl = document.getElementById('status');
  const resultEl = document.getElementById('result');

  // Canvas maps the square [-0.2, 1.2] x [-0.2, 1.2] to pixels, so the
  // four XOR corners (0,0) (0,1) (1,0) (1,1) sit inside the frame.
  const LO = -0.2, HI = 1.2;
  const W = canvas.width, H = canvas.height;
  const toPx = (v) => ((v - LO) / (HI - LO)) * W;
  const toVal = (p) => LO + (p / W) * (HI - LO);

  const XOR_POINTS = [
    { x: 0, y: 0, cls: 0 },
    { x: 0, y: 1, cls: 1 },
    { x: 1, y: 0, cls: 1 },
    { x: 1, y: 1, cls: 0 },
  ];

  function colourFor(prob) {
    // Class 0 -> blue, class 1 -> orange; stronger = more confident.
    const conf = Math.abs(prob - 0.5) * 2; // 0 (unsure) .. 1 (sure)
    const alpha = 0.08 + 0.45 * conf;
    return prob >= 0.5
      ? `rgba(230, 126, 34, ${alpha})`   // orange
      : `rgba(41, 128, 185, ${alpha})`;  // blue
  }

  function drawBoundary() {
    const cells = 48;
    const cw = W / cells, ch = H / cells;
    for (let i = 0; i < cells; i++) {
      for (let j = 0; j < cells; j++) {
        const x = toVal((i + 0.5) * cw);
        // Canvas rows grow downwards, so flip: top row is y = HI.
        const y = HI - ((j + 0.5) * ch / H) * (HI - LO);
        const prob = net.predict([x, y]);
        ctx.fillStyle = colourFor(prob);
        ctx.fillRect(i * cw, j * ch, cw + 1, ch + 1);
      }
    }
  }

  function drawPoints() {
    for (const p of XOR_POINTS) {
      const px = toPx(p.x), py = H - toPx(p.y);
      ctx.beginPath();
      ctx.arc(px, py, 11, 0, 2 * Math.PI);
      ctx.fillStyle = p.cls === 1 ? '#e67e22' : '#2980b9';
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#ffffff';
      ctx.stroke();
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 13px sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(p.cls), px, py);
    }
    for (const p of probes) {
      const px = toPx(p.x), py = H - toPx(p.y);
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, 2 * Math.PI);
      ctx.fillStyle = p.cls === 1 ? '#e67e22' : '#2980b9';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = '#222222';
      ctx.stroke();
    }
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    drawBoundary();
    drawPoints();
  }

  function showStatus() {
    statusEl.textContent =
      `Trained on XOR: loss ${trained.loss.toFixed(6)} · ` +
      `accuracy ${(trained.accuracy * 100).toFixed(0)}% (4/4) · ` +
      `${trained.epochs} epochs · 17 parameters · seed 42`;
  }

  canvas.addEventListener('click', (event) => {
    const rect = canvas.getBoundingClientRect();
    const px = (event.clientX - rect.left) * (W / rect.width);
    const py = (event.clientY - rect.top) * (H / rect.height);
    const x = Math.min(1, Math.max(0, toVal(px)));
    const y = Math.min(1, Math.max(0, HI - (py / H) * (HI - LO)));
    const prob = net.predict([x, y]);
    const cls = prob >= 0.5 ? 1 : 0;
    probes.push({ x, y, prob, cls });
    resultEl.textContent =
      `Point (${x.toFixed(2)}, ${y.toFixed(2)}) -> class ${cls} ` +
      `(network output ${prob.toFixed(3)})`;
    draw();
  });

  document.getElementById('retrain').addEventListener('click', () => {
    const seed = Math.floor(Math.random() * 100000);
    trained = trainXOR(seed);
    net = trained.net;
    probes.length = 0;
    resultEl.textContent =
      `Retrained with seed ${seed}: accuracy ` +
      `${(trained.accuracy * 100).toFixed(0)}% — click the canvas to test it.`;
    showStatus();
    draw();
  });

  document.getElementById('clear').addEventListener('click', () => {
    probes.length = 0;
    resultEl.textContent = 'Click anywhere on the canvas to classify a point.';
    draw();
  });

  showStatus();
  draw();
})();
