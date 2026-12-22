/* script.js -- interactive XOR visualizer for the demo page.
   Draws the trained network's decision boundary on a canvas, lets the
   user click anywhere to classify that point live, and can retrain the
   network with a new random seed. No libraries; plain DOM + canvas.
*/

'use strict';

(function () {
  // The network is trained once when the page loads (seed 42, fixed, so
  // the page loads the same network every time; the JS RNG differs from
  // Python's, so the exact weights/loss differ from the Python run —
  // both solve XOR 4/4).
  let trained = trainXOR(42);
  trained.seed = 42;
  let net = trained.net;

  // Clicked points the user asked about: {x, y, prob, cls}
  const probes = [];
  // Keyboard probe position (arrow keys move it, Enter/Space
  // classifies) -- canvas keyboard access, 2026-12-21.
  const keyProbe = { x: 0.5, y: 0.5 };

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
      ? `rgba(199, 80, 0, ${alpha})`   // orange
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
      ctx.fillStyle = p.cls === 1 ? '#c75000' : '#2980b9';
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
      ctx.fillStyle = p.cls === 1 ? '#c75000' : '#2980b9';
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
    // Keyboard probe crosshair (visible so keyboard users can see
    // where Enter/Space will classify).
    const kx = toPx(keyProbe.x), ky = H - toPx(keyProbe.y);
    ctx.strokeStyle = '#111111';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(kx, ky, 10, 0, 2 * Math.PI);
    ctx.moveTo(kx - 14, ky); ctx.lineTo(kx + 14, ky);
    ctx.moveTo(kx, ky - 14); ctx.lineTo(kx, ky + 14);
    ctx.stroke();
  }

  function classifyPoint(x, y) {
    const prob = net.predict([x, y]);
    const cls = prob >= 0.5 ? 1 : 0;
    probes.push({ x, y, prob, cls });
    resultEl.textContent =
      `Point (${x.toFixed(2)}, ${y.toFixed(2)}) -> class ${cls} ` +
      `(network output ${prob.toFixed(3)})`;
    draw();
  }

  function showStatus() {
    // Count parameters from the live network (W1 + b1 + W2 + b2) and
    // the XOR total from XOR_POINTS, so the status cannot go stale
    // if the architecture or point set ever changes.
    const params = net.W1.reduce((s, row) => s + row.length, 0) +
      net.b1.length + net.W2.length + 1;
    statusEl.textContent =
      `Trained on XOR: loss ${trained.loss.toFixed(6)} · ` +
      `accuracy ${(trained.accuracy * 100).toFixed(0)}% ` +
      `(${Math.round(trained.accuracy * XOR_POINTS.length)}` +
      `/${XOR_POINTS.length}) · ` +
      `${trained.epochs} epochs · ${params} parameters · ` +
      `seed ${trained.seed}`;
  }

  canvas.addEventListener('click', (event) => {
    const rect = canvas.getBoundingClientRect();
    const px = (event.clientX - rect.left) * (W / rect.width);
    const py = (event.clientY - rect.top) * (H / rect.height);
    const x = Math.min(1, Math.max(0, toVal(px)));
    const y = Math.min(1, Math.max(0, HI - (py / H) * (HI - LO)));
    keyProbe.x = x; keyProbe.y = y;
    classifyPoint(x, y);
  });

  // Keyboard access: canvas is focusable (tabindex=0 in the page);
  // arrows move the probe (Shift = bigger step), Enter/Space
  // classifies exactly like a click at that point.
  canvas.addEventListener('keydown', (event) => {
    const step = event.shiftKey ? 0.1 : 0.02;
    let handled = true;
    if (event.key === 'ArrowLeft') keyProbe.x -= step;
    else if (event.key === 'ArrowRight') keyProbe.x += step;
    else if (event.key === 'ArrowUp') keyProbe.y += step;
    else if (event.key === 'ArrowDown') keyProbe.y -= step;
    else if (event.key === 'Enter' || event.key === ' ') {
      classifyPoint(keyProbe.x, keyProbe.y);
    } else handled = false;
    if (!handled) return;
    event.preventDefault();
    keyProbe.x = Math.min(1, Math.max(0, keyProbe.x));
    keyProbe.y = Math.min(1, Math.max(0, keyProbe.y));
    if (event.key.startsWith('Arrow')) {
      resultEl.textContent =
        `Probe at (${keyProbe.x.toFixed(2)}, ` +
        `${keyProbe.y.toFixed(2)}) — Enter/Space to classify.`;
      draw();
    }
  });

  document.getElementById('retrain').addEventListener('click', () => {
    const seed = Math.floor(Math.random() * 100000);
    trained = trainXOR(seed);
    trained.seed = seed;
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
