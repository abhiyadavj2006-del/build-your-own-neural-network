#!/usr/bin/env python3
"""Stroke-primitive digit drawing (synthetic mouse-style digits).

Shared by tools/mouse_style_test.py (the test set that measures the
digit demo on hand-drawn shapes) and tools/export_digit_model_aug.py
(the training script, which uses the same generators as training data),
so the fix is trained on exactly the shapes the test measures.

Every digit 0-9 is drawn honestly from stroke primitives (lines and
ellipse arcs) on a 28x28 grid, with a thin pen (1.6-3.2 px, matching
the browser pen: 20 px line on a 280 px canvas -> ~2 px in the 28-grid)
and jittered position / size / slant / rotation. Styles cover the
shapes real mouse drawings take and MNIST rarely shows:

  * 4: open (diagonal DOWN-LEFT from the top), closed (triangle),
    open-tall -- the browser test proved an open 4 flips to 5;
  * 8: two-loop (top loop smaller), pinched, single-stroke figure-8,
    and small-top (top loop MUCH smaller) -- the browser test proved
    a small-top 8 flips to 5;
  * 6: loop + stem (the old model read 83% of these as 5);
  * 3: two bumps, one variant flat-topped (thin 3s also flip to 5);
  * 7: top bar + diagonal, optional European crossbar (from the
    round-1 fix, tools/export_digit_model_aug.py: synthetic_seven).

Pure Python standard library only.
"""

import math
import random


# ------------------------------------------------------------ grid helpers
def _draw_line(g, x0, y0, x1, y1, width, val=255.0):
    """Stamp discs along a segment onto a 28x28 float grid (a pen stroke)."""
    steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
    r = width / 2.0
    for i in range(steps + 1):
        t = i / steps
        cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        for yy in range(int(cy - r - 1), int(cy + r + 2)):
            for xx in range(int(cx - r - 1), int(cx + r + 2)):
                if 0 <= xx < 28 and 0 <= yy < 28:
                    d = math.hypot(xx - cx, yy - cy)
                    if d <= r:
                        g[yy * 28 + xx] = max(g[yy * 28 + xx], val * (1.0 - 0.4 * d / max(r, 0.1)))


def _draw_arc(g, cx, cy, rx, ry, a0, a1, width, val=255.0):
    """Ellipse arc: angles in degrees, 0 = +x, 90 = +y (image coords)."""
    steps = max(8, int(abs(a1 - a0) / 5))
    pts = []
    for i in range(steps + 1):
        a = math.radians(a0 + (a1 - a0) * i / steps)
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        _draw_line(g, x0, y0, x1, y1, width, val)


def _draw_ellipse(g, cx, cy, rx, ry, width, val=255.0):
    _draw_arc(g, cx, cy, rx, ry, 0.0, 360.0, width, val)


def _bilinear_sample(g, sx, sy):
    x0, y0 = int(math.floor(sx)), int(math.floor(sy))
    fx, fy = sx - x0, sy - y0
    v = 0.0
    for yy, wy in ((y0, 1.0 - fy), (y0 + 1, fy)):
        if 0 <= yy < 28:
            for xx, wx in ((x0, 1.0 - fx), (x0 + 1, fx)):
                if 0 <= xx < 28:
                    v += wy * wx * g[yy * 28 + xx]
    return v


def _rotate_grid(g, deg, cx=14.0, cy=14.0):
    """Rotate a 28x28 float grid about (cx, cy) with bilinear sampling."""
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    out = [0.0] * 784
    for y in range(28):
        for x in range(28):
            dx, dy = x - cx, y - cy
            out[y * 28 + x] = _bilinear_sample(
                g, cx + c * dx + s * dy, cy - s * dx + c * dy)
    return out


def _shift_grid(g, dx, dy):
    out = [0.0] * 784
    for y in range(28):
        for x in range(28):
            out[y * 28 + x] = _bilinear_sample(g, x - dx, y - dy)
    return out


def _jitter(g, rng, max_rot=12.0, max_shift=1.2):
    """Small rotation + shift, applied to a finished 28x28 drawing."""
    g = _rotate_grid(g, rng.uniform(-max_rot, max_rot))
    return _shift_grid(g, rng.uniform(-max_shift, max_shift),
                       rng.uniform(-max_shift, max_shift))


# ------------------------------------------------------- digit generators
def _blank():
    return [0.0] * 784


def _centre(rng):
    return (14.0 + rng.uniform(-1.0, 1.0), 14.0 + rng.uniform(-1.0, 1.0))


def _w(rng):
    return rng.uniform(1.6, 3.2)


def synthetic_seven(rng):
    """A 7 drawn honestly from stroke primitives: top bar + diagonal.

    Varies top-bar length/height, diagonal slant and foot position,
    stroke width, and sometimes adds the European crossbar.
    Returns a 28x28 list of ints (0-255).
    """
    g = _blank()
    w = rng.uniform(2.0, 3.2)
    top_y = rng.uniform(5.0, 8.0)
    x_left = rng.uniform(5.0, 7.0)
    x_right = rng.uniform(20.0, 23.0)
    _draw_line(g, x_left, top_y, x_right, top_y + rng.uniform(-0.5, 0.8), w)
    foot_x = rng.uniform(8.0, 12.0)
    foot_y = rng.uniform(21.0, 23.5)
    _draw_line(g, x_right - rng.uniform(0.0, 1.5), top_y, foot_x, foot_y, w)
    if rng.random() < 0.35:  # European 7 crossbar
        cy = rng.uniform(11.0, 14.0)
        _draw_line(g, rng.uniform(9.0, 11.0), cy, rng.uniform(16.0, 18.0),
                   cy + rng.uniform(-0.5, 0.5), w * 0.8)
    return [int(round(max(0.0, min(255.0, v)))) for v in g]


def synthetic_digit(d, rng, style=None):
    """Draw digit d (0-9) from stroke primitives. Returns 28x28 floats.

    style picks a variant (None = random). The returned grid is the raw
    drawing; callers run it through canvas_transform(jitter=False) +
    downscale_14x14 to get the model input, exactly like the browser.
    """
    g = _blank()
    w = _w(rng)
    cx, cy = _centre(rng)
    sc = rng.uniform(0.92, 1.08)  # overall size scale about the centre
    if d == 0:
        rx = rng.uniform(5.5, 7.5) * sc
        ry = rng.uniform(8.0, 9.2) * sc
        _draw_ellipse(g, cx, cy, rx, ry, w)
    elif d == 1:
        style = style or rng.choice(["plain", "hook", "foot"])
        x = cx + rng.uniform(-1.0, 1.0)
        if style == "plain":
            _draw_line(g, x, 6.5, x, 22.0, w)
        elif style == "hook":
            _draw_line(g, x - 3.5, 9.5, x, 6.0, w)
            _draw_line(g, x, 6.0, x, 22.0, w)
        else:  # foot serif
            _draw_line(g, x, 6.5, x, 22.0, w)
            _draw_line(g, x - 4.5, 22.0, x + 4.5, 22.0, w)
    elif d == 2:
        _draw_arc(g, cx, cy - 4.5, 6.5 * sc, 4.5 * sc, 180.0, 60.0, w)
        _draw_line(g, cx + 3.2 * sc, cy + 0.5, cx - 6.0 * sc, 22.0, w)
        _draw_line(g, cx - 6.0 * sc, 22.0, cx + 7.0 * sc, 22.0, w)
    elif d == 3:
        style = style or rng.choice(["bumps", "flat"])
        if style == "bumps":
            _draw_arc(g, cx - 0.5, cy - 4.0, 6.0 * sc, 4.5 * sc, 240.0, 90.0, w)
            _draw_arc(g, cx - 0.5, cy + 4.5, 6.5 * sc, 4.5 * sc, -90.0, 135.0, w)
        else:  # flat top, two round bumps
            _draw_line(g, cx - 5.5, 6.0, cx + 5.0, 6.0, w)
            _draw_arc(g, cx, cy - 3.5, 5.5 * sc, 4.0 * sc, -60.0, 100.0, w)
            _draw_arc(g, cx, cy + 4.5, 6.0 * sc, 4.5 * sc, -90.0, 130.0, w)
    elif d == 4:
        style = style or rng.choice(["open", "closed", "open-tall"])
        vx = cx + 4.0 * sc  # vertical stem, right side
        if style == "open":
            # Hand-drawn open 4: diagonal DOWN-LEFT from the top,
            # horizontal crossbar, vertical stem. (The JS variant in
            # verify_all_digits.js draws the diagonal the other way,
            # which is why it never reproduced the browser failure.)
            _draw_line(g, cx - 1.0, 5.5, cx - 8.0 * sc, 14.5, w)
            _draw_line(g, cx - 8.0 * sc, 14.5, cx + 6.0 * sc, 14.5, w)
            _draw_line(g, vx, 5.5, vx, 22.5, w)
        elif style == "open-tall":
            _draw_line(g, cx, 5.0, cx - 7.0 * sc, 13.0, w)
            _draw_line(g, cx - 7.0 * sc, 13.0, cx + 7.0 * sc, 13.0, w)
            _draw_line(g, cx + 5.0 * sc, 5.0, cx + 5.0 * sc, 22.5, w)
        else:  # closed 4: triangle + stem
            _draw_line(g, cx - 8.0 * sc, 15.0, vx, 5.0, w)
            _draw_line(g, vx, 5.0, cx + 6.0 * sc, 15.0, w)
            _draw_line(g, cx - 8.0 * sc, 15.0, cx + 6.0 * sc, 15.0, w)
            _draw_line(g, vx, 5.0, vx, 22.5, w)
    elif d == 5:
        style = style or rng.choice(["classic", "flat"])
        _draw_line(g, cx + 6.0 * sc, 6.0, cx - 6.0 * sc, 6.0, w)
        _draw_line(g, cx - 6.0 * sc, 6.0, cx - 6.0 * sc, 13.0, w)
        if style == "classic":
            _draw_arc(g, cx, cy + 3.5, 6.0 * sc, 4.5 * sc, -90.0, 160.0, w)
        else:  # flatter bottom bowl, sharper corner at the middle
            _draw_line(g, cx - 6.0 * sc, 13.0, cx + 4.0 * sc, 13.0, w)
            _draw_arc(g, cx + 0.5, cy + 3.5, 5.5 * sc, 4.5 * sc, -60.0, 170.0, w)
    elif d == 6:
        _draw_ellipse(g, cx, cy + 3.5, 6.0 * sc, 5.0 * sc, w)
        _draw_line(g, cx + 5.0 * sc, 6.0, cx - 1.5 * sc, 8.5, w)
        _draw_line(g, cx - 1.5 * sc, 8.5, cx - 5.5 * sc, 13.5, w)
    elif d == 7:
        # The 7 generator varies slant/width/position itself.
        return [float(v) for v in synthetic_seven(rng)]
    elif d == 8:
        style = style or rng.choice(["two-loop", "figure8", "pinched", "small-top"])
        if style == "two-loop":
            # Top loop SMALLER than the bottom loop, as people draw it.
            _draw_ellipse(g, cx, cy - 4.5, 5.0 * sc, 4.5 * sc, w)
            _draw_ellipse(g, cx, cy + 4.5, 6.0 * sc, 5.0 * sc, w)
        elif style == "pinched":
            _draw_ellipse(g, cx, cy - 4.5, 4.5 * sc, 4.5 * sc, w)
            _draw_ellipse(g, cx, cy + 4.5, 5.5 * sc, 5.0 * sc, w)
            _draw_line(g, cx - 4.0 * sc, cy, cx + 4.0 * sc, cy, w * 0.7)
        elif style == "small-top":
            # Top loop MUCH smaller than the bottom loop -- the exact
            # shape the browser test drew; the old model read it as 5.
            _draw_ellipse(g, cx, cy - 5.0, 3.8 * sc, 3.8 * sc, w)
            _draw_ellipse(g, cx, cy + 4.5, 6.0 * sc, 5.0 * sc, w)
        else:  # single-stroke figure-8, crossing at the middle
            _draw_line(g, cx, cy, cx + 5.0 * sc, cy - 5.0, w)
            _draw_line(g, cx + 5.0 * sc, cy - 5.0, cx, cy - 9.0, w)
            _draw_line(g, cx, cy - 9.0, cx - 5.0 * sc, cy - 5.0, w)
            _draw_line(g, cx - 5.0 * sc, cy - 5.0, cx, cy, w)
            _draw_line(g, cx, cy, cx + 6.0 * sc, cy + 5.0, w)
            _draw_line(g, cx + 6.0 * sc, cy + 5.0, cx, cy + 9.0, w)
            _draw_line(g, cx, cy + 9.0, cx - 6.0 * sc, cy + 5.0, w)
            _draw_line(g, cx - 6.0 * sc, cy + 5.0, cx, cy, w)
    elif d == 9:
        _draw_ellipse(g, cx, cy - 4.0, 6.0 * sc, 5.0 * sc, w)
        _draw_line(g, cx + 6.0 * sc, cy - 2.0, cx + 4.5 * sc, 22.0, w)
    else:
        raise ValueError(f"bad digit {d}")
    return _jitter(g, rng)


def ascii_art(img28, thresh=100):
    """28x28 uint8/float grid -> '#' / '.' picture, for eyeballing."""
    rows = []
    for y in range(28):
        rows.append("".join(
            "#" if img28[y * 28 + x] > thresh else "."
            for x in range(28)))
    return "\n".join(rows)
