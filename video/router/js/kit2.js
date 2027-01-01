/*
 * Memory-router film · model-level primitives.
 *
 * Same contract as kit.js: built once, then only positioned, so every frame is a
 * pure function of time. These are the parts the hardcore chapters are made of —
 * synaptic slots, attention-mass charts, the layer stack with FA/GDN tags,
 * tensor-shape plates, VRAM gauges and code blocks.
 */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const K = N.K;

  /**
   * A field of synaptic slots. Origin = top-left of the grid.
   * `paint(fn)` where fn(i) -> [fill, opacity] (fill null = keep).
   */
  K.slots = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const cols = o.cols || 48;
    const rows = o.rows || 8;
    const cw = o.cw || 20;
    const ch = o.ch || 20;
    const gap = o.gap === undefined ? 4 : o.gap;
    const cells = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        cells.push(N.el('rect', {
          x: c * (cw + gap), y: r * (ch + gap), width: cw, height: ch,
          rx: Math.min(5, cw / 3), fill: C.faint, opacity: 0.3,
        }, g));
      }
    }
    g.cells = cells;
    g.cols = cols;
    g.rows = rows;
    g.w = cols * (cw + gap) - gap;
    g.h = rows * (ch + gap) - gap;
    g.paint = function (fn) {
      for (let i = 0; i < cells.length; i++) {
        const v = fn(i);
        if (!v) continue;
        if (v[0]) cells[i].setAttribute('fill', v[0]);
        N.op(cells[i], v[1] === undefined ? 1 : v[1]);
      }
    };
    return g;
  };

  /** Bar chart over n bins. Origin = baseline left. `set(fn, maxv)` with fn(i) -> value. */
  K.chart = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const n = o.n || 64;
    const w = o.w || 900;
    const h = o.h || 200;
    const bw = w / n;
    const bars = [];
    for (let i = 0; i < n; i++) {
      bars.push(N.el('rect', {
        x: i * bw, y: 0, width: Math.max(1.5, bw - 2), height: 0,
        rx: 2, fill: o.color || C.cyan, opacity: 0.9,
      }, g));
    }
    if (o.axis !== false) {
      N.el('line', { x1: 0, y1: 0, x2: w, y2: 0, stroke: C.line, 'stroke-width': 2 }, g);
    }
    g.bars = bars;
    g.w = w;
    g.h = h;
    g.n = n;
    g.set = function (fn, maxv, scale) {
      const m = maxv || 1;
      const s = scale === undefined ? 1 : N.clamp(scale, 0, 1);
      for (let i = 0; i < n; i++) {
        const v = Math.max(0, fn(i)) / m;
        const hh = N.clamp(v, 0, 1.08) * h * s;
        bars[i].setAttribute('height', hh.toFixed(1));
        bars[i].setAttribute('y', (-hh).toFixed(1));
      }
    };
    g.tint = function (fn) {
      for (let i = 0; i < n; i++) {
        const v = fn(i);
        if (v) bars[i].setAttribute('fill', v);
      }
    };
    return g;
  };

  /** A smooth curve over n samples. Origin = baseline left. `set(fn, maxv, p)`. */
  K.curve = function (parent, o) {
    o = o || {};
    const n = o.n || 96;
    const w = o.w || 900;
    const h = o.h || 180;
    const p = N.el('path', {
      d: 'M0 0', fill: 'none', stroke: o.color || C.amber,
      'stroke-width': o.sw || 4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
      'stroke-dasharray': o.dash,
    }, parent);
    p.w = w;
    p.h = h;
    p.set = function (fn, maxv, frac) {
      const m = maxv || 1;
      const upto = Math.max(2, Math.round(n * (frac === undefined ? 1 : N.clamp(frac, 0, 1))));
      let d = '';
      for (let i = 0; i < upto; i++) {
        const x = (i / (n - 1)) * w;
        const y = -N.clamp(fn(i) / m, 0, 1.08) * h;
        d += (i ? ' L' : 'M') + x.toFixed(1) + ' ' + y.toFixed(1);
      }
      p.setAttribute('d', d);
    };
    return p;
  };

  /**
   * The decoder stack with per-layer type. `tags` is an array of 'fa' | 'gdn'.
   * Origin = bottom-left. `light(fn)` where fn(i) -> 0..1 glow.
   */
  K.lstack = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const tags = o.tags || [];
    const w = o.w || 300;
    const h = o.h || 22;
    const gap = o.gap === undefined ? 7 : o.gap;
    const layers = [];
    tags.forEach(function (tag, i) {
      const y = -i * (h + gap);
      const lg = N.el('g', { transform: 'translate(0 ' + y + ')' }, g);
      const col = tag === 'gdn' ? C.violet : C.cyan;
      const base = N.rect(lg, 0, -h, w, h, { r: 6, fill: '#101a38', stroke: C.line, sw: 1.6 });
      const fill = N.rect(lg, 0, -h, w, h, { r: 6, fill: col, stroke: 'none', sw: 0 });
      N.op(fill, 0);
      const mark = N.text(lg, -14, -h / 2 + 7, tag === 'gdn' ? 'GDN' : 'FA', {
        size: 15, anchor: 'end', fill: col, mono: true, weight: 700,
      });
      const slot = N.rect(lg, w + 16, -h, o.slotW || 0, h, { r: 5, fill: col, stroke: 'none', sw: 0 });
      N.op(slot, 0);
      layers.push({ g: lg, base: base, fill: fill, mark: mark, slot: slot, tag: tag, col: col, y: y - h / 2 });
    });
    g.layers = layers;
    g.w = w;
    g.lh = h + gap;
    g.light = function (fn) {
      layers.forEach(function (L, i) {
        const v = fn(i, L) || 0;
        N.op(L.fill, 0.18 + 0.62 * N.clamp(v, 0, 1));
        L.base.setAttribute('stroke', v > 0.35 ? L.col : C.line);
        N.op(L.mark, 0.35 + 0.65 * N.clamp(v, 0, 1));
      });
    };
    return g;
  };

  /** A horizontal gauge. Origin = left end of the track. `set(p, label)`. */
  K.gauge = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 420;
    const h = o.h || 30;
    const col = o.color || C.green;
    N.rect(g, 0, -h / 2, w, h, { r: h / 2, fill: 'rgba(13,21,48,0.92)', stroke: C.line, sw: 2 });
    const fill = N.el('rect', { x: 3, y: -h / 2 + 3, width: 0, height: h - 6, rx: (h - 6) / 2, fill: col, opacity: 0.9 }, g);
    if (o.label) N.text(g, 0, -h / 2 - 16, o.label, { size: o.size || 23, fill: C.dim, weight: 650 });
    const val = N.text(g, w + 18, h / 2 - 9, '', { size: o.size || 24, fill: col, mono: true, weight: 750 });
    g.set = function (p, label) {
      fill.setAttribute('width', Math.max(0, (w - 6) * N.clamp(p, 0, 1)).toFixed(1));
      val.textContent = label === undefined ? '' : label;
    };
    g.fillRect = fill;
    g.w = w;
    return g;
  };

  /** A tensor-shape plate: name on top, dims in boxes. Origin = centre. */
  K.tensor = function (parent, name, dims, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const col = o.color || C.cyan;
    const bw = o.bw || 128;
    const bh = o.bh || 54;
    const gap = 10;
    const totW = dims.length * bw + (dims.length - 1) * gap;
    N.text(g, -totW / 2, -bh / 2 - 22, name, { size: o.size || 25, fill: col, mono: true, weight: 750 });
    dims.forEach(function (d, i) {
      const x = -totW / 2 + i * (bw + gap);
      N.rect(g, x, -bh / 2, bw, bh, { r: 9, fill: 'rgba(13,21,48,0.92)', stroke: col, sw: 2 });
      N.text(g, x + bw / 2, 9, d, { size: 24, anchor: 'middle', mono: true, weight: 700 });
    });
    if (o.note) N.text(g, -totW / 2, bh / 2 + 34, o.note, { size: 21, fill: C.dim });
    g.w = totW;
    return g;
  };

  /** A code block panel. `reveal(t, t0, step)` types lines in order. */
  K.code = function (parent, lines, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const size = o.size || 23;
    const lh = o.lh || 36;
    const w = o.w || 640;
    const h = o.h || lines.length * lh + 52;
    N.rect(g, 0, 0, w, h, { r: 14, fill: 'rgba(6,11,26,0.95)', stroke: o.stroke || C.line, sw: 2 });
    if (o.title) {
      N.rect(g, 0, 0, w, 40, { r: 14, fill: 'rgba(255,255,255,0.04)', stroke: 'none', sw: 0 });
      N.text(g, 18, 28, o.title, { size: 20, fill: C.dim, mono: true, weight: 650 });
    }
    const top = o.title ? 70 : 38;
    const rows = lines.map(function (ln, i) {
      return N.text(g, 20, top + i * lh, '', { size: size, fill: ln[1] || C.ink, mono: true, weight: 600 });
    });
    g.rows = rows;
    g.w = w;
    g.h = h;
    g.reveal = function (t, t0, step) {
      rows.forEach(function (r, i) {
        r.textContent = N.typed(lines[i][0], N.seg(t, t0 + i * step, t0 + i * step + 0.34));
      });
    };
    return g;
  };

  /** A labelled square tile used for caches, tiers and pages. Origin = centre. */
  K.tile = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 190;
    const h = o.h || 96;
    const col = o.color || C.cyan;
    const body = N.rect(g, -w / 2, -h / 2, w, h, {
      r: 12, fill: o.fill || 'rgba(13,21,48,0.94)', stroke: col, sw: o.sw || 2.5,
    });
    const t1 = N.text(g, 0, o.sub ? -6 : 9, o.name || '', {
      size: o.size || 24, anchor: 'middle', mono: o.mono !== false, weight: 720, fill: o.color2 || C.ink,
    });
    const t2 = o.sub ? N.text(g, 0, 28, o.sub, { size: 19, anchor: 'middle', fill: C.dim, weight: 600 }) : null;
    g.body = body;
    g.name = t1;
    g.sub = t2;
    g.w = w;
    g.h = h;
    return g;
  };

  /** A big red cross drawn over its parent's content. `set(p)` draws it. */
  K.cross = function (parent, r, color) {
    const g = N.el('g', null, parent);
    const a = N.el('path', { d: 'M' + -r + ' ' + -r + ' L' + r + ' ' + r, stroke: color || C.red, 'stroke-width': 9, 'stroke-linecap': 'round', fill: 'none' }, g);
    const b = N.el('path', { d: 'M' + r + ' ' + -r + ' L' + -r + ' ' + r, stroke: color || C.red, 'stroke-width': 9, 'stroke-linecap': 'round', fill: 'none' }, g);
    g.set = function (p) {
      N.drawTo(a, N.clamp(p * 2, 0, 1), r * 2.9);
      N.drawTo(b, N.clamp(p * 2 - 1, 0, 1), r * 2.9);
      N.op(g, p > 0.01 ? 1 : 0);
    };
    return g;
  };

  /** A formula plate: one line of maths in mono, with an optional verdict chip. */
  K.formula = function (parent, str, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const size = o.size || 30;
    const w = o.w || Array.from(str).length * size * 0.6 + 56;
    const h = o.h || size + 36;
    N.rect(g, -w / 2, -h / 2, w, h, {
      r: 12, fill: 'rgba(8,14,34,0.94)', stroke: o.color || C.amber, sw: 2.5,
    });
    const tx = N.text(g, 0, size * 0.36, str, { size: size, anchor: 'middle', mono: true, weight: 700, fill: o.ink || C.ink });
    g.textNode = tx;
    g.w = w;
    g.h = h;
    return g;
  };
})();
