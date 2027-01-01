/*
 * Vertical cut · drawing primitives.
 *
 * Same contract as the other films' kits: every part is built once and then only
 * positioned, so each frame stays a pure function of time.
 *
 * The canvas is 1080 × 1920. The layout rules this kit assumes:
 *   x  56 … 1024   full width
 *   y 200 … 1520   content (above it: chapter chip + source tag; below it: captions)
 *   x  96          the pipeline rail — every chapter is one station on it
 */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const K = (N.K = N.K || {});

  N.VW = 1080;
  N.VH = 1920;
  /** Horizontal centre of the content column (right of the rail). */
  N.CX = 600;

  // ------------------------------------------------------------------ the rail
  /**
   * The pipeline spine down the left edge: one station per chapter.
   * `set(i, p)` lights station i (p 0..1) and dims the rest; stations before i
   * stay lit but small, so the viewer always sees how far along the request is.
   */
  K.rail = function (parent, n, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const x = o.x === undefined ? 96 : o.x;
    const y0 = o.y0 === undefined ? 300 : o.y0;
    const y1 = o.y1 === undefined ? 1420 : o.y1;
    const step = (y1 - y0) / Math.max(1, n - 1);
    N.el('line', { x1: x, y1: y0, x2: x, y2: y1, stroke: C.line, 'stroke-width': 3, 'stroke-linecap': 'round' }, g);
    const run = N.el('line', {
      x1: x, y1: y0, x2: x, y2: y0, stroke: C.amber, 'stroke-width': 5,
      'stroke-linecap': 'round', opacity: 0.85,
    }, g);
    const dots = [];
    for (let i = 0; i < n; i++) {
      const d = N.el('circle', { cx: x, cy: y0 + i * step, r: 7, fill: C.faint }, g);
      dots.push(d);
    }
    g.dots = dots;
    g.x = x;
    g.yAt = function (i) { return y0 + i * step; };
    g.set = function (i, p) {
      run.setAttribute('y2', (y0 + (i + N.clamp(p, 0, 1)) * step).toFixed(1));
      dots.forEach(function (d, k) {
        const done = k < i;
        const here = k === i;
        d.setAttribute('r', (here ? 9 + 5 * N.clamp(p, 0, 1) : done ? 7 : 5.5).toFixed(1));
        d.setAttribute('fill', here ? C.amber : done ? C.cyan : C.faint);
        N.op(d, here ? 1 : done ? 0.8 : 0.35);
      });
    };
    return g;
  };

  // ------------------------------------------------------------------ panels
  /** A titled card. Origin = top-left. */
  K.card = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 840;
    const h = o.h || 260;
    const col = o.color || C.cyan;
    const body = N.rect(g, 0, 0, w, h, {
      r: 20, fill: o.fill || 'rgba(10,17,40,0.92)', stroke: col, sw: o.sw || 2.6,
    });
    if (o.title) N.text(g, 28, 54, o.title, { size: o.ts || 32, fill: col, weight: 780 });
    if (o.sub) N.text(g, 28, o.title ? 94 : 54, o.sub, { size: o.ss || 24, fill: C.dim, mono: o.subMono !== false, weight: 600 });
    g.body = body;
    g.w = w;
    g.h = h;
    return g;
  };

  /**
   * One step box in the vertical flow. Origin = centre.
   * `tone(col)` recolours it when the step fires.
   */
  K.step = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 700;
    const h = o.h || 110;
    const col = o.color || C.cyan;
    const body = N.rect(g, -w / 2, -h / 2, w, h, {
      r: 16, fill: o.fill || 'rgba(10,17,40,0.94)', stroke: col, sw: o.sw || 2.6,
    });
    const name = N.text(g, o.center ? 0 : -w / 2 + 26, o.sub ? -8 : 11, o.name || '', {
      size: o.size || 30, anchor: o.center ? 'middle' : 'start', fill: o.ink || C.ink, weight: 740, mono: o.mono,
    });
    const sub = o.sub
      ? N.text(g, o.center ? 0 : -w / 2 + 26, 32, o.sub, {
        size: o.ssize || 22, anchor: o.center ? 'middle' : 'start', fill: C.dim, weight: 600, mono: o.subMono,
      })
      : null;
    const badge = o.badge
      ? N.text(g, w / 2 - 26, 11, o.badge, { size: o.bsize || 24, anchor: 'end', fill: col, mono: true, weight: 740 })
      : null;
    g.body = body;
    g.name = name;
    g.sub = sub;
    g.badge = badge;
    g.w = w;
    g.h = h;
    g.tone = function (c) {
      body.setAttribute('stroke', c);
      if (badge) badge.setAttribute('fill', c);
    };
    return g;
  };

  /** A downward connector between two steps. `set(p)` draws it. */
  K.link = function (parent, x, y1, y2, o) {
    o = o || {};
    const p = N.el('path', {
      d: 'M' + x + ' ' + y1 + ' L' + (x + 0.01) + ' ' + y2,
      stroke: o.color || C.faint, 'stroke-width': o.sw || 4, fill: 'none',
      'stroke-linecap': 'round', 'marker-end': o.head === false ? undefined : 'url(#arrowHead)',
      opacity: 0,
    }, parent);
    p.len = Math.abs(y2 - y1);
    p.set = function (q) {
      N.op(p, q > 0.01 ? 1 : 0);
      N.drawTo(p, q, p.len);
    };
    return p;
  };

  // ------------------------------------------------------------------ slots & charts
  /** A field of synaptic slots. Origin = top-left. `paint(fn)`, fn(i) -> [fill, opacity]. */
  K.slots = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const cols = o.cols || 32;
    const rows = o.rows || 6;
    const cw = o.cw || 22;
    const ch = o.ch || 22;
    const gap = o.gap === undefined ? 5 : o.gap;
    const cells = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        cells.push(N.el('rect', {
          x: c * (cw + gap), y: r * (ch + gap), width: cw, height: ch,
          rx: Math.min(6, cw / 3), fill: C.faint, opacity: 0.3,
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

  /** Bar chart over n bins. Origin = baseline left. `set(fn, maxv, scale)`. */
  K.chart = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const n = o.n || 48;
    const w = o.w || 800;
    const h = o.h || 240;
    const bw = w / n;
    const bars = [];
    for (let i = 0; i < n; i++) {
      bars.push(N.el('rect', {
        x: i * bw, y: 0, width: Math.max(2, bw - 3), height: 0, rx: 2,
        fill: o.color || C.cyan, opacity: 0.9,
      }, g));
    }
    if (o.axis !== false) N.el('line', { x1: 0, y1: 0, x2: w, y2: 0, stroke: C.line, 'stroke-width': 2 }, g);
    g.bars = bars;
    g.w = w;
    g.h = h;
    g.n = n;
    g.set = function (fn, maxv, scale) {
      const m = maxv || 1;
      const s = scale === undefined ? 1 : N.clamp(scale, 0, 1);
      for (let i = 0; i < n; i++) {
        const hh = N.clamp(Math.max(0, fn(i)) / m, 0, 1.08) * h * s;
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

  /** A smooth curve over n samples. Origin = baseline left. `set(fn, maxv, frac)`. */
  K.curve = function (parent, o) {
    o = o || {};
    const n = o.n || 72;
    const w = o.w || 800;
    const h = o.h || 200;
    const p = N.el('path', {
      d: 'M0 0', fill: 'none', stroke: o.color || C.amber, 'stroke-width': o.sw || 5,
      'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'stroke-dasharray': o.dash,
    }, parent);
    p.w = w;
    p.h = h;
    p.set = function (fn, maxv, frac) {
      const m = maxv || 1;
      const upto = Math.max(2, Math.round(n * (frac === undefined ? 1 : N.clamp(frac, 0, 1))));
      let d = '';
      for (let i = 0; i < upto; i++) {
        d += (i ? ' L' : 'M') + ((i / (n - 1)) * w).toFixed(1) + ' ' + (-N.clamp(fn(i) / m, 0, 1.08) * h).toFixed(1);
      }
      p.setAttribute('d', d);
    };
    return p;
  };

  /**
   * The decoder stack, drawn as a WIDE bar per layer (portrait reads better
   * with a short, wide stack). `tags` is 'fa' | 'gdn'. Origin = bottom-left.
   */
  K.lstack = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const tags = o.tags || [];
    const w = o.w || 620;
    const h = o.h || 20;
    const gap = o.gap === undefined ? 5 : o.gap;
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
      layers.push({ g: lg, base: base, fill: fill, mark: mark, tag: tag, col: col, y: y - h / 2 });
    });
    g.layers = layers;
    g.w = w;
    g.lh = h + gap;
    g.light = function (fn) {
      layers.forEach(function (L, i) {
        const v = N.clamp(fn(i, L) || 0, 0, 1);
        N.op(L.fill, 0.18 + 0.62 * v);
        L.base.setAttribute('stroke', v > 0.35 ? L.col : C.line);
        N.op(L.mark, 0.35 + 0.65 * v);
      });
    };
    return g;
  };

  /** A horizontal gauge. Origin = left end of the track. `set(p, label)`. */
  K.gauge = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 600;
    const h = o.h || 36;
    const col = o.color || C.green;
    N.rect(g, 0, -h / 2, w, h, { r: h / 2, fill: 'rgba(13,21,48,0.92)', stroke: C.line, sw: 2 });
    const fill = N.el('rect', { x: 3, y: -h / 2 + 3, width: 0, height: h - 6, rx: (h - 6) / 2, fill: col, opacity: 0.9 }, g);
    if (o.label) N.text(g, 0, -h / 2 - 18, o.label, { size: o.size || 25, fill: C.dim, weight: 680 });
    const val = N.text(g, w + 20, h / 2 - 10, '', { size: o.size || 26, fill: col, mono: true, weight: 760 });
    g.set = function (p, label) {
      fill.setAttribute('width', Math.max(0, (w - 6) * N.clamp(p, 0, 1)).toFixed(1));
      val.textContent = label === undefined ? '' : label;
    };
    g.fillRect = fill;
    g.valNode = val;
    g.w = w;
    return g;
  };

  /** A labelled tile. Origin = centre. */
  K.tile = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 230;
    const h = o.h || 110;
    const col = o.color || C.cyan;
    const body = N.rect(g, -w / 2, -h / 2, w, h, {
      r: 14, fill: o.fill || 'rgba(13,21,48,0.94)', stroke: col, sw: o.sw || 2.6,
    });
    const t1 = N.text(g, 0, o.sub ? -6 : 11, o.name || '', {
      size: o.size || 27, anchor: 'middle', mono: o.mono !== false, weight: 740, fill: o.color2 || C.ink,
    });
    const t2 = o.sub ? N.text(g, 0, 32, o.sub, { size: o.ssize || 21, anchor: 'middle', fill: C.dim, weight: 620 }) : null;
    g.body = body;
    g.name = t1;
    g.sub = t2;
    g.w = w;
    g.h = h;
    return g;
  };

  /** One line of maths on a plate. Origin = centre. */
  K.formula = function (parent, str, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const size = o.size || 32;
    const w = o.w || Array.from(str).length * size * 0.6 + 60;
    const h = o.h || size + 38;
    N.rect(g, -w / 2, -h / 2, w, h, { r: 14, fill: 'rgba(8,14,34,0.94)', stroke: o.color || C.amber, sw: 2.6 });
    const tx = N.text(g, 0, size * 0.36, str, { size: size, anchor: 'middle', mono: true, weight: 720, fill: o.ink || C.ink });
    g.textNode = tx;
    g.w = w;
    g.h = h;
    return g;
  };

  /** A red cross, drawn on. `set(p)`. Origin = centre. */
  K.cross = function (parent, r, color) {
    const g = N.el('g', null, parent);
    const a = N.el('path', { d: 'M' + -r + ' ' + -r + ' L' + r + ' ' + r, stroke: color || C.red, 'stroke-width': 10, 'stroke-linecap': 'round', fill: 'none' }, g);
    const b = N.el('path', { d: 'M' + r + ' ' + -r + ' L' + -r + ' ' + r, stroke: color || C.red, 'stroke-width': 10, 'stroke-linecap': 'round', fill: 'none' }, g);
    g.set = function (p) {
      N.drawTo(a, N.clamp(p * 2, 0, 1), r * 2.9);
      N.drawTo(b, N.clamp(p * 2 - 1, 0, 1), r * 2.9);
      N.op(g, p > 0.01 ? 1 : 0);
    };
    return g;
  };

  /**
   * The only "code" this cut shows: a small plate of at most four short lines.
   * `reveal(t, t0, step)` types them in order.
   */
  K.lines = function (parent, rows, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const size = o.size || 26;
    const lh = o.lh || 42;
    const w = o.w || 720;
    const h = rows.length * lh + (o.title ? 76 : 44);
    N.rect(g, 0, 0, w, h, { r: 16, fill: 'rgba(6,11,26,0.95)', stroke: o.stroke || C.line, sw: 2.2 });
    if (o.title) {
      N.rect(g, 0, 0, w, 46, { r: 16, fill: 'rgba(255,255,255,0.04)', stroke: 'none', sw: 0 });
      N.text(g, 22, 32, o.title, { size: 22, fill: C.dim, mono: true, weight: 660 });
    }
    const top = o.title ? 82 : 44;
    const els = rows.map(function (ln, i) {
      return N.text(g, 24, top + i * lh, '', { size: size, fill: ln[1] || C.ink, mono: true, weight: 620 });
    });
    g.w = w;
    g.h = h;
    g.reveal = function (t, t0, step) {
      els.forEach(function (e, i) {
        e.textContent = N.typed(rows[i][0], N.seg(t, t0 + i * step, t0 + i * step + 0.3));
      });
    };
    return g;
  };

  /** A big headline, centred, with an optional kicker above it. Origin = centre. */
  K.headline = function (parent, str, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    if (o.kicker) N.text(g, 0, -o.size * 0.95, o.kicker, { size: o.ksize || 26, anchor: 'middle', fill: o.kcolor || C.amber, weight: 700, ls: 2 });
    N.text(g, 0, 0, str, { size: o.size || 54, anchor: 'middle', fill: o.fill || C.ink, weight: 820, lh: o.lh || Math.round((o.size || 54) * 1.28) });
    return g;
  };
})();
