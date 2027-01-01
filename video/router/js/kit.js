/*
 * Memory-router film · the parts every chapter is built from.
 *
 * Same contract as the first explainer: a part is created once and then only
 * positioned, so any frame is a pure function of time and seeking is exact.
 * Everything here is plain SVG built with the shared helpers in ../js/core.js.
 */
(function () {
  'use strict';
  const N = window.NQV;
  const C = N.C;
  const K = (N.K = {});

  /**
   * A memory district: one memory category, drawn as a lit city block.
   * Origin is its centre. `set(opts)` takes { on, dim, status, pulse }.
   */
  K.district = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const w = o.w || 340;
    const h = o.h || 150;
    const col = o.color || C.cyan;
    const glow = N.el('rect', {
      x: -w / 2 - 8, y: -h / 2 - 8, width: w + 16, height: h + 16, rx: 24,
      fill: 'none', stroke: col, 'stroke-width': 7, filter: 'url(#glow)', opacity: 0,
    }, g);
    const body = N.rect(g, -w / 2, -h / 2, w, h, { r: 18, fill: 'rgba(13,21,48,0.94)', stroke: col, sw: 3 });
    // skyline of stored memories
    const bars = [];
    const cols = o.bars || 9;
    const bw = (w - 56) / cols;
    for (let i = 0; i < cols; i++) {
      const bh = 12 + ((i * 7 + cols) % 4) * 9;
      bars.push(N.el('rect', {
        x: -w / 2 + 28 + i * bw, y: h / 2 - 26 - bh, width: bw - 7, height: bh,
        rx: 4, fill: col, opacity: 0.72,
      }, g));
    }
    N.text(g, 0, -h / 2 + 46, o.name || '', { size: o.size || 30, anchor: 'middle', weight: 750 });
    if (o.kind) N.text(g, 0, -h / 2 + 80, o.kind, { size: 21, anchor: 'middle', fill: C.dim, weight: 600 });
    const status = N.text(g, 0, h / 2 + 42, '', { size: 23, anchor: 'middle', fill: C.dim, weight: 650 });
    g.glow = glow;
    g.body = body;
    g.bars = bars;
    g.status = status;
    g.color = col;
    g.w = w;
    g.h = h;
    /** `on` 0..1 lights the district, `dim` 0..1 puts it to sleep. */
    g.set = function (t, on, dim) {
      N.op(glow, (on || 0) * (0.55 + 0.45 * Math.sin(t * 4.2)));
      body.setAttribute('stroke', on > 0.1 ? col : C.line);
      body.setAttribute('stroke-opacity', (0.45 + 0.55 * (on || 0) - 0.25 * (dim || 0)).toFixed(2));
      bars.forEach(function (b, i) {
        N.op(b, 0.18 + 0.6 * (on || 0) * (0.6 + 0.4 * Math.sin(t * 3 + i)) + 0.22 * (1 - (dim || 0)));
      });
    };
    return g;
  };

  /**
   * The Core Router Memory, drawn as a lighthouse: a glowing core, two counter-
   * rotating rings of ticks and a sweeping beam. `set(t, opts)` takes
   * { sweep (radians), beam 0..1, scale, opacity, label }.
   */
  K.hub = function (parent, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const R = o.r || 150;
    N.el('circle', { cx: 0, cy: 0, r: R * 2.9, fill: 'url(#gCore)' }, g);
    const beam = N.el('path', {
      d: 'M0 0 L' + (R * 5.2) + ' -' + (R * 0.9) + ' A' + R * 5.3 + ' ' + R * 5.3 + ' 0 0 1 ' + R * 5.2 + ' ' + R * 0.9 + ' Z',
      fill: 'url(#gRouter)', opacity: 0.12, filter: 'url(#blur6)',
    }, g);
    const ringA = N.el('g', null, g);
    const ringB = N.el('g', null, g);
    for (let i = 0; i < 24; i++) {
      const a = (i / 24) * Math.PI * 2;
      N.el('rect', {
        x: R + 14, y: -3, width: i % 3 === 0 ? 26 : 14, height: 6, rx: 3,
        fill: i % 3 === 0 ? C.amber : C.cyan, opacity: i % 3 === 0 ? 0.9 : 0.45,
        transform: 'rotate(' + ((a * 180) / Math.PI).toFixed(2) + ')',
      }, ringA);
    }
    N.el('circle', { cx: 0, cy: 0, r: R + 58, fill: 'none', stroke: C.cyan, 'stroke-width': 2, 'stroke-dasharray': '6 22', opacity: 0.5 }, ringB);
    N.el('circle', { cx: 0, cy: 0, r: R, fill: 'rgba(8,14,34,0.9)', stroke: 'url(#gRouter)', 'stroke-width': 6, filter: 'url(#glow)' }, g);
    N.el('circle', { cx: 0, cy: 0, r: R - 26, fill: 'none', stroke: C.amber, 'stroke-width': 2, opacity: 0.35 }, g);
    const core = N.el('circle', { cx: 0, cy: 0, r: R * 0.42, fill: 'url(#gRouter)', filter: 'url(#bigGlow)' }, g);
    N.text(g, 0, -10, '🧭', { size: R * 0.62, anchor: 'middle' });
    const lab = N.text(g, 0, R * 0.46, o.label || N.L('核心路由记忆', 'Core Router Memory'), {
      size: 24, anchor: 'middle', fill: C.amber, weight: 800,
    });
    const bits = N.text(g, 0, R * 0.76, '3-bit · full KV', { size: 20, anchor: 'middle', fill: C.dim, mono: true });
    g.beam = beam;
    g.label = lab;
    g.bits = bits;
    g.set = function (t, p) {
      p = p || {};
      N.place(g, p.x === undefined ? 0 : p.x, p.y === undefined ? 0 : p.y, p.s === undefined ? 1 : p.s, 0, p.o);
      ringA.setAttribute('transform', 'rotate(' + ((t * 16) % 360).toFixed(2) + ')');
      ringB.setAttribute('transform', 'rotate(' + ((-t * 22) % 360).toFixed(2) + ')');
      core.setAttribute('r', (R * (0.38 + 0.06 * Math.sin(t * 3.1))).toFixed(1));
      N.op(beam, (p.beam || 0) * 0.5);
      beam.setAttribute('transform', 'rotate(' + (((p.sweep || 0) * 180) / Math.PI).toFixed(2) + ')');
    };
    return g;
  };

  /** A client config file card: app name, real config path, injected snippet. */
  K.fileCard = function (parent, o) {
    const g = N.el('g', null, parent);
    const w = o.w || 520;
    const h = o.h || 206;
    const col = o.color || C.violet;
    N.rect(g, 0, 0, w, h, { r: 16, fill: C.panel, stroke: col, sw: 3 });
    N.rect(g, 0, 0, w, 56, { r: 16, fill: 'rgba(167,139,250,0.10)', stroke: 'none', sw: 0 });
    N.text(g, 24, 38, o.icon + '  ' + o.name, { size: 28, weight: 750 });
    N.text(g, 24, 92, o.path, { size: 21, fill: C.dim, mono: true });
    const code = N.text(g, 24, 132, o.code, { size: 20, fill: C.cyan, mono: true, lh: 30 });
    const ok = N.chip(g, N.L('✓ 已注入', '✓ injected'), { size: 21, stroke: C.green, color: C.green, fill: 'rgba(52,211,153,0.12)' });
    N.place(ok, w - 86, 28, 1, 0, 0);
    g.code = code;
    g.ok = ok;
    g.w = w;
    g.h = h;
    return g;
  };

  /** A cost meter that fills upward. `set(p, text)` with p 0..1. */
  K.meter = function (parent, o) {
    const g = N.el('g', null, parent);
    const h = o.h || 300;
    const w = o.w || 86;
    const col = o.color || C.red;
    N.rect(g, -w / 2, -h, w, h, { r: 14, fill: 'rgba(13,21,48,0.9)', stroke: C.line, sw: 2 });
    const fill = N.el('rect', { x: -w / 2 + 6, y: -6, width: w - 12, height: 0, rx: 9, fill: col, opacity: 0.85 }, g);
    const val = N.text(g, 0, -h - 26, '', { size: 30, anchor: 'middle', fill: col, weight: 800, mono: true });
    N.text(g, 0, 46, o.label, { size: 25, anchor: 'middle', weight: 700 });
    N.text(g, 0, 80, o.sub || '', { size: 21, anchor: 'middle', fill: C.dim });
    g.set = function (p, label) {
      const hh = Math.max(0, (h - 12) * N.clamp(p, 0, 1));
      fill.setAttribute('height', hh.toFixed(1));
      fill.setAttribute('y', (-6 - hh).toFixed(1));
      val.textContent = label === undefined ? '' : label;
    };
    return g;
  };

  /** A guardrail gate: two posts and a barrier that lifts when it lets you through. */
  K.gate = function (parent, o) {
    const g = N.el('g', null, parent);
    const col = o.color || C.amber;
    const w = o.w || 150;
    N.el('rect', { x: -w / 2 - 12, y: -130, width: 16, height: 260, rx: 6, fill: '#1b2748', stroke: col, 'stroke-width': 2 }, g);
    N.el('rect', { x: w / 2 - 4, y: -130, width: 16, height: 260, rx: 6, fill: '#1b2748', stroke: col, 'stroke-width': 2 }, g);
    const barG = N.el('g', null, g);
    N.rect(barG, -w / 2, -22, w, 44, { r: 10, fill: 'rgba(251,191,36,0.16)', stroke: col, sw: 3 });
    for (let i = 0; i < 4; i++) {
      N.el('rect', { x: -w / 2 + 12 + i * (w / 4), y: -14, width: w / 8, height: 28, rx: 4, fill: col, opacity: 0.7 }, barG);
    }
    N.text(g, 0, 176, String(o.n), { size: 26, anchor: 'middle', fill: col, weight: 800, mono: true });
    const lab = N.text(g, 0, 218, o.label, { size: 22, anchor: 'middle', fill: C.ink, weight: 650, lh: 30 });
    g.bar = barG;
    g.lab = lab;
    /** open 0 = closed (blocking), 1 = lifted. */
    g.open = function (p) {
      N.place(barG, 0, -N.clamp(p, 0, 1) * 104, 1, 0, 1);
    };
    return g;
  };

  /** A window frame: chat session, terminal, studio panel. Origin = top-left. */
  K.win = function (parent, o) {
    const g = N.el('g', null, parent);
    const w = o.w || 520;
    const h = o.h || 320;
    N.rect(g, 0, 0, w, h, { r: 16, fill: 'rgba(10,17,40,0.96)', stroke: o.color || C.line, sw: 2.5 });
    N.rect(g, 0, 0, w, 46, { r: 16, fill: 'rgba(255,255,255,0.045)', stroke: 'none', sw: 0 });
    ['#fb7185', '#fbbf24', '#34d399'].forEach(function (c, i) {
      N.el('circle', { cx: 26 + i * 24, cy: 24, r: 7, fill: c, opacity: 0.8 }, g);
    });
    N.text(g, 104, 32, o.title || '', { size: 22, fill: C.dim, weight: 650 });
    g.w = w;
    g.h = h;
    return g;
  };

  /** One line of a chat log inside a window. `set(p)` types it in. */
  K.line = function (parent, x, y, str, o) {
    o = o || {};
    const t = N.text(parent, x, y, '', { size: o.size || 23, fill: o.fill || C.ink, mono: o.mono, weight: o.weight });
    t.set = function (p) {
      t.textContent = N.typed(str, p);
    };
    return t;
  };

  /** The task ticket an async memory call hands back. */
  K.ticket = function (parent, id) {
    const g = N.el('g', null, parent);
    N.rect(g, -170, -54, 340, 108, { r: 14, fill: 'rgba(251,191,36,0.10)', stroke: C.amber, sw: 3 });
    N.el('line', { x1: -170, y1: 6, x2: 170, y2: 6, stroke: C.amber, 'stroke-width': 2, 'stroke-dasharray': '7 7', opacity: 0.6 }, g);
    N.text(g, 0, -16, '🎫 ' + N.L('任务号', 'task id'), { size: 24, anchor: 'middle', fill: C.amber, weight: 750 });
    N.text(g, 0, 40, id, { size: 26, anchor: 'middle', mono: true, weight: 700 });
    return g;
  };

  /** A file-tree block of real repository paths. `set(p)` reveals lines in order. */
  K.tree = function (parent, rows, o) {
    o = o || {};
    const g = N.el('g', null, parent);
    const size = o.size || 26;
    const lh = o.lh || 44;
    const items = rows.map(function (r, i) {
      const rg = N.el('g', null, g);
      N.text(rg, 0, i * lh, r[0], { size: size, fill: r[2] || C.cyan, mono: true, weight: 600 });
      N.text(rg, o.gap || 420, i * lh, r[1], { size: size - 4, fill: C.dim });
      return rg;
    });
    g.items = items;
    g.set = function (t, t0, step) {
      items.forEach(function (it, i) {
        const p = N.seg(t, t0 + i * step, t0 + i * step + 0.3);
        N.place(it, (1 - p) * -26, 0, 1, 0, p);
      });
    };
    return g;
  };

  /** Dotted flight path used whenever a request travels across the picture. */
  K.wire = function (parent, d, color) {
    return N.el('path', {
      d: d, fill: 'none', stroke: color || C.cyan, 'stroke-width': 5,
      'stroke-linecap': 'round', filter: 'url(#glow)',
    }, parent);
  };

  /** A dot that rides a path. `set(p)` moves it, 0..1. */
  K.rider = function (parent, path, color, r) {
    const dot = N.el('circle', { r: r || 11, fill: color || C.cyan, filter: 'url(#glow)' }, parent);
    dot.set = function (p, vis) {
      let L = 0;
      try { L = path.getTotalLength(); } catch (e) { L = 0; }
      if (!L) { N.op(dot, 0); return; }
      const pt = path.getPointAtLength(L * N.clamp(p, 0, 1));
      dot.setAttribute('cx', pt.x.toFixed(1));
      dot.setAttribute('cy', pt.y.toFixed(1));
      N.op(dot, vis === undefined ? 1 : vis);
    };
    return dot;
  };
})();
