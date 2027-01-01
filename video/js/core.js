/*
 * NeuroQwen explainer video · core helpers.
 *
 * Every scene is a pure function of time: `build(g)` creates its SVG once and
 * returns `update(t)`, which positions everything for local time `t` (seconds).
 * Nothing animates on its own, so seeking, pausing and frame-by-frame capture
 * always show exactly the same picture for the same time.
 */
(function () {
  'use strict';

  const NS = 'http://www.w3.org/2000/svg';
  const NQV = (window.NQV = window.NQV || {});
  NQV.scenes = NQV.scenes || [];
  NQV.lang = 'zh';

  NQV.C = {
    bg: '#060a17',
    panel: '#0d1530',
    panel2: '#121d3f',
    line: '#26365f',
    ink: '#eaf0ff',
    dim: '#8d9cc2',
    faint: '#4a5a85',
    cyan: '#38e1ff',
    violet: '#a78bfa',
    amber: '#fbbf24',
    green: '#34d399',
    red: '#fb7185',
    pink: '#f472b6',
    blue: '#60a5fa',
  };

  // Owner colours for memory chunks (#1, #2 …) used across scenes.
  NQV.OWNER = ['#38e1ff', '#a78bfa', '#34d399', '#fbbf24', '#f472b6', '#60a5fa', '#fb923c', '#2dd4bf'];

  NQV.register = function (scene) {
    NQV.scenes.push(scene);
  };

  NQV.L = function (zh, en) {
    return NQV.lang === 'en' ? en : zh;
  };

  // ------------------------------------------------------------------ math
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  NQV.clamp = clamp;
  NQV.lerp = (a, b, p) => a + (b - a) * p;
  /** Progress of `t` through [a, b], clamped to 0..1. */
  NQV.seg = (t, a, b) => (b <= a ? (t >= b ? 1 : 0) : clamp((t - a) / (b - a), 0, 1));
  /** Opacity envelope: fade in over [a, a+fi], fade out over [b-fo, b]. */
  NQV.env = (t, a, b, fi = 0.5, fo = 0.5) => Math.min(NQV.seg(t, a, a + fi), 1 - NQV.seg(t, b - fo, b));
  NQV.ease = {
    in: (p) => p * p * p,
    out: (p) => 1 - Math.pow(1 - p, 3),
    inOut: (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2),
    back: (p) => {
      const c1 = 1.70158;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(p - 1, 3) + c1 * Math.pow(p - 1, 2);
    },
    elastic: (p) => {
      if (p === 0 || p === 1) return p;
      return Math.pow(2, -10 * p) * Math.sin((p * 10 - 0.75) * ((2 * Math.PI) / 3)) + 1;
    },
  };
  /** Smooth 0→1 pulse peaking at `c` with half-width `w`. */
  NQV.pulse = (t, c, w) => {
    const d = Math.abs(t - c) / w;
    return d >= 1 ? 0 : 0.5 + 0.5 * Math.cos(d * Math.PI);
  };
  /** Deterministic PRNG (mulberry32) so layouts are identical on every load. */
  NQV.rng = function (seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  /** Typewriter: the first `p` share of `str`. */
  NQV.typed = (str, p) => Array.from(str).slice(0, Math.floor(Array.from(str).length * clamp(p, 0, 1))).join('');

  // ------------------------------------------------------------------ SVG
  NQV.el = function (tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (attrs[k] === undefined || attrs[k] === null) continue;
        if (k === 'text') n.textContent = attrs[k];
        else if (k === 'cls') n.setAttribute('class', attrs[k]);
        else n.setAttribute(k, attrs[k]);
      }
    }
    if (parent) parent.appendChild(n);
    return n;
  };

  NQV.op = function (node, o) {
    node.setAttribute('opacity', clamp(o, 0, 1).toFixed(3));
  };

  /** Place a node: translate(x,y) rotate(r) scale(s), optional opacity. */
  NQV.place = function (node, x, y, s, r, o) {
    const sc = s === undefined ? 1 : s;
    const rot = r || 0;
    node.setAttribute(
      'transform',
      'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ')' +
        (rot ? ' rotate(' + rot.toFixed(2) + ')' : '') +
        (sc !== 1 ? ' scale(' + Math.max(0.0001, sc).toFixed(4) + ')' : '')
    );
    if (o !== undefined) NQV.op(node, o);
  };

  /** Text (supports '\n' line breaks). Options: size, fill, anchor, weight, mono, lh, cls, opacity. */
  NQV.text = function (parent, x, y, str, o) {
    o = o || {};
    const size = o.size || 32;
    const t = NQV.el(
      'text',
      {
        x: x,
        y: y,
        'font-size': size,
        fill: o.fill || NQV.C.ink,
        'text-anchor': o.anchor || 'start',
        'font-weight': o.weight || 500,
        cls: (o.mono ? 'mono' : 'sans') + (o.cls ? ' ' + o.cls : ''),
        opacity: o.opacity,
        'letter-spacing': o.ls,
      },
      parent
    );
    const lines = String(str).split('\n');
    if (lines.length === 1) {
      t.textContent = lines[0];
    } else {
      lines.forEach(function (ln, i) {
        NQV.el('tspan', { x: x, dy: i === 0 ? 0 : o.lh || Math.round(size * 1.32), text: ln }, t);
      });
    }
    return t;
  };

  /** Rounded panel. Returns the rect. */
  NQV.rect = function (parent, x, y, w, h, o) {
    o = o || {};
    return NQV.el(
      'rect',
      {
        x: x,
        y: y,
        width: w,
        height: h,
        rx: o.r === undefined ? 18 : o.r,
        fill: o.fill || NQV.C.panel,
        stroke: o.stroke || NQV.C.line,
        'stroke-width': o.sw === undefined ? 2 : o.sw,
        filter: o.glow ? 'url(#glow)' : undefined,
        opacity: o.opacity,
      },
      parent
    );
  };

  /** A pill-shaped label chip centred on (0,0) inside its own group. */
  NQV.chip = function (parent, label, o) {
    o = o || {};
    const g = NQV.el('g', null, parent);
    const size = o.size || 30;
    const textW = o.mono ? Array.from(label).length * size * 0.61 : NQV.measure(label, size);
    const w = o.w || Math.max(120, textW + 56);
    const h = o.h || size + 30;
    NQV.rect(g, -w / 2, -h / 2, w, h, {
      r: h / 2,
      fill: o.fill || NQV.C.panel2,
      stroke: o.stroke || NQV.C.cyan,
      sw: o.sw || 2.5,
      glow: o.glow,
    });
    NQV.text(g, 0, size * 0.36, label, { size: size, anchor: 'middle', fill: o.color || NQV.C.ink, weight: o.weight || 650, mono: o.mono });
    g.w = w;
    g.h = h;
    return g;
  };

  /** Rough text width for layout (CJK ≈ 1em, Latin ≈ 0.56em). */
  NQV.measure = function (str, size) {
    let w = 0;
    for (const ch of String(str)) w += /[⺀-鿿＀-￯　-〿]/.test(ch) ? size : /[A-Z0-9]/.test(ch) ? size * 0.64 : size * 0.54;
    return w;
  };

  /** Speech bubble whose tail points down-left from its bottom edge. Group origin = bubble top-left. */
  NQV.bubble = function (parent, label, o) {
    o = o || {};
    const g = NQV.el('g', null, parent);
    const w = o.w || 460;
    const h = o.h || 140;
    const tail = o.tail === undefined ? 70 : o.tail;
    NQV.el(
      'path',
      {
        d:
          'M18 0 H' + (w - 18) + ' Q' + w + ' 0 ' + w + ' 18 V' + (h - 18) + ' Q' + w + ' ' + h + ' ' + (w - 18) + ' ' + h +
          ' H' + (tail + 46) + ' L' + (tail - 10) + ' ' + (h + 46) + ' L' + (tail + 8) + ' ' + h +
          ' H18 Q0 ' + h + ' 0 ' + (h - 18) + ' V18 Q0 0 18 0 Z',
        fill: o.fill || '#f8fbff',
        stroke: o.stroke || 'none',
      },
      g
    );
    const tx = NQV.text(g, w / 2, o.ty || h / 2 - ((String(label).split('\n').length - 1) * (o.size || 34) * 0.66) + (o.size || 34) * 0.36, label, {
      size: o.size || 34,
      anchor: 'middle',
      fill: o.color || '#0b1020',
      weight: 700,
      lh: Math.round((o.size || 34) * 1.32),
    });
    g.textNode = tx;
    return g;
  };

  /** Arrow line from (x1,y1) to (x2,y2). Returns the path; animate with `NQV.drawTo`. */
  NQV.arrow = function (parent, x1, y1, x2, y2, o) {
    o = o || {};
    const p = NQV.el(
      'path',
      {
        d: 'M' + x1 + ' ' + y1 + ' L' + x2 + ' ' + y2,
        stroke: o.color || NQV.C.dim,
        'stroke-width': o.sw || 4,
        fill: 'none',
        'stroke-linecap': 'round',
        'marker-end': o.head === false ? undefined : 'url(#arrowHead)',
        'stroke-dasharray': o.dash,
      },
      parent
    );
    p.len = Math.hypot(x2 - x1, y2 - y1);
    return p;
  };

  /** Reveal a path progressively (p 0..1) using stroke-dash. */
  NQV.drawTo = function (path, p, len) {
    let L = len || path.len || 0;
    try {
      L = Math.max(L, path.getTotalLength());
    } catch (e) {
      L = L || 1000;
    }
    L = Math.ceil(L) + 2;
    path.setAttribute('stroke-dasharray', L + ' ' + L);
    path.setAttribute('stroke-dashoffset', (L * (1 - clamp(p, 0, 1))).toFixed(1));
  };

  // ------------------------------------------------------------------ mascot
  /**
   * "Q", the little brain mascot. `brain.set(x, y, scale, opts)` with
   * opts: { t, look: [dx, dy], mood: 'happy' | 'think' | 'wow' | 'sad', glow }.
   */
  NQV.makeBrain = function (parent) {
    const g = NQV.el('g', null, parent);
    const halo = NQV.el('circle', { cx: 0, cy: 0, r: 190, fill: 'url(#gHalo)' }, g);
    const body = NQV.el('g', { filter: 'url(#softGlow)' }, g);
    const lobes = [
      [-70, -40, 92],
      [40, -62, 96],
      [100, 10, 80],
      [-100, 30, 74],
      [0, 40, 100],
    ];
    lobes.forEach(function (l) {
      NQV.el('circle', { cx: l[0], cy: l[1], r: l[2], fill: 'url(#gBrain)' }, body);
    });
    const folds = NQV.el('g', { stroke: 'rgba(255,255,255,0.35)', 'stroke-width': 7, fill: 'none', 'stroke-linecap': 'round' }, g);
    [
      'M-120 -20 q30 -40 70 -20 t70 -10',
      'M-30 -110 q20 30 0 60',
      'M60 -120 q-10 40 20 60',
      'M120 -30 q-40 20 -20 60',
      'M-140 60 q40 -10 60 20',
      'M10 105 q10 -30 50 -30',
    ].forEach(function (d) {
      NQV.el('path', { d: d }, folds);
    });
    const face = NQV.el('g', null, g);
    const eyeL = NQV.el('g', { transform: 'translate(-48 20)' }, face);
    const eyeR = NQV.el('g', { transform: 'translate(48 20)' }, face);
    const whites = [];
    const pupils = [];
    [eyeL, eyeR].forEach(function (e) {
      whites.push(NQV.el('ellipse', { cx: 0, cy: 0, rx: 30, ry: 34, fill: '#ffffff' }, e));
      const pg = NQV.el('g', null, e);
      NQV.el('circle', { cx: 0, cy: 0, r: 15, fill: '#0b1020' }, pg);
      NQV.el('circle', { cx: 5, cy: -6, r: 5, fill: '#ffffff' }, pg);
      pupils.push(pg);
    });
    const mouth = NQV.el('path', { d: 'M-22 78 Q0 98 22 78', stroke: '#0b1020', 'stroke-width': 7, fill: 'none', 'stroke-linecap': 'round' }, face);
    const cheekL = NQV.el('ellipse', { cx: -92, cy: 66, rx: 18, ry: 10, fill: 'rgba(244,114,182,0.55)' }, face);
    const cheekR = NQV.el('ellipse', { cx: 92, cy: 66, rx: 18, ry: 10, fill: 'rgba(244,114,182,0.55)' }, face);

    return {
      g: g,
      set: function (x, y, s, o) {
        o = o || {};
        const t = o.t || 0;
        const bob = Math.sin(t * 2.1) * 6;
        NQV.place(g, x, y + bob, s, Math.sin(t * 1.3) * 2.5, o.opacity);
        // blink every ~3.7 s for 0.16 s
        const ph = (t + (o.seed || 0)) % 3.7;
        const blink = ph < 0.16 ? Math.abs(Math.cos((ph / 0.16) * Math.PI)) : 1;
        const look = o.look || [Math.sin(t * 0.9) * 6, Math.cos(t * 0.7) * 3];
        whites.forEach(function (w) {
          w.setAttribute('ry', (34 * Math.max(0.08, blink)).toFixed(1));
        });
        pupils.forEach(function (p) {
          p.setAttribute('transform', 'translate(' + look[0].toFixed(1) + ' ' + look[1].toFixed(1) + ') scale(1 ' + Math.max(0.08, blink).toFixed(2) + ')');
        });
        const mood = o.mood || 'happy';
        mouth.setAttribute(
          'd',
          mood === 'wow'
            ? 'M-14 82 Q0 108 14 82 Q0 70 -14 82'
            : mood === 'think'
            ? 'M-20 86 Q6 80 22 90'
            : mood === 'sad'
            ? 'M-22 92 Q0 74 22 92'
            : 'M-24 78 Q0 102 24 78'
        );
        NQV.op(cheekL, mood === 'sad' ? 0 : 1);
        NQV.op(cheekR, mood === 'sad' ? 0 : 1);
        NQV.op(halo, o.glow === undefined ? 0.8 : o.glow);
      },
    };
  };

  /** Transformer layer stack (bars). Returns { g, bars[], layerY(i) } with origin at bottom-left. */
  // ------------------------------------------------------------------ stage size
  // Read straight off the stage's viewBox, so one player drives both the 16:9
  // films and the 9:16 (vertical) cut. Scenes and the HUD lay out against these.
  (function () {
    const st = document.getElementById('stage');
    const vb = String((st && st.getAttribute('viewBox')) || '0 0 1920 1080').trim().split(/\s+/).map(Number);
    NQV.W = vb[2] || 1920;
    NQV.H = vb[3] || 1080;
    NQV.PORTRAIT = NQV.H > NQV.W;
  })();

  NQV.makeStack = function (parent, n, w, gap, o) {
    o = o || {};
    const g = NQV.el('g', null, parent);
    const bars = [];
    const h = o.h || 26;
    for (let i = 0; i < n; i++) {
      const y = -i * (h + gap);
      const bg = NQV.el('g', { transform: 'translate(0 ' + y + ')' }, g);
      const r = NQV.rect(bg, 0, -h, w, h, { r: 8, fill: '#101a38', stroke: NQV.C.line, sw: 2 });
      const fill = NQV.rect(bg, 0, -h, w, h, { r: 8, fill: o.color || NQV.C.cyan, stroke: 'none', sw: 0 });
      NQV.op(fill, 0);
      let label = null;
      if (o.labels && o.labels[i]) {
        label = NQV.text(bg, -18, -h / 2 + 9, o.labels[i], { size: 22, anchor: 'end', fill: NQV.C.dim, mono: true });
      }
      bars.push({ g: bg, rect: r, fill: fill, label: label, y: y - h / 2 });
    }
    return { g: g, bars: bars, h: h, gap: gap, w: w };
  };
})();
