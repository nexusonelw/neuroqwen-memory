/*
 * NeuroQwen explainer video · player.
 *
 * URL parameters:
 *   ?t=SECONDS     start at this time
 *   ?lang=zh|en|both|off   subtitles (zh by default; picture labels follow zh/en)
 *   ?autoplay=1    start playing immediately (browsers may block audio until a click)
 *   ?ui=0          hide every control: a clean 16:9 picture for screen recording
 *   ?music=0       start with the soundtrack muted
 *
 * For frame-accurate capture: window.NQV.seek(seconds) renders that exact frame,
 * window.NQV.duration is the total length.
 */
(function () {
  'use strict';

  const NQV = window.NQV;
  const C = NQV.C;
  const $ = (id) => document.getElementById(id);
  const params = new URLSearchParams(location.search);

  const state = {
    t: 0,
    playing: false,
    speed: 1,
    capMode: 'zh', // zh | en | both | off
    music: params.get('music') !== '0',
    capKey: '',
    srcKey: '',
    lastFrame: 0,
  };

  // ---------------------------------------------------------------- timeline
  const scenes = NQV.scenes;
  let total = 0;
  scenes.forEach(function (s) {
    s.start = total;
    total += s.dur;
  });
  NQV.duration = total;

  const bgLayer = $('bgLayer');
  const sceneLayer = $('sceneLayer');
  const hudLayer = $('hudLayer');

  // ---------------------------------------------------------------- background: drifting neural field
  const bg = (function () {
    const W = NQV.W;
    const H = NQV.H;
    const rnd = NQV.rng(20261206);
    const nodes = [];
    for (let i = 0; i < 64; i++) {
      nodes.push({ x: rnd() * W, y: rnd() * H, r: 1.5 + rnd() * 2.8, ph: rnd() * 6.28, sp: 0.15 + rnd() * 0.35 });
    }
    const links = [];
    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        if (Math.hypot(nodes[i].x - nodes[j].x, nodes[i].y - nodes[j].y) < 230) links.push([i, j]);
      }
    }
    const spot = NQV.el('rect', { width: W, height: H, fill: 'url(#gSpot)', opacity: 0.9 }, bgLayer);
    const lg = NQV.el('g', { stroke: '#2a3d72', 'stroke-width': 1.2 }, bgLayer);
    const ng = NQV.el('g', { fill: '#5b78c4' }, bgLayer);
    const lineEls = links.map(function () {
      return NQV.el('line', null, lg);
    });
    const dotEls = nodes.map(function (n) {
      return NQV.el('circle', { r: n.r }, ng);
    });
    return function (t, kick) {
      NQV.op(spot, 0.62 + 0.38 * kick);
      const pos = nodes.map(function (n) {
        return [n.x + Math.sin(t * n.sp + n.ph) * 18, n.y + Math.cos(t * n.sp * 0.8 + n.ph) * 14];
      });
      lineEls.forEach(function (l, k) {
        const a = pos[links[k][0]];
        const b = pos[links[k][1]];
        l.setAttribute('x1', a[0].toFixed(1));
        l.setAttribute('y1', a[1].toFixed(1));
        l.setAttribute('x2', b[0].toFixed(1));
        l.setAttribute('y2', b[1].toFixed(1));
        const fire = NQV.pulse((t * 0.6 + k * 0.37) % 9, 4.5, 0.6);
        l.setAttribute('stroke-opacity', Math.min(1, 0.22 + fire * 0.55 + kick * 0.2).toFixed(2));
      });
      dotEls.forEach(function (d, k) {
        d.setAttribute('cx', pos[k][0].toFixed(1));
        d.setAttribute('cy', pos[k][1].toFixed(1));
        d.setAttribute('opacity', Math.min(1, 0.35 + 0.35 * Math.sin(t * 1.3 + nodes[k].ph) + kick * 0.3).toFixed(2));
      });
    };
  })();

  // ---------------------------------------------------------------- HUD: chapter chip
  let brandEl = null;
  const hud = (function () {
    const g = NQV.el('g', null, hudLayer);
    const box = NQV.rect(g, 56, 44, 600, 58, { r: 29, fill: 'rgba(13,21,48,0.85)', stroke: C.line });
    const num = NQV.text(g, 84, 83, '01', { size: 24, fill: C.cyan, weight: 700, mono: true });
    const ttl = NQV.text(g, 130, 83, '', { size: 26, fill: C.ink, weight: 650 });
    const brand = NQV.text(g, NQV.W - 56, 82, 'NeuroQwen Memory', { size: 24, fill: C.faint, anchor: 'end', weight: 700, ls: 1 });
    brandEl = brand;
    return function (idx, local) {
      const s = scenes[idx];
      const label = NQV.L(s.title.zh, s.title.en);
      num.textContent = String(idx + 1).padStart(2, '0');
      ttl.textContent = label;
      box.setAttribute('width', Math.max(260, NQV.measure(label, 26) + 110));
      const o = idx === 0 ? 0 : NQV.env(local, 0.2, s.dur, 0.6, 0.6);
      NQV.op(g, o);
      NQV.op(brand, idx === 0 || idx === scenes.length - 1 ? 0 : 1);
    };
  })();

  // ---------------------------------------------------------------- HUD: source-code anchor
  // Every chapter shows where its mechanism lives in neuroqwen/ — popping in on the beat.
  const source = (function () {
    const g = NQV.el('g', null, hudLayer);
    const box = NQV.rect(g, 0, -21, 100, 42, { r: 10, fill: 'rgba(8,14,34,0.88)', stroke: C.line });
    const tag = NQV.text(g, 0, 8, '', { size: 19, fill: C.cyan, weight: 700 });
    const code = NQV.text(g, 0, 8, '', { size: 20, fill: C.ink, mono: true });
    const monoW = (str) => Array.from(str).length * 20 * 0.6;
    let last = '';
    return function (idx, local) {
      const s = scenes[idx];
      const list = NQV.SOURCE[s.id] || [];
      const track = NQV.cueTrack(s);
      let cur = null;
      let at = 0;
      list.forEach(function (a) {
        const c = track[a.cue];
        if (c && local >= c.T) {
          cur = a;
          at = c.T;
        }
      });
      if (!cur || local > s.dur - 0.4) {
        NQV.op(g, 0);
        return 0;
      }
      const key = idx + ':' + cur.cue;
      if (key !== last) {
        last = key;
        if (cur.contrast) {
          tag.textContent = NQV.L('对照组 ·', 'For contrast ·');
          tag.setAttribute('fill', C.amber);
          code.textContent = '';
          code.setAttribute('font-family', 'inherit');
          code.setAttribute('class', 'sans');
          code.textContent = NQV.L('常见 RAG 流水线，并不是 NeuroQwen 的做法', 'a typical RAG stack, not how NeuroQwen works');
        } else {
          tag.textContent = NQV.L('源码 ·', 'Source ·');
          tag.setAttribute('fill', C.cyan);
          code.setAttribute('class', 'mono');
          code.textContent = cur.f + '  ›  ' + cur.s;
        }
      }
      const tagW = NQV.measure(tag.textContent, 19);
      const codeW = cur.contrast ? NQV.measure(code.textContent, 20) : monoW(code.textContent);
      const w = 22 + tagW + 10 + codeW + 22;
      box.setAttribute('x', -w);
      box.setAttribute('width', w);
      tag.setAttribute('x', -w + 22);
      code.setAttribute('x', -w + 22 + tagW + 10);
      const age = local - at;
      const pop = NQV.ease.back(NQV.seg(age, 0, 0.3));
      const glow = 1 - NQV.seg(age, 0, 0.6);
      box.setAttribute('stroke', glow > 0.02 ? (cur.contrast ? C.amber : C.cyan) : C.line);
      box.setAttribute('stroke-opacity', (0.4 + 0.6 * glow).toFixed(2));
      const o = Math.min(1, NQV.seg(age, 0, 0.12));
      // landscape: top-right corner; portrait: a second row under the chapter chip
      if (NQV.PORTRAIT) NQV.place(g, 56 + w, 152, 0.86 + 0.14 * pop, 0, o);
      else NQV.place(g, NQV.W - 56, 73, 0.86 + 0.14 * pop, 0, o);
      return o;
    };
  })();

  const flash = NQV.el('rect', { width: NQV.W, height: NQV.H, fill: '#bfe9ff', opacity: 0, 'pointer-events': 'none' }, hudLayer);

  // ---------------------------------------------------------------- scenes
  let updaters = [];
  function buildScenes() {
    while (sceneLayer.firstChild) sceneLayer.removeChild(sceneLayer.firstChild);
    updaters = scenes.map(function (s) {
      const g = NQV.el('g', { cls: 'scene', display: 'none' }, sceneLayer);
      s.g = g;
      return s.build(g);
    });
  }

  function sceneAt(t) {
    for (let i = scenes.length - 1; i >= 0; i--) if (t >= scenes[i].start) return i;
    return 0;
  }

  let shown = -1;
  function render(t) {
    t = NQV.clamp(t, 0, total - 0.001);
    const idx = sceneAt(t);
    const local = t - scenes[idx].start;
    if (shown !== idx) {
      if (shown >= 0) scenes[shown].g.setAttribute('display', 'none');
      scenes[idx].g.setAttribute('display', 'inline');
      shown = idx;
    }
    const energy = (NQV.MUSIC[scenes[idx].id] || { energy: 1 }).energy;
    // same pattern as the soundtrack: no drums before the intro's beat drops (9.5 s)
    // or in the two beats before a cut
    const last = idx === scenes.length - 1;
    const drums = !(idx === 0 && local < 9.4) && (last || local < scenes[idx].dur - 2 * NQV.BEAT);
    bg(t, drums ? NQV.kickAt(t, energy) * (energy >= 3 ? 1 : 0.7) : 0);
    updaters[idx](local);
    hud(idx, local);
    // landscape: the source chip takes the brand's place in the top-right corner
    const srcOn = source(idx, local);
    if (!NQV.PORTRAIT && srcOn > 0) NQV.op(brandEl, 0);
    NQV.op(flash, idx === 0 ? 0 : 0.16 * Math.exp(-local * 7));
    renderCaption(idx, local);
    renderBar(t);
  }

  // ---------------------------------------------------------------- captions (beat-synced)
  // Each caption starts on a beat and its phrases pop in one per eighth note,
  // in step with the plucks the soundtrack plays for them. Pure function of time.
  const capEl = $('caption');
  const capZh = capEl.querySelector('.zh');
  const capEn = capEl.querySelector('.en');
  let capSpans = [];

  function fillLine(line, parts, cls) {
    line.textContent = '';
    return parts.map(function (p) {
      const sp = document.createElement('span');
      sp.className = 'ph' + (cls ? ' ' + cls : '');
      sp.textContent = p;
      line.appendChild(sp);
      return sp;
    });
  }

  function renderCaption(idx, local) {
    const scene = scenes[idx];
    const track = NQV.cueTrack(scene);
    let k = -1;
    track.forEach(function (c, i) {
      if (local >= c.T) k = i;
    });
    if (local > scene.dur - 0.4) k = -1; // clean cut between chapters
    const key = k < 0 ? '' : idx + ':' + k;
    if (key !== state.capKey) {
      state.capKey = key;
      if (k < 0) {
        capZh.textContent = '';
        capEn.textContent = '';
        capSpans = [];
      } else {
        const zs = fillLine(capZh, track[k].zh);
        const es = fillLine(capEn, track[k].en, 'w');
        capSpans = track[k].times.map(function (tt, j) {
          return { t: tt, els: [zs[j], es[j]].filter(Boolean) };
        });
      }
    }
    capSpans.forEach(function (sp) {
      const age = local - sp.t;
      const p = NQV.seg(age, 0, 0.24);
      const e = NQV.ease.back(p);
      const g = age < 0 ? 0 : 1 - NQV.seg(age, 0, 0.55);
      const style =
        'opacity:' + Math.min(1, NQV.seg(age, 0, 0.08)).toFixed(3) +
        ';transform:translateY(' + ((1 - e) * 0.45).toFixed(3) + 'em) scale(' + (1 + (1 - e) * 0.22).toFixed(3) + ')' +
        ';text-shadow:0 0 ' + (16 * g).toFixed(1) + 'px rgba(56,225,255,' + (0.95 * g).toFixed(2) + ')';
      sp.els.forEach(function (el) {
        el.style.cssText = style;
      });
    });
  }

  function setCapMode(mode) {
    state.capMode = mode;
    capEl.className = 'mode-' + mode;
    const label = { zh: '字幕：中文', en: 'Subtitles: EN', both: '字幕：中英', off: '字幕：关' }[mode];
    $('btnLang').textContent = label;
    const pictureLang = mode === 'en' ? 'en' : 'zh';
    if (pictureLang !== NQV.lang) {
      NQV.lang = pictureLang;
      document.documentElement.lang = pictureLang === 'en' ? 'en' : 'zh-CN';
      document.querySelectorAll('[data-zh]').forEach(function (n) {
        n.textContent = n.getAttribute(pictureLang === 'en' ? 'data-en' : 'data-zh');
      });
      shown = -1;
      state.capKey = '';
      buildScenes();
      buildChapters();
      render(state.t);
    }
  }

  // ---------------------------------------------------------------- soundtrack
  // audio/soundtrack.m4a is rendered by tools/make_music.py on the same beat grid.
  // While it plays it is the master clock, so captions stay on the beat.
  const audio = $('music');

  function startAudio() {
    try {
      audio.currentTime = state.t;
    } catch (e) { /* not loaded yet */ }
    audio.playbackRate = state.speed;
    const p = audio.play();
    if (p && p.catch) p.catch(function () {});
  }

  function audioClock() {
    return state.music && !audio.paused && !audio.seeking && audio.readyState >= 3;
  }

  // ---------------------------------------------------------------- transport
  function fmt(s) {
    s = Math.max(0, Math.floor(s));
    return Math.floor(s / 60) + ':' + String(s % 60).padStart(2, '0');
  }

  function renderBar(t) {
    $('barFill').style.width = ((t / total) * 100).toFixed(3) + '%';
    $('time').textContent = fmt(t) + ' / ' + fmt(total);
  }

  function setPlaying(on) {
    state.playing = on;
    $('btnPlay').textContent = on ? '❚❚' : '▶';
    $('bigPlay').hidden = on || state.t > 0.05;
    if (on) {
      if (state.t >= total - 0.05) state.t = 0;
      if (state.music) startAudio();
    } else {
      audio.pause();
    }
  }

  function seek(t) {
    state.t = NQV.clamp(t, 0, total - 0.001);
    if (state.music && state.playing) startAudio();
    if (state.t > 0.05) $('bigPlay').hidden = true;
    render(state.t);
  }
  NQV.seek = seek;
  NQV.play = function () { setPlaying(true); };
  NQV.pause = function () { setPlaying(false); };

  function frame(now) {
    const dt = state.lastFrame ? Math.min(0.1, (now - state.lastFrame) / 1000) : 0;
    state.lastFrame = now;
    if (state.playing) {
      state.t += dt * state.speed;
      if (audioClock()) {
        // follow the music; snap only on a real drift so motion stays smooth
        const drift = audio.currentTime - state.t;
        state.t += Math.abs(drift) > 0.15 ? drift : drift * 0.2;
      }
      if (state.t >= total) {
        state.t = total - 0.001;
        setPlaying(false);
      }
      render(state.t);
    }
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------- chapters & progress bar
  function buildChapters() {
    const ticks = $('barTicks');
    ticks.innerHTML = '';
    const menu = $('chapters');
    menu.innerHTML = '';
    scenes.forEach(function (s, i) {
      if (i > 0) {
        const tk = document.createElement('span');
        tk.style.left = ((s.start / total) * 100).toFixed(3) + '%';
        ticks.appendChild(tk);
      }
      const b = document.createElement('button');
      b.type = 'button';
      b.innerHTML = '<span class="n">' + String(i + 1).padStart(2, '0') + '</span><span></span><span class="ts">' + fmt(s.start) + '</span>';
      b.children[1].textContent = NQV.L(s.title.zh, s.title.en);
      b.onclick = function () {
        seek(s.start + 0.01);
        menu.hidden = true;
        setPlaying(true);
      };
      menu.appendChild(b);
    });
  }

  function barTime(ev) {
    const r = $('bar').getBoundingClientRect();
    return NQV.clamp((ev.clientX - r.left) / r.width, 0, 1) * total;
  }

  function wireControls() {
    $('btnPlay').onclick = function () { setPlaying(!state.playing); };
    $('bigPlay').onclick = function () { setPlaying(true); };
    $('stage').addEventListener('click', function () { setPlaying(!state.playing); });

    let dragging = false;
    $('bar').addEventListener('pointerdown', function (ev) {
      dragging = true;
      $('bar').setPointerCapture(ev.pointerId);
      seek(barTime(ev));
    });
    $('bar').addEventListener('pointermove', function (ev) {
      const t = barTime(ev);
      const tip = $('barHover');
      const idx = sceneAt(t);
      tip.style.display = 'block';
      tip.style.left = ((t / total) * 100).toFixed(2) + '%';
      tip.textContent = fmt(t) + ' · ' + NQV.L(scenes[idx].title.zh, scenes[idx].title.en);
      if (dragging) seek(t);
    });
    $('bar').addEventListener('pointerup', function () { dragging = false; });
    $('bar').addEventListener('pointerleave', function () { $('barHover').style.display = 'none'; });

    $('btnChapters').onclick = function () {
      const m = $('chapters');
      m.hidden = !m.hidden;
      const cur = sceneAt(state.t);
      Array.from(m.children).forEach(function (b, i) { b.classList.toggle('cur', i === cur); });
    };
    $('btnLang').onclick = function () {
      const order = ['zh', 'both', 'en', 'off'];
      setCapMode(order[(order.indexOf(state.capMode) + 1) % order.length]);
    };
    $('btnMusic').onclick = function () {
      state.music = !state.music;
      syncMusicButton();
      if (state.music && state.playing) startAudio();
      else audio.pause();
    };
    $('speed').onchange = function (e) {
      state.speed = parseFloat(e.target.value) || 1;
      audio.playbackRate = state.speed;
    };
    $('btnFull').onclick = function () {
      if (document.fullscreenElement) document.exitFullscreen();
      else $('app').requestFullscreen && $('app').requestFullscreen();
    };

    document.addEventListener('keydown', function (e) {
      if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === ' ' || k === 'k') { e.preventDefault(); setPlaying(!state.playing); }
      else if (k === 'arrowright') seek(state.t + 5);
      else if (k === 'arrowleft') seek(state.t - 5);
      else if (k === ']') { const i = sceneAt(state.t); if (i < scenes.length - 1) seek(scenes[i + 1].start + 0.01); }
      else if (k === '[') { const i = sceneAt(state.t); seek(scenes[Math.max(0, state.t - scenes[i].start < 1.5 ? i - 1 : i)].start + 0.01); }
      else if (k === 'f') $('btnFull').click();
      else if (k === 'c') $('btnChapters').click();
      else if (k === 'l') $('btnLang').click();
      else if (k === 'm') $('btnMusic').click();
    });
  }

  function syncMusicButton() {
    $('btnMusic').classList.toggle('on', state.music);
    $('btnMusic').firstChild.textContent = state.music ? '♪ ' : '🔇 ';
  }

  // ---------------------------------------------------------------- boot
  const startLang = params.get('lang');
  buildScenes();
  buildChapters();
  wireControls();
  setCapMode(['zh', 'en', 'both', 'off'].indexOf(startLang) >= 0 ? startLang : 'zh');
  if (params.get('ui') === '0') document.body.classList.add('clean');
  const t0 = parseFloat(params.get('t') || '0');
  seek(isFinite(t0) ? t0 : 0);
  if (t0 > 0) $('bigPlay').hidden = true;
  syncMusicButton();
  if (params.get('autoplay') === '1') setPlaying(true);
  requestAnimationFrame(frame);
})();
