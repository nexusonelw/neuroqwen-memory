#!/usr/bin/env node
/*
 * Export the explainer to MP4, frame by frame (no npm dependencies).
 *
 *   node tools/export_mp4.js [--lang both|zh|en|off] [--fps 30] [--workers 4] [--out dist/neuroqwen-memory.mp4]
 *                            [--audio audio/soundtrack.m4a] [--from 0] [--to <end>] [--root .]
 *   node tools/export_mp4.js --root router --out router/dist/memory-router-both.mp4   (the router film)
 *   node tools/export_mp4.js --root short --size 1080x1920 --out short/dist/...mp4   (the vertical cut)
 *   node tools/export_mp4.js --check 1 [--lang en]   (sweep every frame for errors / NaN)
 *   node tools/export_mp4.js --stills 12,96.3 --stills-dir /tmp/stills   (PNG frames only)
 *
 * Every frame is a pure function of time, so each worker drives its own headless
 * Chrome over the DevTools protocol: NQV.seek(t) → screenshot → ffmpeg. The
 * workers' segments are joined and muxed with the soundtrack, whose beats the
 * captions were cut to.
 *
 * Needs: Google Chrome (or set CHROME=/path/to/chrome) and ffmpeg on PATH.
 */
'use strict';
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn, execFileSync } = require('child_process');
const { pathToFileURL } = require('url');

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith('--') ? acc.concat([[a.slice(2), all[i + 1]]]) : acc), [])
);
// --root points at the film to export: this folder by default, or e.g. `--root router`.
const root = path.resolve(args.root || path.resolve(__dirname, '..'));
const FPS = +(args.fps || 30);
// --size WxH: the picture the headless browser renders (9:16 films pass --size 1080x1920)
const SIZE = (function () {
  const m = String(args.size || '1920x1080').match(/^(\d+)x(\d+)$/);
  if (!m) throw new Error('--size must look like 1080x1920');
  return { w: +m[1], h: +m[2] };
})();
const WORKERS = +(args.workers || Math.max(1, Math.min(6, os.cpus().length >> 1)));
const LANG = args.lang || 'both';
const OUT = path.resolve(args.out || path.join(root, 'dist', `neuroqwen-memory-${LANG}.mp4`));
const AUDIO = path.resolve(args.audio || path.join(root, 'audio', 'soundtrack.m4a'));
const CHROME =
  process.env.CHROME ||
  ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/Applications/Chromium.app/Contents/MacOS/Chromium', '/usr/bin/google-chrome', '/usr/bin/chromium']
    .find((p) => fs.existsSync(p));
if (!CHROME) throw new Error('Chrome not found: set CHROME=/path/to/chrome');

// ------------------------------------------------------------------ tiny CDP client
async function launch(id) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), `nqv-${id}-`));
  const proc = spawn(CHROME, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--no-first-run', '--no-default-browser-check', '--hide-scrollbars', '--mute-audio',
    '--force-device-scale-factor=1', `--window-size=${SIZE.w},${SIZE.h}`, '--allow-file-access-from-files',
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'] });
  const wsUrl = await new Promise((resolve, reject) => {
    let buf = '';
    proc.stderr.on('data', (d) => {
      buf += d;
      const m = buf.match(/DevTools listening on (ws:\/\/\S+)/);
      if (m) resolve(m[1]);
    });
    proc.on('exit', (c) => reject(new Error('chrome exited ' + c + '\n' + buf)));
  });
  const ws = new WebSocket(wsUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let seq = 0;
  const pending = new Map();
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const { resolve, reject } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? reject(new Error(JSON.stringify(msg.error))) : resolve(msg.result);
    }
  };
  const send = (method, params = {}, sessionId) =>
    new Promise((resolve, reject) => {
      const mid = ++seq;
      pending.set(mid, { resolve, reject });
      ws.send(JSON.stringify({ id: mid, method, params, sessionId }));
    });
  const { targetId } = await send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await send('Target.attachToTarget', { targetId, flatten: true });
  const page = (m, p) => send(m, p, sessionId);
  return {
    page,
    close() {
      try { ws.close(); } catch (e) { /* ignore */ }
      proc.kill('SIGKILL');
      // Chrome can still be flushing its profile as it dies: retry, and never
      // let a leftover temp directory fail the export.
      try {
        fs.rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
      } catch (e) { /* a temp dir the OS will clean up */ }
    },
  };
}

async function evaluate(page, expr) {
  const r = await page('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception ? r.exceptionDetails.exception.description : JSON.stringify(r.exceptionDetails));
  return r.result.value;
}

async function openPlayer(id) {
  const b = await launch(id);
  await b.page('Emulation.setDeviceMetricsOverride', { width: SIZE.w, height: SIZE.h, deviceScaleFactor: 1, mobile: false });
  const url = pathToFileURL(path.join(root, 'index.html')).href + `?ui=0&music=0&lang=${LANG}`;
  await b.page('Page.navigate', { url });
  for (let i = 0; i < 200; i++) {
    const ok = await evaluate(b.page, "document.readyState === 'complete' && !!(window.NQV && window.NQV.seek)").catch(() => false);
    if (ok) break;
    await new Promise((r) => setTimeout(r, 50));
  }
  await evaluate(b.page, 'document.fonts.ready.then(() => true)');
  return b;
}

// ------------------------------------------------------------------ render
async function renderRange(id, f0, f1, outFile, progress) {
  const b = await openPlayer(id);
  const ff = spawn('ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-y',
    '-f', 'image2pipe', '-framerate', String(FPS), '-c:v', 'mjpeg', '-i', '-',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p', '-r', String(FPS), outFile,
  ], { stdio: ['pipe', 'inherit', 'inherit'] });
  const done = new Promise((r, j) => ff.on('exit', (c) => (c === 0 ? r() : j(new Error('ffmpeg exit ' + c)))));
  try {
    for (let f = f0; f < f1; f++) {
      await evaluate(b.page, `NQV.seek(${(f / FPS).toFixed(5)}); true`);
      const shot = await b.page('Page.captureScreenshot', { format: 'jpeg', quality: 94, captureBeyondViewport: false });
      const buf = Buffer.from(shot.data, 'base64');
      if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
      progress();
    }
  } finally {
    ff.stdin.end();
    b.close();
  }
  await done;
}

async function stills(times, dir) {
  fs.mkdirSync(dir, { recursive: true });
  const b = await openPlayer('stills');
  try {
    for (const t of times) {
      await evaluate(b.page, `NQV.seek(${t}); true`);
      const shot = await b.page('Page.captureScreenshot', { format: 'png' });
      const file = path.join(dir, `t${String(t).replace('.', '_')}.png`);
      fs.writeFileSync(file, Buffer.from(shot.data, 'base64'));
      console.log(file);
    }
  } finally {
    b.close();
  }
}

(async function main() {
  if (args.check) {
    // sweep the whole timeline: any exception or NaN attribute fails the export
    const b = await openPlayer('check');
    const r = await evaluate(b.page, `(() => {
      const bad = [];
      for (let t = 0; t < NQV.duration; t += ${1 / FPS}) {
        try { NQV.seek(t); } catch (e) { bad.push(t.toFixed(2) + ' ' + e.message); continue; }
        if (Math.round(t * ${FPS}) % 15) continue;
        document.querySelectorAll('#stage *').forEach((n) => {
          for (const a of n.attributes) if (/NaN|undefined/.test(a.value)) bad.push(t.toFixed(2) + ' ' + n.tagName + '@' + a.name + '=' + a.value.slice(0, 40));
        });
      }
      return bad.slice(0, 30);
    })()`);
    b.close();
    console.log(r.length ? r.join('\n') : 'timeline check: OK');
    process.exit(r.length ? 1 : 0);
  }
  if (args.stills) return stills(args.stills.split(',').map(Number), path.resolve(args['stills-dir'] || 'stills'));
  const probe = await openPlayer('probe');
  const total = await evaluate(probe.page, 'NQV.duration');
  probe.close();
  const from = Math.max(0, +(args.from || 0));
  const to = Math.min(total, +(args.to || total));
  const F0 = Math.round(from * FPS);
  const F1 = Math.round(to * FPS);
  const frames = F1 - F0;
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'nqv-export-'));
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  console.log(`rendering ${frames} frames (${(frames / FPS).toFixed(1)} s @ ${FPS} fps, subtitles=${LANG}) with ${WORKERS} workers…`);

  let doneFrames = 0;
  const t0 = Date.now();
  let lastLog = 0;
  const progress = () => {
    doneFrames++;
    const now = Date.now();
    if (now - lastLog > 5000 || doneFrames === frames) {
      lastLog = now;
      const fps = doneFrames / ((now - t0) / 1000);
      console.log(`  ${doneFrames}/${frames} frames · ${fps.toFixed(1)} fps · ETA ${Math.round((frames - doneFrames) / fps)} s`);
    }
  };

  const per = Math.ceil(frames / WORKERS);
  const segs = [];
  const jobs = [];
  for (let w = 0; w < WORKERS; w++) {
    const a = F0 + w * per;
    const b = Math.min(F1, a + per);
    if (a >= b) break;
    const file = path.join(tmp, `seg${w}.mp4`);
    segs.push(file);
    jobs.push(renderRange(w, a, b, file, progress));
  }
  await Promise.all(jobs);

  const list = path.join(tmp, 'list.txt');
  fs.writeFileSync(list, segs.map((s) => `file '${s}'`).join('\n'));
  const mux = ['-hide_banner', '-loglevel', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', list];
  if (fs.existsSync(AUDIO)) {
    mux.push('-ss', String(from), '-t', String(to - from), '-i', AUDIO, '-map', '0:v', '-map', '1:a', '-shortest');
    mux.push('-c:a', /\.(m4a|aac)$/i.test(AUDIO) ? 'copy' : 'aac', '-b:a', '192k');
  }
  mux.push('-c:v', 'copy', '-movflags', '+faststart', OUT);
  execFileSync('ffmpeg', mux, { stdio: 'inherit' });
  fs.rmSync(tmp, { recursive: true, force: true });
  console.log(`wrote ${OUT} in ${Math.round((Date.now() - t0) / 1000)} s`);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
