#!/usr/bin/env node
/*
 * Dump the video's beat-quantised timeline as JSON (stdout) for tools/make_music.py:
 * chapter starts, musical energy/mood, and every caption phrase time — so the
 * soundtrack's accents land exactly where the text pops.
 *
 *   node tools/export_timeline.js > audio/timeline.json
 */
'use strict';
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const root = path.resolve(__dirname, '..');
const ctx = { window: {}, console };
ctx.window.window = ctx.window;
vm.createContext(ctx);
for (const f of ['core.js', 'beat.js', 'scenes-1.js', 'scenes-2.js', 'scenes-3.js']) {
  vm.runInContext(fs.readFileSync(path.join(root, 'js', f), 'utf8'), ctx, { filename: f });
}
const N = ctx.window.NQV;
let start = 0;
const scenes = N.scenes.map((s) => {
  const out = {
    id: s.id,
    start,
    dur: s.dur,
    energy: (N.MUSIC[s.id] || { energy: 1 }).energy,
    mood: (N.MUSIC[s.id] || { mood: 'calm' }).mood,
    cues: N.cueTrack(s).map((c) => ({ t: +(start + c.T).toFixed(3), phrases: c.times.map((x) => +(start + x).toFixed(3)), zh: c.cue.zh })),
  };
  start += s.dur;
  return out;
});
const bad = [];
scenes.forEach((s) => {
  if (Math.abs(s.start / N.BAR - Math.round(s.start / N.BAR)) > 1e-9) bad.push(`${s.id} starts off the bar line (${s.start}s)`);
  s.cues.forEach((c, i) => {
    const last = c.phrases[c.phrases.length - 1];
    const next = i + 1 < s.cues.length ? s.cues[i + 1].t : s.start + s.dur - 0.4;
    if (last >= next) bad.push(`${s.id} cue ${i} phrases overrun the next cue`);
  });
});
if (bad.length) {
  console.error(bad.join('\n'));
  process.exit(1);
}
process.stdout.write(JSON.stringify({ bpm: N.BPM, beat: N.BEAT, step: N.STEP, total: start, scenes }, null, 1) + '\n');
