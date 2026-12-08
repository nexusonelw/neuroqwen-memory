/*
 * NeuroQwen explainer video · music grid, beat-synced captions, source anchors.
 *
 * The soundtrack (audio/soundtrack.m4a) is rendered offline by tools/make_music.py
 * from the same timeline this file describes (tools/export_timeline.js dumps it),
 * so every caption phrase, chapter cut and visual pulse lands on a beat of the music.
 */
(function () {
  'use strict';

  const N = window.NQV;

  N.BPM = 120;
  N.BEAT = 60 / N.BPM; // 0.5 s
  N.STEP = N.BEAT / 2; // caption phrases pop on eighth notes
  N.BAR = N.BEAT * 4; // every chapter starts on a bar line

  /**
   * Musical energy per chapter (1 calm … 3 driving) and the chord mood the
   * soundtrack uses. The picture pulses with the same kick pattern.
   */
  N.MUSIC = {
    intro: { energy: 1, mood: 'calm' },
    rag: { energy: 1, mood: 'tense' },
    idea: { energy: 2, mood: 'lift' },
    chunk: { energy: 2, mood: 'drive' },
    gaze: { energy: 3, mood: 'drive' },
    fovea: { energy: 2, mood: 'lift' },
    listen: { energy: 2, mood: 'calm' },
    crud: { energy: 3, mood: 'drive' },
    router: { energy: 3, mood: 'drive' },
    verify: { energy: 2, mood: 'lift' },
    outro: { energy: 1, mood: 'lift' },
  };

  N.snapBeat = (t) => Math.round(t / N.BEAT) * N.BEAT;

  const MAX_PHRASES = 6;

  /** Split a Chinese caption into phrases, keeping punctuation on the left. */
  function zhPhrases(str) {
    const out = [];
    let cur = '';
    Array.from(str).forEach(function (ch) {
      cur += ch;
      if (/[，。：；、！？…]/.test(ch) || (ch === '—' && cur.endsWith('——'))) {
        out.push(cur);
        cur = '';
      }
    });
    if (cur.trim()) out.push(cur);
    // merge tiny trailing pieces and cap the count
    const merged = [];
    out.forEach(function (p) {
      if (merged.length && (Array.from(p.trim()).length <= 2 || /^[」』）)]/.test(p))) merged[merged.length - 1] += p;
      else merged.push(p);
    });
    while (merged.length > MAX_PHRASES) {
      let best = 0;
      for (let i = 1; i < merged.length - 1; i++) {
        if (merged[i].length + merged[i + 1].length < merged[best].length + merged[best + 1].length) best = i;
      }
      merged.splice(best, 2, merged[best] + merged[best + 1]);
    }
    return merged;
  }

  /** Split English into exactly `k` word groups of similar length. */
  function enPhrases(str, k) {
    const words = str.split(/\s+/).filter(Boolean);
    if (k <= 1 || words.length <= 1) return [str];
    k = Math.min(k, words.length);
    const total = words.reduce((a, w) => a + w.length + 1, 0);
    const groups = [];
    let cur = [];
    let acc = 0;
    words.forEach(function (w, i) {
      cur.push(w);
      acc += w.length + 1;
      const left = words.length - i - 1;
      const need = k - groups.length - 1;
      if (need > 0 && (acc >= (total * (groups.length + 1)) / k || left === need)) {
        groups.push(cur.join(' '));
        cur = [];
      }
    });
    if (cur.length) groups.push(cur.join(' '));
    return groups;
  }

  /**
   * Beat-quantised cues for a scene: each cue starts on a beat, and its phrases
   * appear one per eighth note. Cached on the scene object.
   */
  N.cueTrack = function (scene) {
    if (scene._track) return scene._track;
    const cues = scene.cues || [];
    scene._track = cues.map(function (c, i) {
      let T = N.snapBeat(c.t);
      if (i === 0 && T < c.t - 0.05) T += N.BEAT; // never before the scene's first beat
      const zh = zhPhrases(c.zh);
      const en = enPhrases(c.en, zh.length);
      return {
        T: T,
        cue: c,
        zh: zh,
        en: en,
        times: zh.map(function (_, k) {
          return T + k * N.STEP;
        }),
      };
    });
    return scene._track;
  };

  /**
   * Kick envelope at global time t (0..1). Energy 1 pulses on every bar,
   * energy 2–3 on every beat — the same pattern the soundtrack plays.
   */
  N.kickAt = function (t, energy) {
    const period = energy >= 2 ? N.BEAT : N.BAR;
    const since = t - Math.floor(t / period + 1e-9) * period;
    return Math.exp(-since * 7);
  };

  // ------------------------------------------------------------------ source anchors
  /**
   * Where each idea lives in the real code (neuroqwen/…). `cue` = index of the
   * caption the anchor appears with.
   */
  N.SOURCE = {
    intro: [{ cue: 1, f: 'neuroqwen/engram_v9.py', s: 'class SubconsciousEngramEngine' }],
    rag: [{ cue: 0, contrast: true, f: '', s: '' }],
    idea: [
      { cue: 0, f: 'engram_v9.py', s: 'Zero vectors, zero cosine search' },
      { cue: 1, f: 'layers.py', s: 'PersistentSynapticAttention' },
      { cue: 2, f: 'surgery.py', s: 'class BioBrainEngine' },
    ],
    chunk: [
      { cue: 0, f: 'salience.py', s: 'chunk_external_document()' },
      { cue: 1, f: 'engram_v9.py', s: 'implant_memory() → SQLite engrams' },
      { cue: 2, f: 'NeuralMultiScaleIndex', s: 'WIN_SIZE = 32 · L24 / L28' },
      { cue: 3, f: 'CorticalSynapticField', s: 'fa_qk / fa_qv · kv_bits = 3' },
      { cue: 4, f: 'surgery.py', s: 'EPISODE_GAP_SECONDS = 15.0' },
    ],
    gaze: [
      { cue: 0, f: 'engram_v9.py', s: 'intercept_thought_indices()' },
      { cue: 3, f: 'engram_v9.py', s: '_compute_resting_baseline()' },
      { cue: 4, f: 'engram_v9.py', s: 'Z-score · GAZE_FIRE_THRESHOLD = 0.22' },
    ],
    fovea: [
      { cue: 1, f: 'CorticalSynapticField', s: '3-bit peripheral field' },
      { cue: 2, f: 'engram_v9.py', s: 'WorkingSynapsePool · bf16' },
      { cue: 3, f: 'engram_v9.py', s: '_try_instant_synaptic_foveation()' },
    ],
    listen: [
      { cue: 1, f: 'engram_v9.py', s: 'probe_midthought_consciousness()' },
      { cue: 2, f: 'surgery.py', s: 'tool: recall_memory' },
      { cue: 3, f: 'engram_v9.py', s: '_stream_direct_with_live_flashback()' },
    ],
    crud: [
      { cue: 0, f: 'engram_v9.py', s: '_probe_direct_write_consciousness() · ~120 ms' },
      { cue: 2, f: 'engram_v9.py', s: '_append_engram_to_live_field() · O(Δ)' },
      { cue: 3, f: 'engram_v9.py', s: 'update_memory()' },
      { cue: 4, f: 'engram_v9.py', s: 'delete_memory() → _excise_engrams_from_field()' },
    ],
    router: [
      { cue: 1, f: 'memory_hub.py', s: 'class CoreRouterManager · kv_bits = 3' },
      { cue: 2, f: 'memory_hub.py', s: 'class MemoryRequestScheduler' },
      { cue: 3, f: 'mcp_hub.py', s: 'memory_add(request, project)' },
    ],
    verify: [
      { cue: 1, f: 'verification.py', s: 'UNCONFIRMED_TAG' },
      { cue: 2, f: 'verification.py', s: 'list_pending_memories() · 5 / page' },
      { cue: 3, f: 'verification.py', s: 'apply_verification_decision()' },
    ],
    outro: [{ cue: 1, f: 'runtime_paths.py', s: 'data_dir() / brain_state_v9' }],
  };
})();
