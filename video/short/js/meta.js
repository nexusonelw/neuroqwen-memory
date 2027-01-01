/*
 * Vertical cut · music map and source anchors.
 *
 * Loaded after the scenes and before ../js/player.js, it replaces the maps set in
 * ../js/beat.js with this cut's own chapters. The beat grid — 120 BPM, captions
 * on eighth notes — is shared, so tools/build_music.sh renders a soundtrack cut
 * to exactly these cues.
 *
 * Source anchors are kept SHORT here: on a 1080-wide picture the tag sits on its
 * own row under the chapter chip, so a long `file.py:1234 › some_long_function()`
 * would run off the edge.
 */
(function () {
  'use strict';
  const N = window.NQV;

  // Energy 1 calm … 3 driving; mood picks the chord progression.
  N.MUSIC = {
    hook: { energy: 1, mood: 'calm' },
    enter: { energy: 2, mood: 'drive' },
    intent: { energy: 2, mood: 'lift' },
    verify: { energy: 2, mood: 'tense' },
    mount: { energy: 2, mood: 'drive' },
    gaze: { energy: 3, mood: 'drive' },
    silent: { energy: 2, mood: 'tense' },
    fovea: { energy: 3, mood: 'drive' },
    merge: { energy: 2, mood: 'lift' },
    unload: { energy: 2, mood: 'tense' },
    open: { energy: 1, mood: 'lift' },
  };

  // Where each step of the pipeline lives in the real code.
  N.SOURCE = {
    hook: [
      { cue: 1, f: 'engram_v9.py', s: 'no embeddings, no cosine' },
      { cue: 2, f: 'memory_hub.py', s: 'submit_async() → …' },
    ],
    enter: [
      { cue: 0, f: 'mcp_hub.py:48', s: 'TOOL_ACTION_MAP' },
      { cue: 1, f: 'memory_hub.py:5396', s: '_FifoConcurrencyGate' },
      { cue: 2, f: 'memory_hub.py:92', s: 'ASYNC_RESULT_TTL = 3600' },
    ],
    intent: [
      { cue: 0, f: 'memory_hub.py:2715', s: 'route_request_stream()' },
      { cue: 1, f: 'memory_hub.py:1543', s: 'ensure_router_lobe()' },
      { cue: 2, f: 'memory_hub.py:1199', s: '_stage_thinking_policy()' },
    ],
    verify: [
      { cue: 0, f: 'memory_hub.py:1884', s: '_finalize_decision()' },
      { cue: 1, f: 'memory_hub.py:1865', s: '_resolve_valid_lobe_ids()' },
      { cue: 2, f: 'memory_hub.py:733', s: '_IRREVERSIBLE_ACTIONS' },
    ],
    mount: [
      { cue: 0, f: 'engram_v9.py:2893', s: '_ensure_lobe_index_loaded()' },
      { cue: 1, f: 'engram_v9.py', s: 'touch_lobes()' },
      { cue: 2, f: 'engram_v9.py:5867', s: '_mount_pool_to_brain_layers()' },
    ],
    gaze: [
      { cue: 0, f: 'engram_v9.py:1977', s: '_compute_field_attention_mass()' },
      { cue: 1, f: 'layers.py:825', s: 'mx.quantized_matmul' },
      { cue: 2, f: 'engram_v9.py', s: 'attn_mass[M_slots]' },
      { cue: 3, f: 'engram_v9.py:320', s: 'score_episode_top6()' },
    ],
    silent: [
      { cue: 1, f: 'engram_v9.py:2114', s: '_compute_resting_baseline()' },
      { cue: 2, f: 'engram_v9.py:2090', s: '_equalize_positional_gain()' },
      { cue: 3, f: 'engram_v9.py:906', s: 'GAZE_FIRE_THRESHOLD = 0.22' },
    ],
    fovea: [
      { cue: 0, f: 'engram_v9.py:5977', s: '_try_instant_synaptic_foveation()' },
      { cue: 1, f: 'engram_v9.py:248', s: 'slot_engram_ids' },
      { cue: 2, f: 'engram_v9.py:821', s: 'WorkingSynapsePool' },
    ],
    merge: [
      { cue: 0, f: 'layers.py:1172', s: '_fused_two_part_attention()' },
      { cue: 1, f: 'layers.py:1172', s: 'logaddexp(lse1, lse2)' },
      { cue: 2, f: 'layers.py', s: 'never concatenated' },
    ],
    unload: [
      { cue: 1, f: 'engram_v9.py:1574', s: '_make_session_cache()' },
      { cue: 2, f: 'engram_v9.py:2850', s: 'unload_idle_lobes(600)' },
      { cue: 3, f: 'engram_v9.py:2856', s: 'lobe_type == "router"' },
    ],
    open: [
      { cue: 0, f: 'engram_v9.py:4182', s: '_excise_engrams_from_*()' },
      { cue: 1, f: 'LICENSE', s: 'MIT' },
    ],
  };
})();
