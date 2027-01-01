/*
 * Memory-router film · music map and source anchors.
 *
 * Loaded after the scenes and before ../js/player.js, it replaces the first
 * explainer's maps (set in ../js/beat.js) with this film's own chapters. The beat
 * grid itself — 120 BPM, captions on eighth notes — is shared, so
 * tools/build_music.sh renders a soundtrack cut to exactly these cues.
 */
(function () {
  'use strict';
  const N = window.NQV;

  // Energy 1 calm … 3 driving; mood picks the chord progression.
  N.MUSIC = {
    intro: { energy: 1, mood: 'calm' },
    field: { energy: 2, mood: 'lift' },
    gdn: { energy: 2, mood: 'drive' },
    gaze: { energy: 3, mood: 'drive' },
    rest: { energy: 2, mood: 'tense' },
    fovea: { energy: 3, mood: 'drive' },
    online: { energy: 2, mood: 'lift' },
    kvq: { energy: 2, mood: 'drive' },
    mflash: { energy: 3, mood: 'drive' },
    unload: { energy: 2, mood: 'tense' },
    hidden: { energy: 2, mood: 'lift' },
    route: { energy: 3, mood: 'drive' },
    open: { energy: 1, mood: 'lift' },
  };

  // Where each claim lives in the real code. `cue` = the caption it appears with.
  N.SOURCE = {
    intro: [
      { cue: 0, f: 'engram_v9.py', s: 'class SubconsciousEngramEngine · zero vectors' },
      { cue: 1, f: 'engram_v9.py', s: 'class CorticalSynapticField' },
      { cue: 2, f: 'engram_v9.py', s: 'intercept_thought_indices()' },
    ],
    field: [
      { cue: 0, f: 'engram_v9.py:248', s: 'fa_qk / fa_qv  (1, n_kv, M_slots, D_head)' },
      { cue: 1, f: 'engram_v9.py:175', s: 'KV_BITS_OPTIONS = (1, 2, 3, 4)' },
      { cue: 2, f: 'engram_v9.py:248', s: 'slot_engram_ids : int32[M_slots]' },
      { cue: 3, f: 'engram_v9.py:5977', s: 'owners == -1 → header / footer / ts' },
    ],
    gdn: [
      { cue: 1, f: 'layers.py:546', s: 'class PersistentSynapticAttention' },
      { cue: 2, f: 'layers.py:380', s: 'class PersistentGatedDeltaNet' },
      { cue: 3, f: 'engram_v9.py:2303', s: 'body_gdn_state / post_gdn_state' },
    ],
    gaze: [
      { cue: 0, f: 'engram_v9.py:1977', s: 'set_persistent() / set_persistent_quantized()' },
      { cue: 1, f: 'engram_v9.py:5867', s: '_mount_pool_to_brain_layers()' },
      { cue: 2, f: 'engram_v9.py:1518', s: '_semantic_gaze_layers()' },
      { cue: 3, f: 'layers.py:825', s: '_attend_single_chunk() · mx.quantized_matmul' },
      { cue: 4, f: 'layers.py:849', s: 'exact LSE + Top-1024 sparse V gather' },
    ],
    rest: [
      { cue: 1, f: 'engram_v9.py:2114', s: '_compute_resting_baseline()' },
      { cue: 2, f: 'engram_v9.py:2090', s: '_equalize_positional_gain()' },
      { cue: 3, f: 'engram_v9.py:320', s: 'score_episode_top6()' },
      { cue: 4, f: 'engram_v9.py:5720', s: 'GAZE_FIRE_THRESHOLD = 0.22' },
    ],
    fovea: [
      { cue: 1, f: 'engram_v9.py:5977', s: '_try_instant_synaptic_foveation()' },
      { cue: 2, f: 'engram_v9.py:6060', s: 'mx.take → mx.dequantize → bfloat16' },
      { cue: 3, f: 'engram_v9.py:6072', s: 'pool.rope_base_offset = fld.total_slots' },
    ],
    online: [
      { cue: 1, f: 'layers.py:1172', s: '_fused_two_part_attention()' },
      { cue: 2, f: 'layers.py:884', s: 'logaddexp(lse1, lse2) · online softmax' },
      { cue: 3, f: 'layers.py:1232', s: 'persistent slots are never concatenated' },
    ],
    kvq: [
      { cue: 1, f: 'engram_v9.py:1574', s: '_make_session_cache() → QuantizedKVCache' },
      { cue: 2, f: 'engram_v9.py:1590', s: 'ArraysCache / RotatingKVCache / donors kept' },
      { cue: 3, f: 'engram_v9.py:968', s: 'session_kv_quant_bits = 8' },
    ],
    mflash: [
      { cue: 1, f: 'mflash_kv.py:74', s: 'build_block_summary_quant() · 16 tokens' },
      { cue: 2, f: 'mflash_kv.py:42', s: 'MFLASH_PAGE_ALIGN = 4096' },
      { cue: 3, f: 'layers.py:1050', s: 'compute_mflash_slot_attention() · lse_bg' },
      { cue: 4, f: 'engram_v9.py:912', s: 'MFLASH_OFFLOAD_MIN_SLOTS = 65536' },
    ],
    unload: [
      { cue: 1, f: 'engram_v9.py:5915', s: 'p_slots > 20480 → FA clear_persistent()' },
      { cue: 2, f: 'server.py:8570', s: '_idle_unload_worker() · every 30 s' },
      { cue: 3, f: 'engram_v9.py:2826', s: 'unload_lobe() → clear_cache()' },
      { cue: 4, f: 'engram_v9.py:2856', s: 'lobe_type == "router" → protected' },
    ],
    hidden: [
      { cue: 0, f: 'engram_v9.py:186', s: 'INDEX_MODE_DEFAULT_NEW = "hidden_ms"' },
      { cue: 1, f: 'engram_v9.py:1651', s: '_hidden_tap_layers()' },
      { cue: 2, f: 'engram_v9.py:8864', s: '_score_hidden_lobe() · DIFF_COS' },
      { cue: 3, f: 'engram_v9.py:599', s: 'rebuild_whitening() · corpus_homogeneity' },
    ],
    route: [
      { cue: 0, f: 'memory_hub.py:1543', s: 'ensure_router_lobe() · 3-bit full KV' },
      { cue: 1, f: 'memory_hub.py:1614', s: 'sync_router_catalog() · sha256 signature' },
      { cue: 2, f: 'memory_hub.py:1631', s: 'counts & timestamps stay out of the sig' },
      { cue: 3, f: 'memory_hub.py:1884', s: '_finalize_decision() · _IRREVERSIBLE_ACTIONS' },
    ],
    open: [
      { cue: 1, f: 'docs/', s: 'MEMORY-INTERNALS.zh-CN.md' },
      { cue: 2, f: 'LICENSE', s: 'MIT · github.com/nexusonelw/neuroqwen-memory' },
    ],
  };
})();
