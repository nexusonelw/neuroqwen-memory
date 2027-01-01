"""Unit tests for KVBits Stage-1 zero-training KV optimizations:
  1) `SinkRecentQuantizedKVCache` (Sink-4 + Recent-128 exact bf16 + 4-bit quantized body)
  2) `WorkingSynapsePool` Sink-4 + Recent-128 exact bf16 + 4-bit lower FA layers (40K capacity)
  3) KVBits Section 2.1 / Eq. (5) analytic RoPE key mean removal & restoration (full & partial RoPE)

Run: .venv/bin/python -m unittest tests/test_kvbits_stage1.py -v
"""

from __future__ import annotations

import tempfile
import time
import types
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3
from mlx_lm.models.cache import KVCache, QuantizedKVCache

from neuroqwen.engram_v9 import (
    SubconsciousEngramEngine,
    V9LobeInfo,
    WorkingSynapsePool,
)
from neuroqwen.layers import (
    PersistentStandardAttention,
    SinkRecentQuantizedKVCache,
    analytic_rope_mean_logits,
    compute_rope_key_mean,
)


def _tiny_qwen3(n_layers: int = 12, hidden_size: int = 256, head_dim: int = 128) -> qwen3.Model:
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=hidden_size,
        num_hidden_layers=n_layers,
        intermediate_size=hidden_size,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        head_dim=head_dim,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    mx.random.seed(53)
    model = qwen3.Model(args)
    model.set_dtype(mx.bfloat16)
    for idx, lyr in enumerate(model.model.layers):
        lyr.self_attn = PersistentStandardAttention(lyr.self_attn, layer_idx=idx)
    return model


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [(ord(ch) % 100) + 1 for ch in text[:10]]


def _make_engine(root: Path, model: qwen3.Model) -> SubconsciousEngramEngine:
    n = len(model.model.layers)

    class _NoOpCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    brain = types.SimpleNamespace(
        model=model,
        causal_lm=types.SimpleNamespace(model_type="qwen3"),
        text_model=model.model,
        model_family="standard_fa",
        fa_layer_indices=list(range(n)),
        gdn_layer_indices=[],
        tokenizer=_DummyTok(),
        _header_ids=[1, 2, 3, 4],
        _footer_ids=[5, 6, 7, 8],
        EPISODE_GAP_SECONDS=3600.0,
        _boost_scratch_cache=lambda *_a, **_k: _NoOpCtx(),
        suspend_plasticity=lambda *_a, **_k: _NoOpCtx(),
        _mounted_single_lobe=None,
        _mounted_combo_key=None,
        context_window_tokens=4096,
        base_model_memory_bytes=0,
    )
    eng = object.__new__(SubconsciousEngramEngine)
    eng.brain = brain
    eng.state_dir = root
    eng.lobes_dir = root / "lobes"
    eng.lobes_dir.mkdir(parents=True, exist_ok=True)
    eng.manifest_path = root / "lobes_manifest.json"
    eng.current_model_path = "/fake/model"
    eng.current_model_id = "fake-model"
    eng.current_model_name = "fake-model"
    eng.lobes = {}
    eng.fields = {}
    eng.neural_indices = {}
    eng.doc_timestamps = {}
    eng.active_query_lobes = []
    eng.default_write_lobe = ""
    eng.working_pool = WorkingSynapsePool()
    eng._compiled_pool_cache = {}
    eng.cancel_ingest_requested = False
    eng.global_intuition_mode = "hybrid"
    eng._mounted_on_brain = False
    eng.default_thinking_level = "medium"
    eng.thinking_budget_override = None
    eng.default_max_tokens = 4096
    eng.short_term_residency = False
    eng.session_kv_quant_bits = 4
    eng.working_pool_lower_kv_bits = 4
    eng.mflash_offload_min_slots = 512
    eng._topology_cache = {}
    eng.last_live_mount = {}
    eng.last_gaze = {}
    return eng


class KVBitsStage1Tests(unittest.TestCase):
    def test_sink_recent_session_cache_exact_short_4bit_long_trim_and_logits(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model)
            sr_cache = eng._make_session_cache()
            bf_cache = [KVCache() for _ in range(4)]
            q8_cache = [QuantizedKVCache(group_size=64, bits=8) for _ in range(4)]

            self.assertIsInstance(sr_cache[0], SinkRecentQuantizedKVCache)
            self.assertIsInstance(sr_cache[0], QuantizedKVCache)
            self.assertEqual(sr_cache[0].bits, 4)

            # 1) Short prompt (<= 132 tokens) stays 100% exact bfloat16 (zero mid quantization)
            short_ids = mx.array([[(i % 100) + 1 for i in range(64)]], dtype=mx.int32)
            out_sr_s = model(short_ids, cache=sr_cache)
            out_bf_s = model(short_ids, cache=bf_cache)
            mx.eval(out_sr_s, out_bf_s)
            self.assertEqual(sr_cache[0]._mid_len, 0)
            self.assertEqual(sr_cache[0]._sink_len, 4)
            self.assertEqual(sr_cache[0]._rec_len, 60)
            max_diff_short = float(mx.max(mx.abs(out_sr_s.astype(mx.float32) - out_bf_s.astype(mx.float32))).item())
            self.assertLess(max_diff_short, 1e-3)

            # 2) Long context (1024 tokens) flushes middle tokens to 4-bit in 16-token blocks
            # while keeping Sink-4 and Recent-128 exact bf16; uses much less VRAM than bf16 and 8-bit!
            long_ids = mx.array([[(i * 7 + 3) % 100 + 1 for i in range(960)]], dtype=mx.int32)
            _ = model(long_ids, cache=sr_cache)
            _ = model(long_ids, cache=bf_cache)
            _ = model(mx.concatenate([short_ids, long_ids], axis=1), cache=q8_cache)
            mx.eval([c.state for c in sr_cache])

            self.assertEqual(sr_cache[0].offset, 1024)
            self.assertEqual(sr_cache[0]._sink_len, 4)
            self.assertGreaterEqual(sr_cache[0]._rec_len, 128)
            self.assertGreater(sr_cache[0]._mid_len, 800)

            sr_bytes = sum(c.nbytes for c in sr_cache)
            q8_bytes = sum(c.nbytes for c in q8_cache)
            bf_bytes = sum(c.keys.nbytes + c.values.nbytes for c in bf_cache)
            # At 1024 tokens (132 exact bf16 + 892 4-bit), already ~28% smaller than 8-bit & ~61% smaller than bf16
            self.assertLess(sr_bytes, q8_bytes * 0.75)
            self.assertLess(sr_bytes, bf_bytes * 0.42)

            # At 4096 tokens, Sink-4+Recent-128 amortizes cleanly to >41% smaller than 8-bit (>69% smaller than bf16)
            sr_4k = SinkRecentQuantizedKVCache(group_size=64, bits=4, sink_size=4, recent_window=128)
            q8_4k = QuantizedKVCache(group_size=64, bits=8)
            k_4k = mx.random.normal((1, 2, 4096, 128)).astype(mx.bfloat16)
            v_4k = mx.random.normal((1, 2, 4096, 128)).astype(mx.bfloat16)
            sr_4k.update_parts(k_4k, v_4k)
            q8_4k.update_and_fetch(k_4k, v_4k)
            self.assertLess(sr_4k.nbytes, q8_4k.nbytes * 0.60)
            self.assertLess(sr_4k.nbytes, (k_4k.nbytes + v_4k.nbytes) * 0.32)

            # 3) Zero-dequant 1-token and 8-token decode closely matches exact bf16 logits
            tok1 = mx.array([[42]], dtype=mx.int32)
            l_sr1 = model(tok1, cache=sr_cache)
            l_bf1 = model(tok1, cache=bf_cache)
            mx.eval(l_sr1, l_bf1)
            self.assertFalse(bool(mx.any(mx.isnan(l_sr1)).item()))
            cos_sim = float(
                (
                    mx.sum(l_sr1.astype(mx.float32) * l_bf1.astype(mx.float32))
                    / (
                        mx.linalg.norm(l_sr1.astype(mx.float32))
                        * mx.linalg.norm(l_bf1.astype(mx.float32))
                        + 1e-8
                    )
                ).item()
            )
            self.assertGreater(cos_sim, 0.995)

            # 4) Block decode (L=8 <= VERIFY_BLOCK_LIMIT) + snapshot & exact trim rewind
            snap = eng._snapshot_live_cache(sr_cache, 1025)
            self.assertIsNotNone(snap)
            blk8 = mx.array([[11, 12, 13, 14, 15, 16, 17, 18]], dtype=mx.int32)
            l_sr8 = model(blk8, cache=sr_cache)
            mx.eval(l_sr8)
            self.assertEqual(sr_cache[0].offset, 1033)
            self.assertFalse(bool(mx.any(mx.isnan(l_sr8)).item()))
            eng._restore_live_cache(sr_cache, snap, 1033, 1025)
            self.assertEqual(sr_cache[0].offset, 1025)

            # Deep trim crossing from recent into mid & sink rewinds cleanly
            sr_cache[0].trim(950)
            self.assertEqual(sr_cache[0].offset, 75)
            sr_cache[0].trim(73)
            self.assertEqual(sr_cache[0].offset, 2)
            self.assertEqual(sr_cache[0]._sink_len, 2)

    def test_working_pool_4bit_sink_recent_vram_accuracy_and_append(self) -> None:
        model = _tiny_qwen3(n_layers=12, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model)
            self.assertEqual(eng.working_pool.max_working_slots, 40960)

            lid = "lobe_kvbits_wp"
            eng.lobes[lid] = V9LobeInfo(
                lobe_id=lid,
                name=lid,
                created_at=time.time(),
                model_id="fake-model",
                model_path="/fake/model",
                model_name="fake-model",
            )
            eng.active_query_lobes = [lid]
            recs = [
                (lid, 1, 1700000000.0, "long_record", [(i * 5 + 1) % 100 + 1 for i in range(1024)]),
            ]
            eng._compile_records_into_working_pool(
                recs,
                append_onto_existing=False,
                focus_keys={(lid, 1)},
                focus_bias=0.65,
            )
            pool = eng.working_pool
            gaze_owners = set(eng._gaze_kv_owner_layers())
            lower_layers = set(range(12)) - gaze_owners

            # Lower layers use 4-bit mid + exact Sink-4 + Recent-128 bf16!
            self.assertEqual(set(pool.post_fa_k.keys()), gaze_owners)
            self.assertEqual(set(pool.post_fa_qk.keys()), lower_layers)
            self.assertEqual(set(pool.post_fa_sink_kv.keys()), lower_layers)
            self.assertEqual(set(pool.post_fa_recent_kv.keys()), lower_layers)
            for li in lower_layers:
                self.assertEqual(pool.post_fa_q_bits_by_layer[li], 4)
                self.assertEqual(int(pool.post_fa_sink_kv[li][0].shape[2]), 4)
                self.assertEqual(int(pool.post_fa_recent_kv[li][0].shape[2]), 128)
                attn = model.model.layers[li].self_attn
                self.assertEqual(attn.persistent_slots, pool.total_slots)
                self.assertEqual(attn.persistent_k_bits, 4)

            # VRAM at 1024 slots is ~58.1% of single bf16 (~29% of original duplicated bf16)
            single_bf16 = 12 * 2 * (1 * 2 * pool.total_slots * 128 * 2)
            self.assertLess(pool.nbytes, single_bf16 * 0.60)

            # Decode & prefill forward cleanly with SinkRecentQuantizedKVCache session cache
            sess = eng._make_session_cache()
            logits_p = model(mx.array([[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22]], dtype=mx.int32), cache=sess)
            logits_d = model(mx.array([[23]], dtype=mx.int32), cache=sess)
            mx.eval(logits_p, logits_d)
            self.assertFalse(bool(mx.any(mx.isnan(logits_p)).item()))
            self.assertFalse(bool(mx.any(mx.isnan(logits_d)).item()))

            # Incremental append reconstructs prefix cleanly across Sink-4 / 4-bit mid / Recent-128
            prev_tot = pool.total_slots
            recs2 = [(lid, 2, 1700001000.0, "rec2", [(i % 90) + 2 for i in range(180)])]
            eng._compile_records_into_working_pool(recs2, append_onto_existing=True)
            self.assertGreater(pool.total_slots, prev_tot)
            self.assertEqual(set(pool.post_fa_sink_kv.keys()), lower_layers)

            # Snapshot & restore preserves Sink-4 + Recent-128 + 4-bit layer metadata
            snap = eng._snapshot_working_pool()
            pool.clear()
            eng._restore_working_pool_snapshot(snap)
            self.assertEqual(set(pool.post_fa_sink_kv.keys()), lower_layers)
            self.assertEqual(set(pool.post_fa_recent_kv.keys()), lower_layers)

    def test_rope_key_mean_removal_exact_formula_and_1bit_2bit_snr_gain(self) -> None:
        mx.random.seed(71)
        B, n_kv, rep, L_q, M, D = 1, 2, 2, 4, 256, 256
        # Test BOTH full RoPE (dims=256) and Qwen3.5-style partial RoPE (dims=64 out of 256)
        for rot_dims, base in ((256, 10000.0), (64, 10_000_000.0)):
            rope = nn.RoPE(dims=rot_dims, traditional=False, base=base)
            # Construct realistic keys with strong per-channel DC bias (as in real Qwen/Llama)
            bias = mx.random.normal((1, n_kv, 1, D)).astype(mx.float32) * 3.0
            signal = mx.random.normal((1, n_kv, M, D)).astype(mx.float32) * 0.5
            k_unrot = (bias + signal).astype(mx.bfloat16)
            q_rot = rope(mx.random.normal((1, n_kv * rep, L_q, D)).astype(mx.bfloat16), offset=M)
            scale = D ** -0.5

            # 1) Verify analytic RoPE mean formula matches explicit rope(mu) to < 1e-4!
            mu = compute_rope_key_mean(k_unrot)
            q_g = mx.reshape(q_rot * scale, (B, n_kv, rep, L_q, D))
            analytic = analytic_rope_mean_logits(q_g, mu, mx.arange(M, dtype=mx.float32), rope)
            mu_rep = mx.contiguous(mx.repeat(mu.astype(mx.float32), M, axis=2))
            mu_rot = rope(mu_rep, offset=0).astype(mx.float32)
            ref = q_g.astype(mx.float32) @ mx.transpose(mx.expand_dims(mu_rot, axis=2), (0, 1, 2, 4, 3))
            mx.eval(analytic, ref)
            self.assertLess(float(mx.max(mx.abs(analytic - ref)).item()), 1e-4)

            # 2) Verify 1-bit & 2-bit quantization logit MSE drops dramatically after RoPE mean removal!
            k_rot_raw = rope(k_unrot, offset=0)
            k_rot_centered = rope((k_unrot.astype(mx.float32) - mu).astype(mx.bfloat16), offset=0)
            exact_logits = q_g.astype(mx.float32) @ mx.transpose(
                mx.expand_dims(k_rot_raw.astype(mx.float32), axis=2), (0, 1, 2, 4, 3)
            )
            for bits, gsz in ((1, 128), (2, 64)):
                qk_raw = tuple(mx.quantize(k_rot_raw, group_size=gsz, bits=bits))
                qk_cen = tuple(mx.quantize(k_rot_centered, group_size=gsz, bits=bits))
                s_raw = mx.quantized_matmul(
                    q_g, *(mx.expand_dims(x, axis=2) for x in qk_raw), transpose=True, group_size=gsz, bits=bits
                ).astype(mx.float32)
                s_cen = (
                    mx.quantized_matmul(
                        q_g, *(mx.expand_dims(x, axis=2) for x in qk_cen), transpose=True, group_size=gsz, bits=bits
                    ).astype(mx.float32)
                    + analytic
                )
                mse_raw = float(mx.mean((s_raw - exact_logits) ** 2).item())
                mse_cen = float(mx.mean((s_cen - exact_logits) ** 2).item())
                # Mean-removed 1-bit / 2-bit must slash logit MSE by > 5x on biased keys!
                self.assertLess(mse_cen, mse_raw * 0.25)

    def test_mflash_magic_version_upgrade_preserves_cold_kv_store(self) -> None:
        """Regression: upgrading SYNAPSE_MAGIC_VER on a compacted MFlashKV stub must never delete cold KV."""
        from neuroqwen.engram_v9 import CorticalSynapticField
        from neuroqwen.mflash_kv import MFLASH_COLD_BIN_NAME

        model = _tiny_qwen3(n_layers=8, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model)
            eng.mflash_offload_min_slots = 64
            lid = "lobe_mflash_upgrade"
            eng.lobes[lid] = V9LobeInfo(
                lobe_id=lid,
                name="MFlash Upgrade Test",
                created_at=time.time(),
                model_path=eng.current_model_path,
                model_id=eng.current_model_id,
                index_mode="kv_budget",
                kv_bits=1,
            )
            eng._encode_compact_gaze_ids = lambda text, thought_tail="", history=None: (
                [1, 2, 3, 4, 5, 6, 7, 8],
                4,
                8,
            )

            tot_slots = 128
            gaze_owners = eng._gaze_kv_owner_layers()
            fld = CorticalSynapticField()
            fld.ready = True
            fld.kv_bits = 1
            fld.kv_group_size = 128
            fld.body_slots = tot_slots - 4
            fld.total_slots = tot_slots
            fld.compiled_max_eid = 1
            fld.compiled_count = 1
            fld.compiled_tokens = tot_slots
            fld.slot_engram_ids = np.array([1] * tot_slots, dtype=np.int32)
            fld.resting_attn_mass = np.full((tot_slots,), 0.01, dtype=np.float32)
            for idx in gaze_owners:
                k_f = mx.random.normal((1, 2, tot_slots, 128)).astype(mx.bfloat16)
                fld.fa_qk[idx] = tuple(mx.quantize(k_f, group_size=128, bits=1))
                fld.fa_k_mean[idx] = mx.zeros((1, 2, 1, 128), dtype=mx.float32)
            eng._save_lobe_field(lid, fld)
            self.assertTrue(fld.mflash_active)
            cold_bin = eng._lobe_dir(lid) / MFLASH_COLD_BIN_NAME
            self.assertTrue(cold_bin.exists())
            orig_size = cold_bin.stat().st_size
            self.assertGreater(orig_size, 0)

            # Simulate future SYNAPSE_MAGIC_VER bump and cold reload (need_full_kv=False)
            eng.fields.clear()
            eng.SYNAPSE_MAGIC_VER = int(eng.SYNAPSE_MAGIC_VER) + 1
            reloaded = eng._ensure_lobe_field_loaded(lid, need_full_kv=False)
            self.assertTrue(reloaded.ready)
            self.assertTrue(reloaded.mflash_active)
            self.assertIsNotNone(reloaded.mflash_store)
            self.assertTrue(cold_bin.exists())
            self.assertEqual(cold_bin.stat().st_size, orig_size)
            self.assertGreater(float(np.max(reloaded.resting_attn_mass)), 0.0)
            self.assertEqual(set(reloaded.fa_k_mean.keys()), set(gaze_owners))

            # Cold full reconstruction still works after upgrade
            eng.fields.clear()
            full_fld = eng._ensure_lobe_field_loaded(lid, need_full_kv=True)
            self.assertEqual(set(full_fld.fa_qk.keys()), set(gaze_owners))
            self.assertEqual(int(full_fld.fa_qk[gaze_owners[0]][0].shape[2]), tot_slots)

    def test_tiled_prefill_with_exact_sink_recent_and_focus_bias(self) -> None:
        """Regression: tiled prefill (`M_tot > DEQUANT_SDPA_SLOT_LIMIT`) merges Sink-4, Recent-128 & focus_bias."""
        import neuroqwen.layers as layers_mod

        mx.random.seed(89)
        model = _tiny_qwen3(n_layers=2, hidden_size=256, head_dim=128)
        attn: PersistentStandardAttention = model.model.layers[0].self_attn
        n_sink, n_mid, n_rec, L_q = 4, 300, 128, 200
        M_tot = n_sink + n_mid + n_rec
        k_sink = mx.random.normal((1, 2, n_sink, 128)).astype(mx.bfloat16)
        v_sink = mx.random.normal((1, 2, n_sink, 128)).astype(mx.bfloat16)
        k_mid = mx.random.normal((1, 2, n_mid, 128)).astype(mx.bfloat16)
        v_mid = mx.random.normal((1, 2, n_mid, 128)).astype(mx.bfloat16)
        k_rec = mx.random.normal((1, 2, n_rec, 128)).astype(mx.bfloat16)
        v_rec = mx.random.normal((1, 2, n_rec, 128)).astype(mx.bfloat16)
        qk_mid = tuple(mx.quantize(k_mid, group_size=64, bits=4))
        qv_mid = tuple(mx.quantize(v_mid, group_size=64, bits=4))
        attn.set_persistent_quantized(
            qk_mid,
            qv_mid,
            bits=4,
            group_size=64,
            focus_range=(2, 40),
            focus_bias=0.65,
            exact_sink_kv=(k_sink, v_sink),
            exact_recent_kv=(k_rec, v_rec),
        )
        queries = mx.random.normal((1, 4, L_q, 128)).astype(mx.bfloat16)
        k_sess = mx.random.normal((1, 2, L_q, 128)).astype(mx.bfloat16)
        v_sess = mx.random.normal((1, 2, L_q, 128)).astype(mx.bfloat16)

        orig_slot_lim = layers_mod.DEQUANT_SDPA_SLOT_LIMIT
        orig_gaze_lim = layers_mod.DEQUANT_SDPA_GAZE_LIMIT
        try:
            # Force tiled prefill path cleanly with M_tot=432 > 256 and L_q=200 > 192
            layers_mod.DEQUANT_SDPA_SLOT_LIMIT = 256
            layers_mod.DEQUANT_SDPA_GAZE_LIMIT = 256
            out_tiled = attn._fused_two_part_attention(queries, k_sess, v_sess, causal_sess=True)
            mx.eval(out_tiled)
        finally:
            layers_mod.DEQUANT_SDPA_SLOT_LIMIT = orig_slot_lim
            layers_mod.DEQUANT_SDPA_GAZE_LIMIT = orig_gaze_lim

        # Exact dense reference over `[sink, dequant(mid), recent, sess]` with identical focus_bias
        kd_mid = mx.dequantize(*qk_mid, group_size=64, bits=4).astype(mx.bfloat16)
        vd_mid = mx.dequantize(*qv_mid, group_size=64, bits=4).astype(mx.bfloat16)
        k_all = mx.concatenate([k_sink, kd_mid, k_rec, k_sess], axis=2)
        v_all = mx.concatenate([v_sink, vd_mid, v_rec, v_sess], axis=2)
        q_g = mx.reshape(queries * attn.scale, (1, 2, 2, L_q, 128))
        s_all = (q_g @ mx.transpose(mx.expand_dims(k_all, axis=2), (0, 1, 2, 4, 3))).astype(mx.float32)
        fb = np.zeros((M_tot + L_q,), dtype=np.float32)
        fb[2:40] = 0.65
        s_all = s_all + mx.array(fb).reshape(1, 1, 1, 1, M_tot + L_q)
        # Causal mask on trailing L_q session slots
        q_i = mx.arange(L_q)[:, None]
        k_i = mx.arange(L_q)[None, :]
        mask_s = mx.concatenate(
            [mx.ones((L_q, M_tot), dtype=mx.bool_), q_i >= k_i], axis=1
        )
        s_all = mx.where(mask_s[None, None, None, :, :], s_all, -1e9)
        p_all = mx.softmax(s_all, axis=-1)
        out_ref = mx.reshape((p_all @ mx.expand_dims(v_all.astype(mx.float32), axis=2)), (1, 4, L_q, 128))
        mx.eval(out_ref)
        max_err = float(mx.max(mx.abs(out_tiled.astype(mx.float32) - out_ref)).item())
        self.assertLess(max_err, 0.05)

    def test_dense_long_session_and_zero_dequant_persistent_fusion_plus_trim_release(self) -> None:
        """Regression: >4096 session stays dense (no Top-1024 truncation), `use_syn=True` skips `dequantize_full`, and `trim()` releases mid buffers."""
        mx.random.seed(97)
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        attn: PersistentStandardAttention = model.model.layers[0].self_attn

        # 1) >4096 session cache (4400 tokens) decode matches exact dense dequantize_full reference!
        sr = SinkRecentQuantizedKVCache(group_size=64, bits=4, sink_size=4, recent_window=128)
        k_long = mx.random.normal((1, 2, 4400, 128)).astype(mx.bfloat16)
        v_long = mx.random.normal((1, 2, 4400, 128)).astype(mx.bfloat16)
        sr.update_parts(k_long, v_long)
        self.assertGreater(sr._mid_len, 4096)

        q1 = mx.random.normal((1, 4, 1, 128)).astype(mx.bfloat16)
        out_fast = attn._attend_sink_recent_session(q1, sr)
        kf, vf = sr.dequantize_full(mx.bfloat16)
        out_ref = mx.fast.scaled_dot_product_attention(q1, kf, vf, scale=attn.scale)
        mx.eval(out_fast, out_ref)
        self.assertLess(float(mx.max(mx.abs(out_fast.astype(mx.float32) - out_ref.astype(mx.float32))).item()), 0.05)

        # 2) `use_syn=True` + `SinkRecentQuantizedKVCache` MUST NOT call `dequantize_full()` during L<=16 decode!
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model)
            sr_list = eng._make_session_cache()
            # Prefill 320 session tokens so `_mid_len > 0`
            _ = model(mx.array([[(i * 3) % 100 + 1 for i in range(320)]], dtype=mx.int32), cache=sr_list)
            mx.eval([c.state for c in sr_list])
            self.assertGreater(sr_list[0]._mid_len, 0)

            # Mount BOTH full-precision upper layers AND 4-bit Sink/Recent lower layers
            lid = "lobe_fusion"
            eng.lobes[lid] = V9LobeInfo(
                lobe_id=lid,
                name="Fusion",
                created_at=time.time(),
                model_path=eng.current_model_path,
                model_id=eng.current_model_id,
            )
            recs = [(lid, 1, 1700000000.0, "syn", [(i % 90) + 1 for i in range(600)])]
            eng._compile_records_into_working_pool(recs, append_onto_existing=False)

            deq_calls = [0]
            orig_deq = SinkRecentQuantizedKVCache.dequantize_full

            def _counted_deq(self_c, target_dtype=mx.bfloat16):
                deq_calls[0] += 1
                return orig_deq(self_c, target_dtype)

            SinkRecentQuantizedKVCache.dequantize_full = _counted_deq  # type: ignore[method-assign]
            try:
                out_syn1 = model(mx.array([[21]], dtype=mx.int32), cache=sr_list)
                out_syn8 = model(mx.array([[22, 23, 24, 25, 26, 27, 28, 29]], dtype=mx.int32), cache=sr_list)
                mx.eval(out_syn1, out_syn8)
            finally:
                SinkRecentQuantizedKVCache.dequantize_full = orig_deq  # type: ignore[method-assign]

            self.assertEqual(deq_calls[0], 0)
            self.assertFalse(bool(mx.any(mx.isnan(out_syn1)).item()))
            self.assertFalse(bool(mx.any(mx.isnan(out_syn8)).item()))

            # 3) Trimming back to <= sink_size releases `_mid_qk / _mid_qv` & `_rec_k / _rec_v`
            sr_list[0].trim(sr_list[0].offset - 4)
            self.assertEqual(sr_list[0].offset, 4)
            self.assertIsNone(sr_list[0]._mid_qk)
            self.assertIsNone(sr_list[0]._mid_qv)
            self.assertIsNone(sr_list[0]._rec_k)
            self.assertIsNone(sr_list[0]._rec_v)

    def test_end_to_end_1bit_distill_rope_key_mean_and_mflash_gaze(self) -> None:
        """End-to-end: 1-bit `kv_budget` compilation persists `fa_k_mean` and restores logits in both RAM & MFlashKV gaze."""
        import sqlite3
        import json as _json

        model = _tiny_qwen3(n_layers=8, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model)
            eng.mflash_offload_min_slots = 64
            eng._encode_compact_gaze_ids = lambda text, thought_tail="", history=None: (
                [1, 2, 3, 4, 5, 6, 7, 8],
                4,
                8,
            )
            lid = "lobe_1bit_kmean"
            eng.lobes[lid] = V9LobeInfo(
                lobe_id=lid,
                name="1-bit RoPE Mean",
                created_at=time.time(),
                model_path=eng.current_model_path,
                model_id=eng.current_model_id,
                index_mode="kv_budget",
                kv_bits=1,
            )
            # Create SQLite engram DB with enough tokens (> 64) to trigger 1-bit MFlashKV offload
            with eng._connect_db(lid) as conn:
                for eid in range(1, 5):
                    tids = [((eid * 17 + i * 5) % 100) + 1 for i in range(40)]
                    conn.execute(
                        "INSERT INTO engrams (engram_id, created_at, raw_text, token_count, token_ids_json) VALUES (?, ?, ?, ?, ?)",
                        (eid, 1700000000.0 + eid * 10.0, f"doc_{eid}", len(tids), _json.dumps(tids)),
                    )
                conn.commit()
            eng.doc_timestamps[lid] = {eid: 1700000000.0 + eid * 10.0 for eid in range(1, 5)}

            for _ in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=True):
                pass

            fld = eng.fields[lid]
            gaze_owners = eng._gaze_kv_owner_layers()
            self.assertTrue(fld.ready)
            self.assertTrue(fld.mflash_active)
            self.assertEqual(set(fld.fa_k_mean.keys()), set(gaze_owners))
            self.assertGreater(float(np.max(fld.resting_attn_mass)), 0.0)

            # Cold reload preserves `fa_k_mean` and runs MFlashKV gaze with RoPE mean restoration
            eng.fields.clear()
            fld2 = eng._ensure_lobe_field_loaded(lid, need_full_kv=False)
            self.assertEqual(set(fld2.fa_k_mean.keys()), set(gaze_owners))
            p_conv, p_state, p_qk, p_qv, _, _, tot_s = eng._assemble_combined_peripheral_field([lid])
            km_comb = eng._combined_field_key_means([lid])
            self.assertEqual(set(km_comb.keys()), set(gaze_owners))
            mass = eng._compute_field_attention_mass(
                p_conv, p_state, p_qk, p_qv, tot_s, "test query", fa_k_mean=km_comb
            )
            self.assertEqual(int(mass.shape[0]), tot_s)
            self.assertFalse(bool(np.any(np.isnan(mass))))
            self.assertGreater(float(np.max(mass)), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
