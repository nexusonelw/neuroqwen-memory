"""Unit tests for MiniMax M4-inspired memory compression upgrades in NeuroQwen v9:
  1) 1-bit K-only + lean gs=128 + gaze-layer residency + lossless tail_v incremental append
  2) Mini-MFlashKV: 16-token block-compressed Key index + 4 KiB-aligned SSD cold KV paging
     with lookahead async prefetch & LogSumExp-calibrated two-stage Gaze
  3) Quantized Session KV Cache (`QuantizedKVCache` 8-bit) with hybrid cache snapshot/trim
     and persistent-synapse fusion compatibility

Run: .venv/bin/python -m unittest tests/test_mflash_and_session_quant.py -v
"""

from __future__ import annotations

import json
import tempfile
import time
import types
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models import qwen3, qwen3_next
from mlx_lm.models.cache import ArraysCache, KVCache, QuantizedKVCache, make_prompt_cache

from neuroqwen.engram_v9 import (
    CorticalSynapticField,
    SubconsciousEngramEngine,
    V9LobeInfo,
    WorkingSynapsePool,
)
from neuroqwen.layers import FunnelQuantWindow, PersistentStandardAttention
from neuroqwen.mflash_kv import (
    MFLASH_BLOCK_IDX_NAME,
    MFLASH_BLOCK_TOKENS,
    MFLASH_COLD_BIN_NAME,
    MFLASH_COLD_META_NAME,
    MFLASH_HOT_META_NAME,
    MFLASH_PAGE_ALIGN,
    MFlashKVStore,
)


def _tiny_qwen3_hd128(n_layers: int = 12) -> qwen3.Model:
    args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=256,
        num_hidden_layers=n_layers,
        intermediate_size=256,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        head_dim=128,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    mx.random.seed(19)
    model = qwen3.Model(args)
    model.set_dtype(mx.bfloat16)
    for idx, lyr in enumerate(model.model.layers):
        lyr.self_attn = PersistentStandardAttention(lyr.self_attn, layer_idx=idx)
    return model


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [(ord(ch) % 100) + 1 for ch in text[:10]]


def _make_engine(root: Path, model: qwen3.Model, mflash_min_slots: int = 512) -> SubconsciousEngramEngine:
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
    eng.session_kv_quant_bits = 8
    eng.mflash_offload_min_slots = mflash_min_slots
    eng._topology_cache = {}
    eng.last_live_mount = {}
    eng.last_gaze = {}
    return eng


class MFlashKVStoreTests(unittest.TestCase):
    def test_build_4k_aligned_pages_exact_roundtrip_and_prefetch(self) -> None:
        mx.random.seed(5)
        total_slots = 1030  # non-multiple of 16 to verify partial trailing block handling
        fa_qk = {}
        for l_idx in (8, 9, 10, 11):
            k = mx.random.normal((1, 2, total_slots, 128)).astype(mx.bfloat16)
            fa_qk[l_idx] = mx.quantize(k, group_size=128, bits=1)
        mx.eval([x for tup in fa_qk.values() for x in tup])

        with tempfile.TemporaryDirectory() as tmp:
            ldir = Path(tmp)
            store = MFlashKVStore.build_and_save(
                ldir,
                fa_qk,
                total_slots=total_slots,
                kv_bits=1,
                kv_group_size=128,
                head_dim_by_layer={i: 128 for i in fa_qk},
                source_sig="sig_v1",
            )
            try:
                # 1) Every layer page MUST be aligned to 4 KiB NVMe page size
                for lm in store.layers_meta.values():
                    self.assertEqual(int(lm["page_bytes"]) % MFLASH_PAGE_ALIGN, 0)
                    self.assertEqual(int(lm["base_offset"]) % MFLASH_PAGE_ALIGN, 0)

                # 2) Hot block index in RAM is much smaller than full per-token K
                full_bytes = sum(x.nbytes for tup in fa_qk.values() for x in tup)
                self.assertLess(store.nbytes, full_bytes)

                # 3) Lookahead async prefetch + exact bit-for-bit reconstruction including tail block
                last_blk = store.n_blocks - 1
                sel_blks = [0, 5, 6, 7, last_blk]
                store.prefetch_blocks_async([9, 10], sel_blks)
                for li in (8, 9, 10, 11):
                    sub_qk, slot_ids = store.fetch_blocks_quant(li, sel_blks)
                    mx.eval(*sub_qk)
                    self.assertEqual(int(slot_ids[-1]), total_slots - 1)
                    ref_kw = np.asarray(fa_qk[li][0])[:, :, slot_ids, :]
                    ref_ks = np.asarray(fa_qk[li][1].view(mx.uint16))[:, :, slot_ids, :]
                    ref_kb = np.asarray(fa_qk[li][2].view(mx.uint16))[:, :, slot_ids, :]
                    np.testing.assert_array_equal(np.asarray(sub_qk[0]), ref_kw)
                    np.testing.assert_array_equal(np.asarray(sub_qk[1].view(mx.uint16)), ref_ks)
                    np.testing.assert_array_equal(np.asarray(sub_qk[2].view(mx.uint16)), ref_kb)

                # 4) Full layer reconstruction matches original tensor bit-for-bit
                full_8 = store.reconstruct_full_layer_quant(8)
                np.testing.assert_array_equal(np.asarray(full_8[0]), np.asarray(fa_qk[8][0]))
                np.testing.assert_array_equal(np.asarray(full_8[1].view(mx.uint16)), np.asarray(fa_qk[8][1].view(mx.uint16)))
                np.testing.assert_array_equal(np.asarray(full_8[2].view(mx.uint16)), np.asarray(fa_qk[8][2].view(mx.uint16)))
            finally:
                store.close()

            # 5) Fast reload validates signature & rejects mismatched signature
            reloaded = MFlashKVStore.load_if_valid(ldir, "sig_v1", required_layers=[8, 9, 10, 11])
            self.assertIsNotNone(reloaded)
            reloaded.close()
            self.assertIsNone(MFlashKVStore.load_if_valid(ldir, "wrong_sig", required_layers=[8, 9, 10, 11]))

    def test_mflash_two_stage_gaze_matches_full_slot_peaks(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=2)
        attn: PersistentStandardAttention = model.model.layers[0].self_attn
        mx.random.seed(21)
        total_slots = 1024
        k_raw = mx.random.normal((1, 2, total_slots, 128)).astype(mx.bfloat16) * 0.4
        q_tail = mx.random.normal((1, 4, 6, 128)).astype(mx.bfloat16)
        # Plant a strong semantic needle in block #27 (slots 432..447) aligned with q_tail
        needle_dir = mx.mean(q_tail[:, :2, :, :], axis=2, keepdims=True)  # (1, 2, 1, 128)
        k_np = np.array(k_raw.astype(mx.float32))
        n_np = np.array(needle_dir.astype(mx.float32))
        k_np[:, :, 432:448, :] = n_np * 3.0
        k_planted = mx.array(k_np, dtype=mx.bfloat16)
        qk = mx.quantize(k_planted, group_size=128, bits=1)
        mx.eval(*qk)

        full_mass = np.asarray(
            attn.compute_persistent_slot_attention(q_tail, qk_override=qk, agg_mode="max"),
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = MFlashKVStore.build_and_save(
                Path(tmp),
                {0: qk},
                total_slots=total_slots,
                kv_bits=1,
                kv_group_size=128,
                head_dim_by_layer={0: 128},
                source_sig="gaze_test",
            )
            try:
                mf_mass = attn.compute_mflash_slot_attention(
                    q_tail, store, layer_idx=0, agg_mode="max", top_k_blocks=16
                )
            finally:
                store.close()
        self.assertIsNotNone(mf_mass)
        self.assertEqual(mf_mass.shape, (total_slots,))
        # Peak slot MUST land inside the planted needle block [432..447]
        self.assertTrue(432 <= int(np.argmax(full_mass)) < 448)
        self.assertTrue(432 <= int(np.argmax(mf_mass)) < 448)
        # LogSumExp background tail calibration keeps probability scale tightly aligned
        self.assertAlmostEqual(
            float(mf_mass[432:448].max()),
            float(full_mass[432:448].max()),
            delta=0.08,
        )


class EngineMFlashAndQuantSessionTests(unittest.TestCase):
    def test_1bit_mflash_offload_fast_reload_and_incremental_append(self) -> None:
        model = _tiny_qwen3_hd128(n_layers=12)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model, mflash_min_slots=512)
            lid = "lobe_mflash"
            eng.lobes[lid] = V9LobeInfo(
                lobe_id=lid,
                name=lid,
                created_at=time.time(),
                model_id="fake-model",
                model_path="/fake/model",
                model_name="fake-model",
                slot_budget=256,
                compile_policy="uncapped",
                kv_bits=1,
                index_mode="kv_budget",
            )
            eng.fields[lid] = CorticalSynapticField()
            eng.doc_timestamps[lid] = {}

            base_ts = 1700000000.0
            with eng._connect_db(lid) as conn:
                for i in range(6):
                    tids = [((i * 23 + j) % 120) + 1 for j in range(160)]
                    conn.execute(
                        "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) VALUES (?, ?, ?, ?);",
                        (base_ts + i * 5.0, f"doc_{i}", len(tids), json.dumps(tids)),
                    )
            eng._refresh_lobe_timestamps(lid)

            # 1) Compile -> total_slots > 512 triggers automatic MFlashKV SSD offload!
            done = None
            for evt in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=True):
                if evt.get("stage") == "done":
                    done = evt
            self.assertIsNotNone(done)
            fld = eng.fields[lid]
            self.assertTrue(fld.mflash_active)
            self.assertIsNotNone(fld.mflash_store)
            self.assertEqual(fld.fa_qk, {}, "Full per-token K must be released from RAM once MFlashKV offloads")
            self.assertEqual(fld.fa_qv, {}, "1-bit K-only must NEVER hold dead V in RAM")
            ldir = eng._lobe_dir(lid)
            for fn in (MFLASH_COLD_BIN_NAME, MFLASH_COLD_META_NAME, MFLASH_BLOCK_IDX_NAME, MFLASH_HOT_META_NAME):
                self.assertTrue((ldir / fn).exists(), f"Missing {fn}")

            # 2) Fast cold-boot reload restores MFlashKV directly without hydrating full per-token K
            eng.fields[lid].clear()
            reloaded = eng._ensure_lobe_field_loaded(lid)
            self.assertTrue(reloaded.ready)
            self.assertTrue(reloaded.mflash_active)
            self.assertEqual(reloaded.fa_qk, {})
            self.assertIsNotNone(reloaded.mflash_store)

            # 3) Single-lobe assembly exposes MFlashKVStore for two-stage Gaze & runs cleanly
            p_conv, p_state, p_qk, p_qv, _, rest_m, tot_s = eng._assemble_combined_peripheral_field([lid])
            self.assertEqual(tot_s, reloaded.total_slots)
            self.assertEqual(p_qv, {})
            self.assertTrue(all(isinstance(v, MFlashKVStore) for v in p_qk.values()))
            mass = eng._compute_field_attention_mass(p_conv, p_state, p_qk, p_qv, tot_s, "doc_0")
            self.assertEqual(mass.shape, (tot_s,))
            self.assertFalse(bool(np.isnan(mass).any()))

            # 4) Incremental append reconstructs K from SSD + seeds tail_v and re-offloads cleanly
            with eng._connect_db(lid) as conn:
                tids = [(j % 120) + 1 for j in range(180)]
                conn.execute(
                    "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) VALUES (?, ?, ?, ?);",
                    (base_ts + 100.0, "doc_inc", len(tids), json.dumps(tids)),
                )
            eng._refresh_lobe_timestamps(lid)
            done2 = None
            for evt in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=False):
                if evt.get("stage") == "done":
                    done2 = evt
            self.assertIsNotNone(done2)
            fld2 = eng.fields[lid]
            self.assertTrue(fld2.mflash_active)
            self.assertEqual(int(np.count_nonzero(fld2.slot_engram_ids >= 0)), 6 * 160 + 180)
            fld2.clear()

    def test_quantized_session_cache_snapshot_trim_and_persistent_fusion(self) -> None:
        # 1) Hybrid GDN + QuantizedKVCache snapshot/trim/restore works seamlessly
        args = qwen3_next.ModelArgs(
            model_type="qwen3_next",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            linear_num_value_heads=4,
            linear_num_key_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            num_experts=0,
            num_experts_per_tok=1,
            decoder_sparse_step=1,
            shared_expert_intermediate_size=128,
            mlp_only_layers=[0, 1, 2, 3],
            moe_intermediate_size=128,
            rms_norm_eps=1e-6,
            vocab_size=100,
            num_key_value_heads=2,
            rope_theta=10000.0,
            partial_rotary_factor=0.25,
            max_position_embeddings=4096,
            head_dim=64,
            full_attention_interval=4,
        )
        mx.random.seed(42)
        h_model = qwen3_next.Model(args)
        eng = object.__new__(SubconsciousEngramEngine)
        eng.session_kv_quant_bits = 8
        eng.brain = types.SimpleNamespace(model=h_model, text_model=h_model.model)
        # Attach head_dim on full-attention layer so _make_session_cache upgrades it
        h_model.model.layers[3].self_attn.head_dim = 64
        cache = eng._make_session_cache()
        self.assertIsInstance(cache[0], ArraysCache)
        self.assertIsInstance(cache[3], QuantizedKVCache)
        self.assertEqual(cache[3].bits, 8)

        a = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32)
        b = mx.array([[9, 10, 11, 12]], dtype=mx.int32)
        h_model(a, cache=cache)
        snap = eng._snapshot_live_cache(cache, 8)
        self.assertIsNotNone(snap)
        h_model(b, cache=cache)
        self.assertEqual(cache[3].offset, 12)
        eng._restore_live_cache(cache, snap, 12, 8)
        self.assertEqual(cache[3].offset, 8)

        # 2) PersistentStandardAttention with BOTH WorkingSynapsePool AND QuantizedKVCache!
        q_model = _tiny_qwen3_hd128(n_layers=2)
        attn: PersistentStandardAttention = q_model.model.layers[0].self_attn
        k_mem = mx.random.normal((1, 2, 32, 128)).astype(mx.bfloat16)
        v_mem = mx.random.normal((1, 2, 32, 128)).astype(mx.bfloat16)
        attn.set_persistent(k_mem, v_mem, body_slots=32)
        qc = QuantizedKVCache(group_size=64, bits=8)
        x = mx.random.normal((1, 6, 256)).astype(mx.bfloat16)
        out = attn(x, mask=None, cache=qc)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 6, 256))
        self.assertFalse(bool(mx.any(mx.isnan(out)).item()))
        self.assertEqual(qc.offset, 6)

    def test_splash_block_verify_gdn_int8_and_vocab_subset(self) -> None:
        from neuroqwen.layers import PersistentGatedDeltaNet
        from neuroqwen.surgery import BioBrainEngine

        # 1) L=16 zero-copy / zero-dequant block verification with fused logsumexp
        q_model = _tiny_qwen3_hd128(n_layers=2)
        attn: PersistentStandardAttention = q_model.model.layers[0].self_attn
        mx.random.seed(77)
        k_mem = mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16)
        v_mem = mx.random.normal((1, 2, 64, 128)).astype(mx.bfloat16)
        attn.set_persistent(k_mem, v_mem, body_slots=64)
        self.assertEqual(attn.VERIFY_BLOCK_LIMIT, 16)
        qc = QuantizedKVCache(group_size=64, bits=8)
        x16 = mx.random.normal((1, 16, 256)).astype(mx.bfloat16)
        out16 = attn(x16, mask=None, cache=qc)
        mx.eval(out16)
        self.assertEqual(out16.shape, (1, 16, 256))
        self.assertFalse(bool(mx.any(mx.isnan(out16)).item()))

        # Also verify Branch 0 (full-precision bfloat16 working pool) for L=16 block verify
        attn.set_persistent_full_precision(k_mem, v_mem, body_slots=64)
        qc_fp = QuantizedKVCache(group_size=64, bits=8)
        out16_fp = attn(x16, mask=None, cache=qc_fp)
        mx.eval(out16_fp)
        self.assertEqual(out16_fp.shape, (1, 16, 256))
        self.assertFalse(bool(mx.any(mx.isnan(out16_fp)).item()))

        # 2) PersistentGatedDeltaNet INT8 body_state residency & recurrent snapshot/restore
        gdn = PersistentGatedDeltaNet(types.SimpleNamespace(), layer_idx=0)
        conv_s = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
        fast_s = mx.random.normal((1, 4, 64, 64)).astype(mx.float32)
        gdn.set_body_checkpoint(conv_s, fast_s)
        self.assertTrue(gdn.has_body_checkpoint)
        self.assertIsNotNone(getattr(gdn, "_body_state_q", None))
        restored_s = gdn.body_state
        self.assertEqual(restored_s.dtype, mx.float32)
        self.assertEqual(restored_s.shape, (1, 4, 64, 64))

        arr_cache = ArraysCache(size=2)
        arr_cache[0] = conv_s
        arr_cache[1] = fast_s
        snap = PersistentGatedDeltaNet.snapshot_recurrent(arr_cache)
        arr_cache[1] = mx.zeros_like(fast_s)
        PersistentGatedDeltaNet.restore_recurrent(arr_cache, snap)
        np.testing.assert_allclose(np.asarray(arr_cache[1]), np.asarray(fast_s), atol=1e-5)

        # 3) Splash kQwenDraftVocabulary subset mapping & LookupIndex draft proposer
        meta = (BioBrainEngine.QWEN_DRAFT_VOCAB_HEAD, 248320 - BioBrainEngine.QWEN_DRAFT_VOCAB_TAIL, 248320)
        self.assertEqual(BioBrainEngine.map_subset_token_id(100, meta), 100)
        self.assertEqual(
            BioBrainEngine.map_subset_token_id(BioBrainEngine.QWEN_DRAFT_VOCAB_HEAD + 5, meta),
            248000 + 5,
        )
        hist = [10, 20, 30, 41, 42, 43, 44, 99, 10, 20, 30]
        draft_prop = BioBrainEngine.propose_lookup_draft_tokens(hist, max_draft=4, min_ngram=3)
        self.assertEqual(draft_prop, [41, 42, 43, 44])

        # 4) Lossless 1-pass verify_speculative_block matches step-by-step greedy AR bit-for-bit
        brain = object.__new__(BioBrainEngine)
        brain.model = q_model
        brain.model_family = "standard_fa"
        c_ar = make_prompt_cache(q_model)
        c_sp = make_prompt_cache(q_model)
        pref = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        l_ar0 = q_model(pref, cache=c_ar)
        l_sp0 = q_model(pref, cache=c_sp)
        tok0 = int(mx.argmax(l_ar0[:, -1, :], axis=-1).item())
        self.assertEqual(tok0, int(mx.argmax(l_sp0[:, -1, :], axis=-1).item()))

        ar_toks = []
        cur_t = tok0
        for _ in range(3):
            lg = q_model(mx.array([[cur_t]], dtype=mx.int32), cache=c_ar)
            cur_t = int(mx.argmax(lg[:, -1, :], axis=-1).item())
            ar_toks.append(cur_t)

        wrong_tok = (ar_toks[1] + 7) % 100
        emitted, n_acc = brain.verify_speculative_block(
            anchor_token=tok0,
            draft_tokens=[ar_toks[0], ar_toks[1], wrong_tok],
            cache=c_sp,
        )
        self.assertEqual(n_acc, 2)
        self.assertEqual(emitted, ar_toks[:3])
        self.assertEqual(c_sp[0].offset, 4 + 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
