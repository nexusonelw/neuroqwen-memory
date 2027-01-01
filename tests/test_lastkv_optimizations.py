"""Unit tests for LastKV-inspired KV cache, disk, speed, context-capacity, and retrieval optimizations.

Run: .venv/bin/python -m unittest tests/test_lastkv_optimizations.py -v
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
from mlx_lm.models import qwen3
from mlx_lm.models.cache import QuantizedKVCache

from neuroqwen import index_storage
from neuroqwen.engram_v9 import (
    CorticalSynapticField,
    NeuralMultiScaleIndex,
    SubconsciousEngramEngine,
    V9LobeInfo,
    WorkingSynapsePool,
)
from neuroqwen.layers import PersistentStandardAttention
from neuroqwen.mflash_kv import MFLASH_COLD_BIN_NAME, MFLASH_HOT_META_NAME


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
    mx.random.seed(23)
    model = qwen3.Model(args)
    model.set_dtype(mx.bfloat16)
    for idx, lyr in enumerate(model.model.layers):
        lyr.self_attn = PersistentStandardAttention(lyr.self_attn, layer_idx=idx)
    return model


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [(ord(ch) % 100) + 1 for ch in text[:10]]


def _make_engine(
    root: Path,
    model: qwen3.Model,
    *,
    mflash_min_slots: int = 512,
    working_pool_lower_kv_bits: int = 8,
) -> SubconsciousEngramEngine:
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
    eng.working_pool_lower_kv_bits = working_pool_lower_kv_bits
    eng.mflash_offload_min_slots = mflash_min_slots
    eng._topology_cache = {}
    eng.last_live_mount = {}
    eng.last_gaze = {}
    return eng


class LastKVOptimizationTests(unittest.TestCase):
    def test_mflash_single_source_disk_compaction_and_cold_incremental_append(self) -> None:
        model = _tiny_qwen3(n_layers=12)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model, mflash_min_slots=512)
            lid = "lobe_mflash_compact"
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
            eng.active_query_lobes = [lid]
            eng.default_write_lobe = lid

            base_ts = 1700000000.0
            with eng._connect_db(lid) as conn:
                for i in range(6):
                    tids = [((i * 19 + j) % 120) + 1 for j in range(160)]
                    conn.execute(
                        "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) "
                        "VALUES (?, ?, ?, ?);",
                        (base_ts + i * 10.0, f"doc_{i}", len(tids), json.dumps(tids)),
                    )
            eng._refresh_lobe_timestamps(lid)

            for _ in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=True):
                pass
            fld = eng.fields[lid]
            self.assertTrue(fld.mflash_active)

            # cortical_synapses.safetensors must NOT duplicate fa.*.kw tensors on disk
            st_p = eng._synapses_path(lid)
            stub = index_storage.load_index(st_p)
            self.assertEqual(int(stub["mflash_offloaded"][0].item()), 1)
            self.assertFalse(any(k.startswith("fa.") and k.endswith(".kw") for k in stub.keys()))
            cold_bin = eng._lobe_dir(lid) / MFLASH_COLD_BIN_NAME
            self.assertTrue(cold_bin.exists())
            self.assertLess(st_p.stat().st_size, cold_bin.stat().st_size)

            # Simulate cold restart (clear in-RAM field completely), then run incremental append!
            fld.clear()
            del eng.fields[lid]
            with eng._connect_db(lid) as conn:
                tids = [(j % 120) + 1 for j in range(180)]
                conn.execute(
                    "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) "
                    "VALUES (?, ?, ?, ?);",
                    (base_ts + 200.0, "doc_cold_inc", len(tids), json.dumps(tids)),
                )
            eng._refresh_lobe_timestamps(lid)

            done_evt = None
            for evt in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=False):
                if evt.get("stage") == "done":
                    done_evt = evt
            self.assertIsNotNone(done_evt)
            fld2 = eng.fields[lid]
            self.assertTrue(fld2.mflash_active)
            self.assertEqual(int(np.count_nonzero(fld2.slot_engram_ids >= 0)), 6 * 160 + 180)
            fld2.clear()

    def test_working_pool_zero_duplicate_depth_tiered_vram_and_32k_capacity(self) -> None:
        model = _tiny_qwen3(n_layers=12, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model, working_pool_lower_kv_bits=8)
            self.assertEqual(eng.working_pool.max_working_slots, 40960)

            lid = "lobe_wp"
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
                (lid, 1, 1700000000.0, "record_1", [(i % 100) + 1 for i in range(560)]),
            ]
            eng._compile_records_into_working_pool(
                recs,
                append_onto_existing=False,
                focus_keys={(lid, 1)},
                focus_bias=0.65,
            )
            pool = eng.working_pool
            self.assertGreaterEqual(pool.total_slots, 560)
            # Zero duplicate body_fa_k / body_fa_v buffers
            self.assertEqual(len(pool.body_fa_k), 0)
            self.assertEqual(len(pool.body_fa_v), 0)

            # Upper 4 gaze owner layers stay lossless bf16; lower 8 layers use 8-bit quantized KV
            gaze_owners = set(eng._gaze_kv_owner_layers())
            self.assertEqual(set(pool.post_fa_k.keys()), gaze_owners)
            self.assertEqual(set(pool.post_fa_qk.keys()), set(range(12)) - gaze_owners)

            # Measure VRAM vs legacy duplicated bf16 layout
            bf16_single_copy_bytes = 12 * 2 * (1 * 2 * pool.total_slots * 128 * 2)
            legacy_duplicated_bytes = 2 * bf16_single_copy_bytes
            self.assertLess(pool.nbytes, bf16_single_copy_bytes * 0.72)
            self.assertLess(pool.nbytes, legacy_duplicated_bytes * 0.36)

            # Mounted attention on both lower 8-bit and upper bf16 layers must forward cleanly with focus_bias
            # (layer 0 intentionally skips focus_bias via skip_low_fa; layer 1 is a lower 8-bit layer with focus_bias)
            lower_idx = sorted(set(range(12)) - gaze_owners)[1]
            upper_idx = max(gaze_owners)
            self.assertIsNone(model.model.layers[0].self_attn._focus_bias_vec)
            self.assertIsNotNone(model.model.layers[lower_idx].self_attn.persistent_qk)
            self.assertIsNotNone(model.model.layers[lower_idx].self_attn._focus_bias_vec)
            self.assertIsNotNone(model.model.layers[upper_idx].self_attn.persistent_full_k)
            self.assertIsNotNone(model.model.layers[upper_idx].self_attn._focus_bias_vec)

            qc = [QuantizedKVCache(group_size=64, bits=8) for _ in range(12)]
            logits = model(mx.array([[11, 12, 13, 14]], dtype=mx.int32), cache=qc)
            mx.eval(logits)
            self.assertFalse(bool(mx.any(mx.isnan(logits)).item()))

            # Incremental fast append works seamlessly without body_fa_k duplication
            prev_slots = pool.total_slots
            recs2 = [
                (lid, 2, 1700001000.0, "record_2", [(i % 100) + 5 for i in range(120)]),
            ]
            eng._compile_records_into_working_pool(recs2, append_onto_existing=True)
            self.assertGreater(pool.total_slots, prev_slots)
            self.assertEqual(len(pool.body_fa_k), 0)
            self.assertEqual(set(pool.post_fa_k.keys()), gaze_owners)
            self.assertEqual(set(pool.post_fa_qk.keys()), set(range(12)) - gaze_owners)

            # Snapshot & restore preserves both bf16 and 8-bit tiered layers
            snap = eng._snapshot_working_pool()
            pool.clear()
            eng._restore_working_pool_snapshot(snap)
            self.assertEqual(set(pool.post_fa_k.keys()), gaze_owners)
            self.assertEqual(set(pool.post_fa_qk.keys()), set(range(12)) - gaze_owners)

    def test_hidden_ms_8bit_runtime_compression_and_homogeneous_skip(self) -> None:
        mx.random.seed(31)
        D = 256
        n_chk = 24
        n_win = 192
        rest_u = {
            24: mx.ones((D,), dtype=mx.float32) / np.sqrt(D),
            28: mx.ones((D,), dtype=mx.float32) / np.sqrt(D),
        }

        # 1) Diverse lobe: both raw_win_u and norm_win_mx are 8-bit QuantTuples (~47% less RAM than fp16)
        nidx_div = NeuralMultiScaleIndex()
        nidx_div.ready = True
        nidx_div.index_mode = "hidden_ms"
        nidx_div.hidden_layers = [24, 28]
        nidx_div.chk_eids = np.arange(1, n_chk + 1, dtype=np.int32)
        nidx_div.win_eids = np.repeat(nidx_div.chk_eids, n_win // n_chk).astype(np.int32)
        for l_idx in (24, 28):
            c_h = mx.random.normal((n_chk, D)).astype(mx.float16)
            w_h = mx.random.normal((n_win, D)).astype(mx.float16)
            nidx_div.raw_chk_h[l_idx] = c_h
            nidx_div.raw_win_h[l_idx] = mx.quantize(w_h, group_size=64, bits=4)
        nidx_div.rebuild_whitening(rest_unit_by_layer=rest_u)
        self.assertLess(nidx_div.corpus_homogeneity, 0.85)
        self.assertIsInstance(nidx_div.raw_win_u[24], tuple)
        self.assertIsInstance(nidx_div.norm_win_mx[24], tuple)
        fp16_baseline_bytes = 2 * 2 * (n_win * D * 2)  # 2 layers * (raw + norm) * fp16
        self.assertLess(nidx_div.runtime_win_nbytes, fp16_baseline_bytes * 0.56)

        # 2) Homogeneous single-book lobe: norm_win_mx is skipped completely (~73% less RAM!)
        nidx_hom = NeuralMultiScaleIndex()
        nidx_hom.ready = True
        nidx_hom.index_mode = "hidden_ms"
        nidx_hom.hidden_layers = [24, 28]
        nidx_hom.chk_eids = np.arange(1, n_chk + 1, dtype=np.int32)
        nidx_hom.win_eids = np.repeat(nidx_hom.chk_eids, n_win // n_chk).astype(np.int32)
        base_dir = mx.random.normal((1, D)).astype(mx.float32)
        for l_idx in (24, 28):
            c_h = (base_dir * 4.0 + mx.random.normal((n_chk, D)) * 0.2).astype(mx.float16)
            w_h = (base_dir * 4.0 + mx.random.normal((n_win, D)) * 0.2).astype(mx.float16)
            nidx_hom.raw_chk_h[l_idx] = c_h
            nidx_hom.raw_win_h[l_idx] = mx.quantize(w_h, group_size=64, bits=4)
        nidx_hom.rebuild_whitening(rest_unit_by_layer=rest_u)
        self.assertGreaterEqual(nidx_hom.corpus_homogeneity, 0.895)
        self.assertEqual(len(nidx_hom.norm_win_mx), 0)
        self.assertLess(nidx_hom.runtime_win_nbytes, fp16_baseline_bytes * 0.30)

    def test_lastkv_salience_and_deep_layer_pooling_improves_long_query_retrieval(self) -> None:
        mx.random.seed(41)
        D = 256
        n_chk = 20
        n_win = 80

        rest_vec = np.zeros((D,), dtype=np.float32)
        rest_vec[0] = 1.0
        target_vec = np.zeros((D,), dtype=np.float32)
        target_vec[1] = 1.0
        distractor_vec = np.zeros((D,), dtype=np.float32)
        distractor_vec[2] = 1.0

        nidx = NeuralMultiScaleIndex()
        nidx.ready = True
        nidx.index_mode = "hidden_ms"
        nidx.hidden_layers = [24, 28]
        nidx.chk_eids = np.arange(1, n_chk + 1, dtype=np.int32)
        nidx.win_eids = np.repeat(nidx.chk_eids, n_win // n_chk).astype(np.int32)

        for l_idx in (24, 28):
            c_np = np.random.RandomState(l_idx).normal(0, 0.15, (n_chk, D)).astype(np.float32)
            # Plant target at chunk #7 (idx 6) and a distractor at chunk #3 (idx 2)
            c_np[6] = target_vec if l_idx == 28 else (0.5 * target_vec + 0.5 * distractor_vec)
            c_np[2] = distractor_vec if l_idx == 24 else (0.2 * distractor_vec + 0.1 * rest_vec)
            w_np = np.repeat(c_np, n_win // n_chk, axis=0)
            nidx.raw_chk_h[l_idx] = mx.array(c_np, dtype=mx.float16)
            nidx.raw_win_h[l_idx] = mx.quantize(mx.array(w_np, dtype=mx.float16), group_size=64, bits=4)

        rest_u = {24: mx.array(rest_vec), 28: mx.array(rest_vec)}
        nidx.rebuild_whitening(rest_unit_by_layer=rest_u)

        eng = object.__new__(SubconsciousEngramEngine)
        # Query has 8 filler/resting prefix tokens + 2 entity tokens at the causal tail!
        q_seq_24 = np.vstack([np.tile(rest_vec, (8, 1)), np.tile(target_vec, (2, 1))])[None, :, :]
        q_seq_28 = np.vstack([np.tile(rest_vec, (8, 1)), np.tile(target_vec, (2, 1))])[None, :, :]
        h_diff, _, h_rank, h_z, _ = eng._score_hidden_lobe(
            nidx,
            {
                24: mx.array(q_seq_24, dtype=mx.float16),
                28: mx.array(q_seq_28, dtype=mx.float16),
            },
        )
        # Target chunk #7 (index 6) MUST win cleanly with strong positive DIFF_COS and Z-score
        self.assertEqual(int(np.argmax(h_rank)), 6)
        self.assertGreater(float(h_diff[6]), 0.55)
        self.assertGreater(float(h_z[6]), 2.5)

        # Pure chitchat/resting query must stay near zero DIFF_COS (zero false positives)
        q_chat = np.tile(rest_vec, (10, 1))[None, :, :]
        chat_diff, _, _, _, _ = eng._score_hidden_lobe(
            nidx,
            {
                24: mx.array(q_chat, dtype=mx.float16),
                28: mx.array(q_chat, dtype=mx.float16),
            },
        )
        self.assertLess(float(np.max(chat_diff)), 0.05)

    def test_two_stage_idle_kv_eviction_and_self_healing_reload(self) -> None:
        model = _tiny_qwen3(n_layers=8)
        with tempfile.TemporaryDirectory() as tmp:
            eng = _make_engine(Path(tmp), model)
            for lid, ltype in (("router_lobe", "router"), ("idle_lobe", "general"), ("hot_lobe", "general")):
                eng.lobes[lid] = V9LobeInfo(
                    lobe_id=lid,
                    name=lid,
                    created_at=time.time(),
                    model_id="fake-model",
                    model_path="/fake/model",
                    model_name="fake-model",
                    slot_budget=128,
                    compile_policy="uncapped",
                    kv_bits=3,
                    index_mode="kv_budget",
                    lobe_type=ltype,
                )
                eng.fields[lid] = CorticalSynapticField()
                eng.doc_timestamps[lid] = {}
                with eng._connect_db(lid) as conn:
                    tids = [(j % 100) + 1 for j in range(48)]
                    conn.execute(
                        "INSERT INTO engrams(created_at, raw_text, token_count, token_ids_json) "
                        "VALUES (?, ?, ?, ?);",
                        (1700000000.0, f"text_{lid}", len(tids), json.dumps(tids)),
                    )
                eng._refresh_lobe_timestamps(lid)
                for _ in eng.distill_global_intuition_stream(lobe_id=lid, force_rebuild=True):
                    pass

            eng.active_query_lobes = ["hot_lobe"]
            now = 2000.0
            eng._access_map()["router_lobe"] = now - 500.0
            eng._access_map()["idle_lobe"] = now - 250.0
            eng._access_map()["hot_lobe"] = now - 250.0

            evicted = eng.evict_idle_lobe_kv(soft_idle_seconds=200.0, now=now)
            self.assertEqual(evicted, 1)
            # Router and active hot lobe keep their KV; idle_lobe evicts heavy FA KV buffers
            self.assertTrue(bool(eng.fields["router_lobe"].fa_qk))
            self.assertTrue(bool(eng.fields["hot_lobe"].fa_qk))
            self.assertFalse(bool(eng.fields["idle_lobe"].fa_qk))
            self.assertFalse(bool(eng.fields["idle_lobe"].fa_qv))

            # Next access transparently rehydrates idle_lobe's KV from disk!
            reloaded = eng._ensure_lobe_field_loaded("idle_lobe")
            self.assertTrue(reloaded.ready)
            self.assertTrue(bool(reloaded.fa_qk))
            self.assertTrue(bool(reloaded.fa_qv))


if __name__ == "__main__":
    unittest.main(verbosity=2)
