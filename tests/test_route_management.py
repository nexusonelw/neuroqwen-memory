"""
Comprehensive tests for AI-driven Memory Route Management in NeuroQwen v9:
  1. Direct KV Cache (`CorticalSynapticField`, 1/3/4-bit, MFlashKV, RoPE, k_mean, GDN)
     and `NeuralMultiScaleIndex` (`hidden_ms`) route merging (`SubconsciousEngramEngine.merge_lobes`)
     with zero omission and complete deletion of the source route & old KV cache.
  2. AI-decided route editing (`edit_lobe`: rename & description), route deletion (`delete_lobe`),
     and route merging (`merge_lobes`: single & multi-source) via Stage-1 routing + Stage-2 AI
     planners, Core Router 3-bit KV sync, project scope guards, and zero hardcoded regex execution.
  3. HTTP `/api/lobes/merge` and MCP `memory_route` integration.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import types
import unittest
from unittest import mock
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np
from fastapi.testclient import TestClient
from mlx_lm.models import qwen3

from neuroqwen import server as srv
from neuroqwen.engram_v9 import (
    CorticalSynapticField,
    CrossModelIncompatibilityError,
    NeuralMultiScaleIndex,
    SubconsciousEngramEngine,
    V9LobeInfo,
    WorkingSynapsePool,
)
from neuroqwen.layers import PersistentStandardAttention
from neuroqwen.memory_hub import (
    DELETE_LOBE_PLAN_MARK,
    EDIT_LOBE_PLAN_MARK,
    MERGE_LOBE_PLAN_MARK,
    ROUTER_ACTIONS,
    CoreRouterManager,
    _IRREVERSIBLE_ACTIONS,
    _safe_heuristic_action,
)
from neuroqwen.mflash_kv import MFLASH_COLD_BIN_NAME
from neuroqwen.verification import normalize_project_name, project_key


def _tiny_qwen3(n_layers: int = 4, hidden_size: int = 256, head_dim: int = 128) -> qwen3.Model:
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
    mx.random.seed(107)
    model = qwen3.Model(args)
    model.set_dtype(mx.bfloat16)
    for idx, lyr in enumerate(model.model.layers):
        lyr.self_attn = PersistentStandardAttention(lyr.self_attn, layer_idx=idx)
    return model


class _DummyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out = [(ord(ch) % 90) + 10 for ch in (text or "x")[:24]]
        return out or [11, 12]


def _make_real_mlx_engine(
    root: Path, model: qwen3.Model, *, mflash_min_slots: int = 65536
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
        shared_fa_layer_indices=[],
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
    eng.current_model_path = "/fake/model_a"
    eng.current_model_id = "model_a"
    eng.current_model_name = "Model-A"
    eng.lobes = {}
    eng.fields = {}
    eng.neural_indices = {}
    eng.router_capsules = {}
    eng.router_capsule_gdn_mode = "off"
    eng.doc_timestamps = {}
    eng._lobe_last_access = {}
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
    eng.mflash_offload_min_slots = mflash_min_slots
    eng._topology_cache = {}
    eng.last_live_mount = {}
    eng.last_gaze = {}
    eng.memory_verification_enabled = False
    eng._hidden_rest_unit = {}
    eng._model_key_means = {}
    eng._capsule_rest_cache = {}
    return eng


def _insert_raw_engram(
    eng: SubconsciousEngramEngine,
    lobe_id: str,
    engram_id: int,
    raw_text: str,
    *,
    created_at: float,
    updated_at: Optional[float] = None,
    tids: Optional[List[int]] = None,
    verify_status: Optional[str] = None,
) -> List[int]:
    toks = list(tids) if tids is not None else eng.brain.tokenizer.encode(raw_text)
    with eng._connect_db(lobe_id) as conn:
        conn.execute(
            "INSERT INTO engrams (engram_id, created_at, updated_at, token_count, raw_text, token_ids_json, verify_status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?);",
            (
                int(engram_id),
                float(created_at),
                float(updated_at if updated_at is not None else created_at),
                len(toks),
                raw_text,
                json.dumps(toks),
                verify_status,
            ),
        )
        conn.commit()
    eng.doc_timestamps.setdefault(lobe_id, {})[int(engram_id)] = float(created_at)
    return toks


class EngineDirectMergeTests(unittest.TestCase):
    """Real-MLX tensor-level tests for `SubconsciousEngramEngine.merge_lobes` and `delete_lobe`."""

    def test_direct_kv_cache_merge_same_bitwidth_rope_exact_zero_omission_and_source_deleted(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_real_mlx_engine(Path(td), model)
            dst_lid = eng.create_lobe(
                "目标路由", index_mode="kv_budget", kv_bits=3, description="目标路由简介"
            )["lobe"]["lobe_id"]
            src_lid = eng.create_lobe(
                "旧源路由", index_mode="kv_budget", kv_bits=3, description="旧源路由简介"
            )["lobe"]["lobe_id"]

            _insert_raw_engram(eng, dst_lid, 0, "目标记忆A：网关限流策略", created_at=1700000100.0, updated_at=1700000150.0)
            _insert_raw_engram(eng, dst_lid, 1, "目标记忆B：连接池参数", created_at=1700000200.0, updated_at=1700000250.0)

            _insert_raw_engram(
                eng, src_lid, 0, "源记忆X：部署脚本约定", created_at=1700001000.0, updated_at=1700001010.0, verify_status="unconfirmed"
            )
            _insert_raw_engram(
                eng, src_lid, 1, "源记忆Y：数据库备份窗口", created_at=1700001100.0, updated_at=1700001110.0, verify_status="manual"
            )
            _insert_raw_engram(
                eng, src_lid, 5, "源记忆Z：监控告警阈值", created_at=1700001200.0, updated_at=1700001210.0
            )
            eng.lobes[src_lid].core_rule_ids = [0, 5]
            eng.lobes[src_lid].recent_engraved_ids = [1, 5]
            eng._save_lobe_project_manifest(
                src_lid,
                {
                    "root_dirs": ["/repo/src"],
                    "expanded_paths": [],
                    "selected_dirs": ["/repo/src"],
                    "selected_files": ["/repo/src/app.py"],
                    "files": {"/repo/src/app.py": {"sha256": "abc123", "eids": [0, 5]}},
                },
            )

            # Compile REAL 3-bit KV caches on both lobes via model forward pass
            for _ in eng.distill_global_intuition_stream(lobe_id=dst_lid, force_rebuild=True):
                pass
            for _ in eng.distill_global_intuition_stream(lobe_id=src_lid, force_rebuild=True):
                pass

            dst_before = eng._ensure_lobe_field_loaded(dst_lid, need_full_kv=True)
            src_before = eng._ensure_lobe_field_loaded(src_lid, need_full_kv=True)
            self.assertTrue(dst_before.ready and src_before.ready)
            self.assertEqual(dst_before.kv_bits, 3)
            self.assertEqual(src_before.kv_bits, 3)

            dst_body_before = int(dst_before.body_slots)
            header_len = len(eng.brain._header_ids)
            layer0 = min(dst_before.fa_qk.keys())
            dst_k0_before = np.array(
                mx.dequantize(*dst_before.fa_qk[layer0], group_size=dst_before.kv_group_size, bits=3).astype(mx.float32)
            )[:, :, :dst_body_before, :]
            src_k0_before = np.array(
                mx.dequantize(*src_before.fa_qk[layer0], group_size=src_before.kv_group_size, bits=3).astype(mx.float32)
            )[:, :, header_len:, :]
            src_v0_before = np.array(
                mx.dequantize(*src_before.fa_qv[layer0], group_size=src_before.kv_group_size, bits=3).astype(mx.float32)
            )[:, :, header_len:, :]
            src_dir = eng._lobe_dir(src_lid)
            self.assertTrue(eng._synapses_path(src_lid).exists())

            # Execute direct KV cache merge!
            res = eng.merge_lobes(src_lid, dst_lid, delete_source=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["kv_migration_mode"], "direct_kv_cache")
            self.assertEqual(res["migrated_count"], 3)
            self.assertEqual(res["dest_total_memories"], 5)
            self.assertTrue(res["source_lobe_deleted"])
            self.assertTrue(res["source_kv_deleted"])
            self.assertEqual(res["eid_map"], {0: 2, 1: 3, 5: 4})

            # 1) Old route & old KV cache completely deleted from RAM and disk
            self.assertNotIn(src_lid, eng.lobes)
            self.assertNotIn(src_lid, eng.fields)
            self.assertNotIn(src_lid, eng.neural_indices)
            self.assertNotIn(src_lid, eng.router_capsules)
            self.assertFalse(src_dir.exists())

            # 2) Zero omission in SQLite (all 5 rows, timestamps, verify_status, core_rule_ids, project manifest)
            with eng._connect_db(dst_lid) as conn:
                rows = conn.execute(
                    "SELECT engram_id, created_at, updated_at, raw_text, verify_status "
                    "FROM engrams ORDER BY engram_id ASC;"
                ).fetchall()
            self.assertEqual(len(rows), 5)
            self.assertEqual([r[0] for r in rows], [0, 1, 2, 3, 4])
            self.assertEqual(rows[2][3], "源记忆X：部署脚本约定")
            self.assertEqual(rows[2][1], 1700001000.0)
            self.assertEqual(rows[2][2], 1700001010.0)
            self.assertEqual(rows[2][4], "unconfirmed")
            self.assertEqual(rows[3][4], "manual")
            self.assertEqual(rows[4][3], "源记忆Z：监控告警阈值")
            self.assertEqual(eng.lobes[dst_lid].core_rule_ids, [2, 4])
            dst_mf = eng.get_lobe_project_manifest(dst_lid)
            self.assertEqual(dst_mf["files"]["/repo/src/app.py"]["eids"], [2, 4])

            # 3) Cold-reload merged KV cache from disk and verify exact RoPE phase rotation & values!
            eng.fields.clear()
            reloaded = eng._ensure_lobe_field_loaded(dst_lid, need_full_kv=True)
            self.assertTrue(reloaded.ready)
            self.assertEqual(reloaded.kv_bits, 3)
            self.assertEqual(
                {int(e) for e in reloaded.slot_engram_ids.tolist() if int(e) >= 0},
                {0, 1, 2, 3, 4},
            )
            dst_k0_after = np.array(
                mx.dequantize(*reloaded.fa_qk[layer0], group_size=reloaded.kv_group_size, bits=3).astype(mx.float32)
            )
            dst_v0_after = np.array(
                mx.dequantize(*reloaded.fa_qv[layer0], group_size=reloaded.kv_group_size, bits=3).astype(mx.float32)
            )
            # Original destination slots are bit-exact unchanged!
            np.testing.assert_allclose(dst_k0_after[:, :, :dst_body_before, :], dst_k0_before, atol=1e-5)
            # Migrated source values are bit-exact preserved!
            np.testing.assert_allclose(dst_v0_after[:, :, dst_body_before:, :], src_v0_before, atol=1e-5)
            # Migrated source keys match exact RoPE R(delta) rotation!
            delta = dst_body_before - header_len
            rot, theta = eng._rope_layout(model.model.layers[layer0].self_attn, 128)
            expected_src_k_rot = eng._rotate_half_np(
                src_k0_before, np.full((src_k0_before.shape[2],), float(delta), dtype=np.float64), theta, rot
            )
            got_src_k_rot = dst_k0_after[:, :, dst_body_before:, :]
            # Cosine similarity across all migrated slots should be very high (> 0.96 even after 3-bit requant of RoPE dims)
            dot = np.sum(expected_src_k_rot * got_src_k_rot, axis=-1)
            norms = np.linalg.norm(expected_src_k_rot, axis=-1) * np.linalg.norm(got_src_k_rot, axis=-1) + 1e-8
            mean_cos = float(np.mean(dot / norms))
            self.assertGreater(mean_cos, 0.96)

    def test_direct_kv_cache_merge_cross_bitwidth_4bit_into_3bit_with_k_mean_and_gdn_fusion(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_real_mlx_engine(Path(td), model)
            dst_lid = eng.create_lobe("目标3bit", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]
            src_lid = eng.create_lobe("源4bit", index_mode="kv_budget", kv_bits=4)["lobe"]["lobe_id"]

            _insert_raw_engram(eng, dst_lid, 0, "dst 3-bit memory", created_at=1700000001.0)
            _insert_raw_engram(eng, src_lid, 0, "src 4-bit memory one", created_at=1700000010.0)
            _insert_raw_engram(eng, src_lid, 1, "src 4-bit memory two", created_at=1700000020.0)

            for _ in eng.distill_global_intuition_stream(lobe_id=dst_lid, force_rebuild=True):
                pass
            for _ in eng.distill_global_intuition_stream(lobe_id=src_lid, force_rebuild=True):
                pass

            # Inject synthetic GDN fast weights & differing k_mean to verify fusion + DC-mean re-centering
            df = eng.fields[dst_lid]
            sf = eng.fields[src_lid]
            df.body_gdn_state[0] = mx.ones((1, 2, 16, 16), dtype=mx.float32) * 2.0
            df.body_gdn_conv[0] = mx.ones((1, 4, 16), dtype=mx.bfloat16) * 2.0
            df.post_gdn_state[0] = mx.ones((1, 2, 16, 16), dtype=mx.float32) * 4.0
            df.post_gdn_conv[0] = mx.ones((1, 4, 16), dtype=mx.bfloat16) * 4.0
            sf.body_gdn_state[0] = mx.ones((1, 2, 16, 16), dtype=mx.float32) * 10.0
            sf.body_gdn_conv[0] = mx.ones((1, 4, 16), dtype=mx.bfloat16) * 10.0
            sf.post_gdn_state[0] = mx.ones((1, 2, 16, 16), dtype=mx.float32) * 12.0
            sf.post_gdn_conv[0] = mx.ones((1, 4, 16), dtype=mx.bfloat16) * 12.0
            sf.fa_k_mean[0] = mx.ones((1, 2, 1, 128), dtype=mx.float32) * 0.25
            eng._save_lobe_field(dst_lid, df)
            eng._save_lobe_field(src_lid, sf)

            res = eng.merge_lobes(src_lid, dst_lid, delete_source=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["kv_migration_mode"], "direct_kv_cache")
            self.assertEqual(res["dest_total_memories"], 3)
            self.assertNotIn(src_lid, eng.lobes)

            merged_f = eng.fields[dst_lid]
            self.assertEqual(merged_f.kv_bits, 3)
            self.assertEqual(merged_f.kv_group_size, 128)
            self.assertIn(0, merged_f.post_gdn_state)
            gdn_val = float(mx.mean(merged_f.post_gdn_state[0]).item())
            self.assertGreater(gdn_val, 4.0)
            self.assertLess(gdn_val, 12.0)

    def test_direct_kv_cache_merge_1bit_mflash_offloaded_rehydrates_and_deletes_old_cold_bin(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_real_mlx_engine(Path(td), model, mflash_min_slots=4)
            dst_lid = eng.create_lobe("大库目标1bit", index_mode="kv_budget", kv_bits=1)["lobe"]["lobe_id"]
            src_lid = eng.create_lobe("大库旧源1bit", index_mode="kv_budget", kv_bits=1)["lobe"]["lobe_id"]

            _insert_raw_engram(eng, dst_lid, 0, "dst 1bit cold entry alpha", created_at=1700000001.0)
            _insert_raw_engram(eng, src_lid, 0, "src 1bit cold entry beta", created_at=1700000010.0)
            _insert_raw_engram(eng, src_lid, 1, "src 1bit cold entry gamma", created_at=1700000020.0)

            for _ in eng.distill_global_intuition_stream(lobe_id=dst_lid, force_rebuild=True):
                pass
            for _ in eng.distill_global_intuition_stream(lobe_id=src_lid, force_rebuild=True):
                pass

            src_cold_bin = eng._lobe_dir(src_lid) / MFLASH_COLD_BIN_NAME
            dst_cold_bin = eng._lobe_dir(dst_lid) / MFLASH_COLD_BIN_NAME
            self.assertTrue(src_cold_bin.exists())
            self.assertTrue(dst_cold_bin.exists())
            self.assertTrue(eng.fields[src_lid].mflash_active)

            res = eng.merge_lobes(src_lid, dst_lid, delete_source=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["kv_migration_mode"], "direct_kv_cache")
            self.assertEqual(res["migrated_count"], 2)
            self.assertEqual(res["dest_total_memories"], 3)
            self.assertFalse(src_cold_bin.exists())
            self.assertFalse(eng._lobe_dir(src_lid).exists())
            self.assertTrue(dst_cold_bin.exists())

            # Reload destination in full-KV mode to verify all 3 engrams exist in cold MFlashKV!
            eng.fields.clear()
            reloaded = eng._ensure_lobe_field_loaded(dst_lid, need_full_kv=True)
            self.assertEqual(
                {int(e) for e in reloaded.slot_engram_ids.tolist() if int(e) >= 0},
                {0, 1, 2},
            )

    def test_direct_kv_cache_merge_partial_uncompiled_source_catches_up_with_zero_omission(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_real_mlx_engine(Path(td), model)
            dst_lid = eng.create_lobe("目标路由", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]
            src_lid = eng.create_lobe("源路由", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]

            _insert_raw_engram(eng, dst_lid, 0, "dst compiled record", created_at=1700000001.0)
            _insert_raw_engram(eng, src_lid, 0, "src compiled record", created_at=1700000010.0)
            for _ in eng.distill_global_intuition_stream(lobe_id=dst_lid, force_rebuild=True):
                pass
            for _ in eng.distill_global_intuition_stream(lobe_id=src_lid, force_rebuild=True):
                pass

            # Add an uncompiled record in src SQLite AFTER distill!
            _insert_raw_engram(eng, src_lid, 1, "src uncompiled late record", created_at=1700000099.0)

            res = eng.merge_lobes(src_lid, dst_lid, delete_source=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["kv_migration_mode"], "direct_kv_cache+catchup")
            self.assertEqual(res["migrated_count"], 2)
            self.assertEqual(res["dest_total_memories"], 3)
            self.assertEqual(
                {int(e) for e in eng.fields[dst_lid].slot_engram_ids.tolist() if int(e) >= 0},
                {0, 1, 2},
            )
            self.assertFalse(eng._lobe_dir(src_lid).exists())

    def test_direct_neural_index_merge_hidden_ms_zero_forward_and_source_deleted(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_real_mlx_engine(Path(td), model)
            dst_lid = eng.create_lobe("隐藏层目标", index_mode="hidden_ms")["lobe"]["lobe_id"]
            src_lid = eng.create_lobe("隐藏层旧源", index_mode="hidden_ms")["lobe"]["lobe_id"]

            _insert_raw_engram(eng, dst_lid, 0, "dst hidden memory", created_at=1700000001.0)
            _insert_raw_engram(eng, src_lid, 0, "src hidden memory 1", created_at=1700000010.0)
            _insert_raw_engram(eng, src_lid, 2, "src hidden memory 2", created_at=1700000020.0)

            # Seed cached resting unit vectors for layers [2, 3] so rebuild_whitening runs without chat template
            eng._hidden_rest_unit[(eng.current_model_path, (2, 3))] = {
                2: mx.ones((256,), dtype=mx.float32) / float(np.sqrt(256.0)),
                3: mx.ones((256,), dtype=mx.float32) / float(np.sqrt(256.0)),
            }
            # Build real saved NeuralMultiScaleIndex artifacts for both lobes
            mx.random.seed(9)
            for lid, eids in ((dst_lid, [0]), (src_lid, [0, 2])):
                nidx = NeuralMultiScaleIndex()
                nidx.ready = True
                nidx.index_mode = "hidden_ms"
                nidx.hidden_layers = [2, 3]
                nidx.key_layers = []
                nidx.win_eids = np.array(eids, dtype=np.int32)
                nidx.win_starts = np.zeros((len(eids),), dtype=np.int32)
                nidx.win_ends = np.full((len(eids),), 16, dtype=np.int32)
                nidx.chk_eids = np.array(eids, dtype=np.int32)
                for l_i in nidx.hidden_layers:
                    w_raw = mx.random.normal((len(eids), 256)).astype(mx.bfloat16)
                    nidx.raw_win_h[l_i] = mx.quantize(w_raw, group_size=64, bits=4)
                    nidx.raw_chk_h[l_i] = w_raw.astype(mx.float16)
                nidx.compiled_count = len(eids)
                nidx.compiled_max_eid = max(eids)
                nidx.compiled_tokens = 16 * len(eids)
                nidx.rebuild_whitening()
                eng._save_neural_index(lid, nidx)
                eng.neural_indices[lid] = nidx

            res = eng.merge_lobes(src_lid, dst_lid, delete_source=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["kv_migration_mode"], "direct_neural_index")
            self.assertEqual(res["migrated_count"], 2)
            self.assertEqual(res["dest_total_memories"], 3)
            self.assertFalse(eng._lobe_dir(src_lid).exists())

            eng.neural_indices.clear()
            reloaded = eng._ensure_neural_index_loaded(dst_lid)
            self.assertTrue(reloaded.ready)
            self.assertEqual(sorted(reloaded.chk_eids.tolist()), [0, 1, 2])
            self.assertEqual(sorted(reloaded.win_eids.tolist()), [0, 1, 2])
            self.assertIn(2, reloaded.norm_chk_mx)

    def test_merge_empty_source_transfers_project_and_guards_cross_model_router_and_same_lobe(self) -> None:
        model = _tiny_qwen3(n_layers=4, hidden_size=256, head_dim=128)
        with tempfile.TemporaryDirectory() as td:
            eng = _make_real_mlx_engine(Path(td), model)
            router_lid = eng.create_lobe("核心路由", lobe_type="router", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]
            dst_lid = eng.create_lobe("目标路由", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]
            src_lid = eng.create_lobe("空旧路由", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]
            other_lid = eng.create_lobe(
                "异模型路由", index_mode="kv_budget", kv_bits=3, model_path="/fake/model_b", model_id="model_b", model_name="Model-B"
            )["lobe"]["lobe_id"]
            eng.set_lobe_project_name(src_lid, "proj_alpha")

            # Router lobe cannot be deleted or merged
            self.assertEqual(eng.delete_lobe(router_lid)["reason"], "cannot_delete_router_lobe")
            with self.assertRaises(ValueError):
                eng.merge_lobes(router_lid, dst_lid)
            with self.assertRaises(ValueError):
                eng.merge_lobes(dst_lid, dst_lid)
            with self.assertRaises(CrossModelIncompatibilityError):
                eng.merge_lobes(other_lid, dst_lid)

            # Merging empty source transfers project binding and deletes source
            res = eng.merge_lobes(src_lid, dst_lid, delete_source=True)
            self.assertTrue(res["ok"])
            self.assertEqual(res["kv_migration_mode"], "empty_source")
            self.assertTrue(res["source_lobe_deleted"])
            self.assertEqual(res["project_transferred"], "proj_alpha")
            self.assertEqual(eng.lobes[dst_lid].project_name, "proj_alpha")
            self.assertNotIn(src_lid, eng.lobes)


class _RouteTestEngine:
    """Lightweight engine double implementing real update_lobe_settings / delete_lobe / merge_lobes semantics."""

    def __init__(self, root: Path) -> None:
        self.state_dir = root
        self.brain = types.SimpleNamespace(
            model_path="/models/qwen35-9b",
            model_id="qwen35-9b",
            model_name="Qwen3.5-9B",
            model_family="qwen3_5",
            base_model_memory_bytes=0,
        )
        self.current_model_path = "/models/qwen35-9b"
        self.current_model_id = "qwen35-9b"
        self.current_model_name = "Qwen3.5-9B"
        self.lobes: Dict[str, V9LobeInfo] = {}
        self.engrams: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self.kv_cache_slots: Dict[str, List[int]] = {}
        self.doc_timestamps: Dict[str, Dict[int, float]] = {}
        self._next_id: Dict[str, int] = {}
        self._lobe_seq: int = 0
        self.scripted_router_json: Optional[Dict[str, Any]] = None
        self.scripted_edit_plan_json: Optional[Dict[str, Any]] = None
        self.scripted_delete_lobe_plan_json: Optional[Dict[str, Any]] = None
        self.scripted_merge_plan_json: Optional[Dict[str, Any]] = None
        self.chat_calls: List[Dict[str, Any]] = []
        self.merge_calls: List[Dict[str, Any]] = []
        self.update_settings_calls: List[Dict[str, Any]] = []
        self.delete_lobe_calls: List[str] = []

    @staticmethod
    def _norm_model_path(p: str) -> str:
        return (p or "").strip().rstrip("/")

    def _is_lobe_compatible_with_path(self, info: V9LobeInfo, target_path: str) -> bool:
        return self._norm_model_path(info.model_path) == self._norm_model_path(target_path)

    def create_lobe(
        self,
        name: str,
        *,
        lobe_type: str = "global",
        description: str = "",
        index_mode: str = "kv_budget",
        kv_bits: int = 3,
        lobe_id: Optional[str] = None,
        model_path: Optional[str] = None,
        model_name: Optional[str] = None,
        **_kw: Any,
    ) -> Dict[str, Any]:
        self._lobe_seq += 1
        lid = lobe_id or f"v9lobe_{self._lobe_seq:04d}"
        now = time.time()
        info = V9LobeInfo(
            lobe_id=lid,
            name=name.strip(),
            created_at=now,
            updated_at=now,
            model_id=self.current_model_id,
            model_path=model_path or self.current_model_path,
            model_name=model_name or self.current_model_name,
            index_mode=index_mode,
            kv_bits=kv_bits,
            lobe_type=lobe_type,
            description=description,
        )
        self.lobes[lid] = info
        self.engrams[lid] = {}
        self.kv_cache_slots[lid] = []
        self.doc_timestamps[lid] = {}
        self._next_id[lid] = 1
        return {"ok": True, "lobe": info.__dict__.copy()}

    def implant_memory(self, text: str, *, lobe_id: str, created_at: Optional[float] = None, **_kw: Any) -> Dict[str, Any]:
        eid = self._next_id[lobe_id]
        self._next_id[lobe_id] += 1
        ts = float(created_at if created_at is not None else time.time())
        self.engrams[lobe_id][eid] = {
            "engram_id": eid,
            "lobe_id": lobe_id,
            "raw_text": text,
            "created_at": ts,
            "updated_at": ts,
            "token_count": max(4, len(text) // 2),
            "verify_status": "",
        }
        self.kv_cache_slots[lobe_id].extend([eid] * 4)
        self.doc_timestamps[lobe_id][eid] = ts
        return {"ok": True, "engram_id": eid, "lobe_id": lobe_id}

    def list_lobe_engrams(self, lobe_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        rows = list(self.engrams.get(lobe_id, {}).values())
        rows.sort(key=lambda r: r["engram_id"], reverse=True)
        return rows[:limit]

    def get_engram(self, lobe_id: str, engram_id: int) -> Optional[Dict[str, Any]]:
        return self.engrams.get(lobe_id, {}).get(int(engram_id))

    def delete_memory(self, engram_id: int, *, lobe_id: str) -> Dict[str, Any]:
        self.engrams[lobe_id].pop(int(engram_id), None)
        self.doc_timestamps[lobe_id].pop(int(engram_id), None)
        self.kv_cache_slots[lobe_id] = [e for e in self.kv_cache_slots[lobe_id] if e != int(engram_id)]
        return {"ok": True, "remaining_memories": len(self.engrams[lobe_id])}

    def update_lobe_settings(
        self,
        lobe_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        **_kw: Any,
    ) -> Dict[str, Any]:
        info = self.lobes[lobe_id]
        if name is not None:
            info.name = name.strip()
        if description is not None:
            info.description = description.strip()[:500]
        info.updated_at = time.time()
        self.update_settings_calls.append({"lobe_id": lobe_id, "name": name, "description": description})
        return {"ok": True, "lobe": info.__dict__.copy()}

    def set_lobe_project_name(self, lobe_id: str, project_name: str) -> Dict[str, Any]:
        self.lobes[lobe_id].project_name = normalize_project_name(project_name)
        return {"ok": True, "lobe": self.lobes[lobe_id].__dict__.copy()}

    def delete_lobe(self, lobe_id: str, *, allow_router: bool = False) -> Dict[str, Any]:
        if lobe_id not in self.lobes:
            return {"ok": False, "reason": "lobe_not_found"}
        if self.lobes[lobe_id].lobe_type == "router" and not allow_router:
            return {"ok": False, "reason": "cannot_delete_router_lobe"}
        name = self.lobes[lobe_id].name
        cnt = len(self.engrams.get(lobe_id, {}))
        self.lobes.pop(lobe_id, None)
        self.engrams.pop(lobe_id, None)
        self.kv_cache_slots.pop(lobe_id, None)
        self.doc_timestamps.pop(lobe_id, None)
        self.delete_lobe_calls.append(lobe_id)
        return {"ok": True, "deleted_lobe_id": lobe_id, "deleted_lobe_name": name, "deleted_memories": cnt}

    def merge_lobes(self, source_lobe_id: str, dest_lobe_id: str, *, delete_source: bool = True) -> Dict[str, Any]:
        src_info = self.lobes[source_lobe_id]
        dst_info = self.lobes[dest_lobe_id]
        src_rows = sorted(self.engrams[source_lobe_id].values(), key=lambda r: r["engram_id"])
        eid_map: Dict[int, int] = {}
        for r in src_rows:
            new_eid = self._next_id[dest_lobe_id]
            self._next_id[dest_lobe_id] += 1
            eid_map[r["engram_id"]] = new_eid
            copied = dict(r)
            copied["engram_id"] = new_eid
            copied["lobe_id"] = dest_lobe_id
            self.engrams[dest_lobe_id][new_eid] = copied
            self.doc_timestamps[dest_lobe_id][new_eid] = copied["created_at"]
        migrated_slots = [eid_map[e] for e in self.kv_cache_slots[source_lobe_id] if e in eid_map]
        self.kv_cache_slots[dest_lobe_id].extend(migrated_slots)
        src_proj = normalize_project_name(src_info.project_name)
        dst_proj = normalize_project_name(dst_info.project_name)
        source_deleted = False
        proj_transferred = ""
        if delete_source:
            self.delete_lobe(source_lobe_id)
            source_deleted = True
            if src_proj and not dst_proj:
                dst_info.project_name = src_proj
                proj_transferred = src_proj
        res = {
            "ok": True,
            "source_lobe_id": source_lobe_id,
            "source_lobe_name": src_info.name,
            "dest_lobe_id": dest_lobe_id,
            "dest_lobe_name": dst_info.name,
            "migrated_count": len(src_rows),
            "dest_total_memories": len(self.engrams[dest_lobe_id]),
            "eid_map": eid_map,
            "migrated_engram_ids": list(eid_map.values()),
            "kv_migration_mode": "direct_kv_cache",
            "kv_slots_migrated": len(migrated_slots),
            "dest_total_slots": len(self.kv_cache_slots[dest_lobe_id]),
            "source_lobe_deleted": source_deleted,
            "source_kv_deleted": source_deleted,
            "project_transferred": proj_transferred,
            "elapsed_ms": 1.2,
        }
        self.merge_calls.append(res)
        return res

    def _get_lobe_intuition_meta(self, lobe_id: str) -> Dict[str, Any]:
        return {"exists": True, "kv_bits": self.lobes[lobe_id].kv_bits if lobe_id in self.lobes else 3}

    def is_lobe_loaded_in_ram(self, lobe_id: str) -> bool:
        return lobe_id in self.lobes

    def touch_lobes(self, lobe_ids: List[str]) -> None:
        pass

    def _ensure_lobe_index_loaded(self, lobe_id: str) -> None:
        pass

    def stream_chat_v9(self, message: str, **_kw: Any):
        self.chat_calls.append({"message": message, **_kw})
        if message.startswith(EDIT_LOBE_PLAN_MARK):
            out = json.dumps(self.scripted_edit_plan_json or {}, ensure_ascii=False)
        elif message.startswith(DELETE_LOBE_PLAN_MARK):
            out = json.dumps(self.scripted_delete_lobe_plan_json or {}, ensure_ascii=False)
        elif message.startswith(MERGE_LOBE_PLAN_MARK):
            out = json.dumps(self.scripted_merge_plan_json or {}, ensure_ascii=False)
        elif self.scripted_router_json is not None and "你是 NeuroQwen 核心记忆路由器" in message:
            out = json.dumps(self.scripted_router_json, ensure_ascii=False)
        else:
            out = "普通回答"
        yield {"delta": out}
        yield {"done": True, "answer": out}


class AiDrivenRouteManagementTests(unittest.TestCase):
    """End-to-end AI decision tests for `edit_lobe`, `delete_lobe`, and `merge_lobes`."""

    def test_ai_edit_lobe_rename_description_dedup_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _RouteTestEngine(Path(td))
            l1 = eng.create_lobe("临时笔记", description="旧简介")["lobe"]["lobe_id"]
            l2 = eng.create_lobe("架构设计", description="系统架构")["lobe"]["lobe_id"]
            eng.implant_memory("记录了 Redis 滑动过期与鉴权中间件", lobe_id=l1)

            hub = CoreRouterManager()
            hub.sync_router_catalog(eng)
            rlid = hub.find_router_lobe_id(eng)
            self.assertIsNotNone(rlid)

            # 1) Rename + update description via Stage-1 + Stage-2 AI decision
            eng.scripted_router_json = {
                "reason": "用户明确要求把临时笔记重命名为后端鉴权笔记并修改简介",
                "action": "edit_lobe",
                "target_lobe_ids": [l1],
                "new_lobe_name": "后端鉴权笔记",
                "new_lobe_description": "记录登录态、Redis 滑动过期与鉴权中间件设计。",
            }
            eng.scripted_edit_plan_json = {
                "confirm_edit": True,
                "reason": "确认重命名并更新简介",
                "target_lobe_id": l1,
                "new_name": "后端鉴权笔记",
                "new_description": "记录登录态、Redis 滑动过期与鉴权中间件设计。",
                "cancel_reply": "",
            }
            done = [e for e in hub.stream_routed_request(eng, "把临时笔记重命名为后端鉴权笔记，简介改成记录登录态与鉴权") if e.get("done")][-1]
            rr = done["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "edit_lobe")
            self.assertTrue(rr["renamed"])
            self.assertTrue(rr["description_updated"])
            self.assertEqual(eng.lobes[l1].name, "后端鉴权笔记")
            self.assertIn("Redis", eng.lobes[l1].description)
            # Core Router 3-bit KV catalog immediately reflects updated title & description!
            router_texts = [r["raw_text"] for r in eng.list_lobe_engrams(rlid)]
            self.assertTrue(any("后端鉴权笔记" in t and "Redis" in t for t in router_texts))
            self.assertFalse(any("分类名称=临时笔记" in t for t in router_texts))
            # Stage-2 planner received actual candidate memory previews
            edit_prompt = [c["message"] for c in eng.chat_calls if c["message"].startswith(EDIT_LOBE_PLAN_MARK)][-1]
            self.assertIn("Redis 滑动过期", edit_prompt)

            # 2) Duplicate name collision is cleanly rejected without overwriting
            eng.scripted_edit_plan_json = {
                "confirm_edit": True,
                "reason": "尝试改为已有名称",
                "target_lobe_id": l1,
                "new_name": "架构设计",
                "new_description": "",
                "cancel_reply": "",
            }
            done_dup = [e for e in hub.stream_routed_request(eng, "把后端鉴权笔记改名为架构设计") if e.get("done")][-1]
            self.assertFalse(done_dup["router_result"]["ok"])
            self.assertEqual(done_dup["router_result"]["reason"], "duplicate_lobe_name")
            self.assertEqual(eng.lobes[l1].name, "后端鉴权笔记")

            # 3) AI cancel on ambiguity leaves route untouched
            eng.scripted_edit_plan_json = {
                "confirm_edit": False,
                "reason": "未明确指明要修改哪个路由",
                "target_lobe_id": "",
                "new_name": "",
                "new_description": "",
                "cancel_reply": "请指明需要重命名的具体记忆路由。",
            }
            done_cancel = [e for e in hub.stream_routed_request(eng, "把那个路由改下名字") if e.get("done")][-1]
            self.assertFalse(done_cancel["router_result"]["ok"])
            self.assertIn("请指明", done_cancel["answer"])

    def test_ai_delete_lobe_confirmed_cancelled_and_router_protected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _RouteTestEngine(Path(td))
            l_tmp = eng.create_lobe("废弃草稿", description="临时实验")["lobe"]["lobe_id"]
            l_keep = eng.create_lobe("核心架构", description="重要记录")["lobe"]["lobe_id"]
            eng.implant_memory("旧实验日志 1", lobe_id=l_tmp)
            eng.implant_memory("旧实验日志 2", lobe_id=l_tmp)

            hub = CoreRouterManager()
            hub.sync_router_catalog(eng)
            rlid = hub.find_router_lobe_id(eng)
            self.assertIsNotNone(rlid)

            # 1) Ambiguous request -> Stage-2 AI cancels and deletes NOTHING
            eng.scripted_router_json = {
                "reason": "用户想删除不用的路由",
                "action": "delete_lobe",
                "target_lobe_ids": [l_tmp],
            }
            eng.scripted_delete_lobe_plan_json = {
                "confirm_delete_lobe": False,
                "reason": "用户未点名具体路由",
                "target_lobe_ids": [],
                "cancel_reply": "删除路由不可恢复，请确认是否删除「废弃草稿」。",
            }
            done_c = [e for e in hub.stream_routed_request(eng, "把那个不用的路由删了") if e.get("done")][-1]
            self.assertFalse(done_c["router_result"]["ok"])
            self.assertIn(l_tmp, eng.lobes)
            self.assertEqual(eng.delete_lobe_calls, [])

            # 2) Confirmed delete -> removes route, KV cache, and Core Router entry
            eng.scripted_delete_lobe_plan_json = {
                "confirm_delete_lobe": True,
                "reason": "用户明确确认删除废弃草稿路由",
                "target_lobe_ids": [l_tmp],
                "cancel_reply": "",
            }
            done_ok = [e for e in hub.stream_routed_request(eng, "确认删除「废弃草稿」记忆路由") if e.get("done")][-1]
            rr = done_ok["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "delete_lobe")
            self.assertEqual(rr["deleted_lobe_ids"], [l_tmp])
            self.assertEqual(rr["deleted_memories"], 2)
            self.assertNotIn(l_tmp, eng.lobes)
            self.assertNotIn(l_tmp, eng.kv_cache_slots)
            self.assertIn(l_keep, eng.lobes)
            router_texts = [r["raw_text"] for r in eng.list_lobe_engrams(rlid)]
            self.assertFalse(any("废弃草稿" in t for t in router_texts))

            # 3) System router lobe can never be deleted even if hallucinated in Stage-1 or Stage-2
            eng.scripted_router_json = {"action": "delete_lobe", "target_lobe_ids": [rlid]}
            eng.scripted_delete_lobe_plan_json = {
                "confirm_delete_lobe": True,
                "reason": "错误指向系统路由",
                "target_lobe_ids": [rlid],
                "cancel_reply": "",
            }
            # Single turn without valid global target safely downgrades to chat and protects router
            done_r = [e for e in hub.stream_routed_request(eng, "删掉核心路由") if e.get("done")][-1]
            self.assertEqual(done_r["router_result"]["action"], "chat")
            self.assertIn(rlid, eng.lobes)
            # Even when Stage-2 runs (via history context), router lobe ID is filtered out & blocked!
            done_r2 = [
                e for e in hub.stream_routed_request(
                    eng,
                    "把它删掉",
                    history=[{"role": "user", "content": "刚才说的那个路由"}],
                )
                if e.get("done")
            ][-1]
            self.assertFalse(done_r2["router_result"]["ok"])
            self.assertEqual(done_r2["router_result"]["action"], "delete_lobe")
            self.assertIn(rlid, eng.lobes)

    def test_ai_merge_lobes_single_multi_source_cancel_and_project_scope(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _RouteTestEngine(Path(td))
            s1 = eng.create_lobe("旧笔记A", description="旧笔记A描述")["lobe"]["lobe_id"]
            s2 = eng.create_lobe("旧笔记B", description="旧笔记B描述")["lobe"]["lobe_id"]
            dst = eng.create_lobe("统一主库", description="主库描述")["lobe"]["lobe_id"]
            eng.implant_memory("主库记录 0", lobe_id=dst)
            eng.implant_memory("旧A记录 1", lobe_id=s1)
            eng.implant_memory("旧A记录 2", lobe_id=s1)
            eng.implant_memory("旧B记录 1", lobe_id=s2)

            hub = CoreRouterManager()
            hub.sync_router_catalog(eng)
            rlid = hub.find_router_lobe_id(eng)

            # 1) Project-scoped call blocks cross-route merge
            eng.lobes[dst].project_name = "main_proj"
            eng.scripted_router_json = {
                "action": "merge_lobes",
                "source_lobe_id": s1,
                "target_lobe_ids": [dst],
            }
            eng.scripted_merge_plan_json = {
                "confirm_merge": True,
                "reason": "合并",
                "source_lobe_ids": [s1],
                "dest_lobe_id": dst,
                "new_dest_name": "",
                "new_dest_description": "",
                "cancel_reply": "",
            }
            done_scoped = [
                e for e in hub.stream_routed_request(eng, "把旧笔记A合并到统一主库", project_name="main_proj")
                if e.get("done")
            ][-1]
            self.assertFalse(done_scoped["router_result"]["ok"])
            self.assertEqual(done_scoped["router_result"]["reason"], "cross_project_merge_blocked")
            self.assertIn(s1, eng.lobes)

            # 2) AI cancel leaves all routes & KV caches untouched
            eng.scripted_merge_plan_json = {
                "confirm_merge": False,
                "reason": "方向不明确",
                "source_lobe_ids": [],
                "dest_lobe_id": "",
                "new_dest_name": "",
                "new_dest_description": "",
                "cancel_reply": "请确认要保留哪个目标路由。",
            }
            done_cancel = [e for e in hub.stream_routed_request(eng, "把两个笔记合一下") if e.get("done")][-1]
            self.assertFalse(done_cancel["router_result"]["ok"])
            self.assertEqual(len(eng.merge_calls), 0)

            # 3) Multi-source merge (s1 + s2 -> dst) + optional post-merge rename & description update!
            eng.scripted_router_json = {
                "reason": "将旧笔记A与旧笔记B合并至统一主库并改名",
                "action": "merge_lobes",
                "source_lobe_id": s1,
                "target_lobe_ids": [s2, dst],
            }
            eng.scripted_merge_plan_json = {
                "confirm_merge": True,
                "reason": "合并旧笔记A、旧笔记B至统一主库，零遗漏迁移 KV Cache 并删除旧路由",
                "source_lobe_ids": [s1, s2],
                "dest_lobe_id": dst,
                "new_dest_name": "统一知识总库",
                "new_dest_description": "合并旧笔记A、旧笔记B与原主库的全部知识。",
                "cancel_reply": "",
            }
            done_ok = [
                e for e in hub.stream_routed_request(eng, "把旧笔记A和旧笔记B合并到统一主库，并改名为统一知识总库")
                if e.get("done")
            ][-1]
            rr = done_ok["router_result"]
            self.assertTrue(rr["ok"])
            self.assertEqual(rr["action"], "merge_lobes")
            self.assertEqual(rr["source_lobe_ids"], [s1, s2])
            self.assertEqual(rr["migrated_count"], 3)
            self.assertEqual(rr["dest_total_memories"], 4)
            self.assertTrue(rr["source_lobe_deleted"])
            self.assertTrue(rr["source_kv_deleted"])
            self.assertTrue(rr["post_renamed"])
            self.assertTrue(rr["post_desc_updated"])
            self.assertNotIn(s1, eng.lobes)
            self.assertNotIn(s2, eng.lobes)
            self.assertNotIn(s1, eng.kv_cache_slots)
            self.assertNotIn(s2, eng.kv_cache_slots)
            self.assertEqual(len(eng.engrams[dst]), 4)
            self.assertEqual(len(eng.kv_cache_slots[dst]), 16)
            self.assertEqual(eng.lobes[dst].name, "统一知识总库")
            # Core Router catalog synced: old routes gone, renamed dest present
            router_texts = [r["raw_text"] for r in eng.list_lobe_engrams(rlid)]
            self.assertFalse(any(f"分类ID={s1}" in t or f"分类ID={s2}" in t for t in router_texts))
            self.assertTrue(any(f"分类ID={dst}" in t and "分类名称=统一知识总库" in t for t in router_texts))

    def test_no_hardcoded_regex_can_trigger_new_route_actions(self) -> None:
        for act in ("edit_lobe", "delete_lobe", "merge_lobes"):
            self.assertIn(act, ROUTER_ACTIONS)
            self.assertIn(act, _IRREVERSIBLE_ACTIONS)
            self.assertEqual(_safe_heuristic_action(act), "chat")

        hub = CoreRouterManager()
        catalog = [
            {"lobe_id": "v9lobe_a", "name": "路由A", "description": "desc A", "index_mode": "kv_budget", "num_engrams": 2},
            {"lobe_id": "v9lobe_b", "name": "路由B", "description": "desc B", "index_mode": "kv_budget", "num_engrams": 3},
        ]
        # When router LLM fails to produce JSON, NONE of edit/delete/merge may be triggered by regexes
        for text in (
            "把路由A合并到路由B",
            "删除路由A这个记忆路由",
            "把路由A重命名为路由C",
            "修改路由A的简介为测试",
        ):
            dec = hub._finalize_decision(
                text, catalog, None, forced_action=None, router_thinking="", raw_out="not json"
            )
            self.assertNotIn(dec.action, ("edit_lobe", "delete_lobe", "merge_lobes"))

        # Single-turn hallucinated route action without targets downgrades safely to `chat`
        for act in ("edit_lobe", "delete_lobe", "merge_lobes"):
            dec = hub._finalize_decision(
                "随便聊聊今天的代码结构",
                catalog,
                {"action": act, "target_lobe_ids": [], "source_lobe_id": ""},
                forced_action=None,
                router_thinking="",
                raw_out="{}",
            )
            self.assertEqual(dec.action, "chat")

    def test_http_api_merge_lobes_and_mcp_route_management_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = _RouteTestEngine(Path(td))
            rlid = eng.create_lobe("核心路由", lobe_type="router", index_mode="kv_budget", kv_bits=3)["lobe"]["lobe_id"]
            src = eng.create_lobe("源路由", description="旧源简介")["lobe"]["lobe_id"]
            dst = eng.create_lobe("目标路由", description="目标简介")["lobe"]["lobe_id"]
            del_lobe = eng.create_lobe("待删路由", description="临时")["lobe"]["lobe_id"]
            eng.implant_memory("待迁移记录", lobe_id=src)

            with mock.patch.object(srv, "SubconsciousEngramEngine", return_value=eng):
                app = srv.create_app(eng.brain, state_root=Path(td))
            with TestClient(app) as client:
                # 1) Attempting to delete system router via HTTP returns 400
                r_del = client.delete(f"/api/lobes/{rlid}")
                self.assertEqual(r_del.status_code, 400)
                self.assertIn(rlid, eng.lobes)

                # 2) MCP memory_route -> AI edit_lobe (rename + description)
                eng.scripted_router_json = {
                    "action": "edit_lobe",
                    "target_lobe_ids": [dst],
                    "new_lobe_name": "主目标路由",
                    "new_lobe_description": "主目标路由最新简介",
                }
                eng.scripted_edit_plan_json = {
                    "confirm_edit": True,
                    "reason": "确认重命名并更新简介",
                    "target_lobe_id": dst,
                    "new_name": "主目标路由",
                    "new_description": "主目标路由最新简介",
                    "cancel_reply": "",
                }
                r_call = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {"name": "memory_route", "arguments": {"request": "把目标路由改名为主目标路由并更新简介"}},
                    },
                )
                self.assertEqual(r_call.status_code, 200)
                tid = r_call.json()["result"]["structuredContent"]["task_id"]
                r_res = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 11,
                        "method": "tools/call",
                        "params": {"name": "memory_result", "arguments": {"task_id": tid, "wait_seconds": 10}},
                    },
                )
                self.assertEqual(r_res.status_code, 200)
                sc = r_res.json()["result"]["structuredContent"]
                self.assertEqual(sc["status"], "completed")
                self.assertEqual(sc["action"], "edit_lobe")
                self.assertEqual(eng.lobes[dst].name, "主目标路由")

                # 3) MCP memory_route -> AI merge_lobes (direct merge + delete old route)
                eng.scripted_router_json = {
                    "action": "merge_lobes",
                    "source_lobe_id": src,
                    "target_lobe_ids": [dst],
                }
                eng.scripted_merge_plan_json = {
                    "confirm_merge": True,
                    "reason": "确认将源路由直接合并至主目标路由并删除旧路由",
                    "source_lobe_ids": [src],
                    "dest_lobe_id": dst,
                    "new_dest_name": "",
                    "new_dest_description": "",
                    "cancel_reply": "",
                }
                r_mcall = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {"name": "memory_route", "arguments": {"request": "把源路由合并到主目标路由"}},
                    },
                )
                mtid = r_mcall.json()["result"]["structuredContent"]["task_id"]
                r_mres = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 13,
                        "method": "tools/call",
                        "params": {"name": "memory_result", "arguments": {"task_id": mtid, "wait_seconds": 10}},
                    },
                )
                msc = r_mres.json()["result"]["structuredContent"]
                self.assertEqual(msc["status"], "completed")
                self.assertEqual(msc["action"], "merge_lobes")
                self.assertNotIn(src, eng.lobes)
                self.assertEqual(len(eng.engrams[dst]), 1)

                # 4) MCP memory_route -> AI delete_lobe
                eng.scripted_router_json = {"action": "delete_lobe", "target_lobe_ids": [del_lobe]}
                eng.scripted_delete_lobe_plan_json = {
                    "confirm_delete_lobe": True,
                    "reason": "确认删除待删路由",
                    "target_lobe_ids": [del_lobe],
                    "cancel_reply": "",
                }
                r_dcall = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 14,
                        "method": "tools/call",
                        "params": {"name": "memory_route", "arguments": {"request": "删除待删路由"}},
                    },
                )
                dtid = r_dcall.json()["result"]["structuredContent"]["task_id"]
                r_dres = client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 15,
                        "method": "tools/call",
                        "params": {"name": "memory_result", "arguments": {"task_id": dtid, "wait_seconds": 10}},
                    },
                )
                dsc = r_dres.json()["result"]["structuredContent"]
                self.assertEqual(dsc["status"], "completed")
                self.assertEqual(dsc["action"], "delete_lobe")
                self.assertNotIn(del_lobe, eng.lobes)

                # 5) HTTP POST /api/lobes/merge also works directly
                s_extra = eng.create_lobe("HTTP源路由", description="源")["lobe"]["lobe_id"]
                eng.implant_memory("HTTP迁移条目", lobe_id=s_extra)
                r_merge = client.post(
                    "/api/lobes/merge",
                    json={"source_lobe_id": s_extra, "dest_lobe_id": dst, "delete_source": True},
                )
                self.assertEqual(r_merge.status_code, 200, r_merge.text)
                body = r_merge.json()
                self.assertTrue(body["ok"])
                self.assertEqual(body["migrated_count"], 1)
                self.assertTrue(body["source_lobe_deleted"])
                self.assertNotIn(s_extra, eng.lobes)
                self.assertEqual(len(eng.engrams[dst]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
