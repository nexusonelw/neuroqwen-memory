"""
Tests for Constant-Size Per-Route Neural Perception Capsules (`RoutingSynapseCapsule`):
  - Layer A (required, all architectures): constant-size FPS hidden prototypes (<=128)
    + constant-size water-filled 2-bit position-free semantic Keys (<=512)
  - Layer B (optional GDN enhancement): 8-bit quantized GDN fast-weight states
    (`off` | `top4` | `all`) with zero-dequantization readout energy scoring
  - CoreRouterManager integration: catalog sync loads capsules, `route_request_stream`
    runs single-forward neural probing and injects resonance evidence into Stage 1
  - Settings persistence & automatic regeneration of existing categories when
    `router_capsule_gdn_mode` is changed (`POST /api/settings` + SSE rebuild stream)

Run: .venv/bin/python -m unittest tests.test_router_capsules -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from neuroqwen import server as srv  # noqa: E402
from neuroqwen.engram_v9 import SubconsciousEngramEngine, V9LobeInfo  # noqa: E402
from neuroqwen.layers import PersistentGatedDeltaNet  # noqa: E402
from neuroqwen.memory_hub import (  # noqa: E402
    DELETE_PLAN_MARK,
    CoreRouterManager,
    MemoryRequestScheduler,
    _is_non_store_memory_command,
    _looks_like_declarative_fact,
)
from neuroqwen.router_capsule import (  # noqa: E402
    CAPSULE_MAX_HIDDEN_PROTOS,
    CAPSULE_MAX_KEY_SLOTS,
    CAPSULE_SEED_EID,
    ROUTER_CAPSULE_GDN_MODE_DEFAULT,
    ROUTER_CAPSULE_GDN_MODES,
    ROUTER_CAPSULE_MAGIC_VER,
    ROUTER_CAPSULE_META_FILENAME,
    RoutingSynapseCapsule,
    compact_hidden_prototypes,
    compact_key_slots,
    load_router_capsule,
    normalize_router_capsule_gdn_mode,
    pack_hidden_4bit,
    pack_keys_2bit,
    save_router_capsule,
    score_router_capsules,
    select_capsule_gdn_layers,
    unpack_hidden_f32,
)


class CapsuleCompactionAndSizingTests(unittest.TestCase):
    def test_mode_normalization_and_layer_selection(self) -> None:
        self.assertEqual(normalize_router_capsule_gdn_mode("off"), "off")
        self.assertEqual(normalize_router_capsule_gdn_mode("top4"), "top4")
        self.assertEqual(normalize_router_capsule_gdn_mode("all"), "all")
        for junk in (None, "", "invalid", 123):
            self.assertEqual(
                normalize_router_capsule_gdn_mode(junk), ROUTER_CAPSULE_GDN_MODE_DEFAULT
            )

        qwen35_gdn = [i for i in range(32) if (i + 1) % 4 != 0]  # 24 GDN layers
        self.assertEqual(len(qwen35_gdn), 24)
        self.assertEqual(select_capsule_gdn_layers(qwen35_gdn, "off"), [])
        self.assertEqual(select_capsule_gdn_layers(qwen35_gdn, "top4"), qwen35_gdn[-4:])
        self.assertEqual(select_capsule_gdn_layers(qwen35_gdn, "all"), qwen35_gdn)
        # Non-GDN model always selects []
        self.assertEqual(select_capsule_gdn_layers([], "all"), [])

    def test_hidden_fps_compaction_caps_size_and_preserves_rare_outlier(self) -> None:
        rng = np.random.default_rng(7)
        d = 128
        # 500 vectors clustered tightly around direction e0, plus 1 rare outlier at eid=12 along e1
        base_dir = np.zeros((d,), dtype=np.float32)
        base_dir[0] = 1.0
        rare_dir = np.zeros((d,), dtype=np.float32)
        rare_dir[1] = 1.0

        vecs = base_dir[None, :] + 0.03 * rng.standard_normal((501, d)).astype(np.float32)
        eids = np.arange(-1, 500, dtype=np.int32)  # -1 is seed, 0..499 are real engrams
        vecs[13] = rare_dir  # corresponds to eid == 12

        out_eids, out_h = compact_hidden_prototypes(
            eids, {24: mx.array(vecs), 28: mx.array(vecs)}, max_protos=CAPSULE_MAX_HIDDEN_PROTOS
        )
        self.assertLessEqual(int(out_eids.size), CAPSULE_MAX_HIDDEN_PROTOS)
        self.assertEqual(int(out_h[24].shape[0]), int(out_eids.size))
        self.assertIn(CAPSULE_SEED_EID, out_eids.tolist())
        # FPS must preserve the buried rare outlier topic!
        self.assertIn(12, out_eids.tolist())

    def test_key_water_filling_compaction_caps_slots_and_covers_all_episodes(self) -> None:
        rng = np.random.default_rng(11)
        n_eps = 40
        slots_per_ep = 60
        total_real = n_eps * slots_per_ep
        seed_n = 24
        eids = np.concatenate(
            [
                np.full((seed_n,), CAPSULE_SEED_EID, dtype=np.int32),
                np.repeat(np.arange(n_eps, dtype=np.int32), slots_per_ep),
            ]
        )
        k_raw = mx.array(
            rng.standard_normal((1, 4, seed_n + total_real, 64)).astype(np.float32)
        )
        k_q2 = pack_keys_2bit(k_raw)

        out_eids, out_k = compact_key_slots(
            eids, {19: k_q2, 23: k_q2}, max_slots=CAPSULE_MAX_KEY_SLOTS
        )
        self.assertLessEqual(int(out_eids.size), CAPSULE_MAX_KEY_SLOTS)
        # Water-filling guarantees every one of the 40 episodes gets >= 1 representative slot
        kept_real_eids = set(int(x) for x in out_eids.tolist() if x >= 0)
        self.assertEqual(len(kept_real_eids), n_eps)
        self.assertEqual(int(out_k[19][0].shape[2]), int(out_eids.size))

    def test_qwen35_9b_footprint_matches_budget_and_roundtrips_disk(self) -> None:
        # Exact Qwen3.5-9B dimensions: D=4096, 2 hidden layers, 4 gaze FA layers (4 kv heads x 256),
        # 24 GDN layers (32 x 128 x 128)
        cap = RoutingSynapseCapsule()
        cap.lobe_id = "v9lobe_budget_test"
        cap.gdn_mode = "all"
        cap.hidden_layers = [24, 28]
        cap.key_layers = [19, 23, 27, 31]
        qwen35_gdn = [i for i in range(32) if (i + 1) % 4 != 0]
        cap.gdn_layers = list(qwen35_gdn)
        cap.proto_eids = np.arange(CAPSULE_MAX_HIDDEN_PROTOS, dtype=np.int32)
        cap.key_eids = np.arange(CAPSULE_MAX_KEY_SLOTS, dtype=np.int32)

        for l in cap.hidden_layers:
            cap.proto_h_raw[l] = pack_hidden_4bit(mx.zeros((CAPSULE_MAX_HIDDEN_PROTOS, 4096), dtype=mx.float16))
        for l in cap.key_layers:
            cap.key_q2[l] = pack_keys_2bit(mx.zeros((1, 4, CAPSULE_MAX_KEY_SLOTS, 256), dtype=mx.bfloat16))
        for l in cap.gdn_layers:
            cap.gdn_state_q[l] = PersistentGatedDeltaNet.quantize_state_8bit(
                mx.zeros((1, 32, 128, 128), dtype=mx.float32)
            )
            cap.gdn_conv[l] = mx.zeros((1, 3, 8192), dtype=mx.bfloat16)
            cap.gdn_rest_energy[l] = np.ones((32,), dtype=np.float32)
        cap.ready = True
        cap.rebuild_runtime_hidden_cache()

        a_mb = (cap.hidden_nbytes + cap.key_nbytes) / (1024**2)
        all_gdn_mb = cap.gdn_nbytes / (1024**2)
        # Layer A (hidden 4-bit + 8-bit runtime + 512x4 2-bit keys) stays compact (~2.3 MiB RAM)
        self.assertLess(a_mb, 3.0)
        # Full 24-layer 8-bit GDN is ~13.9 MiB (vs 49.12 MiB fp32!)
        self.assertGreater(all_gdn_mb, 12.0)
        self.assertLess(all_gdn_mb, 16.0)

        with tempfile.TemporaryDirectory() as td:
            meta = save_router_capsule(Path(td), cap)
            self.assertEqual(meta["gdn_layer_count"], 24)
            loaded = load_router_capsule(Path(td), "v9lobe_budget_test")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.proto_count, CAPSULE_MAX_HIDDEN_PROTOS)
            self.assertEqual(loaded.key_slots, CAPSULE_MAX_KEY_SLOTS)
            self.assertEqual(len(loaded.gdn_state_q), 24)

            # Fast zero-forward downgrade all -> top4 (~2.3 MiB)
            self.assertTrue(loaded.trim_gdn_layers("top4", qwen35_gdn))
            self.assertEqual(len(loaded.gdn_state_q), 4)
            top4_gdn_mb = loaded.gdn_nbytes / (1024**2)
            self.assertGreater(top4_gdn_mb, 1.8)
            self.assertLess(top4_gdn_mb, 3.0)

            # Fast zero-forward downgrade top4 -> off (0 MiB GDN)
            self.assertTrue(loaded.trim_gdn_layers("off", qwen35_gdn))
            self.assertEqual(len(loaded.gdn_state_q), 0)
            self.assertEqual(loaded.gdn_nbytes, 0)
            # Downgrading back up requires rebuild -> returns False
            self.assertFalse(loaded.trim_gdn_layers("top4", qwen35_gdn))


class MultiChannelCapsuleScoringTests(unittest.TestCase):
    def _make_capsule(
        self,
        lobe_id: str,
        target_axis: int,
        *,
        with_gdn: bool = True,
        d_model: int = 128,
        d_head: int = 64,
    ) -> RoutingSynapseCapsule:
        cap = RoutingSynapseCapsule()
        cap.lobe_id = lobe_id
        cap.gdn_mode = "top4" if with_gdn else "off"
        cap.hidden_layers = [24, 28]
        cap.key_layers = [19, 23]
        cap.gdn_layers = [29, 30] if with_gdn else []

        # Build distinct orthogonal topic signature at `target_axis` for engram #77
        h_mat = np.full((8, d_model), 0.01, dtype=np.float32)
        h_mat[:, 0] = 0.2  # shared background
        h_mat[3, :] = 0.0
        h_mat[3, target_axis] = 1.0  # strong topic vector at index 3 -> eid=77
        cap.proto_eids = np.array([-1, 10, 20, 77, 30, 40, 50, 60], dtype=np.int32)
        for l in cap.hidden_layers:
            cap.proto_h_raw[l] = pack_hidden_4bit(mx.array(h_mat))

        k_mat = np.full((1, 2, 16, d_head), 0.01, dtype=np.float32)
        k_mat[:, :, :, 0] = 0.2
        k_mat[:, :, 6:8, :] = 0.0
        k_mat[:, :, 6:8, target_axis % d_head] = 4.0  # strong key slots -> eid=77
        k_eids = np.full((16,), 10, dtype=np.int32)
        k_eids[6:8] = 77
        cap.key_eids = k_eids
        for l in cap.key_layers:
            cap.key_q2[l] = pack_keys_2bit(mx.array(k_mat))

        if with_gdn:
            # GDN state matrix (1, 4, 64, 64): write strong associative column along `target_axis % 64`
            s_np = np.zeros((1, 4, 64, 64), dtype=np.float32)
            s_np[:, :, :, 0] = 0.25  # small baseline energy on axis 0
            s_np[:, :, :, target_axis % 64] = 3.0
            for l in cap.gdn_layers:
                cap.gdn_state_q[l] = PersistentGatedDeltaNet.quantize_state_8bit(mx.array(s_np))

        cap.ready = True
        rest_h_vec = np.zeros((d_model,), dtype=np.float32)
        rest_h_vec[0] = 1.0
        rest_h = {l: mx.array(rest_h_vec) for l in cap.hidden_layers}
        cap.rebuild_runtime_hidden_cache(rest_unit_by_layer=rest_h)

        if with_gdn:
            q_rest_g = np.zeros((1, 2, 2, 64), dtype=np.float32)
            q_rest_g[:, :, :, 0] = 1.0
            cap.apply_gdn_resting_baseline({l: mx.array(q_rest_g) for l in cap.gdn_layers})
        return cap

    def test_ab_scoring_identifies_hidden_topic_despite_unrelated_name(self) -> None:
        # Route 0 has a generic/misleading name ("日常杂项"), but holds topic axis=5!
        c0 = self._make_capsule("lobe_misc", target_axis=5, with_gdn=True)
        c1 = self._make_capsule("lobe_health", target_axis=12, with_gdn=True)
        c2 = self._make_capsule("lobe_code", target_axis=20, with_gdn=True)
        capsules = [("lobe_misc", "日常杂项", c0), ("lobe_health", "健康医疗", c1), ("lobe_code", "项目代码", c2)]

        # Query matching axis=5
        qh = np.zeros((1, 3, 128), dtype=np.float32)
        qh[:, :, 5] = 1.0
        qk = np.zeros((1, 4, 3, 64), dtype=np.float32)
        qk[:, :, :, 5] = 4.0
        qg = np.zeros((1, 3, 2, 64), dtype=np.float32)
        qg[:, :, :, 5] = 1.0

        rest_h_vec = np.zeros((128,), dtype=np.float32)
        rest_h_vec[0] = 1.0
        rest_qk = np.zeros((1, 4, 2, 64), dtype=np.float32)
        rest_qk[:, :, :, 0] = 4.0

        res = score_router_capsules(
            capsules,
            q_hidden={24: mx.array(qh), 28: mx.array(qh)},
            q_unrot={19: mx.array(qk), 23: mx.array(qk)},
            q_gdn={29: mx.array(qg), 30: mx.array(qg)},
            rest_unit_by_layer={24: mx.array(rest_h_vec), 28: mx.array(rest_h_vec)},
            rest_q_unrot={19: mx.array(rest_qk), 23: mx.array(rest_qk)},
            gdn_mode="top4",
        )
        self.assertTrue(res["ok"])
        self.assertFalse(res["resting"])
        self.assertTrue(res["has_gdn_signal"])
        self.assertTrue(res["has_hidden_signal"])
        self.assertTrue(res["has_key_signal"])
        top = res["rankings"][0]
        self.assertEqual(top["lobe_id"], "lobe_misc")
        self.assertEqual(top["level"], "strong")
        self.assertGreater(top["gdn_gain"], 1.0)
        self.assertIn(77, top["matched_engram_ids"])

    def test_neutral_resting_query_stays_silent(self) -> None:
        c0 = self._make_capsule("lobe_a", target_axis=5, with_gdn=True)
        c1 = self._make_capsule("lobe_b", target_axis=12, with_gdn=True)
        capsules = [("lobe_a", "A", c0), ("lobe_b", "B", c1)]

        qh = np.zeros((1, 2, 128), dtype=np.float32)
        qh[:, :, 0] = 1.0
        qk = np.zeros((1, 4, 2, 64), dtype=np.float32)
        qk[:, :, :, 0] = 4.0
        qg = np.zeros((1, 2, 2, 64), dtype=np.float32)
        qg[:, :, :, 0] = 1.0
        rest_h_vec = np.zeros((128,), dtype=np.float32)
        rest_h_vec[0] = 1.0

        res = score_router_capsules(
            capsules,
            q_hidden={24: mx.array(qh), 28: mx.array(qh)},
            q_unrot={19: mx.array(qk), 23: mx.array(qk)},
            q_gdn={29: mx.array(qg), 30: mx.array(qg)},
            rest_unit_by_layer={24: mx.array(rest_h_vec), 28: mx.array(rest_h_vec)},
            rest_q_unrot={19: mx.array(qk), 23: mx.array(qk)},
            gdn_mode="top4",
        )
        self.assertTrue(res["resting"])
        for r in res["rankings"]:
            self.assertEqual(r["level"], "resting")

    def test_non_gdn_full_attention_mode_works_with_layer_a_only(self) -> None:
        c0 = self._make_capsule("lobe_gemma_0", target_axis=9, with_gdn=False)
        c1 = self._make_capsule("lobe_gemma_1", target_axis=15, with_gdn=False)
        capsules = [("lobe_gemma_0", "书签", c0), ("lobe_gemma_1", "账目", c1)]

        qh = np.zeros((1, 2, 128), dtype=np.float32)
        qh[:, :, 9] = 1.0
        qk = np.zeros((1, 4, 2, 64), dtype=np.float32)
        qk[:, :, :, 9] = 4.0
        rest_h_vec = np.zeros((128,), dtype=np.float32)
        rest_h_vec[0] = 1.0
        rest_qk = np.zeros((1, 4, 2, 64), dtype=np.float32)
        rest_qk[:, :, :, 0] = 4.0

        res = score_router_capsules(
            capsules,
            q_hidden={24: mx.array(qh), 28: mx.array(qh)},
            q_unrot={19: mx.array(qk), 23: mx.array(qk)},
            q_gdn={},
            rest_unit_by_layer={24: mx.array(rest_h_vec), 28: mx.array(rest_h_vec)},
            rest_q_unrot={19: mx.array(rest_qk), 23: mx.array(rest_qk)},
            gdn_mode="off",
        )
        self.assertFalse(res["has_gdn_signal"])
        self.assertFalse(res["resting"])
        self.assertEqual(res["rankings"][0]["lobe_id"], "lobe_gemma_0")
        self.assertEqual(res["rankings"][0]["level"], "strong")


class _StubCapsuleEngine:
    """Lightweight engine double verifying router sync, probing, and settings rebuild hooks."""

    def __init__(self) -> None:
        self.current_model_id = "Qwen3.5-9B"
        self.current_model_path = "/fake/Qwen3.5-9B"
        self.current_model_name = "Qwen3.5-9B"
        self.router_capsule_gdn_mode = ROUTER_CAPSULE_GDN_MODE_DEFAULT
        self.lobes: Dict[str, V9LobeInfo] = {}
        self.engrams: Dict[str, Dict[int, Dict[str, Any]]] = {}
        self.doc_timestamps: Dict[str, Dict[int, float]] = {}
        self.lobe_last_access: Dict[str, float] = {}
        self.router_capsules: Dict[str, RoutingSynapseCapsule] = {}
        self.sync_calls: List[Dict[str, Any]] = []
        self.probe_calls: List[Dict[str, Any]] = []
        self.captured_prompts: List[str] = []
        self.memory_verification_enabled: bool = False

    def _is_lobe_compatible_with_path(self, info: V9LobeInfo, target_path: str) -> bool:
        return info.model_path == target_path

    def set_router_capsule_gdn_mode(self, mode: Any) -> str:
        self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(mode)
        return self.router_capsule_gdn_mode

    def create_lobe(self, **kwargs: Any) -> Dict[str, Any]:
        lid = kwargs.get("lobe_id") or f"v9lobe_{len(self.lobes) + 1:04d}"
        now = time.time()
        info = V9LobeInfo(
            lobe_id=lid,
            name=str(kwargs.get("name", "")).strip(),
            created_at=now,
            model_id=kwargs.get("model_id") or self.current_model_id,
            model_path=kwargs.get("model_path") or self.current_model_path,
            model_name=kwargs.get("model_name") or self.current_model_name,
            index_mode=kwargs.get("index_mode") or "hidden_ms",
            compile_policy=kwargs.get("compile_policy") or "uncapped",
            kv_bits=int(kwargs.get("kv_bits") or 3),
            lobe_type=kwargs.get("lobe_type") or "global",
            description=str(kwargs.get("description") or ""),
            updated_at=now,
        )
        self.lobes[lid] = info
        self.engrams[lid] = {}
        self.doc_timestamps[lid] = {}
        self.lobe_last_access[lid] = now
        return {"ok": True, "lobe": info.__dict__}

    def implant_memory(self, text: str, lobe_id: str, **kwargs: Any) -> Dict[str, Any]:
        existing = self.engrams.setdefault(lobe_id, {})
        eid = (max(existing.keys()) + 1) if existing else 0
        now = time.time()
        existing[eid] = {
            "engram_id": eid,
            "raw_text": text,
            "created_at": now,
            "updated_at": now,
        }
        self.doc_timestamps.setdefault(lobe_id, {})[eid] = now
        return {"engram_id": eid, "lobe_id": lobe_id}

    def list_lobe_engrams(self, lobe_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        rows = list(self.engrams.get(lobe_id, {}).values())
        rows.sort(key=lambda r: int(r["engram_id"]))
        return rows[:limit]

    def delete_memory(self, engram_id: int, lobe_id: str) -> Dict[str, Any]:
        self.engrams.get(lobe_id, {}).pop(engram_id, None)
        self.doc_timestamps.get(lobe_id, {}).pop(engram_id, None)
        return {
            "ok": True,
            "lobe_id": lobe_id,
            "lobe_name": self.lobes[lobe_id].name if lobe_id in self.lobes else lobe_id,
            "deleted_id": engram_id,
            "remaining_memories": len(self.engrams.get(lobe_id, {})),
        }

    def _get_lobe_intuition_meta(self, lobe_id: str) -> Dict[str, Any]:
        return {"exists": True, "needs_rebuild": False, "kv_bits": 3}

    def sync_router_capsules(
        self, *, gdn_mode: Optional[str] = None, force_rebuild: bool = False
    ) -> Dict[str, Any]:
        if gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
        self.sync_calls.append(
            {"gdn_mode": self.router_capsule_gdn_mode, "force_rebuild": force_rebuild}
        )
        return self.get_router_capsule_stats()

    def rebuild_router_capsules_stream(
        self, *, gdn_mode: Optional[str] = None, force_rebuild: bool = True
    ) -> Generator[Dict[str, Any], None, None]:
        if gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
        self.sync_calls.append(
            {"gdn_mode": self.router_capsule_gdn_mode, "force_rebuild": force_rebuild, "stream": True}
        )
        globals_list = [l for l in self.lobes.values() if l.lobe_type == "global"]
        yield {"stage": "start", "total": len(globals_list), "done": 0, "gdn_mode": self.router_capsule_gdn_mode}
        for i, inf in enumerate(globals_list, start=1):
            yield {
                "stage": "progress",
                "done": i,
                "total": len(globals_list),
                "pct": round(i * 100.0 / max(1, len(globals_list)), 1),
                "lobe_id": inf.lobe_id,
                "lobe_name": inf.name,
                "capsule_mb": 3.4,
                "item_ms": 12.0,
            }
        yield {"stage": "done", "ok": True, "done": len(globals_list), "total": len(globals_list), **self.get_router_capsule_stats()}

    def get_router_capsule_stats(self) -> Dict[str, Any]:
        globals_list = [l for l in self.lobes.values() if l.lobe_type == "global"]
        sel = 0 if self.router_capsule_gdn_mode == "off" else (24 if self.router_capsule_gdn_mode == "all" else 4)
        per_mb = 1.2 if sel == 0 else (15.1 if sel == 24 else 3.4)
        return {
            "gdn_mode": self.router_capsule_gdn_mode,
            "effective_gdn_mode": self.router_capsule_gdn_mode,
            "has_gdn_layers": True,
            "gdn_total_layers": 24,
            "gdn_selected_layers": sel,
            "loaded_count": len(globals_list),
            "global_count": len(globals_list),
            "total_mb": round(len(globals_list) * per_mb, 2),
        }

    def probe_router_capsules(
        self, user_text: str, lobe_ids: List[str], *, history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        self.probe_calls.append({"user_text": user_text, "lobe_ids": list(lobe_ids)})
        return {
            "ok": True,
            "probed_count": len(lobe_ids),
            "gdn_mode": self.router_capsule_gdn_mode,
            "has_gdn_signal": self.router_capsule_gdn_mode != "off",
            "total_capsule_mb": 6.8,
            "elapsed_ms": 23.4,
            "resting": False,
            "rankings": [
                {
                    "lobe_id": lobe_ids[0],
                    "name": self.lobes[lobe_ids[0]].name,
                    "level": "strong",
                    "score": 0.91,
                    "z_score": 1.82,
                    "hidden_diff": 0.14,
                    "key_gain": 0.08,
                    "gdn_gain": 0.31,
                    "matched_engram_ids": [1],
                    "evidence_snippets": ["#1: 支付服务使用双写幂等表校验订单状态"],
                }
            ],
        }

    def stream_chat_v9(self, prompt: str, **kwargs: Any) -> Generator[Dict[str, Any], None, None]:
        self.captured_prompts.append(prompt)
        first_global = next(lid for lid, info in self.lobes.items() if info.lobe_type == "global")
        yield {
            "delta": json.dumps(
                {
                    "reason": "恒定压缩胶囊显示强共振并命中幂等表线索",
                    "action": "query",
                    "source_lobe_id": "",
                    "target_lobe_ids": [first_global],
                    "missing_category_name": "",
                    "store_memory": False,
                    "store_lobe_id": "",
                    "new_lobe_name": "",
                    "new_lobe_description": "",
                    "memory_content": "",
                    "target_memory_query": "",
                    "target_engram_id": None,
                    "query_text": "支付服务幂等表",
                },
                ensure_ascii=False,
            )
        }


class RouterCapsuleIntegrationAndSettingsTests(unittest.TestCase):
    def test_sync_loads_capsules_and_route_stream_injects_resonance_into_prompt(self) -> None:
        eng = _StubCapsuleEngine()
        eng.create_lobe(
            name="日常杂项",
            lobe_id="v9lobe_misc",
            lobe_type="global",
            description="零散备忘",
        )
        eng.create_lobe(
            name="个人档案",
            lobe_id="v9lobe_profile",
            lobe_type="global",
            description="个人信息",
        )
        router = CoreRouterManager()
        router.set_capsule_gdn_mode("top4", engine=eng)

        events = list(router.route_request_stream(eng, "支付服务的幂等表怎么设计的？"))
        stages = [e.get("router_stage") for e in events if e.get("router_stage")]
        self.assertIn("syncing", stages)
        self.assertIn("probing", stages)
        self.assertIn("routing", stages)
        self.assertGreaterEqual(len(eng.sync_calls), 1)
        self.assertEqual(len(eng.probe_calls), 1)

        # Prompt must contain the neural capsule resonance block and SQLite evidence clue!
        self.assertEqual(len(eng.captured_prompts), 1)
        self.assertIn("恒定压缩记忆胶囊神经感知结果", eng.captured_prompts[0])
        self.assertIn("支付服务使用双写幂等表校验订单状态", eng.captured_prompts[0])

        dec_evt = next(e for e in events if "router_decision" in e)
        dec = dec_evt["router_decision"]
        self.assertEqual(dec.target_lobe_ids, ["v9lobe_misc"])
        self.assertEqual(dec.timings_ms["capsule_gdn_mode"], "top4")
        self.assertEqual(dec.timings_ms["capsule_top_lobe_ids"], ["v9lobe_misc"])

    def test_idle_unload_evicts_heavy_indexes_but_preserves_resident_capsules(self) -> None:
        eng = SubconsciousEngramEngine.__new__(SubconsciousEngramEngine)
        eng.lobes = {
            "v9lobe_g": V9LobeInfo(
                lobe_id="v9lobe_g",
                name="测试分类",
                created_at=1.0,
                model_id="m",
                model_path="/m",
                model_name="m",
                lobe_type="global",
            )
        }
        eng.active_query_lobes = []
        eng.default_write_lobe = "v9lobe_other"
        eng.lobe_last_access = {"v9lobe_g": 1.0}
        eng.fields = {}
        eng.neural_indices = {}
        cap = RoutingSynapseCapsule()
        cap.lobe_id = "v9lobe_g"
        cap.ready = True
        eng.router_capsules = {"v9lobe_g": cap}

        class _DummyIdx:
            def __init__(self) -> None:
                self.ready = True
                self.needs_rebuild = False
                self.cleared = False

            def clear(self) -> None:
                self.cleared = True
                self.ready = False

        class _DummyPool:
            resident_keys: List[Any] = []

            def clear(self) -> None:
                pass

        dummy_idx = _DummyIdx()
        eng.neural_indices["v9lobe_g"] = dummy_idx  # type: ignore[assignment]
        eng.working_pool = _DummyPool()  # type: ignore[assignment]
        eng._compiled_pool_cache = {}
        eng._mount_pool_to_brain_layers = lambda: None  # type: ignore[method-assign]

        unloaded = eng.unload_idle_lobes(60.0, now=500.0)
        self.assertEqual(unloaded, ["v9lobe_g"])
        self.assertTrue(dummy_idx.cleared)
        self.assertNotIn("v9lobe_g", eng.neural_indices)
        # Constant-size capsule stays resident in RAM!
        self.assertIn("v9lobe_g", eng.router_capsules)
        self.assertTrue(eng.router_capsules["v9lobe_g"].ready)

    def test_settings_persistence_and_auto_rebuild_on_gdn_mode_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sched = MemoryRequestScheduler(root)
            self.assertEqual(sched.router_capsule_gdn_mode, "top4")
            sched.update_settings(router_capsule_gdn_mode="all")
            self.assertEqual(sched.router_capsule_gdn_mode, "all")
            # Reload from disk
            sched2 = MemoryRequestScheduler(root)
            self.assertEqual(sched2.router_capsule_gdn_mode, "all")

            # Verify HTTP /api/settings triggers automatic rebuild of existing categories when changed
            app = srv.create_app(None, state_root=root)
            stub = _StubCapsuleEngine()
            stub.create_lobe(name="项目A", lobe_id="v9lobe_pa", lobe_type="global", description="测试A")
            # Inject stub into app closure by calling create_app? Instead attach through state + TestClient
            # Better: build app directly with monkeypatched SubconsciousEngramEngine or test with real FastAPI routes!
            with TestClient(app) as client:
                r0 = client.get("/api/settings")
                self.assertEqual(r0.status_code, 200)
                self.assertEqual(r0.json()["settings"]["router_capsule_gdn_mode"], "all")

                # Update setting while model-less -> persists cleanly
                r1 = client.post("/api/settings", json={"router_capsule_gdn_mode": "top4"})
                self.assertEqual(r1.status_code, 200)
                self.assertTrue(r1.json()["capsule_mode_changed"])
                self.assertEqual(r1.json()["router_capsule_gdn_mode"], "top4")
                self.assertEqual(app.state.core_router.router_capsule_gdn_mode, "top4")

                # Reject invalid mode
                r_bad = client.post("/api/settings", json={"router_capsule_gdn_mode": "top99"})
                self.assertEqual(r_bad.status_code, 422)

    def test_settings_api_rebuilds_existing_data_with_live_engine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stub = _StubCapsuleEngine()
            stub.create_lobe(name="项目A", lobe_id="v9lobe_pa", lobe_type="global", description="测试A")
            stub.create_lobe(name="项目B", lobe_id="v9lobe_pb", lobe_type="global", description="测试B")

            class _FakeBrain:
                model_path = "/fake/Qwen3.5-9B"

            orig_cls = srv.SubconsciousEngramEngine
            srv.SubconsciousEngramEngine = lambda brain, root_dir=None: stub  # type: ignore[misc,assignment]
            try:
                app = srv.create_app(_FakeBrain(), state_root=root)  # type: ignore[arg-type]
            finally:
                srv.SubconsciousEngramEngine = orig_cls

            stub.sync_calls.clear()
            with TestClient(app) as client:
                # Changing from default "top4" -> "all" must automatically regenerate existing data!
                r1 = client.post("/api/settings", json={"router_capsule_gdn_mode": "all"})
                self.assertEqual(r1.status_code, 200)
                body = r1.json()
                self.assertTrue(body["capsule_mode_changed"])
                self.assertIn("capsule_rebuild", body)
                self.assertTrue(body["capsule_rebuild"]["ok"])
                self.assertEqual(body["capsule_rebuild"]["gdn_mode"], "all")
                self.assertEqual(body["capsule_rebuild"]["gdn_selected_layers"], 24)
                self.assertEqual(len(stub.sync_calls), 1)
                self.assertTrue(stub.sync_calls[0]["force_rebuild"])

                # Saving identical value "all" -> no redundant rebuild!
                r2 = client.post("/api/settings", json={"router_capsule_gdn_mode": "all"})
                self.assertEqual(r2.status_code, 200)
                self.assertFalse(r2.json()["capsule_mode_changed"])
                self.assertNotIn("capsule_rebuild", r2.json())
                self.assertEqual(len(stub.sync_calls), 1)

                # Explicit SSE streaming rebuild endpoint works for UI progress bar
                r3 = client.post(
                    "/api/router/capsules/rebuild/stream",
                    json={"gdn_mode": "top4", "force_rebuild": True},
                )
                self.assertEqual(r3.status_code, 200)
                sse_events = [
                    json.loads(line[6:])
                    for line in r3.text.splitlines()
                    if line.startswith("data: ")
                ]
                self.assertEqual(sse_events[0]["stage"], "start")
                self.assertEqual(sse_events[-1]["stage"], "done")
                self.assertEqual(sse_events[-1]["done"], 2)
                self.assertEqual(sse_events[-1]["gdn_selected_layers"], 4)


class CapsuleRegressionAndDeleteSafetyTests(unittest.TestCase):
    def test_hidden_2d_invariant_and_v301_invalidation(self) -> None:
        # Passing accidental 3D `(N, 1, D)` hidden prototypes must be normalized to strict 2D `(N, D)`
        # so quantized_matmul scores EVERY prototype rather than only prototype 0!
        h3 = mx.zeros((5, 1, 128), dtype=mx.float16)
        packed = pack_hidden_4bit(h3)
        self.assertEqual(len(packed[0].shape), 2)
        self.assertEqual(int(packed[0].shape[0]), 5)
        unpacked = unpack_hidden_f32(packed)
        self.assertEqual(tuple(unpacked.shape), (5, 128))

        # Stale v301 capsules on disk must be rejected by `load_router_capsule` so they regenerate cleanly
        cap = RoutingSynapseCapsule()
        cap.lobe_id = "v9lobe_stale"
        cap.gdn_mode = "off"
        cap.hidden_layers = [24]
        cap.proto_eids = np.array([-1, 0], dtype=np.int32)
        cap.proto_h_raw[24] = pack_hidden_4bit(mx.ones((2, 128), dtype=mx.float16))
        cap.ready = True
        cap.rebuild_runtime_hidden_cache()
        with tempfile.TemporaryDirectory() as td:
            save_router_capsule(Path(td), cap)
            self.assertIsNotNone(load_router_capsule(Path(td), "v9lobe_stale"))
            meta_p = Path(td) / ROUTER_CAPSULE_META_FILENAME
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertEqual(int(meta["magic"]), ROUTER_CAPSULE_MAGIC_VER)
            meta["magic"] = 301
            meta_p.write_text(json.dumps(meta), encoding="utf-8")
            self.assertIsNone(load_router_capsule(Path(td), "v9lobe_stale"))

    def test_11_routes_shared_header_background_eliminated_and_only_target_resonates(self) -> None:
        # Simulate 11 independent per-route capsules that ALL share the exact same large
        # GDN HEADER/FOOTER background and a constant flat hidden offset across all routes.
        d_model = 128
        d_head = 64
        capsules = []
        rest_h_vec = np.zeros((d_model,), dtype=np.float32)
        rest_h_vec[0] = 1.0
        rest_h = {24: mx.array(rest_h_vec), 28: mx.array(rest_h_vec)}
        q_rest_g = np.zeros((1, 2, 2, d_head), dtype=np.float32)
        q_rest_g[:, :, :, 0] = 1.0
        rest_g = {29: mx.array(q_rest_g), 30: mx.array(q_rest_g)}

        for r_i in range(11):
            cap = RoutingSynapseCapsule()
            cap.lobe_id = f"v9lobe_r{r_i:02d}"
            cap.gdn_mode = "top4"
            cap.hidden_layers = [24, 28]
            cap.key_layers = [19, 23]
            cap.gdn_layers = [29, 30]

            # Prototype 0 = seed (generic), Prototype 1 = real engram #0 with unique topic axis
            topic_ax = 4 + r_i
            h_mat = np.zeros((2, d_model), dtype=np.float32)
            h_mat[:, 0] = 0.25  # shared resting axis
            h_mat[:, 1] = 0.45  # shared template/header offset across ALL 11 routes!
            h_mat[1, topic_ax] = 1.0  # route-specific memory content at index 1 (engram #0)
            cap.proto_eids = np.array([CAPSULE_SEED_EID, 0], dtype=np.int32)
            for l in cap.hidden_layers:
                cap.proto_h_raw[l] = pack_hidden_4bit(mx.array(h_mat))

            k_mat = np.zeros((1, 2, 12, d_head), dtype=np.float32)
            k_mat[:, :, :, 0] = 0.2
            k_mat[:, :, 4:8, topic_ax % d_head] = 4.0
            k_eids = np.full((12,), 0, dtype=np.int32)
            k_eids[:2] = CAPSULE_SEED_EID
            cap.key_eids = k_eids
            for l in cap.key_layers:
                cap.key_q2[l] = pack_keys_2bit(mx.array(k_mat))

            # Every route's GDN state has a huge shared HEADER/FOOTER column on axis 1
            # plus its own route-unique associative column on `topic_ax`
            s_np = np.zeros((1, 4, d_head, d_head), dtype=np.float32)
            s_np[:, :, :, 0] = 0.40  # resting axis
            s_np[:, :, :, 1] = 2.50  # IDENTICAL shared HEADER/FOOTER across all 11 routes!
            s_np[:, :, :, topic_ax % d_head] = 3.20
            for l in cap.gdn_layers:
                cap.gdn_state_q[l] = PersistentGatedDeltaNet.quantize_state_8bit(mx.array(s_np))

            cap.ready = True
            cap.rebuild_runtime_hidden_cache(rest_unit_by_layer=rest_h)
            cap.apply_gdn_resting_baseline(rest_g)
            capsules.append((cap.lobe_id, f"路由_{r_i:02d}", cap))

        # 1) Query that ONLY hits shared HEADER/FOOTER axis 1 (no route-unique topic):
        #    MUST stay resting across ALL 11 routes (NO false `[强共振] 1.00/0.98/0.96`!)
        qh_bg = np.zeros((1, 3, d_model), dtype=np.float32)
        qh_bg[:, :, 1] = 1.0
        qk_bg = np.zeros((1, 4, 3, d_head), dtype=np.float32)
        qk_bg[:, :, :, 1] = 1.0
        qg_bg = np.zeros((1, 3, 2, d_head), dtype=np.float32)
        qg_bg[:, :, :, 1] = 1.0
        res_bg = score_router_capsules(
            capsules,
            q_hidden={24: mx.array(qh_bg), 28: mx.array(qh_bg)},
            q_unrot={19: mx.array(qk_bg), 23: mx.array(qk_bg)},
            q_gdn={29: mx.array(qg_bg), 30: mx.array(qg_bg)},
            rest_unit_by_layer=rest_h,
            gdn_mode="top4",
        )
        self.assertTrue(res_bg["resting"])
        self.assertTrue(all(r["level"] == "resting" for r in res_bg["rankings"]))

        # 2) Query targeting ONLY route #5 (topic_ax = 9) on top of shared background:
        #    ONLY route #5 fires strong resonance across A1 + A2 + B, other 10 stay resting!
        target_ax = 4 + 5
        qh_t = np.zeros((1, 3, d_model), dtype=np.float32)
        qh_t[:, :, 1] = 0.25
        qh_t[:, :, target_ax] = 1.0
        qk_t = np.zeros((1, 4, 3, d_head), dtype=np.float32)
        qk_t[:, :, :, target_ax % d_head] = 4.0
        qg_t = np.zeros((1, 3, 2, d_head), dtype=np.float32)
        qg_t[:, :, :, 1] = 0.50
        qg_t[:, :, :, target_ax % d_head] = 1.0
        res_t = score_router_capsules(
            capsules,
            q_hidden={24: mx.array(qh_t), 28: mx.array(qh_t)},
            q_unrot={19: mx.array(qk_t), 23: mx.array(qk_t)},
            q_gdn={29: mx.array(qg_t), 30: mx.array(qg_t)},
            rest_unit_by_layer=rest_h,
            gdn_mode="top4",
        )
        self.assertFalse(res_t["resting"])
        top = res_t["rankings"][0]
        self.assertEqual(top["lobe_id"], "v9lobe_r05")
        self.assertEqual(top["level"], "strong")
        self.assertGreater(top["key_gain"], 0.05)
        self.assertGreater(top["gdn_gain"], 0.1)
        self.assertIn(0, top["matched_engram_ids"])
        others_active = [r for r in res_t["rankings"][1:] if r["level"] != "resting"]
        self.assertEqual(others_active, [])

    def test_build_router_capsule_extracts_2d_hidden_and_k2_without_k2_eids(self) -> None:
        # Directly exercise `SubconsciousEngramEngine._build_router_capsule_for_lobe` with a
        # realistic `_extract_batch_neural_features` return dict (chk_h shaped (1, D), k2 present,
        # NO `k2_eids` key) to guarantee `key_slots > 0` and 2D hidden prototypes!
        eng = object.__new__(SubconsciousEngramEngine)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lid = "v9lobe_todo"
            lobe_dir = root / "lobes" / lid
            lobe_dir.mkdir(parents=True, exist_ok=True)
            info = V9LobeInfo(
                lobe_id=lid,
                name="ToDo 任务清单",
                created_at=time.time(),
                model_path="/fake/Qwen3.5-4B",
                model_id="Qwen3.5-4B",
                model_name="Qwen3.5-4B",
                lobe_type="global",
                description="任务待办清单",
            )
            eng.lobes = {lid: info}
            eng.current_model_path = "/fake/Qwen3.5-4B"
            eng.router_capsules = {}
            eng.fields = {}
            eng.neural_indices = {}
            eng._capsule_rest_h_unit = {}
            eng._capsule_rest_q_unrot = {}
            eng._capsule_rest_q_gdn = {}
            eng._lobe_dir = lambda x: root / "lobes" / x  # type: ignore[method-assign]
            eng._capsule_target_layers = lambda mode: ([24, 28], [19, 23], [])  # type: ignore[method-assign]
            eng._capsule_seed_text = lambda x: "分类：ToDo 任务清单"  # type: ignore[method-assign]
            eng._extract_hidden_protos_from_neural_index = lambda x, hl: None  # type: ignore[method-assign]
            eng._extract_keys_from_neural_index = lambda x, kl: None  # type: ignore[method-assign]
            eng._extract_gdn_states_from_synapses = lambda x, gl: ({}, {})  # type: ignore[method-assign]

            class _FakeTok:
                def encode(self, txt: str, add_special_tokens: bool = False) -> List[int]:
                    return [10, 11, 12, 13, 14]

            class _FakeBrain:
                tokenizer = _FakeTok()
                _header_ids = [1, 2]
                _footer_ids = [3]
                gdn_layer_indices: List[int] = []

            eng.brain = _FakeBrain()  # type: ignore[assignment]

            # Fake sqlite connection returning 2 real engrams
            class _FakeCursor:
                def fetchall(self):
                    return [
                        (0, 100.0, json.dumps([20, 21, 22, 23, 24, 25])),
                        (1, 200.0, json.dumps([30, 31, 32, 33])),
                    ]

            class _FakeConn:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def execute(self, *args):
                    return _FakeCursor()

            eng._connect_db = lambda x: _FakeConn()  # type: ignore[method-assign]
            eng._get_capsule_resting_probes = lambda hl, kl, gl: (  # type: ignore[method-assign]
                {l: mx.ones((128,), dtype=mx.float32) / np.sqrt(128.0) for l in hl},
                {},
                {},
            )

            def _fake_extract(batch_items, h_layers, k_layers, max_l):
                out = {}
                for eid_i, tids in batch_items:
                    L_b = len(tids)
                    out[int(eid_i)] = {
                        "chk_h": {l: mx.ones((1, 128), dtype=mx.float16) for l in h_layers},
                        "k2": {
                            l: pack_keys_2bit(mx.ones((1, 2, L_b, 64), dtype=mx.bfloat16))
                            for l in k_layers
                        },
                        # Deliberately NO "k2_eids" key — matches real `_extract_batch_neural_features`!
                    }
                return out

            eng._extract_batch_neural_features = _fake_extract  # type: ignore[method-assign]
            cap, _ = eng._build_router_capsule_for_lobe(lid, "off")
            self.assertIsNotNone(cap)
            assert cap is not None
            self.assertEqual(cap.proto_count, 3)  # seed (-1) + engrams 0, 1
            self.assertEqual(len(cap.proto_h_raw[24][0].shape), 2)
            self.assertEqual(int(cap.proto_h_raw[24][0].shape[0]), 3)
            # seed (5) + engram 0 (6) + engram 1 (4) = 15 real 2-bit key slots!
            self.assertEqual(cap.key_slots, 15)
            self.assertEqual(int(cap.key_q2[19][0].shape[2]), 15)

    def test_cleanup_command_never_hijacked_as_declarative_fact_or_add_memory(self) -> None:
        # Exact user Turn 1 & variants MUST NOT be treated as declarative facts!
        for cmd in (
            "帮我清理一下,旧的历史任务记忆,",
            "我是说帮我删除旧的历史任务记忆",
            "清理一下旧的历史任务记忆",
            "帮我检查一下任务清单里的旧记录",
            "请帮我清除过期的待办记忆",
        ):
            self.assertTrue(_is_non_store_memory_command(cmd), cmd)
            self.assertFalse(_looks_like_declarative_fact(cmd), cmd)

        # Real declarative facts must still be detected cleanly!
        self.assertTrue(_looks_like_declarative_fact("有人欠了我们家 9 万块钱"))
        self.assertTrue(_looks_like_declarative_fact("我昨天修复了缓存清理的 bug，内存下降了 30%"))

        # Even if Stage-1 LLM outputs action="query", store_memory=False on the cleanup command,
        # `_finalize_decision` MUST NOT hijack it into `add_memory`!
        hub = CoreRouterManager()
        catalog = [
            {
                "lobe_id": "v9lobe_49d696b5",
                "name": "ToDo 任务清单",
                "description": "个人待办任务清单",
                "index_mode": "kv_budget",
                "num_engrams": 1,
                "created_at": 1.0,
                "updated_at": 1.0,
            }
        ]
        dec = hub._finalize_decision(
            "帮我清理一下,旧的历史任务记忆,",
            catalog,
            {
                "reason": "查询 ToDo 任务清单确认历史任务",
                "action": "query",
                "target_lobe_ids": ["v9lobe_49d696b5"],
                "store_memory": False,
                "memory_content": "",
                "query_text": "帮我清理一下，旧的历史任务记忆",
            },
            forced_action=None,
            router_thinking="",
            raw_out="{}",
        )
        self.assertEqual(dec.action, "query")
        self.assertFalse(dec.store_memory)
        self.assertEqual(dec.memory_content, "")

    def test_ai_delete_planner_inspects_all_records_batch_deletes_cancels_and_keeps_explicit_id_fast(self) -> None:
        eng = _StubCapsuleEngine()
        hub = CoreRouterManager()
        lid = eng.create_lobe(
            name="ToDo 任务清单",
            lobe_id="v9lobe_todo",
            lobe_type="global",
            description="个人待办事项",
        )["lobe"]["lobe_id"]
        # Seed 3 timestamped memories: #0 & #1 old 2025 tasks, #2 brand-new 2026 task
        eng.implant_memory("- [ ] 2025 旧任务 A：调研旧版工具", lobe_id=lid)
        eng.implant_memory("- [ ] 2025 旧任务 B：迁移老脚本", lobe_id=lid)
        eng.implant_memory("- [ ] 2026 新任务 C：完成路由胶囊校准", lobe_id=lid)
        eng.engrams[lid][0]["created_at"] = 1735689600.0  # 2025-01-01
        eng.engrams[lid][1]["created_at"] = 1738368000.0  # 2025-02-01
        eng.engrams[lid][2]["created_at"] = time.time() - 60.0

        seen_delete_prompts: List[str] = []
        scripted_delete_plan: Dict[str, Any] = {}
        scripted_stage1: Dict[str, Any] = {}

        def _stream_chat(user_message: str, *, query_lobes=None, **kwargs):
            if user_message.startswith(DELETE_PLAN_MARK):
                seen_delete_prompts.append(user_message)
                yield {"delta": json.dumps(scripted_delete_plan, ensure_ascii=False)}
                yield {"done": True}
                return
            yield {"delta": json.dumps(scripted_stage1, ensure_ascii=False)}
            yield {"done": True}

        eng.stream_chat_v9 = _stream_chat  # type: ignore[method-assign]

        # 1) Ambiguous semantic cleanup -> AI Delete Planner cancels safely & deletes NOTHING
        scripted_stage1.clear()
        scripted_stage1.update(
            {
                "action": "delete_memory",
                "target_lobe_ids": [lid],
                "target_engram_id": 2,  # even a bad Stage-1 guess must NOT blindly delete #2!
                "target_memory_query": "旧的历史任务记忆",
            }
        )
        scripted_delete_plan.clear()
        scripted_delete_plan.update(
            {
                "confirm_delete": False,
                "reason": "请确认是否要删除 2025 年的两条旧任务",
                "delete_engram_ids": [],
                "cancel_reply": "当前共有 #0、#1、#2 三条任务，请确认要删除哪几条。",
            }
        )
        evs_cancel = list(hub.stream_routed_request(eng, "帮我清理一下,旧的历史任务记忆,"))
        done_cancel = [e for e in evs_cancel if e.get("done")][-1]
        self.assertFalse(done_cancel["router_result"]["ok"])
        self.assertTrue(done_cancel["router_result"]["cancelled_by_ai"])
        self.assertEqual(len(eng.engrams[lid]), 3)
        self.assertEqual(len(seen_delete_prompts), 1)
        # Stage-2 planner MUST see all 3 records & their timestamps
        self.assertIn("#0", seen_delete_prompts[0])
        self.assertIn("#1", seen_delete_prompts[0])
        self.assertIn("#2", seen_delete_prompts[0])
        self.assertIn("2025 旧任务 A", seen_delete_prompts[0])

        # 2) Confirmed batch cleanup -> AI Delete Planner deletes #0 and #1, preserves #2
        scripted_delete_plan.clear()
        scripted_delete_plan.update(
            {
                "confirm_delete": True,
                "reason": "#0 与 #1 为 2025 年旧历史任务，#2 为刚刚创建的新任务应保留",
                "delete_engram_ids": [0, 1],
                "cancel_reply": "",
            }
        )
        evs_batch = list(hub.stream_routed_request(eng, "我是说帮我删除旧的历史任务记忆"))
        done_batch = [e for e in evs_batch if e.get("done")][-1]
        rr_b = done_batch["router_result"]
        self.assertTrue(rr_b["ok"])
        self.assertEqual(rr_b["deleted_ids"], [0, 1])
        self.assertEqual(rr_b["deleted_count"], 2)
        self.assertEqual(rr_b["remaining_memories"], 1)
        self.assertEqual(list(eng.engrams[lid].keys()), [2])
        self.assertIn("批量清理 2 条记忆", done_batch["answer"])

        # 3) Explicit `#2` in user text -> skips Stage-2 delete planner & deletes directly
        before_plan_calls = len(seen_delete_prompts)
        scripted_stage1.clear()
        scripted_stage1.update(
            {
                "action": "delete_memory",
                "target_lobe_ids": [lid],
                "target_engram_id": 2,
            }
        )
        evs_direct = list(hub.stream_routed_request(eng, "删除 ToDo 任务清单记忆 #2"))
        done_direct = [e for e in evs_direct if e.get("done")][-1]
        self.assertTrue(done_direct["router_result"]["ok"])
        self.assertEqual(done_direct["router_result"]["deleted_id"], 2)
        self.assertEqual(done_direct["router_result"]["remaining_memories"], 0)
        self.assertEqual(len(seen_delete_prompts), before_plan_calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
