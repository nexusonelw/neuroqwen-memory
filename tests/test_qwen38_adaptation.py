"""
Unit tests for Qwen3.8-9B-mlx-4Bit full-stack adaptation and dynamic 3.5 <-> 3.8 hot-switching.

Runs without downloading or loading real model weights.
Run: .venv/bin/python -m unittest tests/test_qwen38_adaptation.py -v
"""

from __future__ import annotations

import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx

from neuroqwen import runtime_paths, server
from neuroqwen.engram_v9 import SubconsciousEngramEngine, V9LobeInfo, WorkingSynapsePool
from neuroqwen.model_downloader import CATALOG
from neuroqwen.model_registry import (
    LocalModelRegistry,
    classify_model_family,
    inspect_mlx_model_dir,
)


def _write_qwen38_9b_stub(model_dir: Path) -> Path:
    """Create a minimal on-disk directory matching Qwen3.8-9B-mlx-4Bit's exact config."""
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "eos_token_id": [248046, 248044],
        "model_type": "qwen3_5",
        "pad_token_id": 248044,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
        "tie_word_embeddings": False,
        "text_config": {
            "attn_output_gate": True,
            "eos_token_id": 248046,
            "full_attention_interval": 4,
            "head_dim": 256,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "layer_types": [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(32)
            ],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "max_position_embeddings": 262144,
            "model_type": "qwen3_5_text",
            "num_attention_heads": 16,
            "num_hidden_layers": 32,
            "num_key_value_heads": 4,
            "vocab_size": 248320,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "type": "default",
            },
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"\x00" * 32)
    return model_dir


def _write_qwen35_4b_stub(model_dir: Path) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 32,
            "hidden_size": 2560,
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "vocab_size": 248320,
        },
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"\x00" * 32)
    return model_dir


def _make_fake_qwen38_brain(model_path: str) -> types.SimpleNamespace:
    layers = []
    gdn_indices = []
    fa_indices = []
    for idx in range(32):
        is_fa = (idx + 1) % 4 == 0
        if is_fa:
            fa_indices.append(idx)
            layers.append(
                types.SimpleNamespace(
                    is_linear=False,
                    self_attn=types.SimpleNamespace(
                        layer_idx=idx,
                        head_dim=256,
                        clear_persistent=lambda: None,
                    ),
                )
            )
        else:
            gdn_indices.append(idx)
            layers.append(
                types.SimpleNamespace(
                    is_linear=True,
                    linear_attn=types.SimpleNamespace(
                        layer_idx=idx,
                        clear_persistent=lambda: None,
                    ),
                )
            )
    return types.SimpleNamespace(
        model_path=model_path,
        model_family="qwen3_5",
        gdn_layer_indices=gdn_indices,
        fa_layer_indices=fa_indices,
        shared_fa_layer_indices=[],
        text_model=types.SimpleNamespace(layers=layers),
        causal_lm=types.SimpleNamespace(model_type="qwen3_5_text"),
        total_synaptic_slots=0,
        _mounted_single_lobe=None,
        _mounted_combo_key="",
    )


class Qwen38RegistryAndBootTests(unittest.TestCase):
    def test_inspect_text_only_qwen38_9b_4bit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = _write_qwen38_9b_stub(Path(tmp) / "Qwen3.8-9B-mlx-4Bit")
            reg = inspect_mlx_model_dir(str(mdir), source="discovered")
            self.assertEqual(reg.model_id, "Qwen3.8-9B-mlx-4Bit")
            self.assertEqual(reg.family, "qwen3_5")
            self.assertEqual(reg.model_type, "qwen3_5")
            self.assertEqual(reg.text_model_type, "qwen3_5_text")
            self.assertEqual(reg.num_layers, 32)
            self.assertEqual(reg.hidden_size, 4096)
            self.assertFalse(reg.is_moe)
            self.assertIn("Qwen3.5/3.8", reg.arch_label)

    def test_classify_model_family_accepts_qwen38_types(self) -> None:
        for mt in ("qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe"):
            fam, label = classify_model_family(mt, f"{mt}_text", "moe" in mt)
            self.assertEqual(fam, "qwen3_5")
            self.assertIn("Qwen3.5/3.8", label)

    def test_active_model_persists_across_boot_resolution_for_35_and_38(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_root = root / "models"
            m35 = _write_qwen35_4b_stub(models_root / "Qwen3.5-4B-MLX-8bit")
            m38 = _write_qwen38_9b_stub(models_root / "Qwen3.8-9B-mlx-4Bit")
            state_dir = root / "brain_state_v9"

            with mock.patch.object(runtime_paths, "model_dirs", return_value=[models_root]):
                reg = LocalModelRegistry(state_dir=state_dir)
                ids = [m.model_id for m in reg.list_models()]
                self.assertIn("Qwen3.8-9B-mlx-4Bit", ids)
                self.assertIn("Qwen3.5-4B-MLX-8bit", ids)
                # Qwen3.8-9B sorts at the very top of PRIORITY_PREFIXES.
                self.assertLess(ids.index("Qwen3.8-9B-mlx-4Bit"), ids.index("Qwen3.5-4B-MLX-8bit"))

                reg.set_active_model("Qwen3.8-9B-mlx-4Bit")
                self.assertEqual(
                    server.resolve_boot_model(state_dir),
                    os.path.abspath(str(m38)),
                )

                reg.set_active_model("Qwen3.5-4B-MLX-8bit")
                self.assertEqual(
                    server.resolve_boot_model(state_dir),
                    os.path.abspath(str(m35)),
                )

    def test_catalog_contains_qwen38_9b_and_qwen35_4b_8bit(self) -> None:
        cids = {e.catalog_id for e in CATALOG}
        self.assertIn("qwen38-9b-mlx-4bit", cids)
        self.assertIn("qwen35-4b-mlx-8bit", cids)


class Qwen38TopologyAndHotSwitchTests(unittest.TestCase):
    def _make_engine(self, root: Path, brain: types.SimpleNamespace) -> SubconsciousEngramEngine:
        eng = object.__new__(SubconsciousEngramEngine)
        eng.brain = brain
        eng.root_dir = root
        eng.lobes_dir = root / "lobes"
        eng.lobes_dir.mkdir(parents=True, exist_ok=True)
        eng.manifest_path = root / "lobes_manifest.json"
        eng.lobes = {}
        eng.active_query_lobes = []
        eng.default_write_lobe = ""
        eng.global_intuition_mode = "hybrid"
        eng.default_thinking_level = "medium"
        eng.thinking_budget_override = None
        eng.default_max_tokens = 4096
        eng.short_term_residency = False
        eng.memory_verification_enabled = False
        eng.session_kv_quant_bits = 4
        eng.working_pool_lower_kv_bits = 4
        eng.mflash_offload_min_slots = 65536
        eng.last_live_mount = {}
        eng.cancel_ingest_requested = False
        eng.fields = {}
        eng.neural_indices = {}
        eng.router_capsules = {}
        eng.router_capsule_gdn_mode = "top4"
        eng._capsule_rest_h_unit = {}
        eng._capsule_rest_q_unrot = {}
        eng._capsule_rest_q_gdn = {}
        eng.doc_timestamps = {}
        eng.lobe_last_access = {}
        eng.topology_cache = {}
        eng.working_pool = WorkingSynapsePool()
        eng._compiled_pool_cache = {}
        eng._mounted_on_brain = False
        eng._hidden_rest_unit = {}
        eng._k2_rest_queries = {}
        eng._model_key_means = {}
        eng._last_q_cap_layers = None
        eng._last_h_cap_layers = None
        eng.current_model_path = os.path.abspath(brain.model_path)
        eng.current_model_id = os.path.basename(eng.current_model_path)
        eng.current_model_name = eng.current_model_id
        return eng

    def test_qwen38_9b_multilayer_topology_matches_qwen35_native(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            brain = _make_fake_qwen38_brain(str(Path(tmp) / "Qwen3.8-9B-mlx-4Bit"))
            eng = self._make_engine(Path(tmp), brain)
            self.assertTrue(eng._has_gdn_layers)
            self.assertEqual(eng._peripheral_fa_layers(), [3, 7, 11, 15, 19, 23, 27, 31])
            self.assertEqual(eng._semantic_gaze_layers(), [19, 23, 27, 31])
            self.assertEqual(eng._gaze_kv_owner_layers(), [19, 23, 27, 31])
            self.assertEqual(eng._kv_funnel_layer(), 3)
            self.assertTrue(eng._kv_stream_funnel_supported())
            self.assertEqual(eng._hidden_tap_layers(), [24, 28])
            self.assertEqual(eng._neural_key_layers("key_2bit"), [7, 11, 15, 19])
            self.assertEqual(
                eng._neural_key_layers("hybrid_h_k2", eng._hidden_tap_layers()),
                [15, 19, 23, 27],
            )
            # Lower FA layers get KVBits Stage-1 4-bit compression; upper gaze layers stay bf16.
            for lower in (3, 7, 11, 15):
                self.assertEqual(eng._working_pool_layer_bits(lower, 1024), 4)
            for upper in (19, 23, 27, 31):
                self.assertEqual(eng._working_pool_layer_bits(upper, 1024), 0)

    def test_hotswitch_clears_key_means_and_skips_internal_router_lobe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p35 = str((root / "Qwen3.5-4B-MLX-8bit").resolve())
            p38 = str((root / "Qwen3.8-9B-mlx-4Bit").resolve())
            b35 = _make_fake_qwen38_brain(p35)
            b38 = _make_fake_qwen38_brain(p38)
            eng = self._make_engine(root, b35)

            eng.lobes["lobe_35"] = V9LobeInfo(
                lobe_id="lobe_35",
                name="3.5用户记忆",
                created_at=1.0,
                model_id="Qwen3.5-4B-MLX-8bit",
                model_path=p35,
                model_name="Qwen3.5-4B-MLX-8bit",
                lobe_type="global",
            )
            eng.lobes["__core_router__q38"] = V9LobeInfo(
                lobe_id="__core_router__q38",
                name="核心路由记忆",
                created_at=2.0,
                model_id="Qwen3.8-9B-mlx-4Bit",
                model_path=p38,
                model_name="Qwen3.8-9B-mlx-4Bit",
                lobe_type="router",
            )
            eng.active_query_lobes = ["lobe_35"]
            eng.default_write_lobe = "lobe_35"
            eng._model_key_means[(p35, (3, 7))] = {3: mx.zeros((1, 4, 1, 256), dtype=mx.float32)}

            eng.detach_brain_for_unload()
            self.assertEqual(eng._model_key_means, {})

            eng._model_key_means[(p35, (3, 7))] = {3: mx.zeros((1, 4, 1, 256), dtype=mx.float32)}
            with mock.patch.object(eng, "_ensure_lobe_index_loaded"), mock.patch.object(
                eng, "_mount_pool_to_brain_layers"
            ):
                eng.rebind_brain(b38, model_id="Qwen3.8-9B-mlx-4Bit", model_name="Qwen3.8-9B-mlx-4Bit")
                self.assertEqual(eng._model_key_means, {})
                # Must NOT select internal router lobe as active chat/write lobe.
                self.assertEqual(eng.active_query_lobes, [])
                self.assertEqual(eng.default_write_lobe, "")

                # Switching back to 3.5 restores the 3.5 user lobe.
                eng.rebind_brain(b35, model_id="Qwen3.5-4B-MLX-8bit", model_name="Qwen3.5-4B-MLX-8bit")
                self.assertEqual(eng.active_query_lobes, ["lobe_35"])
                self.assertEqual(eng.default_write_lobe, "lobe_35")


if __name__ == "__main__":
    unittest.main(verbosity=2)
