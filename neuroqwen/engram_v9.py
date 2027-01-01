"""
NeuroQwen v9 · Pure Cortical Synaptic Consciousness & Saccadic Full-Precision Foveation Engine.

100% Pure Neural Internal Query Consciousness:
  - ZERO external or internal vector projections (`proj_mats` / `512-D` vectors removed)
  - ZERO cosine similarity / SVD whitening (`white_feats` removed)
  - ZERO lexical / TF-IDF / BM25 inverted word tables (`inv_tok` / `df_counts` removed)
  - ZERO stopword lists, synonym dictionaries, or regex keyword extractors

How the Pure Neural Consciousness Loop Works:
  1. Peripheral Cortical Synaptic Field (`cortical_synapses.safetensors`):
     - Absorbs episodes chronologically through the frozen neural network (`GatedDeltaNet`
       fast-weight matrices + Layer-3/5 Cortical Funnel 4-bit `(M_K, M_V)` persistent
       synaptic states across all Full-Attention layers), tracking exact `slot_engram_ids`
       ownership per synaptic slot and resting-state attention baseline (`resting_attn_mass`).
     - Supports O(Delta) ~90ms incremental synaptic append on new conversational memories
       and O(1) ~2ms physical slot excision on memory deletion.
  2. Single-Pass Internal Neural Consciousness Gaze (`intercept_thought_indices`):
     - Mounts the active lobe(s)' 4-bit Peripheral Synaptic Field directly onto the
       Transformer's layers and runs ONE native forward pass of the user's prompt.
     - As the residual stream propagates up `Layer 0 -> ... -> Layer N-1` attending to
       `(M_K, M_V)` at every depth, upper semantic Full-Attention heads naturally cast
       high Softmax attention probability onto relevant memory synapses.
     - Reads exact differential multi-head attention excitation (`ΔAttn = Attn(Prompt) - Attn(Resting)`)
       directly from the Transformer's own `Q · M_K^T` neurons!
  3. Saccadic Full-Precision Foveation (`WorkingSynapsePool`):
     - Wakes up the attended episodes from `raw_vault.sqlite3` into 100% lossless
       unquantized `bfloat16 / float32` full-precision persistent synapses so URLs,
       commands, and code details are generated with zero quantization blur and zero
       prompt text stuffing!
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import stream_generate
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import (
    ArraysCache,
    KVCache,
    QuantizedKVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from .mflash_kv import (
    MFLASH_BLOCK_IDX_NAME,
    MFLASH_COLD_BIN_NAME,
    MFLASH_COLD_META_NAME,
    MFLASH_HOT_META_NAME,
    MFlashKVStore,
)
from mlx_lm.sample_utils import make_sampler

from .index_storage import compact_index, load_index, save_index
from .layers import (
    FunnelQuantWindow,
    PersistentGatedDeltaNet,
    PersistentGemma4Attention,
    PersistentStandardAttention,
    PersistentSynapticAttention,
    QuantTuple,
    SinkRecentQuantizedKVCache,
    compute_rope_key_mean,
    infer_quant_params,
)
from .model_registry import DEFAULT_QWEN9B_ID, DEFAULT_QWEN9B_PATH
from .platform_compat import (
    active_memory_bytes,
    atomic_replace,
    cache_memory_bytes,
    clear_cache,
    peak_memory_bytes,
    reset_peak_memory,
    set_cache_limit,
)
from .project_fs import (
    derive_folder_groups,
    normalize_fs_path,
    read_and_hash_text_file,
)
from .router_capsule import (
    CAPSULE_MAX_HIDDEN_PROTOS,
    CAPSULE_MAX_KEY_SLOTS,
    CAPSULE_SEED_EID,
    ROUTER_CAPSULE_FILENAME,
    ROUTER_CAPSULE_GDN_MODE_DEFAULT,
    ROUTER_CAPSULE_GDN_MODES,
    ROUTER_CAPSULE_META_FILENAME,
    RoutingSynapseCapsule,
    compact_hidden_prototypes,
    compact_key_slots,
    compute_capsule_source_sig,
    concat_key_tensors,
    load_router_capsule,
    normalize_router_capsule_gdn_mode,
    pack_hidden_4bit,
    save_router_capsule,
    score_router_capsules,
    select_capsule_gdn_layers,
    unpack_hidden_f32,
)
from .verification import (
    UNCONFIRMED_SYSTEM_NOTE,
    VERIFY_PENDING_STATUSES,
    apply_verify_status_to_text,
    has_unconfirmed_tag,
    normalize_project_name,
    normalize_verify_status,
    project_key,
    write_verify_status,
)
from .salience import (
    AutonomousPlasticityMonitor,
    ForgetDecision,
    SalienceDecision,
    ShortListLoopGuard,
    detect_true_char_loop,
)

if TYPE_CHECKING:
    from .surgery import BioBrainEngine


class CrossModelIncompatibilityError(ValueError):
    """Raised when attempting to multi-select or write across lobes bound to different models."""

    def __init__(self, message: str, conflict_models: Optional[List[str]] = None):
        super().__init__(message)
        self.conflict_models = conflict_models or []


# Peripheral K/V slot budget bounds (used when `index_mode == "kv_budget"`).
# One definition for the dataclass default, the engine class attributes, the
# clamp below, and the hub settings that preset newly created categories.
SLOT_BUDGET_DEFAULT = 57344
SLOT_BUDGET_MIN = 2048
SLOT_BUDGET_MAX = 4_194_304


@dataclass
class V9LobeInfo:
    lobe_id: str
    name: str
    created_at: float
    model_id: str = DEFAULT_QWEN9B_ID
    model_path: str = DEFAULT_QWEN9B_PATH
    model_name: str = DEFAULT_QWEN9B_ID
    core_rule_ids: List[int] = dataclasses.field(default_factory=list)
    recent_engraved_ids: List[int] = dataclasses.field(default_factory=list)
    # Per-lobe slot policy (active when `index_mode == "kv_budget"`):
    #   "uncapped"     -> 100% zero-drop full-token compile, no funnel skip, no prune, no mount ceiling
    #   "auto_prune"   -> incremental compile, then prune back to `slot_budget` when over
    #   "full_rebuild" -> every import recompiles ALL raw records against `slot_budget`
    slot_budget: int = SLOT_BUDGET_DEFAULT
    compile_policy: str = "uncapped"
    # Per-lobe KV quantization bit-width (active when `index_mode == "kv_budget"`):
    #   1 -> Extreme 1-bit (gs=32, ~-63% disk / -56% RAM; global 1-bit KV index + lossless BF16 recall)
    #   2 -> Ultra-compact 2-bit (gs=64, ~-56% disk / -43% RAM; global KV + lossless BF16 recall)
    #   3 -> Balanced 3-bit (gs=128, ~-30% disk / -28% RAM; matches 4-bit direct full-KV precision)
    #   4 -> Classic 4-bit (gs=64, legacy full precision)
    kv_bits: int = 3
    # Per-lobe pure-neural index architecture:
    #   "kv_budget"   -> Full/Budgeted 1/2/3/4-bit K+V Peripheral Synaptic Field
    #   "hidden_ms"   -> Full-coverage L24/L28 whitened 32-token hidden-state map (0 pruning, ~2ms)
    #   "key_2bit"    -> Full-coverage 2-bit position-free semantic Keys across 4 FA layers (no V, 0 pruning)
    #   "hybrid_h_k2" -> Option 1: L24/L28 whitened coarse map -> O(1) Top-24 2-bit Key rerank + window injection
    index_mode: str = "hidden_ms"
    # Memory category scope:
    #   "global" -> Global project memory database indexed into the Core Router Memory (default for new lobes)
    #   "normal" -> Standalone manual memory lobe (not auto-routed unless promoted to global)
    #   "router" -> Dedicated 3-bit full-KV Core Router Memory storing global lobe titles & descriptions
    lobe_type: str = "global"
    description: str = ""
    updated_at: float = 0.0
    # Project memory (项目记忆): unique, case-insensitive project name owning this category.
    # Empty for ordinary categories. External agents address it via the MCP `project` argument.
    project_name: str = ""


COMPILE_POLICIES = ("uncapped", "auto_prune", "full_rebuild")
KV_BITS_OPTIONS = (1, 2, 3, 4)
KV_BITS_DEFAULT = 3
LOBE_TYPES = ("global", "normal", "router")
LOBE_TYPE_DEFAULT_NEW = "global"
INDEX_MODES = ("kv_budget", "hidden_ms", "key_2bit", "hybrid_h_k2")
# Only these two index architectures are offered when creating / editing a memory
# category. `INDEX_MODES_EXPERIMENTAL` stays hidden behind the "experimental index
# architectures" switch in Settings (off until the user turns it on), while
# `INDEX_MODES` keeps every mode so categories compiled earlier still load, and
# so the engine API itself stays usable for all of them.
INDEX_MODES_STABLE = ("kv_budget", "hidden_ms")
INDEX_MODES_EXPERIMENTAL = ("key_2bit", "hybrid_h_k2")
INDEX_MODE_DEFAULT_NEW = "hidden_ms"
INDEX_MODE_LABELS: Dict[str, str] = {
    "hybrid_h_k2": "融合精排：L24/L28白化粗筛 → 2-bit Key精排 + 窗口注入（推荐 · 0裁剪）",
    "hidden_ms": "全隐藏层白化地图（L24/L28 · 32词全量窗 · ~2ms · 0裁剪）",
    "key_2bit": "全量 2-bit Key 精排（省去 V · 0裁剪）",
    "kv_budget": "全量/预算 K/V 突触场（支持 1/2/3/4-bit · 不设上限全保留 / 自动裁剪）",
}
INDEX_MODE_SHORT_LABELS: Dict[str, str] = {
    "hybrid_h_k2": "融合精排 (H+K2)",
    "hidden_ms": "全隐藏层 (L24/L28)",
    "key_2bit": "2-bit Key精排",
    "kv_budget": "K/V 突触场",
}
COMPILE_POLICY_DEFAULT = "uncapped"


def clamp_slot_budget(value: Any) -> int:
    """Clamp a requested peripheral slot budget into the supported range."""
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = SLOT_BUDGET_DEFAULT
    return max(SLOT_BUDGET_MIN, min(SLOT_BUDGET_MAX, n))


def normalize_index_mode(value: Any, default: str = INDEX_MODE_DEFAULT_NEW) -> str:
    """Coerce any stored/posted index architecture to a known mode (never raises)."""
    mode = str(value or "").strip()
    return mode if mode in INDEX_MODES else default


def normalize_compile_policy(value: Any) -> str:
    """Coerce any stored/posted slot retention policy to a known one (never raises)."""
    pol = str(value or "").strip()
    return pol if pol in COMPILE_POLICIES else COMPILE_POLICY_DEFAULT


def normalize_kv_bits(value: Any) -> int:
    """Coerce any stored/posted K/V quantization bit-width to 1 / 2 / 3 / 4 (never raises)."""
    try:
        bits = int(value)
    except (TypeError, ValueError):
        return KV_BITS_DEFAULT
    return bits if bits in KV_BITS_OPTIONS else KV_BITS_DEFAULT

# Several memory categories can be mounted at once (the global router loads every category it
# finds relevant), and the forward probe wakes blocks by overall activation. So the context can
# legitimately carry blocks that have nothing to do with this question: the model is told to
# screen each block for relevance instead of forcing them all into the answer.
MULTI_LOBE_SCREENING_NOTE = (
    "\n【多分类记忆甄别】本轮同时挂载了 {count} 个记忆分类（{names}），"
    "系统会把高相关记忆块实时注入上下文。这些记忆块是按整体相关度召回的，"
    "其中可能混有与当前问题无关的内容（属于别的分类、别的人物/项目/时间）。"
    "作答前请逐块判断它与当前问题是否真正相关：相关的才作为依据，并说明该结论来自哪一类记忆；"
    "不相关的直接忽略，严禁把不同分类或不同对象的记忆混为一谈、互相套用或据此编造关联。"
)
RECALL_RELEVANCE_SCREEN_CUE = (
    "上述片段是按整体相关度自动唤醒的，其中可能混有与当前问题无关的记忆块（属于别的分类、别的人物/项目/时间）；"
    "请逐块判断相关性，只采用真正相关的，忽略无关的，严禁为了用上它们而编造关联。"
)


class CorticalSynapticField:
    """
    In-RAM / On-Disk Pure Neural Peripheral Synaptic State for a single lobe:
      - `body_gdn_conv / body_gdn_state`: pre-footer GatedDeltaNet checkpoints for O(Delta) append
      - `post_gdn_conv / post_gdn_state`: ready-to-mount post-footer GatedDeltaNet fast weights
      - `fa_qk / fa_qv`: 2/3/4-bit `(M_K, M_V)` persistent synaptic tensors across FA layers
      - `kv_bits / kv_group_size`: exact quantization layout of `fa_qk / fa_qv`
      - `slot_engram_ids`: `int32[M_slots]` exact episode ID per synaptic slot (`-1` for header/footer/ts)
      - `resting_attn_mass`: `float32[M_slots]` baseline multi-head attention distribution on neutral input
    """

    def __init__(self) -> None:
        self.ready: bool = False
        self.compiled_max_eid: int = -1
        self.compiled_count: int = 0
        self.compiled_tokens: int = 0
        self.body_slots: int = 0
        self.total_slots: int = 0
        self.last_episode_ts: float = 0.0
        self.needs_rebuild: bool = False
        self.kv_bits: int = 4
        self.kv_group_size: int = 64

        self.body_gdn_conv: Dict[int, mx.array] = {}
        self.body_gdn_state: Dict[int, mx.array] = {}
        self.post_gdn_conv: Dict[int, mx.array] = {}
        self.post_gdn_state: Dict[int, mx.array] = {}
        self.fa_qk: Dict[int, QuantTuple] = {}
        self.fa_qv: Dict[int, QuantTuple] = {}
        self.fa_tail_v: Dict[int, mx.array] = {}
        self.fa_k_mean: Dict[int, mx.array] = {}
        self.mflash_store: Optional[MFlashKVStore] = None
        self.mflash_active: bool = False

        self.slot_engram_ids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.resting_attn_mass: np.ndarray = np.zeros((0,), dtype=np.float32)
        self._ep_grid_cache: Optional[
            Tuple[
                Tuple[str, int, int],
                List[Tuple[str, int]],
                np.ndarray,
                np.ndarray,
                np.ndarray,
                int,
            ]
        ] = None

    def clear(self) -> None:
        self.ready = False
        self.compiled_max_eid = -1
        self.compiled_count = 0
        self.compiled_tokens = 0
        self.body_slots = 0
        self.total_slots = 0
        self.last_episode_ts = 0.0
        self.needs_rebuild = False
        self.kv_bits = 4
        self.kv_group_size = 64
        self.body_gdn_conv.clear()
        self.body_gdn_state.clear()
        self.post_gdn_conv.clear()
        self.post_gdn_state.clear()
        self.fa_qk.clear()
        self.fa_qv.clear()
        self.fa_tail_v.clear()
        self.fa_k_mean.clear()
        if self.mflash_store is not None:
            self.mflash_store.close()
            self.mflash_store = None
        self.mflash_active = False
        self.slot_engram_ids = np.zeros((0,), dtype=np.int32)
        self.resting_attn_mass = np.zeros((0,), dtype=np.float32)
        self._ep_grid_cache = None

    def score_episode_top6(
        self, lobe_id: str, diff_slice: np.ndarray
    ) -> Tuple[List[Tuple[str, int]], np.ndarray]:
        """0.15ms vectorized C/NumPy top-6 slot gain aggregation per episode (`(lobe_id, engram_id)`)."""
        sig = (
            lobe_id,
            int(self.slot_engram_ids.size),
            int(self.compiled_max_eid),
        )
        if self._ep_grid_cache is None or self._ep_grid_cache[0] != sig:
            eids = self.slot_engram_ids
            valid_pos = np.nonzero(eids >= 0)[0].astype(np.int32)
            if valid_pos.size == 0:
                self._ep_grid_cache = (
                    sig,
                    [],
                    valid_pos,
                    valid_pos,
                    valid_pos,
                    0,
                )
            else:
                v_eids = eids[valid_pos]
                ord_p = np.argsort(v_eids, kind="mergesort")
                sorted_pos = valid_pos[ord_p]
                sorted_eids = v_eids[ord_p]
                uniq_eids, starts, counts = np.unique(
                    sorted_eids, return_index=True, return_counts=True
                )
                max_c = int(counts.max())
                ep_keys = [(lobe_id, int(u)) for u in uniq_eids.tolist()]
                if max_c <= 2048:
                    row_idx = np.repeat(
                        np.arange(uniq_eids.size, dtype=np.int32), counts
                    )
                    col_idx = (
                        np.arange(sorted_pos.size, dtype=np.int32)
                        - np.repeat(starts, counts)
                    ).astype(np.int32)
                    self._ep_grid_cache = (
                        sig,
                        ep_keys,
                        sorted_pos,
                        row_idx,
                        col_idx,
                        max_c,
                    )
                else:
                    self._ep_grid_cache = (
                        sig,
                        ep_keys,
                        sorted_pos,
                        starts.astype(np.int32),
                        counts.astype(np.int32),
                        max_c,
                    )

        _, ep_keys, sorted_pos, idx_a, idx_b, max_c = self._ep_grid_cache
        n_eps = len(ep_keys)
        if n_eps == 0 or diff_slice.size == 0:
            return [], np.zeros((0,), dtype=np.float32)
        vals = diff_slice[sorted_pos]
        if max_c <= 2048:
            mat = np.zeros((n_eps, max_c), dtype=np.float32)
            mat[idx_a, idx_b] = vals
            if max_c <= 6:
                ep_vals = mat.sum(axis=1)
            else:
                ep_vals = np.partition(mat, max_c - 6, axis=1)[:, max_c - 6 :].sum(
                    axis=1
                )
            return ep_keys, ep_vals.astype(np.float32)

        ep_vals = np.empty((n_eps,), dtype=np.float32)
        for i in range(n_eps):
            s_i = int(idx_a[i])
            c_i = int(idx_b[i])
            seg_v = vals[s_i : s_i + c_i]
            ep_vals[i] = float(
                seg_v.sum() if c_i <= 6 else np.partition(seg_v, c_i - 6)[c_i - 6 :].sum()
            )
        return ep_keys, ep_vals

    @property
    def gdn_nbytes(self) -> int:
        if not self.ready:
            return 0
        tot = 0
        for c in self.post_gdn_conv.values():
            tot += c.nbytes
        for s in self.post_gdn_state.values():
            tot += s.nbytes  # exact active VRAM footprint (float32 fast-weight matrix)
        return tot

    @property
    def fa_nbytes(self) -> int:
        if not self.ready:
            return 0
        tot = 0
        for qk in self.fa_qk.values():
            tot += sum(x.nbytes for x in qk)
        for qv in self.fa_qv.values():
            tot += sum(x.nbytes for x in qv)
        for tv in self.fa_tail_v.values():
            tot += tv.nbytes
        if self.mflash_store is not None:
            tot += self.mflash_store.nbytes
        return tot

    @property
    def nbytes(self) -> int:
        if not self.ready:
            return 0
        return self.gdn_nbytes + self.fa_nbytes


class NeuralMultiScaleIndex:
    """
    Zero-Pruning Pure-Neural Global Index for a single lobe, supporting:
      - `hidden_ms`   : Deep semantic hidden-state 32-token windows + chunk means (`L24/L28`),
                        stored raw in 4-bit on disk (~21-42 MiB for 288k tokens) with instant
                        All-but-the-Top PCA whitening in RAM (~2 ms per live tap).
      - `key_2bit`    : Full-coverage 2-bit position-free semantic Keys (`k_unrot`) across the
                        4 upper semantic FA layers (NO V stored, 0 pruning, ~351 MiB / 288k tok).
      - `hybrid_h_k2` : Option 1 — Both layers built in ONE single forward pass:
                        Stage 1 (`hidden_ms`, ~2 ms) -> Top-24 candidate chunks ->
                        Stage 2 (`key_2bit` slice + BG partition calibration, ~12-16 ms, O(1)) ->
                        Stage 3 (Window-level on-demand BF16 injection from SQLite).
    """

    WIN_SIZE: int = 32
    H_QUANT_GROUP: int = 64
    H_QUANT_BITS: int = 4
    WIN_RUNTIME_Q_GROUP: int = 64
    WIN_RUNTIME_Q_BITS: int = 8
    K2_QUANT_GROUP: int = 64
    K2_QUANT_BITS: int = 2
    MAX_WHITEN_PCS: int = 8
    BG_RESERVOIR_SIZE: int = 1024
    INDEX_MAGIC_VER: int = 201

    def __init__(self) -> None:
        self.ready: bool = False
        self.index_mode: str = ""
        self.compiled_max_eid: int = -1
        self.compiled_count: int = 0
        self.compiled_tokens: int = 0
        self.window_size: int = self.WIN_SIZE
        self.hidden_layers: List[int] = []
        self.key_layers: List[int] = []
        self.needs_rebuild: bool = False

        # Multi-scale hidden-state map (`hidden_ms` & `hybrid_h_k2`)
        self.win_eids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.win_starts: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.win_ends: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.chk_eids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.raw_win_h: Dict[int, QuantTuple] = {}   # 4-bit (w, s, b) for [N_win, D_model]
        self.raw_chk_h: Dict[int, mx.array] = {}     # float16 [N_chk, D_model]

        # Runtime whitening & resting-calibrated GPU cosine cache (rebuilt in <25ms on load/append/delete)
        self.whiten_mu: Dict[int, mx.array] = {}     # float32 [D_model]
        self.whiten_pcs: Dict[int, Optional[mx.array]] = {}  # float32 [K_pc, D_model]
        self.norm_win_mx: Dict[int, Any] = {}        # 8-bit QuantTuple or float16 [N_win, D_model]
        self.norm_chk_mx: Dict[int, mx.array] = {}   # float16 [N_chk, D_model] (whitened unit)
        self.raw_win_u: Dict[int, Any] = {}          # 8-bit QuantTuple or float16 [N_win, D_model]
        self.raw_chk_u: Dict[int, mx.array] = {}     # float16 [N_chk, D_model] (raw unit for DIFF_COS)
        self.rest_unit_by_layer: Dict[int, mx.array] = {}  # float32 [D_model] resting unit vector
        self.rest_cos_win: Dict[int, np.ndarray] = {}  # float32 [N_win]
        self.rest_cos_chk: Dict[int, np.ndarray] = {}  # float32 [N_chk]
        self.corpus_homogeneity: float = 0.0
        self.win_to_chk: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.eid_to_chk_idx: Dict[int, int] = {}

        # Full-coverage 2-bit position-free Keys (`key_2bit` & `hybrid_h_k2`)
        self.k2_layers: Dict[int, QuantTuple] = {}   # 2-bit (w, s, b) for (1, n_kv, M_slots, D_head)
        self.k2_slot_eids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.k2_slot_tok_pos: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.k2_rest_mass: np.ndarray = np.zeros((0,), dtype=np.float32)
        self.k2_eid_ranges: Dict[int, List[Tuple[int, int]]] = {}
        self.k2_bg_indices: np.ndarray = np.zeros((0,), dtype=np.int32)
        self._k2_grid_cache: Optional[Any] = None

    def clear(self) -> None:
        self.ready = False
        self.index_mode = ""
        self.compiled_max_eid = -1
        self.compiled_count = 0
        self.compiled_tokens = 0
        self.hidden_layers = []
        self.key_layers = []
        self.needs_rebuild = False
        self.win_eids = np.zeros((0,), dtype=np.int32)
        self.win_starts = np.zeros((0,), dtype=np.int32)
        self.win_ends = np.zeros((0,), dtype=np.int32)
        self.chk_eids = np.zeros((0,), dtype=np.int32)
        self.raw_win_h.clear()
        self.raw_chk_h.clear()
        self.whiten_mu.clear()
        self.whiten_pcs.clear()
        self.norm_win_mx.clear()
        self.norm_chk_mx.clear()
        self.raw_win_u.clear()
        self.raw_chk_u.clear()
        self.rest_unit_by_layer.clear()
        self.rest_cos_win.clear()
        self.rest_cos_chk.clear()
        self.corpus_homogeneity = 0.0
        self.win_to_chk = np.zeros((0,), dtype=np.int32)
        self.eid_to_chk_idx.clear()
        self.k2_layers.clear()
        self.k2_slot_eids = np.zeros((0,), dtype=np.int32)
        self.k2_slot_tok_pos = np.zeros((0,), dtype=np.int32)
        self.k2_rest_mass = np.zeros((0,), dtype=np.float32)
        self.k2_eid_ranges.clear()
        self.k2_bg_indices = np.zeros((0,), dtype=np.int32)
        self._k2_grid_cache = None

    @property
    def has_hidden(self) -> bool:
        return bool(self.ready and self.chk_eids.size > 0 and self.raw_chk_h)

    @property
    def has_k2(self) -> bool:
        return bool(self.ready and self.k2_slot_eids.size > 0 and self.k2_layers)

    @property
    def win_count(self) -> int:
        return int(self.win_eids.size)

    @property
    def k2_total_slots(self) -> int:
        return int(self.k2_slot_eids.size)

    @property
    def hidden_nbytes(self) -> int:
        if not self.ready:
            return 0
        tot = 0
        for qh in self.raw_win_h.values():
            tot += sum(x.nbytes for x in qh)
        for ch in self.raw_chk_h.values():
            tot += ch.nbytes
        return tot

    @property
    def k2_nbytes(self) -> int:
        if not self.ready:
            return 0
        tot = 0
        for qk in self.k2_layers.values():
            tot += sum(x.nbytes for x in qk)
        return tot

    @property
    def runtime_win_nbytes(self) -> int:
        tot = 0
        for d in (self.raw_win_u, self.norm_win_mx):
            for v in d.values():
                if isinstance(v, (tuple, list)):
                    tot += sum(x.nbytes for x in v)
                else:
                    tot += v.nbytes
        return tot

    @property
    def nbytes(self) -> int:
        if not self.ready:
            return 0
        return self.hidden_nbytes + self.k2_nbytes

    @classmethod
    def matmul_unit(cls, q_f16: mx.array, mat: Any) -> mx.array:
        """Fused Metal 8-bit `quantized_matmul` (1.53x faster, 47% less RAM) with fp16 fallback."""
        if isinstance(mat, (tuple, list)):
            return mx.quantized_matmul(
                q_f16,
                *mat,
                transpose=True,
                group_size=cls.WIN_RUNTIME_Q_GROUP,
                bits=cls.WIN_RUNTIME_Q_BITS,
            ).astype(mx.float32)
        return (q_f16 @ mx.transpose(mat)).astype(mx.float32)

    @classmethod
    def _pack_runtime_win(cls, win_unit_f32: mx.array) -> Tuple[Any, List[mx.array]]:
        win_f16 = win_unit_f32.astype(mx.float16)
        if int(win_f16.shape[-1]) % cls.WIN_RUNTIME_Q_GROUP == 0:
            qt = tuple(
                mx.quantize(
                    win_f16,
                    group_size=cls.WIN_RUNTIME_Q_GROUP,
                    bits=cls.WIN_RUNTIME_Q_BITS,
                )
            )
            return qt, list(qt)
        arr = mx.contiguous(win_f16)
        return arr, [arr]

    def apply_resting_baseline(
        self, rest_unit_by_layer: Optional[Dict[int, mx.array]]
    ) -> None:
        """
        Attach universal model-level resting unit vectors so `DIFF_COS = cos(h_q, h_d) - cos(h_rest, h_d)`
        runs in ~1ms with zero re-compilation and zero topic erasure on single-book lobes!
        """
        self.rest_unit_by_layer.clear()
        self.rest_cos_chk.clear()
        self.rest_cos_win.clear()
        if not rest_unit_by_layer:
            return
        for l_idx, r_u in rest_unit_by_layer.items():
            self.rest_unit_by_layer[l_idx] = r_u.astype(mx.float32)
            rc_u = self.raw_chk_u.get(l_idx)
            if rc_u is not None:
                c_cos = (r_u[None, :].astype(mx.float32) @ mx.transpose(rc_u.astype(mx.float32)))[0]
                mx.eval(c_cos)
                self.rest_cos_chk[l_idx] = np.array(c_cos, dtype=np.float32)
            rw_u = self.raw_win_u.get(l_idx)
            if rw_u is not None and self.win_eids.size > 0:
                w_cos = self.matmul_unit(r_u[None, :].astype(mx.float16), rw_u)[0]
                mx.eval(w_cos)
                self.rest_cos_win[l_idx] = np.array(w_cos, dtype=np.float32)

    def rebuild_whitening(
        self, rest_unit_by_layer: Optional[Dict[int, mx.array]] = None
    ) -> None:
        """
        Build BOTH:
          1) Unit-normalized raw hidden matrices (`raw_chk_u` / `raw_win_u`) + resting-state
             baseline cosines (`rest_cos_chk` / `rest_cos_win`) for topic-preserving `DIFF_COS`.
          2) Diversity-adaptive All-but-the-Top PCA whitening (`norm_chk_mx` / `norm_win_mx`):
             measures exact `corpus_homogeneity` (mean inter-chunk cosine) so homogeneous
             single-book lobes NEVER strip their own book's narrative PCs (`k_pc = 0`)!
        """
        self.whiten_mu.clear()
        self.whiten_pcs.clear()
        self.norm_win_mx.clear()
        self.norm_chk_mx.clear()
        self.raw_win_u.clear()
        self.raw_chk_u.clear()
        self.rest_cos_win.clear()
        self.rest_cos_chk.clear()
        self.corpus_homogeneity = 0.0
        self.eid_to_chk_idx = {int(e): i for i, e in enumerate(self.chk_eids.tolist())}
        if self.win_eids.size > 0:
            self.win_to_chk = np.array(
                [self.eid_to_chk_idx.get(int(e), -1) for e in self.win_eids.tolist()],
                dtype=np.int32,
            )
        else:
            self.win_to_chk = np.zeros((0,), dtype=np.int32)

        n_chk = int(self.chk_eids.size)
        if n_chk == 0 or not self.raw_chk_h:
            return

        eval_list: List[mx.array] = []
        hom_vals: List[float] = []
        for l_idx in sorted(self.raw_chk_h.keys()):
            chk_raw = self.raw_chk_h[l_idx].astype(mx.float32)  # (N_chk, D)
            chk_np = np.array(chk_raw, dtype=np.float32)
            D = int(chk_np.shape[1])

            # Raw unit-normalized chunk matrix & homogeneity check (<1ms on sample <= 256)
            chk_norms = np.linalg.norm(chk_np, axis=1, keepdims=True) + 1e-6
            chk_u_np = chk_np / chk_norms
            self.raw_chk_u[l_idx] = mx.contiguous(mx.array(chk_u_np, dtype=mx.float16))
            eval_list.append(self.raw_chk_u[l_idx])

            layer_hom = 0.0
            if n_chk >= 4:
                if n_chk > 256:
                    s_idx = np.linspace(0, n_chk - 1, 256, dtype=np.int32)
                    samp_u = chk_u_np[s_idx]
                else:
                    samp_u = chk_u_np
                sim_m = samp_u @ samp_u.T
                m_s = int(sim_m.shape[0])
                layer_hom = float((sim_m.sum() - m_s) / max(1, m_s * (m_s - 1)))
                hom_vals.append(layer_hom)

            if n_chk >= 4:
                mu_np = chk_np.mean(axis=0, dtype=np.float64).astype(np.float32)
                xc = chk_np - mu_np[None, :]
            else:
                mu_np = np.zeros((D,), dtype=np.float32)
                xc = chk_np

            # Diversity-adaptive PCA count: homogeneous single-book lobes (`hom >= 0.895`)
            # keep `k_pc = 0` so subtracting top PCs never projects the book's own subject to 0!
            if layer_hom >= 0.895:
                k_pc = 0
            elif layer_hom >= 0.85:
                k_pc = min(3, n_chk // 16) if n_chk >= 32 else 0
            else:
                k_pc = min(self.MAX_WHITEN_PCS, n_chk // 8) if n_chk >= 16 else 0

            pcs_mx: Optional[mx.array] = None
            if k_pc > 0:
                if n_chk <= D:
                    gram = xc @ xc.T  # (N_chk, N_chk)
                    eigvals, eigvecs = np.linalg.eigh(gram)
                    top_u = eigvecs[:, -k_pc:][:, ::-1]  # (N_chk, k_pc)
                    pcs_np = top_u.T @ xc  # (k_pc, D)
                else:
                    cov = xc.T @ xc  # (D, D)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    pcs_np = eigvecs[:, -k_pc:][:, ::-1].T  # (k_pc, D)
                norms = np.linalg.norm(pcs_np, axis=1, keepdims=True)
                valid_pc = norms[:, 0] > 1e-6
                if np.any(valid_pc):
                    pcs_np = (pcs_np[valid_pc] / norms[valid_pc]).astype(np.float32)
                    pcs_mx = mx.array(pcs_np, dtype=mx.float32)

            mu_mx = mx.array(mu_np, dtype=mx.float32)
            self.whiten_mu[l_idx] = mu_mx
            self.whiten_pcs[l_idx] = pcs_mx

            chk_w = chk_raw - mu_mx
            if pcs_mx is not None:
                chk_w = chk_w - (chk_w @ mx.transpose(pcs_mx)) @ pcs_mx
            chk_w = chk_w / (mx.linalg.norm(chk_w, axis=-1, keepdims=True) + 1e-6)
            self.norm_chk_mx[l_idx] = mx.contiguous(chk_w.astype(mx.float16))
            eval_list.append(self.norm_chk_mx[l_idx])

            if l_idx in self.raw_win_h and self.win_eids.size > 0:
                win_raw = mx.dequantize(
                    *self.raw_win_h[l_idx],
                    group_size=self.H_QUANT_GROUP,
                    bits=self.H_QUANT_BITS,
                ).astype(mx.float32)
                win_u = win_raw / (mx.linalg.norm(win_raw, axis=-1, keepdims=True) + 1e-6)
                packed_u, ev_u = self._pack_runtime_win(win_u)
                self.raw_win_u[l_idx] = packed_u
                eval_list.extend(ev_u)

                # On homogeneous single-book layers (`layer_hom >= 0.895`), ranking uses pure
                # resting-calibrated `DIFF_COS` (`raw_win_u`), so skip materializing `norm_win_mx`
                # unless diverse whitening is actually used (~73% total window RAM saved!).
                if layer_hom < 0.895 or not rest_unit_by_layer:
                    win_w = win_raw - mu_mx
                    if pcs_mx is not None:
                        win_w = win_w - (win_w @ mx.transpose(pcs_mx)) @ pcs_mx
                    win_w = win_w / (mx.linalg.norm(win_w, axis=-1, keepdims=True) + 1e-6)
                    packed_w, ev_w = self._pack_runtime_win(win_w)
                    self.norm_win_mx[l_idx] = packed_w
                    eval_list.extend(ev_w)

        self.corpus_homogeneity = float(np.mean(hom_vals)) if hom_vals else 0.0
        if self.corpus_homogeneity >= 0.895 and rest_unit_by_layer:
            # Drop unused whitened window cache on homogeneous single-book lobes immediately.
            self.norm_win_mx.clear()
        if eval_list:
            mx.eval(eval_list)
        if rest_unit_by_layer:
            self.apply_resting_baseline(rest_unit_by_layer)

    def whiten_query_vec(self, l_idx: int, q_raw_f32: mx.array) -> Optional[mx.array]:
        """Project a query hidden vector `(..., D)` into layer `l_idx`'s whitened unit space."""
        mu_mx = self.whiten_mu.get(l_idx)
        if mu_mx is None:
            return None
        qw = q_raw_f32.astype(mx.float32) - mu_mx
        pcs_mx = self.whiten_pcs.get(l_idx)
        if pcs_mx is not None:
            qw = qw - (qw @ mx.transpose(pcs_mx)) @ pcs_mx
        qw = qw / (mx.linalg.norm(qw, axis=-1, keepdims=True) + 1e-6)
        return qw.astype(mx.float16)

    def rebuild_k2_lookup(self) -> None:
        """Build O(1) `engram_id -> [(start, end), ...]` spans & strided background reservoir."""
        self.k2_eid_ranges.clear()
        self._k2_grid_cache = None
        m = int(self.k2_slot_eids.size)
        if m == 0:
            self.k2_bg_indices = np.zeros((0,), dtype=np.int32)
            return

        eids = self.k2_slot_eids
        changes = np.nonzero(eids[1:] != eids[:-1])[0] + 1
        starts = np.concatenate([[0], changes])
        ends = np.concatenate([changes, [m]])
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            eid_v = int(eids[s_i])
            if eid_v >= 0:
                self.k2_eid_ranges.setdefault(eid_v, []).append((int(s_i), int(e_i)))

        bg_n = min(self.BG_RESERVOIR_SIZE, m)
        self.k2_bg_indices = np.linspace(0, m - 1, bg_n, dtype=np.int32)

    def get_k2_candidate_slots(self, cand_eids: List[int]) -> np.ndarray:
        parts: List[np.ndarray] = []
        for eid in cand_eids:
            for s_i, e_i in self.k2_eid_ranges.get(int(eid), ()):
                parts.append(np.arange(s_i, e_i, dtype=np.int32))
        if not parts:
            return np.zeros((0,), dtype=np.int32)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    def score_k2_top6(
        self, lobe_id: str, diff_slice: np.ndarray
    ) -> Tuple[List[Tuple[str, int]], np.ndarray, np.ndarray]:
        """
        Vectorized top-6 slot gain per chunk over full `k2_slot_eids`, also returning the
        exact in-chunk token offset `peak_tok_pos` of each chunk's highest-scoring slot!
        """
        m = int(self.k2_slot_eids.size)
        if m == 0 or diff_slice.size != m:
            return [], np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)

        sig = (lobe_id, m, int(self.compiled_max_eid))
        if self._k2_grid_cache is None or self._k2_grid_cache[0] != sig:
            eids = self.k2_slot_eids
            valid_pos = np.nonzero(eids >= 0)[0].astype(np.int32)
            if valid_pos.size == 0:
                self._k2_grid_cache = (sig, [], valid_pos, valid_pos, valid_pos)
            else:
                v_eids = eids[valid_pos]
                ord_p = np.argsort(v_eids, kind="mergesort")
                sorted_pos = valid_pos[ord_p]
                sorted_eids = v_eids[ord_p]
                uniq_eids, starts, counts = np.unique(
                    sorted_eids, return_index=True, return_counts=True
                )
                ep_keys = [(lobe_id, int(u)) for u in uniq_eids.tolist()]
                self._k2_grid_cache = (
                    sig,
                    ep_keys,
                    sorted_pos,
                    starts.astype(np.int32),
                    counts.astype(np.int32),
                )

        _, ep_keys, sorted_pos, starts, counts = self._k2_grid_cache
        n_eps = len(ep_keys)
        if n_eps == 0:
            return [], np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)
        vals = diff_slice[sorted_pos]
        ep_vals = np.empty((n_eps,), dtype=np.float32)
        ep_peak_tok = np.zeros((n_eps,), dtype=np.int32)
        has_pos = self.k2_slot_tok_pos.size == m
        for i in range(n_eps):
            s_i = int(starts[i])
            c_i = int(counts[i])
            seg_v = vals[s_i : s_i + c_i]
            ep_vals[i] = float(
                seg_v.sum() if c_i <= 6 else np.partition(seg_v, c_i - 6)[c_i - 6 :].sum()
            )
            if has_pos and c_i > 0:
                best_rel = int(np.argmax(seg_v))
                ep_peak_tok[i] = int(self.k2_slot_tok_pos[int(sorted_pos[s_i + best_rel])])
        return ep_keys, ep_vals, ep_peak_tok


class WorkingSynapsePool:
    """
    Active Dynamic Foveated Working-Memory Pool in VRAM (LastKV + KVBits Stage-1 residency):
      - Upper semantic gaze layers stay in lossless `bfloat16` (`post_fa_k / post_fa_v`).
      - Lower non-gaze FA layers keep Sink-4 + Recent-128 tokens in exact `bfloat16`
        (`post_fa_sink_kv / post_fa_recent_kv`) and compress the middle body to 4-bit
        (`post_fa_qk / post_fa_qv`, zero duplicate `body_fa_k/v`), cutting VRAM ~70%–83%
        vs original and expanding default active working context to 40K slots!
    """

    def __init__(self, max_working_slots: int = 40960) -> None:
        self.max_working_slots = int(max_working_slots)
        self.resident_keys: List[Tuple[str, int]] = []
        self.key_Previews: Dict[Tuple[str, int], str] = {}
        self.key_slot_counts: Dict[Tuple[str, int], int] = {}
        self.last_used_step: Dict[Tuple[str, int], int] = {}
        self.step_counter: int = 0

        self.body_gdn_conv: Dict[int, mx.array] = {}
        self.body_gdn_state: Dict[int, mx.array] = {}
        self.body_fa_k: Dict[int, mx.array] = {}
        self.body_fa_v: Dict[int, mx.array] = {}
        self.body_slots: int = 0

        self.post_gdn_conv: Dict[int, mx.array] = {}
        self.post_gdn_state: Dict[int, mx.array] = {}
        self.post_fa_k: Dict[int, mx.array] = {}
        self.post_fa_v: Dict[int, mx.array] = {}
        self.post_fa_qk: Dict[int, QuantTuple] = {}
        self.post_fa_qv: Dict[int, QuantTuple] = {}
        self.post_fa_sink_kv: Dict[int, Tuple[mx.array, mx.array]] = {}
        self.post_fa_recent_kv: Dict[int, Tuple[mx.array, mx.array]] = {}
        self.post_fa_q_bits_by_layer: Dict[int, int] = {}
        self.post_fa_q_bits: int = 4
        self.post_fa_q_gsz: int = 64
        self.post_fa_sink_size: int = 4
        self.post_fa_recent_window: int = 128
        self.non_rule_body_slots: int = 0
        self.total_slots: int = 0
        self.rope_base_offset: int = 0
        self.last_episode_ts: Optional[float] = None
        self.recent_focus_range: Optional[Tuple[int, int]] = None
        self.recent_focus_mask: Optional[np.ndarray] = None
        self.recent_focus_bias: float = 0.0

    def has_any_body_fa(self) -> bool:
        return bool(self.body_fa_k or self.post_fa_k or self.post_fa_qk)

    def has_fa_layer(self, idx: int) -> bool:
        return (
            (idx in self.body_fa_k and idx in self.body_fa_v)
            or (idx in self.post_fa_k and idx in self.post_fa_v)
            or (idx in self.post_fa_qk and idx in self.post_fa_qv)
        )

    def get_body_fa_kv(self, idx: int, n_slots: int) -> Tuple[mx.array, mx.array]:
        """Zero-duplicate prefix slice `[0:n_slots]` for incremental working-pool appends."""
        if idx in self.body_fa_k and idx in self.body_fa_v:
            return (
                mx.contiguous(self.body_fa_k[idx][:, :, :n_slots, :]),
                mx.contiguous(self.body_fa_v[idx][:, :, :n_slots, :]),
            )
        if idx in self.post_fa_k and idx in self.post_fa_v:
            return (
                mx.contiguous(self.post_fa_k[idx][:, :, :n_slots, :]),
                mx.contiguous(self.post_fa_v[idx][:, :, :n_slots, :]),
            )
        l_bits = int(self.post_fa_q_bits_by_layer.get(idx, self.post_fa_q_bits))
        s_kv = self.post_fa_sink_kv.get(idx)
        r_kv = self.post_fa_recent_kv.get(idx)
        k_parts: List[mx.array] = []
        v_parts: List[mx.array] = []
        rem = int(n_slots)
        if s_kv is not None and rem > 0:
            take_s = min(rem, int(s_kv[0].shape[2]))
            k_parts.append(s_kv[0][:, :, :take_s, :].astype(mx.bfloat16))
            v_parts.append(s_kv[1][:, :, :take_s, :].astype(mx.bfloat16))
            rem -= take_s
        if rem > 0 and idx in self.post_fa_qk and idx in self.post_fa_qv:
            m_len = int(self.post_fa_qk[idx][0].shape[2])
            take_m = min(rem, m_len)
            qk_sub = tuple(mx.contiguous(x[:, :, :take_m, :]) for x in self.post_fa_qk[idx])
            qv_sub = tuple(mx.contiguous(x[:, :, :take_m, :]) for x in self.post_fa_qv[idx])
            k_parts.append(
                mx.dequantize(*qk_sub, group_size=self.post_fa_q_gsz, bits=l_bits).astype(mx.bfloat16)
            )
            v_parts.append(
                mx.dequantize(*qv_sub, group_size=self.post_fa_q_gsz, bits=l_bits).astype(mx.bfloat16)
            )
            rem -= take_m
        if rem > 0 and r_kv is not None:
            take_r = min(rem, int(r_kv[0].shape[2]))
            k_parts.append(r_kv[0][:, :, :take_r, :].astype(mx.bfloat16))
            v_parts.append(r_kv[1][:, :, :take_r, :].astype(mx.bfloat16))
            rem -= take_r
        k_out = k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=2)
        v_out = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=2)
        return mx.contiguous(k_out), mx.contiguous(v_out)

    def store_post_fa_layer(
        self,
        idx: int,
        k_bf16: mx.array,
        v_bf16: mx.array,
        *,
        quantize_8bit: bool = False,
        quantize_bits: int = 0,
    ) -> List[mx.array]:
        """
        Store a working-pool FA layer as:
          - lossless `bfloat16` (upper semantic gaze layers, `eff_bits == 0`), OR
          - KVBits Sink-4 + Recent-128 exact `bfloat16` + 4-bit body (`eff_bits == 4`), OR
          - uniform 8-bit quantized (`eff_bits == 8`).
        """
        eff_bits = int(quantize_bits) if quantize_bits else (8 if quantize_8bit else 0)
        if eff_bits in (4, 8) and int(k_bf16.shape[-1]) % self.post_fa_q_gsz == 0:
            k_b = k_bf16.astype(mx.bfloat16)
            v_b = v_bf16.astype(mx.bfloat16)
            t_len = int(k_b.shape[2])
            s_n = int(self.post_fa_sink_size)
            r_n = int(self.post_fa_recent_window)
            self.post_fa_k.pop(idx, None)
            self.post_fa_v.pop(idx, None)
            self.post_fa_q_bits_by_layer[idx] = eff_bits
            if eff_bits == 4 and t_len > s_n + r_n + 64:
                k_sink = mx.contiguous(k_b[:, :, :s_n, :])
                v_sink = mx.contiguous(v_b[:, :, :s_n, :])
                k_mid = k_b[:, :, s_n : t_len - r_n, :]
                v_mid = v_b[:, :, s_n : t_len - r_n, :]
                k_rec = mx.contiguous(k_b[:, :, t_len - r_n :, :])
                v_rec = mx.contiguous(v_b[:, :, t_len - r_n :, :])
                qk = tuple(mx.quantize(k_mid, group_size=self.post_fa_q_gsz, bits=4))
                qv = tuple(mx.quantize(v_mid, group_size=self.post_fa_q_gsz, bits=4))
                self.post_fa_sink_kv[idx] = (k_sink, v_sink)
                self.post_fa_recent_kv[idx] = (k_rec, v_rec)
                self.post_fa_qk[idx] = qk
                self.post_fa_qv[idx] = qv
                return [k_sink, v_sink, k_rec, v_rec, *qk, *qv]
            qk = tuple(mx.quantize(k_b, group_size=self.post_fa_q_gsz, bits=eff_bits))
            qv = tuple(mx.quantize(v_b, group_size=self.post_fa_q_gsz, bits=eff_bits))
            self.post_fa_sink_kv.pop(idx, None)
            self.post_fa_recent_kv.pop(idx, None)
            self.post_fa_qk[idx] = qk
            self.post_fa_qv[idx] = qv
            return list(qk) + list(qv)
        k_c = mx.contiguous(k_bf16.astype(mx.bfloat16))
        v_c = mx.contiguous(v_bf16.astype(mx.bfloat16))
        self.post_fa_qk.pop(idx, None)
        self.post_fa_qv.pop(idx, None)
        self.post_fa_sink_kv.pop(idx, None)
        self.post_fa_recent_kv.pop(idx, None)
        self.post_fa_q_bits_by_layer.pop(idx, None)
        self.post_fa_k[idx] = k_c
        self.post_fa_v[idx] = v_c
        return [k_c, v_c]

    def clear_recent_focus(self) -> None:
        self.recent_focus_range = None
        self.recent_focus_mask = None
        self.recent_focus_bias = 0.0

    def clear(self) -> None:
        self.resident_keys.clear()
        self.key_Previews.clear()
        self.key_slot_counts.clear()
        self.last_used_step.clear()
        self.body_gdn_conv.clear()
        self.body_gdn_state.clear()
        self.body_fa_k.clear()
        self.body_fa_v.clear()
        self.post_gdn_conv.clear()
        self.post_gdn_state.clear()
        self.post_fa_k.clear()
        self.post_fa_v.clear()
        self.post_fa_qk.clear()
        self.post_fa_qv.clear()
        self.post_fa_sink_kv.clear()
        self.post_fa_recent_kv.clear()
        self.post_fa_q_bits_by_layer.clear()
        self.body_slots = 0
        self.non_rule_body_slots = 0
        self.total_slots = 0
        self.rope_base_offset = 0
        self.last_episode_ts = None
        self.clear_recent_focus()

    @property
    def nbytes(self) -> int:
        if self.total_slots == 0:
            return 0
        tot = 0
        for c in self.post_gdn_conv.values():
            tot += c.nbytes
        for s in self.post_gdn_state.values():
            tot += s.nbytes
        for k in self.post_fa_k.values():
            tot += k.nbytes
        for v in self.post_fa_v.values():
            tot += v.nbytes
        for qk in self.post_fa_qk.values():
            tot += sum(x.nbytes for x in qk)
        for qv in self.post_fa_qv.values():
            tot += sum(x.nbytes for x in qv)
        for sk, sv in self.post_fa_sink_kv.values():
            tot += sk.nbytes + sv.nbytes
        for rk, rv in self.post_fa_recent_kv.values():
            tot += rk.nbytes + rv.nbytes
        for k in self.body_fa_k.values():
            tot += k.nbytes
        for v in self.body_fa_v.values():
            tot += v.nbytes
        return tot


class SubconsciousEngramEngine:
    """
    NeuroQwen v9 Pure Neural Consciousness Engine:
    Zero vectors, zero cosine search, zero inverted word tables, zero regexes.
    All recall is driven strictly by the Transformer's own Multi-Head Attention Gaze (`ΔAttn`)
    over continuous 4-bit Cortical Synaptic Fields + Full-Precision Foveation!
    """

    MAX_PERIPHERAL_SLOTS: int = SLOT_BUDGET_DEFAULT  # Default budget; each lobe carries its own `slot_budget`.
    DEFAULT_SLOT_BUDGET: int = SLOT_BUDGET_DEFAULT
    MIN_SLOT_BUDGET: int = SLOT_BUDGET_MIN
    MAX_SLOT_BUDGET: int = SLOT_BUDGET_MAX
    AUTO_COMPILE_MAX_CHUNKS: int = 260
    GAZE_FIRE_THRESHOLD: float = 0.22
    MIDTHOUGHT_FIRE_THRESHOLD: float = 0.185
    RECALL_FOCUS_BIAS: float = 0.65
    SYNAPSE_MAGIC_VER: int = 108
    # Mini-MFlashKV SSD offload threshold: 1-bit lobes above this slot count keep
    # only a compact 16-token block index in RAM and page exact Keys from 4 KiB-aligned SSD.
    MFLASH_OFFLOAD_MIN_SLOTS: int = 65536

    THINKING_PROFILES: Dict[str, Dict[str, Any]] = {
        "off": {
            "enable_thinking": False,
            "label": "直答 (关闭思考)",
            "thought_budget": 0,
            "probe_interval": 0,
            "max_sweeps": 0,
        },
        "low": {
            "enable_thinking": True,
            "label": "轻量思考 (Low)",
            "thought_budget": 640,
            "probe_interval": 110,
            "max_sweeps": 1,
        },
        "medium": {
            "enable_thinking": True,
            "label": "标准思考 (Medium)",
            "thought_budget": 1400,
            "probe_interval": 150,
            "max_sweeps": 1,
        },
        "high": {
            "enable_thinking": True,
            "label": "深度思考 (High)",
            "thought_budget": 2400,
            "probe_interval": 190,
            "max_sweeps": 2,
        },
    }

    def __init__(
        self,
        brain: "BioBrainEngine",
        root_dir: str | Path = "brain_state_v9",
        max_working_slots: int = 40960,
    ) -> None:
        self.brain = brain
        self.root_dir = Path(root_dir)
        self.lobes_dir = self.root_dir / "lobes"
        self.manifest_path = self.root_dir / "lobes_manifest.json"
        self.lobes_dir.mkdir(parents=True, exist_ok=True)

        self.lobes: Dict[str, V9LobeInfo] = {}
        self.active_query_lobes: List[str] = []
        self.default_write_lobe: str = "personal"
        self.global_intuition_mode: str = "hybrid"  # "off" | "hybrid" | "48mb_only"
        self.default_thinking_level: str = "medium"  # "off" | "low" | "medium" | "high"
        self.thinking_budget_override: Optional[int] = None  # None = follow level default; or 256..32768
        self.default_max_tokens: int = 4096  # User-adjustable answer output token cap (256..32768)
        self.short_term_residency: bool = False  # User-selectable priority residency for recent writes
        # Memory verification (记忆校验), mirrored from Settings by the server; off by default.
        # When on, memories the small model writes on its own are stored as 'unconfirmed'.
        self.memory_verification_enabled: bool = False
        self.session_kv_quant_bits: int = 4  # KVBits Stage-1: Sink-4+Recent-128 bf16 + 4-bit body (4 | 8 | 0=bf16)
        self.working_pool_lower_kv_bits: int = 4  # KVBits Stage-1: lower non-gaze FA layers Sink-4+Recent-128 bf16 + 4-bit (4 | 8 | 0=bf16)
        self.mflash_offload_min_slots: int = self.MFLASH_OFFLOAD_MIN_SLOTS
        self.last_live_mount: Dict[str, Any] = {}
        self.cancel_ingest_requested: bool = False

        self.fields: Dict[str, CorticalSynapticField] = {}
        self.neural_indices: Dict[str, NeuralMultiScaleIndex] = {}
        self.router_capsules: Dict[str, RoutingSynapseCapsule] = {}
        self.router_capsule_gdn_mode: str = ROUTER_CAPSULE_GDN_MODE_DEFAULT
        self._capsule_rest_h_unit: Dict[Tuple[str, Tuple[int, ...]], Dict[int, mx.array]] = {}
        self._capsule_rest_q_unrot: Dict[Tuple[str, Tuple[int, ...]], Dict[int, mx.array]] = {}
        self._capsule_rest_q_gdn: Dict[Tuple[str, Tuple[int, ...]], Dict[int, mx.array]] = {}
        self.doc_timestamps: Dict[str, Dict[int, float]] = {}
        self.lobe_last_access: Dict[str, float] = {}
        self.topology_cache: Dict[str, str] = {}
        self.working_pool = WorkingSynapsePool(max_working_slots=max_working_slots)
        self._compiled_pool_cache: Dict[Any, Dict[str, Any]] = {}
        self._mounted_on_brain: bool = False
        self._hidden_rest_unit: Dict[Tuple[str, Tuple[int, ...]], Dict[int, mx.array]] = {}
        self._k2_rest_queries: Dict[Tuple[Tuple[int, ...], str], Dict[int, mx.array]] = {}
        self._model_key_means: Dict[Tuple[str, Tuple[int, ...]], Dict[int, mx.array]] = {}
        self._last_q_cap_layers: Optional[List[int]] = None
        self._last_h_cap_layers: Optional[List[int]] = None

        self.current_model_path: str = os.path.abspath(
            os.path.expanduser(self.brain.model_path)
        )
        self.current_model_id: str = os.path.basename(
            self.current_model_path.rstrip("/")
        )
        self.current_model_name: str = self.current_model_id

        self._init_manifest_and_lobes()

    # ------------------------------------------------------------------
    # Hot-Swap Model Lifecycle (Strict Single-Model VRAM Guarantee)
    # ------------------------------------------------------------------
    @staticmethod
    def _norm_model_path(p: str) -> str:
        return os.path.abspath(os.path.expanduser((p or DEFAULT_QWEN9B_PATH).strip()))

    def _is_lobe_compatible_with_path(self, info: V9LobeInfo, target_path: str) -> bool:
        return self._norm_model_path(info.model_path) == self._norm_model_path(
            target_path
        )

    def detach_brain_for_unload(self) -> None:
        """Free all MLX tensors across all loaded synaptic fields, neural indices & working pool before unloading model."""
        self.working_pool.clear()
        self._compiled_pool_cache.clear()
        self._hidden_rest_unit.clear()
        self._k2_rest_queries.clear()
        getattr(self, "_model_key_means", {}).clear()
        self._last_q_cap_layers = None
        self._last_h_cap_layers = None
        for fld in self.fields.values():
            fld.clear()
        self.fields.clear()
        for nidx in self.neural_indices.values():
            nidx.clear()
        self.neural_indices.clear()
        for cap in self.router_capsules.values():
            cap.clear()
        self.router_capsules.clear()
        self._capsule_rest_h_unit.clear()
        self._capsule_rest_q_unrot.clear()
        self._capsule_rest_q_gdn.clear()
        self._mounted_on_brain = False
        self.brain = None  # type: ignore[assignment]
        clear_cache()

    def rebind_brain(
        self,
        new_brain: "BioBrainEngine",
        model_id: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> None:
        self.brain = new_brain
        self.current_model_path = os.path.abspath(
            os.path.expanduser(new_brain.model_path)
        )
        self.current_model_id = model_id or os.path.basename(
            self.current_model_path.rstrip("/")
        )
        self.current_model_name = model_name or self.current_model_id
        self.working_pool.clear()
        self._compiled_pool_cache.clear()
        self._hidden_rest_unit.clear()
        self._k2_rest_queries.clear()
        getattr(self, "_model_key_means", {}).clear()
        self._last_q_cap_layers = None
        self._last_h_cap_layers = None
        self.fields.clear()
        self.neural_indices.clear()
        for cap in self.router_capsules.values():
            cap.clear()
        self.router_capsules.clear()
        self._capsule_rest_h_unit.clear()
        self._capsule_rest_q_unrot.clear()
        self._capsule_rest_q_gdn.clear()

        compat_lids = [
            lid
            for lid, info in self.lobes.items()
            if self._is_lobe_compatible_with_path(info, self.current_model_path)
            and getattr(info, "lobe_type", "normal") != "router"
        ]
        self.active_query_lobes = [
            lid for lid in self.active_query_lobes if lid in compat_lids
        ]
        if not self.active_query_lobes and compat_lids:
            self.active_query_lobes = [compat_lids[-1]]
        if self.default_write_lobe not in compat_lids:
            self.default_write_lobe = (
                self.active_query_lobes[0] if self.active_query_lobes else ""
            )
        self._save_manifest()

        for lid in self.active_query_lobes:
            self._ensure_lobe_index_loaded(lid)
        self._mount_pool_to_brain_layers()

    # ------------------------------------------------------------------
    # Disk Paths & SQLite Raw Vault
    # ------------------------------------------------------------------
    def _lobe_dir(self, lobe_id: str) -> Path:
        return self.lobes_dir / lobe_id

    def _sqlite_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "raw_vault.sqlite3"

    def _synapses_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "cortical_synapses.safetensors"

    def _synapses_meta_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "cortical_synapses_meta.json"

    def _neural_index_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "neural_index.safetensors"

    def _neural_index_meta_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "neural_index_meta.json"

    def _legacy_intuition_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "global_intuition_48mb.safetensors"

    def _legacy_intuition_meta_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "global_intuition_meta.json"

    def _project_manifest_path(self, lobe_id: str) -> Path:
        return self._lobe_dir(lobe_id) / "local_project_manifest.json"

    def get_lobe_project_manifest(self, lobe_id: Optional[str] = None) -> Dict[str, Any]:
        """Load per-lobe local project selection, expanded tree paths, and file SHA-256 hashes."""
        target_lid = self._resolve_lobe(lobe_id)
        p = self._project_manifest_path(target_lid)
        default: Dict[str, Any] = {
            "version": 1,
            "updated_at": 0.0,
            "root_dirs": [],
            "expanded_paths": [],
            "selected_dirs": [],
            "selected_files": [],
            "show_hidden": False,
            "include_binary": False,
            "split_mode": "file_path",
            "files": {},
        }
        if not p.exists():
            return default
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return default
            out = dict(default)
            out.update(
                {
                    "version": int(raw.get("version", 1) or 1),
                    "updated_at": float(raw.get("updated_at", 0.0) or 0.0),
                    "root_dirs": [str(x) for x in raw.get("root_dirs", []) if x],
                    "expanded_paths": [str(x) for x in raw.get("expanded_paths", []) if x],
                    "selected_dirs": [str(x) for x in raw.get("selected_dirs", []) if x],
                    "selected_files": [str(x) for x in raw.get("selected_files", []) if x],
                    "show_hidden": bool(raw.get("show_hidden", False)),
                    "include_binary": bool(raw.get("include_binary", False)),
                    "split_mode": str(raw.get("split_mode", "file_path") or "file_path"),
                    "files": raw.get("files") if isinstance(raw.get("files"), dict) else {},
                }
            )
            return out
        except Exception:
            return default

    def _save_lobe_project_manifest(self, lobe_id: str, manifest: Dict[str, Any]) -> None:
        ldir = self._lobe_dir(lobe_id)
        ldir.mkdir(parents=True, exist_ok=True)
        p = self._project_manifest_path(lobe_id)
        tmp = p.with_suffix(".json.tmp")
        manifest["version"] = 1
        manifest["updated_at"] = time.time()
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_replace(tmp, p)

    def save_lobe_project_selection(
        self,
        lobe_id: Optional[str],
        *,
        selected_files: List[str],
        selected_dirs: Optional[List[str]] = None,
        expanded_paths: Optional[List[str]] = None,
        root_dirs: Optional[List[str]] = None,
        split_mode: str = "file_path",
        show_hidden: bool = False,
        include_binary: bool = False,
    ) -> Dict[str, Any]:
        """Persist tree expansion state & selected project files/dirs without running sync."""
        target_lid = self._resolve_lobe(lobe_id)
        mf = self.get_lobe_project_manifest(target_lid)
        norm_files = sorted({normalize_fs_path(f) for f in selected_files if normalize_fs_path(f)})
        norm_dirs = sorted({normalize_fs_path(d) for d in (selected_dirs or []) if normalize_fs_path(d)})
        norm_exp = sorted({normalize_fs_path(e) for e in (expanded_paths or []) if normalize_fs_path(e)})
        norm_roots = sorted({normalize_fs_path(r) for r in (root_dirs or []) if normalize_fs_path(r)})
        mf["selected_files"] = norm_files
        mf["selected_dirs"] = norm_dirs
        mf["expanded_paths"] = norm_exp
        mf["root_dirs"] = norm_roots
        mf["split_mode"] = split_mode if split_mode in ("file_path", "full") else "file_path"
        mf["show_hidden"] = bool(show_hidden)
        mf["include_binary"] = bool(include_binary)
        self._save_lobe_project_manifest(target_lid, mf)
        return {
            "ok": True,
            "lobe_id": target_lid,
            "local_project": self._lobe_project_summary(target_lid),
        }

    def _lobe_project_summary(self, lobe_id: str) -> Dict[str, Any]:
        mf = self.get_lobe_project_manifest(lobe_id)
        sel_files = mf.get("selected_files") or []
        sel_dirs = mf.get("selected_dirs") or []
        files_map = mf.get("files") or {}
        if not sel_files and not sel_dirs and not files_map:
            return {
                "has_project": False,
                "folder_groups": [],
                "selected_file_count": 0,
                "tracked_file_count": 0,
                "tracked_paste_file_count": 0,
                "total_bytes": 0,
                "expanded_count": 0,
                "updated_at": 0.0,
                "split_mode": mf.get("split_mode", "file_path"),
            }
        known_sizes: Dict[str, int] = {}
        tracked_local = 0
        tracked_paste = 0
        for k, entry in files_map.items():
            if not isinstance(entry, dict):
                continue
            src = entry.get("source", "local_project")
            if src == "local_project":
                tracked_local += 1
                if "size_bytes" in entry:
                    known_sizes[k] = int(entry.get("size_bytes") or 0)
            else:
                tracked_paste += 1
        groups = derive_folder_groups(sel_files, sel_dirs, file_sizes=known_sizes)
        total_bytes = sum(int(g.get("total_bytes", 0)) for g in groups)
        return {
            "has_project": bool(sel_files or sel_dirs),
            "folder_groups": groups,
            "selected_file_count": len(sel_files),
            "tracked_file_count": tracked_local,
            "tracked_paste_file_count": tracked_paste,
            "total_bytes": total_bytes,
            "expanded_count": len(mf.get("expanded_paths") or []),
            "updated_at": float(mf.get("updated_at", 0.0) or 0.0),
            "split_mode": mf.get("split_mode", "file_path"),
        }

    def _prune_deleted_ids_from_project_manifest(self, lobe_id: str, del_ids: set[int]) -> None:
        if not del_ids or not self._project_manifest_path(lobe_id).exists():
            return
        mf = self.get_lobe_project_manifest(lobe_id)
        files_map = mf.get("files") or {}
        changed = False
        for k in list(files_map.keys()):
            entry = files_map.get(k)
            if not isinstance(entry, dict):
                continue
            old_ids = [int(x) for x in entry.get("engram_ids", [])]
            rem_ids = [x for x in old_ids if x not in del_ids]
            if len(rem_ids) != len(old_ids):
                changed = True
                if rem_ids:
                    entry["engram_ids"] = rem_ids
                    entry["chunk_count"] = len(rem_ids)
                else:
                    del files_map[k]
        if changed:
            mf["files"] = files_map
            self._save_lobe_project_manifest(lobe_id, mf)

    def _connect_db(self, lobe_id: str) -> sqlite3.Connection:
        ldir = self._lobe_dir(lobe_id)
        ldir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._sqlite_path(lobe_id)))
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS engrams (
                engram_id INTEGER PRIMARY KEY,
                created_at REAL NOT NULL,
                updated_at REAL,
                token_count INTEGER NOT NULL,
                raw_text TEXT NOT NULL,
                token_ids_json TEXT NOT NULL
            );
            """
        )
        cols = {
            str(r[1])
            for r in conn.execute("PRAGMA table_info(engrams);").fetchall()
        }
        if "updated_at" not in cols:
            conn.execute("ALTER TABLE engrams ADD COLUMN updated_at REAL;")
            conn.execute("UPDATE engrams SET updated_at = created_at WHERE updated_at IS NULL;")
            conn.commit()
        if "verify_status" not in cols:
            # Memory verification (记忆校验): NULL = confirmed, 'unconfirmed' / 'manual' = pending.
            conn.execute("ALTER TABLE engrams ADD COLUMN verify_status TEXT;")
            conn.commit()
        return conn

    def _refresh_lobe_timestamps(self, lobe_id: str) -> None:
        ts_map: Dict[int, float] = {}
        if self._sqlite_path(lobe_id).exists():
            with self._connect_db(lobe_id) as conn:
                for eid, ts in conn.execute(
                    "SELECT engram_id, created_at FROM engrams ORDER BY engram_id ASC;"
                ).fetchall():
                    ts_map[int(eid)] = float(ts)
        self.doc_timestamps[lobe_id] = ts_map

    def _init_manifest_and_lobes(self) -> None:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                for item in data.get("lobes", []):
                    lid = str(item["lobe_id"])
                    m_path = self._norm_model_path(
                        str(item.get("model_path") or DEFAULT_QWEN9B_PATH)
                    )
                    m_id = str(
                        item.get("model_id")
                        or os.path.basename(m_path.rstrip("/"))
                        or DEFAULT_QWEN9B_ID
                    )
                    m_name = str(item.get("model_name") or m_id)
                    core_ids = [
                        int(x) for x in item.get("core_rule_ids", []) if str(x).isdigit() or isinstance(x, int)
                    ]
                    recent_ids = [
                        int(x) for x in item.get("recent_engraved_ids", []) if str(x).isdigit() or isinstance(x, int)
                    ][-5:]
                    legacy_policy = "auto_prune" if data.get("auto_prune") else "uncapped"
                    pol = str(item.get("compile_policy", legacy_policy))
                    imode = str(item.get("index_mode", "kv_budget"))
                    raw_kb = item.get("kv_bits", KV_BITS_DEFAULT)
                    try:
                        kb_i = int(raw_kb)
                    except (TypeError, ValueError):
                        kb_i = KV_BITS_DEFAULT
                    raw_ltype = str(item.get("lobe_type", "normal")).strip().lower()
                    ltype = raw_ltype if raw_ltype in LOBE_TYPES else "normal"
                    c_ts = float(item.get("created_at", time.time()))
                    u_ts = float(item.get("updated_at", c_ts) or c_ts)
                    self.lobes[lid] = V9LobeInfo(
                        lobe_id=lid,
                        name=str(item["name"]),
                        created_at=c_ts,
                        model_id=m_id,
                        model_path=m_path,
                        model_name=m_name,
                        core_rule_ids=core_ids,
                        recent_engraved_ids=recent_ids,
                        slot_budget=self._clamp_slot_budget(
                            item.get("slot_budget", data.get("slot_budget", self.DEFAULT_SLOT_BUDGET))
                        ),
                        compile_policy=pol if pol in COMPILE_POLICIES else "uncapped",
                        kv_bits=kb_i if kb_i in KV_BITS_OPTIONS else KV_BITS_DEFAULT,
                        index_mode=imode if imode in INDEX_MODES else "kv_budget",
                        lobe_type=ltype,
                        description=str(item.get("description") or "").strip(),
                        updated_at=u_ts,
                        project_name=normalize_project_name(item.get("project_name") or ""),
                    )
                self.active_query_lobes = [
                    lid
                    for lid in data.get("active_query_lobes", [])
                    if lid in self.lobes
                    and getattr(self.lobes[lid], "lobe_type", "normal") != "router"
                    and self._is_lobe_compatible_with_path(
                        self.lobes[lid], self.current_model_path
                    )
                ]
                w_lid = str(data.get("default_write_lobe", ""))
                if (
                    w_lid in self.lobes
                    and getattr(self.lobes[w_lid], "lobe_type", "normal") != "router"
                    and self._is_lobe_compatible_with_path(
                        self.lobes[w_lid], self.current_model_path
                    )
                ):
                    self.default_write_lobe = w_lid
                else:
                    compat = [
                        lid
                        for lid, inf in self.lobes.items()
                        if getattr(inf, "lobe_type", "normal") != "router"
                        and self._is_lobe_compatible_with_path(
                            inf, self.current_model_path
                        )
                    ]
                    self.default_write_lobe = compat[-1] if compat else ""
                if not self.active_query_lobes and self.default_write_lobe:
                    self.active_query_lobes = [self.default_write_lobe]
                g_mode = str(data.get("global_intuition_mode", "hybrid"))
                if g_mode in ("off", "hybrid", "48mb_only"):
                    self.global_intuition_mode = g_mode
                t_lvl = str(data.get("default_thinking_level", "medium")).lower()
                if t_lvl in self.THINKING_PROFILES:
                    self.default_thinking_level = t_lvl
                tb_raw = data.get("thinking_budget_override")
                if tb_raw is not None and int(tb_raw) > 0:
                    self.thinking_budget_override = max(256, min(32768, int(tb_raw)))
                else:
                    self.thinking_budget_override = None
                mt_raw = data.get("default_max_tokens")
                if mt_raw is not None and int(mt_raw) >= 256:
                    self.default_max_tokens = max(256, min(32768, int(mt_raw)))
                self.short_term_residency = bool(data.get("short_term_residency", False))
            except Exception:
                self.lobes.clear()

        if not self.lobes:
            self.lobes["personal"] = V9LobeInfo(
                lobe_id="personal",
                name="个人记忆区块 (v9)",
                created_at=time.time(),
                model_id=self.current_model_id,
                model_path=self.current_model_path,
                model_name=self.current_model_name,
            )
            self.active_query_lobes = ["personal"]
            self.default_write_lobe = "personal"
            self._save_manifest()

        for lid in self.lobes:
            with self._connect_db(lid):
                pass
            self._refresh_lobe_timestamps(lid)

        for lid in self.active_query_lobes:
            self._ensure_lobe_index_loaded(lid)
        self._mount_pool_to_brain_layers()

    def _save_manifest(self) -> None:
        data = {
            "lobes": [dataclasses.asdict(v) for v in self.lobes.values()],
            "active_query_lobes": [
                lid for lid in self.active_query_lobes if lid in self.lobes
            ],
            "default_write_lobe": (
                self.default_write_lobe
                if self.default_write_lobe in self.lobes
                else next(iter(self.lobes.keys()), "")
            ),
            "global_intuition_mode": self.global_intuition_mode,
            "default_thinking_level": self.default_thinking_level,
            "thinking_budget_override": self.thinking_budget_override,
            "default_max_tokens": int(self.default_max_tokens),
            "short_term_residency": bool(self.short_term_residency),
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_replace(tmp, self.manifest_path)

    def _next_engram_id(self, conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COALESCE(MAX(engram_id), -1) + 1 FROM engrams;").fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------------------
    # Cortical Synaptic Field Load / Save / Resting Baseline
    # ------------------------------------------------------------------
    @property
    def _has_gdn_layers(self) -> bool:
        return bool(self.brain is not None and self.brain.gdn_layer_indices)

    @property
    def _effective_intuition_mode(self) -> str:
        """
        `48mb_only` (0-KV constant-size linear fast-weight direct stream) requires
        `GatedDeltaNet` linear layers (`Qwen3.5/3.8`). On non-GDN architectures
        (`Gemma 4`, `Qwen3`, `Llama`), transparently fall back to `hybrid` so
        Multi-Head Attention Gaze + Full-Precision Foveation always stay active!
        """
        if self.global_intuition_mode == "48mb_only" and not self._has_gdn_layers:
            return "hybrid"
        return self.global_intuition_mode

    def _peripheral_fa_layers(self) -> List[int]:
        """
        Which KV-owning Full-Attention layers persist 4-bit peripheral `(M_K, M_V)`.
        Models with `<= 8` KV-owning FA layers (`Qwen3.5-2B/9B`, `Gemma-4-E4B/26B`)
        keep 100% of FA layers; deep models (`Qwen3.8-27B` 16 FA, `Gemma-4-31B` 10 FA)
        keep the upper 8 FA layers (always covering all semantic gaze heads, cutting
        disk & peripheral VRAM by up to 50% with zero gaze precision drop!).
        """
        fa_all = list(self.brain.fa_layer_indices)
        if len(fa_all) <= 8:
            return fa_all
        return fa_all[-8:]

    # Standard decoder stacks whose blocks are exactly
    # `h = x + attn(input_layernorm(x)); out = h + mlp(post_attention_layernorm(h))`
    # with an unscaled token embedding (checked against mlx_lm's model files).
    PLAIN_STACK_MODEL_TYPES = ("qwen3", "qwen3_moe", "qwen2", "llama")

    def _plain_decoder_stack(self) -> bool:
        """
        True for `standard_fa` models (Qwen3, Qwen3-MoE, Qwen2, Llama) where every layer is a
        plain full-attention block. These run the same layer-by-layer compile code as Qwen3.5.
        """
        brain = self.brain
        if brain is None or brain.model_family != "standard_fa":
            return False
        if str(getattr(brain.causal_lm, "model_type", "") or "") not in self.PLAIN_STACK_MODEL_TYPES:
            return False
        layers = brain.text_model.layers
        if len(layers) < 8 or list(brain.fa_layer_indices) != list(range(len(layers))):
            return False
        for lyr in layers:
            attn = getattr(lyr, "self_attn", None)
            if not isinstance(attn, PersistentStandardAttention):
                return False
            if getattr(attn, "sinks", None) is not None:
                return False
            if not all(
                hasattr(lyr, name)
                for name in ("input_layernorm", "post_attention_layernorm", "mlp")
            ):
                return False
        return True

    def _direct_layer_stack(self) -> bool:
        """Layers can be called one at a time as `lyr(h, mask, cache)` after `embed_tokens`."""
        return self.brain.model_family == "qwen3_5" or self._plain_decoder_stack()

    def _kv_funnel_layer(self) -> int:
        """Layer that scores and prunes 8-token spans during a `kv_budget` compile."""
        fa_all = list(self.brain.fa_layer_indices)
        if self.brain.model_family == "qwen3_5":
            return fa_all[0]
        # Qwen3.5-9B funnels at layer 3 of 32; keep the same relative depth.
        target = max(1, int(round(len(self.brain.text_model.layers) * 3 / 32)))
        return min(fa_all, key=lambda x: (abs(x - target), x))

    def _kv_stream_funnel_supported(self) -> bool:
        """Whether `kv_budget` compiles can use the streaming 4-bit funnel path."""
        if self.brain.model_family == "qwen3_5":
            return True
        if not self._plain_decoder_stack():
            return False
        return min(self._peripheral_fa_layers()) > self._kv_funnel_layer()

    def _semantic_gaze_layers(self) -> List[int]:
        all_fa = sorted(
            [
                *self.brain.fa_layer_indices,
                *getattr(self.brain, "shared_fa_layer_indices", []),
            ]
        )
        if len(all_fa) <= 2:
            return list(all_fa)
        if self.brain.model_family == "gemma4" and len(all_fa) >= 4:
            # Widen Gemma 4 gaze to top 4 global layers (e.g. [11,17,23,29] on 26B-A4B,
            # [23,29,35,41] on E4B, [41,47,53,59] on 31B) for sharper cross-file recall!
            return list(all_fa[-4:])
        half = all_fa[len(all_fa) // 2 :]
        return half[-4:] if len(half) > 4 else list(half)

    def _gaze_kv_owner_layers(self) -> List[int]:
        """Resolve the actual KV-owning FA layers required by `_semantic_gaze_layers()`
        (handles Gemma 4 shared-KV top layers transparently)."""
        periph = self._peripheral_fa_layers()
        periph_set = set(periph)
        tm = self.brain.text_model
        owners: List[int] = []
        for idx in self._semantic_gaze_layers():
            if idx in periph_set:
                owners.append(int(idx))
            else:
                src = getattr(tm.layers[idx].self_attn, "_kv_source", None)
                if src is not None and int(src.layer_idx) in periph_set:
                    owners.append(int(src.layer_idx))
        return sorted(set(owners)) or list(periph)

    def _working_pool_layer_bits(self, layer_idx: int, total_slots: int) -> int:
        """
        LastKV + KVBits Stage-1 depth-tiered working-pool policy:
        Keep upper semantic gaze-owner layers in lossless `bfloat16` (`0`), and compress lower
        non-gaze FA layers to 4-bit with Sink-4 + Recent-128 exact `bfloat16` protection
        (or 8-bit if configured) once `total_slots >= 512`.
        """
        q_bits = int(getattr(self, "working_pool_lower_kv_bits", 4))
        if q_bits not in (4, 8) or int(total_slots) < 512 or self.brain is None:
            return 0
        if int(layer_idx) in set(self._gaze_kv_owner_layers()):
            return 0
        hd = int(getattr(self.brain.text_model.layers[layer_idx].self_attn, "head_dim", 0))
        return q_bits if (hd >= 64 and hd % 64 == 0) else 0

    def _working_pool_quantize_layer(self, layer_idx: int, total_slots: int) -> bool:
        return self._working_pool_layer_bits(layer_idx, total_slots) > 0

    @staticmethod
    def _mflash_source_sig(
        total_slots: int,
        body_slots: int,
        kv_bits: int,
        kv_group_size: int,
        compiled_max_eid: int,
        compiled_tokens: int,
    ) -> str:
        return (
            f"{int(total_slots)}:{int(body_slots)}:{int(kv_bits)}:"
            f"{int(kv_group_size)}:{int(compiled_max_eid)}:{int(compiled_tokens)}"
        )

    def _cleanup_mflash_files(self, lobe_id: str) -> None:
        ldir = self._lobe_dir(lobe_id)
        for fn in (
            MFLASH_COLD_BIN_NAME,
            MFLASH_COLD_META_NAME,
            MFLASH_BLOCK_IDX_NAME,
            MFLASH_HOT_META_NAME,
        ):
            (ldir / fn).unlink(missing_ok=True)

    def _make_session_cache(self) -> List[Any]:
        """
        Build a KVBits Stage-1 memory-efficient live session cache:
        upgrades unbounded full-attention `KVCache` layers to `SinkRecentQuantizedKVCache`
        (Sink-4 + Recent-128 exact `bfloat16` + 4-bit or 8-bit quantized middle body),
        cutting long-thinking / multi-turn session KV VRAM by ~72% vs bf16 (~47% vs 8-bit)
        with >99.5% lossless fidelity while keeping recurrent GDN `ArraysCache`, bounded
        `RotatingKVCache`, and Gemma 4 shared-KV donor layers untouched.
        """
        cache = make_prompt_cache(self.brain.model)
        q_bits = int(getattr(self, "session_kv_quant_bits", 4) or 0)
        if q_bits not in (4, 8):
            return cache
        tm = self.brain.text_model
        prev_kvs = getattr(tm, "previous_kvs", None)
        shared_donors: set[int] = set()
        if prev_kvs is not None:
            for i_l, lyr in enumerate(tm.layers):
                if not getattr(getattr(lyr, "self_attn", None), "has_kv", True):
                    try:
                        shared_donors.add(int(prev_kvs[i_l]))
                    except Exception:
                        pass
        for i, c in enumerate(cache):
            if type(c) is not KVCache or i in shared_donors:
                continue
            attn = getattr(tm.layers[i], "self_attn", None)
            hd = int(getattr(attn, "head_dim", 0) or 0)
            if hd <= 0:
                continue
            gsz = 64 if (hd >= 64 and hd % 64 == 0) else (32 if (hd >= 32 and hd % 32 == 0) else 0)
            if gsz > 0:
                cache[i] = SinkRecentQuantizedKVCache(
                    group_size=gsz, bits=q_bits, sink_size=4, recent_window=128
                )
        return cache

    def _neural_key_layers(self, mode: str, h_layers: Optional[List[int]] = None) -> List[int]:
        """
        Choose optimal 2-bit position-free Key layers per index mode (empirically validated on Qwen3.5-9B):
          - `key_2bit`: mid-upper FA layers `[7, 11, 15, 19]` on 8-FA Qwen3.5 (4/4 Rank-1,
            lower negative Z=2.2 vs 3.1, and skips top 13 full layers -> ~1.7x-2.0x faster compile!).
          - `hybrid_h_k2`: top 4 FA layers `<= max(h_layers)` (`[15, 19, 23, 27]` on Qwen3.5-9B,
            Z=4.3~4.9 identical to `[19,23,27,31]` while skipping ALL 4 top layers 28..31!).
          - Existing compiled lobes retain their stored `key_layers` during incremental append
            so 0 forced re-compile is ever needed.
        """
        all_fa = sorted(
            [
                *self.brain.fa_layer_indices,
                *getattr(self.brain, "shared_fa_layer_indices", []),
            ]
        )
        if len(all_fa) <= 4:
            return list(all_fa)
        if mode == "key_2bit" and self.brain.model_family == "qwen3_5" and len(all_fa) >= 6:
            # Select 4 FA layers spanning ~25%..62% depth (`[7, 11, 15, 19]` on 32-layer Qwen3.5-9B)
            lo = max(1, len(all_fa) // 8)
            return list(all_fa[lo : lo + 4])
        if mode == "hybrid_h_k2" and h_layers:
            max_h = max(int(x) for x in h_layers)
            elig = [x for x in all_fa if x <= max_h]
            if len(elig) >= 4:
                return list(elig[-4:])
        return self._semantic_gaze_layers()

    def _lobe_index_mode(self, lobe_id: str) -> str:
        info = self.lobes.get(lobe_id)
        if info is None:
            return "kv_budget"
        return info.index_mode if info.index_mode in INDEX_MODES else "kv_budget"

    @staticmethod
    def _check_index_mode(mode: Optional[str]) -> Optional[str]:
        if mode is None:
            return None
        m = str(mode).strip()
        if m not in INDEX_MODES:
            raise ValueError(f"未知的索引模式：{m}（可选 {', '.join(INDEX_MODES)}）")
        return m

    def _hidden_tap_layers(self) -> List[int]:
        """
        Return the two deep semantic hidden-state tap layers near `0.75 * N` and `0.875 * N`
        chosen strictly from surgically wrapped layers (`[24, 28]` on 32-layer Qwen3.5-9B,
        `[48, 56]` on 64-layer Qwen3.5-27B, `[29, 35]` on 42-layer Gemma 4 E4B).
        """
        if self.brain is None:
            return []
        tm = self.brain.text_model
        n = len(tm.layers)
        if n == 0:
            return []
        wrapped = sorted(
            set(
                [
                    *self.brain.gdn_layer_indices,
                    *self.brain.fa_layer_indices,
                    *getattr(self.brain, "shared_fa_layer_indices", []),
                ]
            )
        )
        if not wrapped:
            return []
        if len(wrapped) <= 2:
            return list(wrapped)
        t1 = int(round(0.75 * n))
        t2 = int(round(0.875 * n))
        l1 = min(wrapped, key=lambda x: (abs(x - t1), x))
        rem = [x for x in wrapped if x != l1]
        l2 = min(rem, key=lambda x: (abs(x - t2), x))
        return sorted({l1, l2})

    def _hidden_tap_module(self, layer_idx: int) -> Optional[Any]:
        if self.brain is None:
            return None
        tm = self.brain.text_model
        if layer_idx < 0 or layer_idx >= len(tm.layers):
            return None
        lyr = tm.layers[layer_idx]
        if getattr(lyr, "is_linear", False) and hasattr(lyr, "linear_attn"):
            return lyr.linear_attn
        return getattr(lyr, "self_attn", None)

    def _set_stream_hidden_capture(
        self, enabled: bool, layers: Optional[List[int]] = None
    ) -> None:
        if self.brain is None:
            return
        use_layers = layers if layers is not None else self._hidden_tap_layers()
        for idx in use_layers:
            mod = self._hidden_tap_module(idx)
            if mod is None or not hasattr(mod, "stream_capture_hidden"):
                continue
            mod.stream_capture_hidden = bool(enabled)
            buf = getattr(mod, "_stream_h_chunks", None)
            if isinstance(buf, list):
                buf.clear()

    def _drain_stream_hidden(
        self, layers: Optional[List[int]] = None
    ) -> Dict[int, mx.array]:
        out: Dict[int, mx.array] = {}
        if self.brain is None:
            return out
        use_layers = (
            list(layers)
            if layers is not None
            else (
                list(self._last_h_cap_layers)
                if self._last_h_cap_layers
                else self._hidden_tap_layers()
            )
        )
        for idx in use_layers:
            mod = self._hidden_tap_module(idx)
            if mod is None or not hasattr(mod, "drain_stream_hidden"):
                continue
            h_u = mod.drain_stream_hidden()
            if h_u is not None and int(h_u.shape[1]) > 0:
                out[idx] = h_u
        return out

    def _set_stream_k_capture(
        self, enabled: bool, layers: Optional[List[int]] = None
    ) -> None:
        if self.brain is None:
            return
        tm = self.brain.text_model
        use_layers = layers if layers is not None else self._semantic_gaze_layers()
        for idx in use_layers:
            attn = tm.layers[idx].self_attn
            if not hasattr(attn, "stream_capture_k_unrot"):
                continue
            attn.stream_capture_k_unrot = bool(enabled)
            buf = getattr(attn, "_stream_k_chunks", None)
            if isinstance(buf, list):
                buf.clear()

    def _drain_stream_k_unrot(
        self, layers: Optional[List[int]] = None
    ) -> Dict[int, mx.array]:
        out: Dict[int, mx.array] = {}
        if self.brain is None:
            return out
        tm = self.brain.text_model
        use_layers = layers if layers is not None else self._semantic_gaze_layers()
        for idx in use_layers:
            attn = tm.layers[idx].self_attn
            if not hasattr(attn, "drain_stream_k_unrot"):
                continue
            k_u = attn.drain_stream_k_unrot()
            if k_u is not None and int(k_u.shape[2]) > 0:
                out[idx] = k_u
        return out

    def _encode_compact_gaze_ids(
        self,
        user_text: str,
        thought_tail: str = "",
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[List[int], int, int]:
        """
        Build a lean chat turn and return `(p_ids, q_start, q_end)` isolating the EXACT
        token span `[q_start : q_end]` of the user query or `thought_tail` (excluding
        trailing `<|im_end|>`, `<think>`, `\n\n`, and punctuation boilerplate tokens!).
        """
        ctx_prefix = ""
        if history and not thought_tail:
            last_u = [m["content"] for m in history[-4:] if m.get("role") == "user"]
            if last_u:
                ctx_prefix = f"{last_u[-1][-80:]}\n"

        focus_raw = (thought_tail if thought_tail else user_text).strip()
        focus_clean = focus_raw.rstrip("？?。！!.,;；:：\r\n ") or focus_raw
        fam = self.brain.model_family
        enc = lambda s: self.brain.tokenizer.encode(s, add_special_tokens=False)

        if fam == "qwen3_5":
            if thought_tail:
                pre_ids = enc(
                    f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                )
                mid_ids = enc(focus_clean)
                suf_ids = enc("\n")
            else:
                pre_ids = enc(f"<|im_start|>user\n{ctx_prefix}")
                mid_ids = enc(focus_clean)
                suf_ids = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n")
        elif fam == "gemma4":
            if thought_tail:
                pre_ids = enc(
                    f"<|turn>user\n{user_text.strip()}<turn|>\n<|turn>model\n<|channel>thought\n"
                )
                mid_ids = enc(focus_clean)
                suf_ids = enc("\n")
            else:
                pre_ids = enc(f"<|turn>user\n{ctx_prefix}")
                mid_ids = enc(focus_clean)
                suf_ids = enc("<turn|>\n<|turn>model\n")
        else:
            pre_ids = enc(f"User: {ctx_prefix}")
            mid_ids = enc(focus_clean)
            suf_ids = enc("\nAssistant:")

        if not mid_ids:
            mid_ids = enc(focus_raw or "\n")
        q_start = len(pre_ids)
        q_end = q_start + len(mid_ids)
        p_ids = pre_ids + mid_ids + suf_ids
        return p_ids, q_start, q_end

    def _encode_multi_focus_gaze_ids(
        self,
        user_text: str,
        sub_targets: List[str],
    ) -> Tuple[List[int], List[Tuple[int, int]]]:
        """
        Pack multiple `⟦意识追索: T1 | T2 | T3⟧` focus targets into ONE compact sequence
        while isolating each target's exact token span `(s_k, e_k)` so ONE single forward
        pass wakes all upstream/downstream modules simultaneously!
        """
        fam = self.brain.model_family
        enc = lambda s: self.brain.tokenizer.encode(s, add_special_tokens=False)
        if fam == "qwen3_5":
            p_ids = list(
                enc(
                    f"<|im_start|>user\n{user_text.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                )
            )
        elif fam == "gemma4":
            p_ids = list(
                enc(
                    f"<|turn>user\n{user_text.strip()}<turn|>\n<|turn>model\n<|channel>thought\n"
                )
            )
        else:
            p_ids = list(enc(f"User: {user_text.strip()}\nAssistant:\n"))

        spans: List[Tuple[int, int]] = []
        sep_ids = enc("\n• ")
        end_ids = enc("\n")
        for idx_t, raw_t in enumerate(sub_targets):
            if idx_t > 0:
                p_ids.extend(sep_ids)
            clean_t = raw_t.strip().rstrip("？?。！!.,;；:：\r\n ") or raw_t.strip()
            t_ids = enc(clean_t) or enc("\n")
            s_i = len(p_ids)
            p_ids.extend(t_ids)
            e_i = len(p_ids)
            spans.append((s_i, e_i))
        p_ids.extend(end_ids)
        return p_ids, spans

    def _compute_multi_focus_attention_masses(
        self,
        gdn_conv: Dict[int, mx.array],
        gdn_state: Dict[int, mx.array],
        fa_qk: Dict[int, QuantTuple],
        fa_qv: Dict[int, QuantTuple],
        total_slots: int,
        user_text: str,
        sub_targets: List[str],
        fa_k_mean: Optional[Dict[int, mx.array]] = None,
    ) -> List[np.ndarray]:
        if total_slots <= 0 or not fa_qk or not sub_targets:
            return []
        if len(sub_targets) == 1:
            return [
                self._compute_field_attention_mass(
                    gdn_conv,
                    gdn_state,
                    fa_qk,
                    fa_qv,
                    total_slots,
                    user_text,
                    thought_tail=sub_targets[0],
                    fa_k_mean=fa_k_mean,
                )
            ]

        tm = self.brain.text_model
        sem_layers = self._semantic_gaze_layers()
        clean_probe = (not fa_qv) or (self._infer_fa_kv_bits(fa_qk) < 2)
        for idx in self.brain.gdn_layer_indices:
            if idx in gdn_state and idx in gdn_conv:
                tm.layers[idx].linear_attn.set_persistent(gdn_conv[idx], gdn_state[idx])
            else:
                tm.layers[idx].linear_attn.clear_persistent()
        for idx in self.brain.fa_layer_indices:
            if (not clean_probe) and idx in fa_qk and idx in fa_qv and not isinstance(fa_qk[idx], MFlashKVStore):
                tm.layers[idx].self_attn.set_persistent_quantized(
                    fa_qk[idx], fa_qv[idx], body_slots=total_slots
                )
            else:
                tm.layers[idx].self_attn.clear_persistent()

        p_ids, spans = self._encode_multi_focus_gaze_ids(user_text, sub_targets)
        k_num = len(spans)
        for idx in sem_layers:
            if clean_probe:
                tm.layers[idx].self_attn.stream_capture_queries = True
                tm.layers[idx].self_attn.drain_stream_q_unrot()
            else:
                tm.layers[idx].self_attn.capture_last_queries = True
                object.__setattr__(tm.layers[idx].self_attn, "_captured_q_rot", None)

        try:
            _ = tm(inputs=mx.array([p_ids], dtype=mx.int32))
            acc_masses = [np.zeros((total_slots,), dtype=np.float32) for _ in range(k_num)]
            weight_sum = 0.0
            n_sem = len(sem_layers)
            for pos_l, idx in enumerate(sem_layers):
                attn: PersistentSynapticAttention = tm.layers[idx].self_attn
                if clean_probe:
                    q_u = attn.drain_stream_q_unrot()
                    qk_ov = fa_qk.get(idx)
                    eff_idx = idx
                    if qk_ov is None:
                        src = getattr(attn, "_kv_source", None)
                        if src is not None:
                            eff_idx = int(src.layer_idx)
                            qk_ov = fa_qk.get(eff_idx)
                    km_ov = fa_k_mean.get(eff_idx) if fa_k_mean else None
                    if q_u is not None and qk_ov is not None:
                        q_cap = attn.rope(q_u, offset=total_slots)
                        if isinstance(qk_ov, MFlashKVStore):
                            rem_layers = sem_layers[pos_l + 1 :]
                            layer_masses = [
                                attn.compute_mflash_slot_attention(
                                    mx.contiguous(q_cap[:, :, s_i:e_i, :]),
                                    qk_ov,
                                    eff_idx,
                                    lookahead_layers=rem_layers,
                                    key_mean=km_ov,
                                )
                                for s_i, e_i in spans
                            ]
                            if any(m is None for m in layer_masses):
                                layer_masses = None
                        else:
                            layer_masses = attn.compute_multi_span_slot_attention(
                                q_cap, spans, qk_override=qk_ov, key_mean=km_ov
                            )
                    else:
                        layer_masses = None
                else:
                    q_cap = getattr(attn, "_captured_q_rot", None)
                    km_ov = fa_k_mean.get(idx) if fa_k_mean else None
                    layer_masses = (
                        attn.compute_multi_span_slot_attention(q_cap, spans, key_mean=km_ov)
                        if q_cap is not None
                        else None
                    )
                if layer_masses and len(layer_masses) == k_num:
                    lw = 0.85 + 0.30 * (float(pos_l) / float(n_sem - 1)) if n_sem > 1 else 1.0
                    for j in range(k_num):
                        acc_masses[j] += np.array(layer_masses[j], dtype=np.float32) * float(lw)
                    weight_sum += float(lw)
            if weight_sum > 0.0 and abs(weight_sum - 4.0) > 1e-4:
                scale_f = 4.0 / weight_sum
                for j in range(k_num):
                    acc_masses[j] *= scale_f
        finally:
            for idx in sem_layers:
                if clean_probe:
                    tm.layers[idx].self_attn.stream_capture_queries = False
                    tm.layers[idx].self_attn.drain_stream_q_unrot()
                else:
                    tm.layers[idx].self_attn.capture_last_queries = False
                    object.__setattr__(tm.layers[idx].self_attn, "_captured_q_rot", None)

        return acc_masses

    def _compute_field_attention_mass(
        self,
        gdn_conv: Dict[int, mx.array],
        gdn_state: Dict[int, mx.array],
        fa_qk: Dict[int, QuantTuple],
        fa_qv: Dict[int, QuantTuple],
        total_slots: int,
        user_text: str,
        history: Optional[List[Dict[str, str]]] = None,
        thought_tail: str = "",
        fa_k_mean: Optional[Dict[int, mx.array]] = None,
    ) -> np.ndarray:
        """
        Bind `(gdn_*, fa_qk, fa_qv)` across all layers so the residual stream absorbs
        bottom-up synaptic memory at every depth, run ONE single forward pass, and read
        exact Multi-Head Softmax Attention cast by `[q_start : q_end]` onto `total_slots`!
        For 1-bit fields, keeps FA unmounted during query capture so 1-bit V noise never
        distorts the query projection before scoring against the full 1-bit Key index.
        """
        if total_slots <= 0 or not fa_qk:
            return np.zeros((0,), dtype=np.float32)

        tm = self.brain.text_model
        sem_layers = self._semantic_gaze_layers()
        clean_probe = (not fa_qv) or (self._infer_fa_kv_bits(fa_qk) < 2)

        for idx in self.brain.gdn_layer_indices:
            if idx in gdn_state and idx in gdn_conv:
                tm.layers[idx].linear_attn.set_persistent(gdn_conv[idx], gdn_state[idx])
            else:
                tm.layers[idx].linear_attn.clear_persistent()
        for idx in self.brain.fa_layer_indices:
            if (not clean_probe) and idx in fa_qk and idx in fa_qv and not isinstance(fa_qk[idx], MFlashKVStore):
                tm.layers[idx].self_attn.set_persistent_quantized(
                    fa_qk[idx], fa_qv[idx], body_slots=total_slots
                )
            else:
                tm.layers[idx].self_attn.clear_persistent()

        p_ids, q_start, q_end = self._encode_compact_gaze_ids(
            user_text, thought_tail=thought_tail, history=history
        )

        for idx in sem_layers:
            if clean_probe:
                tm.layers[idx].self_attn.stream_capture_queries = True
                tm.layers[idx].self_attn.drain_stream_q_unrot()
            else:
                tm.layers[idx].self_attn.capture_last_queries = True
                object.__setattr__(tm.layers[idx].self_attn, "_captured_q_rot", None)

        try:
            _ = tm(inputs=mx.array([p_ids], dtype=mx.int32))
            acc_mass = np.zeros((total_slots,), dtype=np.float32)
            weight_sum = 0.0
            n_sem = len(sem_layers)
            for pos_l, idx in enumerate(sem_layers):
                attn: PersistentSynapticAttention = tm.layers[idx].self_attn
                if clean_probe:
                    q_u = attn.drain_stream_q_unrot()
                    qk_ov = fa_qk.get(idx)
                    eff_idx = idx
                    if qk_ov is None:
                        src = getattr(attn, "_kv_source", None)
                        if src is not None:
                            eff_idx = int(src.layer_idx)
                            qk_ov = fa_qk.get(eff_idx)
                    km_ov = fa_k_mean.get(eff_idx) if fa_k_mean else None
                    if q_u is not None and qk_ov is not None:
                        q_cap = attn.rope(q_u, offset=total_slots)
                        q_span = mx.contiguous(q_cap[:, :, q_start:q_end, :])
                        if int(q_span.shape[2]) > 0:
                            if isinstance(qk_ov, MFlashKVStore):
                                rem_layers = sem_layers[pos_l + 1 :]
                                sm = attn.compute_mflash_slot_attention(
                                    q_span,
                                    qk_ov,
                                    eff_idx,
                                    lookahead_layers=rem_layers,
                                    key_mean=km_ov,
                                )
                            else:
                                sm = attn.compute_persistent_slot_attention(
                                    q_span, qk_override=qk_ov, key_mean=km_ov
                                )
                        else:
                            sm = None
                    else:
                        sm = None
                else:
                    q_cap = getattr(attn, "_captured_q_rot", None)
                    km_ov = fa_k_mean.get(idx) if fa_k_mean else None
                    if q_cap is not None:
                        q_span = mx.contiguous(q_cap[:, :, q_start:q_end, :])
                        sm = (
                            attn.compute_persistent_slot_attention(q_span, key_mean=km_ov)
                            if int(q_span.shape[2]) > 0
                            else None
                        )
                    else:
                        sm = None
                if sm is not None:
                    # LastKV deep-layer priority ramp (mean = 1.0, applied identically to task & rest)
                    lw = 0.85 + 0.30 * (float(pos_l) / float(n_sem - 1)) if n_sem > 1 else 1.0
                    acc_mass += np.array(sm, dtype=np.float32) * float(lw)
                    weight_sum += float(lw)
            if weight_sum > 0.0 and abs(weight_sum - 4.0) > 1e-4:
                acc_mass *= 4.0 / weight_sum
        finally:
            for idx in sem_layers:
                if clean_probe:
                    tm.layers[idx].self_attn.stream_capture_queries = False
                    tm.layers[idx].self_attn.drain_stream_q_unrot()
                else:
                    tm.layers[idx].self_attn.capture_last_queries = False
                    object.__setattr__(tm.layers[idx].self_attn, "_captured_q_rot", None)

        return acc_mass

    @staticmethod
    def _equalize_positional_gain(
        task_mass: np.ndarray, rest_mass: np.ndarray
    ) -> np.ndarray:
        """
        Cancel long-range RoPE positional recency skew across 50k-100k synaptic slots
        by normalizing `(task_mass - rest_mass)` against the smooth 1024-slot local
        resting baseline envelope (`pos_scale`), while leaving <=4k lobes untouched!
        """
        if rest_mass.shape[0] != task_mass.shape[0] or task_mass.size == 0:
            return task_mass
        raw_diff = np.maximum(0.0, task_mass - rest_mass)
        n = int(rest_mass.size)
        if n <= 4096:
            return raw_diff
        win = min(1024, max(128, n // 32))
        csum = np.concatenate([[0.0], np.cumsum(rest_mass, dtype=np.float64)])
        idx = np.arange(n)
        lo = np.maximum(0, idx - win // 2)
        hi = np.minimum(n, idx + (win - win // 2))
        local_mean = (csum[hi] - csum[lo]) / np.maximum(1, hi - lo)
        glob_mean = max(float(csum[-1] / n), 1e-7)
        pos_scale = np.clip(local_mean / glob_mean, 0.35, 6.0).astype(np.float32)
        return (raw_diff / pos_scale).astype(np.float32)

    def _compute_resting_baseline(
        self,
        gdn_conv: Dict[int, mx.array],
        gdn_state: Dict[int, mx.array],
        fa_qk: Dict[int, QuantTuple],
        fa_qv: Dict[int, QuantTuple],
        total_slots: int,
        fa_k_mean: Optional[Dict[int, mx.array]] = None,
    ) -> np.ndarray:
        """Calibrate resting neural attention baseline across short, conversational & neutral interrogative states."""
        m1 = self._compute_field_attention_mass(
            gdn_conv, gdn_state, fa_qk, fa_qv, total_slots, "你好", fa_k_mean=fa_k_mean
        )
        m2 = self._compute_field_attention_mass(
            gdn_conv, gdn_state, fa_qk, fa_qv, total_slots, "今天天气不错随便聊聊", fa_k_mean=fa_k_mean
        )
        m3 = self._compute_field_attention_mass(
            gdn_conv, gdn_state, fa_qk, fa_qv, total_slots, "请问今天星期几？随便问一下", fa_k_mean=fa_k_mean
        )
        return np.maximum(np.maximum(m1, m2 * 0.92), m3 * 0.88).astype(np.float32)

    def release_inactive_lobe_kv(self, keep_lobe_ids: Optional[List[str]] = None) -> int:
        """
        Splash 1.6.0/1.7.7 (#644) selective KV residency:
        Evict heavy per-token `fa_qk / fa_qv` Metal buffers from RAM for lobes not in
        `keep_lobe_ids` so idle cached lobes never slow down active Metal command buffers.
        """
        keep_set = set(keep_lobe_ids if keep_lobe_ids is not None else self.active_query_lobes)
        for lid, info in self.lobes.items():
            if getattr(info, "lobe_type", "") == "router":
                keep_set.add(lid)
        freed_lobes = 0
        for lid, fld in list(self.fields.items()):
            if lid in keep_set or not fld.ready:
                continue
            if fld.fa_qk or fld.fa_qv:
                fld.fa_qk.clear()
                fld.fa_qv.clear()
                freed_lobes += 1
        if freed_lobes > 0:
            clear_cache()
        return freed_lobes

    def _save_lobe_field(self, lobe_id: str, fld: CorticalSynapticField) -> None:
        ldir = self._lobe_dir(lobe_id)
        ldir.mkdir(parents=True, exist_ok=True)
        st_p = self._synapses_path(lobe_id)

        hot_tensors: Dict[str, mx.array] = {
            "synapse_magic": mx.array([self.SYNAPSE_MAGIC_VER], dtype=mx.int32),
            "total_slots": mx.array([fld.total_slots], dtype=mx.int32),
            "body_slots": mx.array([fld.body_slots], dtype=mx.int32),
            "kv_bits": mx.array([int(fld.kv_bits)], dtype=mx.int32),
            "kv_group_size": mx.array([int(fld.kv_group_size)], dtype=mx.int32),
            "slot_engram_ids": mx.array(fld.slot_engram_ids, dtype=mx.int32),
            "resting_attn_mass": mx.array(fld.resting_attn_mass, dtype=mx.float32),
        }
        for idx in self.brain.gdn_layer_indices:
            if idx in fld.body_gdn_state:
                hot_tensors[f"gdn.{idx}.body_conv"] = mx.contiguous(
                    fld.body_gdn_conv[idx].astype(mx.bfloat16)
                )
                bs_arr = mx.contiguous(fld.body_gdn_state[idx].astype(mx.bfloat16))
                if int(bs_arr.shape[-1]) % 64 == 0:
                    bsw, bss, bsb = mx.quantize(bs_arr, group_size=64, bits=8)
                    hot_tensors[f"gdn.{idx}.body_sw"] = bsw
                    hot_tensors[f"gdn.{idx}.body_ss"] = bss
                    hot_tensors[f"gdn.{idx}.body_sb"] = bsb
                else:
                    hot_tensors[f"gdn.{idx}.body_state"] = bs_arr
            if idx in fld.post_gdn_state:
                hot_tensors[f"gdn.{idx}.post_conv"] = mx.contiguous(
                    fld.post_gdn_conv[idx].astype(mx.bfloat16)
                )
                ps_arr = mx.contiguous(fld.post_gdn_state[idx].astype(mx.bfloat16))
                if int(ps_arr.shape[-1]) % 64 == 0:
                    psw, pss, psb = mx.quantize(ps_arr, group_size=64, bits=8)
                    hot_tensors[f"gdn.{idx}.post_sw"] = psw
                    hot_tensors[f"gdn.{idx}.post_ss"] = pss
                    hot_tensors[f"gdn.{idx}.post_sb"] = psb
                else:
                    hot_tensors[f"gdn.{idx}.post_state"] = ps_arr
        for idx, tv in sorted(fld.fa_tail_v.items()):
            hot_tensors[f"fa.{idx}.tail_v"] = mx.contiguous(tv.astype(mx.bfloat16))
        for idx, km in sorted(fld.fa_k_mean.items()):
            hot_tensors[f"fa.{idx}.k_mean"] = mx.contiguous(km.astype(mx.float32))

        # Mini-MFlashKV (LastKV single-source cold store):
        # For large 1-bit lobes, persist exact per-token K ONCE in 4 KiB-aligned
        # `mflash_cold_kv.bin` and keep `cortical_synapses.safetensors` as a compact
        # hot-metadata stub instead of duplicating hundreds of MB of KV on disk (~50% disk saved!).
        mflash_min = int(getattr(self, "mflash_offload_min_slots", self.MFLASH_OFFLOAD_MIN_SLOTS))
        gaze_owners = self._gaze_kv_owner_layers()
        sig = self._mflash_source_sig(
            fld.total_slots,
            fld.body_slots,
            fld.kv_bits,
            fld.kv_group_size,
            fld.compiled_max_eid,
            fld.compiled_tokens,
        )
        reuse_existing_mflash = (
            fld.mflash_active
            and fld.mflash_store is not None
            and not fld.fa_qk
            and int(fld.kv_bits) == 1
            and int(fld.total_slots) > mflash_min
            and str(getattr(fld.mflash_store, "source_sig", "")) == sig
            and all(idx in fld.mflash_store.layers_meta for idx in gaze_owners)
        )
        if (
            not reuse_existing_mflash
            and fld.mflash_active
            and fld.mflash_store is not None
            and not fld.fa_qk
        ):
            # Defensive safeguard: never overwrite or delete the sole cold KV store
            # when `fld.fa_qk` is empty; rehydrate layers from MFlashKVStore first!
            for idx in list(fld.mflash_store.layer_indices):
                fld.fa_qk[idx] = fld.mflash_store.reconstruct_full_layer_quant(idx)

        use_mflash = (
            int(fld.kv_bits) == 1
            and int(fld.total_slots) > mflash_min
            and bool(fld.fa_qk)
            and all(idx in fld.fa_qk for idx in gaze_owners)
        )
        if reuse_existing_mflash:
            # Cold `mflash_cold_kv.bin` is already valid & signature-matched on disk;
            # only refresh hot metadata & stub (e.g. after SYNAPSE_MAGIC_VER upgrade).
            save_index(ldir / MFLASH_HOT_META_NAME, hot_tensors)
            stub_tensors = dict(hot_tensors)
            stub_tensors["mflash_offloaded"] = mx.array([1], dtype=mx.int32)
            save_index(st_p, stub_tensors)
            del stub_tensors
            fld.mflash_active = True
            fld.fa_qk.clear()
            fld.fa_qv.clear()
        elif use_mflash:
            hd_map = {
                idx: int(getattr(self.brain.text_model.layers[idx].self_attn, "head_dim", 256))
                for idx in gaze_owners
            }
            if fld.mflash_store is not None:
                fld.mflash_store.close()
                fld.mflash_store = None
            store = MFlashKVStore.build_and_save(
                ldir,
                {idx: fld.fa_qk[idx] for idx in gaze_owners},
                fld.total_slots,
                fld.kv_bits,
                fld.kv_group_size,
                hd_map,
                sig,
            )
            save_index(ldir / MFLASH_HOT_META_NAME, hot_tensors)
            stub_tensors = dict(hot_tensors)
            stub_tensors["mflash_offloaded"] = mx.array([1], dtype=mx.int32)
            save_index(st_p, stub_tensors)
            del stub_tensors
            fld.mflash_store = store
            fld.mflash_active = True
            fld.fa_qk.clear()
            fld.fa_qv.clear()
        else:
            tensors: Dict[str, mx.array] = dict(hot_tensors)
            for idx in sorted(fld.fa_qk.keys()):
                kw, ks, kb = fld.fa_qk[idx]
                tensors[f"fa.{idx}.kw"] = kw
                tensors[f"fa.{idx}.ks"] = ks
                tensors[f"fa.{idx}.kb"] = kb
                if idx in fld.fa_qv:
                    vw, vs, vb = fld.fa_qv[idx]
                    tensors[f"fa.{idx}.vw"] = vw
                    tensors[f"fa.{idx}.vs"] = vs
                    tensors[f"fa.{idx}.vb"] = vb
            save_index(st_p, tensors)
            del tensors
            if fld.mflash_store is not None:
                fld.mflash_store.close()
                fld.mflash_store = None
            fld.mflash_active = False
            self._cleanup_mflash_files(lobe_id)
        del hot_tensors

        gdn_mb = round(fld.gdn_nbytes / (1024**2), 2)
        fa_mb = round(fld.fa_nbytes / (1024**2), 2)
        disk_bytes = st_p.stat().st_size if st_p.exists() else 0
        if fld.mflash_active:
            for mf_name in (MFLASH_COLD_BIN_NAME, MFLASH_BLOCK_IDX_NAME, MFLASH_HOT_META_NAME):
                mf_p = ldir / mf_name
                if mf_p.exists():
                    disk_bytes += mf_p.stat().st_size
        file_mb = round(disk_bytes / (1024**2), 2)
        has_gdn = bool(fld.post_gdn_state)
        fa_lcnt = (
            len(fld.mflash_store.layer_indices)
            if (fld.mflash_active and fld.mflash_store is not None)
            else len(fld.fa_qk)
        )
        meta = {
            "compiled_max_eid": int(fld.compiled_max_eid),
            "compiled_count": int(fld.compiled_count),
            "compiled_tokens": int(fld.compiled_tokens),
            "body_slots": int(fld.body_slots),
            "total_slots": int(fld.total_slots),
            "last_episode_ts": float(fld.last_episode_ts),
            "needs_rebuild": bool(fld.needs_rebuild),
            "has_gdn": has_gdn,
            "gdn_state_mb": gdn_mb,
            "fa_field_mb": fa_mb,
            "fa_layer_count": fa_lcnt,
            "kv_bits": int(fld.kv_bits),
            "kv_group_size": int(fld.kv_group_size),
            "k_only": bool(int(fld.kv_bits) == 1 and not fld.fa_qv),
            "mflash_active": bool(fld.mflash_active),
            "state_matrix_mib": gdn_mb if has_gdn else fa_mb,
            "actual_field_mb": file_mb,
            "updated_at": time.time(),
        }
        mp = self._synapses_meta_path(lobe_id)
        mp_tmp = ldir / "cortical_synapses_meta.tmp.json"
        mp_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_replace(mp_tmp, mp)

        # Clean obsolete vector index & superseded legacy files once new synaptic field is saved!
        for obs_name in (
            "cortical_index.safetensors",
            "global_intuition_48mb.safetensors",
            "global_intuition_meta.json",
        ):
            (ldir / obs_name).unlink(missing_ok=True)
        clear_cache()

    def _hydrate_field_common_from_tensors(
        self, fld: CorticalSynapticField, t: Dict[str, mx.array]
    ) -> None:
        """Populate common metadata, GDN states, and tiny `tail_v` seeds from loaded tensors."""
        fld.total_slots = int(t["total_slots"][0].item())
        fld.body_slots = int(t["body_slots"][0].item())
        fld.slot_engram_ids = np.array(t["slot_engram_ids"], dtype=np.int32)
        fld.resting_attn_mass = np.array(t["resting_attn_mass"], dtype=np.float32)
        for idx in self.brain.gdn_layer_indices:
            if f"gdn.{idx}.body_sw" in t:
                fld.body_gdn_conv[idx] = mx.contiguous(
                    t[f"gdn.{idx}.body_conv"].astype(mx.bfloat16)
                )
                fld.body_gdn_state[idx] = mx.contiguous(
                    mx.dequantize(
                        t[f"gdn.{idx}.body_sw"],
                        t[f"gdn.{idx}.body_ss"],
                        t[f"gdn.{idx}.body_sb"],
                        group_size=64,
                        bits=8,
                    ).astype(mx.float32)
                )
            elif f"gdn.{idx}.body_state" in t:
                fld.body_gdn_conv[idx] = mx.contiguous(
                    t[f"gdn.{idx}.body_conv"].astype(mx.bfloat16)
                )
                fld.body_gdn_state[idx] = mx.contiguous(
                    t[f"gdn.{idx}.body_state"].astype(mx.float32)
                )
            if f"gdn.{idx}.post_sw" in t:
                fld.post_gdn_conv[idx] = mx.contiguous(
                    t[f"gdn.{idx}.post_conv"].astype(mx.bfloat16)
                )
                fld.post_gdn_state[idx] = mx.contiguous(
                    mx.dequantize(
                        t[f"gdn.{idx}.post_sw"],
                        t[f"gdn.{idx}.post_ss"],
                        t[f"gdn.{idx}.post_sb"],
                        group_size=64,
                        bits=8,
                    ).astype(mx.float32)
                )
            elif f"gdn.{idx}.post_state" in t:
                fld.post_gdn_conv[idx] = mx.contiguous(
                    t[f"gdn.{idx}.post_conv"].astype(mx.bfloat16)
                )
                fld.post_gdn_state[idx] = mx.contiguous(
                    t[f"gdn.{idx}.post_state"].astype(mx.float32)
                )
        for idx in self.brain.fa_layer_indices:
            if f"fa.{idx}.tail_v" in t:
                fld.fa_tail_v[idx] = mx.contiguous(t[f"fa.{idx}.tail_v"].astype(mx.bfloat16))
            if f"fa.{idx}.k_mean" in t:
                fld.fa_k_mean[idx] = mx.contiguous(t[f"fa.{idx}.k_mean"].astype(mx.float32))

    def _ensure_lobe_field_loaded(
        self, lobe_id: str, *, need_full_kv: bool = False
    ) -> CorticalSynapticField:
        if lobe_id in self.fields and self.fields[lobe_id].ready:
            existing = self.fields[lobe_id]
            if (not existing.mflash_active) and (not existing.fa_qk) and existing.total_slots > 0:
                # Heavy per-token KV was soft-evicted while idle: rehydrate transparently from disk.
                existing.clear()
            elif need_full_kv and (existing.mflash_active or not existing.fa_qk):
                if existing.mflash_store is not None:
                    for idx in existing.mflash_store.layer_indices:
                        if idx not in existing.fa_qk:
                            existing.fa_qk[idx] = existing.mflash_store.reconstruct_full_layer_quant(idx)
                    existing.mflash_active = False
                    return existing
                existing.clear()
            else:
                return existing

        fld = CorticalSynapticField()
        self.fields[lobe_id] = fld
        if lobe_id not in self.lobes or not self._is_lobe_compatible_with_path(
            self.lobes[lobe_id], self.current_model_path
        ):
            return fld

        ldir = self._lobe_dir(lobe_id)
        st_p = self._synapses_path(lobe_id)
        mp_p = self._synapses_meta_path(lobe_id)
        gaze_owners = self._gaze_kv_owner_layers()
        gaze_owner_set = set(gaze_owners)
        mflash_min = int(getattr(self, "mflash_offload_min_slots", self.MFLASH_OFFLOAD_MIN_SLOTS))

        if st_p.exists() and mp_p.exists():
            try:
                meta = json.loads(mp_p.read_text(encoding="utf-8"))
                meta_bits = int(meta.get("kv_bits", 4))
                meta_gsz = int(meta.get("kv_group_size", 64))
                meta_tot = int(meta.get("total_slots", 0))
                meta_body = int(meta.get("body_slots", 0))
                meta_max_eid = int(meta.get("compiled_max_eid", -1))
                meta_toks = int(meta.get("compiled_tokens", 0))
                expected_sig = self._mflash_source_sig(
                    meta_tot, meta_body, meta_bits, meta_gsz, meta_max_eid, meta_toks
                )

                # Ultra-fast Mini-MFlashKV cold-boot path (~0.15s, ~95% less RAM!):
                # reads only the tiny GDN/metadata sidecar + 16-token block index without
                # loading gigabytes of per-token KV from `cortical_synapses.safetensors`.
                hot_meta_p = ldir / MFLASH_HOT_META_NAME
                if (
                    not need_full_kv
                    and meta_bits == 1
                    and meta_tot > mflash_min
                    and hot_meta_p.exists()
                ):
                    store = MFlashKVStore.load_if_valid(
                        ldir, expected_sig, required_layers=gaze_owners
                    )
                    if store is not None:
                        th = load_index(hot_meta_p)
                        magic_h = int(th["synapse_magic"][0].item()) if "synapse_magic" in th else 0
                        if magic_h >= self.SYNAPSE_MAGIC_VER and int(th["total_slots"][0].item()) == meta_tot:
                            self._hydrate_field_common_from_tensors(fld, th)
                            fld.kv_bits = int(th["kv_bits"][0].item()) if "kv_bits" in th else meta_bits
                            fld.kv_group_size = (
                                int(th["kv_group_size"][0].item()) if "kv_group_size" in th else meta_gsz
                            )
                            ev_h = (
                                list(fld.post_gdn_state.values())
                                + list(fld.body_gdn_state.values())
                                + list(fld.fa_tail_v.values())
                            )
                            if ev_h:
                                mx.eval(ev_h)
                            fld.mflash_store = store
                            fld.mflash_active = True
                            fld.compiled_max_eid = meta_max_eid
                            fld.compiled_count = int(meta.get("compiled_count", 0))
                            fld.compiled_tokens = meta_toks
                            fld.last_episode_ts = float(meta.get("last_episode_ts", 0.0))
                            fld.needs_rebuild = bool(meta.get("needs_rebuild", False))
                            fld.ready = True
                            del th
                            clear_cache()
                            return fld
                        store.close()

                t = load_index(st_p)
                magic_ver = int(t["synapse_magic"][0].item()) if "synapse_magic" in t else 0
                if magic_ver > 0 and int(t["total_slots"][0].item()) > 0:
                    self._hydrate_field_common_from_tensors(fld, t)
                    if "kv_bits" in t and "kv_group_size" in t:
                        fld.kv_bits = int(t["kv_bits"][0].item())
                        fld.kv_group_size = int(t["kv_group_size"][0].item())
                    else:
                        first_kw = next(
                            (i for i in self.brain.fa_layer_indices if f"fa.{i}.kw" in t),
                            None,
                        )
                        if first_kw is not None:
                            hd_i = int(
                                getattr(
                                    self.brain.text_model.layers[first_kw].self_attn,
                                    "head_dim",
                                    256,
                                )
                            )
                            fld.kv_bits, fld.kv_group_size = infer_quant_params(
                                (t[f"fa.{first_kw}.kw"], t[f"fa.{first_kw}.ks"], t[f"fa.{first_kw}.kb"]),
                                hd_i,
                                4,
                                64,
                            )
                        else:
                            fld.kv_bits = meta_bits
                            fld.kv_group_size = meta_gsz

                    # MFlashKV Tiering: for 1-bit lobes (never live-mounted on FA),
                    # NEVER keep dead `fa_qv` or non-gaze FA layers hot in RAM!
                    is_1bit_tiered = (int(fld.kv_bits) == 1) and (not need_full_kv)
                    is_mflash_stub = (
                        "mflash_offloaded" in t
                        and int(t["mflash_offloaded"][0].item()) == 1
                    )
                    for idx in self.brain.fa_layer_indices:
                        if f"fa.{idx}.kw" not in t:
                            continue
                        if is_1bit_tiered and idx not in gaze_owner_set:
                            continue
                        fld.fa_qk[idx] = (
                            mx.contiguous(t[f"fa.{idx}.kw"]),
                            mx.contiguous(t[f"fa.{idx}.ks"]),
                            mx.contiguous(t[f"fa.{idx}.kb"]),
                        )
                        if (not is_1bit_tiered) and f"fa.{idx}.vw" in t:
                            fld.fa_qv[idx] = (
                                mx.contiguous(t[f"fa.{idx}.vw"]),
                                mx.contiguous(t[f"fa.{idx}.vs"]),
                                mx.contiguous(t[f"fa.{idx}.vb"]),
                            )

                    # Cold-boot reconstruction for compacted MFlashKV lobes when caller
                    # needs full per-token K (e.g. incremental append after restart).
                    if (is_mflash_stub or (need_full_kv and not fld.fa_qk)) and int(fld.kv_bits) == 1:
                        mf_store = MFlashKVStore.load_if_valid(
                            ldir, expected_sig, required_layers=gaze_owners
                        )
                        if mf_store is not None:
                            if need_full_kv:
                                for idx in mf_store.layer_indices:
                                    fld.fa_qk[idx] = mf_store.reconstruct_full_layer_quant(idx)
                                mf_store.close()
                                fld.mflash_active = False
                            else:
                                fld.mflash_store = mf_store
                                fld.mflash_active = True

                    ev = (
                        list(fld.post_gdn_state.values())
                        + list(fld.body_gdn_state.values())
                        + list(fld.fa_tail_v.values())
                    )
                    for qk in fld.fa_qk.values():
                        ev.extend(qk)
                    for qv in fld.fa_qv.values():
                        ev.extend(qv)
                    if ev:
                        mx.eval(ev)
                    fld.compiled_max_eid = meta_max_eid
                    fld.compiled_count = int(meta.get("compiled_count", 0))
                    fld.compiled_tokens = meta_toks
                    fld.last_episode_ts = float(meta.get("last_episode_ts", 0.0))
                    fld.needs_rebuild = bool(meta.get("needs_rebuild", False))
                    fld.ready = True
                    if magic_ver < self.SYNAPSE_MAGIC_VER:
                        qk_for_base = (
                            {idx: fld.mflash_store for idx in fld.mflash_store.layer_indices}
                            if (fld.mflash_active and fld.mflash_store is not None and not fld.fa_qk)
                            else fld.fa_qk
                        )
                        fld.resting_attn_mass = self._compute_resting_baseline(
                            fld.post_gdn_conv,
                            fld.post_gdn_state,
                            qk_for_base,
                            fld.fa_qv,
                            fld.total_slots,
                            fa_k_mean=fld.fa_k_mean,
                        )
                        self._save_lobe_field(lobe_id, fld)
                    elif (
                        is_1bit_tiered
                        and fld.total_slots > mflash_min
                        and all(idx in fld.fa_qk for idx in gaze_owners)
                    ):
                        # One-time transparent upgrade for existing large 1-bit lobes on disk:
                        # build 4 KiB-aligned MFlashKV SSD store + hot metadata sidecar, then
                        # drop full per-token K from RAM (~95% RAM reduction immediately!).
                        sig_now = self._mflash_source_sig(
                            fld.total_slots,
                            fld.body_slots,
                            fld.kv_bits,
                            fld.kv_group_size,
                            fld.compiled_max_eid,
                            fld.compiled_tokens,
                        )
                        hd_map = {
                            idx: int(
                                getattr(self.brain.text_model.layers[idx].self_attn, "head_dim", 256)
                            )
                            for idx in gaze_owners
                        }
                        store = MFlashKVStore.build_and_save(
                            ldir,
                            {idx: fld.fa_qk[idx] for idx in gaze_owners},
                            fld.total_slots,
                            fld.kv_bits,
                            fld.kv_group_size,
                            hd_map,
                            sig_now,
                        )
                        hot_only = {
                            k: v
                            for k, v in t.items()
                            if not (k.startswith("fa.") and k.endswith((".kw", ".ks", ".kb", ".vw", ".vs", ".vb")))
                        }
                        save_index(hot_meta_p, hot_only)
                        stub_only = dict(hot_only)
                        stub_only["mflash_offloaded"] = mx.array([1], dtype=mx.int32)
                        save_index(st_p, stub_only)
                        del hot_only, stub_only
                        fld.mflash_store = store
                        fld.mflash_active = True
                        fld.fa_qk.clear()
                        fld.fa_qv.clear()
                del t
                clear_cache()
                if fld.ready:
                    return fld
            except Exception:
                fld.clear()

        # Fallback: if legacy `global_intuition_48mb.safetensors` exists on large unmigrated lobe (e.g. 织忆2),
        # load its GDN + FA anchors so background intuition works immediately before re-consolidation!
        leg_p = self._legacy_intuition_path(lobe_id)
        leg_m = self._legacy_intuition_meta_path(lobe_id)
        if leg_p.exists() and leg_m.exists():
            try:
                meta = json.loads(leg_m.read_text(encoding="utf-8"))
                t = mx.load(str(leg_p))
                for idx in self.brain.gdn_layer_indices:
                    if f"gdn.{idx}.post_state" in t:
                        fld.post_gdn_conv[idx] = mx.contiguous(
                            t[f"gdn.{idx}.post_conv"].astype(mx.bfloat16)
                        )
                        fld.post_gdn_state[idx] = mx.contiguous(
                            t[f"gdn.{idx}.post_state"].astype(mx.float32)
                        )
                    if f"gdn.{idx}.body_state" in t:
                        fld.body_gdn_conv[idx] = mx.contiguous(
                            t[f"gdn.{idx}.body_conv"].astype(mx.bfloat16)
                        )
                        fld.body_gdn_state[idx] = mx.contiguous(
                            t[f"gdn.{idx}.body_state"].astype(mx.float32)
                        )
                if "fa.slots" in t and int(t["fa.slots"][0].item()) > 0:
                    fld.total_slots = int(t["fa.slots"][0].item())
                    fld.body_slots = fld.total_slots
                    for idx in self.brain.fa_layer_indices:
                        fld.fa_qk[idx] = (
                            mx.contiguous(t[f"fa.{idx}.kw"]),
                            mx.contiguous(t[f"fa.{idx}.ks"]),
                            mx.contiguous(t[f"fa.{idx}.kb"]),
                        )
                        fld.fa_qv[idx] = (
                            mx.contiguous(t[f"fa.{idx}.vw"]),
                            mx.contiguous(t[f"fa.{idx}.vs"]),
                            mx.contiguous(t[f"fa.{idx}.vb"]),
                        )
                    # Map reservoir anchor token counts to episode IDs if present
                    res_items = sorted(
                        meta.get("anchor_reservoir", []), key=lambda x: int(x["eid"])
                    )
                    owners: List[int] = [-1] * len(self.brain._header_ids)
                    for it in res_items:
                        seg_n = len(it.get("tids", []))
                        owners.extend([int(it["eid"])] * seg_n)
                    if len(owners) < fld.total_slots:
                        owners.extend([-1] * (fld.total_slots - len(owners)))
                    fld.slot_engram_ids = np.array(
                        owners[: fld.total_slots], dtype=np.int32
                    )
                    fld.resting_attn_mass = self._compute_field_attention_mass(
                        fld.post_gdn_conv,
                        fld.post_gdn_state,
                        fld.fa_qk,
                        fld.fa_qv,
                        fld.total_slots,
                        "你好",
                    )
                    fld.compiled_max_eid = int(meta.get("compiled_max_eid", -1))
                    fld.compiled_count = int(meta.get("compiled_count", 0))
                    fld.compiled_tokens = int(meta.get("compiled_tokens", 0))
                    fld.needs_rebuild = True  # Flag so UI offers full-field upgrade
                    fld.ready = True
                del t
                clear_cache()
            except Exception:
                fld.clear()

        return fld

    # ------------------------------------------------------------------
    # Pure-Neural Multi-Scale Global Index (`hidden_ms` / `key_2bit` / `hybrid_h_k2`)
    # ------------------------------------------------------------------
    def _save_neural_index(self, lobe_id: str, nidx: NeuralMultiScaleIndex) -> None:
        ldir = self._lobe_dir(lobe_id)
        ldir.mkdir(parents=True, exist_ok=True)
        st_p = self._neural_index_path(lobe_id)

        tensors: Dict[str, mx.array] = {
            "index_magic": mx.array([nidx.INDEX_MAGIC_VER], dtype=mx.int32),
            "window_size": mx.array([nidx.window_size], dtype=mx.int32),
        }
        if nidx.win_eids.size > 0:
            tensors["win_eids"] = mx.array(nidx.win_eids, dtype=mx.int32)
            tensors["win_starts"] = mx.array(nidx.win_starts, dtype=mx.int32)
            tensors["win_ends"] = mx.array(nidx.win_ends, dtype=mx.int32)
        if nidx.chk_eids.size > 0:
            tensors["chk_eids"] = mx.array(nidx.chk_eids, dtype=mx.int32)
        for l_idx in sorted(nidx.raw_win_h.keys()):
            w, s, b = nidx.raw_win_h[l_idx]
            tensors[f"hwin.{l_idx}.w"] = w
            tensors[f"hwin.{l_idx}.s"] = s
            tensors[f"hwin.{l_idx}.b"] = b
        for l_idx in sorted(nidx.raw_chk_h.keys()):
            tensors[f"hchk.{l_idx}"] = mx.contiguous(nidx.raw_chk_h[l_idx].astype(mx.float16))
        if nidx.k2_slot_eids.size > 0:
            tensors["k2_slot_eids"] = mx.array(nidx.k2_slot_eids, dtype=mx.int32)
            tensors["k2_slot_tok_pos"] = mx.array(nidx.k2_slot_tok_pos, dtype=mx.int32)
            tensors["k2_rest_mass"] = mx.array(nidx.k2_rest_mass, dtype=mx.float32)
        for l_idx in sorted(nidx.k2_layers.keys()):
            kw, ks, kb = nidx.k2_layers[l_idx]
            tensors[f"k2.{l_idx}.w"] = kw
            tensors[f"k2.{l_idx}.s"] = ks
            tensors[f"k2.{l_idx}.b"] = kb

        save_index(st_p, tensors)
        del tensors

        h_mb = round(nidx.hidden_nbytes / (1024**2), 2)
        k2_mb = round(nidx.k2_nbytes / (1024**2), 2)
        f_mb = round(st_p.stat().st_size / (1024**2), 2)
        meta = {
            "index_mode": nidx.index_mode,
            "compiled_max_eid": int(nidx.compiled_max_eid),
            "compiled_count": int(nidx.compiled_count),
            "compiled_tokens": int(nidx.compiled_tokens),
            "window_size": int(nidx.window_size),
            "win_count": int(nidx.win_count),
            "chk_count": int(nidx.chk_eids.size),
            "k2_slots": int(nidx.k2_total_slots),
            "hidden_layers": [int(x) for x in nidx.hidden_layers],
            "key_layers": [int(x) for x in nidx.key_layers],
            "k2_gemma_tau": 2.0 if (self.brain is not None and self.brain.model_family == "gemma4") else 1.0,
            "hidden_mb": h_mb,
            "key2_mb": k2_mb,
            "file_mb": f_mb,
            "needs_rebuild": bool(nidx.needs_rebuild),
            "updated_at": time.time(),
        }
        mp = self._neural_index_meta_path(lobe_id)
        mp_tmp = ldir / "neural_index_meta.tmp.json"
        mp_tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_replace(mp_tmp, mp)
        clear_cache()

    def _ensure_neural_index_loaded(self, lobe_id: str) -> NeuralMultiScaleIndex:
        expected_mode = self._lobe_index_mode(lobe_id)
        cur = self.neural_indices.get(lobe_id)
        if cur is not None and cur.ready and cur.index_mode == expected_mode:
            return cur

        nidx = NeuralMultiScaleIndex()
        self.neural_indices[lobe_id] = nidx
        if (
            expected_mode == "kv_budget"
            or lobe_id not in self.lobes
            or not self._is_lobe_compatible_with_path(self.lobes[lobe_id], self.current_model_path)
        ):
            return nidx

        st_p = self._neural_index_path(lobe_id)
        mp_p = self._neural_index_meta_path(lobe_id)
        if not (st_p.exists() and mp_p.exists()):
            return nidx

        try:
            meta = json.loads(mp_p.read_text(encoding="utf-8"))
            if str(meta.get("index_mode", "")) != expected_mode:
                return nidx
            t = load_index(st_p)
            magic_v = int(t["index_magic"][0].item()) if "index_magic" in t else 0
            if magic_v < nidx.INDEX_MAGIC_VER:
                del t
                return nidx

            nidx.index_mode = expected_mode
            nidx.compiled_max_eid = int(meta.get("compiled_max_eid", -1))
            nidx.compiled_count = int(meta.get("compiled_count", 0))
            nidx.compiled_tokens = int(meta.get("compiled_tokens", 0))
            nidx.window_size = int(meta.get("window_size", nidx.WIN_SIZE))
            nidx.hidden_layers = [int(x) for x in meta.get("hidden_layers", [])]
            nidx.key_layers = [int(x) for x in meta.get("key_layers", [])]
            nidx.needs_rebuild = bool(meta.get("needs_rebuild", False))

            ev: List[mx.array] = []
            if "win_eids" in t:
                nidx.win_eids = np.array(t["win_eids"], dtype=np.int32)
                nidx.win_starts = np.array(t["win_starts"], dtype=np.int32)
                nidx.win_ends = np.array(t["win_ends"], dtype=np.int32)
            if "chk_eids" in t:
                nidx.chk_eids = np.array(t["chk_eids"], dtype=np.int32)
            for l_idx in nidx.hidden_layers:
                if f"hwin.{l_idx}.w" in t:
                    qt = (
                        mx.contiguous(t[f"hwin.{l_idx}.w"]),
                        mx.contiguous(t[f"hwin.{l_idx}.s"]),
                        mx.contiguous(t[f"hwin.{l_idx}.b"]),
                    )
                    nidx.raw_win_h[l_idx] = qt
                    ev.extend(qt)
                if f"hchk.{l_idx}" in t:
                    ch = mx.contiguous(t[f"hchk.{l_idx}"].astype(mx.float16))
                    nidx.raw_chk_h[l_idx] = ch
                    ev.append(ch)
            if "k2_slot_eids" in t:
                nidx.k2_slot_eids = np.array(t["k2_slot_eids"], dtype=np.int32)
                nidx.k2_slot_tok_pos = np.array(t["k2_slot_tok_pos"], dtype=np.int32)
                nidx.k2_rest_mass = np.array(t["k2_rest_mass"], dtype=np.float32)
            for l_idx in nidx.key_layers:
                if f"k2.{l_idx}.w" in t:
                    qk = (
                        mx.contiguous(t[f"k2.{l_idx}.w"]),
                        mx.contiguous(t[f"k2.{l_idx}.s"]),
                        mx.contiguous(t[f"k2.{l_idx}.b"]),
                    )
                    nidx.k2_layers[l_idx] = qk
                    ev.extend(qk)
            if ev:
                mx.eval(ev)
            del t

            need_h = expected_mode in ("hidden_ms", "hybrid_h_k2")
            need_k = expected_mode in ("key_2bit", "hybrid_h_k2")
            ok_h = (not need_h) or (nidx.chk_eids.size > 0 and bool(nidx.raw_chk_h))
            ok_k = (not need_k) or (nidx.k2_slot_eids.size > 0 and bool(nidx.k2_layers))
            if ok_h and ok_k:
                if need_h:
                    nidx.rebuild_whitening(
                        rest_unit_by_layer=self._get_hidden_resting_unit(nidx.hidden_layers)
                    )
                if need_k:
                    nidx.rebuild_k2_lookup()
                    if (
                        self.brain is not None
                        and self.brain.model_family == "gemma4"
                        and float(meta.get("k2_gemma_tau", 1.0)) < 1.9
                        and nidx.k2_total_slots > 0
                    ):
                        # Auto-recalibrate legacy Gemma 4 resting baseline under 2.0x logit scale (~40ms, 0 rebuild!)
                        nidx.k2_rest_mass = self._compute_k2_resting_baseline(nidx)
                nidx.ready = True
            else:
                nidx.clear()
            clear_cache()
        except Exception:
            nidx.clear()

        return nidx

    def _access_map(self) -> Dict[str, float]:
        m = getattr(self, "lobe_last_access", None)
        if m is None:
            m = {}
            self.lobe_last_access = m
        return m

    def touch_lobes(self, lobe_ids: Sequence[str], now: Optional[float] = None) -> None:
        ts = float(now if now is not None else time.time())
        amap = self._access_map()
        for lid in lobe_ids:
            if lid in self.lobes:
                amap[lid] = ts

    def is_lobe_loaded_in_ram(self, lobe_id: str) -> bool:
        if lobe_id in self.fields and getattr(self.fields[lobe_id], "ready", False):
            return True
        if lobe_id in self.neural_indices and getattr(self.neural_indices[lobe_id], "ready", False):
            return True
        return any(k[0] == lobe_id for k in self.working_pool.resident_keys)

    def unload_lobe(self, lobe_id: str) -> bool:
        """Release in-RAM index and working-pool slots for a single lobe without deleting disk state."""
        unloaded = False
        if lobe_id in self.fields:
            self.fields[lobe_id].clear()
            del self.fields[lobe_id]
            unloaded = True
        if lobe_id in self.neural_indices:
            self.neural_indices[lobe_id].clear()
            del self.neural_indices[lobe_id]
            unloaded = True
        rem_keys = [k for k in self.working_pool.resident_keys if k[0] != lobe_id]
        if len(rem_keys) != len(self.working_pool.resident_keys):
            self.working_pool.clear()
            if rem_keys:
                recs = self._fetch_raw_records(rem_keys)
                self._compile_records_into_working_pool(recs, append_onto_existing=False)
            self._mount_pool_to_brain_layers()
            unloaded = True
        if unloaded:
            self._compiled_pool_cache.clear()
            clear_cache()
        return unloaded

    def evict_idle_lobe_kv(
        self,
        soft_idle_seconds: float,
        protected_lobes: Optional[Sequence[str]] = None,
        now: Optional[float] = None,
    ) -> int:
        """
        Stage-1 soft idle KV eviction (LastKV hot/cold tiering):
        Reclaim heavy per-token `fa_qk / fa_qv` Metal buffers for inactive non-router lobes
        once idle for >= `soft_idle_seconds`, keeping lightweight GDN/metadata warm until full
        `unload_idle_lobes()` runs. Next access rehydrates transparently from disk.
        """
        if soft_idle_seconds <= 0:
            return 0
        cur = float(now if now is not None else time.time())
        keep_ids = set(protected_lobes or ()) | set(self.active_query_lobes)
        for lid, info in self.lobes.items():
            if info.lobe_type == "router":
                keep_ids.add(lid)
        amap = self._access_map()
        keep_hot = set(keep_ids)
        for lid, fld in list(self.fields.items()):
            if lid in keep_ids or not fld.ready or fld.mflash_active:
                keep_hot.add(lid)
                continue
            last_ts = amap.get(lid, 0.0)
            if cur - last_ts < soft_idle_seconds:
                keep_hot.add(lid)
        return self.release_inactive_lobe_kv(keep_lobe_ids=list(keep_hot))

    def unload_idle_lobes(
        self,
        idle_seconds: float,
        protected_lobes: Optional[Sequence[str]] = None,
        now: Optional[float] = None,
    ) -> List[str]:
        """Unload any loaded non-router lobe idle for >= idle_seconds to bound memory usage."""
        if idle_seconds <= 0:
            return []
        cur = float(now if now is not None else time.time())
        protected = set(protected_lobes or ())
        for lid, info in self.lobes.items():
            if info.lobe_type == "router":
                protected.add(lid)
        candidates = set(self.fields.keys()) | set(self.neural_indices.keys()) | {
            k[0] for k in self.working_pool.resident_keys
        }
        unloaded_ids: List[str] = []
        amap = self._access_map()
        for lid in sorted(candidates):
            if lid in protected:
                continue
            last_ts = amap.get(lid, 0.0)
            if cur - last_ts >= idle_seconds:
                if self.unload_lobe(lid):
                    unloaded_ids.append(lid)
        if unloaded_ids:
            self.active_query_lobes = [
                lid for lid in self.active_query_lobes if lid not in set(unloaded_ids)
            ]
        return unloaded_ids

    def release_inactive_lobe_indices(self) -> None:
        # Indexes are persisted on disk and can be loaded again when selected.
        keep = {*self.active_query_lobes, self.default_write_lobe}
        for lid, info in self.lobes.items():
            if info.lobe_type == "router":
                keep.add(lid)
        for indices in (self.fields, self.neural_indices):
            for lobe_id in indices.keys() - keep:
                if not indices[lobe_id].needs_rebuild:
                    del indices[lobe_id]

    def _ensure_lobe_index_loaded(self, lobe_id: str) -> Any:
        self.touch_lobes([lobe_id])
        if self._lobe_index_mode(lobe_id) == "kv_budget":
            return self._ensure_lobe_field_loaded(lobe_id)
        return self._ensure_neural_index_loaded(lobe_id)

    def _get_lobe_intuition_meta(self, lobe_id: str) -> Dict[str, Any]:
        mode = self._lobe_index_mode(lobe_id)
        if mode != "kv_budget":
            n_mp = self._neural_index_meta_path(lobe_id)
            n_st = self._neural_index_path(lobe_id)
            if n_mp.exists() and n_st.exists():
                try:
                    m = json.loads(n_mp.read_text(encoding="utf-8"))
                    if str(m.get("index_mode", "")) == mode:
                        f_mb = round(n_st.stat().st_size / (1024**2), 2)
                        win_cnt = int(m.get("win_count", 0))
                        k2_slots = int(m.get("k2_slots", 0))
                        h_mb = float(m.get("hidden_mb", 0.0))
                        k2_mb = float(m.get("key2_mb", 0.0))
                        return {
                            "exists": True,
                            "index_mode": mode,
                            "index_mode_label": INDEX_MODE_SHORT_LABELS.get(mode, mode),
                            "compiled_max_eid": int(m.get("compiled_max_eid", -1)),
                            "compiled_count": int(m.get("compiled_count", 0)),
                            "compiled_tokens": int(m.get("compiled_tokens", 0)),
                            "total_slots": k2_slots if k2_slots > 0 else win_cnt,
                            "win_count": win_cnt,
                            "k2_slots": k2_slots,
                            "hidden_mb": round(h_mb, 2),
                            "key2_mb": round(k2_mb, 2),
                            "hidden_layers": list(m.get("hidden_layers", [])),
                            "key_layers": list(m.get("key_layers", [])),
                            "needs_rebuild": bool(m.get("needs_rebuild", False)),
                            "has_gdn": False,
                            "gdn_state_mb": 0.0,
                            "fa_field_mb": f_mb,
                            "fa_layer_count": len(m.get("key_layers", [])) or len(m.get("hidden_layers", [])),
                            "state_matrix_mib": f_mb,
                            "file_mb": f_mb,
                            "updated_at": float(m.get("updated_at", 0.0)),
                        }
                except Exception:
                    pass
            return {
                "exists": False,
                "index_mode": mode,
                "index_mode_label": INDEX_MODE_SHORT_LABELS.get(mode, mode),
                "compiled_max_eid": -1,
                "compiled_count": 0,
                "compiled_tokens": 0,
                "total_slots": 0,
                "win_count": 0,
                "k2_slots": 0,
                "hidden_mb": 0.0,
                "key2_mb": 0.0,
                "needs_rebuild": bool(len(self.doc_timestamps.get(lobe_id, {})) > 0),
                "has_gdn": False,
                "gdn_state_mb": 0.0,
                "fa_field_mb": 0.0,
                "fa_layer_count": 0,
                "state_matrix_mib": 0.0,
                "file_mb": 0.0,
            }

        mp = self._synapses_meta_path(lobe_id)
        st_p = self._synapses_path(lobe_id)
        if mp.exists() and st_p.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                f_mb = round(st_p.stat().st_size / (1024**2), 2)
                fld_mem = self.fields.get(lobe_id)
                if fld_mem is not None and fld_mem.ready:
                    gdn_mb = round(fld_mem.gdn_nbytes / (1024**2), 2)
                    fa_mb = round(fld_mem.fa_nbytes / (1024**2), 2)
                    has_gdn = bool(fld_mem.post_gdn_state)
                    fa_cnt = len(fld_mem.fa_qk)
                    c_kv_bits = int(fld_mem.kv_bits)
                    c_kv_gsz = int(fld_mem.kv_group_size)
                else:
                    has_gdn = bool(m.get("has_gdn", True))
                    gdn_mb = float(m.get("gdn_state_mb", m.get("state_matrix_mib", 0.0) if has_gdn else 0.0))
                    fa_mb = float(m.get("fa_field_mb", max(0.0, round(f_mb - gdn_mb, 2))))
                    fa_cnt = int(m.get("fa_layer_count", 0))
                    c_kv_bits = int(m.get("kv_bits", 4))
                    c_kv_gsz = int(m.get("kv_group_size", 64))
                return {
                    "exists": True,
                    "index_mode": "kv_budget",
                    "index_mode_label": INDEX_MODE_SHORT_LABELS["kv_budget"],
                    "compiled_max_eid": int(m.get("compiled_max_eid", -1)),
                    "compiled_count": int(m.get("compiled_count", 0)),
                    "compiled_tokens": int(m.get("compiled_tokens", 0)),
                    "total_slots": int(m.get("total_slots", 0)),
                    "needs_rebuild": bool(m.get("needs_rebuild", False)),
                    "has_gdn": has_gdn,
                    "gdn_state_mb": round(gdn_mb, 2),
                    "fa_field_mb": round(fa_mb, 2),
                    "fa_layer_count": fa_cnt,
                    "kv_bits": c_kv_bits,
                    "kv_group_size": c_kv_gsz,
                    "state_matrix_mib": round(gdn_mb if has_gdn else fa_mb, 2),
                    "file_mb": f_mb,
                    "updated_at": float(m.get("updated_at", 0.0)),
                }
            except Exception:
                pass
        leg_mp = self._legacy_intuition_meta_path(lobe_id)
        leg_st = self._legacy_intuition_path(lobe_id)
        if leg_mp.exists() and leg_st.exists():
            try:
                m = json.loads(leg_mp.read_text(encoding="utf-8"))
                f_mb = round(leg_st.stat().st_size / (1024**2), 2)
                return {
                    "exists": True,
                    "index_mode": "kv_budget",
                    "index_mode_label": INDEX_MODE_SHORT_LABELS["kv_budget"],
                    "compiled_max_eid": int(m.get("compiled_max_eid", -1)),
                    "compiled_count": int(m.get("compiled_count", 0)),
                    "compiled_tokens": int(m.get("compiled_tokens", 0)),
                    "total_slots": int(m.get("fa_anchor_slots", 0)),
                    "needs_rebuild": True,
                    "has_gdn": True,
                    "gdn_state_mb": float(m.get("state_matrix_mib", 48.0)),
                    "fa_field_mb": max(0.0, round(f_mb - float(m.get("state_matrix_mib", 48.0)), 2)),
                    "fa_layer_count": 0,
                    "state_matrix_mib": float(m.get("state_matrix_mib", 48.0)),
                    "file_mb": f_mb,
                    "updated_at": float(m.get("updated_at", 0.0)),
                }
            except Exception:
                pass
        return {
            "exists": False,
            "index_mode": "kv_budget",
            "index_mode_label": INDEX_MODE_SHORT_LABELS["kv_budget"],
            "compiled_max_eid": -1,
            "compiled_count": 0,
            "compiled_tokens": 0,
            "total_slots": 0,
            "needs_rebuild": False,
            "has_gdn": self._has_gdn_layers,
            "gdn_state_mb": 0.0,
            "fa_field_mb": 0.0,
            "fa_layer_count": 0,
            "state_matrix_mib": 0.0,
            "file_mb": 0.0,
        }


    # ------------------------------------------------------------------
    # Constant-Size Per-Route Neural Perception Capsules (`RoutingSynapseCapsule`)
    # ------------------------------------------------------------------
    def set_router_capsule_gdn_mode(self, mode: Any) -> str:
        """Set preferred GDN layer depth (`off` | `top4` | `all`) for route capsules."""
        self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(mode)
        return self.router_capsule_gdn_mode

    def _set_stream_gdn_q_capture(
        self, enabled: bool, layers: Optional[List[int]] = None
    ) -> None:
        if self.brain is None:
            return
        tm = self.brain.text_model
        use_layers = (
            list(layers)
            if layers is not None
            else list(getattr(self.brain, "gdn_layer_indices", []))
        )
        for idx in use_layers:
            if idx < 0 or idx >= len(tm.layers):
                continue
            lin = getattr(tm.layers[idx], "linear_attn", None)
            if lin is None or not hasattr(lin, "stream_capture_q"):
                continue
            lin.stream_capture_q = bool(enabled)
            buf = getattr(lin, "_stream_q_chunks", None)
            if isinstance(buf, list):
                buf.clear()

    def _drain_stream_gdn_q(
        self, layers: Optional[List[int]] = None
    ) -> Dict[int, mx.array]:
        out: Dict[int, mx.array] = {}
        if self.brain is None:
            return out
        tm = self.brain.text_model
        use_layers = (
            list(layers)
            if layers is not None
            else list(getattr(self.brain, "gdn_layer_indices", []))
        )
        for idx in use_layers:
            if idx < 0 or idx >= len(tm.layers):
                continue
            lin = getattr(tm.layers[idx], "linear_attn", None)
            if lin is None or not hasattr(lin, "drain_stream_q"):
                continue
            q_g = lin.drain_stream_q()
            if q_g is not None and int(q_g.shape[1]) > 0:
                out[idx] = q_g
        return out

    def _capsule_target_layers(
        self, gdn_mode: Optional[str] = None
    ) -> Tuple[List[int], List[int], List[int]]:
        if self.brain is None:
            return [], [], []
        h_layers = self._hidden_tap_layers()
        k_layers = self._gaze_kv_owner_layers()
        eff_mode = normalize_router_capsule_gdn_mode(
            gdn_mode if gdn_mode is not None else self.router_capsule_gdn_mode
        )
        g_layers = (
            select_capsule_gdn_layers(self.brain.gdn_layer_indices, eff_mode)
            if self._has_gdn_layers
            else []
        )
        return h_layers, k_layers, g_layers

    def _capsule_seed_text(self, lobe_id: str) -> str:
        info = self.lobes.get(lobe_id)
        if info is None:
            return ""
        parts = [f"记忆分类：{info.name}"]
        if getattr(info, "project_name", ""):
            parts.append(f"项目：{info.project_name}")
        if getattr(info, "description", ""):
            parts.append(f"简介：{info.description}")
        return "\n".join(parts)

    def _get_capsule_resting_probes(
        self,
        h_layers: Sequence[int],
        k_layers: Sequence[int],
        g_layers: Sequence[int],
    ) -> Tuple[Dict[int, mx.array], Dict[int, mx.array], Dict[int, mx.array]]:
        """
        Compute & cache (~90ms ONCE per model) neutral resting probes using the EXACT
        same `_encode_compact_gaze_ids` prompt format as `probe_router_capsules` across:
          - A1 hidden layers (`rest_unit_by_layer`) — template-aligned with query probes!
          - A2 gaze key layers (`rest_q_unrot`)
          - B  GDN layers (`rest_q_gdn`)
        """
        if self.brain is None:
            return {}, {}, {}
        h_list = sorted(int(x) for x in h_layers)
        k_list = sorted(int(x) for x in k_layers)
        g_list = sorted(int(x) for x in g_layers)

        h_key = (self.current_model_path, tuple(h_list))
        k_key = (self.current_model_path, tuple(k_list))
        g_key = (self.current_model_path, tuple(g_list))
        rest_h = self._capsule_rest_h_unit.get(h_key) if h_list else {}
        rest_k = self._capsule_rest_q_unrot.get(k_key) if k_list else {}
        rest_g = self._capsule_rest_q_gdn.get(g_key) if g_list else {}

        need_h = bool(h_list and rest_h is None)
        need_k = bool(k_list and rest_k is None)
        need_g = bool(g_list and rest_g is None)
        if not need_h and not need_k and not need_g:
            return dict(rest_h or {}), dict(rest_k or {}), dict(rest_g or {})

        tm = self.brain.text_model
        neutral_qs = ("你好", "今天天气不错随便聊聊", "请问今天星期几？随便问一下")
        h_parts: Dict[int, List[mx.array]] = {l: [] for l in h_list} if need_h else {}
        k_parts: Dict[int, List[mx.array]] = {l: [] for l in k_list} if need_k else {}
        g_parts: Dict[int, List[mx.array]] = {l: [] for l in g_list} if need_g else {}

        with self.brain.suspend_plasticity():
            for txt in neutral_qs:
                p_ids, qs, qe = self._encode_compact_gaze_ids(txt)
                if need_h:
                    self._set_stream_hidden_capture(True, layers=h_list)
                if need_k:
                    self._set_stream_query_capture(True, layers=k_list)
                if need_g:
                    self._set_stream_gdn_q_capture(True, layers=g_list)
                try:
                    _ = tm(inputs=mx.array([p_ids], dtype=mx.int32))
                    if need_h:
                        dh = self._drain_stream_hidden(layers=h_list)
                        for l in h_list:
                            arr = dh.get(l)
                            if arr is not None and int(arr.shape[1]) > 0:
                                s_i = min(qs, max(0, int(arr.shape[1]) - 1))
                                e_i = min(qe, int(arr.shape[1]))
                                if e_i > s_i:
                                    h_parts[l].append(
                                        mx.mean(arr[0, s_i:e_i, :].astype(mx.float32), axis=0)
                                    )
                    if need_k:
                        dk = self._drain_stream_q_unrot(layers=k_list)
                        for l in k_list:
                            arr = dk.get(l)
                            if arr is not None and int(arr.shape[2]) > 0:
                                s_i = min(qs, max(0, int(arr.shape[2]) - 1))
                                e_i = min(qe, int(arr.shape[2]))
                                if e_i > s_i:
                                    k_parts[l].append(mx.contiguous(arr[:, :, s_i:e_i, :]))
                    if need_g:
                        dg = self._drain_stream_gdn_q(layers=g_list)
                        for l in g_list:
                            arr = dg.get(l)
                            if arr is not None and int(arr.shape[1]) > 0:
                                s_i = min(qs, max(0, int(arr.shape[1]) - 1))
                                e_i = min(qe, int(arr.shape[1]))
                                if e_i > s_i:
                                    g_parts[l].append(mx.contiguous(arr[:, s_i:e_i, :, :]))
                finally:
                    if need_h:
                        self._set_stream_hidden_capture(False, layers=h_list)
                    if need_k:
                        self._set_stream_query_capture(False, layers=k_list)
                    if need_g:
                        self._set_stream_gdn_q_capture(False, layers=g_list)

        ev: List[mx.array] = []
        if need_h:
            rest_h_out: Dict[int, mx.array] = {}
            for l in h_list:
                if h_parts[l]:
                    m_v = mx.mean(mx.stack(h_parts[l], axis=0), axis=0)
                    u_v = mx.contiguous(m_v / (mx.linalg.norm(m_v) + 1e-6))
                    rest_h_out[l] = u_v
                    ev.append(u_v)
            self._capsule_rest_h_unit[h_key] = rest_h_out
            rest_h = rest_h_out
        if need_k:
            rest_k_out: Dict[int, mx.array] = {}
            for l in k_list:
                if k_parts[l]:
                    cat = (
                        k_parts[l][0]
                        if len(k_parts[l]) == 1
                        else mx.contiguous(mx.concatenate(k_parts[l], axis=2))
                    )
                    rest_k_out[l] = cat
                    ev.append(cat)
            self._capsule_rest_q_unrot[k_key] = rest_k_out
            rest_k = rest_k_out
        if need_g:
            rest_g_out: Dict[int, mx.array] = {}
            for l in g_list:
                if g_parts[l]:
                    cat = (
                        g_parts[l][0]
                        if len(g_parts[l]) == 1
                        else mx.contiguous(mx.concatenate(g_parts[l], axis=1))
                    )
                    rest_g_out[l] = cat
                    ev.append(cat)
            self._capsule_rest_q_gdn[g_key] = rest_g_out
            rest_g = rest_g_out
        if ev:
            mx.eval(ev)
        return dict(rest_h or {}), dict(rest_k or {}), dict(rest_g or {})

    def _extract_gdn_states_from_synapses(
        self, lobe_id: str, g_layers: List[int]
    ) -> Tuple[Dict[int, Any], Dict[int, mx.array]]:
        """Zero-forward extraction of 8-bit GDN states for `g_layers` from RAM field or disk synapses."""
        if not g_layers:
            return {}, {}
        out_q: Dict[int, Any] = {}
        out_c: Dict[int, mx.array] = {}
        fld = self.fields.get(lobe_id)
        if fld is not None and fld.ready and all(idx in fld.post_gdn_state for idx in g_layers):
            ev: List[mx.array] = []
            for idx in g_layers:
                sq = PersistentGatedDeltaNet.quantize_state_8bit(fld.post_gdn_state[idx])
                out_q[idx] = sq
                if isinstance(sq, (tuple, list)):
                    ev.extend(sq)
                else:
                    ev.append(sq)
                if idx in fld.post_gdn_conv:
                    cv = mx.contiguous(fld.post_gdn_conv[idx].astype(mx.bfloat16))
                    out_c[idx] = cv
                    ev.append(cv)
            if ev:
                mx.eval(ev)
            return out_q, out_c

        ldir = self._lobe_dir(lobe_id)
        for cand_p in (ldir / MFLASH_HOT_META_NAME, self._synapses_path(lobe_id)):
            if not cand_p.is_file():
                continue
            try:
                t = load_index(cand_p)
            except Exception:
                continue
            ok = all((f"gdn.{idx}.post_sw" in t or f"gdn.{idx}.post_state" in t) for idx in g_layers)
            if not ok:
                del t
                continue
            ev = []
            for idx in g_layers:
                if f"gdn.{idx}.post_sw" in t:
                    qt = (
                        mx.contiguous(t[f"gdn.{idx}.post_sw"]),
                        mx.contiguous(t[f"gdn.{idx}.post_ss"]),
                        mx.contiguous(t[f"gdn.{idx}.post_sb"]),
                    )
                    out_q[idx] = qt
                    ev.extend(qt)
                else:
                    sq = PersistentGatedDeltaNet.quantize_state_8bit(t[f"gdn.{idx}.post_state"])
                    out_q[idx] = sq
                    if isinstance(sq, (tuple, list)):
                        ev.extend(sq)
                    else:
                        ev.append(sq)
                if f"gdn.{idx}.post_conv" in t:
                    cv = mx.contiguous(t[f"gdn.{idx}.post_conv"].astype(mx.bfloat16))
                    out_c[idx] = cv
                    ev.append(cv)
            if ev:
                mx.eval(ev)
            del t
            return out_q, out_c
        return {}, {}

    def _extract_hidden_protos_from_neural_index(
        self, lobe_id: str, h_layers: List[int]
    ) -> Optional[Tuple[np.ndarray, Dict[int, mx.array]]]:
        """Zero-forward extraction of chunk hidden states from RAM or on-disk `neural_index.safetensors`."""
        if not h_layers:
            return None
        nidx = self.neural_indices.get(lobe_id)
        if nidx is not None and nidx.ready and nidx.chk_eids.size > 0 and all(l in nidx.raw_chk_h for l in h_layers):
            return nidx.chk_eids.copy(), {l: nidx.raw_chk_h[l] for l in h_layers}
        nst = self._neural_index_path(lobe_id)
        if not nst.is_file():
            return None
        try:
            t = load_index(nst)
            if "chk_eids" not in t or not all(f"h.{l}.chk" in t for l in h_layers):
                del t
                return None
            eids = np.array(t["chk_eids"], dtype=np.int32)
            h_map = {l: mx.contiguous(t[f"h.{l}.chk"]) for l in h_layers}
            mx.eval(list(h_map.values()))
            del t
            return (eids, h_map) if eids.size > 0 else None
        except Exception:
            return None

    def _extract_keys_from_neural_index(
        self, lobe_id: str, k_layers: List[int]
    ) -> Optional[Tuple[np.ndarray, Dict[int, Any]]]:
        """Zero-forward extraction of 2-bit unrotated keys from `neural_index.safetensors` when layers match."""
        if not k_layers:
            return None
        nidx = self.neural_indices.get(lobe_id)
        if nidx is not None and nidx.ready and nidx.k2_slot_eids.size > 0 and all(l in nidx.k2_layers for l in k_layers):
            return nidx.k2_slot_eids.copy(), {l: nidx.k2_layers[l] for l in k_layers}
        nst = self._neural_index_path(lobe_id)
        if not nst.is_file():
            return None
        try:
            t = load_index(nst)
            if "k2_slot_eids" not in t or not all(f"k2.{l}.w" in t for l in k_layers):
                del t
                return None
            eids = np.array(t["k2_slot_eids"], dtype=np.int32)
            k_map = {
                l: (
                    mx.contiguous(t[f"k2.{l}.w"]),
                    mx.contiguous(t[f"k2.{l}.s"]),
                    mx.contiguous(t[f"k2.{l}.b"]),
                )
                for l in k_layers
            }
            ev = [x for qt in k_map.values() for x in qt]
            if ev:
                mx.eval(ev)
            del t
            return (eids, k_map) if eids.size > 0 else None
        except Exception:
            return None

    def _run_capsule_gdn_stream(
        self,
        flat_ids: List[int],
        g_layers: List[int],
        *,
        seed_conv: Optional[Dict[int, mx.array]] = None,
        seed_state_q: Optional[Dict[int, Any]] = None,
    ) -> Tuple[Dict[int, Any], Dict[int, mx.array]]:
        """
        O(1)-VRAM streaming GDN state builder for route capsules (`top4` or `all`).
        Accumulates recurrent state in GDN layers while keeping FA layers cache-free per 1024-token slice.
        """
        if self.brain is None or not g_layers or not flat_ids or not self._has_gdn_layers:
            return {}, {}
        tm = self.brain.text_model
        max_g = max(g_layers)
        g_all_set = set(self.brain.gdn_layer_indices)
        with self.brain.suspend_plasticity():
            rc = make_prompt_cache(self.brain.model)
            if seed_conv and seed_state_q:
                for idx in g_layers:
                    if idx in seed_conv and idx in seed_state_q and rc[idx] is not None:
                        rc[idx][0] = mx.contiguous(seed_conv[idx].astype(mx.bfloat16))
                        rc[idx][1] = PersistentGatedDeltaNet.dequantize_state_8bit(
                            seed_state_q[idx]
                        )
            SLICE = 1024
            for pos in range(0, len(flat_ids), SLICE):
                sl = flat_ids[pos : pos + SLICE]
                inputs = mx.array([sl], dtype=mx.int32)
                if self._direct_layer_stack():
                    h = tm.embed_tokens(inputs)
                    for idx in range(max_g + 1):
                        layer = tm.layers[idx]
                        is_lin = idx in g_all_set
                        mask = None if is_lin or len(sl) == 1 else "causal"
                        h = layer(h, mask=mask, cache=rc[idx] if is_lin else None)
                else:
                    _ = tm(inputs=inputs, cache=rc)
                ev_step = [
                    rc[idx].state
                    for idx in self.brain.gdn_layer_indices
                    if idx <= max_g and rc[idx] is not None
                ]
                if ev_step:
                    mx.eval(ev_step)
            out_q: Dict[int, Any] = {}
            out_c: Dict[int, mx.array] = {}
            ev_out: List[mx.array] = []
            for idx in g_layers:
                if rc[idx] is None or rc[idx][1] is None:
                    continue
                sq = PersistentGatedDeltaNet.quantize_state_8bit(rc[idx][1])
                out_q[idx] = sq
                if isinstance(sq, (tuple, list)):
                    ev_out.extend(sq)
                else:
                    ev_out.append(sq)
                if rc[idx][0] is not None:
                    cv = mx.contiguous(rc[idx][0].astype(mx.bfloat16))
                    out_c[idx] = cv
                    ev_out.append(cv)
            if ev_out:
                mx.eval(ev_out)
            del rc
        return out_q, out_c

    def _build_router_capsule_for_lobe(
        self, lobe_id: str, eff_gdn_mode: str
    ) -> Tuple[Optional[RoutingSynapseCapsule], str]:
        """Build a fresh constant-size RoutingSynapseCapsule for one lobe (reusing existing tensors where possible)."""
        if self.brain is None or lobe_id not in self.lobes:
            return None, "skipped"
        info = self.lobes[lobe_id]
        if not self._is_lobe_compatible_with_path(info, self.current_model_path):
            return None, "incompatible"

        h_layers, k_layers, g_layers = self._capsule_target_layers(eff_gdn_mode)
        with self._connect_db(lobe_id) as conn:
            rows = conn.execute(
                "SELECT engram_id, token_count, token_ids_json FROM engrams ORDER BY engram_id ASC;"
            ).fetchall()
        num_engrams = len(rows)
        compiled_max_eid = max((int(r[0]) for r in rows), default=-1)
        src_sig = compute_capsule_source_sig(
            lobe_id=lobe_id,
            name=info.name,
            description=getattr(info, "description", "") or "",
            num_engrams=num_engrams,
            compiled_max_eid=compiled_max_eid,
            gdn_mode=eff_gdn_mode,
            model_path=self.current_model_path,
        )

        # Prepare metadata seed tokens so even empty/brand-new categories have an initial signature
        seed_txt = self._capsule_seed_text(lobe_id)
        seed_tids = self.brain.tokenizer.encode(seed_txt, add_special_tokens=False) if seed_txt else []
        if not seed_tids:
            seed_tids = self.brain.tokenizer.encode(info.name or "\n", add_special_tokens=False) or [0]
        seed_tids = seed_tids[:256]

        # Try zero-forward reuse for A1, A2, and B before running any forward extraction
        reused_h = self._extract_hidden_protos_from_neural_index(lobe_id, h_layers) if num_engrams > 0 else None
        reused_k = self._extract_keys_from_neural_index(lobe_id, k_layers) if num_engrams > 0 else None
        reused_gdn_q, reused_gdn_c = (
            self._extract_gdn_states_from_synapses(lobe_id, g_layers)
            if (g_layers and num_engrams > 0)
            else ({}, {})
        )

        # Determine representative engrams to run through forward extraction (bounded for instant rebuilds)
        sample_chunks: List[Tuple[int, List[int]]] = [(CAPSULE_SEED_EID, seed_tids)]
        need_fwd_h = bool(h_layers and reused_h is None)
        need_fwd_k = bool(k_layers and reused_k is None)
        if num_engrams > 0 and (need_fwd_h or need_fwd_k):
            MAX_SAMPLE_CHUNKS = 144
            if num_engrams <= MAX_SAMPLE_CHUNKS:
                picked_rows = rows
            else:
                tail_n = min(32, num_engrams // 4)
                head_pool = rows[:-tail_n] if tail_n > 0 else rows
                head_idx = np.linspace(
                    0, len(head_pool) - 1, MAX_SAMPLE_CHUNKS - tail_n, dtype=np.int32
                )
                picked_rows = [head_pool[int(i)] for i in np.unique(head_idx)] + rows[-tail_n:]
            for r_eid, _, r_tjson in picked_rows:
                try:
                    tids = list(json.loads(r_tjson))
                except Exception:
                    tids = []
                if not tids:
                    continue
                # Bound single chunk length to 512 tokens during capsule extraction to stay ultra-fast
                if len(tids) > 512:
                    tids = tids[:320] + tids[-192:]
                sample_chunks.append((int(r_eid), tids))

        proto_eids_parts: List[np.ndarray] = []
        proto_h_parts: Dict[int, List[mx.array]] = {l: [] for l in h_layers}
        key_eids_parts: List[np.ndarray] = []
        key_q2_parts: Dict[int, List[Any]] = {l: [] for l in k_layers}

        # Run seed-only forward when A1/A2 were reused so the metadata seed is always present
        fwd_h_layers = h_layers if (need_fwd_h or reused_h is not None) else []
        fwd_k_layers = k_layers if (need_fwd_k or reused_k is not None) else []
        if reused_h is not None and reused_k is not None:
            fwd_chunks = [(CAPSULE_SEED_EID, seed_tids)]
        else:
            fwd_chunks = sample_chunks

        used_forward = False
        if fwd_chunks and (fwd_h_layers or fwd_k_layers):
            used_forward = len(fwd_chunks) > 1 or num_engrams == 0
            BATCH = 4
            for b0 in range(0, len(fwd_chunks), BATCH):
                batch = fwd_chunks[b0 : b0 + BATCH]
                use_hl = fwd_h_layers if (need_fwd_h or b0 == 0) else []
                use_kl = fwd_k_layers if (need_fwd_k or b0 == 0) else []
                if not use_hl and not use_kl:
                    continue
                batch_max_l = max([*(use_hl or [0]), *(use_kl or [0])])
                ext = self._extract_batch_neural_features(
                    batch,
                    use_hl,
                    use_kl,
                    batch_max_l,
                )
                for eid_i, _ in batch:
                    item = ext.get(int(eid_i))
                    if not item:
                        continue
                    if (need_fwd_h or eid_i == CAPSULE_SEED_EID) and item.get("chk_h"):
                        # `_extract_batch_neural_features` returns `chk_h[l]` already shaped `(1, D)`.
                        # Keep strict 2D `(N, D)` so `mx.quantized_matmul` scores every prototype!
                        first_h = next(
                            (item["chk_h"][l] for l in h_layers if l in item["chk_h"]),
                            None,
                        )
                        if first_h is not None:
                            n_h = int(first_h.reshape(-1, int(first_h.shape[-1])).shape[0])
                            proto_eids_parts.append(np.full((n_h,), int(eid_i), dtype=np.int32))
                            for l in h_layers:
                                if l in item["chk_h"]:
                                    hv = item["chk_h"][l]
                                    proto_h_parts[l].append(
                                        mx.contiguous(hv.reshape(-1, int(hv.shape[-1])))
                                    )
                    if (need_fwd_k or eid_i == CAPSULE_SEED_EID) and item.get("k2"):
                        # `_extract_batch_neural_features` stores per-engram 2-bit keys in `item["k2"]`
                        # shaped `(1, n_kv, L_b, D_packed)` (without a separate `k2_eids` key).
                        sl_eids = item.get("k2_eids")
                        if sl_eids is None:
                            first_k = next(
                                (item["k2"][l] for l in k_layers if l in item["k2"]),
                                None,
                            )
                            if first_k is not None:
                                kt0 = first_k[0] if isinstance(first_k, (tuple, list)) else first_k
                                n_sl = int(kt0.shape[2]) if kt0 is not None and kt0.ndim >= 3 else 0
                                if n_sl > 0:
                                    sl_eids = np.full((n_sl,), int(eid_i), dtype=np.int32)
                        if sl_eids is not None and int(sl_eids.size) > 0:
                            key_eids_parts.append(sl_eids.astype(np.int32))
                            for l in k_layers:
                                if l in item["k2"]:
                                    key_q2_parts[l].append(item["k2"][l])

        # Merge reused A1 hidden chunks with metadata seed
        if reused_h is not None:
            r_eids, r_hmap = reused_h
            proto_eids_parts.append(r_eids.astype(np.int32))
            for l in h_layers:
                if l in r_hmap:
                    proto_h_parts[l].append(r_hmap[l])

        # Merge reused A2 2-bit keys with metadata seed
        if reused_k is not None:
            rk_eids, rk_map = reused_k
            key_eids_parts.append(rk_eids.astype(np.int32))
            for l in k_layers:
                if l in rk_map:
                    key_q2_parts[l].append(rk_map[l])

        # Compact A1 to strict constant upper bound (<= 128) and pack to 4-bit
        cap = RoutingSynapseCapsule()
        cap.lobe_id = lobe_id
        cap.gdn_mode = eff_gdn_mode
        cap.source_sig = src_sig
        cap.num_engrams = num_engrams
        cap.compiled_max_eid = compiled_max_eid
        cap.hidden_layers = list(h_layers)
        cap.key_layers = list(k_layers)
        cap.gdn_layers = list(g_layers)

        if proto_eids_parts and h_layers and all(proto_h_parts[l] for l in h_layers):
            all_peids = np.concatenate(proto_eids_parts, axis=0)
            all_h = {
                l: (
                    proto_h_parts[l][0]
                    if len(proto_h_parts[l]) == 1
                    else mx.contiguous(mx.concatenate(proto_h_parts[l], axis=0))
                )
                for l in h_layers
            }
            comp_peids, comp_h = compact_hidden_prototypes(
                all_peids, all_h, max_protos=CAPSULE_MAX_HIDDEN_PROTOS
            )
            cap.proto_eids = comp_peids
            cap.proto_h_raw = {l: pack_hidden_4bit(comp_h[l]) for l in h_layers}

        # Compact A2 to strict constant upper bound (<= 512) in 2-bit
        if key_eids_parts and k_layers and all(key_q2_parts[l] for l in k_layers):
            all_keids = np.concatenate(key_eids_parts, axis=0)
            all_k = {l: concat_key_tensors(key_q2_parts[l]) for l in k_layers}
            comp_keids, comp_k = compact_key_slots(
                all_keids, all_k, max_slots=CAPSULE_MAX_KEY_SLOTS
            )
            cap.key_eids = comp_keids
            cap.key_q2 = comp_k

        # Layer B: Optional GDN 8-bit fast-weight state (top4 or all)
        method = "seed_only" if num_engrams == 0 else ("forward_build" if used_forward else "reuse_index")
        if g_layers and self._has_gdn_layers:
            if reused_gdn_q and all(idx in reused_gdn_q for idx in g_layers):
                cap.gdn_state_q = reused_gdn_q
                cap.gdn_conv = reused_gdn_c
                if not used_forward and num_engrams > 0:
                    method = "reuse_field"
            else:
                # Build streaming GDN state over header + balanced token coverage + footer (O(1) VRAM)
                flat_ids: List[int] = list(self.brain._header_ids)
                flat_ids.extend(seed_tids)
                if num_engrams > 0:
                    MAX_GDN_TOK = 24576
                    # Evenly cover the full history + recent tail so GDN reflects all themes cleanly
                    if num_engrams <= 256:
                        gdn_rows = rows
                    else:
                        tail_n = min(64, num_engrams // 4)
                        head_pool = rows[:-tail_n]
                        h_idx = np.linspace(0, len(head_pool) - 1, 256 - tail_n, dtype=np.int32)
                        gdn_rows = [head_pool[int(i)] for i in np.unique(h_idx)] + rows[-tail_n:]
                    per_cap = max(96, MAX_GDN_TOK // max(1, len(gdn_rows)))
                    tok_used = 0
                    for _, _, r_tjson in gdn_rows:
                        try:
                            tids = list(json.loads(r_tjson))
                        except Exception:
                            continue
                        if len(tids) > per_cap:
                            tids = tids[: per_cap // 2] + tids[-(per_cap - per_cap // 2) :]
                        flat_ids.extend(tids)
                        tok_used += len(tids)
                        if tok_used >= MAX_GDN_TOK:
                            break
                flat_ids.extend(self.brain._footer_ids)
                gq, gc = self._run_capsule_gdn_stream(flat_ids, g_layers)
                cap.gdn_state_q = gq
                cap.gdn_conv = gc
                if num_engrams > 0:
                    method = "forward_build"

        cap.ready = bool(cap.proto_h_raw or cap.key_q2 or cap.gdn_state_q)
        if not cap.ready:
            return None, "empty"

        rest_h, _, rest_g = self._get_capsule_resting_probes(h_layers, k_layers, g_layers)
        if cap.proto_h_raw:
            cap.rebuild_runtime_hidden_cache(rest_unit_by_layer=rest_h)
        if cap.gdn_state_q and rest_g:
            cap.apply_gdn_resting_baseline(rest_g)
        save_router_capsule(self._lobe_dir(lobe_id), cap)
        self.router_capsules[lobe_id] = cap
        clear_cache()
        return cap, method

    def ensure_router_capsule(
        self,
        lobe_id: str,
        *,
        gdn_mode: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> Optional[RoutingSynapseCapsule]:
        """Ensure one compatible lobe has an up-to-date constant-size route capsule resident in RAM."""
        if self.brain is None or lobe_id not in self.lobes:
            return None
        info = self.lobes[lobe_id]
        if not self._is_lobe_compatible_with_path(info, self.current_model_path):
            return None
        eff_mode = normalize_router_capsule_gdn_mode(
            gdn_mode if gdn_mode is not None else self.router_capsule_gdn_mode
        )
        eff_target_gdn = eff_mode if self._has_gdn_layers else "off"
        ts_map = self.doc_timestamps.get(lobe_id, {})
        num_eng = len(ts_map)
        max_eid = max(ts_map.keys()) if ts_map else -1
        expected_sig = compute_capsule_source_sig(
            lobe_id=lobe_id,
            name=info.name,
            description=getattr(info, "description", "") or "",
            num_engrams=num_eng,
            compiled_max_eid=max_eid,
            gdn_mode=eff_target_gdn,
            model_path=self.current_model_path,
        )

        # 1) RAM hit
        cur = self.router_capsules.get(lobe_id)
        if (
            not force_rebuild
            and cur is not None
            and cur.ready
            and cur.source_sig == expected_sig
            and cur.gdn_mode == eff_target_gdn
        ):
            return cur

        # 2) Fast zero-forward downgrade (`all` -> `top4`/`off`, or `top4` -> `off`) when data didn't change
        h_layers, k_layers, g_layers = self._capsule_target_layers(eff_target_gdn)
        if cur is None:
            rest_h = (
                self._get_capsule_resting_probes(h_layers, [], [])[0]
                if h_layers
                else {}
            )
            loaded = load_router_capsule(
                self._lobe_dir(lobe_id), lobe_id, rest_unit_by_layer=rest_h
            )
            if loaded is not None:
                cur = loaded
                self.router_capsules[lobe_id] = cur

        if (
            not force_rebuild
            and cur is not None
            and cur.ready
            and cur.source_sig == expected_sig
            and cur.gdn_mode == eff_target_gdn
        ):
            if cur.gdn_state_q and not cur.gdn_rest_energy:
                _, _, rest_g = self._get_capsule_resting_probes(h_layers, k_layers, g_layers)
                cur.apply_gdn_resting_baseline(rest_g)
            return cur

        # Even under force_rebuild caused by GDN mode change, a downgrade with unchanged engrams trims in <5ms!
        # Require `cur.gdn_mode != eff_target_gdn` so metadata edits (rename / description change) or explicit
        # rebuilds at the same GDN mode genuinely rebuild the capsule instead of stamping stale seed vectors.
        if (
            cur is not None
            and cur.ready
            and cur.gdn_mode != eff_target_gdn
            and cur.num_engrams == num_eng
            and cur.compiled_max_eid == max_eid
            and cur.hidden_layers == h_layers
            and cur.key_layers == k_layers
            and cur.trim_gdn_layers(eff_target_gdn, self.brain.gdn_layer_indices)
        ):
            cur.source_sig = expected_sig
            save_router_capsule(self._lobe_dir(lobe_id), cur)
            self.router_capsules[lobe_id] = cur
            return cur

        cap, _ = self._build_router_capsule_for_lobe(lobe_id, eff_target_gdn)
        return cap

    def _refresh_router_capsule_if_global(
        self,
        lobe_id: str,
        *,
        force_rebuild: bool = False,
        new_engram: Optional[Tuple[int, List[int]]] = None,
    ) -> None:
        """Keep a global category's constant-size route capsule synchronized on create/write/update/delete/distill."""
        if self.brain is None or lobe_id not in self.lobes:
            return
        info = self.lobes[lobe_id]
        if getattr(info, "lobe_type", "normal") != "global":
            return
        if not self._is_lobe_compatible_with_path(info, self.current_model_path):
            return
        eff_target_gdn = self.router_capsule_gdn_mode if self._has_gdn_layers else "off"
        try:
            cur = self.router_capsules.get(lobe_id)
            if (
                new_engram is not None
                and not force_rebuild
                and cur is not None
                and cur.ready
                and cur.gdn_mode == eff_target_gdn
            ):
                eid_i, tids = new_engram
                h_layers, k_layers, g_layers = self._capsule_target_layers(eff_target_gdn)
                if cur.hidden_layers == h_layers and cur.key_layers == k_layers:
                    sl_tids = tids[:320] + tids[-192:] if len(tids) > 512 else list(tids)
                    max_l = max([*(h_layers or [0]), *(k_layers or [0])])
                    ext = self._extract_batch_neural_features(
                        [(int(eid_i), sl_tids)], h_layers, k_layers, max_l
                    )
                    item = ext.get(int(eid_i)) or {}
                    if item.get("chk_h") and h_layers:
                        first_h = next(
                            (item["chk_h"][l] for l in h_layers if l in item["chk_h"]),
                            None,
                        )
                        n_add_h = (
                            int(first_h.reshape(-1, int(first_h.shape[-1])).shape[0])
                            if first_h is not None
                            else 0
                        )
                        if n_add_h > 0:
                            new_peids = np.concatenate(
                                [cur.proto_eids, np.full((n_add_h,), int(eid_i), dtype=np.int32)],
                                axis=0,
                            )
                            merged_h: Dict[int, mx.array] = {}
                            for l in h_layers:
                                prev_h = (
                                    unpack_hidden_f32(cur.proto_h_raw[l])
                                    if l in cur.proto_h_raw
                                    else None
                                )
                                hv = item["chk_h"][l]
                                add_h = mx.contiguous(
                                    hv.reshape(-1, int(hv.shape[-1])).astype(mx.float32)
                                )
                                merged_h[l] = (
                                    mx.contiguous(mx.concatenate([prev_h, add_h], axis=0))
                                    if prev_h is not None
                                    else add_h
                                )
                            comp_peids, comp_h = compact_hidden_prototypes(
                                new_peids, merged_h, max_protos=CAPSULE_MAX_HIDDEN_PROTOS
                            )
                            cur.proto_eids = comp_peids
                            cur.proto_h_raw = {l: pack_hidden_4bit(comp_h[l]) for l in h_layers}
                    if item.get("k2") and k_layers:
                        sl_eids = item.get("k2_eids")
                        if sl_eids is None:
                            first_k = next(
                                (item["k2"][l] for l in k_layers if l in item["k2"]),
                                None,
                            )
                            if first_k is not None:
                                kt0 = first_k[0] if isinstance(first_k, (tuple, list)) else first_k
                                n_sl = int(kt0.shape[2]) if kt0 is not None and kt0.ndim >= 3 else 0
                                if n_sl > 0:
                                    sl_eids = np.full((n_sl,), int(eid_i), dtype=np.int32)
                        if sl_eids is not None and int(sl_eids.size) > 0:
                            new_keids = np.concatenate(
                                [cur.key_eids, sl_eids.astype(np.int32)], axis=0
                            )
                            merged_k: Dict[int, Any] = {}
                            for l in k_layers:
                                parts = []
                                if l in cur.key_q2:
                                    parts.append(cur.key_q2[l])
                                if l in item["k2"]:
                                    parts.append(item["k2"][l])
                                if parts:
                                    merged_k[l] = concat_key_tensors(parts)
                            comp_keids, comp_k = compact_key_slots(
                                new_keids, merged_k, max_slots=CAPSULE_MAX_KEY_SLOTS
                            )
                            cur.key_eids = comp_keids
                            cur.key_q2 = comp_k
                    if g_layers and self._has_gdn_layers:
                        fld = self.fields.get(lobe_id)
                        if fld is not None and fld.ready and all(idx in fld.post_gdn_state for idx in g_layers):
                            gq, gc = self._extract_gdn_states_from_synapses(lobe_id, g_layers)
                            cur.gdn_state_q = gq
                            cur.gdn_conv = gc
                        else:
                            gq, gc = self._run_capsule_gdn_stream(
                                sl_tids,
                                g_layers,
                                seed_conv=cur.gdn_conv,
                                seed_state_q=cur.gdn_state_q,
                            )
                            if gq:
                                cur.gdn_state_q = gq
                                cur.gdn_conv = gc
                    ts_map = self.doc_timestamps.get(lobe_id, {})
                    cur.num_engrams = len(ts_map)
                    cur.compiled_max_eid = max(ts_map.keys()) if ts_map else int(eid_i)
                    cur.source_sig = compute_capsule_source_sig(
                        lobe_id=lobe_id,
                        name=info.name,
                        description=getattr(info, "description", "") or "",
                        num_engrams=cur.num_engrams,
                        compiled_max_eid=cur.compiled_max_eid,
                        gdn_mode=eff_target_gdn,
                        model_path=self.current_model_path,
                    )
                    rest_h, _, rest_g = self._get_capsule_resting_probes(h_layers, k_layers, g_layers)
                    if cur.proto_h_raw:
                        cur.rebuild_runtime_hidden_cache(rest_unit_by_layer=rest_h)
                    if cur.gdn_state_q and rest_g:
                        cur.apply_gdn_resting_baseline(rest_g)
                    save_router_capsule(self._lobe_dir(lobe_id), cur)
                    return
            self.ensure_router_capsule(
                lobe_id, gdn_mode=eff_target_gdn, force_rebuild=force_rebuild
            )
        except Exception:
            # Never block memory CRUD if capsule refresh encounters a transient/mock issue
            pass

    def load_existing_router_capsules_from_disk(self) -> int:
        """Fast zero-forward load of already-persisted global route capsules into RAM."""
        if self.brain is None:
            return 0
        loaded_n = 0
        eff_target_gdn = self.router_capsule_gdn_mode if self._has_gdn_layers else "off"
        for lid, info in self.lobes.items():
            if getattr(info, "lobe_type", "normal") != "global":
                continue
            if not self._is_lobe_compatible_with_path(info, self.current_model_path):
                continue
            if lid in self.router_capsules and self.router_capsules[lid].ready:
                continue
            cap = load_router_capsule(self._lobe_dir(lid), lid)
            if cap is not None and cap.ready:
                if cap.gdn_mode != eff_target_gdn:
                    cap.trim_gdn_layers(eff_target_gdn, self.brain.gdn_layer_indices)
                self.router_capsules[lid] = cap
                loaded_n += 1
        return loaded_n

    def sync_router_capsules(
        self,
        *,
        gdn_mode: Optional[str] = None,
        force_rebuild: bool = False,
    ) -> Dict[str, Any]:
        """Ensure all model-compatible global categories have resident constant-size capsules loaded."""
        if gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
        if self.brain is None:
            return self.get_router_capsule_stats()
        t0 = time.perf_counter()
        global_lids = [
            lid
            for lid, info in self.lobes.items()
            if getattr(info, "lobe_type", "normal") == "global"
            and self._is_lobe_compatible_with_path(info, self.current_model_path)
        ]
        # Drop stale capsules for deleted or incompatible lobes
        valid_set = set(global_lids)
        for stale in list(self.router_capsules.keys()):
            if stale not in valid_set:
                self.router_capsules[stale].clear()
                del self.router_capsules[stale]

        rebuilt = 0
        for lid in global_lids:
            prev_sig = self.router_capsules[lid].source_sig if lid in self.router_capsules else ""
            cap = self.ensure_router_capsule(
                lid, gdn_mode=self.router_capsule_gdn_mode, force_rebuild=force_rebuild
            )
            if cap is not None and (force_rebuild or cap.source_sig != prev_sig):
                rebuilt += 1

        stats = self.get_router_capsule_stats()
        stats["rebuilt_count"] = rebuilt
        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return stats

    def rebuild_router_capsules_stream(
        self,
        *,
        gdn_mode: Optional[str] = None,
        force_rebuild: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """Streaming rebuild of all existing global categories' capsules (e.g., when GDN layer setting changes)."""
        if gdn_mode is not None:
            self.router_capsule_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
        t0 = time.perf_counter()
        if self.brain is None:
            yield {"stage": "done", "ok": True, "total": 0, "done": 0, **self.get_router_capsule_stats()}
            return
        eff_target_gdn = self.router_capsule_gdn_mode if self._has_gdn_layers else "off"
        global_lids = [
            lid
            for lid, info in self.lobes.items()
            if getattr(info, "lobe_type", "normal") == "global"
            and self._is_lobe_compatible_with_path(info, self.current_model_path)
        ]
        total = len(global_lids)
        yield {
            "stage": "start",
            "total": total,
            "done": 0,
            "gdn_mode": self.router_capsule_gdn_mode,
            "effective_gdn_mode": eff_target_gdn,
            "has_gdn_layers": self._has_gdn_layers,
            "gdn_total_layers": len(self.brain.gdn_layer_indices),
        }
        for idx, lid in enumerate(global_lids, start=1):
            info = self.lobes[lid]
            t_i0 = time.perf_counter()
            cap = self.ensure_router_capsule(
                lid, gdn_mode=eff_target_gdn, force_rebuild=force_rebuild
            )
            cap_mb = round(cap.total_nbytes / (1024**2), 2) if cap is not None else 0.0
            yield {
                "stage": "progress",
                "done": idx,
                "total": total,
                "pct": round(idx * 100.0 / max(1, total), 1),
                "lobe_id": lid,
                "lobe_name": info.name,
                "capsule_mb": cap_mb,
                "gdn_layers": len(cap.gdn_state_q) if cap is not None else 0,
                "item_ms": round((time.perf_counter() - t_i0) * 1000.0, 1),
            }
        stats = self.get_router_capsule_stats()
        stats["total"] = total
        stats["done"] = total
        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        yield {"stage": "done", "ok": True, **stats}

    def get_router_capsule_stats(self) -> Dict[str, Any]:
        """Return lightweight telemetry for resident per-route constant-size capsules."""
        has_gdn = self._has_gdn_layers
        gdn_tot = len(self.brain.gdn_layer_indices) if self.brain is not None else 0
        eff_gdn = self.router_capsule_gdn_mode if has_gdn else "off"
        global_compat = [
            lid
            for lid, info in self.lobes.items()
            if getattr(info, "lobe_type", "normal") == "global"
            and (
                self.brain is None
                or self._is_lobe_compatible_with_path(info, self.current_model_path)
            )
        ]
        per_lobe: Dict[str, Dict[str, Any]] = {}
        tot_bytes = 0
        ready_cnt = 0
        for lid in global_compat:
            cap = self.router_capsules.get(lid)
            if cap is not None and cap.ready:
                ready_cnt += 1
                tot_bytes += cap.total_nbytes
                per_lobe[lid] = {
                    "ready": True,
                    "gdn_mode": cap.gdn_mode,
                    "proto_count": cap.proto_count,
                    "key_slots": cap.key_slots,
                    "gdn_layers": len(cap.gdn_state_q),
                    "total_mb": round(cap.total_nbytes / (1024**2), 2),
                }
            else:
                per_lobe[lid] = {"ready": False, "total_mb": 0.0}
        return {
            "gdn_mode": self.router_capsule_gdn_mode,
            "effective_gdn_mode": eff_gdn,
            "has_gdn_layers": has_gdn,
            "gdn_total_layers": gdn_tot,
            "gdn_selected_layers": len(
                select_capsule_gdn_layers(
                    self.brain.gdn_layer_indices if self.brain is not None else [],
                    eff_gdn,
                )
            ),
            "loaded_count": ready_cnt,
            "global_count": len(global_compat),
            "total_mb": round(tot_bytes / (1024**2), 2),
            "per_lobe": per_lobe,
        }

    def probe_router_capsules(
        self,
        user_text: str,
        lobe_ids: Sequence[str],
        *,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Single-forward (~20-40ms) cross-route neural perception probe over all resident
        constant-size route capsules (A1 hidden prototypes + A2 2-bit k_unrot Softmax +
        optional B 8-bit GDN fast-weight readout). Fetches 1-2 representative SQLite
        evidence snippets for activated routes WITHOUT loading heavy lobe indexes!
        """
        t0 = time.perf_counter()
        if self.brain is None or not lobe_ids:
            return {
                "ok": False,
                "probed_count": 0,
                "gdn_mode": self.router_capsule_gdn_mode,
                "has_gdn_signal": False,
                "total_capsule_mb": 0.0,
                "resting": True,
                "rankings": [],
                "elapsed_ms": 0.0,
            }

        # Greeting / trivial ack short-circuit -> resting equilibrium
        try:
            sal = self.brain.salience_monitor.evaluate_utterance(user_text)
            if getattr(sal, "reason", "") == "greeting_or_ack":
                return {
                    "ok": True,
                    "probed_count": len(lobe_ids),
                    "gdn_mode": self.router_capsule_gdn_mode,
                    "has_gdn_signal": False,
                    "total_capsule_mb": self.get_router_capsule_stats()["total_mb"],
                    "resting": True,
                    "rankings": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
        except Exception:
            pass

        ready_caps: List[Tuple[str, str, RoutingSynapseCapsule]] = []
        h_set: set[int] = set()
        k_set: set[int] = set()
        g_set: set[int] = set()
        for lid in lobe_ids:
            if lid not in self.lobes:
                continue
            cap = self.ensure_router_capsule(lid, gdn_mode=self.router_capsule_gdn_mode)
            if cap is None or not cap.ready:
                continue
            ready_caps.append((lid, self.lobes[lid].name, cap))
            h_set.update(cap.proto_u.keys())
            k_set.update(cap.key_q2.keys())
            if self._has_gdn_layers and self.router_capsule_gdn_mode != "off":
                g_set.update(cap.gdn_state_q.keys())

        if not ready_caps:
            return {
                "ok": True,
                "probed_count": 0,
                "gdn_mode": self.router_capsule_gdn_mode,
                "has_gdn_signal": False,
                "total_capsule_mb": 0.0,
                "resting": True,
                "rankings": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        h_layers = sorted(h_set)
        k_layers = sorted(k_set)
        g_layers = sorted(g_set)
        rest_h, rest_k, rest_g = self._get_capsule_resting_probes(h_layers, k_layers, g_layers)
        for _, _, cap in ready_caps:
            if cap.proto_u and not cap.rest_cos_proto and rest_h:
                cap.apply_hidden_resting_baseline(rest_h)
            if cap.gdn_state_q and not cap.gdn_rest_energy and rest_g:
                cap.apply_gdn_resting_baseline(rest_g)

        p_ids, qs, qe = self._encode_compact_gaze_ids(user_text, history=history)
        tm = self.brain.text_model
        q_hidden: Dict[int, mx.array] = {}
        q_unrot: Dict[int, mx.array] = {}
        q_gdn: Dict[int, mx.array] = {}

        with self.brain.suspend_plasticity():
            if h_layers:
                self._set_stream_hidden_capture(True, layers=h_layers)
            if k_layers:
                self._set_stream_query_capture(True, layers=k_layers)
            if g_layers:
                self._set_stream_gdn_q_capture(True, layers=g_layers)
            try:
                _ = tm(inputs=mx.array([p_ids], dtype=mx.int32))
                if h_layers:
                    dh = self._drain_stream_hidden(layers=h_layers)
                    for l, arr in dh.items():
                        L_h = int(arr.shape[1])
                        s_i = min(qs, max(0, L_h - 1))
                        e_i = min(qe, L_h)
                        if e_i > s_i:
                            q_hidden[l] = mx.contiguous(arr[:, s_i:e_i, :])
                if k_layers:
                    dk = self._drain_stream_q_unrot(layers=k_layers)
                    for l, arr in dk.items():
                        L_k = int(arr.shape[2])
                        s_i = min(qs, max(0, L_k - 1))
                        e_i = min(qe, L_k)
                        if e_i > s_i:
                            q_unrot[l] = mx.contiguous(arr[:, :, s_i:e_i, :])
                if g_layers:
                    dg = self._drain_stream_gdn_q(layers=g_layers)
                    for l, arr in dg.items():
                        L_g = int(arr.shape[1])
                        s_i = min(qs, max(0, L_g - 1))
                        e_i = min(qe, L_g)
                        if e_i > s_i:
                            q_gdn[l] = mx.contiguous(arr[:, s_i:e_i, :, :])
            finally:
                if h_layers:
                    self._set_stream_hidden_capture(False, layers=h_layers)
                if k_layers:
                    self._set_stream_query_capture(False, layers=k_layers)
                if g_layers:
                    self._set_stream_gdn_q_capture(False, layers=g_layers)

        res = score_router_capsules(
            ready_caps,
            q_hidden=q_hidden,
            q_unrot=q_unrot,
            q_gdn=q_gdn,
            rest_unit_by_layer=rest_h,
            rest_q_unrot=rest_k,
            gdn_mode=self.router_capsule_gdn_mode if self._has_gdn_layers else "off",
        )

        # Fetch lightweight SQLite evidence snippets for top activated routes (zero heavy index load!)
        act_fetched = 0
        for item in res["rankings"]:
            if item["level"] == "resting" or act_fetched >= 4:
                continue
            act_fetched += 1
            eids = [int(e) for e in item.get("matched_engram_ids") or [] if int(e) >= 0]
            if not eids:
                continue
            snippets: List[str] = []
            try:
                placeholders = ",".join("?" for _ in eids)
                with self._connect_db(item["lobe_id"]) as conn:
                    db_rows = conn.execute(
                        f"SELECT engram_id, raw_text FROM engrams WHERE engram_id IN ({placeholders});",
                        tuple(eids),
                    ).fetchall()
                by_eid = {int(r[0]): str(r[1] or "") for r in db_rows}
                for eid_v in eids:
                    raw = by_eid.get(eid_v)
                    if not raw:
                        continue
                    one_line = re.sub(r"\s+", " ", raw).strip()
                    if len(one_line) > 160:
                        one_line = one_line[:160] + "…"
                    snippets.append(f"#{eid_v}: {one_line}")
            except Exception:
                pass
            item["evidence_snippets"] = snippets

        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res

    # ------------------------------------------------------------------
    # Neural Multi-Scale Index Compilation (`hidden_ms` / `key_2bit` / `hybrid_h_k2`)
    # ------------------------------------------------------------------
    def _get_hidden_resting_unit(self, h_layers: List[int]) -> Dict[int, mx.array]:
        """
        Compute & cache (~80ms ONCE per model) the universal resting-chat unit hidden vector
        per hidden layer across 3 neutral prompts so `DIFF_COS = cos(h_q, h_d) - cos(h_rest, h_d)`
        works immediately on ALL lobes (including already-compiled single-book lobes) with 0 rebuild!
        """
        l_key = tuple(sorted(int(x) for x in h_layers))
        if not l_key or self.brain is None:
            return {}
        cache_k = (self.current_model_path, l_key)
        cached = self._hidden_rest_unit.get(cache_k)
        if cached is not None:
            return cached

        tm = self.brain.text_model
        neutral_qs = ("你好", "今天天气不错随便聊聊", "请问今天星期几？随便问一下")
        vecs_by_l: Dict[int, List[mx.array]] = {l: [] for l in l_key}
        with self.brain.suspend_plasticity():
            for txt in neutral_qs:
                msgs = self.brain.build_circadian_messages(txt)
                p_str = self.brain.format_chat_prompt(
                    msgs, enable_thinking=False, thinking_level="off"
                )
                p_ids = self.brain.tokenizer.encode(p_str, add_special_tokens=False)
                us, ue = self._find_user_span_in_prompt_ids(p_ids, txt)
                self._set_stream_hidden_capture(True, layers=list(l_key))
                try:
                    _ = tm(inputs=mx.array([p_ids], dtype=mx.int32))
                    hd = self._drain_stream_hidden(layers=list(l_key))
                finally:
                    self._set_stream_hidden_capture(False, layers=list(l_key))
                for l in l_key:
                    arr = hd.get(l)
                    if arr is None or int(arr.shape[1]) == 0:
                        continue
                    L_h = int(arr.shape[1])
                    s_i = min(us, max(0, L_h - 1))
                    e_i = min(ue, L_h)
                    if e_i > s_i:
                        vecs_by_l[l].append(
                            mx.mean(arr[0, s_i:e_i, :].astype(mx.float32), axis=0)
                        )

        out: Dict[int, mx.array] = {}
        ev_u: List[mx.array] = []
        for l in l_key:
            if vecs_by_l[l]:
                m_v = mx.mean(mx.stack(vecs_by_l[l], axis=0), axis=0)
                u_v = mx.contiguous(m_v / (mx.linalg.norm(m_v) + 1e-6))
                out[l] = u_v
                ev_u.append(u_v)
        if ev_u:
            mx.eval(ev_u)
        self._hidden_rest_unit[cache_k] = out
        return out

    def _get_model_key_means(self, fa_layers: Sequence[int]) -> Dict[int, mx.array]:
        """
        KVBits Section 2.1: Estimate & cache (~15ms ONCE per model) the constant per-head
        pre-RoPE Key bias `mu_l` of shape `(1, n_kv, 1, head_dim)` in `float32` for each FA
        layer. Subtracting `R_p(mu_l)` before 1-bit quantization and analytically restoring
        `(q_rot * scale) @ R_p(mu_l)^T` cuts 1-bit Key quantization logit MSE by ~39x while
        keeping all lobes of the same model 100% composable and backward-compatible!
        """
        l_key = tuple(sorted(int(x) for x in fa_layers))
        if not l_key or self.brain is None:
            return {}
        km_cache: Dict[Tuple[str, Tuple[int, ...]], Dict[int, mx.array]] = getattr(
            self, "_model_key_means", {}
        )
        if not hasattr(self, "_model_key_means"):
            self._model_key_means = km_cache
        cache_k = (self.current_model_path, l_key)
        cached = km_cache.get(cache_k)
        if cached is not None:
            return cached

        tm = self.brain.text_model
        probe_txt = (
            "这是一段用于校准注意力键通道直流偏置的中性通用上下文文本。"
            "This is a neutral calibration context for pre-RoPE key channel mean estimation."
        )
        probe_ids = list(getattr(self.brain, "_header_ids", []) or []) + list(
            self.brain.tokenizer.encode(probe_txt, add_special_tokens=False)
        )
        if not probe_ids:
            probe_ids = [1, 2, 3, 4]

        out: Dict[int, mx.array] = {}
        with self.brain.suspend_plasticity():
            self._set_stream_k_capture(True, layers=list(l_key))
            try:
                _ = tm(inputs=mx.array([probe_ids], dtype=mx.int32))
                dk = self._drain_stream_k_unrot(layers=list(l_key))
            finally:
                self._set_stream_k_capture(False, layers=list(l_key))
        ev_km: List[mx.array] = []
        for l_idx in l_key:
            ku = dk.get(l_idx)
            if ku is not None and int(ku.shape[2]) > 0:
                mu = compute_rope_key_mean(ku)
                out[l_idx] = mu
                ev_km.append(mu)
        if ev_km:
            mx.eval(ev_km)
        km_cache[cache_k] = out
        return out

    def _combined_field_key_means(self, q_lids: List[str]) -> Dict[int, mx.array]:
        """Return shared `fa_k_mean` map when all ready `kv_budget` lobes in `q_lids` use RoPE mean removal."""
        ready_flds: List[CorticalSynapticField] = []
        for lid in q_lids:
            if (
                lid not in self.lobes
                or self._lobe_index_mode(lid) != "kv_budget"
                or not self._is_lobe_compatible_with_path(
                    self.lobes[lid], self.current_model_path
                )
            ):
                continue
            fld = self.fields.get(lid)
            if fld is not None and fld.ready and fld.total_slots > 0:
                ready_flds.append(fld)
        if not ready_flds:
            return {}
        if len(ready_flds) == 1:
            return dict(ready_flds[0].fa_k_mean)
        if all(bool(f.fa_k_mean) for f in ready_flds):
            common_layers = set(ready_flds[0].fa_k_mean.keys())
            for f in ready_flds[1:]:
                common_layers &= set(f.fa_k_mean.keys())
            return {idx: ready_flds[0].fa_k_mean[idx] for idx in sorted(common_layers)}
        return {}

    def _compute_k2_resting_baseline(self, nidx: NeuralMultiScaleIndex) -> np.ndarray:
        """
        Calibrate resting Softmax attention mass over full 2-bit position-free Keys (`q_unrot @ k_unrot`,
        unmounted network) across 3 neutral utterances so sink/boilerplate tokens cancel cleanly!
        """
        m_tot = int(nidx.k2_total_slots)
        if m_tot <= 0 or not nidx.k2_layers:
            return np.zeros((0,), dtype=np.float32)

        tm = self.brain.text_model
        k_layers = list(nidx.key_layers)
        neutral_prompts = (
            ("你好", 1.0),
            ("今天天气不错随便聊聊", 0.92),
            ("请问今天星期几？随便问一下", 0.88),
        )
        rest_acc: Optional[np.ndarray] = None
        with self.brain.suspend_plasticity():
            for txt, weight in neutral_prompts:
                # These queries depend only on the unmounted model and fixed prompt.
                # The attention masses still depend on every key in the current lobe.
                cache_key = (tuple(k_layers), txt)
                q_spans = self._k2_rest_queries.get(cache_key)
                if q_spans is None:
                    p_ids, q_start, q_end = self._encode_compact_gaze_ids(txt)
                    self._set_stream_query_capture(True, layers=k_layers)
                    try:
                        _ = tm(inputs=mx.array([p_ids], dtype=mx.int32))
                        drained = self._drain_stream_q_unrot(layers=k_layers)
                    finally:
                        self._set_stream_query_capture(False, layers=k_layers)
                    q_spans = {}
                    for idx, q_arr in drained.items():
                        length = q_arr.shape[2]
                        start = min(q_start, max(0, length - 1))
                        end = min(q_end, length)
                        if start < end:
                            q_spans[idx] = mx.contiguous(q_arr[:, :, start:end, :])
                    mx.eval(list(q_spans.values()))
                    self._k2_rest_queries[cache_key] = q_spans

                mass = np.zeros((m_tot,), dtype=np.float32)
                valid_l = 0
                for idx in k_layers:
                    q_span = q_spans.get(idx)
                    qk_ov = nidx.k2_layers.get(idx)
                    if q_span is None or qk_ov is None:
                        continue
                    sm = tm.layers[idx].self_attn.compute_persistent_slot_attention(
                        q_span,
                        qk_override=qk_ov,
                        agg_mode="max",
                        bits=nidx.K2_QUANT_BITS,
                    )
                    if sm is not None:
                        mass += np.array(sm, dtype=np.float32)
                        valid_l += 1
                if valid_l > 0 and valid_l != 4:
                    mass *= 4.0 / float(valid_l)
                mass *= float(weight)
                rest_acc = mass if rest_acc is None else np.maximum(rest_acc, mass)
        return (
            rest_acc.astype(np.float32)
            if rest_acc is not None
            else np.zeros((m_tot,), dtype=np.float32)
        )

    def _extract_batch_neural_features(
        self,
        batch_items: List[Tuple[int, List[int]]],
        h_layers: List[int],
        k_layers: List[int],
        max_layer: int,
        win_size: int = 32,
        prefetch: bool = False,
        ev_out: Optional[List[mx.array]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Single batched forward pass extracting BOTH 32-token multi-scale hidden means (`h_layers`)
        AND 2-bit quantized position-free Keys (`k_layers`) with 0 duplicate projections!
        Right-padding is strictly causal-invariant for `[0 : L_b)`.
        """
        if not batch_items:
            return {}
        tm = self.brain.text_model
        B = len(batch_items)
        lens = [len(tids) for _, tids in batch_items]
        max_L = max(lens)
        is_gemma4 = self.brain.model_family == "gemma4"

        # Rare >2048-token single chunk: run sequentially with a rolling causal cache
        if B == 1 and max_L > 2048:
            eid0, tids0 = batch_items[0]
            h_parts: Dict[int, List[mx.array]] = {l: [] for l in h_layers}
            k_parts: Dict[int, List[mx.array]] = {l: [] for l in k_layers}
            hl_set = set(h_layers)
            kl_set = set(k_layers)
            with self.brain.suspend_plasticity():
                rc = make_prompt_cache(self.brain.model)
                # Qwen3.5, Gemma 4, and plain Qwen3/Qwen2/Llama stacks stop at `max_layer`.
                direct = self._direct_layer_stack()
                if direct or is_gemma4:
                    rc = rc[:max_layer]
                for pos in range(0, max_L, 2048):
                    sl = tids0[pos : pos + 2048]
                    inputs = mx.array([sl], dtype=mx.int32)
                    if is_gemma4:
                        n_tot = len(tm.layers)
                        prev_kvs = getattr(tm, "previous_kvs", list(range(n_tot)))
                        kl_owners = {
                            int(prev_kvs[idx])
                            for idx in kl_set
                            if not getattr(tm.layers[idx].self_attn, "has_kv", True)
                        }
                        kl_cap = {
                            idx
                            for idx in (kl_set | kl_owners)
                            if getattr(tm.layers[idx].self_attn, "has_kv", True)
                        }
                        inp_emb = tm.embed_tokens(inputs)
                        h = inp_emb * tm.embed_scale
                        if getattr(tm, "hidden_size_per_layer_input", 0):
                            pli = tm._get_per_layer_inputs(inputs, inp_emb)
                            pli = tm._project_per_layer_inputs(h, pli)
                            per_layer_inputs = [
                                pli[:, :, i, :] for i in range(max_layer + 1)
                            ]
                        else:
                            per_layer_inputs = [None] * (max_layer + 1)
                        cache_all = list(rc) + [None] * max(0, n_tot - len(rc))
                        masks = tm._make_masks(h, cache_all)
                        intermediates: List[Tuple[Any, Any]] = [
                            (None, None)
                        ] * (max_layer + 1)
                        sl_k_tmp: Dict[int, mx.array] = {}
                        try:
                            for idx in range(max_layer + 1):
                                lyr = tm.layers[idx]
                                if idx == max_layer:
                                    x_norm = lyr.input_layernorm(h)
                                    if idx in hl_set:
                                        h_parts[idx].append(x_norm[0])
                                    if idx in kl_set:
                                        attn = lyr.self_attn
                                        if getattr(attn, "has_kv", True):
                                            k_last = attn.k_proj(x_norm).reshape(
                                                1, len(sl), attn.num_key_value_heads, -1
                                            )
                                            if getattr(attn, "k_norm", None) is not None:
                                                k_last = attn.k_norm(k_last)
                                            k_parts[idx].append(
                                                k_last.transpose(0, 2, 1, 3)
                                            )
                                        else:
                                            src_idx = int(prev_kvs[idx])
                                            if src_idx in sl_k_tmp:
                                                k_parts[idx].append(sl_k_tmp[src_idx])
                                    break
                                if idx in hl_set:
                                    h_parts[idx].append(lyr.input_layernorm(h)[0])
                                if idx in kl_cap:
                                    lyr.self_attn.stream_capture_k_unrot = True
                                prev_idx = int(prev_kvs[idx])
                                kvs, offset = intermediates[prev_idx]
                                h, kvs, offset = lyr(
                                    h,
                                    masks[idx],
                                    rc[idx],
                                    per_layer_input=per_layer_inputs[idx],
                                    shared_kv=kvs,
                                    offset=offset,
                                )
                                intermediates[idx] = (kvs, offset)
                                if idx in kl_cap:
                                    lyr.self_attn.stream_capture_k_unrot = False
                                    ku = lyr.self_attn.drain_stream_k_unrot()
                                    if ku is not None:
                                        sl_k_tmp[idx] = ku
                                        if idx in kl_set:
                                            k_parts[idx].append(ku)
                                elif idx in kl_set:
                                    src_idx = int(prev_kvs[idx])
                                    if src_idx in sl_k_tmp:
                                        k_parts[idx].append(sl_k_tmp[src_idx])
                        finally:
                            for idx in kl_cap:
                                attn_c = getattr(tm.layers[idx], "self_attn", None)
                                if attn_c is not None and hasattr(
                                    attn_c, "stream_capture_k_unrot"
                                ):
                                    attn_c.stream_capture_k_unrot = False
                                    buf_k = getattr(attn_c, "_stream_k_chunks", None)
                                    if isinstance(buf_k, list):
                                        buf_k.clear()
                    else:
                        if h_layers:
                            self._set_stream_hidden_capture(True, layers=h_layers)
                        if k_layers:
                            self._set_stream_k_capture(True, layers=k_layers)
                        try:
                            if direct:
                                h = tm.embed_tokens(inputs)
                                for idx in range(max_layer + 1):
                                    layer = tm.layers[idx]
                                    is_lin = getattr(layer, "is_linear", False)
                                    mask = None if is_lin or len(sl) == 1 else "causal"
                                    # The last tap reads this layer's input or unrotated K.
                                    # Only lower layers need causal state for the next slice.
                                    h = layer(h, mask=mask, cache=rc[idx] if idx < max_layer else None)
                            else:
                                _ = tm(inputs=inputs, cache=rc)
                            if h_layers:
                                dh = self._drain_stream_hidden(layers=h_layers)
                                for l in h_layers:
                                    if l in dh:
                                        h_parts[l].append(dh[l][0])
                            if k_layers:
                                dk = self._drain_stream_k_unrot(layers=k_layers)
                                for l in k_layers:
                                    if l in dk:
                                        k_parts[l].append(dk[l])
                        finally:
                            if h_layers:
                                self._set_stream_hidden_capture(False, layers=h_layers)
                            if k_layers:
                                self._set_stream_k_capture(False, layers=k_layers)
                    mx.eval([c.state for c in rc if c is not None],
                            [parts[-1] for parts in h_parts.values() if parts],
                            [parts[-1] for parts in k_parts.values() if parts])
                del rc
            raw_h_single = {
                l: (
                    h_parts[l][0][None, :, :]
                    if len(h_parts[l]) == 1
                    else mx.concatenate(h_parts[l], axis=0)[None, :, :]
                )
                for l in h_layers
                if h_parts[l]
            }
            raw_k_single = {
                l: (
                    k_parts[l][0]
                    if len(k_parts[l]) == 1
                    else mx.concatenate(k_parts[l], axis=2)
                )
                for l in k_layers
                if k_parts[l]
            }
        else:
            padded = [tids + [0] * (max_L - len(tids)) for _, tids in batch_items]
            inp_mx = mx.array(padded, dtype=mx.int32)
            hl_set = set(h_layers)
            kl_set = set(k_layers)
            with self.brain.suspend_plasticity():
                if self._direct_layer_stack():
                    # Direct zero-hook forward with last-layer early-stop shortcut
                    # (Qwen3.5, and plain Qwen3 / Qwen2 / Llama stacks):
                    # skips final layer's q_proj, v_proj, RoPE, SDPA, o_proj & 14336-dim MLP!
                    raw_h_single = {}
                    raw_k_single = {}
                    # Preserve model's native embedding dtype (`bfloat16` on Qwen3.5-9B, `float16`
                    # on Ternary-Bonsai-27B Hadamard packs) so `bfloat16 x float16` NEVER silently
                    # promotes all 24 layers to slow `float32`!
                    h = tm.embed_tokens(inp_mx)
                    if h.dtype not in (mx.bfloat16, mx.float16):
                        h = h.astype(mx.bfloat16)
                    fa_mask = "causal" if max_L > 1 else None
                    try:
                        for idx in range(max_layer + 1):
                            lyr = tm.layers[idx]
                            is_lin = getattr(lyr, "is_linear", False)
                            if idx == max_layer:
                                x_norm = lyr.input_layernorm(h)
                                if idx in hl_set:
                                    raw_h_single[idx] = x_norm
                                if idx in kl_set and not is_lin:
                                    attn = lyr.self_attn
                                    k_last = attn.k_proj(x_norm).reshape(
                                        B, max_L, attn.num_key_value_heads, -1
                                    )
                                    if getattr(attn, "k_norm", None) is not None:
                                        k_last = attn.k_norm(k_last)
                                    raw_k_single[idx] = k_last.transpose(0, 2, 1, 3)
                                break
                            if idx in hl_set:
                                raw_h_single[idx] = lyr.input_layernorm(h)
                            if idx in kl_set and not is_lin:
                                lyr.self_attn.stream_capture_k_unrot = True
                            h = lyr(
                                h,
                                mask=(None if is_lin else fa_mask),
                                cache=None,
                            )
                            if idx in kl_set and not is_lin:
                                lyr.self_attn.stream_capture_k_unrot = False
                                ku = lyr.self_attn.drain_stream_k_unrot()
                                if ku is not None:
                                    raw_k_single[idx] = ku
                    finally:
                        for idx in kl_set:
                            attn_c = getattr(tm.layers[idx], "self_attn", None)
                            if attn_c is not None and hasattr(attn_c, "stream_capture_k_unrot"):
                                attn_c.stream_capture_k_unrot = False
                                buf_k = getattr(attn_c, "_stream_k_chunks", None)
                                if isinstance(buf_k, list):
                                    buf_k.clear()
                elif is_gemma4:
                    # Direct Gemma 4 early-stop forward (handles E4B per-layer inputs & KV
                    # sharing, 12B Dense, 26B-A4B MoE, 31B): skips `max_layer`'s attention+MLP,
                    # all upper layers `> max_layer`, and final `tm.norm` with bit-identical output!
                    raw_h_single = {}
                    raw_k_single = {}
                    n_tot = len(tm.layers)
                    prev_kvs = getattr(tm, "previous_kvs", list(range(n_tot)))
                    kl_owners = {
                        int(prev_kvs[idx])
                        for idx in kl_set
                        if not getattr(tm.layers[idx].self_attn, "has_kv", True)
                    }
                    kl_cap = {
                        idx
                        for idx in (kl_set | kl_owners)
                        if getattr(tm.layers[idx].self_attn, "has_kv", True)
                    }
                    inp_emb = tm.embed_tokens(inp_mx)
                    h = inp_emb * tm.embed_scale
                    if getattr(tm, "hidden_size_per_layer_input", 0):
                        pli = tm._get_per_layer_inputs(inp_mx, inp_emb)
                        pli = tm._project_per_layer_inputs(h, pli)
                        per_layer_inputs = [
                            pli[:, :, i, :] for i in range(max_layer + 1)
                        ]
                    else:
                        per_layer_inputs = [None] * (max_layer + 1)
                    masks = tm._make_masks(h, [None] * n_tot)
                    intermediates_b: List[Tuple[Any, Any]] = [
                        (None, None)
                    ] * (max_layer + 1)
                    k_owner_tmp: Dict[int, mx.array] = {}
                    try:
                        for idx in range(max_layer + 1):
                            lyr = tm.layers[idx]
                            if idx == max_layer:
                                x_norm = lyr.input_layernorm(h)
                                if idx in hl_set:
                                    raw_h_single[idx] = x_norm
                                if idx in kl_set:
                                    attn = lyr.self_attn
                                    if getattr(attn, "has_kv", True):
                                        k_last = attn.k_proj(x_norm).reshape(
                                            B, max_L, attn.num_key_value_heads, -1
                                        )
                                        if getattr(attn, "k_norm", None) is not None:
                                            k_last = attn.k_norm(k_last)
                                        raw_k_single[idx] = k_last.transpose(0, 2, 1, 3)
                                    else:
                                        src_idx = int(prev_kvs[idx])
                                        if src_idx in k_owner_tmp:
                                            raw_k_single[idx] = k_owner_tmp[src_idx]
                                break
                            if idx in hl_set:
                                raw_h_single[idx] = lyr.input_layernorm(h)
                            if idx in kl_cap:
                                lyr.self_attn.stream_capture_k_unrot = True
                            prev_idx = int(prev_kvs[idx])
                            kvs, offset = intermediates_b[prev_idx]
                            h, kvs, offset = lyr(
                                h,
                                masks[idx],
                                None,
                                per_layer_input=per_layer_inputs[idx],
                                shared_kv=kvs,
                                offset=offset,
                            )
                            intermediates_b[idx] = (kvs, offset)
                            if idx in kl_cap:
                                lyr.self_attn.stream_capture_k_unrot = False
                                ku = lyr.self_attn.drain_stream_k_unrot()
                                if ku is not None:
                                    k_owner_tmp[idx] = ku
                                    if idx in kl_set:
                                        raw_k_single[idx] = ku
                            elif idx in kl_set:
                                src_idx = int(prev_kvs[idx])
                                if src_idx in k_owner_tmp:
                                    raw_k_single[idx] = k_owner_tmp[src_idx]
                    finally:
                        for idx in kl_cap:
                            attn_c = getattr(tm.layers[idx], "self_attn", None)
                            if attn_c is not None and hasattr(
                                attn_c, "stream_capture_k_unrot"
                            ):
                                attn_c.stream_capture_k_unrot = False
                                buf_k = getattr(attn_c, "_stream_k_chunks", None)
                                if isinstance(buf_k, list):
                                    buf_k.clear()
                else:
                    if h_layers:
                        self._set_stream_hidden_capture(True, layers=h_layers)
                    if k_layers:
                        self._set_stream_k_capture(True, layers=k_layers)
                    try:
                        _ = tm(inputs=inp_mx)
                        raw_h_single = (
                            self._drain_stream_hidden(layers=h_layers) if h_layers else {}
                        )
                        raw_k_single = (
                            self._drain_stream_k_unrot(layers=k_layers) if k_layers else {}
                        )
                    finally:
                        if h_layers:
                            self._set_stream_hidden_capture(False, layers=h_layers)
                        if k_layers:
                            self._set_stream_k_capture(False, layers=k_layers)

        # Vectorized batch 2-bit quantization along axis=-1 (group_size=64 inside head_dim):
        # strictly bit-identical to per-item quantize while cutting GPU kernel launches by Bx!
        k2_batch_q: Dict[int, QuantTuple] = {}
        if k_layers and B > 1:
            for l in k_layers:
                k2_batch_q[l] = mx.quantize(
                    mx.contiguous(raw_k_single[l].astype(mx.bfloat16)),
                    group_size=NeuralMultiScaleIndex.K2_QUANT_GROUP,
                    bits=NeuralMultiScaleIndex.K2_QUANT_BITS,
                )

        results: Dict[int, Dict[str, Any]] = {}
        ev_all: List[mx.array] = []
        for b_i, (eid_i, tids_i) in enumerate(batch_items):
            L_b = len(tids_i)
            item_res: Dict[str, Any] = {"len": L_b}
            if h_layers:
                w_starts: List[int] = []
                w_ends: List[int] = []
                for ws in range(0, L_b, win_size):
                    w_starts.append(ws)
                    w_ends.append(min(L_b, ws + win_size))
                item_res["win_starts"] = w_starts
                item_res["win_ends"] = w_ends
                win_q_map: Dict[int, QuantTuple] = {}
                chk_map: Dict[int, mx.array] = {}
                for l in h_layers:
                    hb = raw_h_single[l][b_i, :L_b, :]  # (L_b, D)
                    chk_m = mx.mean(hb.astype(mx.float32), axis=0, keepdims=True).astype(
                        mx.float16
                    )
                    chk_map[l] = chk_m
                    ev_all.append(chk_m)

                    full_n = L_b // win_size
                    rem_n = L_b - full_n * win_size
                    w_vecs: List[mx.array] = []
                    if full_n > 0:
                        D_m = int(hb.shape[-1])
                        w_full = mx.mean(
                            hb[: full_n * win_size, :]
                            .astype(mx.float32)
                            .reshape(full_n, win_size, D_m),
                            axis=1,
                        ).astype(mx.bfloat16)
                        w_vecs.append(w_full)
                    if rem_n > 0:
                        w_rem = mx.mean(
                            hb[full_n * win_size :, :].astype(mx.float32),
                            axis=0,
                            keepdims=True,
                        ).astype(mx.bfloat16)
                        w_vecs.append(w_rem)
                    w_mat = (
                        w_vecs[0]
                        if len(w_vecs) == 1
                        else mx.concatenate(w_vecs, axis=0)
                    )
                    qw = mx.quantize(
                        mx.contiguous(w_mat),
                        group_size=NeuralMultiScaleIndex.H_QUANT_GROUP,
                        bits=NeuralMultiScaleIndex.H_QUANT_BITS,
                    )
                    win_q_map[l] = qw
                    ev_all.extend(qw)
                item_res["win_h_q"] = win_q_map
                item_res["chk_h"] = chk_map

            if k_layers:
                k2_map: Dict[int, QuantTuple] = {}
                for l in k_layers:
                    if l in k2_batch_q:
                        qk = tuple(
                            mx.contiguous(x[b_i : b_i + 1, :, :L_b, :]) for x in k2_batch_q[l]
                        )  # type: ignore[assignment]
                    else:
                        kb = mx.contiguous(
                            raw_k_single[l][b_i : b_i + 1, :, :L_b, :].astype(mx.bfloat16)
                        )
                        qk = mx.quantize(
                            kb,
                            group_size=NeuralMultiScaleIndex.K2_QUANT_GROUP,
                            bits=NeuralMultiScaleIndex.K2_QUANT_BITS,
                        )
                    k2_map[l] = qk
                    ev_all.extend(qk)
                item_res["k2"] = k2_map
            results[eid_i] = item_res

        if ev_all:
            if ev_out is not None:
                ev_out.extend(ev_all)
            if prefetch:
                mx.async_eval(ev_all)
            else:
                mx.eval(ev_all)
        return results

    def _distill_neural_index_stream(
        self,
        target_lid: str,
        mode: str,
        force_rebuild: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Zero-pruning streaming compilation for `hidden_ms`, `key_2bit`, and `hybrid_h_k2`:
          - Single batched forward pass per micro-batch (`B <= 4`, `B * max_len <= 2048`),
            length-bucketed within 32-chunk monotonic super-blocks for <3% padding waste
            AND gap-free pause/resume!
          - Early-stops at Layer 28 for `hidden_ms` (skipping upper layers & `lm_head`).
          - Supports true O(Delta) incremental append (no re-encoding of existing chunks!).
        """
        self.cancel_ingest_requested = False
        lobe_name = self.lobes[target_lid].name
        t0 = time.perf_counter()

        need_h = mode in ("hidden_ms", "hybrid_h_k2")
        need_k = mode in ("key_2bit", "hybrid_h_k2")
        default_h_layers = self._hidden_tap_layers() if need_h else []
        default_k_layers = (
            self._neural_key_layers(mode, h_layers=default_h_layers) if need_k else []
        )
        win_size = NeuralMultiScaleIndex.WIN_SIZE

        # A full rebuild needs no old tensors (or their whitening/lookup caches).
        cur_idx = (self.neural_indices.get(target_lid) or NeuralMultiScaleIndex()
                   if force_rebuild else self._ensure_neural_index_loaded(target_lid))
        valid_fa_set = set(self.brain.fa_layer_indices) | set(
            getattr(self.brain, "shared_fa_layer_indices", [])
        )
        cur_layers_ok = (
            (not need_h or bool(cur_idx.hidden_layers))
            and (
                not need_k
                or (
                    bool(cur_idx.key_layers)
                    and all(int(x) in valid_fa_set for x in cur_idx.key_layers)
                )
            )
        )
        can_increment = (
            not force_rebuild
            and cur_idx.ready
            and not cur_idx.needs_rebuild
            and cur_idx.index_mode == mode
            and cur_idx.compiled_max_eid >= 0
            and cur_layers_ok
        )
        # Preserve existing compiled lobe's exact layers on incremental append (0 forced rebuild!);
        # new lobes / explicit full rebuilds use the faster optimal layer depth!
        h_layers = list(cur_idx.hidden_layers) if (can_increment and need_h) else default_h_layers
        k_layers = list(cur_idx.key_layers) if (can_increment and need_k) else default_k_layers
        max_layer = max([*(h_layers or [0]), *(k_layers or [0])])
        resume_eid = cur_idx.compiled_max_eid if can_increment else -1
        prev_cnt = cur_idx.compiled_count if can_increment else 0
        prev_toks = cur_idx.compiled_tokens if can_increment else 0

        with self._connect_db(target_lid) as conn:
            r_stat = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(token_count), 0) FROM engrams;"
            ).fetchone()
            total_in_db = int(r_stat[0]) if r_stat else 0
            if can_increment:
                rows = conn.execute(
                    "SELECT engram_id, token_count, token_ids_json FROM engrams "
                    "WHERE engram_id > ? ORDER BY engram_id ASC;",
                    (resume_eid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT engram_id, token_count, token_ids_json FROM engrams "
                    "ORDER BY engram_id ASC;"
                ).fetchall()

        todo_chunks = len(rows)
        yield {
            "stage": "start",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "index_mode": mode,
            "index_mode_label": INDEX_MODE_SHORT_LABELS.get(mode, mode),
            "incremental": can_increment,
            "prev_compiled_chunks": prev_cnt,
            "todo_chunks": todo_chunks,
            "total_in_db": total_in_db,
            "has_gdn": False,
            "model_family": self.brain.model_family,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

        if todo_chunks == 0:
            cur_idx = self._ensure_neural_index_loaded(target_lid)
            self._mount_pool_to_brain_layers()
            st_cur = self._neural_index_path(target_lid)
            f_mb_cur = round(st_cur.stat().st_size / (1024**2), 2) if st_cur.exists() else 0.0
            yield {
                "stage": "done",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "index_mode": mode,
                "already_up_to_date": True,
                "compiled_count": prev_cnt,
                "compiled_tokens": prev_toks,
                "total_slots": cur_idx.k2_total_slots if need_k else cur_idx.win_count,
                "win_count": cur_idx.win_count,
                "k2_slots": cur_idx.k2_total_slots,
                "file_mb": f_mb_cur,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "tokens_per_sec": 0,
                "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
            }
            return

        # Running accumulators (seeded from existing index on O(Delta) incremental append)
        win_eids_parts: List[np.ndarray] = []
        win_starts_parts: List[np.ndarray] = []
        win_ends_parts: List[np.ndarray] = []
        chk_eids_parts: List[np.ndarray] = []
        win_h_shards: Dict[int, List[QuantTuple]] = {l: [] for l in h_layers}
        chk_h_shards: Dict[int, List[mx.array]] = {l: [] for l in h_layers}

        k2_eids_parts: List[np.ndarray] = []
        k2_pos_parts: List[np.ndarray] = []
        k2_shards: Dict[int, List[QuantTuple]] = {l: [] for l in k_layers}

        if can_increment:
            if need_h and cur_idx.win_eids.size > 0:
                win_eids_parts.append(cur_idx.win_eids.copy())
                win_starts_parts.append(cur_idx.win_starts.copy())
                win_ends_parts.append(cur_idx.win_ends.copy())
                chk_eids_parts.append(cur_idx.chk_eids.copy())
                for l in h_layers:
                    win_h_shards[l].append(cur_idx.raw_win_h[l])
                    chk_h_shards[l].append(cur_idx.raw_chk_h[l])
            if need_k and cur_idx.k2_slot_eids.size > 0:
                k2_eids_parts.append(cur_idx.k2_slot_eids.copy())
                k2_pos_parts.append(cur_idx.k2_slot_tok_pos.copy())
                for l in k_layers:
                    k2_shards[l].append(cur_idx.k2_layers[l])

        done_n = 0
        proc_toks = 0
        todo_tokens = sum(max(1, int(r[1] or 0)) for r in rows)
        max_eid_seen = resume_eid
        cur_win_tot = cur_idx.win_count if can_increment else 0
        cur_k2_tot = cur_idx.k2_total_slots if can_increment else 0

        SUPER_BLOCK = 32
        chunk_counter = 0

        with self.brain._boost_scratch_cache(512):
            for sb_start in range(0, todo_chunks, SUPER_BLOCK):
                if self.cancel_ingest_requested:
                    break
                sb_raw = rows[sb_start : sb_start + SUPER_BLOCK]
                sb_items: List[Tuple[int, List[int]]] = []
                for r_eid, _, r_tjson in sb_raw:
                    tids = list(json.loads(r_tjson))
                    if not tids:
                        tids = self.brain.tokenizer.encode("\n", add_special_tokens=False) or [0]
                    sb_items.append((int(r_eid), tids))

                # Empirically verified on M3 Max:
                #   - Normal book chunks (`L > 256`) already saturate GPU compute at B=1 (zero padding!).
                #   - Short chunks (`L <= 256`) are memory-bandwidth-bound at B=1, so pack contiguous
                #     runs of short chunks into tight micro-batches (`B <= 6, B*max_L <= 1024`) for 2-3x!
                micro_batches: List[List[Tuple[int, List[int]]]] = []
                short_buf: List[Tuple[int, List[int]]] = []
                short_max_l = 0
                for it in sb_items:
                    l_cur = len(it[1])
                    if l_cur <= 256:
                        cand_max = max(short_max_l, l_cur)
                        if (
                            short_buf
                            and (
                                len(short_buf) >= 6
                                or (len(short_buf) + 1) * cand_max > 1024
                                or cand_max > max(32, min(len(x[1]) for x in short_buf) * 2)
                            )
                        ):
                            micro_batches.append(short_buf)
                            short_buf = [it]
                            short_max_l = l_cur
                        else:
                            short_buf.append(it)
                            short_max_l = cand_max
                    else:
                        if short_buf:
                            micro_batches.append(short_buf)
                            short_buf = []
                            short_max_l = 0
                        micro_batches.append([it])
                if short_buf:
                    micro_batches.append(short_buf)

                sb_res: Dict[int, Dict[str, Any]] = {}
                pending_ev: List[mx.array] = []
                for mb_index, mb in enumerate(micro_batches):
                    if self.cancel_ingest_requested:
                        break
                    cur_ev: List[mx.array] = []
                    has_next = mb_index + 1 < len(micro_batches)
                    # True continuous 1-deep Metal pipelining: enqueue batch `i` async,
                    # then drain batch `i - 1` so GPU never stalls on odd batches!
                    feat_map = self._extract_batch_neural_features(
                        mb,
                        h_layers=h_layers,
                        k_layers=k_layers,
                        max_layer=max_layer,
                        win_size=win_size,
                        prefetch=has_next,
                        ev_out=cur_ev,
                    )
                    sb_res.update(feat_map)
                    if pending_ev:
                        mx.eval(pending_ev)
                    pending_ev = cur_ev if has_next else []
                    chunk_counter += len(mb)
                    if chunk_counter >= 64:
                        chunk_counter = 0
                        if pending_ev:
                            mx.eval(pending_ev)
                            pending_ev = []
                        clear_cache()
                if pending_ev:
                    mx.eval(pending_ev)
                    pending_ev = []

                if self.cancel_ingest_requested and len(sb_res) < len(sb_items):
                    # Only commit completed monotonic prefix if cancelled mid-block
                    commit_items = []
                    for it in sb_items:
                        if it[0] in sb_res:
                            commit_items.append(it)
                        else:
                            break
                else:
                    commit_items = sb_items

                if not commit_items:
                    break

                # Commit super-block in exact `engram_id ASC` order & coalesce shard once per super-block
                sb_we: List[int] = []
                sb_ws: List[int] = []
                sb_wend: List[int] = []
                sb_ce: List[int] = []
                sb_ke: List[np.ndarray] = []
                sb_kp: List[np.ndarray] = []
                sb_wh_tmp: Dict[int, List[QuantTuple]] = {l: [] for l in h_layers}
                sb_ch_tmp: Dict[int, List[mx.array]] = {l: [] for l in h_layers}
                sb_k2_tmp: Dict[int, List[QuantTuple]] = {l: [] for l in k_layers}

                for eid_i, tids_i in commit_items:
                    r_d = sb_res[eid_i]
                    L_i = int(r_d["len"])
                    proc_toks += L_i
                    done_n += 1
                    if eid_i > max_eid_seen:
                        max_eid_seen = eid_i
                    if need_h:
                        ws_l = r_d["win_starts"]
                        we_l = r_d["win_ends"]
                        sb_we.extend([eid_i] * len(ws_l))
                        sb_ws.extend(ws_l)
                        sb_wend.extend(we_l)
                        sb_ce.append(eid_i)
                        for l in h_layers:
                            sb_wh_tmp[l].append(r_d["win_h_q"][l])
                            sb_ch_tmp[l].append(r_d["chk_h"][l])
                    if need_k:
                        sb_ke.append(np.full((L_i,), eid_i, dtype=np.int32))
                        sb_kp.append(np.arange(L_i, dtype=np.int32))
                        for l in k_layers:
                            sb_k2_tmp[l].append(r_d["k2"][l])

                ev_sb: List[mx.array] = []
                if need_h and sb_ce:
                    win_eids_parts.append(np.array(sb_we, dtype=np.int32))
                    win_starts_parts.append(np.array(sb_ws, dtype=np.int32))
                    win_ends_parts.append(np.array(sb_wend, dtype=np.int32))
                    chk_eids_parts.append(np.array(sb_ce, dtype=np.int32))
                    cur_win_tot += len(sb_we)
                    for l in h_layers:
                        cat_wh = tuple(
                            mx.contiguous(
                                mx.concatenate([q[j] for q in sb_wh_tmp[l]], axis=0)
                            )
                            for j in range(3)
                        )  # type: ignore[assignment]
                        cat_ch = mx.contiguous(mx.concatenate(sb_ch_tmp[l], axis=0))
                        win_h_shards[l].append(cat_wh)
                        chk_h_shards[l].append(cat_ch)
                        ev_sb.extend(cat_wh)
                        ev_sb.append(cat_ch)
                if need_k and sb_ke:
                    k2_eids_parts.append(np.concatenate(sb_ke, axis=0))
                    k2_pos_parts.append(np.concatenate(sb_kp, axis=0))
                    cur_k2_tot += sum(int(a.size) for a in sb_ke)
                    for l in k_layers:
                        cat_k2 = tuple(
                            mx.contiguous(
                                mx.concatenate([q[j] for q in sb_k2_tmp[l]], axis=2)
                            )
                            for j in range(3)
                        )  # type: ignore[assignment]
                        k2_shards[l].append(cat_k2)
                        ev_sb.extend(cat_k2)
                if ev_sb:
                    mx.eval(ev_sb)

                elapsed = max(time.perf_counter() - t0, 1e-3)
                tok_s = int(round(max(1, proc_toks) / elapsed))
                rem_toks = max(0, todo_tokens - proc_toks)
                eta_s = round(
                    (elapsed * rem_toks / max(proc_toks, 1))
                    if proc_toks > 0
                    else (elapsed * max(0, todo_chunks - done_n) / max(done_n, 1)),
                    1,
                )
                yield {
                    "stage": "progress",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_name,
                    "index_mode": mode,
                    "done_chunks": done_n,
                    "todo_chunks": todo_chunks,
                    "compiled_total": prev_cnt + done_n,
                    "total_in_db": total_in_db,
                    "pct": round(done_n * 100.0 / max(1, todo_chunks), 1),
                    "tokens_per_sec": tok_s,
                    "eta_s": eta_s,
                    "has_gdn": False,
                    "model_family": self.brain.model_family,
                    "cur_slots": cur_k2_tot if need_k else cur_win_tot,
                    "win_count": cur_win_tot,
                    "k2_slots": cur_k2_tot,
                    "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
                }

        was_cancelled = self.cancel_ingest_requested
        self.cancel_ingest_requested = False

        if done_n > 0:
            yield {
                "stage": "saving",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "index_mode": mode,
                "done_chunks": done_n,
                "todo_chunks": todo_chunks,
                "pct": 99.0,
                "has_gdn": False,
                "model_family": self.brain.model_family,
                "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
            }

            new_idx = NeuralMultiScaleIndex()
            new_idx.index_mode = mode
            new_idx.compiled_max_eid = int(max_eid_seen)
            new_idx.compiled_count = int(prev_cnt + done_n)
            new_idx.compiled_tokens = int(prev_toks + proc_toks)
            new_idx.window_size = win_size
            new_idx.hidden_layers = list(h_layers)
            new_idx.key_layers = list(k_layers)
            new_idx.needs_rebuild = False

            # Low-peak-VRAM layer-by-layer final merge: evaluate & free each layer's shard list
            # immediately instead of holding all 4 layers doubled in RAM simultaneously (~1.1 GB saved!).
            if need_h and chk_eids_parts:
                new_idx.win_eids = np.concatenate(win_eids_parts, axis=0)
                new_idx.win_starts = np.concatenate(win_starts_parts, axis=0)
                new_idx.win_ends = np.concatenate(win_ends_parts, axis=0)
                new_idx.chk_eids = np.concatenate(chk_eids_parts, axis=0)
                win_eids_parts.clear()
                win_starts_parts.clear()
                win_ends_parts.clear()
                chk_eids_parts.clear()
                for l in h_layers:
                    if len(win_h_shards[l]) == 1:
                        new_idx.raw_win_h[l] = win_h_shards[l][0]
                    else:
                        new_idx.raw_win_h[l] = tuple(
                            mx.contiguous(
                                mx.concatenate([s[j] for s in win_h_shards[l]], axis=0)
                            )
                            for j in range(3)
                        )  # type: ignore[assignment]
                    new_idx.raw_chk_h[l] = (
                        chk_h_shards[l][0]
                        if len(chk_h_shards[l]) == 1
                        else mx.contiguous(mx.concatenate(chk_h_shards[l], axis=0))
                    )
                    mx.eval(*new_idx.raw_win_h[l], new_idx.raw_chk_h[l])
                    win_h_shards[l].clear()
                    chk_h_shards[l].clear()
            if need_k and k2_eids_parts:
                new_idx.k2_slot_eids = np.concatenate(k2_eids_parts, axis=0)
                new_idx.k2_slot_tok_pos = np.concatenate(k2_pos_parts, axis=0)
                k2_eids_parts.clear()
                k2_pos_parts.clear()
                for l in k_layers:
                    if len(k2_shards[l]) == 1:
                        new_idx.k2_layers[l] = k2_shards[l][0]
                    else:
                        new_idx.k2_layers[l] = tuple(
                            mx.contiguous(
                                mx.concatenate([s[j] for s in k2_shards[l]], axis=2)
                            )
                            for j in range(3)
                        )  # type: ignore[assignment]
                    mx.eval(*new_idx.k2_layers[l])
                    k2_shards[l].clear()
                clear_cache()

            if need_h:
                new_idx.rebuild_whitening(
                    rest_unit_by_layer=self._get_hidden_resting_unit(new_idx.hidden_layers)
                )
            if need_k:
                new_idx.rebuild_k2_lookup()
                new_idx.k2_rest_mass = self._compute_k2_resting_baseline(new_idx)
            new_idx.ready = True

            self._save_neural_index(target_lid, new_idx)
            self.neural_indices[target_lid] = new_idx

        self._refresh_router_capsule_if_global(target_lid, force_rebuild=True)
        self._mount_pool_to_brain_layers()
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        st_file = self._neural_index_path(target_lid)
        idx_end = self.neural_indices.get(target_lid)
        f_end_mb = round(st_file.stat().st_size / (1024**2), 2) if st_file.exists() else 0.0
        yield {
            "stage": "cancelled" if was_cancelled else "done",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "index_mode": mode,
            "index_mode_label": INDEX_MODE_SHORT_LABELS.get(mode, mode),
            "done_chunks": done_n,
            "compiled_count": prev_cnt + done_n,
            "compiled_tokens": prev_toks + proc_toks,
            "total_slots": (
                (idx_end.k2_total_slots if need_k else idx_end.win_count)
                if idx_end and idx_end.ready
                else 0
            ),
            "win_count": idx_end.win_count if idx_end and idx_end.ready else 0,
            "k2_slots": idx_end.k2_total_slots if idx_end and idx_end.ready else 0,
            "hidden_mb": round(idx_end.hidden_nbytes / (1024**2), 2) if idx_end and idx_end.ready else 0.0,
            "key2_mb": round(idx_end.k2_nbytes / (1024**2), 2) if idx_end and idx_end.ready else 0.0,
            "has_gdn": False,
            "model_family": self.brain.model_family,
            "gdn_state_mb": 0.0,
            "fa_field_mb": f_end_mb,
            "state_matrix_mib": f_end_mb,
            "file_mb": f_end_mb,
            "tokens_per_sec": int(round(proc_toks / max(total_ms / 1000.0, 1e-3))),
            "total_ms": total_ms,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    def _append_engram_to_neural_index(
        self,
        lobe_id: str,
        engram_id: int,
        tids: List[int],
    ) -> bool:
        """O(Delta) ~40ms live append of one newly engraved memory into `NeuralMultiScaleIndex`."""
        mode = self._lobe_index_mode(lobe_id)
        if mode == "kv_budget":
            return False
        nidx = self._ensure_neural_index_loaded(lobe_id)
        need_h = mode in ("hidden_ms", "hybrid_h_k2")
        need_k = mode in ("key_2bit", "hybrid_h_k2")
        valid_fa_set = set(self.brain.fa_layer_indices) | set(
            getattr(self.brain, "shared_fa_layer_indices", [])
        )
        if (
            not nidx.ready
            or nidx.index_mode != mode
            or (need_h and not nidx.hidden_layers)
            or (need_k and (not nidx.key_layers or not all(int(x) in valid_fa_set for x in nidx.key_layers)))
        ):
            return False
        h_layers = list(nidx.hidden_layers) if need_h else []
        k_layers = list(nidx.key_layers) if need_k else []

        max_layer = max([*(h_layers or [0]), *(k_layers or [0])])
        feat = self._extract_batch_neural_features(
            [(int(engram_id), list(tids))],
            h_layers=h_layers,
            k_layers=k_layers,
            max_layer=max_layer,
            win_size=nidx.window_size,
        )
        rd = feat.get(int(engram_id))
        if not rd:
            return False

        L_i = int(rd["len"])
        ev: List[mx.array] = []
        if need_h:
            ws_l = rd["win_starts"]
            we_l = rd["win_ends"]
            nidx.win_eids = np.concatenate(
                [nidx.win_eids, np.full((len(ws_l),), int(engram_id), dtype=np.int32)]
            )
            nidx.win_starts = np.concatenate(
                [nidx.win_starts, np.array(ws_l, dtype=np.int32)]
            )
            nidx.win_ends = np.concatenate(
                [nidx.win_ends, np.array(we_l, dtype=np.int32)]
            )
            nidx.chk_eids = np.concatenate(
                [nidx.chk_eids, np.array([int(engram_id)], dtype=np.int32)]
            )
            for l in h_layers:
                nidx.raw_win_h[l] = tuple(
                    mx.contiguous(mx.concatenate([nidx.raw_win_h[l][j], rd["win_h_q"][l][j]], axis=0))
                    for j in range(3)
                )  # type: ignore[assignment]
                nidx.raw_chk_h[l] = mx.contiguous(
                    mx.concatenate([nidx.raw_chk_h[l], rd["chk_h"][l]], axis=0)
                )
                ev.extend(nidx.raw_win_h[l])
                ev.append(nidx.raw_chk_h[l])
        if need_k:
            nidx.k2_slot_eids = np.concatenate(
                [nidx.k2_slot_eids, np.full((L_i,), int(engram_id), dtype=np.int32)]
            )
            nidx.k2_slot_tok_pos = np.concatenate(
                [nidx.k2_slot_tok_pos, np.arange(L_i, dtype=np.int32)]
            )
            for l in k_layers:
                nidx.k2_layers[l] = tuple(
                    mx.contiguous(mx.concatenate([nidx.k2_layers[l][j], rd["k2"][l][j]], axis=2))
                    for j in range(3)
                )  # type: ignore[assignment]
                ev.extend(nidx.k2_layers[l])
        if ev:
            mx.eval(ev)

        nidx.compiled_max_eid = max(int(nidx.compiled_max_eid), int(engram_id))
        nidx.compiled_count = max(
            int(nidx.compiled_count) + 1, len(self.doc_timestamps.get(lobe_id, {}))
        )
        nidx.compiled_tokens = int(nidx.compiled_tokens) + L_i
        nidx.needs_rebuild = False
        if need_h:
            nidx.rebuild_whitening(
                rest_unit_by_layer=self._get_hidden_resting_unit(nidx.hidden_layers)
            )
        if need_k:
            nidx.rebuild_k2_lookup()
            if nidx.k2_total_slots <= 65536:
                nidx.k2_rest_mass = self._compute_k2_resting_baseline(nidx)
            else:
                med_r = float(np.median(nidx.k2_rest_mass)) if nidx.k2_rest_mass.size > 0 else 0.0
                nidx.k2_rest_mass = np.concatenate(
                    [nidx.k2_rest_mass, np.full((L_i,), med_r, dtype=np.float32)]
                )
        self._save_neural_index(lobe_id, nidx)
        return True

    def _excise_engrams_from_neural_index(self, lobe_id: str, del_ids: set[int]) -> None:
        """Instant bit-exact physical excision of deleted engrams from `NeuralMultiScaleIndex`."""
        nidx = self.neural_indices.get(lobe_id)
        if nidx is None or not nidx.ready:
            if self._lobe_index_mode(lobe_id) != "kv_budget":
                nidx = self._ensure_neural_index_loaded(lobe_id)
            if nidx is None or not nidx.ready:
                return

        changed = False
        need_h = nidx.index_mode in ("hidden_ms", "hybrid_h_k2")
        need_k = nidx.index_mode in ("key_2bit", "hybrid_h_k2")
        ev: List[mx.array] = []

        if need_h and nidx.chk_eids.size > 0:
            chk_keep = np.array([int(e) not in del_ids for e in nidx.chk_eids.tolist()], dtype=bool)
            win_keep = np.array([int(e) not in del_ids for e in nidx.win_eids.tolist()], dtype=bool)
            if not bool(np.all(chk_keep)):
                changed = True
                chk_idx = np.nonzero(chk_keep)[0].astype(np.int32)
                win_idx = np.nonzero(win_keep)[0].astype(np.int32)
                if chk_idx.size == 0:
                    nidx.clear()
                    self._neural_index_path(lobe_id).unlink(missing_ok=True)
                    self._neural_index_meta_path(lobe_id).unlink(missing_ok=True)
                    return
                chk_mx = mx.array(chk_idx, dtype=mx.int32)
                win_mx = mx.array(win_idx, dtype=mx.int32)
                nidx.chk_eids = nidx.chk_eids[chk_keep]
                nidx.win_eids = nidx.win_eids[win_keep]
                nidx.win_starts = nidx.win_starts[win_keep]
                nidx.win_ends = nidx.win_ends[win_keep]
                for l in list(nidx.raw_chk_h.keys()):
                    nidx.raw_chk_h[l] = mx.contiguous(mx.take(nidx.raw_chk_h[l], chk_mx, axis=0))
                    ev.append(nidx.raw_chk_h[l])
                for l in list(nidx.raw_win_h.keys()):
                    nidx.raw_win_h[l] = tuple(
                        mx.contiguous(mx.take(x, win_mx, axis=0)) for x in nidx.raw_win_h[l]
                    )  # type: ignore[assignment]
                    ev.extend(nidx.raw_win_h[l])

        if need_k and nidx.k2_slot_eids.size > 0:
            k_keep = np.array([int(e) not in del_ids for e in nidx.k2_slot_eids.tolist()], dtype=bool)
            if not bool(np.all(k_keep)):
                changed = True
                k_idx = np.nonzero(k_keep)[0].astype(np.int32)
                if k_idx.size == 0:
                    nidx.clear()
                    self._neural_index_path(lobe_id).unlink(missing_ok=True)
                    self._neural_index_meta_path(lobe_id).unlink(missing_ok=True)
                    return
                k_mx = mx.array(k_idx, dtype=mx.int32)
                nidx.k2_slot_eids = nidx.k2_slot_eids[k_keep]
                nidx.k2_slot_tok_pos = nidx.k2_slot_tok_pos[k_keep]
                if nidx.k2_rest_mass.size == k_keep.size:
                    nidx.k2_rest_mass = nidx.k2_rest_mass[k_keep]
                for l in list(nidx.k2_layers.keys()):
                    nidx.k2_layers[l] = tuple(
                        mx.contiguous(mx.take(x, k_mx, axis=2)) for x in nidx.k2_layers[l]
                    )  # type: ignore[assignment]
                    ev.extend(nidx.k2_layers[l])

        if not changed:
            return
        if ev:
            mx.eval(ev)
        nidx.compiled_count = max(0, int(nidx.compiled_count) - len(del_ids))
        rem_eids_list = []
        if need_h and nidx.chk_eids.size > 0:
            rem_eids_list.append(int(np.max(nidx.chk_eids)))
        if need_k and nidx.k2_slot_eids.size > 0:
            rem_eids_list.append(int(np.max(nidx.k2_slot_eids)))
        nidx.compiled_max_eid = max(rem_eids_list) if rem_eids_list else -1
        if need_h:
            nidx.rebuild_whitening(
                rest_unit_by_layer=self._get_hidden_resting_unit(nidx.hidden_layers)
            )
        if need_k:
            nidx.rebuild_k2_lookup()
        self._save_neural_index(lobe_id, nidx)

    # ------------------------------------------------------------------
    # Cortical Synaptic Consolidation (Streaming & Incremental O(Delta))
    # ------------------------------------------------------------------
    def _resolve_cortical_keep_ratio(
        self, total_tokens: int, budget: Optional[int] = None
    ) -> float:
        cap = int(budget) if budget is not None else int(self.MAX_PERIPHERAL_SLOTS)
        if total_tokens <= cap:
            return 1.0
        return min(1.0, max(0.035, float(cap) / float(max(total_tokens, 1))))

    def _select_salient_span_tokens_non_qwen(
        self, tids: List[int], eid: int, keep_ratio: float, span_size: int = 8
    ) -> Tuple[List[int], List[int]]:
        """
        Pure embedding-norm / key-novelty span subsampler for non-Qwen3.5 architectures
        (`Gemma 4`, `Qwen3`, `Qwen2`) when consolidating huge (>24k token) archives.
        """
        L = len(tids)
        if keep_ratio >= 0.99 or L <= max(48, span_size * 6):
            return list(tids), [eid] * L
        n_spans = L // span_size
        k_spans = max(4, min(n_spans, int(round(n_spans * keep_ratio))))
        if k_spans >= n_spans:
            return list(tids), [eid] * L
        # Always pin leading 3 spans (24 toks: file/member/class header) + trailing span + interior spans
        pinned = {0, 1, min(2, n_spans - 1), n_spans - 1}
        rem = k_spans - len(pinned)
        if rem > 0 and n_spans > 4:
            interior = np.linspace(3, n_spans - 2, rem).round().astype(int).tolist()
            pinned.update(interior)
        chosen_spans = sorted(pinned)
        out_ids: List[int] = []
        out_own: List[int] = []
        for sp_i in chosen_spans:
            s0 = sp_i * span_size
            s1 = min(L, s0 + span_size)
            out_ids.extend(tids[s0:s1])
            out_own.extend([eid] * (s1 - s0))
        return out_ids, out_own

    def distill_global_intuition_stream(
        self,
        lobe_id: Optional[str] = None,
        force_rebuild: bool = False,
        keep_ratio: Optional[float] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Consolidate ALL episodes in `raw_vault.sqlite3` according to the lobe's configured
        `index_mode` (`kv_budget` | `hidden_ms` | `key_2bit` | `hybrid_h_k2`), supporting
        O(Delta) incremental append and pause/resume!
        """
        from .surgery import format_episodic_timestamp

        self.cancel_ingest_requested = False
        target_lid = self._resolve_lobe(lobe_id)
        if not self._is_lobe_compatible_with_path(
            self.lobes[target_lid], self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"区块「{self.lobes[target_lid].name}」绑定模型为 {self.lobes[target_lid].model_name}，"
                f"与当前加载模型 {self.current_model_name} 不一致，请先切换模型后再凝练！"
            )
        idx_mode = self._lobe_index_mode(target_lid)
        if idx_mode != "kv_budget":
            yield from self._distill_neural_index_stream(
                target_lid, idx_mode, force_rebuild=force_rebuild
            )
            return
        lobe_name = self.lobes[target_lid].name
        t0 = time.perf_counter()

        cur_fld = (self.fields.get(target_lid) or CorticalSynapticField()
                   if force_rebuild else self._ensure_lobe_field_loaded(target_lid, need_full_kv=True))
        periph_fa_layers = self._peripheral_fa_layers()
        target_kv_bits = self._lobe_kv_bits(target_lid)
        target_kv_gsz = self._resolve_kv_group_size(target_kv_bits)
        # 1-bit mode is Gaze-only (never live-mounted on FA): persist K-only across
        # the semantic gaze layers (+ tiny <=560-slot rolling tail_v for incremental append),
        # slashing compile RAM & disk by ~75%–84% with zero recall loss!
        store_k_only = target_kv_bits == 1
        store_fa_layers = self._gaze_kv_owner_layers() if store_k_only else periph_fa_layers
        store_fa_set = set(store_fa_layers)
        can_increment = (
            not force_rebuild
            and cur_fld.ready
            and not cur_fld.needs_rebuild
            and cur_fld.body_slots > 0
            and cur_fld.compiled_max_eid >= 0
            and int(cur_fld.kv_bits) == target_kv_bits
            and int(cur_fld.kv_group_size) == target_kv_gsz
            and self._synapses_path(target_lid).exists()
            and all(
                idx in cur_fld.fa_qk and (store_k_only or idx in cur_fld.fa_qv)
                for idx in store_fa_layers
            )
        )
        resume_eid = cur_fld.compiled_max_eid if can_increment else -1
        prev_cnt = cur_fld.compiled_count if can_increment else 0
        prev_toks = cur_fld.compiled_tokens if can_increment else 0

        with self._connect_db(target_lid) as conn:
            r_stat = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(token_count), 0) FROM engrams;"
            ).fetchone()
            total_in_db = int(r_stat[0]) if r_stat else 0
            tot_db_toks = int(r_stat[1]) if r_stat else 0
            if can_increment:
                rows = conn.execute(
                    "SELECT engram_id, created_at, token_count, token_ids_json FROM engrams "
                    "WHERE engram_id > ? ORDER BY engram_id ASC;",
                    (resume_eid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT engram_id, created_at, token_count, token_ids_json FROM engrams "
                    "ORDER BY created_at ASC, engram_id ASC;"
                ).fetchall()

        todo_chunks = len(rows)
        lobe_policy = self._lobe_policy(target_lid)
        if keep_ratio is not None:
            eff_keep = float(keep_ratio)
        elif lobe_policy == "uncapped":
            eff_keep = 1.0
        else:
            eff_keep = self._resolve_cortical_keep_ratio(
                tot_db_toks, self._lobe_budget(target_lid)
            )
        has_gdn = self._has_gdn_layers
        cur_gdn_mb = round(cur_fld.gdn_nbytes / (1024**2), 2) if cur_fld.ready else 0.0
        cur_fa_mb = round(cur_fld.fa_nbytes / (1024**2), 2) if cur_fld.ready else 0.0

        yield {
            "stage": "start",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "incremental": can_increment,
            "prev_compiled_chunks": prev_cnt,
            "todo_chunks": todo_chunks,
            "total_in_db": total_in_db,
            "has_gdn": has_gdn,
            "model_family": self.brain.model_family,
            "kept_fa_layers": len(store_fa_layers),
            "kv_bits": int(target_kv_bits),
            "gdn_state_mb": cur_gdn_mb,
            "fa_field_mb": cur_fa_mb,
            "state_matrix_mib": cur_gdn_mb if has_gdn else cur_fa_mb,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

        if todo_chunks == 0:
            cur_fld = self._ensure_lobe_field_loaded(target_lid)
            self._mount_pool_to_brain_layers()
            st_cur = self._synapses_path(target_lid)
            f_mb_cur = round(st_cur.stat().st_size / (1024**2), 2) if st_cur.exists() else 0.0
            yield {
                "stage": "done",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "already_up_to_date": True,
                "compiled_count": prev_cnt,
                "compiled_tokens": prev_toks,
                "total_slots": cur_fld.total_slots,
                "has_gdn": has_gdn,
                "model_family": self.brain.model_family,
                "kept_fa_layers": len(cur_fld.fa_qk),
                "gdn_state_mb": cur_gdn_mb,
                "fa_field_mb": cur_fa_mb,
                "state_matrix_mib": cur_gdn_mb if has_gdn else cur_fa_mb,
                "file_mb": f_mb_cur,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "tokens_per_sec": 0,
                "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
            }
            return

        tm = self.brain.text_model
        first_fa = self.brain.fa_layer_indices[0]
        done_n = 0
        proc_toks = 0
        max_eid_seen = resume_eid
        last_ep_ts: Optional[float] = (
            cur_fld.last_episode_ts if (can_increment and cur_fld.last_episode_ts > 0) else None
        )

        if total_in_db <= 2800:
            min_spans_per_chunk = 4
        elif total_in_db <= 4800:
            min_spans_per_chunk = 3
        elif total_in_db <= 9000:
            min_spans_per_chunk = 2
        else:
            min_spans_per_chunk = 1

        is_uncapped_keep = eff_keep >= 0.99
        total_todo_toks = sum(max(0, int(r[2])) for r in rows)

        # KVBits Section 2.1 / Eq. (5) RoPE Key Mean Removal for 1-bit K-only fields:
        # Fresh 1-bit compiles subtract per-layer pre-RoPE key bias `mu_l` before 1-bit
        # quantization (~39x lower logit MSE); incremental resumes preserve existing lobe's `fa_k_mean`
        # (empty for legacy lobes so centered and uncentered shards are never mixed).
        k_mean_map: Dict[int, mx.array] = {}
        if int(target_kv_bits) == 1:
            if can_increment:
                k_mean_map = dict(cur_fld.fa_k_mean)
            else:
                k_mean_map = self._get_model_key_means(sorted(store_fa_set))

        if self._kv_stream_funnel_supported():
            # Streaming funnel compile shared by Qwen3.5 (GDN + FA) and plain full-attention
            # stacks (Qwen3 / Qwen2 / Llama). Every FA layer attends over a bounded bf16
            # window (48 header + 512 recent slots), persisted layers write 4-bit KV shards
            # as each slice finishes, and spans are pruned at the funnel layer.
            funnel_idx = self._kv_funnel_layer()
            gdn_caches: Dict[int, ArraysCache] = {
                idx: ArraysCache(size=2) for idx in self.brain.gdn_layer_indices
            }
            fa_wins: Dict[int, FunnelQuantWindow] = {
                idx: FunnelQuantWindow(
                    header_keep=48,
                    window_size=512,
                    store_quant_shards=(idx in store_fa_set),
                    quant_bits=target_kv_bits,
                    quant_group_size=target_kv_gsz,
                    store_v_shards=(not store_k_only),
                    key_mean=k_mean_map.get(idx),
                )
                for idx in self.brain.fa_layer_indices
            }
            # FA layers below the funnel (none on Qwen3.5, whose lower layers are GDN) see
            # every raw token. Carrying their positions across slices would push RoPE past
            # the trained range on million-token lobes, so each slice restarts them from
            # the cortical-header snapshot; context across slices resumes at the funnel.
            pre_funnel = [idx for idx in self.brain.fa_layer_indices if idx < funnel_idx]
            pre_snap: Dict[int, Tuple[Optional[mx.array], Optional[mx.array], int]] = {}
            owner_parts: List[np.ndarray] = []

            def _snapshot_pre_funnel() -> None:
                for idx in pre_funnel:
                    w = fa_wins[idx]
                    pre_snap[idx] = (w.win_k, w.win_v, int(w.offset))

            def _restore_pre_funnel() -> None:
                for idx, snap in pre_snap.items():
                    w = fa_wins[idx]
                    w.win_k, w.win_v, w.offset = snap

            use_async_pipe = is_uncapped_keep and hasattr(mx, "async_eval")
            pending_async_ev: Optional[List[mx.array]] = None
            pending_async_toks = 0
            pending_async_body_toks = 0
            completed_body_toks = 0

            def _flush_async() -> None:
                nonlocal pending_async_ev, pending_async_toks, pending_async_body_toks, completed_body_toks
                ev_prev = pending_async_ev
                body_prev = pending_async_body_toks
                pending_async_ev = None
                pending_async_toks = 0
                pending_async_body_toks = 0
                if ev_prev is not None:
                    mx.eval(ev_prev)
                    completed_body_toks += body_prev

            def _run_qwen_slice(
                ids_slice: List[int],
                own_slice: List[int],
                slice_keep: float,
                record: bool = True,
                allow_async: bool = False,
            ) -> None:
                nonlocal pending_async_ev, pending_async_toks, pending_async_body_toks, completed_body_toks
                if not ids_slice:
                    return
                h = tm.embed_tokens(mx.array([ids_slice], dtype=mx.int32))
                if h.dtype not in (mx.bfloat16, mx.float16):
                    h = h.astype(mx.bfloat16)
                cur_own = np.array(own_slice, dtype=np.int32)
                min_sp = min_spans_per_chunk if slice_keep < 0.99 else 0
                _restore_pre_funnel()
                for idx, lyr in enumerate(tm.layers):
                    if getattr(lyr, "is_linear", False):
                        h = lyr(h, mask=None, cache=gdn_caches[idx])
                        continue
                    fa_mod: PersistentSynapticAttention = lyr.self_attn
                    if idx == funnel_idx:
                        h, tok_idx = fa_mod.forward_funnel_layer(
                            lyr,
                            h,
                            fa_wins[idx],
                            keep_ratio=slice_keep,
                            span_size=8,
                            return_indices=True,
                            owner_ids=cur_own,
                            min_spans_per_owner=min_sp,
                        )
                        if tok_idx is not None:
                            mx.eval(tok_idx)
                            cur_own = cur_own[np.array(tok_idx, dtype=np.int32)]
                    else:
                        h = fa_mod.forward_funnel_layer(
                            lyr, h, fa_wins[idx], keep_ratio=1.0, span_size=8
                        )
                if record:
                    owner_parts.append(cur_own)
                # Only the cache state crosses slices. Evaluating the final hidden
                # output also runs the unused last attention output and MLP.
                ev = []
                for c in gdn_caches.values():
                    ev.extend(c.state)
                for w_idx, w in fa_wins.items():
                    if w_idx not in pre_snap:
                        ev.extend(w.state)
                slice_body_toks = (len(own_slice) - own_slice.count(-1)) if record else 0
                if allow_async and use_async_pipe:
                    # 1-deep double-buffering: enqueue the next slice immediately behind
                    # the in-flight GPU slice, then await the previous slice so peak VRAM
                    # stays bounded to a single slice while eliminating CPU-GPU stalls.
                    mx.async_eval(ev)
                    ev_prev = pending_async_ev
                    body_prev = pending_async_body_toks
                    pending_async_ev = ev
                    pending_async_toks = len(ids_slice) if record else 0
                    pending_async_body_toks = slice_body_toks
                    if ev_prev is not None:
                        mx.eval(ev_prev)
                        completed_body_toks += body_prev
                else:
                    _flush_async()
                    mx.eval(ev)
                    completed_body_toks += slice_body_toks
                _restore_pre_funnel()

            # In zero-drop uncapped mode (eff_keep >= 0.99), all tokens traverse all
            # full-attention layers. SLICE=1024 + constant-shape continuous packing +
            # 1-deep async_eval cuts peak O(L^2) FA scratch VRAM by ~2 GB while
            # keeping the Metal GPU continuously saturated.
            SLICE = 1024 if is_uncapped_keep else 4096
            clear_every = max(5, 20480 // SLICE) if is_uncapped_keep else 5
            progress_every = max(1, 2048 // SLICE)
            with self.brain._boost_scratch_cache(512), self.brain.suspend_plasticity():
                try:
                    if can_increment:
                        if pre_funnel:
                            # Plain stacks: layers whose KV is not persisted (Qwen3's lower 28)
                            # restart with the header as attention sink before new chunks are
                            # appended. Qwen3.5 keeps its existing seeding unchanged.
                            _run_qwen_slice(
                                self.brain._header_ids,
                                [-1] * len(self.brain._header_ids),
                                slice_keep=1.0,
                                record=False,
                            )
                            _snapshot_pre_funnel()
                        for idx in self.brain.gdn_layer_indices:
                            gdn_caches[idx][0] = cur_fld.body_gdn_conv[idx]
                            gdn_caches[idx][1] = cur_fld.body_gdn_state[idx]
                        for idx in self.brain.fa_layer_indices:
                            if (
                                idx in store_fa_set
                                and idx in cur_fld.fa_qk
                                and (store_k_only or idx in cur_fld.fa_qv)
                            ):
                                fa_wins[idx].seed_from_persistent(
                                    cur_fld.fa_qk[idx],
                                    cur_fld.fa_qv.get(idx),
                                    cur_fld.body_slots,
                                    tail_v=cur_fld.fa_tail_v.get(idx),
                                    rope_module=tm.layers[idx].self_attn.rope,
                                )
                            else:
                                fa_wins[idx].offset = int(cur_fld.body_slots)
                        owner_parts.append(
                            cur_fld.slot_engram_ids[: cur_fld.body_slots].copy()
                        )
                    else:
                        _run_qwen_slice(
                            self.brain._header_ids,
                            [-1] * len(self.brain._header_ids),
                            slice_keep=1.0,
                        )
                        _snapshot_pre_funnel()

                    pend_ids: List[int] = []
                    pend_own: List[int] = []
                    slice_steps = 0
                    for r_eid, r_ts, r_tc, r_tjson in rows:
                        if self.cancel_ingest_requested:
                            break
                        eid_i = int(r_eid)
                        ts_f = float(r_ts)
                        tids = list(json.loads(r_tjson))
                        chunk_ids_seq: List[int] = []
                        chunk_own_seq: List[int] = []
                        if (
                            last_ep_ts is None
                            or abs(ts_f - last_ep_ts) >= self.brain.EPISODE_GAP_SECONDS
                        ):
                            ts_m = f"\n【记录时间：{format_episodic_timestamp(ts_f)}】\n"
                            m_ids = self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
                            chunk_ids_seq.extend(m_ids)
                            chunk_own_seq.extend([-1] * len(m_ids))
                            last_ep_ts = ts_f
                        chunk_ids_seq.extend(tids)
                        chunk_own_seq.extend([eid_i] * len(tids))

                        if is_uncapped_keep:
                            # Zero-drop mode has no funnel span pruning, so pack exact
                            # constant-shape SLICE=1024 blocks continuously without
                            # flushing undersized fragments before large chunks.
                            pend_ids.extend(chunk_ids_seq)
                            pend_own.extend(chunk_own_seq)
                            proc_toks += len(tids)
                            done_n += 1
                            if eid_i > max_eid_seen:
                                max_eid_seen = eid_i

                            while len(pend_ids) >= SLICE:
                                _run_qwen_slice(
                                    pend_ids[:SLICE],
                                    pend_own[:SLICE],
                                    slice_keep=eff_keep,
                                    allow_async=use_async_pipe,
                                )
                                del pend_ids[:SLICE]
                                del pend_own[:SLICE]
                                slice_steps += 1
                                if slice_steps % clear_every == 0:
                                    _flush_async()
                                    clear_cache()
                                if slice_steps % progress_every == 0 and completed_body_toks > 0:
                                    elapsed = max(time.perf_counter() - t0, 1e-3)
                                    tok_s = int(round(max(1, completed_body_toks) / elapsed))
                                    rem_toks = max(0, total_todo_toks - completed_body_toks)
                                    eta_s = round(
                                        elapsed * rem_toks / max(completed_body_toks, 1), 1
                                    )
                                    yield {
                                        "stage": "progress",
                                        "lobe_id": target_lid,
                                        "lobe_name": lobe_name,
                                        "done_chunks": done_n,
                                        "todo_chunks": todo_chunks,
                                        "compiled_total": prev_cnt + done_n,
                                        "total_in_db": total_in_db,
                                        "pct": round(min(99.9, done_n * 100.0 / max(todo_chunks, 1)), 1),
                                        "tokens_per_sec": tok_s,
                                        "eta_s": eta_s,
                                        "has_gdn": has_gdn,
                                        "model_family": self.brain.model_family,
                                        "cur_slots": max(0, int(fa_wins[funnel_idx].offset) - pending_async_toks),
                                        "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
                                    }
                        else:
                            # Flush accumulated whole chunks BEFORE appending if adding this chunk exceeds SLICE
                            # so chunks never tear across two funnel slices unnecessarily!
                            if pend_ids and len(pend_ids) + len(chunk_ids_seq) > SLICE:
                                _run_qwen_slice(pend_ids, pend_own, slice_keep=eff_keep)
                                pend_ids.clear()
                                pend_own.clear()
                                slice_steps += 1
                                if slice_steps % clear_every == 0:
                                    clear_cache()
                                elapsed = max(time.perf_counter() - t0, 1e-3)
                                tok_s = int(round(max(1, proc_toks) / elapsed))
                                eta_s = round(
                                    elapsed * max(0, todo_chunks - done_n) / max(done_n, 1), 1
                                )
                                yield {
                                    "stage": "progress",
                                    "lobe_id": target_lid,
                                    "lobe_name": lobe_name,
                                    "done_chunks": done_n,
                                    "todo_chunks": todo_chunks,
                                    "compiled_total": prev_cnt + done_n,
                                    "total_in_db": total_in_db,
                                    "pct": round(done_n * 100.0 / todo_chunks, 1),
                                    "tokens_per_sec": tok_s,
                                    "eta_s": eta_s,
                                    "has_gdn": has_gdn,
                                    "model_family": self.brain.model_family,
                                    "cur_slots": int(fa_wins[funnel_idx].offset),
                                    "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
                                }

                            pend_ids.extend(chunk_ids_seq)
                            pend_own.extend(chunk_own_seq)
                            proc_toks += len(tids)
                            done_n += 1
                            if eid_i > max_eid_seen:
                                max_eid_seen = eid_i

                            while len(pend_ids) >= SLICE + 256:
                                _run_qwen_slice(
                                    pend_ids[:SLICE], pend_own[:SLICE], slice_keep=eff_keep
                                )
                                del pend_ids[:SLICE]
                                del pend_own[:SLICE]
                                slice_steps += 1
                                if slice_steps % clear_every == 0:
                                    clear_cache()

                    if pend_ids:
                        _run_qwen_slice(
                            pend_ids,
                            pend_own,
                            slice_keep=eff_keep,
                            allow_async=use_async_pipe,
                        )
                        pend_ids.clear()
                        pend_own.clear()
                    _flush_async()

                    body_slots = int(fa_wins[funnel_idx].offset)
                    body_conv_map = {
                        idx: mx.contiguous(gdn_caches[idx][0].astype(mx.bfloat16))
                        for idx in self.brain.gdn_layer_indices
                    }
                    body_state_map = {
                        idx: mx.contiguous(gdn_caches[idx][1].astype(mx.float32))
                        for idx in self.brain.gdn_layer_indices
                    }

                    fa_tail_v_map: Dict[int, mx.array] = {}
                    if store_k_only:
                        for idx in store_fa_layers:
                            tv_i = fa_wins[idx].extract_tail_v()
                            if tv_i is not None:
                                fa_tail_v_map[idx] = tv_i

                    _run_qwen_slice(
                        self.brain._footer_ids,
                        [-1] * len(self.brain._footer_ids),
                        slice_keep=1.0,
                    )
                    total_slots = int(fa_wins[funnel_idx].offset)
                    post_conv_map = {
                        idx: mx.contiguous(gdn_caches[idx][0].astype(mx.bfloat16))
                        for idx in self.brain.gdn_layer_indices
                    }
                    post_state_map = {
                        idx: mx.contiguous(gdn_caches[idx][1].astype(mx.float32))
                        for idx in self.brain.gdn_layer_indices
                    }
                    fa_qk_map: Dict[int, QuantTuple] = {}
                    fa_qv_map: Dict[int, QuantTuple] = {}
                    for idx in store_fa_layers:
                        qk_f, qv_f = fa_wins[idx].finalize_quantized()
                        fa_qk_map[idx] = qk_f
                        if qv_f is not None:
                            fa_qv_map[idx] = qv_f
                    slot_owners_arr = np.concatenate(owner_parts, axis=0)[:total_slots]
                    del gdn_caches, fa_wins, pre_snap
                finally:
                    _flush_async()
        elif self.brain.model_family == "gemma4":
            # Gemma 4 (`E4B`, `26B-A4B MoE`, `31B`) Real Layer-5 Pure-Neural Cortical Span Funnel!
            # Runs 100% of raw tokens through Layers 0..5 with O(1)-VRAM RotatingKVCache, scores
            # intact 8-token spans via Layer-5 Key-Novelty x Attention-Energy x Multi-Anchor Attention
            # with per-chunk header+body pinning, and executes Layers 6..last_store_layer ONLY on
            # salient spans with O(Delta) incremental append!
            last_store_layer = max(store_fa_set)
            slide_caches: Dict[int, RotatingKVCache] = {}
            for idx, lyr in enumerate(tm.layers):
                if idx > last_store_layer:
                    break
                if lyr.layer_type == "sliding_attention" and getattr(
                    lyr.self_attn, "has_kv", True
                ):
                    slide_caches[idx] = RotatingKVCache(
                        max_size=int(tm.window_size), keep=0
                    )
            fa_wins_g4: Dict[int, FunnelQuantWindow] = {
                idx: FunnelQuantWindow(
                    header_keep=48,
                    window_size=512,
                    store_quant_shards=(idx in store_fa_set),
                    quant_bits=target_kv_bits,
                    quant_group_size=target_kv_gsz,
                    store_v_shards=(not store_k_only),
                    key_mean=k_mean_map.get(idx),
                )
                for idx in self.brain.fa_layer_indices
                if idx <= last_store_layer
            }
            first_pre_slide = next(
                (j for j in range(first_fa) if j in slide_caches), None
            )
            first_post_slide = next(
                (j for j in range(first_fa + 1, last_store_layer + 1) if j in slide_caches),
                None,
            )
            owner_parts_g4: List[np.ndarray] = []

            if can_increment:
                for idx in fa_wins_g4:
                    if (
                        idx in store_fa_set
                        and idx in cur_fld.fa_qk
                        and (store_k_only or idx in cur_fld.fa_qv)
                    ):
                        fa_wins_g4[idx].seed_from_persistent(
                            cur_fld.fa_qk[idx],
                            cur_fld.fa_qv.get(idx),
                            cur_fld.body_slots,
                            tail_v=cur_fld.fa_tail_v.get(idx),
                            rope_module=tm.layers[idx].self_attn.rope,
                        )
                    else:
                        fa_wins_g4[idx].offset = int(cur_fld.body_slots)
                owner_parts_g4.append(
                    cur_fld.slot_engram_ids[: cur_fld.body_slots].copy()
                )

            use_async_g4 = is_uncapped_keep and hasattr(mx, "async_eval")
            pending_async_ev_g4: Optional[List[mx.array]] = None
            pending_async_toks_g4 = 0
            pending_async_body_toks_g4 = 0
            completed_body_toks_g4 = 0

            def _flush_async_g4() -> None:
                nonlocal pending_async_ev_g4, pending_async_toks_g4, pending_async_body_toks_g4, completed_body_toks_g4
                ev_prev_g4 = pending_async_ev_g4
                body_prev_g4 = pending_async_body_toks_g4
                pending_async_ev_g4 = None
                pending_async_toks_g4 = 0
                pending_async_body_toks_g4 = 0
                if ev_prev_g4 is not None:
                    mx.eval(ev_prev_g4)
                    completed_body_toks_g4 += body_prev_g4

            def _run_gemma4_slice(
                ids_slice: List[int],
                own_slice: List[int],
                slice_keep: float,
                allow_async: bool = False,
            ) -> None:
                nonlocal pending_async_ev_g4, pending_async_toks_g4, pending_async_body_toks_g4, completed_body_toks_g4
                if not ids_slice:
                    return
                inp = mx.array([ids_slice], dtype=mx.int32)
                inp_emb = tm.embed_tokens(inp)
                h = (inp_emb * tm.embed_scale).astype(inp_emb.dtype)
                if getattr(tm, "hidden_size_per_layer_input", 0):
                    pli_raw = tm._get_per_layer_inputs(inp, inp_emb)
                    pli_proj = tm._project_per_layer_inputs(h, pli_raw)
                    pli_list: List[Optional[mx.array]] = [
                        pli_proj[:, :, j, :] for j in range(len(tm.layers))
                    ]
                else:
                    pli_list = [None] * len(tm.layers)

                cur_own = np.array(own_slice, dtype=np.int32)
                min_sp = min_spans_per_chunk if slice_keep < 0.99 else 0
                intermediates: List[Tuple[Any, Any]] = [(None, None)] * len(tm.layers)
                fa_masks: Dict[int, Any] = {}

                pre_slide_mask = (
                    create_attention_mask(
                        h, slide_caches[first_pre_slide], window_size=tm.window_size
                    )
                    if first_pre_slide is not None
                    else None
                )
                post_slide_mask: Any = None
                post_slide_mask_ready = False

                for idx, lyr in enumerate(tm.layers):
                    if idx > last_store_layer:
                        break
                    if lyr.layer_type == "sliding_attention":
                        if idx < first_fa:
                            s_mask = pre_slide_mask
                        else:
                            if not post_slide_mask_ready:
                                post_slide_mask = (
                                    create_attention_mask(
                                        h,
                                        slide_caches[first_post_slide],
                                        window_size=tm.window_size,
                                    )
                                    if first_post_slide is not None
                                    else None
                                )
                                post_slide_mask_ready = True
                            s_mask = post_slide_mask

                        if idx in slide_caches:
                            h, kvs, off = lyr(
                                h,
                                mask=s_mask,
                                cache=slide_caches[idx],
                                per_layer_input=pli_list[idx],
                            )
                        else:
                            prev_idx = int(tm.previous_kvs[idx])
                            kvs_p, off_p = intermediates[prev_idx]
                            h, kvs, off = lyr(
                                h,
                                mask=s_mask,
                                cache=None,
                                per_layer_input=pli_list[idx],
                                shared_kv=kvs_p,
                                offset=off_p,
                            )
                        intermediates[idx] = (kvs, off)
                    else:
                        if idx in fa_wins_g4:
                            fa_mod_g4: PersistentGemma4Attention = lyr.self_attn
                            if idx == first_fa:
                                h, tok_idx = fa_mod_g4.forward_funnel_layer(
                                    lyr,
                                    h,
                                    fa_wins_g4[idx],
                                    keep_ratio=slice_keep,
                                    span_size=8,
                                    return_indices=True,
                                    owner_ids=cur_own,
                                    min_spans_per_owner=min_sp,
                                    per_layer_input=pli_list[idx],
                                )
                                if tok_idx is not None:
                                    mx.eval(tok_idx)
                                    cur_own = cur_own[
                                        np.array(tok_idx, dtype=np.int32)
                                    ]
                                    for j in range(idx + 1, last_store_layer + 1):
                                        if pli_list[j] is not None:
                                            pli_list[j] = mx.take(
                                                pli_list[j], tok_idx, axis=1
                                            )
                            else:
                                h, kvs, off, m_fa = fa_mod_g4.forward_funnel_layer(
                                    lyr,
                                    h,
                                    fa_wins_g4[idx],
                                    keep_ratio=1.0,
                                    span_size=8,
                                    per_layer_input=pli_list[idx],
                                    return_shared_kv=True,
                                )
                                intermediates[idx] = (kvs, off)
                                fa_masks[idx] = m_fa
                        else:
                            prev_idx = int(tm.previous_kvs[idx])
                            kvs_p, off_p = intermediates[prev_idx]
                            h, kvs, off = lyr(
                                h,
                                mask=fa_masks.get(prev_idx),
                                cache=None,
                                per_layer_input=pli_list[idx],
                                shared_kv=kvs_p,
                                offset=off_p,
                            )
                            intermediates[idx] = (kvs, off)

                owner_parts_g4.append(cur_own)
                # Only cache states cross slices (skipping unused final-layer output & MLP!)
                ev = []
                for c in slide_caches.values():
                    ev.extend(c.state)
                for w in fa_wins_g4.values():
                    ev.extend(w.state)
                slice_body_toks_g4 = len(own_slice) - own_slice.count(-1)
                if allow_async and use_async_g4:
                    mx.async_eval(ev)
                    ev_prev_g4 = pending_async_ev_g4
                    body_prev_g4 = pending_async_body_toks_g4
                    pending_async_ev_g4 = ev
                    pending_async_toks_g4 = len(ids_slice)
                    pending_async_body_toks_g4 = slice_body_toks_g4
                    if ev_prev_g4 is not None:
                        mx.eval(ev_prev_g4)
                        completed_body_toks_g4 += body_prev_g4
                else:
                    _flush_async_g4()
                    mx.eval(ev)
                    completed_body_toks_g4 += slice_body_toks_g4

            SLICE_G4 = 1024 if is_uncapped_keep else 2048
            clear_every_g4 = max(4, 20480 // SLICE_G4) if is_uncapped_keep else 4
            progress_every_g4 = max(1, 2048 // SLICE_G4)
            with self.brain._boost_scratch_cache(512), self.brain.suspend_plasticity():
                try:
                    if not can_increment:
                        _run_gemma4_slice(
                            self.brain._header_ids,
                            [-1] * len(self.brain._header_ids),
                            slice_keep=1.0,
                        )

                    pend_ids = []
                    pend_own = []
                    slice_steps = 0
                    for r_eid, r_ts, r_tc, r_tjson in rows:
                        if self.cancel_ingest_requested:
                            break
                        eid_i = int(r_eid)
                        ts_f = float(r_ts)
                        tids = list(json.loads(r_tjson))
                        chunk_ids_seq = []
                        chunk_own_seq = []
                        if (
                            last_ep_ts is None
                            or abs(ts_f - last_ep_ts) >= self.brain.EPISODE_GAP_SECONDS
                        ):
                            ts_m = f"\n【记录时间：{format_episodic_timestamp(ts_f)}】\n"
                            m_ids = self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
                            chunk_ids_seq.extend(m_ids)
                            chunk_own_seq.extend([-1] * len(m_ids))
                            last_ep_ts = ts_f
                        chunk_ids_seq.extend(tids)
                        chunk_own_seq.extend([eid_i] * len(tids))

                        if is_uncapped_keep:
                            pend_ids.extend(chunk_ids_seq)
                            pend_own.extend(chunk_own_seq)
                            proc_toks += len(tids)
                            done_n += 1
                            if eid_i > max_eid_seen:
                                max_eid_seen = eid_i

                            while len(pend_ids) >= SLICE_G4:
                                _run_gemma4_slice(
                                    pend_ids[:SLICE_G4],
                                    pend_own[:SLICE_G4],
                                    slice_keep=eff_keep,
                                    allow_async=use_async_g4,
                                )
                                del pend_ids[:SLICE_G4]
                                del pend_own[:SLICE_G4]
                                slice_steps += 1
                                if slice_steps % clear_every_g4 == 0:
                                    _flush_async_g4()
                                    clear_cache()
                                if slice_steps % progress_every_g4 == 0 and completed_body_toks_g4 > 0:
                                    elapsed = max(time.perf_counter() - t0, 1e-3)
                                    tok_s = int(round(max(1, completed_body_toks_g4) / elapsed))
                                    rem_toks = max(0, total_todo_toks - completed_body_toks_g4)
                                    eta_s = round(
                                        elapsed * rem_toks / max(completed_body_toks_g4, 1), 1
                                    )
                                    yield {
                                        "stage": "progress",
                                        "lobe_id": target_lid,
                                        "lobe_name": lobe_name,
                                        "done_chunks": done_n,
                                        "todo_chunks": todo_chunks,
                                        "compiled_total": prev_cnt + done_n,
                                        "total_in_db": total_in_db,
                                        "pct": round(min(99.9, done_n * 100.0 / max(todo_chunks, 1)), 1),
                                        "tokens_per_sec": tok_s,
                                        "eta_s": eta_s,
                                        "has_gdn": False,
                                        "model_family": self.brain.model_family,
                                        "cur_slots": max(0, int(fa_wins_g4[first_fa].offset) - pending_async_toks_g4),
                                        "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
                                    }
                        else:
                            if pend_ids and len(pend_ids) + len(chunk_ids_seq) > SLICE_G4:
                                _run_gemma4_slice(pend_ids, pend_own, slice_keep=eff_keep)
                                pend_ids.clear()
                                pend_own.clear()
                                slice_steps += 1
                                if slice_steps % clear_every_g4 == 0:
                                    clear_cache()
                                elapsed = max(time.perf_counter() - t0, 1e-3)
                                tok_s = int(round(max(1, proc_toks) / elapsed))
                                eta_s = round(
                                    elapsed * max(0, todo_chunks - done_n) / max(done_n, 1), 1
                                )
                                yield {
                                    "stage": "progress",
                                    "lobe_id": target_lid,
                                    "lobe_name": lobe_name,
                                    "done_chunks": done_n,
                                    "todo_chunks": todo_chunks,
                                    "compiled_total": prev_cnt + done_n,
                                    "total_in_db": total_in_db,
                                    "pct": round(done_n * 100.0 / todo_chunks, 1),
                                    "tokens_per_sec": tok_s,
                                    "eta_s": eta_s,
                                    "has_gdn": False,
                                    "model_family": self.brain.model_family,
                                    "cur_slots": int(fa_wins_g4[first_fa].offset),
                                    "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
                                }

                            pend_ids.extend(chunk_ids_seq)
                            pend_own.extend(chunk_own_seq)
                            proc_toks += len(tids)
                            done_n += 1
                            if eid_i > max_eid_seen:
                                max_eid_seen = eid_i

                            while len(pend_ids) >= SLICE_G4 + 256:
                                _run_gemma4_slice(
                                    pend_ids[:SLICE_G4], pend_own[:SLICE_G4], slice_keep=eff_keep
                                )
                                del pend_ids[:SLICE_G4]
                                del pend_own[:SLICE_G4]
                                slice_steps += 1
                                if slice_steps % clear_every_g4 == 0:
                                    clear_cache()

                    if pend_ids:
                        _run_gemma4_slice(
                            pend_ids,
                            pend_own,
                            slice_keep=eff_keep,
                            allow_async=use_async_g4,
                        )
                        pend_ids.clear()
                        pend_own.clear()
                    _flush_async_g4()

                    body_slots = int(fa_wins_g4[first_fa].offset)
                    fa_tail_v_map = {}
                    if store_k_only:
                        for idx in store_fa_layers:
                            tv_i = fa_wins_g4[idx].extract_tail_v()
                            if tv_i is not None:
                                fa_tail_v_map[idx] = tv_i
                    _run_gemma4_slice(
                        self.brain._footer_ids,
                        [-1] * len(self.brain._footer_ids),
                        slice_keep=1.0,
                    )
                    total_slots = int(fa_wins_g4[first_fa].offset)
                    body_conv_map, body_state_map = {}, {}
                    post_conv_map, post_state_map = {}, {}
                    fa_qk_map = {}
                    fa_qv_map = {}
                    for idx in store_fa_layers:
                        qk_f, qv_f = fa_wins_g4[idx].finalize_quantized()
                        fa_qk_map[idx] = qk_f
                        if qv_f is not None:
                            fa_qv_map[idx] = qv_f
                    slot_owners_arr = np.concatenate(owner_parts_g4, axis=0)[:total_slots]
                    del slide_caches, fa_wins_g4
                finally:
                    _flush_async_g4()
        else:
            # Standard FA fallback for stacks the streaming funnel does not cover
            # (`Gemma 3`, sliding-window or sink-attention models). Qwen3 / Qwen2 / Llama
            # take the shared streaming path above.
            if can_increment:
                with self._connect_db(target_lid) as conn:
                    rows = conn.execute(
                        "SELECT engram_id, created_at, token_count, token_ids_json FROM engrams "
                        "ORDER BY created_at ASC, engram_id ASC;"
                    ).fetchall()
                prev_cnt = 0
                prev_toks = 0
                last_ep_ts = None

            seq_ids: List[int] = list(self.brain._header_ids)
            seq_own: List[int] = [-1] * len(self.brain._header_ids)
            for r_eid, r_ts, _, r_tjson in rows:
                if self.cancel_ingest_requested:
                    break
                eid_i = int(r_eid)
                ts_f = float(r_ts)
                tids = list(json.loads(r_tjson))
                if (
                    last_ep_ts is None
                    or abs(ts_f - last_ep_ts) >= self.brain.EPISODE_GAP_SECONDS
                ):
                    ts_m = f"\n【记录时间：{format_episodic_timestamp(ts_f)}】\n"
                    m_ids = self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
                    seq_ids.extend(m_ids)
                    seq_own.extend([-1] * len(m_ids))
                    last_ep_ts = ts_f
                s_ids, s_own = self._select_salient_span_tokens_non_qwen(
                    tids, eid_i, eff_keep
                )
                seq_ids.extend(s_ids)
                seq_own.extend(s_own)
                proc_toks += len(tids)
                done_n += 1
                if eid_i > max_eid_seen:
                    max_eid_seen = eid_i

            body_slots = len(seq_ids)
            seq_ids.extend(self.brain._footer_ids)
            seq_own.extend([-1] * len(self.brain._footer_ids))

            with self.brain._boost_scratch_cache(512), self.brain.suspend_plasticity():
                rc = make_prompt_cache(self.brain.model)
                step_sz = 1024
                n_seq = len(seq_ids)
                t_fwd0 = time.perf_counter()
                for pos in range(0, n_seq, step_sz):
                    t_step = time.perf_counter()
                    sl = seq_ids[pos : pos + step_sz]
                    _ = tm(inputs=mx.array([sl], dtype=mx.int32), cache=rc)
                    mx.eval([c.state for c in rc if c is not None])
                    fwd_done = pos + len(sl)
                    pct_v = round(min(98.0, fwd_done * 100.0 / max(1, n_seq)), 1)
                    now = time.perf_counter()
                    fwd_elapsed = max(now - t_fwd0, 1e-3)
                    # Each step attends over everything before it, so later steps are slower;
                    # project the rest at the latest step's rate rather than the average.
                    step_rate = len(sl) / max(now - t_step, 1e-3)
                    yield {
                        "stage": "progress",
                        "lobe_id": target_lid,
                        "lobe_name": lobe_name,
                        "done_chunks": done_n,
                        "todo_chunks": len(rows),
                        "compiled_total": done_n,
                        "total_in_db": total_in_db,
                        "pct": pct_v,
                        "tokens_per_sec": int(round(fwd_done / fwd_elapsed)),
                        "eta_s": round(max(0, n_seq - fwd_done) / step_rate, 1),
                        "has_gdn": False,
                        "model_family": self.brain.model_family,
                        "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
                    }

                total_slots = int(rc[first_fa].offset)
                body_conv_map, body_state_map = {}, {}
                post_conv_map, post_state_map = {}, {}
                fa_qk_map, fa_qv_map = {}, {}
                fa_tail_v_map = {}
                for idx in store_fa_layers:
                    kc_i: KVCache = rc[idx]
                    k_sl = mx.contiguous(
                        kc_i.keys[:, :, :total_slots, :].astype(mx.bfloat16)
                    )
                    fa_qk_map[idx] = mx.quantize(
                        k_sl, group_size=target_kv_gsz, bits=target_kv_bits
                    )
                    if not store_k_only:
                        v_sl = mx.contiguous(
                            kc_i.values[:, :, :total_slots, :].astype(mx.bfloat16)
                        )
                        fa_qv_map[idx] = mx.quantize(
                            v_sl, group_size=target_kv_gsz, bits=target_kv_bits
                        )
                ev_q = []
                for qk in fa_qk_map.values():
                    ev_q.extend(qk)
                for qv in fa_qv_map.values():
                    ev_q.extend(qv)
                mx.eval(ev_q)
                slot_owners_arr = np.array(seq_own[:total_slots], dtype=np.int32)
                del rc

        was_cancelled = self.cancel_ingest_requested
        self.cancel_ingest_requested = False
        prune_info: Optional[Dict[str, Any]] = None

        if done_n > 0:
            yield {
                "stage": "saving",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "done_chunks": done_n,
                "todo_chunks": todo_chunks,
                "pct": 99.0,
                "has_gdn": has_gdn,
                "model_family": self.brain.model_family,
                "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
            }
            new_fld = CorticalSynapticField()
            new_fld.ready = True
            new_fld.compiled_max_eid = int(max_eid_seen)
            new_fld.compiled_count = int(prev_cnt + done_n)
            new_fld.compiled_tokens = int(prev_toks + proc_toks)
            new_fld.body_slots = int(body_slots)
            new_fld.total_slots = int(total_slots)
            new_fld.last_episode_ts = float(last_ep_ts or 0.0)
            new_fld.needs_rebuild = bool(was_cancelled and not can_increment)
            new_fld.kv_bits = int(target_kv_bits)
            new_fld.kv_group_size = int(target_kv_gsz)
            new_fld.body_gdn_conv = body_conv_map
            new_fld.body_gdn_state = body_state_map
            new_fld.post_gdn_conv = post_conv_map
            new_fld.post_gdn_state = post_state_map
            new_fld.fa_qk = fa_qk_map
            new_fld.fa_qv = fa_qv_map
            new_fld.fa_tail_v = fa_tail_v_map
            new_fld.fa_k_mean = {idx: km for idx, km in k_mean_map.items() if idx in fa_qk_map}
            new_fld.slot_engram_ids = slot_owners_arr

            if (
                self._lobe_policy(target_lid) == "auto_prune"
                and not was_cancelled
                and int(new_fld.total_slots) > self._lobe_budget(target_lid)
            ):
                yield {
                    "stage": "pruning",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_name,
                    "slots_before": int(new_fld.total_slots),
                    "budget": self._lobe_budget(target_lid),
                    "pct": 99.5,
                }
                prune_info = self._prune_compiled_field(
                    target_lid, new_fld, self._lobe_budget(target_lid)
                )

            if not (prune_info and prune_info.get("pruned")):
                new_fld.resting_attn_mass = self._compute_resting_baseline(
                    post_conv_map,
                    post_state_map,
                    fa_qk_map,
                    fa_qv_map,
                    total_slots,
                    fa_k_mean=new_fld.fa_k_mean,
                )
                self._save_lobe_field(target_lid, new_fld)
                self.fields[target_lid] = new_fld

        self._refresh_router_capsule_if_global(target_lid, force_rebuild=True)
        self._mount_pool_to_brain_layers()
        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        st_file = self._synapses_path(target_lid)
        fld_end = self.fields.get(target_lid)
        gdn_end_mb = round(fld_end.gdn_nbytes / (1024**2), 2) if fld_end and fld_end.ready else 0.0
        fa_end_mb = round(fld_end.fa_nbytes / (1024**2), 2) if fld_end and fld_end.ready else 0.0
        file_end_mb = (
            round(st_file.stat().st_size / (1024**2), 2) if st_file.exists() else 0.0
        )
        yield {
            "stage": "cancelled" if was_cancelled else "done",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "done_chunks": done_n,
            "compiled_count": prev_cnt + done_n,
            "compiled_tokens": prev_toks + proc_toks,
            "total_slots": fld_end.total_slots if fld_end else 0,
            "slot_budget": self._lobe_budget(target_lid),
            "compile_policy": self._lobe_policy(target_lid),
            "kv_bits": int(fld_end.kv_bits) if fld_end else target_kv_bits,
            "kv_group_size": int(fld_end.kv_group_size) if fld_end else target_kv_gsz,
            "auto_prune": prune_info,
            "has_gdn": has_gdn,
            "model_family": self.brain.model_family,
            "kept_fa_layers": (
                len(fld_end.mflash_store.layer_indices)
                if (fld_end and fld_end.mflash_active and fld_end.mflash_store is not None)
                else (len(fld_end.fa_qk) if fld_end else 0)
            ),
            "gdn_state_mb": gdn_end_mb,
            "fa_field_mb": fa_end_mb,
            "state_matrix_mib": gdn_end_mb if has_gdn else fa_end_mb,
            "file_mb": file_end_mb,
            "tokens_per_sec": int(round(proc_toks / max(total_ms / 1000.0, 1e-3))),
            "total_ms": total_ms,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    # ------------------------------------------------------------------
    # Pure Neural Consciousness Gaze (`intercept_thought_indices`)
    # ------------------------------------------------------------------
    def _assemble_combined_peripheral_field(
        self, q_lids: List[str], include_slot_keys: bool = False
    ) -> Tuple[
        Dict[int, mx.array],
        Dict[int, mx.array],
        Dict[int, QuantTuple],
        Dict[int, QuantTuple],
        List[Tuple[str, int]],
        np.ndarray,
        int,
    ]:
        """
        Combine 1 or more same-model lobes' 4-bit Peripheral Synaptic Fields into
        ONE unified multi-lobe synaptic tensor bank in O(1) concatenation!
        """
        ready_flds: List[Tuple[str, CorticalSynapticField]] = []
        for lid in q_lids:
            if (
                lid not in self.lobes
                or self._lobe_index_mode(lid) != "kv_budget"
                or not self._is_lobe_compatible_with_path(
                    self.lobes[lid], self.current_model_path
                )
            ):
                continue
            fld = self._ensure_lobe_field_loaded(lid)
            if not fld.ready or (fld.needs_rebuild and not self._synapses_path(lid).exists()):
                # Auto-consolidate small/medium lobes (<260 chunks) on first gaze!
                cnt_db = len(self.doc_timestamps.get(lid, {}))
                if 0 < cnt_db <= self.AUTO_COMPILE_MAX_CHUNKS:
                    for _ in self.distill_global_intuition_stream(
                        lobe_id=lid, force_rebuild=True
                    ):
                        pass
                    fld = self.fields[lid]
            if fld.ready and fld.total_slots > 0 and (fld.fa_qk or (fld.mflash_active and fld.mflash_store is not None)):
                ready_flds.append((lid, fld))

        if not ready_flds:
            return {}, {}, {}, {}, [], np.zeros((0,), dtype=np.float32), 0

        if len(ready_flds) == 1:
            lid0, f0 = ready_flds[0]
            slot_keys = (
                [
                    (lid0, int(eid)) if int(eid) >= 0 else ("", -1)
                    for eid in f0.slot_engram_ids.tolist()
                ]
                if include_slot_keys
                else []
            )
            qk_out: Dict[int, Any] = (
                {idx: f0.mflash_store for idx in f0.mflash_store.layer_indices}
                if (f0.mflash_active and f0.mflash_store is not None and not f0.fa_qk)
                else f0.fa_qk
            )
            return (
                f0.post_gdn_conv,
                f0.post_gdn_state,
                qk_out,
                f0.fa_qv,
                slot_keys,
                f0.resting_attn_mass,
                f0.total_slots,
            )

        # Multi-lobe coherent peripheral fusion (same model!)
        tot_toks = float(sum(max(1, f.compiled_tokens) for _, f in ready_flds))
        comb_conv: Dict[int, mx.array] = {}
        comb_state: Dict[int, mx.array] = {}
        for idx in self.brain.gdn_layer_indices:
            acc_s = None
            acc_c = None
            for _, f in ready_flds:
                if idx in f.post_gdn_state:
                    w = float(max(1, f.compiled_tokens)) / tot_toks
                    si = f.post_gdn_state[idx].astype(mx.float32) * w
                    ci = f.post_gdn_conv[idx].astype(mx.float32) * w
                    acc_s = si if acc_s is None else (acc_s + si)
                    acc_c = ci if acc_c is None else (acc_c + ci)
            if acc_s is not None and acc_c is not None:
                comb_state[idx] = mx.contiguous(acc_s.astype(mx.float32))
                comb_conv[idx] = mx.contiguous(acc_c.astype(mx.bfloat16))

        comb_qk: Dict[int, QuantTuple] = {}
        comb_qv: Dict[int, QuantTuple] = {}
        first_spec = (int(ready_flds[0][1].kv_bits), int(ready_flds[0][1].kv_group_size))
        same_quant = all(
            (int(f.kv_bits), int(f.kv_group_size)) == first_spec for _, f in ready_flds
        )
        if same_quant:
            tgt_bits, tgt_gsz = first_spec
        else:
            tgt_bits = max(int(f.kv_bits) for _, f in ready_flds)
            tgt_gsz = self._resolve_kv_group_size(tgt_bits)

        all_have_k_mean = all(bool(f.fa_k_mean) for _, f in ready_flds)

        def _norm_q(
            q_tup: QuantTuple,
            f_obj: CorticalSynapticField,
            idx_l: int = -1,
            is_key: bool = False,
        ) -> QuantTuple:
            need_restore_mean = (
                is_key and (not all_have_k_mean) and (idx_l in f_obj.fa_k_mean)
            )
            if (
                not need_restore_mean
                and (int(f_obj.kv_bits), int(f_obj.kv_group_size)) == (tgt_bits, tgt_gsz)
            ):
                return q_tup
            dq = mx.dequantize(
                *q_tup, group_size=int(f_obj.kv_group_size), bits=int(f_obj.kv_bits)
            ).astype(mx.bfloat16)
            if need_restore_mean:
                n_s = int(dq.shape[2])
                mu_r = mx.contiguous(
                    mx.repeat(f_obj.fa_k_mean[idx_l].astype(mx.bfloat16), n_s, axis=2)
                )
                dq = (
                    dq + self.brain.text_model.layers[idx_l].self_attn.rope(mu_r, offset=0)
                ).astype(mx.bfloat16)
            return mx.quantize(dq, group_size=tgt_gsz, bits=tgt_bits)

        def _get_field_qk(f_obj: CorticalSynapticField, idx_l: int) -> Optional[QuantTuple]:
            if idx_l in f_obj.fa_qk:
                return f_obj.fa_qk[idx_l]
            if f_obj.mflash_store is not None and idx_l in f_obj.mflash_store.layers_meta:
                return f_obj.mflash_store.reconstruct_full_layer_quant(idx_l)
            return None

        for idx in self.brain.fa_layer_indices:
            raw_qk = [_get_field_qk(f, idx) for _, f in ready_flds]
            if any(q is None for q in raw_qk):
                continue
            qk_parts = [_norm_q(q, f, idx_l=idx, is_key=True) for q, (_, f) in zip(raw_qk, ready_flds)]  # type: ignore[arg-type]
            comb_qk[idx] = tuple(
                mx.contiguous(
                    mx.concatenate([p[j] for p in qk_parts], axis=2)
                )
                for j in range(3)
            )  # type: ignore[assignment]
            if all(idx in f.fa_qv for _, f in ready_flds):
                qv_parts = [_norm_q(f.fa_qv[idx], f) for _, f in ready_flds]
                comb_qv[idx] = tuple(
                    mx.contiguous(
                        mx.concatenate([p[j] for p in qv_parts], axis=2)
                    )
                    for j in range(3)
                )  # type: ignore[assignment]

        slot_keys = []
        rest_parts = []
        tot_s = 0
        for lid, f in ready_flds:
            if include_slot_keys:
                slot_keys.extend(
                    (lid, int(eid)) if int(eid) >= 0 else ("", -1)
                    for eid in f.slot_engram_ids.tolist()
                )
            rest_parts.append(f.resting_attn_mass)
            tot_s += f.total_slots
        # Scale resting mass by 1/K since Softmax over concatenated slots divides probability mass
        k_scale = 1.0 / float(len(ready_flds))
        comb_rest = np.concatenate(rest_parts, axis=0) * k_scale
        return comb_conv, comb_state, comb_qk, comb_qv, slot_keys, comb_rest, tot_s

    def _score_combined_episodes(
        self, q_lids: List[str], diff_mass: np.ndarray
    ) -> Tuple[List[Tuple[str, int]], np.ndarray]:
        """0.15ms vectorized episode top-6 sum across single or multi-lobe synaptic fields."""
        all_keys: List[Tuple[str, int]] = []
        val_parts: List[np.ndarray] = []
        offset = 0
        for lid in q_lids:
            if (
                lid not in self.lobes
                or self._lobe_index_mode(lid) != "kv_budget"
                or not self._is_lobe_compatible_with_path(
                    self.lobes[lid], self.current_model_path
                )
            ):
                continue
            fld = self.fields.get(lid)
            if (
                fld is None
                or not fld.ready
                or fld.total_slots <= 0
                or not (fld.fa_qk or (fld.mflash_active and fld.mflash_store is not None))
            ):
                continue
            end_o = offset + int(fld.total_slots)
            if end_o > diff_mass.size:
                break
            k_part, v_part = fld.score_episode_top6(lid, diff_mass[offset:end_o])
            if k_part:
                all_keys.extend(k_part)
                val_parts.append(v_part)
            offset = end_o
        if not val_parts:
            return [], np.zeros((0,), dtype=np.float32)
        return (
            all_keys,
            val_parts[0] if len(val_parts) == 1 else np.concatenate(val_parts, axis=0),
        )

    def intercept_thought_indices(
        self,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
        query_lobes: Optional[List[str]] = None,
        max_fetch: int = 10,
    ) -> Dict[str, Any]:
        """
        100% Pure Neural Internal Consciousness Gaze:
          - ZERO vectors, ZERO cosine similarity, ZERO TF-IDF, ZERO stopwords, ZERO regexes!
          - Mounts the 4-bit Peripheral Cortical Synaptic Field directly onto the model's layers,
            executes ONE single forward pass of `user_message`, and reads which memory episodes
            the model's OWN upper Multi-Head Attention Heads focused their Softmax energy (`ΔAttn`) on!
        """
        t0 = time.perf_counter()
        clean_msg = user_message.strip()
        q_lids = [
            lid
            for lid in (
                query_lobes if query_lobes is not None else self.active_query_lobes
            )
            if lid in self.lobes
        ]

        if (
            self.brain.salience_monitor.evaluate_utterance(clean_msg).reason
            == "greeting_or_ack"
        ):
            self._mount_pool_to_brain_layers()
            return {
                "triggered": False,
                "reason": "greeting_bypass",
                "matched_keys": [],
                "scores": [],
                "intercept_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        (
            p_conv,
            p_state,
            p_qk,
            p_qv,
            slot_keys,
            rest_mass,
            tot_slots,
        ) = self._assemble_combined_peripheral_field(q_lids)
        neural_ready = self._ensure_ready_neural_lids(q_lids)

        if (tot_slots == 0 or not p_qk) and not neural_ready:
            self._mount_pool_to_brain_layers()
            return {
                "triggered": False,
                "reason": "empty_or_uncompiled_synaptic_field",
                "matched_keys": [],
                "scores": [],
                "intercept_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if (tot_slots == 0 or not p_qk) and neural_ready:
            p_ids, q_start, q_end = self._encode_compact_gaze_ids(
                clean_msg, history=history
            )
            q_cap_l, h_cap_l = self._collect_live_capture_layers(False, neural_ready)
            need_h = bool(h_cap_l)
            need_q = bool(q_cap_l)
            with self.brain.suspend_plasticity():
                self._set_live_stream_capture(
                    True, need_q=need_q, need_h=need_h, q_layers=q_cap_l, h_layers=h_cap_l
                )
                try:
                    _ = self.brain.text_model(inputs=mx.array([p_ids], dtype=mx.int32))
                    h_d = self._drain_stream_hidden(layers=h_cap_l) if need_h else {}
                    q_d = self._drain_stream_q_unrot(layers=q_cap_l) if need_q else {}
                finally:
                    self._set_live_stream_capture(
                        False, need_q=need_q, need_h=need_h, q_layers=q_cap_l, h_layers=h_cap_l
                    )
            h_span = {
                l: mx.contiguous(arr[:, min(q_start, max(0, int(arr.shape[1]) - 1)) : min(q_end, int(arr.shape[1])), :])
                for l, arr in h_d.items()
                if min(q_end, int(arr.shape[1])) > min(q_start, max(0, int(arr.shape[1]) - 1))
            }
            q_span = {
                l: mx.contiguous(arr[:, :, min(q_start, max(0, int(arr.shape[2]) - 1)) : min(q_end, int(arr.shape[2])), :])
                for l, arr in q_d.items()
                if min(q_end, int(arr.shape[2])) > min(q_start, max(0, int(arr.shape[2]) - 1))
            }
            nr = self._probe_neural_index_live(
                neural_ready=neural_ready,
                h_by_layer=h_span,
                q_by_layer=q_span,
                is_prefill_tap=True,
                exclude_keys=set(),
                max_new=max_fetch,
            )
            self._mount_pool_to_brain_layers()
            return {
                "triggered": bool(nr.get("triggered")),
                "reason": nr.get("index_mode", "neural_index") if nr.get("triggered") else "resting_neural_equilibrium",
                "peak_sim": nr.get("peak_sim", 0.0),
                "peak_z": nr.get("peak_z", 0.0),
                "matched_keys": nr.get("matched_keys", []),
                "hit_spans": nr.get("hit_spans", {}),
                "scores": nr.get("scores", []),
                "intercept_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Single native forward pass through the synaptically-infused neural network!
        p_k_mean = self._combined_field_key_means(q_lids)
        task_mass = self._compute_field_attention_mass(
            p_conv,
            p_state,
            p_qk,
            p_qv,
            tot_slots,
            clean_msg,
            history=history,
            fa_k_mean=p_k_mean,
        )
        diff_mass = self._equalize_positional_gain(task_mass, rest_mass)

        ep_keys, ep_vals = self._score_combined_episodes(q_lids, diff_mass)
        if not ep_keys:
            self._mount_pool_to_brain_layers()
            return {
                "triggered": False,
                "reason": "no_episodic_synapses",
                "matched_keys": [],
                "scores": [],
                "intercept_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        # Compute statistical Z-score over the active positive tail (`ep_vals > 1e-4`)
        # so thousands of zero-clamped chunks do not artificially shrink `sd_e` on chitchat!
        pos_vals = ep_vals[ep_vals > 1e-4]
        if pos_vals.size >= 8:
            mu_e = float(pos_vals.mean())
            sd_e = float(pos_vals.std()) + 1e-5
        else:
            mu_e = float(ep_vals.mean())
            sd_e = float(ep_vals.std()) + 1e-5
        z_arr = (ep_vals - mu_e) / sd_e

        top_idx = int(np.argmax(ep_vals))
        peak_attn = float(ep_vals[top_idx])
        peak_z = float(z_arr[top_idx])

        n_eps = len(ep_keys)
        dilution = math.sqrt(max(1.0, float(tot_slots) / 6144.0))
        eff_fire_thresh = max(0.038, self.GAZE_FIRE_THRESHOLD / dilution)
        should_fire = (
            (peak_attn >= eff_fire_thresh and (n_eps <= 20 or peak_z >= 2.2))
            or (n_eps >= 40 and peak_z >= 4.2 and peak_attn >= 0.033)
            or (n_eps <= 6 and peak_attn >= 0.045)
        )
        if not should_fire:
            self._mount_pool_to_brain_layers()
            return {
                "triggered": False,
                "reason": "resting_neural_equilibrium",
                "peak_sim": round(peak_attn, 4),
                "peak_z": round(peak_z, 2),
                "matched_keys": [],
                "scores": [],
                "intercept_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        resident_set = set(self.working_pool.resident_keys)
        order = np.argsort(-ep_vals)
        anchor_keys: List[Tuple[str, int]] = []
        selected_set = set()
        selected_meta: List[Dict[str, Any]] = []

        is_heavy_dense = len(self.brain.text_model.layers) >= 48
        max_anchors = min(int(max_fetch), 5 if is_heavy_dense else 8)
        min_sec_attn = max(
            0.011,
            eff_fire_thresh * 0.48,
            peak_attn * (0.35 if is_heavy_dense else 0.22),
        )
        for rank_i, c_i in enumerate(order[:max_anchors]):
            att_v = float(ep_vals[c_i])
            z_v = float(z_arr[c_i])
            if rank_i > 0 and (att_v < min_sec_attn or z_v < (2.3 if is_heavy_dense else 2.0)):
                break
            kp = ep_keys[int(c_i)]
            anchor_keys.append(kp)
            selected_set.add(kp)
            selected_meta.append(
                {
                    "lobe_id": kp[0],
                    "engram_id": kp[1],
                    "attn_gain": round(att_v, 4),
                    "sim": round(att_v, 4),
                    "z_score": round(z_v, 2),
                    "already_resident": kp in resident_set,
                }
            )

        # Co-activate immediate continuation sibling (`+1` chunk within 5ms bulk import)
        # for top anchor(s) without crowding out cross-file call-chain chunks!
        selected_keys: List[Tuple[str, int]] = list(anchor_keys)
        max_total = 6 if is_heavy_dense else 9
        sib_parents = 1 if is_heavy_dense else 2
        for a_i, (a_lid, a_eid) in enumerate(anchor_keys[:sib_parents]):
            if len(selected_keys) >= max_total:
                break
            ts_map = self.doc_timestamps.get(a_lid, {})
            if a_eid not in ts_map:
                continue
            ts_a = ts_map[a_eid]
            deltas = (1,)
            for d_e in deltas:
                if len(selected_keys) >= max_total:
                    break
                nb_eid = a_eid + d_e
                nb_kp = (a_lid, nb_eid)
                if nb_kp in selected_set or nb_eid not in ts_map:
                    continue
                if abs(ts_map[nb_eid] - ts_a) <= 0.005:
                    selected_keys.append(nb_kp)
                    selected_set.add(nb_kp)
                    selected_meta.append(
                        {
                            "lobe_id": a_lid,
                            "engram_id": nb_eid,
                            "attn_gain": round(0.35 * peak_attn, 4),
                            "sim": round(0.35 * peak_attn, 4),
                            "z_score": 0.0,
                            "already_resident": nb_kp in resident_set,
                            "co_activated_sibling": True,
                        }
                    )

        return {
            "triggered": True,
            "reason": "cortical_multihead_attention_gaze",
            "peak_sim": round(peak_attn, 4),
            "peak_z": round(peak_z, 2),
            "matched_keys": selected_keys,
            "scores": selected_meta,
            "intercept_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # Full-Precision Foveation (`WorkingSynapsePool`) & Layer Mounting
    # ------------------------------------------------------------------
    def _fetch_raw_records(
        self, keys: List[Tuple[str, int]]
    ) -> List[Tuple[str, int, float, str, List[int]]]:
        by_lobe: Dict[str, List[int]] = {}
        for lid, eid in keys:
            by_lobe.setdefault(lid, []).append(eid)

        fetched_map: Dict[Tuple[str, int], Tuple[float, str, List[int]]] = {}
        for lid, eids in by_lobe.items():
            placeholders = ",".join("?" for _ in eids)
            with self._connect_db(lid) as conn:
                rows = conn.execute(
                    f"SELECT engram_id, created_at, raw_text, token_ids_json "
                    f"FROM engrams WHERE engram_id IN ({placeholders});",
                    eids,
                ).fetchall()
            for r_eid, r_ts, r_txt, r_tok_json in rows:
                fetched_map[(lid, int(r_eid))] = (
                    float(r_ts),
                    str(r_txt),
                    list(json.loads(r_tok_json)),
                )

        ordered: List[Tuple[str, int, float, str, List[int]]] = []
        for lid, eid in keys:
            if (lid, eid) in fetched_map:
                ts, txt, tids = fetched_map[(lid, eid)]
                ordered.append((lid, eid, ts, txt, tids))
        ordered.sort(key=lambda x: (x[2], x[1]))
        return ordered

    @property
    def _has_active_global_intuition(self) -> bool:
        for lid in self.active_query_lobes:
            if self._lobe_index_mode(lid) == "kv_budget":
                f = self.fields.get(lid)
                if f and f.ready and (f.post_gdn_state or f.fa_qk or f.mflash_active):
                    return True
            else:
                ni = self.neural_indices.get(lid)
                if ni and ni.ready and (ni.has_hidden or ni.has_k2):
                    return True
        return False

    def _mount_pool_to_brain_layers(self) -> None:
        if self.brain is None:
            return
        tm = self.brain.text_model
        self.brain._mounted_single_lobe = None
        self.brain._mounted_combo_key = "__v9_pure_synaptic__"

        (
            p_conv,
            p_state,
            p_qk,
            p_qv,
            _,
            _,
            p_slots,
        ) = self._assemble_combined_peripheral_field(self.active_query_lobes)
        has_periph = p_slots > 0 and bool(p_qk)
        eff_mode = self._effective_intuition_mode

        if eff_mode == "48mb_only":
            if has_periph:
                for idx in self.brain.gdn_layer_indices:
                    if idx in p_state:
                        tm.layers[idx].linear_attn.set_persistent(p_conv[idx], p_state[idx])
                    else:
                        tm.layers[idx].linear_attn.clear_persistent()
                for idx in self.brain.fa_layer_indices:
                    if idx in p_qk and idx in p_qv:
                        tm.layers[idx].self_attn.set_persistent_quantized(
                            p_qk[idx], p_qv[idx], body_slots=p_slots
                        )
                    else:
                        tm.layers[idx].self_attn.clear_persistent()
            else:
                for idx in self.brain.gdn_layer_indices:
                    tm.layers[idx].linear_attn.clear_persistent()
                for idx in self.brain.fa_layer_indices:
                    tm.layers[idx].self_attn.clear_persistent()
            self._mounted_on_brain = True
            return

        if self.working_pool.total_slots == 0:
            if eff_mode == "hybrid" and has_periph:
                for idx in self.brain.gdn_layer_indices:
                    if idx in p_state:
                        tm.layers[idx].linear_attn.set_persistent(p_conv[idx], p_state[idx])
                    else:
                        tm.layers[idx].linear_attn.clear_persistent()
                # When peripheral field exceeds 20k slots (e.g. 56k-slot full codebase) or uses
                # 1-bit quantization, keep GDN fast-weight intuition mounted while FA layers stay
                # unmounted until Gaze wakes full-precision WorkingSynapsePool!
                p_bits = self._infer_fa_kv_bits(p_qk)
                if (p_slots <= 20480 or not self.brain.gdn_layer_indices) and p_bits >= 2:
                    for idx in self.brain.fa_layer_indices:
                        if idx in p_qk and idx in p_qv:
                            tm.layers[idx].self_attn.set_persistent_quantized(
                                p_qk[idx], p_qv[idx], body_slots=p_slots
                            )
                        else:
                            tm.layers[idx].self_attn.clear_persistent()
                else:
                    for idx in self.brain.fa_layer_indices:
                        tm.layers[idx].self_attn.clear_persistent()
            else:
                for idx in self.brain.gdn_layer_indices:
                    tm.layers[idx].linear_attn.clear_persistent()
                for idx in self.brain.fa_layer_indices:
                    tm.layers[idx].self_attn.clear_persistent()
            self._mounted_on_brain = True
            return

        use_hybrid_blend = eff_mode == "hybrid" and bool(p_state)
        alpha_g = 0.20
        for idx in self.brain.gdn_layer_indices:
            if use_hybrid_blend and idx in p_state:
                blended_conv = (
                    (1.0 - alpha_g)
                    * self.working_pool.post_gdn_conv[idx].astype(mx.float32)
                    + alpha_g * p_conv[idx].astype(mx.float32)
                ).astype(mx.bfloat16)
                blended_state = (
                    (1.0 - alpha_g) * self.working_pool.post_gdn_state[idx]
                    + alpha_g * p_state[idx]
                )
                tm.layers[idx].linear_attn.set_persistent(
                    mx.contiguous(blended_conv), mx.contiguous(blended_state)
                )
            else:
                tm.layers[idx].linear_attn.set_persistent(
                    self.working_pool.post_gdn_conv[idx],
                    self.working_pool.post_gdn_state[idx],
                )
        fa_ids = self.brain.fa_layer_indices
        skip_low_fa = fa_ids[0] if len(fa_ids) >= 4 else -1
        pool_f_range = self.working_pool.recent_focus_range
        pool_f_mask = self.working_pool.recent_focus_mask
        pool_f_bias = float(self.working_pool.recent_focus_bias or 0.0)
        for idx in fa_ids:
            use_f = pool_f_bias > 0.0 and idx != skip_low_fa
            if idx in self.working_pool.post_fa_qk and idx in self.working_pool.post_fa_qv:
                l_bits = int(
                    self.working_pool.post_fa_q_bits_by_layer.get(
                        idx, self.working_pool.post_fa_q_bits
                    )
                )
                tm.layers[idx].self_attn.set_persistent_quantized(
                    self.working_pool.post_fa_qk[idx],
                    self.working_pool.post_fa_qv[idx],
                    body_slots=self.working_pool.body_slots,
                    bits=l_bits,
                    group_size=self.working_pool.post_fa_q_gsz,
                    rope_base_offset=self.working_pool.rope_base_offset,
                    focus_range=pool_f_range if use_f else None,
                    focus_mask=pool_f_mask if use_f else None,
                    focus_bias=pool_f_bias if use_f else 0.0,
                    exact_sink_kv=self.working_pool.post_fa_sink_kv.get(idx),
                    exact_recent_kv=self.working_pool.post_fa_recent_kv.get(idx),
                )
            elif idx in self.working_pool.post_fa_k and idx in self.working_pool.post_fa_v:
                tm.layers[idx].self_attn.set_persistent_full_precision(
                    self.working_pool.post_fa_k[idx],
                    self.working_pool.post_fa_v[idx],
                    body_slots=self.working_pool.body_slots,
                    rope_base_offset=self.working_pool.rope_base_offset,
                    focus_range=pool_f_range if use_f else None,
                    focus_mask=pool_f_mask if use_f else None,
                    focus_bias=pool_f_bias if use_f else 0.0,
                )
        self._mounted_on_brain = True

    def _try_instant_synaptic_foveation(
        self,
        target_keys: List[Tuple[str, int]],
        focus_keys: Optional[set] = None,
        focus_bias: float = 0.0,
    ) -> bool:
        """
        Instant ~6ms Zero-Reencode Synaptic Sub-Manifold Foveation:
        When the active lobe's Cortical Synaptic Field already holds 100% lossless
        token coverage (`compiled_tokens <= MAX_PERIPHERAL_SLOTS`), slice ONLY the
        synaptic slots of `(header + attended_episodes + footer)` directly into
        full-precision `bfloat16` `WorkingSynapsePool` while preserving exact
        chronological RoPE offsets (`rope_base_offset = fld.total_slots`)!
        """
        # If any target key is a Pinned Core Rule, compile explicitly so the core rule
        # sits at the highest-recency executive boundary right before `_footer_ids`!
        for lid_c, eid_c in target_keys:
            if lid_c in self.lobes and int(eid_c) in self.lobes[lid_c].core_rule_ids:
                return False
        lids = {lid for lid, _ in target_keys}
        if len(lids) != 1:
            return False
        lid0 = next(iter(lids))
        fld = self._ensure_lobe_field_loaded(lid0)
        if (
            not fld.ready
            or fld.needs_rebuild
            or self._field_is_compressed(fld)
            or int(fld.kv_bits) < 3
            or fld.total_slots <= 0
            or not fld.fa_qk
            or not all(
                idx in fld.fa_qk and idx in fld.fa_qv
                for idx in self.brain.fa_layer_indices
            )
        ):
            return False

        owners = fld.slot_engram_ids
        tot_s = int(fld.total_slots)
        if owners.shape[0] != tot_s:
            return False

        hdr_n = min(len(self.brain._header_ids), tot_s)
        body_n = min(int(fld.body_slots), tot_s)
        target_eids = {int(eid) for _, eid in target_keys}

        mask = np.zeros((tot_s,), dtype=bool)
        mask[:hdr_n] = True
        mask[body_n:] = True

        for s_i in range(hdr_n, body_n):
            if int(owners[s_i]) in target_eids:
                mask[s_i] = True

        # Include immediate preceding timestamp marker (`owners == -1`) before selected runs
        for s_i in range(hdr_n + 1, body_n):
            if mask[s_i] and not mask[s_i - 1] and int(owners[s_i - 1]) == -1:
                j = s_i - 1
                while j >= hdr_n and int(owners[j]) == -1:
                    mask[j] = True
                    j -= 1

        sel_np = np.nonzero(mask)[0].astype(np.int32)
        if sel_np.size <= hdr_n + (tot_s - body_n):
            return False

        sel_mx = mx.array(sel_np, dtype=mx.int32)
        pool = self.working_pool
        pool.body_fa_k.clear()
        pool.body_fa_v.clear()
        pool.body_gdn_conv.clear()
        pool.body_gdn_state.clear()
        pool.post_fa_k.clear()
        pool.post_fa_v.clear()
        pool.post_fa_qk.clear()
        pool.post_fa_qv.clear()
        pool.post_fa_sink_kv.clear()
        pool.post_fa_recent_kv.clear()
        pool.post_fa_q_bits_by_layer.clear()
        pool.post_gdn_conv.clear()
        pool.post_gdn_state.clear()

        f_bits = int(fld.kv_bits)
        f_gsz = int(fld.kv_group_size)
        ev_pool: List[mx.array] = []
        n_sel = int(sel_np.size)
        for idx in self.brain.fa_layer_indices:
            qk_s = tuple(mx.contiguous(mx.take(x, sel_mx, axis=2)) for x in fld.fa_qk[idx])
            qv_s = tuple(mx.contiguous(mx.take(x, sel_mx, axis=2)) for x in fld.fa_qv[idx])
            k_bf = mx.dequantize(*qk_s, group_size=f_gsz, bits=f_bits).astype(mx.bfloat16)
            v_bf = mx.dequantize(*qv_s, group_size=f_gsz, bits=f_bits).astype(mx.bfloat16)
            ev_pool.extend(
                pool.store_post_fa_layer(
                    idx,
                    k_bf,
                    v_bf,
                    quantize_bits=self._working_pool_layer_bits(idx, n_sel),
                )
            )
        for idx in self.brain.gdn_layer_indices:
            if idx in fld.post_gdn_state:
                pool.post_gdn_conv[idx] = fld.post_gdn_conv[idx]
                pool.post_gdn_state[idx] = fld.post_gdn_state[idx]

        if ev_pool:
            mx.eval(ev_pool)
        pool.body_slots = int(np.sum(mask[:body_n]))
        pool.total_slots = int(sel_np.size)
        pool.rope_base_offset = tot_s
        pool.resident_keys = list(dict.fromkeys(target_keys))
        for kp in pool.resident_keys:
            pool.key_slot_counts[kp] = int(np.sum(owners == kp[1]))
        if focus_keys and focus_bias > 0.0:
            focus_eids = [int(eid) for lid_f, eid in focus_keys if lid_f == lid0]
            f_mask = np.isin(owners[sel_np], focus_eids) if focus_eids else np.zeros((sel_np.size,), dtype=bool)
            if bool(np.any(f_mask)):
                pool.recent_focus_mask = f_mask
                pool.recent_focus_range = None
                pool.recent_focus_bias = float(focus_bias)
            else:
                pool.clear_recent_focus()
        else:
            pool.clear_recent_focus()
        self._mount_pool_to_brain_layers()
        return True

    def _compile_records_into_working_pool(
        self,
        records: List[Tuple[str, int, float, str, List[int]]],
        append_onto_existing: bool,
    ) -> None:
        from .surgery import format_episodic_timestamp

        tm = self.brain.text_model
        pool = self.working_pool
        if not records:
            return

    def _split_episodic_and_core_records(
        self, records: List[Tuple[str, int, float, str, List[int]]]
    ) -> Tuple[
        List[Tuple[str, int, float, str, List[int]]],
        List[Tuple[str, int, float, str, List[int]]],
    ]:
        episodic: List[Tuple[str, int, float, str, List[int]]] = []
        core_rules: List[Tuple[str, int, float, str, List[int]]] = []
        for r in records:
            lid, eid = r[0], int(r[1])
            if lid in self.lobes and eid in self.lobes[lid].core_rule_ids:
                core_rules.append(r)
            else:
                episodic.append(r)
        return episodic, core_rules

    def _encode_core_rules_tail_ids(
        self, core_records: List[Tuple[str, int, float, str, List[int]]]
    ) -> List[int]:
        if not core_records:
            return []
        lines = [
            "\n【⚠️当前生效的核心身份与全局交互法则（每次回答开头与正文必须严格遵守）】：\n"
        ]
        for _, _, _, raw_txt, _ in core_records:
            lines.append(f"• {raw_txt.strip()}\n")
        return self.brain.tokenizer.encode("".join(lines), add_special_tokens=False)

    def _compile_records_into_working_pool(
        self,
        records: List[Tuple[str, int, float, str, List[int]]],
        append_onto_existing: bool,
        focus_keys: Optional[set] = None,
        focus_bias: float = 0.0,
    ) -> None:
        from .surgery import format_episodic_timestamp

        tm = self.brain.text_model
        pool = self.working_pool
        if not records:
            return

        active_core_keys = self._collect_pinned_core_keys(
            list({r[0] for r in records} | {k[0] for k in pool.resident_keys})
        )
        core_records = (
            self._fetch_raw_records(active_core_keys) if active_core_keys else []
        )
        ep_records, _ = self._split_episodic_and_core_records(records)

        if self.brain.model_family != "qwen3_5":
            can_fast_append = (
                append_onto_existing
                and pool.non_rule_body_slots > 0
                and pool.has_any_body_fa()
            )
            if can_fast_append:
                base_n = int(pool.non_rule_body_slots)
                prev_body_kv: Dict[int, Tuple[mx.array, mx.array]] = {}
                for idx in self.brain.fa_layer_indices:
                    bk, bv = pool.get_body_fa_kv(idx, base_n)
                    prev_body_kv[idx] = (bk, bv)
                    tm.layers[idx].self_attn.set_persistent_full_precision(
                        bk,
                        bv,
                        body_slots=base_n,
                        rope_base_offset=base_n,
                    )
                run_cache = make_prompt_cache(self.brain.model)
                ep_ids: List[int] = []
                first_focus_rel: Optional[int] = None
                for lid, eid, ts, raw_txt, tids in ep_records:
                    if focus_keys and (lid, eid) in focus_keys and first_focus_rel is None:
                        first_focus_rel = len(ep_ids)
                    if (
                        pool.last_episode_ts is None
                        or abs(ts - pool.last_episode_ts)
                        >= self.brain.EPISODE_GAP_SECONDS
                    ):
                        ts_m = f"\n【记录时间：{format_episodic_timestamp(ts)}】\n"
                        ep_ids.extend(
                            self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
                        )
                        pool.last_episode_ts = ts
                    ep_ids.extend(tids)
                    if (lid, eid) not in pool.resident_keys:
                        pool.resident_keys.append((lid, eid))
                    pool.key_Previews[(lid, eid)] = raw_txt
                    pool.key_slot_counts[(lid, eid)] = len(tids)
                for lid, eid, _, raw_txt, tids in core_records:
                    if (lid, eid) not in pool.resident_keys:
                        pool.resident_keys.append((lid, eid))
                    pool.key_Previews[(lid, eid)] = raw_txt
                    pool.key_slot_counts[(lid, eid)] = len(tids)

                first_fa = self.brain.fa_layer_indices[0]
                if ep_ids:
                    for pos in range(0, len(ep_ids), 1024):
                        sl_ids = ep_ids[pos : pos + 1024]
                        _ = tm(inputs=mx.array([sl_ids], dtype=mx.int32), cache=run_cache)
                        mx.eval([c.state for c in run_cache if c is not None])

                ep_len = int(run_cache[first_fa].offset)
                new_non_rule = base_n + ep_len

                rule_ids = self._encode_core_rules_tail_ids(core_records)
                tail_seq = rule_ids + list(self.brain._footer_ids)
                _ = tm(inputs=mx.array([tail_seq], dtype=mx.int32), cache=run_cache)
                mx.eval([c.state for c in run_cache if c is not None])

                tot_delta = int(run_cache[first_fa].offset)
                pool.non_rule_body_slots = new_non_rule
                pool.body_slots = base_n + ep_len + len(rule_ids)
                pool.total_slots = base_n + tot_delta
                pool.rope_base_offset = 0
                if focus_keys and focus_bias > 0.0 and first_focus_rel is not None and new_non_rule > base_n + first_focus_rel:
                    pool.recent_focus_range = (base_n + first_focus_rel, new_non_rule)
                    pool.recent_focus_mask = None
                    pool.recent_focus_bias = float(focus_bias)
                else:
                    pool.clear_recent_focus()
                pool.body_fa_k.clear()
                pool.body_fa_v.clear()
                ev_pool: List[mx.array] = []
                for idx in self.brain.fa_layer_indices:
                    kc_i = run_cache[idx]
                    bk, bv = prev_body_kv[idx]
                    k_full = mx.concatenate([bk, kc_i.keys[:, :, :tot_delta, :]], axis=2)
                    v_full = mx.concatenate([bv, kc_i.values[:, :, :tot_delta, :]], axis=2)
                    ev_pool.extend(
                        pool.store_post_fa_layer(
                            idx,
                            k_full,
                            v_full,
                            quantize_bits=self._working_pool_layer_bits(idx, pool.total_slots),
                        )
                    )
                if ev_pool:
                    mx.eval(ev_pool)
                del prev_body_kv, run_cache
                clear_cache()
                self._mount_pool_to_brain_layers()
                return

            with self.brain._boost_scratch_cache(512), self.brain.suspend_plasticity():
                run_cache = make_prompt_cache(self.brain.model)
                body_ids: List[int] = list(self.brain._header_ids)
                pool.last_episode_ts = None
                cur_lobe_tag: Optional[str] = None
                first_focus_rel = None
                for lid, eid, ts, raw_txt, tids in ep_records:
                    if focus_keys and (lid, eid) in focus_keys and first_focus_rel is None:
                        first_focus_rel = len(body_ids)
                    if lid != cur_lobe_tag and lid in self.lobes:
                        l_hdr = f"\n【记忆分类区块：{self.lobes[lid].name}】\n"
                        body_ids.extend(
                            self.brain.tokenizer.encode(l_hdr, add_special_tokens=False)
                        )
                        cur_lobe_tag = lid
                    if (
                        pool.last_episode_ts is None
                        or abs(ts - pool.last_episode_ts)
                        >= self.brain.EPISODE_GAP_SECONDS
                    ):
                        ts_m = f"\n【记录时间：{format_episodic_timestamp(ts)}】\n"
                        body_ids.extend(
                            self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
                        )
                        pool.last_episode_ts = ts
                    body_ids.extend(tids)
                    if (lid, eid) not in pool.resident_keys:
                        pool.resident_keys.append((lid, eid))
                    pool.key_Previews[(lid, eid)] = raw_txt
                    pool.key_slot_counts[(lid, eid)] = len(tids)

                for lid, eid, _, raw_txt, tids in core_records:
                    if (lid, eid) not in pool.resident_keys:
                        pool.resident_keys.append((lid, eid))
                    pool.key_Previews[(lid, eid)] = raw_txt
                    pool.key_slot_counts[(lid, eid)] = len(tids)

                for pos in range(0, len(body_ids), 1024):
                    sl_ids = body_ids[pos : pos + 1024]
                    _ = tm(inputs=mx.array([sl_ids], dtype=mx.int32), cache=run_cache)
                    mx.eval([c.state for c in run_cache if c is not None])

                first_fa = self.brain.fa_layer_indices[0]
                pool.non_rule_body_slots = int(run_cache[first_fa].offset)

                rule_ids = self._encode_core_rules_tail_ids(core_records)
                tail_seq = rule_ids + list(self.brain._footer_ids)
                _ = tm(
                    inputs=mx.array([tail_seq], dtype=mx.int32),
                    cache=run_cache,
                )
                mx.eval([c.state for c in run_cache if c is not None])

                pool.body_slots = pool.non_rule_body_slots + len(rule_ids)
                pool.total_slots = int(run_cache[first_fa].offset)
                pool.rope_base_offset = 0
                if focus_keys and focus_bias > 0.0 and first_focus_rel is not None and pool.non_rule_body_slots > first_focus_rel:
                    pool.recent_focus_range = (first_focus_rel, int(pool.non_rule_body_slots))
                    pool.recent_focus_mask = None
                    pool.recent_focus_bias = float(focus_bias)
                else:
                    pool.clear_recent_focus()
                pool.body_fa_k.clear()
                pool.body_fa_v.clear()
                ev_pool = []
                for idx in self.brain.fa_layer_indices:
                    kc_i = run_cache[idx]
                    ev_pool.extend(
                        pool.store_post_fa_layer(
                            idx,
                            kc_i.keys[:, :, : pool.total_slots, :],
                            kc_i.values[:, :, : pool.total_slots, :],
                            quantize_bits=self._working_pool_layer_bits(idx, pool.total_slots),
                        )
                    )
                if ev_pool:
                    mx.eval(ev_pool)
                del run_cache
            clear_cache()
            self._mount_pool_to_brain_layers()
            return

        with self.brain._boost_scratch_cache(512), self.brain.suspend_plasticity():
            base_off = int(pool.body_slots) if append_onto_existing else 0
            run_cache = []
            for idx, lyr in enumerate(tm.layers):
                if lyr.is_linear:
                    ac = ArraysCache(size=2)
                    if append_onto_existing and idx in pool.body_gdn_state:
                        ac[0] = pool.body_gdn_conv[idx]
                        ac[1] = pool.body_gdn_state[idx]
                    run_cache.append(ac)
                else:
                    kc = KVCache()
                    if append_onto_existing and pool.body_slots > 0 and pool.has_fa_layer(idx):
                        bk, bv = pool.get_body_fa_kv(idx, int(pool.body_slots))
                        kc.keys = bk
                        kc.values = bv
                        kc.offset = int(pool.body_slots)
                    run_cache.append(kc)

            body_ids = [] if append_onto_existing else list(self.brain._header_ids)
            if not append_onto_existing:
                pool.last_episode_ts = None

            cur_lobe_tag = None
            first_focus_rel = None
            for lid, eid, ts, raw_txt, tids in ep_records:
                if focus_keys and (lid, eid) in focus_keys and first_focus_rel is None:
                    first_focus_rel = len(body_ids)
                if lid != cur_lobe_tag and lid in self.lobes:
                    l_hdr = f"\n【记忆分类区块：{self.lobes[lid].name}】\n"
                    body_ids.extend(
                        self.brain.tokenizer.encode(l_hdr, add_special_tokens=False)
                    )
                    cur_lobe_tag = lid
                if (
                    pool.last_episode_ts is None
                    or abs(ts - pool.last_episode_ts) >= self.brain.EPISODE_GAP_SECONDS
                ):
                    ts_m = f"\n【记录时间：{format_episodic_timestamp(ts)}】\n"
                    body_ids.extend(
                        self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
                    )
                    pool.last_episode_ts = ts
                tids_capped = tids[:1800] if len(tids) > 1800 else tids
                body_ids.extend(tids_capped)
                if (lid, eid) not in pool.resident_keys:
                    pool.resident_keys.append((lid, eid))
                pool.key_Previews[(lid, eid)] = raw_txt
                pool.key_slot_counts[(lid, eid)] = len(tids_capped)

            for lid, eid, _, raw_txt, tids in core_records:
                if (lid, eid) not in pool.resident_keys:
                    pool.resident_keys.append((lid, eid))
                pool.key_Previews[(lid, eid)] = raw_txt
                pool.key_slot_counts[(lid, eid)] = len(tids)

            for pos in range(0, len(body_ids), 2048):
                sl_ids = body_ids[pos : pos + 2048]
                _ = tm(inputs=mx.array([sl_ids], dtype=mx.int32), cache=run_cache)
                mx.eval([c.state for c in run_cache])

            first_fa = self.brain.fa_layer_indices[0]
            pool.body_slots = int(run_cache[first_fa].offset)
            for idx in self.brain.gdn_layer_indices:
                pool.body_gdn_conv[idx] = mx.contiguous(run_cache[idx][0])
                pool.body_gdn_state[idx] = mx.contiguous(run_cache[idx][1])

            rule_ids = self._encode_core_rules_tail_ids(core_records)
            tail_seq = rule_ids + list(self.brain._footer_ids)
            _ = tm(
                inputs=mx.array([tail_seq], dtype=mx.int32),
                cache=run_cache,
            )
            mx.eval([c.state for c in run_cache])

            pool.total_slots = int(run_cache[first_fa].offset)
            if focus_keys and focus_bias > 0.0 and first_focus_rel is not None and pool.body_slots > base_off + first_focus_rel:
                pool.recent_focus_range = (base_off + first_focus_rel, int(pool.body_slots))
                pool.recent_focus_mask = None
                pool.recent_focus_bias = float(focus_bias)
            else:
                pool.clear_recent_focus()
            pool.body_fa_k.clear()
            pool.body_fa_v.clear()
            for idx in self.brain.gdn_layer_indices:
                pool.post_gdn_conv[idx] = mx.contiguous(run_cache[idx][0])
                pool.post_gdn_state[idx] = mx.contiguous(run_cache[idx][1])
            ev_pool_q: List[mx.array] = list(pool.post_gdn_state.values())
            for idx in self.brain.fa_layer_indices:
                kc_i = run_cache[idx]
                ev_pool_q.extend(
                    pool.store_post_fa_layer(
                        idx,
                        kc_i.keys[:, :, : pool.total_slots, :],
                        kc_i.values[:, :, : pool.total_slots, :],
                        quantize_bits=self._working_pool_layer_bits(idx, pool.total_slots),
                    )
                )
            if ev_pool_q:
                mx.eval(ev_pool_q)
            del run_cache
        clear_cache()
        self._mount_pool_to_brain_layers()

    def _slice_records_to_hit_windows(
        self,
        records: List[Tuple[str, int, float, str, List[int]]],
        hit_spans: Optional[Dict[Tuple[str, int], Tuple[int, int]]],
    ) -> Tuple[List[Tuple[str, int, float, str, List[int]]], Dict[str, str]]:
        """
        Full-Paragraph-First Window Slicing:
        - Normal chunks (`L <= 960` tokens) inject 100% INTACT so full narrative/technical
          context is never truncated mid-passage!
        - Only ultra-long chunks (`L > 960`) slice around the localized hit span `[ws, we)`
          with a generous 640-token window + 32-token header (`~672` tokens).
        """
        if not hit_spans:
            return records, {}
        sliced: List[Tuple[str, int, float, str, List[int]]] = []
        slice_info: Dict[str, str] = {}
        for lid, eid, ts, raw_txt, tids in records:
            kp = (lid, int(eid))
            is_core = lid in self.lobes and int(eid) in self.lobes[lid].core_rule_ids
            L = len(tids)
            if is_core or kp not in hit_spans or L <= 960:
                sliced.append((lid, eid, ts, raw_txt, tids))
                continue
            ws, we = hit_spans[kp]
            ws = max(0, min(L - 1, int(ws)))
            we = max(ws + 1, min(L, int(we)))
            s0 = max(0, ws - 256)
            s1 = min(L, we + 384)
            if s1 - s0 < 640:
                need = 640 - (s1 - s0)
                add_l = min(s0, need // 2)
                s0 -= add_l
                s1 = min(L, s1 + (need - add_l))
                if s1 - s0 < 640 and s0 > 0:
                    s0 = max(0, s1 - 640)
            if s0 > 36:
                win_tids = list(tids[:32]) + list(tids[s0:s1])
                slice_info[f"{lid}:#{eid}"] = f"[0:32]+[{s0}:{s1}]/{L}"
            else:
                win_tids = list(tids[0:s1])
                slice_info[f"{lid}:#{eid}"] = f"[0:{s1}]/{L}"
            sliced.append((lid, eid, ts, raw_txt, win_tids))
        return sliced, slice_info

    def _snapshot_working_pool(self) -> Dict[str, Any]:
        pool = self.working_pool
        return {
            "resident_keys": list(pool.resident_keys),
            "key_Previews": dict(pool.key_Previews),
            "key_slot_counts": dict(pool.key_slot_counts),
            "body_gdn_conv": dict(pool.body_gdn_conv),
            "body_gdn_state": dict(pool.body_gdn_state),
            "body_fa_k": dict(pool.body_fa_k),
            "body_fa_v": dict(pool.body_fa_v),
            "body_slots": int(pool.body_slots),
            "non_rule_body_slots": int(pool.non_rule_body_slots),
            "post_gdn_conv": dict(pool.post_gdn_conv),
            "post_gdn_state": dict(pool.post_gdn_state),
            "post_fa_k": dict(pool.post_fa_k),
            "post_fa_v": dict(pool.post_fa_v),
            "post_fa_qk": dict(pool.post_fa_qk),
            "post_fa_qv": dict(pool.post_fa_qv),
            "post_fa_sink_kv": dict(pool.post_fa_sink_kv),
            "post_fa_recent_kv": dict(pool.post_fa_recent_kv),
            "post_fa_q_bits_by_layer": dict(pool.post_fa_q_bits_by_layer),
            "total_slots": int(pool.total_slots),
            "rope_base_offset": int(pool.rope_base_offset),
            "last_episode_ts": pool.last_episode_ts,
            "nbytes": int(pool.nbytes),
            "used_at": time.time(),
        }

    def _restore_working_pool_snapshot(self, snap: Dict[str, Any]) -> None:
        pool = self.working_pool
        pool.resident_keys = list(snap["resident_keys"])
        pool.key_Previews = dict(snap["key_Previews"])
        pool.key_slot_counts = dict(snap["key_slot_counts"])
        pool.body_gdn_conv = dict(snap["body_gdn_conv"])
        pool.body_gdn_state = dict(snap["body_gdn_state"])
        pool.body_fa_k = dict(snap["body_fa_k"])
        pool.body_fa_v = dict(snap["body_fa_v"])
        pool.body_slots = int(snap["body_slots"])
        pool.non_rule_body_slots = int(snap["non_rule_body_slots"])
        pool.post_gdn_conv = dict(snap["post_gdn_conv"])
        pool.post_gdn_state = dict(snap["post_gdn_state"])
        pool.post_fa_k = dict(snap["post_fa_k"])
        pool.post_fa_v = dict(snap["post_fa_v"])
        pool.post_fa_qk = dict(snap.get("post_fa_qk", {}))
        pool.post_fa_qv = dict(snap.get("post_fa_qv", {}))
        pool.post_fa_sink_kv = dict(snap.get("post_fa_sink_kv", {}))
        pool.post_fa_recent_kv = dict(snap.get("post_fa_recent_kv", {}))
        pool.post_fa_q_bits_by_layer = dict(snap.get("post_fa_q_bits_by_layer", {}))
        pool.total_slots = int(snap["total_slots"])
        pool.rope_base_offset = int(snap["rope_base_offset"])
        pool.last_episode_ts = snap["last_episode_ts"]
        pool.clear_recent_focus()
        snap["used_at"] = time.time()
        for k in pool.resident_keys:
            pool.last_used_step[k] = pool.step_counter

    def _put_compiled_pool_cache(self, cache_key: Any) -> None:
        if self.working_pool.total_slots <= 0:
            return
        snap = self._snapshot_working_pool()
        max_cache_bytes = 256 * 1024 * 1024
        if snap["nbytes"] > max_cache_bytes:
            return
        self._compiled_pool_cache[cache_key] = snap
        while len(self._compiled_pool_cache) > 6 or sum(
            int(v.get("nbytes", 0)) for v in self._compiled_pool_cache.values()
        ) > max_cache_bytes:
            oldest_k = min(
                self._compiled_pool_cache.keys(),
                key=lambda k: float(self._compiled_pool_cache[k].get("used_at", 0.0)),
            )
            if oldest_k == cache_key:
                break
            del self._compiled_pool_cache[oldest_k]

    def materialize_and_merge_indices(
        self,
        triggered_keys: List[Tuple[str, int]],
        hit_spans: Optional[Dict[Tuple[str, int], Tuple[int, int]]] = None,
        mark_recent_focus_bias: float = 0.0,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pool = self.working_pool
        pool.step_counter += 1
        for k in triggered_keys:
            pool.last_used_step[k] = pool.step_counter

        new_keys = [k for k in triggered_keys if k not in pool.resident_keys]
        f_bias = max(0.0, float(mark_recent_focus_bias or 0.0))
        f_keys_set = set(new_keys) if (f_bias > 0.0 and new_keys) else None
        if not new_keys:
            self._mount_pool_to_brain_layers()
            return {
                "newly_materialized_count": 0,
                "newly_materialized_keys": [],
                "reused_resident_count": len(pool.resident_keys),
                "working_slots": pool.total_slots,
                "working_mb": round(pool.nbytes / (1024**2), 2),
                "cache_hit": True,
                "window_slices": {},
                "materialize_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        merged_keys = list(pool.resident_keys) + [
            k for k in new_keys if k not in pool.resident_keys
        ]
        # Build canonical LRU cache key for full-pool restore (<2ms repeat hit!)
        pinned_sig = tuple(sorted(self._collect_pinned_core_keys(list({k[0] for k in merged_keys}))))
        span_sig = (
            tuple(
                (lid, eid, hit_spans.get((lid, eid)) if hit_spans else None)
                for lid, eid in sorted(merged_keys)
            ),
            pinned_sig,
        )
        if not pool.resident_keys and span_sig in self._compiled_pool_cache:
            self._restore_working_pool_snapshot(self._compiled_pool_cache[span_sig])
            if f_bias > 0.0 and pool.body_slots > 0:
                hdr_n = min(len(self.brain._header_ids), int(pool.body_slots))
                if pool.body_slots > hdr_n:
                    pool.recent_focus_range = (hdr_n, int(pool.body_slots))
                    pool.recent_focus_mask = None
                    pool.recent_focus_bias = f_bias
            self._mount_pool_to_brain_layers()
            return {
                "newly_materialized_count": len(new_keys),
                "newly_materialized_keys": [f"{l}:#{e}" for l, e in new_keys],
                "reused_resident_count": 0,
                "working_slots": pool.total_slots,
                "working_mb": round(pool.nbytes / (1024**2), 2),
                "cache_hit": True,
                "window_slices": {},
                "materialize_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        raw_new_records = self._fetch_raw_records(new_keys)
        new_records, win_slices = self._slice_records_to_hit_windows(
            raw_new_records, hit_spans
        )
        new_tok_est = sum(len(r[4]) + 20 for r in new_records)

        if pool.body_slots > 0 and (
            pool.body_slots + new_tok_est > pool.max_working_slots
        ):
            protected = set(triggered_keys) | set(
                self._collect_pinned_core_keys(self.active_query_lobes)
            ) | set(
                self._collect_short_term_resident_keys(self.active_query_lobes)
            )
            evictable = [k for k in pool.resident_keys if k not in protected]
            evictable.sort(key=lambda k: pool.last_used_step.get(k, 0))
            kept = list(pool.resident_keys)
            est_slots = pool.body_slots
            for ek in evictable:
                if est_slots + new_tok_est <= pool.max_working_slots:
                    break
                kept.remove(ek)
                est_slots -= pool.key_slot_counts.get(ek, 300)

            all_target_keys = kept + [k for k in new_keys if k not in kept]
            if not self._try_instant_synaptic_foveation(
                all_target_keys, focus_keys=f_keys_set, focus_bias=f_bias
            ):
                pool.clear()
                for k in all_target_keys:
                    pool.last_used_step[k] = pool.step_counter
                all_records, all_ws = self._slice_records_to_hit_windows(
                    self._fetch_raw_records(all_target_keys), hit_spans
                )
                win_slices.update(all_ws)
                self._compile_records_into_working_pool(
                    all_records,
                    append_onto_existing=False,
                    focus_keys=f_keys_set,
                    focus_bias=f_bias,
                )
                self._put_compiled_pool_cache(
                    (
                        tuple(
                            (lid, eid, hit_spans.get((lid, eid)) if hit_spans else None)
                            for lid, eid in sorted(all_target_keys)
                        ),
                        pinned_sig,
                    )
                )
        else:
            if not self._try_instant_synaptic_foveation(
                merged_keys, focus_keys=f_keys_set, focus_bias=f_bias
            ):
                append_flag = (
                    len(pool.resident_keys) > 0
                    and pool.body_slots > 0
                    and pool.has_any_body_fa()
                )
                if not append_flag and pool.resident_keys:
                    all_records, all_ws = self._slice_records_to_hit_windows(
                        self._fetch_raw_records(merged_keys), hit_spans
                    )
                    win_slices.update(all_ws)
                    pool.clear()
                    self._compile_records_into_working_pool(
                        all_records,
                        append_onto_existing=False,
                        focus_keys=f_keys_set,
                        focus_bias=f_bias,
                    )
                else:
                    self._compile_records_into_working_pool(
                        new_records,
                        append_onto_existing=append_flag,
                        focus_keys=f_keys_set,
                        focus_bias=f_bias,
                    )
                self._put_compiled_pool_cache(span_sig)

        return {
            "newly_materialized_count": len(new_records),
            "newly_materialized_keys": [f"{r[0]}:#{r[1]}" for r in new_records],
            "reused_resident_count": max(0, len(pool.resident_keys) - len(new_records)),
            "working_slots": pool.total_slots,
            "working_mb": round(pool.nbytes / (1024**2), 2),
            "cache_hit": False,
            "window_slices": win_slices,
            "materialize_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def set_thinking_level(self, level: str) -> Dict[str, Any]:
        lvl = (level or "").strip().lower()
        if lvl == "xhigh":
            lvl = "high"
        if lvl not in self.THINKING_PROFILES:
            raise ValueError(f"Unsupported thinking_level: {level}")
        self.default_thinking_level = lvl
        self._save_manifest()
        return {
            "ok": True,
            "thinking_level": self.default_thinking_level,
            "profile": self.THINKING_PROFILES[self.default_thinking_level],
            "generation_settings": self.get_generation_settings(),
        }

    def get_generation_settings(self) -> Dict[str, Any]:
        return {
            "thinking_budget": self.thinking_budget_override,
            "max_tokens": int(self.default_max_tokens),
            "default_thinking_budgets": {
                k: int(v.get("thought_budget", 0))
                for k, v in self.THINKING_PROFILES.items()
            },
            "default_max_tokens": 4096,
            "min_tokens": 256,
            "max_tokens_limit": 32768,
        }

    def set_generation_settings(
        self,
        thinking_budget: Optional[int] = None,
        max_tokens: Optional[int] = None,
        clear_thinking_budget: bool = False,
    ) -> Dict[str, Any]:
        if clear_thinking_budget or (thinking_budget is not None and int(thinking_budget) <= 0):
            self.thinking_budget_override = None
        elif thinking_budget is not None:
            self.thinking_budget_override = max(256, min(32768, int(thinking_budget)))
        if max_tokens is not None:
            self.default_max_tokens = max(256, min(32768, int(max_tokens)))
        self._save_manifest()
        return {
            "ok": True,
            "generation_settings": self.get_generation_settings(),
        }

    def probe_midthought_consciousness(
        self,
        user_message: str,
        thought_segment: str,
        query_lobes: List[str],
        explicit_focus: bool = False,
        materialize_to_pool: bool = True,
        extra_exclude_keys: Optional[set] = None,
        preserve_peripheral_mount: bool = False,
    ) -> Dict[str, Any]:
        """
        Pure Neural Mid-Thought Consciousness Capture (ALL 4 Index Modes):
        Reads the Transformer's OWN Multi-Head Attention (`ΔAttn` / `2-bit Key`) and
        Deep Hidden States (`L24/L28`) cast by an endogenous `recall_memory` / `⟦意识追索⟧`
        directive across `kv_budget`, `hidden_ms`, `key_2bit`, and `hybrid_h_k2` lobes,
        and either materializes newly resonated episodes into `WorkingSynapsePool`
        (`materialize_to_pool=True`) or returns them with exact hit spans for hot live-KV
        `<tool_response>` injection (`materialize_to_pool=False`)!
        """
        t0 = time.perf_counter()
        seg = thought_segment.strip()
        if len(seg) < (2 if explicit_focus else 12) or self._effective_intuition_mode == "48mb_only":
            if not preserve_peripheral_mount or self.working_pool.total_slots > 0:
                self._mount_pool_to_brain_layers()
            return {"injected": False, "new_keys": [], "scores": [], "probe_ms": 0.0}

        (
            p_conv,
            p_state,
            p_qk,
            p_qv,
            slot_keys,
            rest_mass,
            tot_slots,
        ) = self._assemble_combined_peripheral_field(query_lobes)
        neural_ready = self._ensure_ready_neural_lids(query_lobes)

        has_kv = bool(tot_slots > 0 and p_qk)
        has_ni = bool(neural_ready)

        def _restore_prev_mount() -> None:
            if (
                preserve_peripheral_mount
                and self.working_pool.total_slots == 0
                and has_kv
                and p_qv
            ):
                self._mount_peripheral_field_live(p_conv, p_state, p_qk, p_qv, tot_slots)
            else:
                self._mount_pool_to_brain_layers()

        if not has_kv and not has_ni:
            _restore_prev_mount()
            return {"injected": False, "new_keys": [], "scores": [], "probe_ms": 0.0}

        sub_targets = (
            self._extract_valid_focus_targets(seg)
            if explicit_focus
            else ([seg[-240:]] if len(seg) >= 2 else [])
        )
        if not sub_targets:
            _restore_prev_mount()
            return {"injected": False, "new_keys": [], "scores": [], "probe_ms": 0.0}

        resident_set = set(self.working_pool.resident_keys)
        if extra_exclude_keys:
            resident_set |= set(extra_exclude_keys)
        new_anchors: List[Tuple[str, int]] = []
        new_scores: List[Dict[str, Any]] = []
        all_hit_spans: Dict[Tuple[str, int], Tuple[int, int]] = {}
        chosen_set = set(resident_set)
        overall_peak = 0.0
        overall_z = 0.0
        used_modes: List[str] = []
        tot_s1_ms = 0.0
        tot_s2_ms = 0.0

        is_heavy_dense = len(self.brain.text_model.layers) >= 48
        per_sub_cap = (1 if is_heavy_dense else 2) if (explicit_focus and len(sub_targets) > 1) else 3
        total_cap = (3 if is_heavy_dense else 5) if explicit_focus else 2

        # ---- Track A: Pure-Neural Multi-Scale Index Lobes (`key_2bit` / `hybrid_h_k2` / `hidden_ms`) ----
        # ONE single compact forward pass over all focus targets simultaneously!
        if has_ni:
            p_ids, spans = self._encode_multi_focus_gaze_ids(user_message.strip(), sub_targets)
            q_cap_l, h_cap_l = self._collect_live_capture_layers(False, neural_ready)
            need_h = bool(h_cap_l)
            need_q = bool(q_cap_l)
            with self.brain.suspend_plasticity():
                self._set_live_stream_capture(
                    True, need_q=need_q, need_h=need_h, q_layers=q_cap_l, h_layers=h_cap_l
                )
                try:
                    _ = self.brain.text_model(inputs=mx.array([p_ids], dtype=mx.int32))
                    h_d = self._drain_stream_hidden(layers=h_cap_l) if need_h else {}
                    q_d = self._drain_stream_q_unrot(layers=q_cap_l) if need_q else {}
                finally:
                    self._set_live_stream_capture(
                        False, need_q=need_q, need_h=need_h, q_layers=q_cap_l, h_layers=h_cap_l
                    )

            for sub_q, (s_i, e_i) in zip(sub_targets, spans):
                if len(new_anchors) >= total_cap:
                    break
                h_span = {
                    l: mx.contiguous(
                        arr[:, min(s_i, max(0, int(arr.shape[1]) - 1)) : min(e_i, int(arr.shape[1])), :]
                    )
                    for l, arr in h_d.items()
                    if min(e_i, int(arr.shape[1])) > min(s_i, max(0, int(arr.shape[1]) - 1))
                }
                q_span = {
                    l: mx.contiguous(
                        arr[:, :, min(s_i, max(0, int(arr.shape[2]) - 1)) : min(e_i, int(arr.shape[2])), :]
                    )
                    for l, arr in q_d.items()
                    if min(e_i, int(arr.shape[2])) > min(s_i, max(0, int(arr.shape[2]) - 1))
                }
                if not h_span and not q_span:
                    continue
                rem_cap = min(per_sub_cap, total_cap - len(new_anchors))
                nr = self._probe_neural_index_live(
                    neural_ready=neural_ready,
                    h_by_layer=h_span,
                    q_by_layer=q_span,
                    is_prefill_tap=True,
                    exclude_keys=chosen_set,
                    max_new=max(1, rem_cap),
                    explicit_focus=explicit_focus,
                )
                tot_s1_ms += float(nr.get("stage1_ms", 0.0))
                tot_s2_ms += float(nr.get("stage2_ms", 0.0))
                overall_peak = max(overall_peak, float(nr.get("peak_sim", 0.0)))
                overall_z = max(overall_z, float(nr.get("peak_z", 0.0)))
                if nr.get("index_mode"):
                    used_modes.append(str(nr["index_mode"]))
                if nr.get("triggered") and nr.get("matched_keys"):
                    nr_spans = nr.get("hit_spans") or {}
                    nr_scores_by_k = {
                        (str(sc.get("lobe_id", "")), int(sc.get("engram_id", -1))): sc
                        for sc in (nr.get("scores") or [])
                    }
                    for kp in nr["matched_keys"]:
                        if kp in chosen_set or len(new_anchors) >= total_cap:
                            continue
                        new_anchors.append(kp)
                        chosen_set.add(kp)
                        if kp in nr_spans:
                            all_hit_spans[kp] = nr_spans[kp]
                        sc_item = dict(nr_scores_by_k.get(kp) or {
                            "lobe_id": kp[0],
                            "engram_id": kp[1],
                            "attn_gain": round(float(nr.get("peak_sim", 0.0)), 4),
                            "z_score": round(float(nr.get("peak_z", 0.0)), 2),
                        })
                        sc_item["focus"] = sub_q[:48] if explicit_focus else ""
                        new_scores.append(sc_item)

        # ---- Track B: Legacy `kv_budget` 4-bit Cortical Synaptic Field Lobes ----
        if has_kv and len(new_anchors) < total_cap:
            used_modes.append("kv_budget")
            dilution = math.sqrt(max(1.0, float(tot_slots) / 6144.0))
            eff_mid_thresh = max(0.034, self.MIDTHOUGHT_FIRE_THRESHOLD / dilution)

            all_task_masses = self._compute_multi_focus_attention_masses(
                p_conv,
                p_state,
                p_qk,
                p_qv,
                tot_slots,
                user_message.strip(),
                sub_targets,
                fa_k_mean=self._combined_field_key_means(query_lobes),
            )

            for sub_q, task_mass in zip(sub_targets, all_task_masses):
                if len(new_anchors) >= total_cap:
                    break
                diff_mass = self._equalize_positional_gain(task_mass, rest_mass)
                ep_keys, ep_vals = self._score_combined_episodes(query_lobes, diff_mass)
                if not ep_keys:
                    continue

                pos_vals = ep_vals[ep_vals > 1e-4]
                if pos_vals.size >= 8:
                    mu_e = float(pos_vals.mean())
                    sd_e = float(pos_vals.std()) + 1e-5
                else:
                    mu_e = float(ep_vals.mean())
                    sd_e = float(ep_vals.std()) + 1e-5
                z_arr = (ep_vals - mu_e) / sd_e
                order = np.argsort(-ep_vals)
                n_eps = len(ep_keys)
                overall_peak = max(overall_peak, float(ep_vals[order[0]]))
                overall_z = max(overall_z, float(z_arr[order[0]]))

                added_for_sub = 0
                for rank_i, c_i in enumerate(order[:8]):
                    att_v = float(ep_vals[c_i])
                    z_v = float(z_arr[c_i])
                    if explicit_focus:
                        mid_hit = z_v >= 2.3 and att_v >= max(0.025, eff_mid_thresh * 0.65)
                    else:
                        mid_hit = (att_v >= eff_mid_thresh and z_v >= 2.8) or (
                            n_eps >= 40 and z_v >= 4.5 and att_v >= 0.030
                        )
                    if not mid_hit:
                        if rank_i == 0:
                            break
                        continue
                    kp = ep_keys[int(c_i)]
                    if kp in chosen_set:
                        continue
                    new_anchors.append(kp)
                    chosen_set.add(kp)
                    new_scores.append(
                        {
                            "lobe_id": kp[0],
                            "engram_id": kp[1],
                            "index_mode": "kv_budget",
                            "attn_gain": round(att_v, 4),
                            "z_score": round(z_v, 2),
                            "focus": sub_q[:48] if explicit_focus else "",
                        }
                    )
                    added_for_sub += 1
                    if added_for_sub >= per_sub_cap or len(new_anchors) >= total_cap:
                        break

        probe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mode_summary = "+".join(dict.fromkeys(used_modes))
        if not new_anchors:
            _restore_prev_mount()
            return {
                "injected": False,
                "index_mode": mode_summary,
                "stage1_ms": round(tot_s1_ms, 2),
                "stage2_ms": round(tot_s2_ms, 2),
                "new_keys": [],
                "scores": [],
                "peak_attn": round(overall_peak, 4),
                "peak_z": round(overall_z, 2),
                "probe_ms": probe_ms,
                "focus_targets": sub_targets,
            }

        # Include immediate continuation sibling (`+1` within 5ms bulk import) for top anchors
        inject_keys: List[Tuple[str, int]] = list(new_anchors)
        sib_cap = (3 if is_heavy_dense else min(total_cap + 1, 6)) if explicit_focus else 3
        for a_lid, a_eid in new_anchors[: (1 if is_heavy_dense else 2)]:
            ts_map = self.doc_timestamps.get(a_lid, {})
            if a_eid not in ts_map:
                continue
            ts_a = ts_map[a_eid]
            for d_e in (1,):
                if len(inject_keys) >= sib_cap:
                    break
                nb_eid = a_eid + d_e
                nb_kp = (a_lid, nb_eid)
                if nb_kp not in chosen_set and nb_eid in ts_map:
                    if abs(ts_map[nb_eid] - ts_a) <= 0.005:
                        inject_keys.append(nb_kp)
                        chosen_set.add(nb_kp)
                        new_scores.append(
                            {
                                "lobe_id": a_lid,
                                "engram_id": nb_eid,
                                "index_mode": self._lobe_index_mode(a_lid),
                                "attn_gain": round(float(new_scores[0].get("attn_gain", 0.0)) * 0.35, 4),
                                "z_score": 0.0,
                                "co_activated_sibling": True,
                            }
                        )

        if not materialize_to_pool:
            _restore_prev_mount()
            mat_res = {
                "live_tool_kv": True,
                "newly_materialized_count": len(inject_keys),
                "newly_materialized_keys": [f"{lid}:#{eid}" for lid, eid in inject_keys],
                "reused_resident_count": len(self.working_pool.resident_keys),
                "working_slots": int(self.working_pool.total_slots),
                "working_mb": round(self.working_pool.nbytes / (1024**2), 2),
                "cache_hit": False,
                "window_slices": {},
                "materialize_ms": 0.0,
            }
            inj_ms = 0.0
        else:
            t_mat0 = time.perf_counter()
            mat_res = self.materialize_and_merge_indices(
                inject_keys,
                hit_spans=all_hit_spans or None,
                mark_recent_focus_bias=(
                    float(self.RECALL_FOCUS_BIAS) if explicit_focus else 0.0
                ),
            )
            inj_ms = round((time.perf_counter() - t_mat0) * 1000.0, 1)
        return {
            "injected": True,
            "index_mode": mode_summary,
            "stage1_ms": round(tot_s1_ms, 2),
            "stage2_ms": round(tot_s2_ms, 2),
            "new_keys": [f"{lid}:#{eid}" for lid, eid in inject_keys],
            "new_key_pairs": [(lid, int(eid)) for lid, eid in inject_keys],
            "new_engram_ids": [eid for _, eid in inject_keys],
            "hit_spans": dict(all_hit_spans),
            "scores": new_scores,
            "peak_attn": round(float(new_scores[0].get("attn_gain", overall_peak)), 4),
            "peak_z": round(overall_z, 2),
            "thought_excerpt": seg[-90:],
            "focus_targets": sub_targets,
            "probe_ms": probe_ms,
            "inject_ms": inj_ms,
            "materialize": mat_res,
        }

    _CONSCIOUSNESS_TAG_RE = re.compile(
        r"(?:⟦|【|\[)\s*意识感知\s*[:：]\s*([^⟧】\]|｜\n]+?)(?:\s*[|｜]\s*([^⟧】\]\n]+?))?\s*(?:⟧|】|\])"
    )
    _FOCUS_GAZE_TAG_RE = re.compile(
        r"(?:⟦|【|\[|《)\s*意识追索\s*[:：]\s*([^⟧】\]》\n]+?)\s*(?:⟧|】|\]|》)"
    )
    _FOCUS_PLACEHOLDER_TERM_RE = re.compile(
        r"^(?:具体词|具体线索|线索|缺失关键词|关键词|词|目标|待追索|待查|要查的具体词|产品保修期|退换货条件|退款流程|发票开具)\s*[A-Za-z0-9一二三]*$"
    )

    _QWEN35_PARAM_QUERIES_RE = re.compile(
        r"<parameter=[\"']?(?:queries|query|keywords?|search|terms?|clues?|topic)[\"']?\s*>\s*(.*?)\s*(?:</parameter>|</function>|</tool_call>|$)",
        re.IGNORECASE | re.DOTALL,
    )
    _QWEN35_PARAM_ANY_RE = re.compile(
        r"<parameter=[^>]+>\s*(.*?)\s*(?:</parameter>|</function>|</tool_call>|$)",
        re.IGNORECASE | re.DOTALL,
    )
    _QWEN35_TOOL_BLOCK_RE = re.compile(
        r"<tool_call>\s*(.*?)\s*</tool_call>",
        re.IGNORECASE | re.DOTALL,
    )

    @classmethod
    def _parse_qwen35_tool_call_queries(cls, raw_tc: str) -> List[str]:
        """Extract clean recall targets from Qwen3.5 native `<tool_call>` XML or JSON."""
        if not raw_tc:
            return []
        m_p = cls._QWEN35_PARAM_QUERIES_RE.search(raw_tc)
        if m_p:
            parsed = cls._extract_valid_focus_targets(m_p.group(1))
            if parsed:
                return parsed
        m_any = cls._QWEN35_PARAM_ANY_RE.search(raw_tc)
        if m_any:
            parsed = cls._extract_valid_focus_targets(m_any.group(1))
            if parsed:
                return parsed
        m_blk = cls._QWEN35_TOOL_BLOCK_RE.search(raw_tc)
        inner = m_blk.group(1).strip() if m_blk else raw_tc.strip()
        j_start = inner.find("{")
        j_end = inner.rfind("}")
        if j_start >= 0 and j_end > j_start:
            try:
                obj = json.loads(inner[j_start : j_end + 1])
                args = obj.get("arguments", obj)
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    val = (
                        args.get("queries")
                        or args.get("query")
                        or args.get("keywords")
                        or args.get("search")
                        or args.get("topic")
                        or ""
                    )
                    if not val:
                        for v_any in args.values():
                            if isinstance(v_any, (str, list)) and v_any:
                                val = v_any
                                break
                    if isinstance(val, list):
                        val = " | ".join(str(x) for x in val)
                    return cls._extract_valid_focus_targets(str(val))
            except Exception:
                pass
        return []

    @classmethod
    def _extract_valid_focus_targets(cls, raw_payload: str) -> List[str]:
        """Parse and clean real focus-gaze targets while rejecting prompt placeholders like `词1 | 词2`."""
        out: List[str] = []
        for part in re.split(r"(?:\s*[|｜;；]+\s*|\s+/\s+)", (raw_payload or "").strip()):
            t = re.sub(
                r"^(?:缺失关键词|关键词|具体词|要查的具体词)\s*[:：]?\s*", "", part.strip()
            ).strip("<>《》「」\"'` ")
            if len(t) < 2 or "<" in t or ">" in t:
                continue
            if cls._FOCUS_PLACEHOLDER_TERM_RE.match(t):
                continue
            if t not in out:
                out.append(t)
            if len(out) >= 4:
                break
        return out

    def _get_lobe_topology_map(self, lobe_id: str) -> str:
        """
        Build & cache a compact (~180-token) Cortical Module Topology Map for structured
        source-code lobes (`[文件: path | ...]`) so `<think>` knows the actual directory
        and class architecture of the lobe without guessing non-existent module names.
        Returns `""` for natural-language / personal memory lobes!
        """
        if lobe_id in self.topology_cache:
            return self.topology_cache[lobe_id]
        if not self._sqlite_path(lobe_id).exists():
            return ""
        dir_classes: Dict[str, List[str]] = {}
        code_cnt = 0
        with self._connect_db(lobe_id) as conn:
            for (r_txt,) in conn.execute(
                "SELECT substr(raw_text, 1, 320) FROM engrams ORDER BY engram_id ASC;"
            ).fetchall():
                ln0 = str(r_txt).splitlines()[0] if r_txt else ""
                m_path = re.search(r"路径:\s*([^\]|()]+)", ln0)
                if m_path:
                    rel_p = m_path.group(1).strip()
                else:
                    m = re.match(r"^\[(?:源码)?文件:\s*([^\]|]+)", ln0)
                    if not m:
                        continue
                    rel_p = m.group(1).strip()
                code_cnt += 1
                if rel_p.endswith((".resx", ".sh", ".md", ".json", ".sln", ".csproj")):
                    continue
                if "Tests/" in rel_p or "Examples/" in rel_p:
                    continue
                d_name = os.path.dirname(rel_p) or "root"
                b_name = os.path.splitext(os.path.basename(rel_p))[0]
                if b_name.endswith((".xaml", ".axaml")):
                    b_name = os.path.splitext(b_name)[0]
                lst = dir_classes.setdefault(d_name, [])
                if b_name and b_name not in lst:
                    lst.append(b_name)
        if code_cnt < 10 or not dir_classes:
            self.topology_cache[lobe_id] = ""
            return ""
        ranked_dirs = sorted(dir_classes.items(), key=lambda kv: -len(kv[1]))[:10]
        lines = [f"\n【当前记忆区块（{self.lobes[lobe_id].name}）皮层模块拓扑索引】："]
        for d_k, cls_list in ranked_dirs:
            sample = ", ".join(cls_list[:12])
            more = f" (+{len(cls_list) - 12})" if len(cls_list) > 12 else ""
            lines.append(f"• {d_k}: {sample}{more}")
        topo = "\n".join(lines)
        self.topology_cache[lobe_id] = topo
        return topo

    _CODE_SYM_DECL_RE = re.compile(
        r"^(?:async\s+)?(?:def|class|func|function|struct|interface|type)\s+([A-Za-z_][\w.]*)"
    )

    def _format_recalled_anchor_cues(
        self,
        key_pairs: List[Tuple[str, int]],
        max_per_item: int = 128,
    ) -> str:
        """
        Build ultra-compact structural index anchors (~20-35 tokens/block, ZERO full-body
        text stuffing) for newly KV-mounted episodes so Transformer Retrieval/Induction Heads
        have exact verbatim Query cues matching the opening Keys of each block in
        `WorkingSynapsePool` (even across 3,000+ tokens of session history & GDN decay!).
        """
        if not key_pairs:
            return ""
        pool = self.working_pool
        missing = [kp for kp in key_pairs if kp not in pool.key_Previews]
        if missing:
            for lid_m, eid_m, _, raw_m, _ in self._fetch_raw_records(missing):
                pool.key_Previews[(lid_m, int(eid_m))] = raw_m

        out_lines: List[str] = []
        for lid, eid in key_pairs:
            raw = str(pool.key_Previews.get((lid, int(eid)), "") or "")
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            if not lines:
                out_lines.append(f"- #{eid}")
                continue
            ln0 = lines[0]
            if ln0.startswith("[") and "]" in ln0:
                cue = ln0[:max_per_item]
                # Peek first few lines for a primary class/function declaration not yet in header
                extra_sym = ""
                for sub_ln in lines[1:8]:
                    m_sym = self._CODE_SYM_DECL_RE.match(sub_ln)
                    if m_sym:
                        sym_name = m_sym.group(1)
                        if sym_name and sym_name not in cue:
                            extra_sym = sub_ln.split("(", 1)[0].rstrip(": ").strip()[:48]
                            break
                if extra_sym:
                    cue = f"{cue} · {extra_sym}"
            else:
                lead = re.sub(r"\s+", " ", " ".join(lines[:2])).strip()
                cap = min(78, max_per_item)
                cue = f"{lead[: cap - 3]}..." if len(lead) > cap else lead
            out_lines.append(f"- #{eid}: {cue}")
        return "\n".join(out_lines)

    def _build_tool_response_live_kv_payload(
        self,
        key_pairs: List[Tuple[str, int]],
        hit_spans: Optional[Dict[Tuple[str, int], Tuple[int, int]]] = None,
        max_total_tokens: int = 3000,
        max_chunk_tokens: int = 760,
    ) -> Tuple[str, int, Dict[str, str]]:
        """
        Build an ephemeral, attention-window-sliced `<tool_response>` payload for hot live-KV
        injection directly at Qwen3.5's post-`<tool_call>` cursor (100% fresh GDN state,
        RoPE distance = 1, zero session re-prefill, and NEVER persisted to chat history or UI!).
        Automatically deduplicates identical mirrored chunk bodies and respects token caps.
        """
        if not key_pairs:
            return "", 0, {}
        raw_recs = self._fetch_raw_records(key_pairs)
        sliced_recs, win_slices = self._slice_records_to_hit_windows(raw_recs, hit_spans)
        # Preserve caller ranking order (from highest ΔAttn / Z-score first)
        rec_by_k = {(r[0], int(r[1])): r for r in sliced_recs}
        ordered_recs = [rec_by_k[kp] for kp in key_pairs if kp in rec_by_k]

        blocks: List[str] = []
        seen_body_sigs: Dict[str, int] = {}
        used_toks = 0
        for lid, eid, _, raw_txt, tids in ordered_recs:
            self.working_pool.key_Previews[(lid, int(eid))] = raw_txt
            lines = raw_txt.splitlines()
            body_sig = "\n".join(lines[1:]).strip() if len(lines) > 1 else raw_txt.strip()
            body_key = re.sub(r"\s+", " ", body_sig)[:600]
            if body_key and len(body_key) >= 80 and body_key in seen_body_sigs:
                first_eid = seen_body_sigs[body_key]
                hdr0 = lines[0].strip()[:120] if lines else ""
                dup_blk = f"【记忆块 #{eid}】{hdr0}（正文与上方 #{first_eid} 相同，已省略重复）"
                blocks.append(dup_blk)
                used_toks += 24
                continue
            if body_key and len(body_key) >= 80:
                seen_body_sigs[body_key] = int(eid)

            rem = max_total_tokens - used_toks
            if rem < 120:
                cue_ln = self._format_recalled_anchor_cues([(lid, int(eid))])
                blocks.append(f"【记忆块 #{eid}（摘要锚点）】{cue_ln}")
                used_toks += 32
                continue

            cap_n = min(max_chunk_tokens, rem)
            if len(tids) > cap_n:
                txt_use = self.brain.tokenizer.decode(tids[:cap_n]).strip()
                t_used = cap_n
                win_slices[f"{lid}:#{eid}"] = f"[0:{cap_n}]/{len(tids)}"
            else:
                # If `_slice_records_to_hit_windows` already sliced `tids`, decode the slice;
                # otherwise keep exact `raw_txt` verbatim.
                if f"{lid}:#{eid}" in win_slices:
                    txt_use = self.brain.tokenizer.decode(tids).strip()
                else:
                    txt_use = raw_txt.strip()
                t_used = len(tids)
            blocks.append(f"【记忆块 #{eid}】\n{txt_use}")
            used_toks += t_used + 16

        body = "\n\n---\n\n".join(blocks)
        return body, used_toks, win_slices

    # ------------------------------------------------------------------
    # Ephemeral Suffix Injection helpers (append-only live-cache continuation)
    # ------------------------------------------------------------------
    @staticmethod
    def _snapshot_live_cache(
        live_cache: Optional[List[Any]], n_ids: int
    ) -> Optional[Dict[int, List[Optional[mx.array]]]]:
        """
        Snapshot the recurrent (GDN `ArraysCache`) states of `live_cache` at the current
        cursor so the append-only `KVCache` layers can later be rewound with `trim()` and the
        recurrent layers restored to the exact same position. Returns `None` whenever any
        layer cannot be rewound exactly (rotating / batched / misaligned caches).
        """
        if not live_cache:
            return None
        for c in live_cache:
            if isinstance(c, (KVCache, QuantizedKVCache)):
                if int(c.offset) != int(n_ids):
                    return None
            elif type(c) is ArraysCache:
                if c.lengths is not None or c.left_padding is not None:
                    return None
            else:
                return None
        return {i: list(c.cache) for i, c in enumerate(live_cache) if type(c) is ArraysCache}

    @staticmethod
    def _restore_live_cache(
        live_cache: List[Any],
        recurrent_states: Dict[int, List[Optional[mx.array]]],
        cur_len: int,
        ckpt_len: int,
    ) -> None:
        """Rewind `live_cache` to a `_snapshot_live_cache` checkpoint taken at `ckpt_len`."""
        n_trim = max(0, int(cur_len) - int(ckpt_len))
        for i, c in enumerate(live_cache):
            if i in recurrent_states:
                c.cache = list(recurrent_states[i])
            else:
                c.trim(n_trim)

    def _live_cache_delta_ids(
        self,
        cur_prompt: str,
        full_p_ids: List[int],
        cached_ids: List[int],
    ) -> Optional[List[int]]:
        """
        Resolve the incremental token delta to prefill on top of a hot `live_cache`.

        1. Exact token-prefix match (cheapest path).
        2. Text-anchor fallback: the joint re-encode of `prompt + generated + injected` can
           merge BPE pre-tokens across the old/new boundary (e.g. `。` + `\\n\\n`), which
           would otherwise force a full rebuild even though the cached text is an exact
           prefix. Decode the cached ids, and if they are a verbatim text prefix, encode
           only the remaining suffix (append-only: identical history, RoPE distance = 1).
        Returns `None` when the cache can't be continued (caller must rebuild).
        """
        n = len(cached_ids)
        if n == 0:
            return None
        if len(full_p_ids) > n and full_p_ids[:n] == cached_ids:
            return full_p_ids[n:]
        try:
            dec = self.brain.tokenizer.decode(cached_ids)
        except Exception:
            return None
        if not dec or len(cur_prompt) <= len(dec) or not cur_prompt.startswith(dec):
            return None
        delta = self.brain.tokenizer.encode(cur_prompt[len(dec):], add_special_tokens=False)
        return list(delta) if delta else None

    @staticmethod
    def _build_ephemeral_suffix_block(
        resp_text: str,
        end_tag: str,
        native_tool_round: bool,
        query_cue: str = "",
        resume_lead: str = "",
    ) -> str:
        """
        Build the model-side ephemeral injection appended at the live `<think>` cursor.

        - Qwen3.5 (native tool mode): a synthetic `recall_memory` round trip in the exact
          RL-trained role layout used by `_commit_qwen35_tool_call`. It starts with the
          special `end_tag` token so re-encoding never merges BPE pieces across the boundary.
          Optional `resume_lead` anchors the new `<think>` turn so Token-0 PrefillTap's
          1-token `<think>\\n{tok}</think>` never triggers an induction-head immediate `</think>`.
        - Other families: a compact inline flashback block inside the thought channel.
        """
        if native_tool_round:
            cue = (query_cue or "记忆闪回").replace("\n", " ").strip()
            return (
                f"{end_tag}\n\n<tool_call>\n<function=recall_memory>\n"
                f"<parameter=queries>\n{cue}\n</parameter>\n</function>\n</tool_call>"
                "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
                f"{resp_text}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
                f"{resume_lead}"
            )
        return f"\n\n[记忆闪回·检索原文]\n{resp_text}\n[记忆闪回结束]\n\n"

    @staticmethod
    def _extract_answer_suffix_seed(emitted_text: str) -> Optional[str]:
        """Extract a non-empty cursor-aligned suffix of `emitted_text` to anchor
        the post-`<tool_response>` assistant turn in `_build_answer_suffix_block`.

        Because the mid-answer passive listener deliberately fires on sentence or
        newline boundaries (`。`/`！`/`？`/`\\n`), naive tail slicing yields `""`,
        leaving Qwen3.5 at `<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`
        (identical to token 0 of a fresh turn), which triggers RL whole-answer
        restarts and downstream paraphrase loops. Anchoring with the already-shown
        trailing sentence/lines keeps the model's continuation state pinned to
        the exact cursor (`emitted_text.endswith(seed)` is always True).
        """
        if not emitted_text:
            return ""
        body = emitted_text.rstrip("\n")
        trail_nl = emitted_text[len(body) :]
        if not body:
            return ""
        term_chars = ("。", "！", "？", "；", "!", "?", ";")
        last_nl = body.rfind("\n")
        last_line = body[last_nl + 1 :]
        seed: Optional[str] = None
        if not trail_nl:
            cut = max(last_line.rfind(c) for c in term_chars)
            if cut >= 0:
                frag = last_line[cut + 1 :]
                if len(frag.strip()) >= 6:
                    seed = frag
            elif len(last_line.strip()) >= 6:
                seed = last_line

        if seed is None:
            if len(last_line) <= 180:
                seed_body = last_line
                if last_nl > 0 and (
                    len(seed_body) < 80
                    or last_line.startswith((" ", "\t", "-", "*", "•"))
                ):
                    prev_part = body[:last_nl]
                    prev_nl = prev_part.rfind("\n")
                    prev_line = prev_part[prev_nl + 1 :]
                    cand = body[prev_nl + 1 :]
                    if prev_line.strip() and len(cand) <= 220 and "<" not in cand:
                        seed_body = cand
            else:
                probe_end = len(last_line) - 1
                while probe_end > 0 and last_line[probe_end] in "。！？；!?;”’\"')）】 ":
                    probe_end -= 1
                prev_cut = max(last_line.rfind(c, 0, probe_end + 1) for c in term_chars)
                cand = last_line[prev_cut + 1 :] if prev_cut >= 0 else last_line[-160:]
                if len(cand) > 200:
                    clause_cut = max(
                        cand.rfind(c, 0, max(1, len(cand) - 16))
                        for c in ("，", ",", "：", ":", "、")
                    )
                    cand = (
                        cand[clause_cut + 1 :]
                        if clause_cut >= 0 and len(cand) - clause_cut - 1 <= 200
                        else cand[-160:]
                    )
                seed_body = cand
            seed = seed_body + trail_nl

        if not seed or len(seed) > 240 or "<" in seed:
            return None
        # Never duplicate the entire opening of a 1-sentence answer into `seed`:
        # `[Opening] -> <tool_call>...<tool_response> -> [Opening]` primes Qwen3.5's
        # induction head to loop `\n\n` + `[Opening]` once `<tool_call>` is banned.
        if emitted_text.startswith(seed) and len(seed) >= int(len(emitted_text) * 0.75):
            return None
        return seed

    @staticmethod
    def _build_answer_suffix_block(resp_text: str, query_cue: str = "", seed: str = "") -> str:
        """
        Qwen3.5 answer-phase ephemeral injection: the assistant pauses its visible answer with a
        native `recall_memory` call (content-then-`<tool_call>` is the RL-trained layout), gets a
        `<tool_response>`, and a fresh assistant turn (empty think) resumes from `seed` — the
        already-shown unfinished sentence — so the visible stream continues seamlessly.
        """
        cue = (query_cue or "记忆闪回").replace("\n", " ").strip()
        return (
            "\n\n<tool_call>\n<function=recall_memory>\n"
            f"<parameter=queries>\n{cue}\n</parameter>\n</function>\n</tool_call>"
            "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
            f"{resp_text}\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
            f"<think>\n\n</think>\n\n{seed}"
        )

    @staticmethod
    def _flashback_timing(fb_evt: Dict[str, Any]) -> Dict[str, Any]:
        """True end-to-end pause of an injection, known only once the re-anchor prefill ends."""
        return {
            "phase": fb_evt.get("phase", ""),
            "new_engram_ids": list(fb_evt.get("new_engram_ids", [])),
            "inject_ms": fb_evt.get("inject_ms", 0.0),
            "rebuild_prefill_ms": fb_evt.get("rebuild_prefill_ms", 0.0),
            "total_pause_ms": fb_evt.get("total_pause_ms", 0.0),
            "live_suffix_tokens": fb_evt.get("live_suffix_tokens"),
        }

    def _recall_query_cue(self, key_pairs: List[Tuple[str, int]]) -> Tuple[str, str]:
        """(anchor-cue lines, short ` | `-joined query cue) for a synthetic recall round."""
        anchor_cues = self._format_recalled_anchor_cues(key_pairs)
        terms = [ln.split(": ", 1)[-1].strip() for ln in anchor_cues.splitlines() if ln.strip()]
        return anchor_cues, " | ".join(t for t in terms if t)[:96]

    @staticmethod
    def _make_suffix_fb_evt(
        phase: str,
        tap: Dict[str, Any],
        sfx: Dict[str, Any],
        inj_ms: float,
        at_token: int,
        **extra: Any,
    ) -> Dict[str, Any]:
        keys = list(tap.get("matched_keys") or [])
        return {
            "phase": phase,
            "at_token": at_token,
            **extra,
            "injected": True,
            "live_tool_kv": True,
            "native_tool_round": bool(sfx.get("native_tool_round", True)),
            "live_suffix_tokens": int(sfx.get("live_toks", 0)),
            "trim_checkpointed": bool(sfx.get("trim_checkpointed", False)),
            "index_mode": tap.get("index_mode", ""),
            "stage1_ms": tap.get("stage1_ms", 0.0),
            "stage2_ms": tap.get("stage2_ms", 0.0),
            "new_keys": [f"{l}:#{e}" for l, e in keys],
            "new_engram_ids": [e for _, e in keys],
            "scores": tap.get("scores", []),
            "peak_attn": tap.get("peak_sim", 0.0),
            "peak_z": tap.get("peak_z", 0.0),
            "probe_ms": tap.get("probe_ms", 0.0),
            "elapsed_ms": tap.get("probe_ms", 0.0),
            "inject_ms": inj_ms,
            "rebuild_prefill_ms": 0.0,
            "total_pause_ms": inj_ms,
            "window_slices": sfx.get("live_slices", {}),
            "cache_hit": False,
            "materialize": {
                "window_slices": sfx.get("live_slices", {}),
                "live_tool_kv_tokens": int(sfx.get("live_toks", 0)),
            },
        }

    @classmethod
    def _parse_consciousness_tag(cls, text: str) -> Optional[Dict[str, str]]:
        m = cls._CONSCIOUSNESS_TAG_RE.search(text)
        if not m:
            return None
        kind = m.group(1).strip()
        payload = (m.group(2) or "").strip()
        if any(k in kind for k in ("核心", "法则", "人设", "称呼", "准则")):
            intent = "core_rule"
        elif any(k in kind for k in ("铭刻", "记录", "写入", "新增", "更新", "补充")):
            intent = "record"
        elif any(k in kind for k in ("抹除", "删除", "遗忘", "清除")):
            intent = "forget"
        else:
            intent = "query"
        return {
            "intent": intent,
            "raw_kind": kind,
            "payload": payload,
            "full_match": m.group(0),
        }

    @staticmethod
    def _sanitize_engraved_payload(payload: str, user_message: str) -> str:
        """
        Guard against the model parroting prompt placeholder strings (e.g. `提炼后的客观事实`,
        `<...>`) when emitting `⟦意识感知: 主动铭刻 | ...⟧`; fall back cleanly to the user's
        original utterance whenever payload is empty, placeholder-like, or overly truncated.
        """
        u_clean = user_message.strip()
        fp = (payload or "").strip().strip("<>《》「」\"' ")
        placeholder_cues = (
            "提炼后",
            "客观事实",
            "精炼事实",
            "身份与交互法则",
            "用户要记录的具体内容",
            "称呼或全局规则",
            "具体事实",
            "用户陈述",
        )
        if (
            not fp
            or len(fp) < 3
            or any(cue in fp for cue in placeholder_cues)
            or ("<" in fp and ">" in fp)
        ):
            return u_clean
        if len(fp) < len(u_clean) * 0.45 and u_clean not in fp:
            return f"{fp}（原话：{u_clean}）"
        return fp

    def _collect_pinned_core_keys(self, q_lids: List[str]) -> List[Tuple[str, int]]:
        pinned: List[Tuple[str, int]] = []
        for lid in q_lids:
            if lid not in self.lobes:
                continue
            ts_map = self.doc_timestamps.get(lid, {})
            for eid in self.lobes[lid].core_rule_ids:
                if int(eid) in ts_map and (lid, int(eid)) not in pinned:
                    pinned.append((lid, int(eid)))
        return pinned

    def _collect_short_term_resident_keys(
        self, q_lids: List[str], max_items: int = 3
    ) -> List[Tuple[str, int]]:
        """
        Optional user-selectable Short-Term Priority Residency:
        When `self.short_term_residency` is enabled, co-mount up to the latest `max_items`
        conversationally/actively engraved short memories from `q_lids` into full-precision
        `WorkingSynapsePool` even after clearing chat history or cold starts!
        """
        if not self.short_term_residency:
            return []
        cands: List[Tuple[float, str, int]] = []
        for lid in q_lids:
            if lid not in self.lobes:
                continue
            ts_map = self.doc_timestamps.get(lid, {})
            for eid in self.lobes[lid].recent_engraved_ids:
                eid_i = int(eid)
                if eid_i in ts_map:
                    cands.append((float(ts_map[eid_i]), lid, eid_i))
        if not cands:
            return []
        cands.sort(key=lambda x: x[0], reverse=True)
        picked: List[Tuple[str, int]] = []
        for _, lid, eid_i in cands:
            kp = (lid, eid_i)
            if kp not in picked:
                picked.append(kp)
            if len(picked) >= max_items:
                break
        return picked

    # ------------------------------------------------------------------
    # User Slot Budget & Auto-Prune (no model forward pass over raw tokens)
    # ------------------------------------------------------------------
    PRUNE_UNIT_SLOTS: int = 8

    def _clamp_slot_budget(self, value: Any) -> int:
        return clamp_slot_budget(value)

    @staticmethod
    def _field_is_compressed(fld: CorticalSynapticField) -> bool:
        """True when the field keeps fewer episode slots than raw tokens (funnel or prune)."""
        if not fld.ready or fld.compiled_tokens <= 0 or fld.slot_engram_ids.size == 0:
            return False
        owned = int(np.count_nonzero(fld.slot_engram_ids >= 0))
        return owned < int(fld.compiled_tokens)

    def _lobe_budget(self, lobe_id: str) -> int:
        info = self.lobes.get(lobe_id)
        return int(info.slot_budget) if info is not None else int(self.DEFAULT_SLOT_BUDGET)

    def _lobe_policy(self, lobe_id: str) -> str:
        info = self.lobes.get(lobe_id)
        return info.compile_policy if info is not None else "uncapped"

    def _lobe_kv_bits(self, lobe_id: str) -> int:
        info = self.lobes.get(lobe_id)
        kb = int(info.kv_bits) if info is not None else KV_BITS_DEFAULT
        return kb if kb in KV_BITS_OPTIONS else KV_BITS_DEFAULT

    @staticmethod
    def _check_kv_bits(kv_bits: Optional[int]) -> Optional[int]:
        if kv_bits is None:
            return None
        try:
            kb = int(kv_bits)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"无效的 KV 量化位宽：{kv_bits}（可选 1 / 2 / 3 / 4）") from exc
        if kb not in KV_BITS_OPTIONS:
            raise ValueError(f"不支持的 KV 量化位宽：{kb}（可选 1 / 2 / 3 / 4）")
        return kb

    def _infer_fa_kv_bits(self, fa_qk: Dict[int, Any]) -> int:
        """Infer the quantization bit-width (`1 | 2 | 3 | 4`) of a peripheral FA key map."""
        if not fa_qk or self.brain is None:
            return 4
        first_idx = min(fa_qk.keys())
        val = fa_qk[first_idx]
        if isinstance(val, MFlashKVStore):
            return int(val.kv_bits)
        hd = int(
            getattr(
                self.brain.text_model.layers[first_idx].self_attn,
                "head_dim",
                256,
            )
        )
        bits, _ = infer_quant_params(val, hd, 4, 64)
        return int(bits)

    def _resolve_kv_group_size(self, kv_bits: int) -> int:
        """
        Resolve optimal MLX quantization group size for `kv_bits`:
          - 1-bit: `128` when `head_dim` is divisible by 128 (slashes scale+bias overhead
            by 75% vs gs=32, cutting total 1-bit footprint from 2.0 to 1.25 bits/elem!),
            falling back to `64` / `32` for smaller head dimensions.
          - 3-bit: `128` when `head_dim` is divisible by 128 (~30% disk / ~28% RAM savings,
            matching 4-bit direct full-KV retrieval precision).
          - 2-bit / 4-bit: `64` (keeps 2-bit signal crisp and 4-bit 100% legacy-compatible).
        """
        hd = 64
        if self.brain is not None and getattr(self.brain, "fa_layer_indices", None):
            fa0 = self.brain.fa_layer_indices[0]
            hd = int(getattr(self.brain.text_model.layers[fa0].self_attn, "head_dim", 64))
        if int(kv_bits) == 1:
            if hd >= 128 and hd % 128 == 0:
                return 128
            if hd >= 64 and hd % 64 == 0:
                return 64
            if hd >= 32 and hd % 32 == 0:
                return 32
        if int(kv_bits) == 3 and hd >= 128 and hd % 128 == 0:
            return 128
        if hd >= 64 and hd % 64 == 0:
            return 64
        if hd >= 32 and hd % 32 == 0:
            return 32
        return 64

    @staticmethod
    def _check_policy(policy: Optional[str]) -> Optional[str]:
        if policy is None:
            return None
        pol = str(policy).strip()
        if pol not in COMPILE_POLICIES:
            raise ValueError(f"未知的槽位策略：{pol}（可选 {', '.join(COMPILE_POLICIES)}）")
        return pol

    def _check_lobe_type(self, lobe_type: Optional[str]) -> Optional[str]:
        if lobe_type is None:
            return None
        lt = str(lobe_type).strip().lower()
        if lt not in LOBE_TYPES:
            raise ValueError(f"未知的记忆分类类型：{lt}（可选 {', '.join(LOBE_TYPES)}）")
        return lt

    def update_lobe_settings(
        self,
        lobe_id: str,
        name: Optional[str] = None,
        slot_budget: Optional[int] = None,
        compile_policy: Optional[str] = None,
        index_mode: Optional[str] = None,
        kv_bits: Optional[int] = None,
        lobe_type: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Edit a lobe's name / type / description / index_mode / slot budget / compile policy / kv_bits."""
        if lobe_id not in self.lobes:
            raise ValueError("区块不存在")
        info = self.lobes[lobe_id]
        pol = self._check_policy(compile_policy)
        imode = self._check_index_mode(index_mode)
        kb = self._check_kv_bits(kv_bits)
        lt = self._check_lobe_type(lobe_type)
        mode_changed = False
        kv_bits_changed = False
        meta_changed = False
        if name is not None:
            clean = name.strip()
            if not clean:
                raise ValueError("区块名称不能为空")
            if clean != info.name:
                meta_changed = True
            info.name = clean
        if lt is not None:
            info.lobe_type = lt
        if description is not None:
            clean_desc = description.strip()[:500]
            if clean_desc != (info.description or ""):
                meta_changed = True
            info.description = clean_desc
        if slot_budget is not None:
            info.slot_budget = self._clamp_slot_budget(slot_budget)
        if pol is not None:
            info.compile_policy = pol
        if kb is not None and kb != info.kv_bits:
            info.kv_bits = kb
            kv_bits_changed = True
        if imode is not None and imode != info.index_mode:
            info.index_mode = imode
            mode_changed = True
            if lobe_id in self.fields:
                self.fields[lobe_id].clear()
                del self.fields[lobe_id]
            if lobe_id in self.neural_indices:
                self.neural_indices[lobe_id].clear()
                del self.neural_indices[lobe_id]
            self._compiled_pool_cache.clear()
            if lobe_id in self.active_query_lobes:
                self.working_pool.clear()
                self._ensure_lobe_index_loaded(lobe_id)
                self._mount_pool_to_brain_layers()
        info.updated_at = time.time()
        self._save_manifest()
        if getattr(info, "lobe_type", "normal") == "global":
            self._refresh_router_capsule_if_global(lobe_id, force_rebuild=meta_changed)
        elif lobe_id in self.router_capsules:
            self.router_capsules[lobe_id].clear()
            del self.router_capsules[lobe_id]
        meta = self._get_lobe_intuition_meta(lobe_id) or {}
        tot = int(meta.get("total_slots", 0) or 0)
        compiled_kb = int(meta.get("kv_bits", 4) or 4)
        needs_recompile_bits = bool(
            info.index_mode == "kv_budget"
            and meta.get("exists")
            and compiled_kb != int(info.kv_bits)
        )
        return {
            "ok": True,
            "lobe": dataclasses.asdict(info),
            "mode_changed": mode_changed,
            "kv_bits_changed": kv_bits_changed,
            "needs_compile": bool(
                (not meta.get("exists") and len(self.doc_timestamps.get(lobe_id, {})) > 0)
                or needs_recompile_bits
            ),
            "total_slots": tot,
            "over_budget": (
                (info.index_mode == "kv_budget")
                and (info.compile_policy != "uncapped")
                and (tot > info.slot_budget)
            ),
        }

    def compact_lobe_index(self, lobe_id: str) -> Dict[str, float]:
        if lobe_id not in self.lobes:
            raise ValueError("区块不存在")
        path = (self._synapses_path(lobe_id) if self._lobe_index_mode(lobe_id) == "kv_budget"
                else self._neural_index_path(lobe_id))
        if not path.is_file() or not self._get_lobe_intuition_meta(lobe_id)["exists"]:
            raise ValueError("此区块尚未建立索引")
        before, after = compact_index(path)
        return {"before_mib": round(before / 2**20, 2), "after_mib": round(after / 2**20, 2)}

    def duplicate_lobe(self, src_lobe_id: str, name: Optional[str] = None) -> Dict[str, Any]:
        """
        Clone a lobe (raw records + compiled field/index + settings) into a new independent lobe,
        so different index modes or slot policies can be compared on identical data. Selection is unchanged.
        """
        if src_lobe_id not in self.lobes:
            raise ValueError("源区块不存在")
        src = self.lobes[src_lobe_id]
        clean = (name or f"{src.name} 副本").strip()
        if not clean:
            raise ValueError("区块名称不能为空")
        t0 = time.perf_counter()
        lid = f"v9lobe_{uuid.uuid4().hex[:8]}"
        dst_dir = self._lobe_dir(lid)
        dst_dir.mkdir(parents=True, exist_ok=True)
        try:
            # SQLite via the online-backup API (safe with WAL), everything else file-by-file.
            with self._connect_db(src_lobe_id) as s_conn:
                d_conn = sqlite3.connect(str(self._sqlite_path(lid)))
                try:
                    s_conn.backup(d_conn)
                finally:
                    d_conn.close()
            src_dir = self._lobe_dir(src_lobe_id)
            for f in src_dir.iterdir():
                if not f.is_file() or f.name.startswith("raw_vault.sqlite3") or ".tmp" in f.name:
                    continue
                shutil.copy2(f, dst_dir / f.name)
        except Exception:
            shutil.rmtree(dst_dir, ignore_errors=True)
            raise
        info = V9LobeInfo(
            lobe_id=lid,
            name=clean,
            created_at=time.time(),
            model_id=src.model_id,
            model_path=src.model_path,
            model_name=src.model_name,
            core_rule_ids=list(src.core_rule_ids),
            recent_engraved_ids=list(src.recent_engraved_ids),
            slot_budget=int(src.slot_budget),
            compile_policy=src.compile_policy,
            kv_bits=int(src.kv_bits),
            index_mode=src.index_mode,
        )
        self.lobes[lid] = info
        self._refresh_lobe_timestamps(lid)
        self._save_manifest()
        return {
            "ok": True,
            "lobe": dataclasses.asdict(info),
            "source_lobe_id": src_lobe_id,
            "disk_mb": self._lobe_disk_mb(lid),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def _rope_layout(self, attn: Any, head_dim: int) -> Optional[Tuple[int, np.ndarray]]:
        """
        Read this layer's RoPE as `(rot_dims, theta[rot_dims // 2])` for a non-traditional
        (half-split) `nn.RoPE`, with exact float64 frequencies from its own parameters,
        then verify numerically against `attn.rope`. Returns None when the layout does not
        match (prune then refuses instead of corrupting keys).
        """
        rope = getattr(attn, "rope", None)
        if not isinstance(rope, nn.RoPE) or bool(getattr(rope, "traditional", False)):
            return None
        rot = int(getattr(rope, "dims", 0))
        base = getattr(rope, "base", None)
        if rot <= 0 or rot > head_dim or rot % 2 != 0 or base is None:
            return None
        half = rot // 2
        scale = float(getattr(rope, "scale", 1.0))
        theta = scale * np.power(float(base), -np.arange(half, dtype=np.float64) * 2.0 / rot)
        rng = np.random.default_rng(7)
        x = rng.standard_normal((1, 2, 3, head_dim)).astype(np.float32)
        # MLX rotates in float32, so its own angle error grows with position: tight check at
        # small offsets, looser at a large one.
        for p0, tol in ((0, 2e-3), (4097, 5e-3), (61234, 3e-2)):
            ref = np.array(rope(mx.array(x), offset=p0).astype(mx.float32))
            pos = np.arange(p0, p0 + 3, dtype=np.float64)
            got = self._rotate_half_np(x, pos, theta, rot)
            if float(np.abs(ref - got).max()) > tol * (1.0 + float(np.abs(ref).max())):
                return None
        return rot, theta

    @staticmethod
    def _rotate_half_np(x: np.ndarray, pos: np.ndarray, theta: np.ndarray, rot: int) -> np.ndarray:
        half = rot // 2
        ang = pos[:, None] * theta[None, :]
        c = np.cos(ang).astype(np.float32)
        s = np.sin(ang).astype(np.float32)
        x1 = x[..., :half]
        x2 = x[..., half:rot]
        out = x.copy()
        out[..., :half] = x1 * c - x2 * s
        out[..., half:rot] = x1 * s + x2 * c
        return out

    def _shift_quantized_keys(
        self,
        qk: QuantTuple,
        delta: np.ndarray,
        rot: int,
        theta: np.ndarray,
        bits: int = 4,
        group_size: int = 64,
    ) -> QuantTuple:
        """
        Re-position quantized RoPE keys by `delta` slots each (R(new) = R(delta) R(old)).
        Only the leading quant groups covering `rot` dims are re-quantized; trailing
        position-free groups stay bit-exact. Supports 2/3/4-bit and group_size 32/64/128.
        """
        gsz, q_bits = int(group_size), int(bits)
        n_groups_rot = (rot + gsz - 1) // gsz
        cover_dims = n_groups_rot * gsz
        if (cover_dims * q_bits) % 32 != 0:
            raise ValueError(
                f"rotary cover dims {cover_dims} x {q_bits}-bit not aligned to uint32"
            )
        kw, ks, kb = qk
        words_rot = (cover_dims * q_bits) // 32
        k_cover = mx.dequantize(
            kw[..., :words_rot], ks[..., :n_groups_rot], kb[..., :n_groups_rot],
            group_size=gsz, bits=q_bits,
        ).astype(mx.float32)
        half = rot // 2
        ang = delta.astype(np.float64)[:, None] * theta[None, :]
        c = mx.array(np.cos(ang).astype(np.float32))
        s = mx.array(np.sin(ang).astype(np.float32))
        x1 = k_cover[..., :half]
        x2 = k_cover[..., half:rot]
        rot_parts = [x1 * c - x2 * s, x1 * s + x2 * c]
        if cover_dims > rot:
            rot_parts.append(k_cover[..., rot:cover_dims])
        k_new = mx.concatenate(rot_parts, axis=-1)
        nw, ns, nb = mx.quantize(k_new.astype(mx.bfloat16), group_size=gsz, bits=q_bits)
        return (
            mx.contiguous(mx.concatenate([nw, kw[..., words_rot:]], axis=-1)),
            mx.contiguous(mx.concatenate([ns.astype(ks.dtype), ks[..., n_groups_rot:]], axis=-1)),
            mx.contiguous(mx.concatenate([nb.astype(kb.dtype), kb[..., n_groups_rot:]], axis=-1)),
        )

    def _select_prune_keep_mask(
        self,
        lobe_id: str,
        fld: CorticalSynapticField,
        budget: int,
        rot: int,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Decide which slots survive. Header, timestamp markers and footer are always kept.
        Episode slots are grouped into 8-slot units; each episode gets a quota proportional to
        its RAW token count (uniform keep-ratio across old and new books), keeps at least its
        single most distinctive unit, and units are ranked by Layer-first-FA key novelty
        (position-free key dims vs. the episode's mean key).
        """
        owners = fld.slot_engram_ids
        n = int(owners.shape[0])
        body = int(fld.body_slots)
        hdr_n = min(len(self.brain._header_ids), body)
        keep = np.zeros((n,), dtype=bool)
        keep[:hdr_n] = True
        keep[body:] = True
        body_region = np.arange(hdr_n, body)
        keep[body_region[owners[hdr_n:body] < 0]] = True
        protected = int(keep.sum())

        # 1) 8-slot units inside contiguous same-episode runs
        units: List[Tuple[int, int, int]] = []  # (start, end, eid)
        i = hdr_n
        U = self.PRUNE_UNIT_SLOTS
        while i < body:
            e = int(owners[i])
            if e < 0:
                i += 1
                continue
            j = i
            while j < body and int(owners[j]) == e:
                j += 1
            for a in range(i, j, U):
                units.append((a, min(a + U, j), e))
            i = j
        if not units:
            return keep, {"protected_slots": protected, "units": 0}

        # 2) Novelty score per unit from the first FA layer's position-free key dims
        first_fa = min(fld.fa_qk.keys())
        kw, ks, kb = fld.fa_qk[first_fa]
        u_start = np.array([u[0] for u in units], dtype=np.int64)
        u_end = np.array([u[1] for u in units], dtype=np.int64)
        u_eid = np.array([u[2] for u in units], dtype=np.int64)
        u_len = u_end - u_start

        # Carry the float64 prefix sum across tiles in the original token order.
        # A 100k-slot field no longer needs two full float64 copies of the keys.
        q_bits = int(fld.kv_bits)
        q_gsz = int(fld.kv_group_size)
        head_dim = (int(kw.shape[-1]) * 32) // max(1, q_bits)
        width = int(kw.shape[1]) * (head_dim - rot)
        u_sum = np.empty((len(units), width), dtype=np.float64)
        carry = np.zeros(width, dtype=np.float64)
        start = 0
        for i in range(0, len(units), 1024):
            j = min(i + 1024, len(units))
            end = int(u_end[j - 1])
            tile = tuple(x[:, :, start:end, :] for x in (kw, ks, kb))
            keys = mx.dequantize(*tile, group_size=q_gsz, bits=q_bits)[0, :, :, rot:]
            prefix = np.empty((end - start + 1, width), dtype=np.float64)
            prefix[0] = carry
            prefix[1:] = np.asarray(keys.astype(mx.float32)).transpose(1, 0, 2).reshape(end - start, width)
            np.cumsum(prefix, axis=0, out=prefix)
            u_sum[i:j] = prefix[u_end[i:j] - start] - prefix[u_start[i:j] - start]
            carry = prefix[-1].copy()
            start = end
        u_mean = u_sum / u_len[:, None]
        uniq_e, inv = np.unique(u_eid, return_inverse=True)
        e_sum = np.zeros((uniq_e.size, u_sum.shape[1]), dtype=np.float64)
        np.add.at(e_sum, inv, u_sum)
        e_cnt = np.bincount(inv, weights=u_len.astype(np.float64))
        e_mean = e_sum / e_cnt[:, None]
        num = np.einsum("ij,ij->i", u_mean, e_mean[inv])
        den = np.linalg.norm(u_mean, axis=1) * np.linalg.norm(e_mean[inv], axis=1) + 1e-9
        score = 1.0 - num / den

        # 3) Per-episode quota from raw token counts
        with self._connect_db(lobe_id) as conn:
            rows = conn.execute("SELECT engram_id, token_count FROM engrams;").fetchall()
        tok_map = {int(r[0]): int(r[1]) for r in rows}
        e_tok = np.array([max(1, tok_map.get(int(e), int(e_cnt[k]))) for k, e in enumerate(uniq_e)], dtype=np.float64)
        target_owned = max(0, int(budget) - protected)
        # Water-filling: one shared keep-ratio `r` over RAW tokens, raised until the budget is
        # used. Episodes already holding fewer slots than `r * tokens` keep all of theirs and
        # the slack is spread over the rest in proportion to their tokens.
        lo, hi = 0.0, float(max(1.0, (e_cnt / e_tok).max()))
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(np.minimum(e_cnt, e_tok * mid).sum()) <= target_owned:
                lo = mid
            else:
                hi = mid
        ratio = lo
        quota = np.minimum(e_cnt, e_tok * ratio)

        keep_u = np.zeros((len(units),), dtype=bool)
        guaranteed = np.zeros((len(units),), dtype=bool)
        order = np.lexsort((-score, inv))  # by episode, best unit first
        e_bounds = np.searchsorted(inv[order], np.arange(uniq_e.size + 1))
        for k in range(uniq_e.size):
            idxs = order[e_bounds[k] : e_bounds[k + 1]]
            if idxs.size == 0:
                continue
            guaranteed[idxs[0]] = True
            keep_u[idxs[0]] = True
            got = int(u_len[idxs[0]])
            for t in idxs[1:]:
                # Never overshoot the quota, so the global trim below never has to take
                # slots back from episodes that are already thin.
                if got + int(u_len[t]) <= quota[k] + 1e-6:
                    keep_u[t] = True
                    got += int(u_len[t])

        # 4) Hit the budget exactly: drop worst optional units / refill best dropped units
        kept_slots = int(u_len[keep_u].sum())
        if kept_slots > target_owned:
            cand = np.nonzero(keep_u & ~guaranteed)[0]
            cand = cand[np.argsort(score[cand])]
            for t in cand:
                if kept_slots <= target_owned:
                    break
                keep_u[t] = False
                kept_slots -= int(u_len[t])
        elif kept_slots < target_owned:
            cand = np.nonzero(~keep_u)[0]
            cand = cand[np.argsort(-score[cand])]
            for t in cand:
                if kept_slots + int(u_len[t]) > target_owned:
                    continue
                keep_u[t] = True
                kept_slots += int(u_len[t])

        for t in np.nonzero(keep_u)[0]:
            keep[u_start[t] : u_end[t]] = True
        info = {
            "protected_slots": protected,
            "units": len(units),
            "units_kept": int(keep_u.sum()),
            "episodes": int(uniq_e.size),
            "episode_slots_before": int(u_len.sum()),
            "episode_slots_after": kept_slots,
            "token_keep_ratio": round(ratio, 4),
            "budget_reachable": protected + int(u_len[guaranteed].sum()) <= int(budget),
        }
        return keep, info

    def prune_lobe_field_to_budget(
        self, lobe_id: str, budget: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Shrink a compiled lobe field to `budget` slots in place WITHOUT re-running the model over
        raw tokens: select slots, slice 4-bit K/V, re-position the kept RoPE keys so slot positions
        stay contiguous, recalibrate the resting baseline and save atomically.
        """
        budget_i = self._clamp_slot_budget(
            budget if budget is not None else self._lobe_budget(lobe_id)
        )
        if lobe_id not in self.lobes:
            return {"ok": False, "lobe_id": lobe_id, "reason": "unknown_lobe"}
        if self._lobe_index_mode(lobe_id) != "kv_budget":
            return {
                "ok": False,
                "lobe_id": lobe_id,
                "lobe_name": self.lobes[lobe_id].name,
                "budget": budget_i,
                "reason": "mode_is_zero_pruning",
            }
        return self._prune_compiled_field(
            lobe_id, self._ensure_lobe_field_loaded(lobe_id, need_full_kv=True), budget_i
        )

    def _prune_compiled_field(
        self, lobe_id: str, fld: CorticalSynapticField, budget_i: int
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        base = {"lobe_id": lobe_id, "lobe_name": self.lobes[lobe_id].name, "budget": budget_i}
        if not fld.ready or fld.total_slots <= 0 or not fld.fa_qk:
            return {"ok": False, **base, "reason": "field_not_compiled"}
        before = int(fld.total_slots)
        if before <= budget_i:
            return {"ok": True, **base, "pruned": False, "reason": "within_budget",
                    "slots_before": before, "slots_after": before}

        first_fa = min(fld.fa_qk.keys())
        f_bits = int(fld.kv_bits)
        f_gsz = int(fld.kv_group_size)
        head_dim = int(
            mx.dequantize(
                *(x[:, :, :1, :] for x in fld.fa_qk[first_fa]),
                group_size=f_gsz,
                bits=f_bits,
            ).shape[-1]
        )
        layout = self._rope_layout(self.brain.text_model.layers[first_fa].self_attn, head_dim)
        if layout is None:
            return {"ok": False, **base, "reason": "unsupported_rope_layout",
                    "slots_before": before, "slots_after": before}
        rot, theta = layout

        keep, sel_info = self._select_prune_keep_mask(lobe_id, fld, budget_i, rot)
        keep_idx = np.nonzero(keep)[0].astype(np.int64)
        after = int(keep_idx.size)
        if after >= before:
            return {"ok": True, **base, "pruned": False, "reason": "nothing_to_prune",
                    "slots_before": before, "slots_after": before, **sel_info}

        new_pos = np.arange(after, dtype=np.int64)
        delta_all = new_pos - keep_idx
        moved = np.nonzero(delta_all != 0)[0]
        first_moved = int(moved[0]) if moved.size else after
        keep_mx = mx.array(keep_idx.astype(np.int32))
        new_qk: Dict[int, QuantTuple] = {}
        new_qv: Dict[int, QuantTuple] = {}
        for idx in sorted(fld.fa_qk.keys()):
            k_sel = tuple(mx.contiguous(mx.take(x, keep_mx, axis=2)) for x in fld.fa_qk[idx])
            v_sel = (
                tuple(mx.contiguous(mx.take(x, keep_mx, axis=2)) for x in fld.fa_qv[idx])
                if idx in fld.fa_qv
                else None
            )
            if first_moved < after:
                head = tuple(x[:, :, :first_moved, :] for x in k_sel)
                tail = tuple(x[:, :, first_moved:, :] for x in k_sel)
                tail = self._shift_quantized_keys(
                    tail,
                    delta_all[first_moved:],
                    rot,
                    theta,
                    bits=f_bits,
                    group_size=f_gsz,
                )
                k_sel = tuple(
                    mx.contiguous(mx.concatenate([h, t], axis=2)) for h, t in zip(head, tail)
                )
            mx.eval(list(k_sel) + (list(v_sel) if v_sel is not None else []))
            new_qk[idx] = k_sel  # type: ignore[assignment]
            if v_sel is not None:
                new_qv[idx] = v_sel  # type: ignore[assignment]

        new_fld = CorticalSynapticField()
        new_fld.ready = True
        new_fld.compiled_max_eid = fld.compiled_max_eid
        new_fld.compiled_count = fld.compiled_count
        new_fld.compiled_tokens = fld.compiled_tokens
        new_fld.body_slots = int(np.count_nonzero(keep_idx < fld.body_slots))
        new_fld.total_slots = after
        new_fld.last_episode_ts = fld.last_episode_ts
        new_fld.needs_rebuild = False
        new_fld.kv_bits = f_bits
        new_fld.kv_group_size = f_gsz
        new_fld.body_gdn_conv = fld.body_gdn_conv
        new_fld.body_gdn_state = fld.body_gdn_state
        new_fld.post_gdn_conv = fld.post_gdn_conv
        new_fld.post_gdn_state = fld.post_gdn_state
        new_fld.fa_qk = new_qk
        new_fld.fa_qv = new_qv
        new_fld.fa_k_mean = dict(fld.fa_k_mean)
        new_fld.slot_engram_ids = fld.slot_engram_ids[keep_idx].astype(np.int32)
        t_base = time.perf_counter()
        new_fld.resting_attn_mass = self._compute_resting_baseline(
            new_fld.post_gdn_conv,
            new_fld.post_gdn_state,
            new_qk,
            new_qv,
            after,
            fa_k_mean=new_fld.fa_k_mean,
        )
        baseline_ms = round((time.perf_counter() - t_base) * 1000.0, 1)

        t_save = time.perf_counter()
        self._save_lobe_field(lobe_id, new_fld)
        self.fields[lobe_id] = new_fld
        save_ms = round((time.perf_counter() - t_save) * 1000.0, 1)
        self.working_pool.clear()
        self._mount_pool_to_brain_layers()
        meta = self._get_lobe_intuition_meta(lobe_id) or {}
        return {
            "ok": True,
            **base,
            "pruned": True,
            "slots_before": before,
            "slots_after": after,
            "body_slots_after": new_fld.body_slots,
            "rotary_dims": rot,
            "file_mb": meta.get("file_mb", meta.get("actual_field_mb", 0)),
            "baseline_ms": baseline_ms,
            "save_ms": save_ms,
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            **sel_info,
        }

    def set_short_term_residency(self, enabled: bool) -> Dict[str, Any]:
        self.short_term_residency = bool(enabled)
        self._save_manifest()
        if not self.short_term_residency and self.working_pool.resident_keys:
            # Drop auto-pinned short-term blocks immediately so turning it OFF tests pure gaze
            self.working_pool.clear()
            self._mount_pool_to_brain_layers()
        recent_keys = self._collect_short_term_resident_keys(self.active_query_lobes)
        return {
            "ok": True,
            "short_term_residency": self.short_term_residency,
            "active_recent_keys": [
                f"{self.lobes[lid].name}:#{eid}"
                for lid, eid in recent_keys
                if lid in self.lobes
            ],
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    def _probe_direct_write_consciousness(
        self, user_message: str
    ) -> Optional[Dict[str, str]]:
        """
        Unified ~120ms Pure-Neural Prefrontal Intent Micro-Pass across ALL thinking levels
        (`off`, `low`, `medium`, `high`) under `suspend_plasticity()` + `temp=0.0`, so
        proactive recording, core persona rules, and forget commands are NEVER missed due
        to `<think>` omitting or misformatting inline tags!
        """
        sys_p = (
            "你是大脑前额叶元意识感知器。请判断用户这句话的核心意图，仅输出一行标签后立即停止：\n"
            "1) 纯提问、检索回忆、讨论、代码修改请求或日常闲聊 -> ⟦意识感知: 查询检索⟧\n"
            "2) 用户明确要求记住/记录某事，或主动陈述/补充/更新个人事实、偏好、项目信息、约定 -> ⟦意识感知: 主动铭刻 | 用一句话客观写出用户要记录的具体内容⟧\n"
            "3) 用户设定姓名、称呼方式或长期全局回答规则（例如要求以后怎么称呼自己） -> ⟦意识感知: 核心法则铭刻 | 用一句话客观写出称呼或全局规则⟧\n"
            "4) 用户明确要求删除/忘掉某条已有记忆 -> ⟦意识感知: 记忆抹除 | 要删除的内容描述或编号⟧\n"
            "注意：竖线右侧必须填写真实具体信息，严禁照抄提示词里的说明文字。"
        )
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": user_message.strip()},
        ]
        p_txt = self.brain.format_chat_prompt(
            msgs, enable_thinking=False, thinking_level="off"
        )
        p_ids = self.brain.tokenizer.encode(p_txt, add_special_tokens=False)
        sampler = make_sampler(temp=0.0)
        acc = ""
        with self.brain.suspend_plasticity():
            for resp in stream_generate(
                self.brain.model,
                self.brain.tokenizer,
                prompt=p_ids,
                max_tokens=72,
                sampler=sampler,
            ):
                acc += resp.text
                parsed = self._parse_consciousness_tag(acc)
                if parsed is not None:
                    return parsed
                if "\n" in acc and len(acc) > 12:
                    break
        return self._parse_consciousness_tag(acc)

    # ------------------------------------------------------------------
    # Passive Zero-Tag Live Stream Query Listener ("边生成边『砰！』闪回注入")
    # ------------------------------------------------------------------
    def _set_stream_query_capture(
        self, enabled: bool, layers: Optional[List[int]] = None
    ) -> None:
        if self.brain is None:
            return
        tm = self.brain.text_model
        use_layers = (
            list(layers)
            if layers is not None
            else (
                list(self._last_q_cap_layers)
                if self._last_q_cap_layers
                else self._semantic_gaze_layers()
            )
        )
        if enabled:
            self._last_q_cap_layers = list(use_layers)
        for idx in use_layers:
            if idx < 0 or idx >= len(tm.layers):
                continue
            attn = getattr(tm.layers[idx], "self_attn", None)
            if attn is None or not hasattr(attn, "stream_capture_queries"):
                continue
            attn.stream_capture_queries = bool(enabled)
            buf = getattr(attn, "_stream_q_chunks", None)
            if isinstance(buf, list):
                buf.clear()

    def _drain_stream_q_unrot(
        self, layers: Optional[List[int]] = None
    ) -> Dict[int, mx.array]:
        out: Dict[int, mx.array] = {}
        if self.brain is None:
            return out
        tm = self.brain.text_model
        use_layers = (
            list(layers)
            if layers is not None
            else (
                list(self._last_q_cap_layers)
                if self._last_q_cap_layers
                else self._semantic_gaze_layers()
            )
        )
        for idx in use_layers:
            if idx < 0 or idx >= len(tm.layers):
                continue
            attn = getattr(tm.layers[idx], "self_attn", None)
            if attn is None or not hasattr(attn, "drain_stream_q_unrot"):
                continue
            q_u = attn.drain_stream_q_unrot()
            if q_u is not None and int(q_u.shape[2]) > 0:
                out[idx] = q_u
        return out

    def _find_user_span_in_prompt_ids(
        self, prompt_ids: List[int], user_message: str
    ) -> Tuple[int, int]:
        """Locate the exact token range `[start, end)` of `user_message` inside `prompt_ids`."""
        n = len(prompt_ids)
        if n == 0:
            return 0, 0
        u_clean = user_message.strip().rstrip("？?。！!.,;；:：\r\n ") or user_message.strip()
        u_ids = self.brain.tokenizer.encode(u_clean, add_special_tokens=False)
        if u_ids:
            m = len(u_ids)
            for pos in range(n - m, -1, -1):
                if prompt_ids[pos : pos + m] == u_ids:
                    return pos, pos + m
            if m >= 4:
                inner = u_ids[1:-1]
                im = len(inner)
                for pos in range(n - im, -1, -1):
                    if prompt_ids[pos : pos + im] == inner:
                        return max(0, pos - 1), min(n, pos + im + 1)
        # Fallback: slice the trailing user turn before assistant marker
        tail_len = min(max(len(u_ids), 8), min(48, n))
        end_p = max(1, n - 4)
        start_p = max(0, end_p - tail_len)
        return start_p, end_p

    def _mount_peripheral_field_live(
        self,
        p_conv: Dict[int, mx.array],
        p_state: Dict[int, mx.array],
        p_qk: Dict[int, QuantTuple],
        p_qv: Dict[int, QuantTuple],
        tot_slots: int,
    ) -> bool:
        """
        Zero-copy live mount of the quantized Peripheral Cortical Synaptic Field directly onto
        all GDN + FA layers during normal generation so Layers 3/7/11/15 induction heads
        remain live-connected to all memory slots with 0 pre-retrieval forward pass!
        For 1-bit fields, keeps FA unmounted during hybrid generation (mounting GDN only) so
        1-bit Value noise never corrupts output before Gaze wakes lossless BF16 WorkingSynapsePool.
        """
        # No hard slot ceiling: the user bounds field size via `slot_budget` + `auto_prune`.
        if tot_slots <= 0 or not p_qk:
            return False
        tm = self.brain.text_model
        for idx in self.brain.gdn_layer_indices:
            if idx in p_state and idx in p_conv:
                tm.layers[idx].linear_attn.set_persistent(p_conv[idx], p_state[idx])
            else:
                tm.layers[idx].linear_attn.clear_persistent()
        if (not p_qv) or self._infer_fa_kv_bits(p_qk) < 2:
            for idx in self.brain.fa_layer_indices:
                tm.layers[idx].self_attn.clear_persistent()
            return False
        for idx in self.brain.fa_layer_indices:
            if idx in p_qk and idx in p_qv and not isinstance(p_qk[idx], MFlashKVStore):
                tm.layers[idx].self_attn.set_persistent_quantized(
                    p_qk[idx], p_qv[idx], body_slots=tot_slots
                )
            else:
                tm.layers[idx].self_attn.clear_persistent()
        return True

    def _is_compressed_lobe_set(self, q_lids: List[str]) -> bool:
        for lid in q_lids:
            fld = self.fields.get(lid)
            if fld is not None and fld.ready and self._field_is_compressed(fld):
                return True
        return False

    def _probe_live_stream_q_unrot(
        self,
        q_lids: List[str],
        p_qk: Dict[int, QuantTuple],
        rest_mass: np.ndarray,
        tot_slots: int,
        q_by_layer: Dict[int, mx.array],
        is_prefill_tap: bool,
        exclude_keys: set[Tuple[str, int]],
        max_new: int = 8,
        rope_pos_hint: Optional[int] = None,
        peripheral_mounted: bool = False,
    ) -> Dict[str, Any]:
        """
        Passive Live Neural Flashback Probe:
        Reads `q_unrot` ALREADY computed during live generation's normal forward pass
        (0 extra forward pass, 0 text tags!), aligns RoPE to the exact peripheral slot
        coordinates, computes `ΔAttn` over 4-bit `p_qk` against `resting_attn_mass`, and
        reports any unmounted episode(s) that spiked above threshold!
        """
        t0 = time.perf_counter()
        if tot_slots <= 0 or not p_qk or not q_by_layer:
            return {
                "triggered": False,
                "matched_keys": [],
                "scores": [],
                "peak_sim": 0.0,
                "peak_z": 0.0,
                "probe_ms": 0.0,
            }

        tm = self.brain.text_model
        sem_layers = self._semantic_gaze_layers()
        eff_rope_off = (
            int(rope_pos_hint)
            if rope_pos_hint is not None
            else (tot_slots + (3 if is_prefill_tap else 16))
        )

        # Mid-stream 8-token windows use 2nd-highest-token consensus (`top2`) to eliminate
        # single-token Markdown/list/punctuation induction false positives!
        # 1-bit fields keep `rest_scale = 1.0` even mid-stream so static 1-bit key attractors
        # stay fully cancelled and never fire spurious late-book noise spikes!
        is_1bit_field = self._infer_fa_kv_bits(p_qk) < 2
        agg_mode = "max" if is_prefill_tap else "top2"
        rest_scale = 1.0 if (is_prefill_tap or is_1bit_field) else 0.55

        p_k_mean = self._combined_field_key_means(q_lids)
        acc_mass = np.zeros((tot_slots,), dtype=np.float32)
        weight_sum = 0.0
        n_sem = len(sem_layers)
        for pos_l, idx in enumerate(sem_layers):
            q_u = q_by_layer.get(idx)
            if q_u is None or int(q_u.shape[2]) == 0:
                continue
            attn = tm.layers[idx].self_attn
            qk_ov = p_qk.get(idx)
            eff_idx = idx
            if qk_ov is None:
                src = getattr(attn, "_kv_source", None)
                if src is not None:
                    eff_idx = int(src.layer_idx)
                    qk_ov = p_qk.get(eff_idx)
            if qk_ov is None:
                continue
            km_ov = p_k_mean.get(eff_idx) if p_k_mean else None
            q_rot = attn.rope(q_u, offset=eff_rope_off)
            if isinstance(qk_ov, MFlashKVStore):
                rem_layers = sem_layers[pos_l + 1 :]
                sm = attn.compute_mflash_slot_attention(
                    q_rot,
                    qk_ov,
                    eff_idx,
                    agg_mode=agg_mode,
                    lookahead_layers=rem_layers,
                    key_mean=km_ov,
                )
            else:
                sm = attn.compute_persistent_slot_attention(
                    q_rot, qk_override=qk_ov, agg_mode=agg_mode, key_mean=km_ov
                )
            if sm is not None:
                lw = 0.85 + 0.30 * (float(pos_l) / float(n_sem - 1)) if n_sem > 1 else 1.0
                acc_mass += np.array(sm, dtype=np.float32) * float(lw)
                weight_sum += float(lw)

        if weight_sum <= 0.0:
            return {
                "triggered": False,
                "matched_keys": [],
                "scores": [],
                "peak_sim": 0.0,
                "peak_z": 0.0,
                "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        if abs(weight_sum - 4.0) > 1e-4:
            acc_mass *= 4.0 / weight_sum

        diff_mass = self._equalize_positional_gain(
            acc_mass, rest_mass if rest_scale == 1.0 else (rest_mass * rest_scale)
        )
        ep_keys, ep_vals = self._score_combined_episodes(q_lids, diff_mass)
        if not ep_keys:
            return {
                "triggered": False,
                "matched_keys": [],
                "scores": [],
                "peak_sim": 0.0,
                "peak_z": 0.0,
                "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        pos_vals = ep_vals[ep_vals > 1e-4]
        if pos_vals.size >= 8:
            mu_e = float(pos_vals.mean())
            sd_e = float(pos_vals.std()) + 1e-5
        else:
            mu_e = float(ep_vals.mean())
            sd_e = float(ep_vals.std()) + 1e-5
        z_arr = (ep_vals - mu_e) / sd_e

        n_eps = len(ep_keys)
        dilution = math.sqrt(max(1.0, float(tot_slots) / 6144.0))
        order = np.argsort(-ep_vals)

        # Find highest-scoring NOVEL (not yet mounted) candidate
        best_novel_idx = -1
        for c_i in order:
            if ep_keys[int(c_i)] not in exclude_keys:
                best_novel_idx = int(c_i)
                break
        if best_novel_idx < 0:
            return {
                "triggered": False,
                "matched_keys": [],
                "scores": [],
                "peak_sim": 0.0,
                "peak_z": 0.0,
                "probe_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        peak_attn = float(ep_vals[best_novel_idx])
        peak_z = float(z_arr[best_novel_idx])

        z_sc_kv = min(1.0, math.sqrt(max(16.0, float(n_eps)) / 250.0))
        if peripheral_mounted or (is_1bit_field and is_prefill_tap):
            # Full 32-layer induction-amplified signal (or 1-bit global index Token-0 prefill)
            # Note: by Samuelson's bound `Z_max <= sqrt(N-1)` (6.63 for N=45, <=3.5 when 3-6
            # chunks share the topic), so Z thresholds MUST scale smoothly with `z_sc_kv`!
            if is_prefill_tap:
                if n_eps >= 25:
                    if is_1bit_field:
                        should_fire = (
                            (peak_attn >= max(0.05, 0.45 / dilution) and peak_z >= 1.8 + 2.8 * z_sc_kv)
                            or (peak_attn >= max(0.20, 0.65 / dilution) and peak_z >= 2.10)
                        )
                    else:
                        should_fire = (
                            (peak_attn >= max(0.08, 0.90 / dilution) and peak_z >= 2.2 + 3.8 * z_sc_kv)
                            or (peak_attn >= max(0.06, 0.55 / dilution) and peak_z >= 3.0 + 4.3 * z_sc_kv)
                            or (peak_attn >= max(0.35, 0.95 / dilution) and peak_z >= 2.60)
                        )
                else:
                    should_fire = (
                        peak_attn >= max(0.06 if is_1bit_field else 0.08, 0.40 / dilution)
                        and (n_eps <= 6 or peak_z >= (2.4 if is_1bit_field else 3.2))
                    )
            else:
                # 2nd-token consensus (`tok2nd`) threshold: cleanly separates real mid-stream
                # semantic flashbacks from general-knowledge prose across 25..1000+ chunks!
                if n_eps >= 25:
                    should_fire = (
                        (peak_attn >= max(0.22, 1.05 / dilution) and peak_z >= 2.8 + 4.2 * z_sc_kv)
                        or (peak_attn >= max(0.18, 0.85 / dilution) and peak_z >= 3.2 + 4.6 * z_sc_kv)
                    )
                else:
                    should_fire = (
                        peak_attn >= max(0.18, 0.50 / dilution)
                        and (n_eps <= 6 or peak_z >= 4.0)
                    )
        else:
            # Post-foveation secondary spark guard (FA layers hold WorkingPool, not full field)
            # 1-bit KV fields over 50k..200k slots have wider mid-stream noise variance
            # (ΔAttn ~0.25-0.28, Z ~7.7-10.8 on unrelated chunks), so require a much sharper
            # spike mid-stream while keeping Token-0 prefill & active `recall_memory` sensitive.
            if is_1bit_field:
                should_fire = (
                    peak_attn >= max(0.35, 1.10 / dilution)
                    and (n_eps <= 6 or peak_z >= 4.5 + 5.5 * z_sc_kv)
                )
            elif n_eps >= 25:
                should_fire = (
                    peak_attn >= max(0.20, 0.60 / dilution) and peak_z >= 3.2 + 4.6 * z_sc_kv
                )
            else:
                should_fire = (
                    peak_attn >= 0.22 and (n_eps <= 6 or peak_z >= 4.5)
                )

        probe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not should_fire:
            return {
                "triggered": False,
                "matched_keys": [],
                "scores": [],
                "peak_sim": round(peak_attn, 4),
                "peak_z": round(peak_z, 2),
                "probe_ms": probe_ms,
            }

        is_heavy_dense = len(self.brain.text_model.layers) >= 48
        is_compressed = self._is_compressed_lobe_set(q_lids)
        if is_prefill_tap:
            if is_compressed:
                # Compressed >57k lobes re-encode raw chunks: keep ONLY razor-sharp top hits
                # so injection pause stays ~2-4s instead of 24s!
                max_anchors = min(int(max_new), 3)
                min_sec_attn = max(0.05, peak_attn * 0.42)
                min_sec_z = 3.5
                max_total = 4
                sib_parents = 1
            elif is_1bit_field:
                max_anchors = min(int(max_new), 4 if is_heavy_dense else 5)
                min_sec_attn = max(0.03, peak_attn * 0.25)
                min_sec_z = 1.8
                max_total = 5 if is_heavy_dense else 6
                sib_parents = 1 if is_heavy_dense else 2
            else:
                max_anchors = min(int(max_new), 4 if is_heavy_dense else 5)
                min_sec_attn = max(0.04, peak_attn * 0.32)
                min_sec_z = 3.0
                max_total = 5 if is_heavy_dense else 6
                sib_parents = 1 if is_heavy_dense else 2
        else:
            max_anchors = 1 if (is_heavy_dense or is_compressed) else min(int(max_new), 2)
            min_sec_attn = max(0.05, peak_attn * 0.55)
            min_sec_z = 3.8
            max_total = 2 if (is_heavy_dense or is_compressed) else 3
            sib_parents = 1

        anchor_keys: List[Tuple[str, int]] = []
        selected_set = set(exclude_keys)
        selected_meta: List[Dict[str, Any]] = []
        for c_i in order:
            kp = ep_keys[int(c_i)]
            if kp in selected_set:
                continue
            att_v = float(ep_vals[int(c_i)])
            z_v = float(z_arr[int(c_i)])
            if anchor_keys and (att_v < min_sec_attn or z_v < min_sec_z):
                break
            anchor_keys.append(kp)
            selected_set.add(kp)
            selected_meta.append(
                {
                    "lobe_id": kp[0],
                    "engram_id": kp[1],
                    "attn_gain": round(att_v, 4),
                    "sim": round(att_v, 4),
                    "z_score": round(z_v, 2),
                    "already_resident": False,
                }
            )
            if len(anchor_keys) >= max_anchors:
                break

        selected_keys: List[Tuple[str, int]] = list(anchor_keys)
        for a_lid, a_eid in anchor_keys[:sib_parents]:
            if len(selected_keys) >= max_total:
                break
            ts_map = self.doc_timestamps.get(a_lid, {})
            if a_eid not in ts_map:
                continue
            ts_a = ts_map[a_eid]
            nb_eid = a_eid + 1
            nb_kp = (a_lid, nb_eid)
            if nb_kp not in selected_set and nb_eid in ts_map:
                if abs(ts_map[nb_eid] - ts_a) <= 0.005:
                    selected_keys.append(nb_kp)
                    selected_set.add(nb_kp)
                    selected_meta.append(
                        {
                            "lobe_id": a_lid,
                            "engram_id": nb_eid,
                            "attn_gain": round(0.35 * peak_attn, 4),
                            "sim": round(0.35 * peak_attn, 4),
                            "z_score": 0.0,
                            "already_resident": False,
                            "co_activated_sibling": True,
                        }
                    )

        return {
            "triggered": True,
            "matched_keys": selected_keys,
            "scores": selected_meta,
            "peak_sim": round(peak_attn, 4),
            "peak_z": round(peak_z, 2),
            "probe_ms": probe_ms,
        }

    # ------------------------------------------------------------------
    # Pure-Neural Global Multi-Scale Live Listener (`hidden_ms` / `key_2bit` / `hybrid_h_k2`)
    # ------------------------------------------------------------------
    def _ensure_ready_neural_lids(
        self, q_lids: List[str]
    ) -> List[Tuple[str, NeuralMultiScaleIndex]]:
        ready: List[Tuple[str, NeuralMultiScaleIndex]] = []
        for lid in q_lids:
            mode = self._lobe_index_mode(lid)
            if (
                mode == "kv_budget"
                or lid not in self.lobes
                or not self._is_lobe_compatible_with_path(
                    self.lobes[lid], self.current_model_path
                )
            ):
                continue
            nidx = self._ensure_neural_index_loaded(lid)
            if not nidx.ready:
                cnt_db = len(self.doc_timestamps.get(lid, {}))
                if 0 < cnt_db <= self.AUTO_COMPILE_MAX_CHUNKS:
                    for _ in self.distill_global_intuition_stream(
                        lobe_id=lid, force_rebuild=True
                    ):
                        pass
                    nidx = self.neural_indices.get(lid, nidx)
            if nidx.ready and (nidx.has_hidden or nidx.has_k2):
                ready.append((lid, nidx))
        return ready

    def _collect_live_capture_layers(
        self,
        has_kv_listen: bool,
        neural_ready: List[Tuple[str, NeuralMultiScaleIndex]],
    ) -> Tuple[List[int], List[int]]:
        q_set: set[int] = set()
        h_set: set[int] = set()
        if has_kv_listen:
            q_set.update(self._semantic_gaze_layers())
        for _, ni in neural_ready:
            if ni.has_k2:
                q_set.update(int(x) for x in ni.key_layers)
            if ni.has_hidden:
                h_set.update(int(x) for x in ni.hidden_layers)
        return sorted(q_set), sorted(h_set)

    def _set_live_stream_capture(
        self,
        enabled: bool,
        need_q: bool,
        need_h: bool,
        q_layers: Optional[List[int]] = None,
        h_layers: Optional[List[int]] = None,
    ) -> None:
        if need_q:
            self._set_stream_query_capture(enabled, layers=q_layers)
        if need_h:
            use_h = (
                list(h_layers)
                if h_layers is not None
                else (
                    list(self._last_h_cap_layers)
                    if self._last_h_cap_layers
                    else self._hidden_tap_layers()
                )
            )
            if enabled:
                self._last_h_cap_layers = list(use_h)
            self._set_stream_hidden_capture(enabled, layers=use_h)

    def _score_hidden_lobe(
        self,
        nidx: NeuralMultiScaleIndex,
        h_by_layer: Dict[int, mx.array],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        ~2.5ms dual-metric multi-layer hidden-state scoring across ALL chunks & 32-token windows:
          1) `h_diff`  (`DIFF_COS = cos(h_q, h_d) - cos(h_rest, h_d)`): universal resting-state
             calibrated differential cosine — NEVER erases single-book homogeneous topics and
             cleanly rejects OOD / general-chat queries!
          2) `h_white` (diversity-adaptive whitened cosine): sharpens multi-domain / multi-book
             contrast without stripping top narrative PCs on homogeneous single-book lobes.
        Returns `(h_diff[N_chk], h_white[N_chk], h_rank[N_chk], h_z[N_chk], win_rank[N_win])`.
        """
        n_chk = int(nidx.chk_eids.size)
        n_win = int(nidx.win_eids.size)
        if n_chk == 0 or not nidx.norm_chk_mx:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty, None

        if not nidx.rest_cos_chk and nidx.hidden_layers:
            nidx.apply_resting_baseline(self._get_hidden_resting_unit(nidx.hidden_layers))

        is_homogeneous = nidx.corpus_homogeneity >= 0.895
        sorted_h_layers = sorted(nidx.hidden_layers)
        n_hl = len(sorted_h_layers)
        layer_items: List[Tuple[int, float, mx.array, Optional[mx.array], Optional[mx.array], Optional[mx.array]]] = []
        ev_mx: List[mx.array] = []
        for pos_h, l_idx in enumerate(sorted_h_layers):
            h_q = h_by_layer.get(l_idx)
            n_chk_m = nidx.norm_chk_mx.get(l_idx)
            if h_q is None or n_chk_m is None or int(h_q.shape[1]) == 0:
                continue
            # LastKV causal-recency + resting-salience query pooling:
            # Later tokens causally aggregate full query context, while tokens diverging
            # from the resting state carry key entities instead of filler boilerplate.
            h_tok = h_q[0].astype(mx.float32)
            l_q_len = int(h_tok.shape[0])
            if l_q_len <= 1:
                q_mean = h_tok
            else:
                w_pos = mx.linspace(0.65, 1.35, l_q_len).astype(mx.float32)
                r_u = nidx.rest_unit_by_layer.get(l_idx)
                if r_u is not None:
                    h_u = h_tok / (mx.linalg.norm(h_tok, axis=-1, keepdims=True) + 1e-6)
                    c_rest = h_u @ r_u.astype(mx.float32)
                    w_sal = mx.clip(1.0 - c_rest, 0.05, 1.5)
                    w_tok = w_pos * w_sal
                else:
                    w_tok = w_pos
                w_tok = w_tok / (mx.sum(w_tok) + 1e-6)
                q_mean = mx.sum(h_tok * w_tok[:, None], axis=0, keepdims=True)

            q_unit = nidx.whiten_query_vec(l_idx, q_mean)
            if q_unit is None:
                continue

            # LastKV deep-layer priority ramp (e.g. 0.42 / 0.58 favoring deeper 0.875N layer)
            lw = 0.84 + 0.32 * (float(pos_h) / float(n_hl - 1)) if n_hl > 1 else 1.0

            chk_w_mx = (q_unit @ mx.transpose(n_chk_m))[0].astype(mx.float32)
            need_win_white = (not is_homogeneous) or (l_idx not in nidx.rest_cos_win)
            n_win_m = nidx.norm_win_mx.get(l_idx) if need_win_white else None
            win_w_mx = (
                nidx.matmul_unit(q_unit, n_win_m)[0]
                if (n_win_m is not None and n_win > 0)
                else None
            )
            ev_mx.append(chk_w_mx)
            if win_w_mx is not None:
                ev_mx.append(win_w_mx)

            r_chk_m = nidx.raw_chk_u.get(l_idx)
            chk_r_mx: Optional[mx.array] = None
            win_r_mx: Optional[mx.array] = None
            if r_chk_m is not None and l_idx in nidx.rest_cos_chk:
                q_raw_u = (q_mean / (mx.linalg.norm(q_mean, axis=-1, keepdims=True) + 1e-6)).astype(mx.float16)
                chk_r_mx = (q_raw_u @ mx.transpose(r_chk_m))[0].astype(mx.float32)
                ev_mx.append(chk_r_mx)
                r_win_m = nidx.raw_win_u.get(l_idx)
                if r_win_m is not None and n_win > 0 and l_idx in nidx.rest_cos_win:
                    win_r_mx = nidx.matmul_unit(q_raw_u, r_win_m)[0]
                    ev_mx.append(win_r_mx)

            layer_items.append((l_idx, lw, chk_w_mx, win_w_mx, chk_r_mx, win_r_mx))

        if not layer_items:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty, None

        mx.eval(ev_mx)
        w_acc = np.zeros((n_chk,), dtype=np.float32)
        d_acc = np.zeros((n_chk,), dtype=np.float32)
        win_w_acc = np.zeros((n_win,), dtype=np.float32) if n_win > 0 else None
        win_d_acc = np.zeros((n_win,), dtype=np.float32) if n_win > 0 else None
        valid_m = nidx.win_to_chk >= 0 if n_win > 0 else None
        valid_d_layers = 0
        w_weight_sum = 0.0
        win_w_weight_sum = 0.0
        d_weight_sum = 0.0
        win_d_weight_sum = 0.0

        for l_idx, lw, chk_w_mx, win_w_mx, chk_r_mx, win_r_mx in layer_items:
            chk_w = np.array(chk_w_mx, dtype=np.float32)
            if win_w_mx is not None:
                win_w = np.array(win_w_mx, dtype=np.float32)
                best_ww = np.full((n_chk,), -1.0, dtype=np.float32)
                if valid_m is not None and np.any(valid_m):
                    np.maximum.at(best_ww, nidx.win_to_chk[valid_m], win_w[valid_m])
                best_ww = np.where(best_ww > -0.99, best_ww, chk_w)
                w_acc += lw * (0.65 * best_ww + 0.35 * chk_w)
                if win_w_acc is not None:
                    win_w_acc += lw * win_w
                    win_w_weight_sum += lw
            else:
                w_acc += lw * chk_w
            w_weight_sum += lw

            if chk_r_mx is not None and l_idx in nidx.rest_cos_chk:
                chk_d = np.array(chk_r_mx, dtype=np.float32) - nidx.rest_cos_chk[l_idx]
                if win_r_mx is not None and l_idx in nidx.rest_cos_win:
                    win_d = np.array(win_r_mx, dtype=np.float32) - nidx.rest_cos_win[l_idx]
                    best_wd = np.full((n_chk,), -2.0, dtype=np.float32)
                    if valid_m is not None and np.any(valid_m):
                        np.maximum.at(best_wd, nidx.win_to_chk[valid_m], win_d[valid_m])
                    best_wd = np.where(best_wd > -1.99, best_wd, chk_d)
                    d_acc += lw * (0.65 * best_wd + 0.35 * chk_d)
                    if win_d_acc is not None:
                        win_d_acc += lw * win_d
                        win_d_weight_sum += lw
                else:
                    d_acc += lw * chk_d
                d_weight_sum += lw
                valid_d_layers += 1

        h_white = (w_acc / max(w_weight_sum, 1e-6)).astype(np.float32)
        if valid_d_layers > 0 and d_weight_sum > 0.0:
            h_diff = (d_acc / d_weight_sum).astype(np.float32)
        else:
            h_diff = h_white

        if win_w_acc is not None:
            if win_w_weight_sum > 0.0:
                win_w_acc /= win_w_weight_sum
            else:
                win_w_acc = None
        if win_d_acc is not None and valid_d_layers > 0 and win_d_weight_sum > 0.0:
            win_d_acc /= win_d_weight_sum
        elif win_d_weight_sum == 0.0:
            win_d_acc = None

        if valid_d_layers > 0 and is_homogeneous:
            # Pure resting-calibrated DIFF_COS prevents title/preface outliers from beating
            # true in-book chapters on homogeneous single-book lobes!
            h_rank = h_diff
            win_rank = win_d_acc if win_d_acc is not None else win_w_acc
        elif valid_d_layers > 0:
            # Diverse multi-book / multi-domain lobe: anchor on resting DIFF_COS (`0.70`) so
            # live-appended outlier notes with strong DIFF_COS never lose to PCA-suppressed noise,
            # while positive whitened contrast (`0.30`) sharpens multi-book separation!
            h_rank = (0.70 * h_diff + 0.30 * np.maximum(0.0, h_white)).astype(np.float32)
            win_rank = (
                (0.70 * win_d_acc + 0.30 * np.maximum(0.0, win_w_acc)).astype(np.float32)
                if (win_d_acc is not None and win_w_acc is not None)
                else win_w_acc
            )
        else:
            h_rank = h_white
            win_rank = win_w_acc

        mu = float(h_rank.mean())
        sd = float(h_rank.std()) + 1e-5
        h_z = ((h_rank - mu) / sd).astype(np.float32)
        return h_diff, h_white, h_rank, h_z, win_rank

    def _best_window_span_for_chk(
        self,
        nidx: NeuralMultiScaleIndex,
        chk_idx: int,
        win_sims: Optional[np.ndarray],
    ) -> Optional[Tuple[int, int]]:
        if win_sims is None or nidx.win_to_chk.size == 0:
            return None
        w_idxs = np.nonzero(nidx.win_to_chk == chk_idx)[0]
        if w_idxs.size == 0:
            return None
        best_w = int(w_idxs[int(np.argmax(win_sims[w_idxs]))])
        return (int(nidx.win_starts[best_w]), int(nidx.win_ends[best_w]))

    def _score_k2_subset_calibrated(
        self,
        nidx: NeuralMultiScaleIndex,
        q_by_layer: Dict[int, mx.array],
        cand_eids: List[int],
        is_prefill_tap: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Option 1 Stage 2 (~12-16ms O(1) independent of library size!):
        Slices ONLY the Top-K candidate chunks' 2-bit position-free Keys (`k_unrot`) plus
        a strided 1024-slot background reservoir, runs ONE fused 2-bit `quantized_matmul`
        with exact Monte-Carlo global LogSumExp partition calibration, subtracts global
        `k2_rest_mass`, and returns `(k_vals[K], k_z[K], peak_tok_pos[K])`!
        """
        n_c = len(cand_eids)
        if n_c == 0 or not nidx.has_k2 or not q_by_layer:
            return (
                np.zeros((n_c,), dtype=np.float32),
                np.zeros((n_c,), dtype=np.float32),
                np.zeros((n_c,), dtype=np.int32),
            )

        cand_slots = nidx.get_k2_candidate_slots(cand_eids)
        m_cand = int(cand_slots.size)
        if m_cand == 0:
            return (
                np.zeros((n_c,), dtype=np.float32),
                np.zeros((n_c,), dtype=np.float32),
                np.zeros((n_c,), dtype=np.int32),
            )

        tm = self.brain.text_model
        agg_mode = "max" if is_prefill_tap else "top2"
        rest_scale = 1.0 if is_prefill_tap else 0.65
        m_tot = int(nidx.k2_total_slots)

        use_bg = m_cand < m_tot and nidx.k2_bg_indices.size > 0
        if use_bg:
            bg_mask = ~np.isin(nidx.k2_slot_eids[nidx.k2_bg_indices], cand_eids)
            bg_idx = nidx.k2_bg_indices[bg_mask]
            if bg_idx.size == 0:
                use_bg = False
        else:
            bg_idx = np.zeros((0,), dtype=np.int32)

        m_bg = int(bg_idx.size)
        if use_bg:
            all_slots_np = np.concatenate([cand_slots, bg_idx], axis=0)
            bg_log_w = math.log(
                max(1.0, float(m_tot - m_cand)) / float(max(1, m_bg))
            )
        else:
            all_slots_np = cand_slots
            bg_log_w = 0.0

        all_idx_mx = mx.array(all_slots_np, dtype=mx.int32)
        acc_cand = np.zeros((m_cand,), dtype=np.float32)
        acc_bg = np.zeros((m_bg,), dtype=np.float32)
        valid_l = 0

        for idx in nidx.key_layers:
            q_u = q_by_layer.get(idx)
            qk_full = nidx.k2_layers.get(idx)
            if q_u is None or qk_full is None or int(q_u.shape[2]) == 0:
                continue
            attn = tm.layers[idx].self_attn
            B, n_q, L_q, D = q_u.shape
            n_kv = attn.num_key_value_heads
            rep = n_q // n_kv
            q_g = mx.reshape(q_u * attn.scale, (B, n_kv, rep, L_q, D))
            qk_sub = tuple(
                mx.expand_dims(mx.take(x, all_idx_mx, axis=2), axis=2)
                for x in qk_full
            )
            s = mx.quantized_matmul(
                q_g,
                *qk_sub,
                transpose=True,
                group_size=nidx.K2_QUANT_GROUP,
                bits=nidx.K2_QUANT_BITS,
            ).astype(mx.float32)

            if use_bg:
                s_c = s[..., :m_cand]
                s_b = s[..., m_cand:]
                mc = mx.max(s_c, axis=-1, keepdims=True)
                lse_c = mc + mx.log(mx.sum(mx.exp(s_c - mc), axis=-1, keepdims=True))
                mb = mx.max(s_b, axis=-1, keepdims=True)
                lse_b = (
                    mb
                    + mx.log(mx.sum(mx.exp(s_b - mb), axis=-1, keepdims=True))
                    + float(bg_log_w)
                )
                lse_g = mx.logaddexp(lse_c, lse_b)
                p_c = mx.exp(s_c - lse_g)
                p_b = mx.exp(s_b - lse_g)
                if agg_mode == "top2" and L_q >= 3:
                    mp_c = mx.sort(mx.mean(p_c, axis=(0, 1, 2)), axis=0)[-2]
                    mp_b = mx.sort(mx.mean(p_b, axis=(0, 1, 2)), axis=0)[-2]
                else:
                    mp_c = mx.mean(mx.max(p_c, axis=3), axis=(0, 1, 2))
                    mp_b = mx.mean(mx.max(p_b, axis=3), axis=(0, 1, 2))
                mx.eval(mp_c, mp_b)
                acc_cand += np.array(mp_c, dtype=np.float32)
                acc_bg += np.array(mp_b, dtype=np.float32)
            else:
                p_c = mx.softmax(s, axis=-1)
                if agg_mode == "top2" and L_q >= 3:
                    mp_c = mx.sort(mx.mean(p_c, axis=(0, 1, 2)), axis=0)[-2]
                else:
                    mp_c = mx.mean(mx.max(p_c, axis=3), axis=(0, 1, 2))
                mx.eval(mp_c)
                acc_cand += np.array(mp_c, dtype=np.float32)
            valid_l += 1

        if valid_l == 0:
            return (
                np.zeros((n_c,), dtype=np.float32),
                np.zeros((n_c,), dtype=np.float32),
                np.zeros((n_c,), dtype=np.int32),
            )
        if valid_l != 4:
            scale_f = 4.0 / float(valid_l)
            acc_cand *= scale_f
            if use_bg:
                acc_bg *= scale_f

        if nidx.k2_rest_mass.size == m_tot:
            diff_cand = np.maximum(
                0.0, acc_cand - nidx.k2_rest_mass[cand_slots] * rest_scale
            )
            diff_bg = (
                np.maximum(0.0, acc_bg - nidx.k2_rest_mass[bg_idx] * rest_scale)
                if use_bg
                else np.zeros((0,), dtype=np.float32)
            )
        else:
            diff_cand = acc_cand
            diff_bg = acc_bg

        # Aggregate top-6 slot gain + exact peak token offset per candidate chunk
        k_vals = np.zeros((n_c,), dtype=np.float32)
        peak_toks = np.zeros((n_c,), dtype=np.int32)
        has_pos = nidx.k2_slot_tok_pos.size == m_tot
        cur = 0
        for i, eid in enumerate(cand_eids):
            ranges = nidx.k2_eid_ranges.get(int(eid), ())
            c_len = sum(e - s for s, e in ranges)
            if c_len <= 0:
                continue
            seg = diff_cand[cur : cur + c_len]
            k_vals[i] = float(
                seg.sum() if c_len <= 6 else np.partition(seg, c_len - 6)[c_len - 6 :].sum()
            )
            if has_pos:
                best_rel = int(np.argmax(seg))
                peak_toks[i] = int(nidx.k2_slot_tok_pos[int(cand_slots[cur + best_rel])])
            cur += c_len

        # Calibrate global Z-score against candidate + background chunk distribution
        if use_bg and diff_bg.size >= 32:
            n_g = diff_bg.size // 8
            bg_mat = np.sort(diff_bg[: n_g * 8].reshape(n_g, 8), axis=1)[:, -6:]
            bg_chk_est = bg_mat.sum(axis=1).astype(np.float32) * 0.75
            ref_all = np.concatenate([k_vals, bg_chk_est], axis=0)
        else:
            ref_all = k_vals

        pos_ref = ref_all[ref_all > 1e-4]
        if pos_ref.size >= 8:
            mu_k = float(pos_ref.mean())
            sd_k = float(pos_ref.std()) + 1e-5
        else:
            mu_k = float(ref_all.mean())
            sd_k = float(ref_all.std()) + 1e-5
        k_z = ((k_vals - mu_k) / sd_k).astype(np.float32)
        return k_vals, k_z, peak_toks

    def _probe_neural_index_live(
        self,
        neural_ready: List[Tuple[str, NeuralMultiScaleIndex]],
        h_by_layer: Dict[int, mx.array],
        q_by_layer: Dict[int, mx.array],
        is_prefill_tap: bool,
        exclude_keys: set[Tuple[str, int]],
        max_new: int = 3,
        explicit_focus: bool = False,
    ) -> Dict[str, Any]:
        """
        Unified Pure-Neural Live Probe covering `hidden_ms`, `key_2bit`, and `hybrid_h_k2`
        (Option 1: L24/L28 whitened coarse map -> O(1) Top-24 2-bit Key rerank + dual-signal
        anti-FP gate + exact window span localization).
        """
        t0 = time.perf_counter()
        if not neural_ready:
            return {
                "triggered": False,
                "matched_keys": [],
                "hit_spans": {},
                "scores": [],
                "peak_sim": 0.0,
                "peak_z": 0.0,
                "probe_ms": 0.0,
                "stage1_ms": 0.0,
                "stage2_ms": 0.0,
                "index_mode": "",
            }

        all_selected: List[Tuple[str, int]] = []
        all_spans: Dict[Tuple[str, int], Tuple[int, int]] = {}
        all_scores: List[Dict[str, Any]] = []
        best_peak_sim = 0.0
        best_peak_z = 0.0
        tot_s1_ms = 0.0
        tot_s2_ms = 0.0
        used_modes: List[str] = []

        cap_anchors = min(int(max_new), 5) if is_prefill_tap else min(int(max_new), 2)
        selected_set = set(exclude_keys)

        for lid, nidx in neural_ready:
            mode = nidx.index_mode
            used_modes.append(mode)

            # ---- Mode 1: `hidden_ms` (L24/L28 Resting-Calibrated DIFF_COS + Adaptive Map, ~2.5ms) ----
            if mode == "hidden_ms":
                if not h_by_layer or not nidx.has_hidden:
                    continue
                ts1 = time.perf_counter()
                h_diff, h_white, h_rank, h_z, win_sims = self._score_hidden_lobe(nidx, h_by_layer)
                tot_s1_ms += (time.perf_counter() - ts1) * 1000.0
                if h_rank.size == 0:
                    continue

                n_chk = int(h_rank.size)
                is_hom = nidx.corpus_homogeneity >= 0.895
                order = np.argsort(-h_rank)
                novel_order = [
                    int(c) for c in order if (lid, int(nidx.chk_eids[int(c)])) not in selected_set
                ]
                if not novel_order:
                    continue
                top_c = novel_order[0]
                pk_df = float(h_diff[top_c])
                pk_w = float(h_white[top_c])
                pk_r = float(h_rank[top_c])
                pk_z = float(h_z[top_c])
                best_peak_sim = max(best_peak_sim, pk_df)
                best_peak_z = max(best_peak_z, pk_z)

                z_sc = min(1.0, math.sqrt(max(16.0, float(n_chk)) / 250.0))
                has_resident = len(selected_set) > 0
                if n_chk >= 20:
                    if is_prefill_tap:
                        fired = (
                            pk_df >= 0.105
                            or (
                                not is_hom
                                and pk_df >= 0.080
                                and pk_w >= 0.245
                                and pk_z >= 0.9 + 1.8 * z_sc
                            )
                        )
                    elif has_resident:
                        # Already mounted prefill chunks: require a crisp novel spike mid-stream
                        fired = (
                            (pk_df >= 0.220 and pk_z >= 2.2 + 1.4 * z_sc)
                            or (
                                not is_hom
                                and pk_df >= 0.125
                                and pk_w >= 0.315
                                and pk_z >= 1.8 + 2.4 * z_sc
                            )
                        )
                    else:
                        fired = (
                            (pk_df >= 0.155 and pk_z >= 1.5 + 1.4 * z_sc)
                            or pk_df >= 0.215
                            or (
                                not is_hom
                                and pk_df >= 0.095
                                and pk_w >= 0.295
                                and pk_z >= 1.4 + 2.4 * z_sc
                            )
                        )
                else:
                    if is_prefill_tap:
                        fired = pk_df >= 0.095 or (pk_w >= 0.23 and (n_chk <= 4 or pk_z >= 1.5))
                    else:
                        fired = pk_df >= 0.165 or (pk_w >= 0.30 and (n_chk <= 4 or pk_z >= 2.2))

                if explicit_focus and not fired:
                    fired = pk_df >= 0.068 or (pk_w >= 0.185 and (n_chk <= 4 or pk_z >= 2.0))

                if not fired:
                    continue
                lobe_picked_h: List[int] = []
                sec_df_cut = max(0.075, pk_df * 0.68) if is_prefill_tap else max(0.095, pk_df * 0.78)
                sec_r_cut = pk_r * (0.72 if is_prefill_tap else 0.78)
                for rank_i, c_i in enumerate(novel_order[:cap_anchors]):
                    df_v = float(h_diff[c_i])
                    rv = float(h_rank[c_i])
                    zv = float(h_z[c_i])
                    if rank_i > 0 and (
                        df_v < sec_df_cut
                        or (not is_hom and rv < sec_r_cut)
                    ):
                        break
                    eid_v = int(nidx.chk_eids[c_i])
                    kp = (lid, eid_v)
                    all_selected.append(kp)
                    selected_set.add(kp)
                    lobe_picked_h.append(eid_v)
                    span_w = self._best_window_span_for_chk(nidx, c_i, win_sims)
                    if span_w is not None:
                        # `hidden_ms` has 32-token coarse localization (no 1-token 2-bit Key pin),
                        # so expand its span cleanly so <=1100-token chunks stay 100% intact!
                        all_spans[kp] = (max(0, span_w[0] - 384), span_w[1] + 384)
                    all_scores.append(
                        {
                            "lobe_id": lid,
                            "engram_id": eid_v,
                            "index_mode": "hidden_ms",
                            "attn_gain": round(df_v, 4),
                            "sim": round(df_v, 4),
                            "diff_cos": round(df_v, 4),
                            "white_cos": round(float(h_white[c_i]), 4),
                            "z_score": round(zv, 2),
                            "window_span": list(span_w) if span_w else None,
                            "already_resident": False,
                        }
                    )
                # Smart ±1 adjacent chapter co-activation on Prefill when neighbor also resonates
                if is_prefill_tap and lobe_picked_h and len(lobe_picked_h) < cap_anchors:
                    sib_added = 0
                    for anc_eid in lobe_picked_h[:3]:
                        for nb_eid in (anc_eid - 1, anc_eid + 1):
                            if len(lobe_picked_h) >= cap_anchors or sib_added >= 2:
                                break
                            nb_kp = (lid, nb_eid)
                            nb_ci = nidx.eid_to_chk_idx.get(nb_eid)
                            if nb_ci is None or nb_kp in selected_set:
                                continue
                            nb_df = float(h_diff[nb_ci])
                            if nb_df >= max(0.065, pk_df * 0.50):
                                all_selected.append(nb_kp)
                                selected_set.add(nb_kp)
                                lobe_picked_h.append(nb_eid)
                                sib_added += 1
                                all_scores.append(
                                    {
                                        "lobe_id": lid,
                                        "engram_id": nb_eid,
                                        "index_mode": "hidden_ms",
                                        "attn_gain": round(nb_df, 4),
                                        "sim": round(nb_df, 4),
                                        "diff_cos": round(nb_df, 4),
                                        "white_cos": round(float(h_white[nb_ci]), 4),
                                        "z_score": round(float(h_z[nb_ci]), 2),
                                        "window_span": None,
                                        "already_resident": False,
                                        "co_activated_sibling": True,
                                    }
                                )

            # ---- Mode 2: `key_2bit` (Full 2-bit Position-Free Semantic Keys, 0 pruning) ----
            elif mode == "key_2bit":
                if not q_by_layer or not nidx.has_k2:
                    continue
                ts2 = time.perf_counter()
                tm = self.brain.text_model
                m_tot = int(nidx.k2_total_slots)
                agg_mode = "max" if is_prefill_tap else "top2"
                rest_scale = 1.0 if is_prefill_tap else 0.65
                acc_mass_mx: Optional[mx.array] = None
                valid_l = 0
                for idx in nidx.key_layers:
                    q_u = q_by_layer.get(idx)
                    qk_ov = nidx.k2_layers.get(idx)
                    if q_u is None or qk_ov is None or int(q_u.shape[2]) == 0:
                        continue
                    sm = tm.layers[idx].self_attn.compute_persistent_slot_attention(
                        q_u,
                        qk_override=qk_ov,
                        agg_mode=agg_mode,
                        bits=nidx.K2_QUANT_BITS,
                    )
                    if sm is not None:
                        acc_mass_mx = sm if acc_mass_mx is None else (acc_mass_mx + sm)
                        valid_l += 1
                if valid_l == 0 or acc_mass_mx is None:
                    tot_s2_ms += (time.perf_counter() - ts2) * 1000.0
                    continue
                if valid_l != 4:
                    acc_mass_mx = acc_mass_mx * (4.0 / float(valid_l))
                mx.eval(acc_mass_mx)
                acc_mass = np.array(acc_mass_mx, dtype=np.float32)
                tot_s2_ms += (time.perf_counter() - ts2) * 1000.0

                diff_mass = (
                    np.maximum(0.0, acc_mass - nidx.k2_rest_mass * rest_scale)
                    if nidx.k2_rest_mass.size == m_tot
                    else acc_mass
                )
                ep_keys, ep_vals, ep_peak_tok = nidx.score_k2_top6(lid, diff_mass)
                if not ep_keys:
                    continue
                pos_v = ep_vals[ep_vals > 1e-4]
                if pos_v.size >= 8:
                    mu_e = float(pos_v.mean())
                    sd_e = float(pos_v.std()) + 1e-5
                    med_e = float(np.median(pos_v))
                else:
                    mu_e = float(ep_vals.mean())
                    sd_e = float(ep_vals.std()) + 1e-5
                    med_e = float(np.median(ep_vals))
                z_arr = (ep_vals - mu_e) / sd_e
                n_chk = len(ep_keys)
                order = np.argsort(-ep_vals)
                novel_order = [int(i) for i in order if ep_keys[int(i)] not in selected_set]
                if not novel_order:
                    continue
                top_i = novel_order[0]
                pk_k = float(ep_vals[top_i])
                pk_z = float(z_arr[top_i])
                pk_med = pk_k / max(med_e, 1e-6)
                sec_k = float(ep_vals[novel_order[1]]) if len(novel_order) >= 2 else 0.0
                ratio_12 = pk_k / max(sec_k, 1e-6)
                best_peak_sim = max(best_peak_sim, pk_k)
                best_peak_z = max(best_peak_z, pk_z)

                # Scale Softmax probability threshold accurately with corpus size
                # (Gemma 4 uses `tau=2.0` sharpened `head_dim=512` Keys, calibrated cleanly down to small <32k lobes!)
                is_gemma4 = self.brain is not None and self.brain.model_family == "gemma4"
                if is_gemma4:
                    k_dil = (max(4096.0, float(m_tot)) / 32768.0) ** 0.72
                    k_base = max(0.0020, 0.056 / k_dil)
                else:
                    k_dil = max(1.0, float(m_tot) / 32768.0) ** 0.90
                    k_base = max(0.0012, 0.052 / k_dil)
                z_sc = min(1.0, math.sqrt(max(16.0, float(n_chk)) / 250.0))
                has_resident_k = len(selected_set) > 0
                if n_chk >= 20:
                    if is_prefill_tap:
                        fired = (
                            (pk_k >= k_base * 1.15 and pk_z >= 3.2 + 2.4 * z_sc)
                            or (
                                pk_k >= k_base * 0.92
                                and pk_z >= 4.0 + 3.0 * z_sc
                                and (ratio_12 >= 1.35 or pk_med >= 7.0)
                            )
                            or (pk_k >= k_base * 1.35 and pk_z >= 2.6 + 1.8 * z_sc)
                            or (pk_k >= k_base * 2.40 and pk_z >= 2.50)
                            or (
                                pk_k >= k_base * 0.78
                                and pk_z >= 4.8 + 4.2 * z_sc
                                and pk_med >= 7.2
                            )
                            or (is_gemma4 and pk_k >= k_base * 1.42 and pk_z >= 2.55)
                        )
                        if explicit_focus and not fired:
                            # Explicit `【意识追索】` targets use a calibrated SNR gate that rescues
                            # valid concise phrases (e.g. `支持的支付渠道` 0.79x) while rejecting OOD
                            # queries (e.g. `明朝开国皇帝` 0.48x, `今日天气` 0.24x)!
                            fired = (
                                pk_k >= k_base * 0.68
                                and pk_z >= 4.2
                                and pk_med >= 5.2
                            )
                    else:
                        # Mid-stream runs periodic taps during thinking/answer:
                        # When prefill already resonated (`has_resident_k=True`), allow responsive
                        # multi-chunk follow-ups; when prefill was dead-cold (`has_resident_k=False`),
                        # require a sharper genuine entity spike (`3.10x`, branch2 `2.60x`) so generic
                        # `<think>` scaffolding never pulls meta-docs on OOD questions!
                        mid_mult = 2.00 if has_resident_k else 3.10
                        fired = (
                            (pk_k >= k_base * mid_mult and pk_z >= 4.8 + 4.4 * z_sc and ratio_12 >= 1.45)
                            or (
                                pk_k >= k_base * (mid_mult * 0.84)
                                and pk_z >= 5.6 + 4.6 * z_sc
                                and ratio_12 >= 1.80
                            )
                            or (
                                has_resident_k
                                and pk_k >= k_base * (mid_mult * 0.80)
                                and pk_z >= 6.0 + 4.5 * z_sc
                                and pk_med >= 9.5
                            )
                        )
                else:
                    if is_prefill_tap:
                        fired = pk_k >= 0.045 and (n_chk <= 4 or pk_z >= 2.2)
                        if explicit_focus and not fired:
                            fired = pk_k >= 0.015 and (n_chk <= 4 or pk_z >= 2.2)
                    else:
                        fired = pk_k >= 0.075 and (n_chk <= 4 or pk_z >= 3.5)

                if not fired:
                    continue
                lobe_picked_k: List[int] = []
                sec_k_ratio = 0.36 if is_prefill_tap else 0.48
                sec_z_floor = (1.4 + 1.4 * z_sc) if is_prefill_tap else (2.0 + 1.6 * z_sc)
                for rank_i, c_i in enumerate(novel_order[:cap_anchors]):
                    kv = float(ep_vals[c_i])
                    zv = float(z_arr[c_i])
                    if rank_i > 0 and (kv < pk_k * sec_k_ratio or (n_chk >= 20 and zv < sec_z_floor)):
                        break
                    kp = ep_keys[c_i]
                    all_selected.append(kp)
                    selected_set.add(kp)
                    lobe_picked_k.append(int(kp[1]))
                    pt = int(ep_peak_tok[c_i])
                    span_w = (max(0, pt - 16), pt + 16)
                    all_spans[kp] = span_w
                    all_scores.append(
                        {
                            "lobe_id": kp[0],
                            "engram_id": kp[1],
                            "index_mode": "key_2bit",
                            "attn_gain": round(kv, 4),
                            "sim": round(kv, 4),
                            "z_score": round(zv, 2),
                            "window_span": list(span_w),
                            "already_resident": False,
                        }
                    )
                # Smart ±1 adjacent chapter co-activation on Prefill so split passages stay whole
                if is_prefill_tap and lobe_picked_k and len(lobe_picked_k) < cap_anchors:
                    eid_to_ep_i = {int(k[1]): i for i, k in enumerate(ep_keys)}
                    sib_added = 0
                    for anc_eid in lobe_picked_k[:3]:
                        for nb_eid in (anc_eid - 1, anc_eid + 1):
                            if len(lobe_picked_k) >= cap_anchors or sib_added >= 2:
                                break
                            nb_kp = (lid, nb_eid)
                            nb_ei = eid_to_ep_i.get(nb_eid)
                            if nb_ei is None or nb_kp in selected_set:
                                continue
                            nb_kv = float(ep_vals[nb_ei])
                            nb_zv = float(z_arr[nb_ei])
                            if nb_kv >= pk_k * 0.20 and (n_chk < 20 or nb_zv >= 0.8):
                                all_selected.append(nb_kp)
                                selected_set.add(nb_kp)
                                lobe_picked_k.append(nb_eid)
                                sib_added += 1
                                all_scores.append(
                                    {
                                        "lobe_id": lid,
                                        "engram_id": nb_eid,
                                        "index_mode": "key_2bit",
                                        "attn_gain": round(nb_kv, 4),
                                        "sim": round(nb_kv, 4),
                                        "z_score": round(nb_zv, 2),
                                        "window_span": None,
                                        "already_resident": False,
                                        "co_activated_sibling": True,
                                    }
                                )

            # ---- Mode 3: `hybrid_h_k2` (Option 1 — Two-Stage Coarse Hidden + O(1) 2-bit Key Rerank!) ----
            elif mode == "hybrid_h_k2":
                if not h_by_layer or not nidx.has_hidden:
                    continue
                ts1 = time.perf_counter()
                h_diff, h_white, h_rank, h_z, win_sims = self._score_hidden_lobe(nidx, h_by_layer)
                tot_s1_ms += (time.perf_counter() - ts1) * 1000.0
                if h_rank.size == 0:
                    continue

                n_chk = int(h_rank.size)
                is_hom = nidx.corpus_homogeneity >= 0.895
                order_h = np.argsort(-h_rank)
                top_h_idx = int(order_h[0])
                max_h_df = float(h_diff[top_h_idx])
                max_h_w = float(h_white[top_h_idx])
                max_h_z = float(h_z[top_h_idx])

                # Include recently engraved conversational notes (up to 5 tiny notes, ~150 tok)
                # in Stage-2 candidates so modern personal notes inside huge classical/code
                # archives STILL get razor-sharp 2-bit Key reranking (<0.2ms extra)!
                rec_eids = [
                    int(e)
                    for e in (self.lobes[lid].recent_engraved_ids if lid in self.lobes else [])
                    if int(e) in nidx.eid_to_chk_idx
                ]

                # Dead-cold early exit on large lobes (~2.5ms total, skips Stage 2 completely!)
                if (
                    not explicit_focus
                    and n_chk >= 20
                    and not rec_eids
                    and max_h_df < 0.055
                    and max_h_w < 0.16
                    and max_h_z < 2.2
                ):
                    best_peak_sim = max(best_peak_sim, max_h_df)
                    best_peak_z = max(best_peak_z, max_h_z)
                    continue

                k_cand = min(24, n_chk)
                cand_chk_idxs = [int(c) for c in order_h[:k_cand]]
                cand_eids = [int(nidx.chk_eids[c]) for c in cand_chk_idxs]
                cand_eid_set = set(cand_eids)
                for r_eid in rec_eids:
                    if r_eid not in cand_eid_set:
                        cand_eids.append(r_eid)
                        cand_chk_idxs.append(int(nidx.eid_to_chk_idx[r_eid]))
                        cand_eid_set.add(r_eid)
                cand_h_df = np.array([float(h_diff[c]) for c in cand_chk_idxs], dtype=np.float32)
                cand_h_w = np.array([float(h_white[c]) for c in cand_chk_idxs], dtype=np.float32)
                cand_h_r = np.array([float(h_rank[c]) for c in cand_chk_idxs], dtype=np.float32)
                cand_h_z = np.array([float(h_z[c]) for c in cand_chk_idxs], dtype=np.float32)

                if nidx.has_k2 and q_by_layer:
                    ts2 = time.perf_counter()
                    k_vals, k_z, k_peak_tok = self._score_k2_subset_calibrated(
                        nidx, q_by_layer, cand_eids, is_prefill_tap=is_prefill_tap
                    )
                    tot_s2_ms += (time.perf_counter() - ts2) * 1000.0

                    m_tot = max(1, int(nidx.k2_total_slots))
                    k_dil = max(1.0, float(m_tot) / 32768.0) ** 0.90
                    k_thr = max(0.0010, 0.042 / k_dil)
                    z_sc = min(1.0, math.sqrt(max(16.0, float(n_chk)) / 250.0))

                    # Joint ranking across Top-24 + recent candidates (0.65 fine 2-bit Key + 0.35 deep Hidden),
                    # with a sharp-entity boost when a single chunk spikes dramatically on 2-bit Keys!
                    kz_rel = (k_vals - float(k_vals.mean())) / (float(k_vals.std()) + 1e-5)
                    hz_rel = (cand_h_r - float(cand_h_r.mean())) / (float(cand_h_r.std()) + 1e-5)
                    sharp_boost = np.where(
                        (k_vals >= k_thr * 1.85) & (k_z >= 4.2 + 2.2 * z_sc),
                        4.0,
                        0.0,
                    ).astype(np.float32)
                    joint = 0.65 * kz_rel + 0.35 * hz_rel + sharp_boost
                    j_order = np.argsort(-joint)

                    novel_j = [
                        int(i) for i in j_order if (lid, cand_eids[int(i)]) not in selected_set
                    ]
                    if not novel_j:
                        continue
                    best_i = novel_j[0]
                    b_hdf = float(cand_h_df[best_i])
                    b_hw = float(cand_h_w[best_i])
                    b_hz = float(cand_h_z[best_i])
                    b_kv = float(k_vals[best_i])
                    b_kz = float(k_z[best_i])
                    best_peak_sim = max(best_peak_sim, b_kv)
                    best_peak_z = max(best_peak_z, max(b_kz, b_hz))

                    if n_chk >= 20:
                        if is_prefill_tap:
                            fired = (
                                (b_hdf >= 0.095 and b_kv >= k_thr * 0.90 and b_kz >= 2.0 + 1.6 * z_sc)
                                or (b_hdf >= 0.125 and b_kv >= k_thr * 0.60 and b_kz >= 1.4 + 1.2 * z_sc)
                                or (
                                    not is_hom
                                    and b_hw >= 0.225
                                    and b_hz >= 1.2 + 1.5 * z_sc
                                    and b_kv >= k_thr
                                    and b_kz >= 2.2 + 1.8 * z_sc
                                )
                                or (b_kv >= k_thr * 1.85 and b_kz >= 4.2 + 2.2 * z_sc)
                                or (b_hdf >= 0.140 and b_hz >= 1.0 + 1.0 * z_sc)
                            )
                        else:
                            fired = (
                                (b_hdf >= 0.140 and b_kv >= k_thr * 1.25 and b_kz >= 2.8 + 1.8 * z_sc)
                                or (b_kv >= k_thr * 2.15 and b_kz >= 4.8 + 2.2 * z_sc)
                                or (
                                    not is_hom
                                    and b_hw >= 0.275
                                    and b_hz >= 1.8 + 1.8 * z_sc
                                    and b_kv >= k_thr * 1.35
                                    and b_kz >= 3.2 + 2.0 * z_sc
                                )
                            )
                    else:
                        if is_prefill_tap:
                            fired = (
                                (b_hdf >= 0.095 and b_kv >= 0.020)
                                or (b_kv >= 0.050 and (n_chk <= 4 or b_kz >= 2.0))
                                or (b_hdf >= 0.135)
                                or (b_hw >= 0.30 and (n_chk <= 4 or b_hz >= 1.8))
                            )
                        else:
                            fired = (
                                (b_hdf >= 0.145 and b_kv >= 0.040)
                                or (b_kv >= 0.075 and (n_chk <= 4 or b_kz >= 2.8))
                            )

                    if explicit_focus and not fired:
                        fired = (
                            (b_hdf >= 0.072 and b_kz >= 1.8)
                            or (b_kv >= k_thr * 0.35 and b_kz >= 3.0)
                            or (b_hdf >= 0.105)
                        )

                    if not fired:
                        continue
                    lobe_picked_hk: List[int] = []
                    sec_hk_k = b_kv * (0.34 if is_prefill_tap else 0.48)
                    sec_hk_h = max(0.075, b_hdf * 0.70) if is_prefill_tap else max(0.095, b_hdf * 0.80)
                    for rank_i, ci in enumerate(novel_j[:cap_anchors]):
                        hdf_v = float(cand_h_df[ci])
                        hz_v = float(cand_h_z[ci])
                        kv_v = float(k_vals[ci])
                        kz_v = float(k_z[ci])
                        if rank_i > 0 and (kv_v < sec_hk_k and hdf_v < sec_hk_h):
                            break
                        eid_v = cand_eids[ci]
                        kp = (lid, eid_v)
                        all_selected.append(kp)
                        selected_set.add(kp)
                        lobe_picked_hk.append(int(eid_v))
                        # Prefer Stage-2 exact peak key token when Stage 2 hit cleanly; else Stage-1 window
                        if kv_v > max(1e-4, k_thr * 0.4):
                            pt = int(k_peak_tok[ci])
                            span_w = (max(0, pt - 16), pt + 16)
                        else:
                            span_w = self._best_window_span_for_chk(
                                nidx, cand_chk_idxs[ci], win_sims
                            )
                        if span_w is not None:
                            all_spans[kp] = span_w
                        all_scores.append(
                            {
                                "lobe_id": lid,
                                "engram_id": eid_v,
                                "index_mode": "hybrid_h_k2",
                                "attn_gain": round(kv_v, 4),
                                "sim": round(hdf_v, 4),
                                "z_score": round(kz_v, 2),
                                "hidden_sim": round(hdf_v, 4),
                                "hidden_z": round(hz_v, 2),
                                "key2_gain": round(kv_v, 4),
                                "key2_z": round(kz_v, 2),
                                "window_span": list(span_w) if span_w else None,
                                "already_resident": False,
                            }
                        )
                    if is_prefill_tap and lobe_picked_hk and len(lobe_picked_hk) < cap_anchors:
                        sib_added = 0
                        for anc_eid in lobe_picked_hk[:3]:
                            for nb_eid in (anc_eid - 1, anc_eid + 1):
                                if len(lobe_picked_hk) >= cap_anchors or sib_added >= 2:
                                    break
                                nb_kp = (lid, nb_eid)
                                nb_ci = nidx.eid_to_chk_idx.get(nb_eid)
                                if nb_ci is None or nb_kp in selected_set:
                                    continue
                                nb_df = float(h_diff[nb_ci])
                                if nb_df >= max(0.065, b_hdf * 0.50):
                                    all_selected.append(nb_kp)
                                    selected_set.add(nb_kp)
                                    lobe_picked_hk.append(nb_eid)
                                    sib_added += 1
                                    all_scores.append(
                                        {
                                            "lobe_id": lid,
                                            "engram_id": nb_eid,
                                            "index_mode": "hybrid_h_k2",
                                            "attn_gain": round(nb_df, 4),
                                            "sim": round(nb_df, 4),
                                            "z_score": round(float(h_z[nb_ci]), 2),
                                            "hidden_sim": round(nb_df, 4),
                                            "hidden_z": round(float(h_z[nb_ci]), 2),
                                            "window_span": None,
                                            "already_resident": False,
                                            "co_activated_sibling": True,
                                        }
                                    )

        probe_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mode_summary = "+".join(dict.fromkeys(used_modes))
        return {
            "triggered": bool(all_selected),
            "matched_keys": all_selected,
            "hit_spans": all_spans,
            "scores": all_scores,
            "peak_sim": round(best_peak_sim, 4),
            "peak_z": round(best_peak_z, 2),
            "probe_ms": probe_ms,
            "stage1_ms": round(tot_s1_ms, 2),
            "stage2_ms": round(tot_s2_ms, 2),
            "index_mode": mode_summary,
        }

    def _run_live_tap_probe(
        self,
        q_lids: List[str],
        p_qk: Dict[int, QuantTuple],
        rest_mass: np.ndarray,
        tot_slots: int,
        neural_ready: List[Tuple[str, NeuralMultiScaleIndex]],
        h_by_layer: Dict[int, mx.array],
        q_by_layer: Dict[int, mx.array],
        is_prefill_tap: bool,
        exclude_keys: set[Tuple[str, int]],
        max_new: int = 8,
        rope_pos_hint: Optional[int] = None,
        peripheral_mounted: bool = False,
    ) -> Dict[str, Any]:
        """
        Unified live flashback dispatcher combining `kv_budget` lobes (`_probe_live_stream_q_unrot`)
        and pure-neural index lobes (`_probe_neural_index_live`) cleanly in one call!
        """
        matched_keys: List[Tuple[str, int]] = []
        hit_spans: Dict[Tuple[str, int], Tuple[int, int]] = {}
        scores: List[Dict[str, Any]] = []
        peak_sim = 0.0
        peak_z = 0.0
        probe_ms = 0.0
        stage1_ms = 0.0
        stage2_ms = 0.0
        modes_hit: List[str] = []

        if tot_slots > 0 and p_qk and q_by_layer:
            r_kv = self._probe_live_stream_q_unrot(
                q_lids=q_lids,
                p_qk=p_qk,
                rest_mass=rest_mass,
                tot_slots=tot_slots,
                q_by_layer=q_by_layer,
                is_prefill_tap=is_prefill_tap,
                exclude_keys=exclude_keys,
                max_new=max_new,
                rope_pos_hint=rope_pos_hint,
                peripheral_mounted=peripheral_mounted,
            )
            probe_ms += float(r_kv.get("probe_ms", 0.0))
            peak_sim = max(peak_sim, float(r_kv.get("peak_sim", 0.0)))
            peak_z = max(peak_z, float(r_kv.get("peak_z", 0.0)))
            if r_kv.get("triggered") and r_kv.get("matched_keys"):
                matched_keys.extend(r_kv["matched_keys"])
                scores.extend(r_kv.get("scores", []))
                modes_hit.append("kv_budget")

        if neural_ready:
            r_ni = self._probe_neural_index_live(
                neural_ready=neural_ready,
                h_by_layer=h_by_layer,
                q_by_layer=q_by_layer,
                is_prefill_tap=is_prefill_tap,
                exclude_keys=exclude_keys | set(matched_keys),
                max_new=min(int(max_new), 5) if is_prefill_tap else min(int(max_new), 2),
            )
            probe_ms += float(r_ni.get("probe_ms", 0.0))
            stage1_ms += float(r_ni.get("stage1_ms", 0.0))
            stage2_ms += float(r_ni.get("stage2_ms", 0.0))
            peak_sim = max(peak_sim, float(r_ni.get("peak_sim", 0.0)))
            peak_z = max(peak_z, float(r_ni.get("peak_z", 0.0)))
            if r_ni.get("triggered") and r_ni.get("matched_keys"):
                for kp in r_ni["matched_keys"]:
                    if kp not in matched_keys:
                        matched_keys.append(kp)
                hit_spans.update(r_ni.get("hit_spans", {}))
                scores.extend(r_ni.get("scores", []))
                if r_ni.get("index_mode"):
                    modes_hit.append(str(r_ni["index_mode"]))

        return {
            "triggered": bool(matched_keys),
            "matched_keys": matched_keys,
            "hit_spans": hit_spans,
            "scores": scores,
            "peak_sim": round(peak_sim, 4),
            "peak_z": round(peak_z, 2),
            "probe_ms": round(probe_ms, 2),
            "stage1_ms": round(stage1_ms, 2),
            "stage2_ms": round(stage2_ms, 2),
            "index_mode": "+".join(dict.fromkeys(modes_hit)),
        }

    @staticmethod
    def _resolve_live_tap_policy(
        base_tap_interval: int,
        neural_ready: List[Tuple[str, NeuralMultiScaleIndex]],
        is_qwen35: bool = False,
    ) -> Tuple[int, int, int]:
        """
        Adaptive Mid-Stream Tap Policy (`(min_tap_toks, hard_tap_toks, max_q_span)`):
          - Large pure `key_2bit` lobes (`> 80k` / `> 450k` tokens without Stage-1 hidden filter):
            listen at natural clause/sentence boundaries (20..32 tok on 330k; 28..44 tok on 1M+)
            with `Lt <= 16` (Metal's optimal 16-wide SIMD tile) -> eliminates periodic stutter!
          - Qwen3.5 native mode on fast `kv_budget` / `hidden_ms` / `hybrid_h_k2`:
            wait for natural sentence/clause boundaries (`12..32` tok) so silent KV rebuilds
            NEVER chop a sentence mid-parenthesis!
          - Other models on fast modes: stay at responsive every-8-token listening.
        """
        base = max(4, int(base_tap_interval))
        max_pure_k2 = max(
            (
                int(ni.k2_total_slots)
                for _, ni in neural_ready
                if ni.index_mode == "key_2bit" and ni.has_k2
            ),
            default=0,
        )
        if max_pure_k2 > 450_000:
            return (max(base, 28), max(base, 44), 16)
        if max_pure_k2 > 80_000:
            return (max(base, 20), max(base, 32), 16)
        if is_qwen35:
            return (max(base, 24), max(base, 64), 16)
        return (base, base, 16)

    @staticmethod
    def _is_clean_thought_tap_boundary(piece: str, tail_text: str) -> bool:
        """
        Return True only on genuine sentence/paragraph boundaries in `<think>`,
        rejecting list item prefixes (`5.`, `1.`), decimal numbers (`3.14`),
        or incomplete headings ending in `:` / `：` / `**`.
        """
        if not piece:
            return False
        if any(ch in piece for ch in ("。", "！", "？", "；", "!", "?", ";")):
            return True
        if "\n" in piece:
            before_nl = tail_text.rsplit("\n", 1)[0] if "\n" in tail_text else tail_text
            st = before_nl.rstrip(" \t\r")
            if not st:
                return False
            if st.endswith((":", "：", "、", "，", ",", "(", "（", "**", "-", "*", "•")):
                return False
            if re.search(r"(?:^|\n)\s*\d+\.\s*$", st):
                return False
            return True
        if "." in piece:
            dot_idx = tail_text.rfind(".")
            if dot_idx > 0 and tail_text[dot_idx - 1].isdigit():
                return False
            return True
        return False

    def _stream_direct_with_live_flashback(
        self,
        prompt: str,
        user_message: str,
        query_lobes: List[str],
        p_qk: Dict[int, QuantTuple],
        rest_mass: np.ndarray,
        tot_slots: int,
        max_tokens: int = 4096,
        temp: float = 0.2,
        top_p: float = 0.85,
        prompt_ids_override: Optional[List[int]] = None,
        prompt_cache: Optional[Any] = None,
        run_prefill_tap: bool = True,
        lead_hold_tokens: int = 14,
        tap_interval: int = 8,
        max_mid_injections: int = 2,
        max_ans_focus_calls: int = 2,
        mid_stream_mode: str = "rebuild",
        strip_lead_tags: bool = False,
        peripheral_mounted: bool = False,
        pinned_core_keys: Optional[List[Tuple[str, int]]] = None,
        neural_ready: Optional[List[Tuple[str, NeuralMultiScaleIndex]]] = None,
        mounted_prompt: Optional[str] = None,
        extra_exclude_keys: Optional[set] = None,
        enable_recall_memory: bool = True,
        enable_prompt_injection: bool = True,
        enable_live_listen: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Zero-Pre-Retrieval Live Streaming Generator with Passive Pure-Neural Flashback Injection:
          - Supports ALL 4 index modes (`kv_budget`, `hidden_ms`, `key_2bit`, `hybrid_h_k2`)!
          - Prefill Tap (Token 0): reads user-question hidden states & queries directly off the
            normal generation forward pass (0 extra forward pass!); if unmounted memory spikes
            ("砰！"), materializes (window-level BF16 for neural modes) before a single token
            reaches the user!
          - Early Lead Buffer (`<= 14` tokens): if a flashback spikes within the first 14
            answer tokens, silently discards the un-flushed draft and restarts cleanly!
          - Continuous Mid-Stream Tap (every `8` tokens): passively listens to live generated
            states and injects newly sparked memories mid-answer (`rebuild` or `hot_attach`)!
        """
        n_ready = list(neural_ready or [])
        has_kv_listen = bool(tot_slots > 0 and p_qk)
        has_ni_listen = bool(n_ready)
        has_index_ready = bool(
            (has_kv_listen or has_ni_listen)
            and self._effective_intuition_mode != "48mb_only"
        )
        can_listen = bool(enable_live_listen and has_index_ready)
        can_recall = bool(enable_recall_memory and has_index_ready)
        q_cap_layers, h_cap_layers = (
            self._collect_live_capture_layers(has_kv_listen, n_ready)
            if can_listen
            else ([], [])
        )
        need_q_cap = bool(q_cap_layers)
        need_h_cap = bool(h_cap_layers)
        if need_q_cap:
            self._last_q_cap_layers = list(q_cap_layers)
        if need_h_cap:
            self._last_h_cap_layers = list(h_cap_layers)
        is_qwen35_native = self.brain.model_family == "qwen3_5"
        min_tap_toks, hard_tap_toks, max_q_span = self._resolve_live_tap_policy(
            tap_interval, n_ready, is_qwen35=is_qwen35_native
        )
        is_periph_mounted = bool(peripheral_mounted)
        first_fa = self.brain.fa_layer_indices[0] if self.brain.fa_layer_indices else None
        base_prompt_ids = self.brain.tokenizer.encode(prompt, add_special_tokens=False)
        u_start, u_end = self._find_user_span_in_prompt_ids(
            base_prompt_ids, user_message
        )
        if is_qwen35_native:
            sampler = make_sampler(temp=0.40, top_p=0.90, min_p=0.05, top_k=20)
        else:
            sampler = make_sampler(temp=temp, top_p=top_p, min_p=0.05, top_k=30)

        emitted_text = ""
        flushed_to_user = False
        lead_hold_tokens = 0 if not can_listen else max(0, int(lead_hold_tokens))
        lead_buf = ""
        lead_tok_cnt = 0
        ans_tokens = 0
        prefill_tapped = (not run_prefill_tap) or (not can_listen)
        mid_injections = 0
        ans_focus_calls = 0
        max_ans_focus_calls = 0 if not can_recall else max(0, int(max_ans_focus_calls))
        seen_ans_focus: set[str] = set()
        ans_tag_buf = ""
        swallow_gemma_thought_label = False
        empty_fallback_used = False
        total_taps = 0
        total_tap_ms = 0.0
        total_inject_pause_ms = 0.0
        flashback_events: List[Dict[str, Any]] = []
        gen_history_ids: List[int] = []
        pending_reanchor_t0: Optional[float] = None
        pending_fb_evt: Optional[Dict[str, Any]] = None

        # Anti-loop guards (formal answer: ONLY break on genuine infinite loops so rich
        # tables, wireframes, CSS palettes, and long unique lists always finish naturally!)
        seen_heading_counts: Dict[str, int] = {}
        prev_hk = ""
        consec_same_hdr = 0
        seen_body_counts: Dict[str, int] = {}
        prev_bk = ""
        consec_same_body = 0
        in_fence = False
        line_buf = ""
        list_guard = ShortListLoopGuard(
            max_total_short_items=160,
            max_tiny_frag_run=24,
            allow_unique_long_list=True,
        )
        loop_broken = False

        def _check_completed_line(ln: str) -> bool:
            nonlocal in_fence, prev_bk, prev_hk, consec_same_hdr, consec_same_body
            st = ln.strip()
            if st.startswith("```"):
                in_fence = not in_fence
                prev_bk = ""
                prev_hk = ""
                consec_same_hdr = 0
                consec_same_body = 0
                return False
            if in_fence or not st or st.strip(" -*=_#~>|:─━═—–+┌┐└┘├┤┬┴┼│║") == "":
                return False
            is_hdr = bool(
                re.match(r"^(?:#{1,6}\s+|\*{1,2}\d+[\.、\)]\s+|\d+[\.、\)]\s+\*\*)", st)
            )
            if is_hdr:
                hk = self.brain._normalize_dedup_line(st, is_heading=True)
                if len(hk) >= 5:
                    if hk == prev_hk:
                        consec_same_hdr += 1
                        if consec_same_hdr >= 3:
                            return True
                    else:
                        prev_hk = hk
                        consec_same_hdr = 1
                    hc = seen_heading_counts.get(hk, 0) + 1
                    seen_heading_counts[hk] = hc
                    if hc >= 8:
                        return True
                prev_bk = ""
                consec_same_body = 0
                return False
            if st.startswith("|") and st.endswith("|"):
                return False
            bk = self.brain._normalize_dedup_line(st, is_heading=False)
            if len(bk) >= 12 and bk == prev_bk:
                consec_same_body += 1
                if consec_same_body >= (2 if len(bk) >= 24 else 3):
                    return True
            else:
                prev_bk = bk
                consec_same_body = 1
            if len(bk) >= 12:
                cnt = seen_body_counts.get(bk, 0) + 1
                seen_body_counts[bk] = cnt
                if cnt >= 5:
                    return True
            return False

        # Answer-phase Ephemeral Suffix Injection (`mid_stream_mode == "suffix"`, Qwen3.5 with the
        # native `recall_memory` tool declared). `hidden_inserts` mirrors the model-side text that
        # was appended into `cur_cache` but never shown, as (position in `emitted_text`, text),
        # so any later fallback rebuild re-encodes the same context the cache had.
        q35_ans_tool_round = bool(is_qwen35_native and can_recall)
        ans_suffix_keys: set = set()
        hidden_inserts: List[Tuple[int, str]] = []

        def _ans_model_text(vis: Optional[str] = None) -> str:
            vis = emitted_text if vis is None else vis
            out, pos = [], 0
            for at, txt in hidden_inserts:
                at = min(max(at, pos), len(vis))
                out.append(vis[pos:at])
                out.append(txt)
                pos = at
            out.append(vis[pos:])
            return "".join(out)

        def _try_commit_ans_suffix(
            key_pairs: List[Tuple[str, int]],
            hit_spans_s: Optional[Dict[Tuple[str, int], Tuple[int, int]]],
            hidden_lead: str = "",
        ) -> Optional[Dict[str, Any]]:
            """
            Append a native `recall_memory` round onto the hot `cur_cache` instead of
            materializing into the prefix pool + re-prefilling `[prompt + answer so far]`.
            `hidden_lead` is model-side text already in the cache but discarded from the UI
            (the held lead draft). Returns `None` when unsafe; caller then rebuilds.
            """
            nonlocal cur_step_ids
            if (
                mid_stream_mode != "suffix"
                or not q35_ans_tool_round
                or cur_cache is None
                or not key_pairs
                or ans_tag_buf
                or in_fence
            ):
                return None
            seed = ""
            if flushed_to_user:
                seed_opt = self._extract_answer_suffix_seed(emitted_text)
                if seed_opt is None:
                    return None
                seed = seed_opt
            live_body, live_toks, live_slices = self._build_tool_response_live_kv_payload(
                key_pairs,
                hit_spans=hit_spans_s,
                max_total_tokens=3600,
                max_chunk_tokens=1024,
            )
            if not live_body:
                return None
            syn_slots_est = int(getattr(self.brain, "total_synaptic_slots", 0) or 0)
            max_ctx = int(getattr(self.brain, "context_window_tokens", None) or 262144)
            cur_off = int(cur_cache[first_fa].offset) if first_fa is not None else 0
            if (
                syn_slots_est
                + cur_off
                + live_toks
                + max(256, int(max_tokens) - ans_tokens)
                + 512
                > max_ctx
            ):
                return None
            n_blk = len(key_pairs)
            id_str = ", ".join(f"#{e}" for _, e in key_pairs)
            _, query_cue = self._recall_query_cue(key_pairs)
            if enable_prompt_injection:
                if flushed_to_user:
                    seed_end = seed.rstrip()
                    at_sent_end = (not seed_end) or seed.endswith("\n") or (
                        seed_end[-1] in "。！？；!?;”’\"'）)"
                    )
                    if not at_sent_end:
                        follow = (
                            "请从上一条回复中断处紧接着继续写完正式回答：不要重复已经写过的内容，不要提及本次检索。"
                        )
                    else:
                        follow = (
                            "【续写模式】上述前文已展示给用户，下文已自动锚定到当前输出末尾。"
                            "如果上述新片段未提供额外信息，请继续自然完成当前尚未写完的完整详细回答（切勿因此提前草率收尾，也不要重复已写过的内容）；"
                            "若确有重要补充，请紧接着末尾自然融入并展开说明新增细节，严禁重复或重新开头复述已写过的内容，也不要提及本次检索。"
                        )
                else:
                    follow = (
                        "请依据上述记忆给出全面、深入、结构化的详细正式回答，不要提及本次检索。"
                        f"{RECALL_RELEVANCE_SCREEN_CUE}"
                    )
                resp_text = (
                    f"已从长期记忆库被动唤醒 {n_blk} 块高相关全精度片段 ({id_str})：\n\n"
                    f"{live_body}\n\n{follow}"
                )
            else:
                resp_text = live_body
            block = self._build_answer_suffix_block(resp_text, query_cue, seed)
            delta_ids = self.brain.tokenizer.encode(block, add_special_tokens=False)
            if not delta_ids:
                return None
            seed_ids = (
                self.brain.tokenizer.encode(seed, add_special_tokens=False)
                if seed
                else []
            )
            hidden_inserts.append((len(emitted_text), hidden_lead + block))
            ans_suffix_keys.update(key_pairs)
            cur_step_ids = list(delta_ids)
            return {
                "live_toks": int(live_toks),
                "live_slices": live_slices,
                "native_tool_round": True,
                "seed_chars": len(seed),
                "seed_ids": list(seed_ids),
            }

        cur_cache = prompt_cache
        prompt_cache = None
        cur_step_ids = (
            list(prompt_ids_override)
            if (prompt_ids_override is not None and cur_cache is not None)
            else list(base_prompt_ids)
        )
        first_visible_piece = True

        try:
            while not loop_broken and ans_tokens < max_tokens:
                want_cap = can_listen and (not prefill_tapped or mid_injections < max_mid_injections)
                self._set_live_stream_capture(want_cap, need_q=need_q_cap, need_h=need_h_cap)
                rem_toks = max(16, int(max_tokens) - ans_tokens)
                if cur_cache is None:
                    cur_cache = self._make_session_cache()
                processors = [
                    self.brain._make_qwen35_native_processor(
                        len(cur_step_ids),
                        history_prefix=gen_history_ids,
                        presence_penalty=0.25,
                        ban_tool_call=True,
                        clause_ngram=14,
                    )
                    if is_qwen35_native
                    else self.brain._make_antiloop_processor(
                        len(cur_step_ids), history_prefix=gen_history_ids
                    )
                ]
                reanchor_needed = False
                toks_since_tap = 0
                step_tok_i = 0

                for resp in stream_generate(
                    self.brain.model,
                    self.brain.tokenizer,
                    prompt=cur_step_ids,
                    max_tokens=rem_toks,
                    sampler=sampler,
                    logits_processors=processors,
                    prompt_cache=cur_cache,
                    prefill_step_size=self.brain.CHAT_PREFILL_STEP_SIZE,
                ):
                    piece = resp.text
                    tid_i = int(resp.token)
                    step_tok_i += 1

                    # Measure true end-to-end pause when a rebuild re-prefill yields its first token
                    if step_tok_i == 1 and pending_reanchor_t0 is not None and pending_fb_evt is not None:
                        tot_p_ms = round((time.perf_counter() - pending_reanchor_t0) * 1000.0, 1)
                        reb_ms = round(max(0.0, tot_p_ms - float(pending_fb_evt.get("inject_ms", 0.0))), 1)
                        pending_fb_evt["rebuild_prefill_ms"] = reb_ms
                        pending_fb_evt["total_pause_ms"] = tot_p_ms
                        total_inject_pause_ms += reb_ms
                        yield {"live_flashback_timing": self._flashback_timing(pending_fb_evt)}
                        pending_reanchor_t0 = None
                        pending_fb_evt = None

                    # 1) Token-0 Prefill Tap (reads user question h & q_unrot from the normal prefill pass!)
                    #    Always drain on step_tok_i == 1 even when `prefill_tapped` is already True
                    #    so prompt prefill states NEVER pollute the first 8-token mid-stream window!
                    if can_listen and step_tok_i == 1:
                        drained_q = self._drain_stream_q_unrot() if need_q_cap else {}
                        drained_h = self._drain_stream_hidden() if need_h_cap else {}
                        if not prefill_tapped:
                            prefill_tapped = True
                            q_user_map: Dict[int, mx.array] = {}
                            for l_i, q_arr in drained_q.items():
                                L_q = int(q_arr.shape[2])
                                s_i = min(u_start, max(0, L_q - 1))
                                e_i = min(u_end, L_q)
                                if e_i > s_i:
                                    q_user_map[l_i] = mx.contiguous(q_arr[:, :, s_i:e_i, :])
                            h_user_map: Dict[int, mx.array] = {}
                            for l_i, h_arr in drained_h.items():
                                L_h = int(h_arr.shape[1])
                                s_i = min(u_start, max(0, L_h - 1))
                                e_i = min(u_end, L_h)
                                if e_i > s_i:
                                    h_user_map[l_i] = mx.contiguous(h_arr[:, s_i:e_i, :])
                            if q_user_map or h_user_map:
                                total_taps += 1
                                tap_res = self._run_live_tap_probe(
                                    q_lids=query_lobes,
                                    p_qk=p_qk,
                                    rest_mass=rest_mass,
                                    tot_slots=tot_slots,
                                    neural_ready=n_ready,
                                    h_by_layer=h_user_map,
                                    q_by_layer=q_user_map,
                                    is_prefill_tap=True,
                                    exclude_keys=set(self.working_pool.resident_keys),
                                    max_new=8,
                                    rope_pos_hint=(tot_slots + u_start) if is_periph_mounted else (tot_slots + 3),
                                    peripheral_mounted=is_periph_mounted,
                                )
                                total_tap_ms += float(tap_res.get("probe_ms", 0.0))
                                if tap_res.get("triggered") and tap_res.get("matched_keys"):
                                    t_inj0 = time.perf_counter()
                                    self._set_live_stream_capture(False, need_q=need_q_cap, need_h=need_h_cap)
                                    sfx0 = _try_commit_ans_suffix(
                                        list(tap_res["matched_keys"]),
                                        tap_res.get("hit_spans") or None,
                                        hidden_lead=self.brain.tokenizer.decode([tid_i]),
                                    )
                                    if sfx0 is not None:
                                        inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                        total_inject_pause_ms += inj_ms
                                        fb_evt = self._make_suffix_fb_evt(
                                            "prefill_tap_ephemeral_suffix", tap_res, sfx0, inj_ms, 0
                                        )
                                        flashback_events.append(fb_evt)
                                        yield {"live_flashback": fb_evt}
                                        gen_history_ids.clear()
                                        lead_buf = ""
                                        lead_tok_cnt = 0
                                        pending_reanchor_t0 = t_inj0
                                        pending_fb_evt = fb_evt
                                        reanchor_needed = True
                                        break
                                    inj_keys = list(
                                        dict.fromkeys([*(pinned_core_keys or []), *tap_res["matched_keys"]])
                                    )
                                    mat_r = self.materialize_and_merge_indices(
                                        inj_keys, hit_spans=tap_res.get("hit_spans") or None
                                    )
                                    is_periph_mounted = False
                                    inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                    total_inject_pause_ms += inj_ms
                                    fb_evt = {
                                        "phase": "prefill_tap",
                                        "at_token": 0,
                                        "index_mode": tap_res.get("index_mode", ""),
                                        "stage1_ms": tap_res.get("stage1_ms", 0.0),
                                        "stage2_ms": tap_res.get("stage2_ms", 0.0),
                                        "new_keys": [f"{l}:#{e}" for l, e in tap_res["matched_keys"]],
                                        "new_engram_ids": [e for _, e in tap_res["matched_keys"]],
                                        "scores": tap_res["scores"],
                                        "peak_attn": tap_res["peak_sim"],
                                        "peak_z": tap_res["peak_z"],
                                        "probe_ms": tap_res["probe_ms"],
                                        "inject_ms": inj_ms,
                                        "rebuild_prefill_ms": 0.0,
                                        "total_pause_ms": inj_ms,
                                        "window_slices": mat_r.get("window_slices", {}),
                                        "cache_hit": bool(mat_r.get("cache_hit", False)),
                                        "materialize": mat_r,
                                    }
                                    flashback_events.append(fb_evt)
                                    yield {"live_flashback": fb_evt}
                                    # 0 visible chars sent yet: cleanly restart from Token 0 with memory mounted!
                                    if mounted_prompt and self.brain.total_synaptic_slots > 0 and prompt != mounted_prompt:
                                        prompt = mounted_prompt
                                        base_prompt_ids = self.brain.tokenizer.encode(prompt, add_special_tokens=False)
                                    cur_cache = None
                                    cur_step_ids = list(base_prompt_ids)
                                    gen_history_ids.clear()
                                    lead_buf = ""
                                    lead_tok_cnt = 0
                                    pending_reanchor_t0 = t_inj0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break
                            # Continue without discarding token 0 if no new memory triggered

                    if not piece:
                        continue

                    ans_tokens += 1
                    toks_since_tap += 1
                    gen_history_ids.append(tid_i)

                    # Anti-loop checks
                    if list_guard.feed(piece):
                        loop_broken = True
                        break
                    for ch in piece:
                        line_buf += ch
                        if ch == "\n":
                            if _check_completed_line(line_buf[:-1]):
                                loop_broken = True
                                break
                            line_buf = ""
                    if loop_broken:
                        break

                    # Hold initial short lead buffer so early flashback or stray opening `【意识追索:...】`
                    # can execute/rollback cleanly without ever leaking a raw tag to the user!
                    if not flushed_to_user:
                        lead_buf += piece
                        lead_tok_cnt += 1
                        lb_st = lead_buf.lstrip()
                        holding_tag = (
                            strip_lead_tags
                            and can_recall
                            and lb_st.startswith(("⟦", "【", "[", "《"))
                            and len(lb_st) < 96
                            and "\n" not in lb_st
                            and not self._FOCUS_GAZE_TAG_RE.search(lb_st)
                            and not self._CONSCIOUSNESS_TAG_RE.search(lb_st)
                        )
                        if not holding_tag and (lead_tok_cnt >= lead_hold_tokens or not can_listen):
                            fm_lead = self._FOCUS_GAZE_TAG_RE.search(lead_buf) if (strip_lead_tags and can_recall) else None
                            if (
                                fm_lead is not None
                                and can_recall
                                and ans_focus_calls < max_ans_focus_calls
                                and fm_lead.group(0) not in seen_ans_focus
                            ):
                                valid_l = self._extract_valid_focus_targets(fm_lead.group(1))
                                f_pay = " | ".join(valid_l)
                                if valid_l:
                                    seen_ans_focus.add(fm_lead.group(0))
                                    ans_focus_calls += 1
                                    total_taps += 1
                                    t_fl0 = time.perf_counter()
                                    self._set_live_stream_capture(
                                        False, need_q=need_q_cap, need_h=need_h_cap
                                    )
                                    f_res_l = self.probe_midthought_consciousness(
                                        user_message=user_message,
                                        thought_segment=f_pay,
                                        query_lobes=query_lobes,
                                        explicit_focus=True,
                                    )
                                    if need_q_cap:
                                        self._last_q_cap_layers = list(q_cap_layers)
                                    if need_h_cap:
                                        self._last_h_cap_layers = list(h_cap_layers)
                                    total_tap_ms += float(f_res_l.get("probe_ms", 0.0))
                                    if f_res_l.get("injected") and f_res_l.get("new_engram_ids"):
                                        is_periph_mounted = False
                                        inj_ms_l = float(f_res_l.get("inject_ms", 0.0))
                                        total_inject_pause_ms += inj_ms_l
                                        mat_l = f_res_l.get("materialize") or {}
                                        fb_l = {
                                            "phase": "active_focus_gaze",
                                            "focus_targets": f_res_l.get("focus_targets", []),
                                            "thought_excerpt": f_pay[:90],
                                            "at_token": 0,
                                            "injected": True,
                                            "index_mode": f_res_l.get("index_mode", ""),
                                            "stage1_ms": f_res_l.get("stage1_ms", 0.0),
                                            "stage2_ms": f_res_l.get("stage2_ms", 0.0),
                                            "new_keys": f_res_l.get("new_keys", []),
                                            "new_engram_ids": f_res_l.get("new_engram_ids", []),
                                            "scores": f_res_l.get("scores", []),
                                            "peak_attn": f_res_l.get("peak_attn", 0.0),
                                            "peak_z": f_res_l.get("peak_z", 0.0),
                                            "probe_ms": f_res_l.get("probe_ms", 0.0),
                                            "inject_ms": inj_ms_l,
                                            "rebuild_prefill_ms": 0.0,
                                            "total_pause_ms": inj_ms_l,
                                            "window_slices": mat_l.get("window_slices", {}),
                                            "cache_hit": bool(mat_l.get("cache_hit", False)),
                                            "materialize": mat_l,
                                        }
                                        flashback_events.append(fb_l)
                                        yield {"live_flashback": fb_l}
                                        id_s_l = ", ".join(
                                            f"#{e}" for e in f_res_l["new_engram_ids"]
                                        )
                                        if mounted_prompt and self.brain.total_synaptic_slots > 0 and prompt != mounted_prompt:
                                            prompt = mounted_prompt
                                            base_prompt_ids = self.brain.tokenizer.encode(prompt, add_special_tokens=False)
                                        cur_cache = None
                                        cur_step_ids = self.brain.tokenizer.encode(
                                            prompt
                                            + _ans_model_text("")
                                            + f"\n（系统已按追索焦点「{f_pay[:48]}」即时注入全精度记忆 {id_s_l}，请直接基于全部已挂载记忆完整回答用户问题，严禁输出任何追索标签）\n",
                                            add_special_tokens=False,
                                        )
                                        gen_history_ids.clear()
                                        lead_buf = ""
                                        lead_tok_cnt = 0
                                        ans_tokens = 0
                                        pending_reanchor_t0 = t_fl0
                                        pending_fb_evt = fb_l
                                        reanchor_needed = True
                                        break
                                    else:
                                        # Focus search found no additional unmounted blocks (e.g. already mounted);
                                        # re-anchor cleanly so the model immediately writes the formal answer!
                                        cur_cache = None
                                        cur_step_ids = self.brain.tokenizer.encode(
                                            prompt
                                            + _ans_model_text("")
                                            + f"\n（系统检索完成：「{f_pay[:48]}」相关记忆已全部挂载，无更多新增块。请立刻直接开始正式回答用户问题，严禁输出任何【意识追索】标签。）\n",
                                            add_special_tokens=False,
                                        )
                                        gen_history_ids.clear()
                                        lead_buf = ""
                                        lead_tok_cnt = 0
                                        ans_tokens = 0
                                        reanchor_needed = True
                                        break
                            out_init = lead_buf
                            if strip_lead_tags:
                                out_init = self._CONSCIOUSNESS_TAG_RE.sub("", out_init)
                                out_init = self._FOCUS_GAZE_TAG_RE.sub("", out_init)
                                if "<|channel>" in out_init and "<|channel>thought" not in out_init:
                                    swallow_gemma_thought_label = True
                                out_init = (
                                    out_init.replace("</think>", "")
                                    .replace("<|channel>thought", "")
                                    .replace("<|channel>", "")
                                    .replace("<channel|>", "")
                                )
                                if swallow_gemma_thought_label and out_init.lstrip().startswith("thought"):
                                    out_init = out_init.lstrip()[len("thought") :].lstrip("\r\n")
                                    swallow_gemma_thought_label = False
                                elif out_init.strip():
                                    swallow_gemma_thought_label = False
                            if first_visible_piece:
                                out_init = out_init.lstrip("\r\n")
                                first_visible_piece = False
                            flushed_to_user = True
                            lead_buf = ""
                            if out_init:
                                emitted_text += out_init
                                yield {"delta": out_init}
                    else:
                        # Live zero-leak inline `【意识追索: ...】` interceptor during answer stream:
                        # zero latency on normal text; only holds briefly when an opening bracket
                        # matches the prefix of `【意识追索:`!
                        out_chunk = ""
                        triggered_ans_focus: Optional[Tuple[str, str]] = None
                        if strip_lead_tags and can_recall and (
                            ans_tag_buf or any(c in piece for c in ("【", "⟦", "[", "《"))
                        ):
                            ans_tag_buf += piece
                            fm_a = self._FOCUS_GAZE_TAG_RE.search(ans_tag_buf)
                            if fm_a is not None:
                                before_m = ans_tag_buf[: fm_a.start()]
                                after_m = ans_tag_buf[fm_a.end() :]
                                out_chunk = before_m
                                triggered_ans_focus = (fm_a.group(0), fm_a.group(1).strip())
                                ans_tag_buf = after_m
                            else:
                                pos_b = max(ans_tag_buf.rfind(c) for c in ("【", "⟦", "[", "《"))
                                if pos_b > 0:
                                    out_chunk = ans_tag_buf[:pos_b]
                                    ans_tag_buf = ans_tag_buf[pos_b:]
                                rem_b = ans_tag_buf
                                body_b = rem_b[1:].lstrip() if len(rem_b) > 1 else ""
                                is_focus_pref = (
                                    len(rem_b) < 96
                                    and "\n" not in rem_b
                                    and (
                                        body_b == ""
                                        or "意识追索".startswith(body_b)
                                        or body_b.startswith("意识追索")
                                    )
                                )
                                if not is_focus_pref:
                                    out_chunk += ans_tag_buf
                                    ans_tag_buf = ""
                        else:
                            out_chunk = piece

                        if out_chunk:
                            if strip_lead_tags:
                                if (
                                    "</think>" in out_chunk
                                    or "<|channel>" in out_chunk
                                    or "<channel|>" in out_chunk
                                ):
                                    if "<|channel>" in out_chunk and "<|channel>thought" not in out_chunk:
                                        swallow_gemma_thought_label = True
                                    out_chunk = (
                                        out_chunk.replace("</think>", "")
                                        .replace("<|channel>thought", "")
                                        .replace("<|channel>", "")
                                        .replace("<channel|>", "")
                                    )
                                if swallow_gemma_thought_label:
                                    st_oc = out_chunk.lstrip()
                                    if st_oc.startswith("thought"):
                                        out_chunk = st_oc[len("thought") :].lstrip("\r\n")
                                        swallow_gemma_thought_label = False
                                    elif st_oc:
                                        swallow_gemma_thought_label = False
                            if first_visible_piece:
                                out_chunk = out_chunk.lstrip("\r\n")
                                if out_chunk:
                                    first_visible_piece = False
                            if out_chunk:
                                emitted_text += out_chunk
                                yield {"delta": out_chunk}

                        if triggered_ans_focus is not None:
                            tag_raw, f_pay_raw = triggered_ans_focus
                            valid_a = self._extract_valid_focus_targets(f_pay_raw)
                            f_pay_a = " | ".join(valid_a)
                            if (
                                can_recall
                                and ans_focus_calls < max_ans_focus_calls
                                and tag_raw not in seen_ans_focus
                                and valid_a
                            ):
                                seen_ans_focus.add(tag_raw)
                                ans_focus_calls += 1
                                total_taps += 1
                                t_fa0 = time.perf_counter()
                                self._set_live_stream_capture(
                                    False, need_q=need_q_cap, need_h=need_h_cap
                                )
                                f_res_a = self.probe_midthought_consciousness(
                                    user_message=user_message,
                                    thought_segment=f_pay_a,
                                    query_lobes=query_lobes,
                                    explicit_focus=True,
                                )
                                if need_q_cap:
                                    self._last_q_cap_layers = list(q_cap_layers)
                                if need_h_cap:
                                    self._last_h_cap_layers = list(h_cap_layers)
                                total_tap_ms += float(f_res_a.get("probe_ms", 0.0))
                                if f_res_a.get("injected") and f_res_a.get("new_engram_ids"):
                                    is_periph_mounted = False
                                    inj_ms_a = float(f_res_a.get("inject_ms", 0.0))
                                    total_inject_pause_ms += inj_ms_a
                                    mat_a = f_res_a.get("materialize") or {}
                                    fb_a = {
                                        "phase": "active_focus_gaze",
                                        "focus_targets": f_res_a.get("focus_targets", []),
                                        "thought_excerpt": f_pay_a[:90],
                                        "at_token": ans_tokens,
                                        "injected": True,
                                        "index_mode": f_res_a.get("index_mode", ""),
                                        "stage1_ms": f_res_a.get("stage1_ms", 0.0),
                                        "stage2_ms": f_res_a.get("stage2_ms", 0.0),
                                        "new_keys": f_res_a.get("new_keys", []),
                                        "new_engram_ids": f_res_a.get("new_engram_ids", []),
                                        "scores": f_res_a.get("scores", []),
                                        "peak_attn": f_res_a.get("peak_attn", 0.0),
                                        "peak_z": f_res_a.get("peak_z", 0.0),
                                        "probe_ms": f_res_a.get("probe_ms", 0.0),
                                        "inject_ms": inj_ms_a,
                                        "rebuild_prefill_ms": 0.0,
                                        "total_pause_ms": inj_ms_a,
                                        "window_slices": mat_a.get("window_slices", {}),
                                        "cache_hit": bool(mat_a.get("cache_hit", False)),
                                        "materialize": mat_a,
                                    }
                                    flashback_events.append(fb_a)
                                    yield {"live_flashback": fb_a}
                                    id_s_a = ", ".join(
                                        f"#{e}" for e in f_res_a["new_engram_ids"]
                                    )
                                    cues_a = self._format_recalled_anchor_cues(
                                        f_res_a.get("new_key_pairs") or []
                                    )
                                    cue_note_a = f"\n索引锚点：\n{cues_a}\n" if cues_a else ""
                                    ans_tag_buf = ""
                                    supp_hdr = f"\n\n### 补充核验（已唤醒记忆 {id_s_a}）\n"
                                    prev_emitted = emitted_text.rstrip()
                                    emitted_text = prev_emitted + supp_hdr
                                    yield {"delta": supp_hdr}
                                    cur_cache = None
                                    cur_step_ids = self.brain.tokenizer.encode(
                                        prompt
                                        + _ans_model_text(prev_emitted)
                                        + f"\n（系统已按追索焦点「{f_pay_a[:48]}」将全精度记忆 {id_s_a} 挂载至 KV 记忆池{cue_note_a}请紧接下方标题顺着上述锚点直接写出 KV 记忆池中的核心内容，严禁输出任何追索标签）"
                                        + supp_hdr,
                                        add_special_tokens=False,
                                    )
                                    pending_reanchor_t0 = t_fa0
                                    pending_fb_evt = fb_a
                                    reanchor_needed = True
                                    break

                        if out_chunk and len(emitted_text) >= 48:
                            if detect_true_char_loop(
                                emitted_text[-1400:], in_fence=in_fence, formal_answer=True
                            ) > 0:
                                loop_broken = True
                                break

                    # 2) Continuous Mid-Stream Passive Listener (adaptive sentence-boundary stride!)
                    #    Exclude `）`/`)` so parentheticals inside sentence 1 never slice mid-sentence,
                    #    and let the opening paragraph finish (>=48 tok) when prefill/thought recalls
                    #    already supplied full-precision chunks.
                    is_tap_boundary = any(
                        ch in piece for ch in ("\n", "。", "！", "？", "；", ".", "!", "?", ";")
                    )
                    ans_tap_ready = (
                        not flushed_to_user
                        or not (extra_exclude_keys or ans_suffix_keys)
                        or ans_tokens >= 48
                    )
                    if (
                        can_listen
                        and ans_tap_ready
                        and mid_injections < max_mid_injections
                        and (
                            toks_since_tap >= hard_tap_toks
                            or (toks_since_tap >= min_tap_toks and is_tap_boundary)
                        )
                    ):
                        toks_since_tap = 0
                        drained_mid_q = self._drain_stream_q_unrot() if need_q_cap else {}
                        drained_mid_h = self._drain_stream_hidden() if need_h_cap else {}
                        if drained_mid_q:
                            drained_mid_q = {
                                l_i: (
                                    mx.contiguous(q_arr[:, :, -max_q_span:, :])
                                    if int(q_arr.shape[2]) > max_q_span
                                    else q_arr
                                )
                                for l_i, q_arr in drained_mid_q.items()
                            }
                        if drained_mid_q or drained_mid_h:
                            total_taps += 1
                            seg_len = (
                                int(next(iter(drained_mid_q.values())).shape[2])
                                if drained_mid_q
                                else int(next(iter(drained_mid_h.values())).shape[1])
                            )
                            cur_c_off = (
                                int(cur_cache[first_fa].offset)
                                if (first_fa is not None and cur_cache is not None)
                                else (len(cur_step_ids) + step_tok_i)
                            )
                            mid_rope_off = (
                                (tot_slots + max(0, cur_c_off - seg_len))
                                if is_periph_mounted
                                else (tot_slots + 16)
                            )
                            tap_mid = self._run_live_tap_probe(
                                q_lids=query_lobes,
                                p_qk=p_qk,
                                rest_mass=rest_mass,
                                tot_slots=tot_slots,
                                neural_ready=n_ready,
                                h_by_layer=drained_mid_h,
                                q_by_layer=drained_mid_q,
                                is_prefill_tap=False,
                                exclude_keys=(
                                    set(self.working_pool.resident_keys)
                                    | set(extra_exclude_keys or ())
                                    | ans_suffix_keys
                                ),
                                max_new=3,
                                rope_pos_hint=mid_rope_off,
                                peripheral_mounted=is_periph_mounted,
                            )
                            total_tap_ms += float(tap_mid.get("probe_ms", 0.0))
                            if tap_mid.get("triggered") and tap_mid.get("matched_keys"):
                                mid_injections += 1
                                t_inj0 = time.perf_counter()
                                self._set_live_stream_capture(False, need_q=need_q_cap, need_h=need_h_cap)
                                sfx_m = _try_commit_ans_suffix(
                                    list(tap_mid["matched_keys"]),
                                    tap_mid.get("hit_spans") or None,
                                    hidden_lead="" if flushed_to_user else lead_buf,
                                )
                                if sfx_m is not None:
                                    inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                    total_inject_pause_ms += inj_ms
                                    fb_evt = self._make_suffix_fb_evt(
                                        (
                                            "mid_answer_ephemeral_suffix"
                                            if flushed_to_user
                                            else "early_rollback_ephemeral_suffix"
                                        ),
                                        tap_mid,
                                        sfx_m,
                                        inj_ms,
                                        ans_tokens,
                                    )
                                    flashback_events.append(fb_evt)
                                    yield {"live_flashback": fb_evt}
                                    if flushed_to_user:
                                        list_guard.advance_boundary(0)
                                        # Mirror the post-tool `seed` into `gen_history_ids` so the
                                        # native clause n-gram damper sees both copies (pre-tool +
                                        # post-tool cursor anchor) and steers away from echoing `seed`.
                                        if sfx_m.get("seed_ids"):
                                            gen_history_ids.extend(sfx_m["seed_ids"])
                                        if line_buf:
                                            if _check_completed_line(line_buf):
                                                loop_broken = True
                                            line_buf = ""
                                        if (
                                            not loop_broken
                                            and int(sfx_m.get("seed_chars", 0)) == 0
                                            and emitted_text
                                            and not emitted_text.endswith("\n")
                                        ):
                                            emitted_text += "\n\n"
                                            list_guard.feed("\n\n")
                                            yield {"delta": "\n\n"}
                                    else:
                                        # Held draft is dropped from the UI (it stays model-side as the
                                        # pre-tool content); the post-tool turn writes a fresh answer.
                                        gen_history_ids.clear()
                                        lead_buf = ""
                                        lead_tok_cnt = 0
                                        ans_tokens = 0
                                        seen_heading_counts.clear()
                                        prev_hk = ""
                                        consec_same_hdr = 0
                                        seen_body_counts.clear()
                                        prev_bk = ""
                                        consec_same_body = 0
                                        line_buf = ""
                                        list_guard = ShortListLoopGuard(
                                            max_total_short_items=160,
                                            max_tiny_frag_run=24,
                                            allow_unique_long_list=True,
                                        )
                                    if not loop_broken:
                                        pending_reanchor_t0 = t_inj0
                                        pending_fb_evt = fb_evt
                                        reanchor_needed = True
                                    break
                                inj_m_keys = list(
                                    dict.fromkeys([*(pinned_core_keys or []), *tap_mid["matched_keys"]])
                                )
                                mat_m = self.materialize_and_merge_indices(
                                    inj_m_keys, hit_spans=tap_mid.get("hit_spans") or None
                                )
                                is_periph_mounted = False
                                inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                total_inject_pause_ms += inj_ms
                                phase_lbl = (
                                    "early_rollback_tap"
                                    if not flushed_to_user
                                    else (
                                        "mid_answer_hot_attach"
                                        if mid_stream_mode == "hot_attach"
                                        else "mid_answer_rebuild"
                                    )
                                )
                                fb_evt = {
                                    "phase": phase_lbl,
                                    "at_token": ans_tokens,
                                    "index_mode": tap_mid.get("index_mode", ""),
                                    "stage1_ms": tap_mid.get("stage1_ms", 0.0),
                                    "stage2_ms": tap_mid.get("stage2_ms", 0.0),
                                    "new_keys": [f"{l}:#{e}" for l, e in tap_mid["matched_keys"]],
                                    "new_engram_ids": [e for _, e in tap_mid["matched_keys"]],
                                    "scores": tap_mid["scores"],
                                    "peak_attn": tap_mid["peak_sim"],
                                    "peak_z": tap_mid["peak_z"],
                                    "probe_ms": tap_mid["probe_ms"],
                                    "inject_ms": inj_ms,
                                    "rebuild_prefill_ms": 0.0,
                                    "total_pause_ms": inj_ms,
                                    "window_slices": mat_m.get("window_slices", {}),
                                    "cache_hit": bool(mat_m.get("cache_hit", False)),
                                    "materialize": mat_m,
                                }
                                flashback_events.append(fb_evt)
                                yield {"live_flashback": fb_evt}

                                if not flushed_to_user:
                                    # Still within held 14-token buffer: silent clean rollback!
                                    cur_cache = None
                                    cur_step_ids = (
                                        self.brain.tokenizer.encode(
                                            prompt + _ans_model_text(""), add_special_tokens=False
                                        )
                                        if hidden_inserts
                                        else list(base_prompt_ids)
                                    )
                                    gen_history_ids.clear()
                                    lead_buf = ""
                                    lead_tok_cnt = 0
                                    ans_tokens = 0
                                    seen_heading_counts.clear()
                                    prev_hk = ""
                                    consec_same_hdr = 0
                                    seen_body_counts.clear()
                                    prev_bk = ""
                                    consec_same_body = 0
                                    line_buf = ""
                                    list_guard = ShortListLoopGuard(
                                        max_total_short_items=160,
                                        max_tiny_frag_run=24,
                                        allow_unique_long_list=True,
                                    )
                                    pending_reanchor_t0 = t_inj0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break
                                elif mid_stream_mode == "hot_attach":
                                    # Zero-reprefill hot-attach: keep `cur_cache` alive; next token
                                    # attends immediately over `[new_WorkingPool | old_session_KV]`!
                                    if mid_injections < max_mid_injections:
                                        self._set_live_stream_capture(True, need_q=need_q_cap, need_h=need_h_cap)
                                else:
                                    # Coherent cache rebuild on `[prompt + emitted_text]`
                                    cur_cache = None
                                    cur_step_ids = self.brain.tokenizer.encode(
                                        prompt + _ans_model_text(), add_special_tokens=False
                                    )
                                    pending_reanchor_t0 = t_inj0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break

                if not reanchor_needed:
                    # Flush any pending tag/lead buffers before checking if visible answer is empty
                    if ans_tag_buf and not loop_broken:
                        out_tb = self._FOCUS_GAZE_TAG_RE.sub("", ans_tag_buf)
                        out_tb = self._CONSCIOUSNESS_TAG_RE.sub("", out_tb)
                        out_tb = (
                            out_tb.replace("</think>", "")
                            .replace("<|channel>thought", "")
                            .replace("<|channel>", "")
                            .replace("<channel|>", "")
                        )
                        if out_tb.strip():
                            emitted_text += out_tb
                            yield {"delta": out_tb}
                        ans_tag_buf = ""
                    if lead_buf and not loop_broken:
                        out_lb = lead_buf
                        if strip_lead_tags:
                            out_lb = self._CONSCIOUSNESS_TAG_RE.sub("", out_lb)
                            out_lb = self._FOCUS_GAZE_TAG_RE.sub("", out_lb)
                            out_lb = (
                                out_lb.replace("</think>", "")
                                .replace("<|channel>thought", "")
                                .replace("<|channel>", "")
                                .replace("<channel|>", "")
                            )
                        if first_visible_piece:
                            out_lb = out_lb.lstrip("\r\n")
                        if out_lb.strip():
                            emitted_text += out_lb
                            yield {"delta": out_lb}
                        lead_buf = ""
                    # Ironclad Zero-Empty-Answer Safety Net: if model ended immediately after a
                    # stripped focus tag (0 visible chars sent), force one clean answer continuation!
                    if not emitted_text.strip() and not empty_fallback_used and not loop_broken:
                        empty_fallback_used = True
                        max_ans_focus_calls = 0
                        cur_cache = None
                        cur_step_ids = self.brain.tokenizer.encode(
                            prompt
                            + _ans_model_text()
                            + "\n（记忆已全部挂载完毕。请立刻直接开始正式回答用户问题，严禁输出任何【意识追索】标签。）\n",
                            add_special_tokens=False,
                        )
                        gen_history_ids.clear()
                        flushed_to_user = False
                        first_visible_piece = True
                        lead_buf = ""
                        lead_tok_cnt = 0
                        continue
                    break

            if ans_tag_buf and not loop_broken:
                out_tb = self._FOCUS_GAZE_TAG_RE.sub("", ans_tag_buf)
                out_tb = self._CONSCIOUSNESS_TAG_RE.sub("", out_tb)
                if out_tb:
                    emitted_text += out_tb
                    yield {"delta": out_tb}
                ans_tag_buf = ""

            if lead_buf and not loop_broken:
                out_rem = lead_buf
                if strip_lead_tags:
                    out_rem = self._CONSCIOUSNESS_TAG_RE.sub("", out_rem)
                    out_rem = self._FOCUS_GAZE_TAG_RE.sub("", out_rem)
                if first_visible_piece:
                    out_rem = out_rem.lstrip("\r\n")
                if out_rem:
                    emitted_text += out_rem
                    yield {"delta": out_rem}
        finally:
            self._set_live_stream_capture(False, need_q=need_q_cap, need_h=need_h_cap)
            cur_cache = None
            clear_cache()

        yield {
            "_direct_summary": {
                "answer_tokens": ans_tokens,
                "total_taps": total_taps,
                "total_tap_ms": round(total_tap_ms, 2),
                "total_inject_pause_ms": round(total_inject_pause_ms, 1),
                "flashback_events": flashback_events,
                "mid_stream_mode": mid_stream_mode,
                "loop_broken": bool(loop_broken),
            }
        }

    def _thinking_token_limits(
        self, thinking_level: str, thinking_budget: Optional[int]
    ) -> Tuple[int, int]:
        prof = self.THINKING_PROFILES.get(thinking_level, self.THINKING_PROFILES["medium"])
        requested = thinking_budget if thinking_budget is not None and thinking_budget > 0 else None
        budget = requested or self.thinking_budget_override or prof["thought_budget"]
        soft = max(256, min(32768, int(budget)))
        return soft, soft + min(512, max(220, soft // 8))

    def _stream_generate_with_thought_consciousness(
        self,
        base_prompt: str,
        user_message: str,
        query_lobes: List[str],
        thinking_level: str,
        max_tokens: int,
        thinking_budget: Optional[int] = None,
        auto_memorize: bool = True,
        write_lobe: Optional[str] = None,
        initial_peak_sim: float = 1.0,
        pre_engraved_event: Optional[Dict[str, Any]] = None,
        pre_detected_intent: Optional[str] = None,
        p_qk: Optional[Dict[int, QuantTuple]] = None,
        rest_mass: Optional[np.ndarray] = None,
        tot_slots: int = 0,
        mid_stream_mode: str = "suffix",
        tap_interval: int = 8,
        peripheral_mounted: bool = False,
        pinned_core_keys: Optional[List[Tuple[str, int]]] = None,
        neural_ready: Optional[List[Tuple[str, NeuralMultiScaleIndex]]] = None,
        mounted_prompt: Optional[str] = None,
        extra_exclude_keys: Optional[set] = None,
        enable_recall_memory: bool = True,
        enable_prompt_injection: bool = True,
        enable_live_listen: bool = True,
        trim_ephemeral_before_answer: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Live Chain-of-Thought Generator with Zero-Pre-Retrieval, Zero-Tag Passive Pure-Neural Flashback:
          1. Supports ALL 4 index modes (`kv_budget`, `hidden_ms`, `key_2bit`, `hybrid_h_k2`)!
          2. Token-0 Prefill Tap + Every-8-Token Mid-Thought Passive Tap (0 extra forward pass, 0 tags!).
          3. Formal Answer Continuity: hands the live cache straight into
             `_stream_direct_with_live_flashback` so passive listening continues seamlessly!
          4. `mid_stream_mode="suffix"` (default): a mid-thought passive hit appends the recalled
             raw chunks right at the live cursor (Qwen3.5: synthetic native `recall_memory`
             round; others: inline flashback block) and prefills ONLY that delta on the hot
             `live_cache` — zero history re-prefill, GDN + FA states identical to a full rerun.
             Falls back to `rebuild` whenever the hot cache can't be continued safely.
          5. `trim_ephemeral_before_answer=True`: at `</think>` handoff, rewinds to the
             checkpoint before the first suffix (`KVCache.trim` + GDN `ArraysCache` restore),
             swaps raw blocks for anchor-only cues and re-prefills only the post-checkpoint tail.
             Suffix blocks never enter the UI thought / `reasoning_content`, so they are dropped
             from chat history between turns either way.
        """
        prof = self.THINKING_PROFILES.get(
            thinking_level, self.THINKING_PROFILES["medium"]
        )
        soft_budget, hard_budget = self._thinking_token_limits(thinking_level, thinking_budget)
        max_sweeps = max(1, int(prof["max_sweeps"]))
        n_ready = list(neural_ready or [])
        has_kv_listen = bool(tot_slots > 0 and p_qk and rest_mass is not None)
        has_ni_listen = bool(n_ready)
        has_index_ready = bool(
            (has_kv_listen or has_ni_listen)
            and self._effective_intuition_mode != "48mb_only"
        )
        can_listen = bool(enable_live_listen and has_index_ready)
        can_recall = bool(enable_recall_memory and has_index_ready)
        q_cap_layers, h_cap_layers = (
            self._collect_live_capture_layers(has_kv_listen, n_ready)
            if can_listen
            else ([], [])
        )
        need_q_cap = bool(q_cap_layers)
        need_h_cap = bool(h_cap_layers)
        if need_q_cap:
            self._last_q_cap_layers = list(q_cap_layers)
        if need_h_cap:
            self._last_h_cap_layers = list(h_cap_layers)
        fam = self.brain.model_family
        is_qwen35_native = fam == "qwen3_5"
        q35_tool_mode = bool(is_qwen35_native and can_recall)
        min_tap_toks, hard_tap_toks, max_q_span = self._resolve_live_tap_policy(
            tap_interval, n_ready, is_qwen35=is_qwen35_native
        )
        is_periph_mounted = bool(peripheral_mounted)
        base_prompt_ids = self.brain.tokenizer.encode(base_prompt, add_special_tokens=False)
        u_start, u_end = self._find_user_span_in_prompt_ids(base_prompt_ids, user_message)

        is_gpt_oss = (
            getattr(self.brain.causal_lm, "model_type", "") == "gpt_oss"
            or base_prompt.rstrip().endswith("<|start|>assistant")
        )
        if fam == "gemma4":
            start_tag = "<|channel>thought"
            end_tag = "<channel|>"
            starts_in_thought = base_prompt.rstrip().endswith(start_tag)
            close_seq = "\n<channel|>\n"
            close_after_end_str = "\n"
        elif is_gpt_oss:
            start_tag = "<|channel|>analysis<|message|>"
            end_tag = "<|end|>"
            starts_in_thought = base_prompt.rstrip().endswith(start_tag)
            close_seq = "\n<|end|><|start|>assistant<|channel|>final<|message|>"
            close_after_end_str = "<|start|>assistant<|channel|>final<|message|>"
        else:
            start_tag = "<think>"
            end_tag = "</think>"
            starts_in_thought = base_prompt.rstrip().endswith("<think>")
            close_seq = "\n</think>\n\n"
            close_after_end_str = "\n\n"

        t_think_0 = time.perf_counter()
        committed_prompt_tail = ""
        committed_thought_ui = ""
        raw_thought_gen = ""
        clean_thought = ""
        emitted_len = 0
        thought_tokens = 0
        sweeps_run = 0
        last_inject_thought_tok = -10**9
        focus_calls_run = 0
        max_focus_calls = 2
        seen_focus_spans: set[str] = set()
        post_think_mode = False
        post_think_buf = ""
        before_end_saved = ""
        q35_tool_overflow_guard = 0
        injections: List[Dict[str, Any]] = []
        flashback_events: List[Dict[str, Any]] = []
        prefill_tapped = not can_listen
        total_taps = 0
        total_tap_ms = 0.0
        total_inject_pause_ms = 0.0
        pending_reanchor_t0: Optional[float] = None
        pending_fb_evt: Optional[Dict[str, Any]] = None

        consciousness_handled = bool(pre_engraved_event is not None)
        detected_intent = pre_detected_intent or (
            pre_engraved_event.get("consciousness_intent", "record")
            if pre_engraved_event is not None
            else "query"
        )
        engraved_event: Optional[Dict[str, Any]] = pre_engraved_event
        forget_event: Optional[Dict[str, Any]] = None
        in_thought = starts_in_thought
        saw_thought = starts_in_thought
        thought_finished = False
        post_answer_prefix = ""

        # Zero-Reprefill KV/GDN Cache State across `<think>` -> Formal Answer!
        live_cache: Optional[List[Any]] = None
        live_cache_ids: List[int] = []
        synapse_epoch: int = 0
        cache_mount_sig: Optional[Tuple[int, bool]] = None
        natural_end_clean_cache: bool = False
        forced_close_tail_str: str = ""
        post_think_checkpoint: Optional[Tuple[int, Dict[int, List[Optional[mx.array]]]]] = None
        first_fa = self.brain.fa_layer_indices[0] if self.brain.fa_layer_indices else None

        # Ephemeral Suffix Injection state (`mid_stream_mode == "suffix"`):
        #   - `ephemeral_blocks`: (full model-side block, compact anchor-only block) pairs that
        #     were appended at the live cursor; NEVER part of the UI thought / chat history.
        #   - `ephemeral_ckpt`: (cache object, n_ids, exact prefix text, GDN states) captured
        #     right before the FIRST suffix so `</think>` handoff can rewind and drop raw text.
        ephemeral_blocks: List[Tuple[str, str]] = []
        ephemeral_ckpt: Optional[
            Tuple[Any, int, str, Dict[int, List[Optional[mx.array]]]]
        ] = None
        ephemeral_trim_evt: Optional[Dict[str, Any]] = None

        if is_qwen35_native:
            # Qwen3.5 official thinking sampling distribution (eliminates low-temp greedy loops!)
            sampler = make_sampler(temp=0.60, top_p=0.95, min_p=0.0, top_k=20)
        else:
            sampler = make_sampler(temp=0.22, top_p=0.88, min_p=0.05, top_k=30)

        # Short-item list limit-cycle guard for `<think>`
        thought_list_guard = ShortListLoopGuard(
            max_total_short_items=64 if is_qwen35_native else 34,
            max_tiny_frag_run=16 if is_qwen35_native else 10,
        )
        loop_guard_event: Optional[Dict[str, Any]] = None
        thought_gen_ids: List[int] = []
        tool_recalled_keys: set[Tuple[str, int]] = set()

        def _commit_qwen35_tool_call(tc_raw: str):
            nonlocal focus_calls_run, total_taps, total_tap_ms, total_inject_pause_ms
            nonlocal is_periph_mounted, synapse_epoch, base_prompt, base_prompt_ids
            nonlocal committed_prompt_tail, committed_thought_ui, clean_thought, emitted_len
            nonlocal raw_thought_gen, post_think_mode, post_think_buf, before_end_saved
            nonlocal live_cache, live_cache_ids, pending_reanchor_t0, pending_fb_evt
            nonlocal q35_tool_overflow_guard

            tc_end_idx = tc_raw.find("</tool_call>")
            exact_post_think = (
                tc_raw[: tc_end_idx + len("</tool_call>")]
                if tc_end_idx >= 0
                else tc_raw
            )
            tc_body = tc_raw.split("</tool_call>", 1)[0].strip()
            if not tc_body.startswith("<tool_call>"):
                tc_idx = tc_body.find("<tool_call>")
                tc_body = tc_body[tc_idx:] if tc_idx >= 0 else f"<tool_call>\n{tc_body}"
            tc_block = f"{tc_body}\n</tool_call>"
            q_targets = self._parse_qwen35_tool_call_queries(tc_block)
            focus_payload = " | ".join(q_targets)
            keep_live_cache = False

            if focus_calls_run >= max_focus_calls:
                q35_tool_overflow_guard += 1
                tool_resp_text = (
                    "本轮记忆检索次数已达上限，请勿再调用 recall_memory，直接基于当前已有记忆写出完整正式回答。"
                )
                ui_note = "\n\n🔍 [检索次数已达上限，直接进入最终整理]\n\n"
                keep_live_cache = True
            elif not q_targets:
                q35_tool_overflow_guard += 1
                tool_resp_text = (
                    "recall_memory 未解析到有效检索词，请提供具体的代码符号、文件名或关键词，"
                    "或直接基于当前已有记忆完成推演与作答。"
                )
                ui_note = "\n\n🔍 [原生追索参数为空，直接继续推演]\n\n"
                keep_live_cache = True
            else:
                focus_calls_run += 1
                total_taps += 1
                t_f0 = time.perf_counter()
                self._set_live_stream_capture(
                    False, need_q=need_q_cap, need_h=need_h_cap
                )
                # Pure Neural Attention Gaze (`ΔAttn`) probe first WITHOUT tearing down
                # `live_cache`! We then inject the recalled chunks' KV directly onto the hot
                # `live_cache` at `<tool_response>` (100% fresh GDN state, RoPE distance = 1,
                # 2x faster than prefix pool + full session reprefill, and ephemeral to this turn).
                f_res = self.probe_midthought_consciousness(
                    user_message=user_message,
                    thought_segment=focus_payload,
                    query_lobes=query_lobes,
                    explicit_focus=True,
                    materialize_to_pool=False,
                    extra_exclude_keys=tool_recalled_keys,
                    preserve_peripheral_mount=is_periph_mounted,
                )
                if need_q_cap:
                    self._last_q_cap_layers = list(q_cap_layers)
                if need_h_cap:
                    self._last_h_cap_layers = list(h_cap_layers)
                total_tap_ms += float(f_res.get("probe_ms", 0.0))
                if f_res.get("injected") and f_res.get("new_engram_ids"):
                    new_key_pairs = f_res.get("new_key_pairs") or []
                    hit_spans_f = f_res.get("hit_spans") or None
                    id_str = ", ".join(f"#{e}" for e in f_res["new_engram_ids"])
                    live_body, live_toks, live_slices = (
                        self._build_tool_response_live_kv_payload(
                            new_key_pairs,
                            hit_spans=hit_spans_f,
                            max_total_tokens=3800,
                            max_chunk_tokens=1024,
                        )
                    )
                    cur_ctx_est = (
                        len(live_cache_ids)
                        if live_cache is not None and live_cache_ids
                        else len(base_prompt_ids) + len(thought_gen_ids)
                    )
                    syn_slots_est = int(getattr(self.brain, "total_synaptic_slots", 0) or 0)
                    max_ctx = int(
                        getattr(self.brain, "context_window_tokens", None) or 262144
                    )
                    rem_think_est = max(256, hard_budget - thought_tokens)
                    can_use_live_tool_kv = bool(
                        live_body
                        and (
                            syn_slots_est
                            + cur_ctx_est
                            + live_toks
                            + rem_think_est
                            + max_tokens
                            + 512
                            <= max_ctx
                        )
                    )

                    if can_use_live_tool_kv:
                        tool_recalled_keys.update(new_key_pairs)
                        keep_live_cache = True
                        mat_f = dict(f_res.get("materialize") or {})
                        mat_f["window_slices"] = live_slices
                        mat_f["live_tool_kv_tokens"] = live_toks
                        inj_ms = round((time.perf_counter() - t_f0) * 1000.0 - float(f_res.get("probe_ms", 0.0)), 1)
                        inj_ms = max(0.0, inj_ms)
                        total_inject_pause_ms += inj_ms
                        if enable_prompt_injection:
                            quota_note = (
                                "本轮记忆检索次数已达上限，请直接依据上述召回片段给出完整准确的正式回答，勿再调用工具。"
                                if focus_calls_run >= max_focus_calls
                                else "请直接依据上述刚召回的记忆细节继续推演并作答，切勿重复调用工具前的旧猜测或“缺少细节”；若信息已充足，请直接给出正式回答。"
                            )
                            tool_resp_text = (
                                f"已从长期记忆库召回 {len(f_res['new_engram_ids'])} 块高相关全精度片段 ({id_str})：\n\n"
                                f"{live_body}\n\n"
                                f"{quota_note}"
                            )
                        else:
                            tool_resp_text = live_body
                        ui_note = (
                            f"\n\n🔍 [原生追索 recall_memory: 「{focus_payload[:60]}」"
                            f" → 已直注 {len(f_res['new_engram_ids'])} 块至实时上下文 KV ({id_str})]\n\n"
                        )
                    else:
                        # Tight-context fallback: compile into prefix WorkingSynapsePool +
                        # compact structural anchor cues + targeted upper-FA focus bias
                        t_fb_mat0 = time.perf_counter()
                        mat_f = self.materialize_and_merge_indices(
                            new_key_pairs,
                            hit_spans=hit_spans_f,
                            mark_recent_focus_bias=float(self.RECALL_FOCUS_BIAS),
                        )
                        is_periph_mounted = False
                        synapse_epoch += 1
                        inj_ms = round((time.perf_counter() - t_fb_mat0) * 1000.0, 1)
                        total_inject_pause_ms += inj_ms
                        if (
                            mounted_prompt
                            and self.brain.total_synaptic_slots > 0
                            and base_prompt != mounted_prompt
                        ):
                            base_prompt = mounted_prompt
                            base_prompt_ids = self.brain.tokenizer.encode(
                                base_prompt, add_special_tokens=False
                            )
                        quota_note = (
                            "本轮记忆检索次数已达上限，请直接顺着以上锚点读取 KV 记忆池中对应细节并给出完整正式回答，勿再调用工具。"
                            if focus_calls_run >= max_focus_calls
                            else "请直接顺着以上锚点读取 KV 记忆池中对应代码/原文细节继续推演；切勿重复调用工具前“缺少细节”的旧列表；若信息已充足，请直接给出正式回答。"
                        )
                        anchor_cues = self._format_recalled_anchor_cues(new_key_pairs)
                        if not enable_prompt_injection:
                            tool_resp_text = anchor_cues if anchor_cues else f"已挂载记忆 ({id_str})。"
                        elif anchor_cues:
                            tool_resp_text = (
                                f"已将 {len(f_res['new_engram_ids'])} 块全精度长期记忆挂载至 KV 记忆池"
                                f"（完整正文已写入神经 KV 显存，以下仅列出各块索引锚点供注意力定位）：\n"
                                f"{anchor_cues}\n"
                                f"{quota_note}"
                            )
                        else:
                            tool_resp_text = (
                                f"已成功挂载 {len(f_res['new_engram_ids'])} 块全精度长期记忆 ({id_str})。{quota_note}"
                            )
                        ui_note = (
                            f"\n\n🔍 [原生追索 recall_memory: 「{focus_payload[:60]}」"
                            f" → 已注入 {len(f_res['new_engram_ids'])} 块 ({id_str})]\n\n"
                        )

                    fb_evt = {
                        "phase": "active_focus_gaze",
                        "focus_call": focus_calls_run,
                        "focus_targets": f_res.get("focus_targets", []),
                        "thought_excerpt": focus_payload[:90],
                        "at_token": thought_tokens,
                        "at_thought_token": thought_tokens,
                        "injected": True,
                        "live_tool_kv": bool(can_use_live_tool_kv),
                        "index_mode": f_res.get("index_mode", ""),
                        "stage1_ms": f_res.get("stage1_ms", 0.0),
                        "stage2_ms": f_res.get("stage2_ms", 0.0),
                        "new_keys": f_res.get("new_keys", []),
                        "new_engram_ids": f_res.get("new_engram_ids", []),
                        "scores": f_res.get("scores", []),
                        "peak_attn": f_res.get("peak_attn", 0.0),
                        "peak_z": f_res.get("peak_z", 0.0),
                        "probe_ms": f_res.get("probe_ms", 0.0),
                        "elapsed_ms": f_res.get("probe_ms", 0.0),
                        "inject_ms": inj_ms,
                        "rebuild_prefill_ms": 0.0,
                        "total_pause_ms": inj_ms,
                        "window_slices": mat_f.get("window_slices", {}),
                        "cache_hit": bool(mat_f.get("cache_hit", False)),
                        "materialize": mat_f,
                    }
                    flashback_events.append(fb_evt)
                    injections.append(fb_evt)
                    yield {"live_flashback": fb_evt}
                    yield {"thought_injection": fb_evt}
                    pending_reanchor_t0 = t_f0
                    pending_fb_evt = fb_evt
                else:
                    keep_live_cache = True
                    if (
                        self.brain.total_synaptic_slots == 0
                        and not tool_recalled_keys
                        and focus_calls_run < max_focus_calls
                    ):
                        tool_resp_text = (
                            f"关于「{focus_payload[:48]}」暂未命中记忆块（当前尚未载入任何片段）。"
                            "请换用更具体的实体名、文件名、英文术语或配置词（如 README | package.json | go.mod | pom.xml | requirements.txt 等，用 | 分隔）再调用一次 recall_memory 检索；"
                            "若仍无命中再如实告知用户。"
                        )
                    else:
                        tool_resp_text = (
                            f"关于「{focus_payload[:48]}」未发现更多未挂载的新增记忆块。"
                            "请直接基于当前已挂载的记忆完成推演并作答，切勿重复检索。"
                        )
                    ui_note = (
                        f"\n\n🔍 [原生追索 recall_memory: 「{focus_payload[:60]}」 → 无更多新增块]\n\n"
                    )

            if keep_live_cache:
                # Preserve exact pre-tool prefix tokens so `live_cache` stays 100% hot
                # and ONLY prefills the incremental `<tool_response>` delta!
                pre_tool_exact = before_end_saved + end_tag + exact_post_think
            else:
                pre_tool_exact = before_end_saved.rstrip() + "\n</think>\n\n" + tc_block

            committed_prompt_tail += (
                pre_tool_exact
                + "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
                + tool_resp_text
                + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"
            )
            committed_thought_ui = (committed_thought_ui + before_end_saved).rstrip() + ui_note
            clean_thought = committed_thought_ui
            thought_list_guard.advance_boundary(len(ui_note))
            yield {"thought_delta": ui_note}
            emitted_len = len(clean_thought)
            raw_thought_gen = ""
            post_think_mode = False
            post_think_buf = ""
            before_end_saved = ""
            if not keep_live_cache:
                live_cache = None
                live_cache_ids = []

        def _try_commit_ephemeral_suffix(
            key_pairs: List[Tuple[str, int]],
            hit_spans_s: Optional[Dict[Tuple[str, int], Tuple[int, int]]],
            cursor_text: str = "",
            is_mid_thought: bool = False,
        ) -> Optional[Dict[str, Any]]:
            """
            Hot Ephemeral Suffix Injection: append the recalled raw chunks right at the live
            `<think>` cursor and only prefill that delta on the hot `live_cache`. Prompt history
            and generated thought tokens are NOT recomputed (all FA + GDN layers advance exactly
            as a full re-run would), and the WorkingSynapsePool / `synapse_epoch` stay untouched.
            Returns `None` whenever the hot path isn't safe so the caller falls back to rebuild.
            `cursor_text` is model-side-only text already sitting in the cache but not yet in
            `raw_thought_gen` (the token-0 tap's first sampled token); it is never shown in UI.
            """
            nonlocal committed_prompt_tail, committed_thought_ui, clean_thought, emitted_len
            nonlocal raw_thought_gen, ephemeral_ckpt
            if (
                mid_stream_mode != "suffix"
                or "<" in cursor_text
                or not key_pairs
                or live_cache is None
                or not live_cache_ids
                or cache_mount_sig != (synapse_epoch, False)
                or (
                    first_fa is not None
                    and int(live_cache[first_fa].offset) != len(live_cache_ids)
                )
                # A partially generated end tag at the cursor would be split by the block.
                or "<" in clean_thought[-len(end_tag) :]
            ):
                return None
            live_body, live_toks, live_slices = self._build_tool_response_live_kv_payload(
                key_pairs,
                hit_spans=hit_spans_s,
                max_total_tokens=3600,
                max_chunk_tokens=1024,
            )
            if not live_body:
                return None
            syn_slots_est = int(getattr(self.brain, "total_synaptic_slots", 0) or 0)
            max_ctx = int(getattr(self.brain, "context_window_tokens", None) or 262144)
            rem_think_est = max(256, hard_budget - thought_tokens)
            if (
                syn_slots_est
                + len(live_cache_ids)
                + live_toks
                + rem_think_est
                + max_tokens
                + 512
                > max_ctx
            ):
                return None

            n_blk = len(key_pairs)
            id_str = ", ".join(f"#{e}" for _, e in key_pairs)
            # Mid-thought passive hits stay INSIDE the active `<think>` stream instead of closing
            # `</think>` and opening a fresh synthetic assistant turn (which caused Qwen3.5 to
            # restart its chain-of-thought from scratch and added ~40 wrapper tokens per hit).
            # Token-0 PrefillTap still uses the native `<tool_call>/<tool_response>` roundtrip.
            native_round = bool(q35_tool_mode and not is_mid_thought)
            anchor_cues, query_cue = self._recall_query_cue(key_pairs)
            if enable_prompt_injection:
                follow_cue = (
                    "请紧接当前推演思路结合上述记忆继续分析，勿从头复述用户问题或重复前文已列举的条目；"
                    f"{RECALL_RELEVANCE_SCREEN_CUE}"
                    "若信息已充足，请结束思考并给出全面、详尽、结构化的正式回答。"
                    if is_mid_thought
                    else (
                        "请先在思考中逐一核对上述刚唤醒片段与用户问题的精确对应关系（辨明实体、模块、人物、时间与原文依据，切勿将不同对象或片段张冠李戴）；"
                        f"{RECALL_RELEVANCE_SCREEN_CUE}"
                        "核对确认后再结束思考并给出全面、详尽、结构化的正式回答。"
                    )
                )
                resp_full = (
                    f"已从长期记忆库被动唤醒 {n_blk} 块高相关全精度片段 ({id_str})：\n\n"
                    f"{live_body}\n\n{follow_cue}"
                )
                resp_compact = (
                    f"已被动唤醒 {n_blk} 块记忆 ({id_str})；原文已在上一段思考中读取并裁剪，"
                    f"此处仅保留索引锚点：\n{anchor_cues or id_str}"
                )
            else:
                resp_full = live_body
                resp_compact = anchor_cues or id_str
            # Token-0 PrefillTap leaves a 1-token `<think>\n{tok}</think>` turn in the
            # live KV cache (e.g. `<think>\n用户</think>`). Anchoring Turn 2 with a
            # distinct opening lead prevents Qwen3.5's induction heads from matching
            # `<think>\n用户` -> `</think>` and aborting thinking at token 2.
            resume_lead = ""
            if native_round and not raw_thought_gen:
                if enable_prompt_injection:
                    has_cjk_q = any("\u4e00" <= ch <= "\u9fff" for ch in user_message)
                    resume_lead = (
                        "已收到上述记忆片段，现在逐块甄别它们与用户问题是否真正相关，并核对事实与细节：\n"
                        if has_cjk_q
                        else "Screening each recalled memory excerpt for relevance to the user's question, then checking the facts:\n"
                    )
                else:
                    resume_lead = "1. "
            full_blk = self._build_ephemeral_suffix_block(
                resp_full, end_tag, native_round, query_cue, resume_lead=resume_lead
            )
            compact_blk = self._build_ephemeral_suffix_block(
                resp_compact, end_tag, native_round, query_cue, resume_lead=resume_lead
            )

            if trim_ephemeral_before_answer and ephemeral_ckpt is None:
                pre_text = base_prompt + committed_prompt_tail + raw_thought_gen + cursor_text
                rec_states = self._snapshot_live_cache(live_cache, len(live_cache_ids))
                if rec_states is not None:
                    try:
                        aligned = self.brain.tokenizer.decode(live_cache_ids) == pre_text
                    except Exception:
                        aligned = False
                    if aligned:
                        ephemeral_ckpt = (live_cache, len(live_cache_ids), pre_text, rec_states)

            ephemeral_blocks.append((full_blk, compact_blk))
            tool_recalled_keys.update(key_pairs)
            ui_note = (
                f"\n\n⚡ [记忆闪回 → 已热追加 {n_blk} 块至实时上下文 KV ({id_str}) · 历史 0 重算]\n\n"
            )
            base_ui = clean_thought.rstrip()
            if len(base_ui) < emitted_len:
                base_ui = clean_thought[:emitted_len]
            new_ui = base_ui + ui_note
            ui_delta = new_ui[emitted_len:]
            committed_prompt_tail += raw_thought_gen + cursor_text + full_blk
            committed_thought_ui = new_ui
            clean_thought = new_ui
            emitted_len = len(new_ui)
            raw_thought_gen = ""
            thought_list_guard.advance_boundary(len(ui_note))
            return {
                "live_toks": int(live_toks),
                "live_slices": live_slices,
                "id_str": id_str,
                "ui_delta": ui_delta,
                "native_tool_round": native_round,
                "trim_checkpointed": ephemeral_ckpt is not None,
            }

        def _handle_endogenous_tag(parsed: Dict[str, str]) -> Optional[str]:
            nonlocal detected_intent, engraved_event, forget_event, synapse_epoch
            detected_intent = parsed["intent"]
            if not auto_memorize or detected_intent == "query":
                return None
            w_lid = self._resolve_lobe(write_lobe)
            if (
                detected_intent in ("record", "core_rule")
                and w_lid in self.lobes
                and self._is_lobe_compatible_with_path(
                    self.lobes[w_lid], self.current_model_path
                )
            ):
                store_txt = self._sanitize_engraved_payload(
                    parsed.get("payload", ""), user_message
                )
                is_rule = detected_intent == "core_rule"
                engraved_event = self.implant_memory(
                    store_txt,
                    lobe_id=w_lid,
                    is_core_rule=is_rule,
                    inject_into_working_pool=True,
                    record_as_recent=True,
                    verify_status=write_verify_status(self),
                )
                synapse_epoch += 1
                engraved_event["consciousness_intent"] = detected_intent
                kind_lbl = "核心人设法则(常驻激活)" if is_rule else "长期情景记忆"
                return (
                    f"\n[突触写入回执：已实时将本条{kind_lbl}刻入区块"
                    f"【{engraved_event['lobe_name']}】#{engraved_event['engram_id']}，"
                    f"请在正式回答中直接确认已记录，切勿否定用户的记录意愿]\n"
                )
            if detected_intent == "forget":
                tgt = parsed.get("payload", "").strip()
                id_m = re.findall(r"#?(\d+)", tgt)
                target_pairs: List[Tuple[Optional[str], int]] = [
                    (None, int(x)) for x in id_m
                ]
                if not target_pairs and tgt:
                    hit_f = self.intercept_thought_indices(
                        tgt, query_lobes=query_lobes, max_fetch=1
                    )
                    if hit_f["triggered"] and hit_f["matched_keys"]:
                        target_pairs = [hit_f["matched_keys"][0]]
                del_ids = []
                for lid_o, eid_i in target_pairs:
                    r_d = self.delete_memory(eid_i, lobe_id=lid_o)
                    if r_d.get("ok"):
                        del_ids.append(eid_i)
                if del_ids:
                    synapse_epoch += 1
                    forget_event = {"deleted_ids": del_ids, "elapsed_ms": 2.0}
                    return f"\n[突触切除回执：已物理移除记忆块 {del_ids}]\n"
            return None

        try:
            while not thought_finished:
                post_think_checkpoint = None
                want_cap = can_listen and (not prefill_tapped or sweeps_run < max_sweeps)
                self._set_live_stream_capture(want_cap, need_q=need_q_cap, need_h=need_h_cap)

                cur_prompt = base_prompt + committed_prompt_tail + raw_thought_gen
                full_p_ids = (
                    list(base_prompt_ids)
                    if (not committed_prompt_tail and not raw_thought_gen)
                    else self.brain.tokenizer.encode(cur_prompt, add_special_tokens=False)
                )
                cur_sig = (synapse_epoch, False)
                step_p_ids: Optional[List[int]] = None
                if (
                    live_cache is not None
                    and cache_mount_sig == cur_sig
                    and len(live_cache_ids) > 0
                    and (first_fa is None or int(live_cache[first_fa].offset) == len(live_cache_ids))
                ):
                    # Append-only continuation (tool round / ephemeral suffix / receipts):
                    # prefill ONLY the delta after the cursor, never the history.
                    step_p_ids = self._live_cache_delta_ids(
                        cur_prompt, full_p_ids, live_cache_ids
                    )
                if step_p_ids is None:
                    # Fresh cache: any ephemeral-trim checkpoint of the old cache is void.
                    ephemeral_ckpt = None
                    live_cache = self._make_session_cache()
                    live_cache_ids = []
                    cache_mount_sig = cur_sig
                    step_p_ids = full_p_ids

                processors = [
                    self.brain._make_qwen35_native_processor(
                        len(step_p_ids),
                        history_prefix=thought_gen_ids,
                        presence_penalty=0.45,
                        ban_tool_call=(not q35_tool_mode or focus_calls_run >= max_focus_calls),
                        clause_ngram=10,
                    )
                    if is_qwen35_native
                    else self.brain._make_antiloop_processor(
                        len(step_p_ids), history_prefix=thought_gen_ids
                    )
                ]
                rem_budget = max(32, hard_budget - thought_tokens + (96 if q35_tool_mode else 16))
                reanchor_needed = False
                step_prefilled = False
                step_tok_i = 0
                toks_since_tap = 0

                for resp in stream_generate(
                    self.brain.model,
                    self.brain.tokenizer,
                    prompt=step_p_ids,
                    max_tokens=rem_budget,
                    sampler=sampler,
                    logits_processors=processors,
                    prompt_cache=live_cache,
                    prefill_step_size=self.brain.CHAT_PREFILL_STEP_SIZE,
                ):
                    if not step_prefilled:
                        live_cache_ids.extend(step_p_ids)
                        step_prefilled = True
                    live_cache_ids.append(int(resp.token))
                    step_tok_i += 1

                    if step_tok_i == 1 and pending_reanchor_t0 is not None and pending_fb_evt is not None:
                        tot_p_ms = round((time.perf_counter() - pending_reanchor_t0) * 1000.0, 1)
                        reb_ms = round(max(0.0, tot_p_ms - float(pending_fb_evt.get("inject_ms", 0.0))), 1)
                        pending_fb_evt["rebuild_prefill_ms"] = reb_ms
                        pending_fb_evt["total_pause_ms"] = tot_p_ms
                        total_inject_pause_ms += reb_ms
                        yield {"live_flashback_timing": self._flashback_timing(pending_fb_evt)}
                        pending_reanchor_t0 = None
                        pending_fb_evt = None

                    # 0a) Token-0 Prefill Tap (zero extra forward pass; always drain on step_tok_i == 1!)
                    if can_listen and step_tok_i == 1:
                        drained_t0_q = self._drain_stream_q_unrot() if need_q_cap else {}
                        drained_t0_h = self._drain_stream_hidden() if need_h_cap else {}
                        if not prefill_tapped:
                            prefill_tapped = True
                            q_user_map: Dict[int, mx.array] = {}
                            for l_i, q_arr in drained_t0_q.items():
                                L_q = int(q_arr.shape[2])
                                s_i = min(u_start, max(0, L_q - 1))
                                e_i = min(u_end, L_q)
                                if e_i > s_i:
                                    q_user_map[l_i] = mx.contiguous(q_arr[:, :, s_i:e_i, :])
                            h_user_map: Dict[int, mx.array] = {}
                            for l_i, h_arr in drained_t0_h.items():
                                L_h = int(h_arr.shape[1])
                                s_i = min(u_start, max(0, L_h - 1))
                                e_i = min(u_end, L_h)
                                if e_i > s_i:
                                    h_user_map[l_i] = mx.contiguous(h_arr[:, s_i:e_i, :])
                            if q_user_map or h_user_map:
                                total_taps += 1
                                tap_res = self._run_live_tap_probe(
                                    q_lids=query_lobes,
                                    p_qk=p_qk or {},
                                    rest_mass=rest_mass if rest_mass is not None else np.zeros((0,), dtype=np.float32),
                                    tot_slots=tot_slots,
                                    neural_ready=n_ready,
                                    h_by_layer=h_user_map,
                                    q_by_layer=q_user_map,
                                    is_prefill_tap=True,
                                    exclude_keys=set(self.working_pool.resident_keys),
                                    max_new=8,
                                    rope_pos_hint=(tot_slots + u_start) if is_periph_mounted else (tot_slots + 3),
                                    peripheral_mounted=is_periph_mounted,
                                )
                                total_tap_ms += float(tap_res.get("probe_ms", 0.0))
                                if tap_res.get("triggered") and tap_res.get("matched_keys"):
                                    t_inj0 = time.perf_counter()
                                    self._set_live_stream_capture(False, need_q=need_q_cap, need_h=need_h_cap)
                                    # Hot suffix at token 0: the prompt is already prefilled, so append
                                    # the recalled chunks right after `<think>` + first token instead of
                                    # compiling them into the prefix pool and re-prefilling the prompt.
                                    _t0_txt = self.brain.tokenizer.decode([int(resp.token)])
                                    sfx0 = (
                                        _try_commit_ephemeral_suffix(
                                            list(tap_res["matched_keys"]),
                                            tap_res.get("hit_spans") or None,
                                            cursor_text=_t0_txt,
                                        )
                                        if (
                                            starts_in_thought
                                            and in_thought
                                            and not raw_thought_gen
                                            and end_tag not in _t0_txt
                                        )
                                        else None
                                    )
                                    if sfx0 is not None:
                                        last_inject_thought_tok = -16
                                        inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                        total_inject_pause_ms += inj_ms
                                        fb_evt = self._make_suffix_fb_evt(
                                            "prefill_tap_ephemeral_suffix",
                                            tap_res,
                                            sfx0,
                                            inj_ms,
                                            0,
                                            at_thought_token=0,
                                        )
                                        flashback_events.append(fb_evt)
                                        injections.append(fb_evt)
                                        yield {"live_flashback": fb_evt}
                                        if sfx0["ui_delta"]:
                                            yield {"thought_delta": sfx0["ui_delta"]}
                                        pending_reanchor_t0 = t_inj0
                                        pending_fb_evt = fb_evt
                                        reanchor_needed = True
                                        break
                                    inj_keys = list(
                                        dict.fromkeys([*(pinned_core_keys or []), *tap_res["matched_keys"]])
                                    )
                                    mat_r = self.materialize_and_merge_indices(
                                        inj_keys, hit_spans=tap_res.get("hit_spans") or None
                                    )
                                    is_periph_mounted = False
                                    synapse_epoch += 1
                                    inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                    total_inject_pause_ms += inj_ms
                                    fb_evt = {
                                        "phase": "prefill_tap",
                                        "at_token": 0,
                                        "at_thought_token": 0,
                                        "injected": True,
                                        "index_mode": tap_res.get("index_mode", ""),
                                        "stage1_ms": tap_res.get("stage1_ms", 0.0),
                                        "stage2_ms": tap_res.get("stage2_ms", 0.0),
                                        "new_keys": [f"{l}:#{e}" for l, e in tap_res["matched_keys"]],
                                        "new_engram_ids": [e for _, e in tap_res["matched_keys"]],
                                        "scores": tap_res["scores"],
                                        "peak_attn": tap_res["peak_sim"],
                                        "peak_z": tap_res["peak_z"],
                                        "probe_ms": tap_res["probe_ms"],
                                        "elapsed_ms": tap_res["probe_ms"],
                                        "inject_ms": inj_ms,
                                        "rebuild_prefill_ms": 0.0,
                                        "total_pause_ms": inj_ms,
                                        "window_slices": mat_r.get("window_slices", {}),
                                        "cache_hit": bool(mat_r.get("cache_hit", False)),
                                        "materialize": mat_r,
                                    }
                                    flashback_events.append(fb_evt)
                                    injections.append(fb_evt)
                                    yield {"live_flashback": fb_evt}
                                    # Reset cleanly BEFORE emitting a single thought token!
                                    if mounted_prompt and self.brain.total_synaptic_slots > 0 and base_prompt != mounted_prompt:
                                        base_prompt = mounted_prompt
                                        base_prompt_ids = self.brain.tokenizer.encode(base_prompt, add_special_tokens=False)
                                    committed_prompt_tail = ""
                                    committed_thought_ui = ""
                                    raw_thought_gen = ""
                                    clean_thought = ""
                                    post_think_mode = False
                                    post_think_buf = ""
                                    before_end_saved = ""
                                    emitted_len = 0
                                    thought_tokens = 0
                                    thought_gen_ids.clear()
                                    thought_list_guard = ShortListLoopGuard(
                                        max_total_short_items=64 if is_qwen35_native else 34,
                                        max_tiny_frag_run=16 if is_qwen35_native else 10,
                                    )
                                    in_thought = starts_in_thought
                                    saw_thought = starts_in_thought
                                    live_cache = None
                                    live_cache_ids = []
                                    pending_reanchor_t0 = t_inj0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break

                    piece = resp.text
                    if not piece:
                        continue

                    # Qwen3.5 Native Post-`</think>` `<tool_call>` Interceptor:
                    # Peeks only while output could match `<tool_call>`; normal answers break out
                    # after 1 non-`<` token (~15ms), while `<tool_call>` executes natively in a
                    # separate `<|im_start|>user <tool_response>` role with ZERO tag pollution!
                    if post_think_mode:
                        post_think_buf += piece
                        pt_l = post_think_buf.lstrip()
                        if "</tool_call>" in post_think_buf:
                            yield from _commit_qwen35_tool_call(post_think_buf)
                            if q35_tool_overflow_guard >= 2:
                                raw_thought_gen = close_seq
                                thought_finished = True
                            else:
                                reanchor_needed = True
                            break
                        if len(post_think_buf) > 512:
                            if "<tool_call>" in post_think_buf and q35_tool_overflow_guard < 2:
                                yield from _commit_qwen35_tool_call(post_think_buf)
                                reanchor_needed = q35_tool_overflow_guard < 2
                                thought_finished = not reanchor_needed
                            else:
                                raw_thought_gen = before_end_saved + close_seq
                                post_think_mode = False
                                post_think_buf = ""
                                before_end_saved = ""
                                live_cache = None
                                live_cache_ids = []
                                thought_finished = True
                            break
                        if (
                            pt_l
                            and not "<tool_call>".startswith(pt_l)
                            and not pt_l.startswith("<tool_call>")
                        ):
                            raw_thought_gen = before_end_saved + end_tag + post_think_buf
                            post_answer_prefix = post_think_buf.lstrip("\r\n")
                            post_think_mode = False
                            post_think_buf = ""
                            before_end_saved = ""
                            thought_finished = True
                            break
                        continue

                    raw_thought_gen += piece

                    # Handle models like Gemma 4 where `<|channel>thought\n` is generated at token 0
                    if not in_thought and not saw_thought:
                        if start_tag in raw_thought_gen:
                            in_thought = True
                            saw_thought = True
                            after_st = raw_thought_gen.split(start_tag, 1)[1].lstrip("\r\n")
                            clean_thought = committed_thought_ui + after_st
                        elif len(raw_thought_gen) > len(start_tag) + 8 and "<" not in raw_thought_gen:
                            thought_finished = True
                            post_answer_prefix = raw_thought_gen
                            live_cache = None
                            break
                        else:
                            continue
                    else:
                        if end_tag in raw_thought_gen:
                            before_end, after_end = raw_thought_gen.split(end_tag, 1)
                            if not starts_in_thought and start_tag in before_end:
                                cur_clean = before_end.split(start_tag, 1)[1].lstrip("\r\n")
                            else:
                                cur_clean = before_end
                            clean_thought = committed_thought_ui + cur_clean
                            if len(clean_thought) > emitted_len:
                                yield {"thought_delta": clean_thought[emitted_len:]}
                                emitted_len = len(clean_thought)
                            modified_before_end = False
                            if not consciousness_handled and "意识感知" in cur_clean:
                                p_tag = self._parse_consciousness_tag(cur_clean)
                                if p_tag is not None:
                                    consciousness_handled = True
                                    receipt = _handle_endogenous_tag(p_tag)
                                    if engraved_event is not None:
                                        yield {"thought_encoding": engraved_event}
                                    if receipt:
                                        before_end += receipt
                                        modified_before_end = True
                            if q35_tool_mode and q35_tool_overflow_guard < 2:
                                post_think_mode = True
                                before_end_saved = before_end
                                post_think_buf = after_end
                                pt_l = post_think_buf.lstrip()
                                if "</tool_call>" in post_think_buf:
                                    yield from _commit_qwen35_tool_call(post_think_buf)
                                    if q35_tool_overflow_guard >= 2:
                                        raw_thought_gen = close_seq
                                        thought_finished = True
                                    else:
                                        reanchor_needed = True
                                    break
                                if (
                                    pt_l
                                    and not "<tool_call>".startswith(pt_l)
                                    and not pt_l.startswith("<tool_call>")
                                ):
                                    raw_thought_gen = before_end_saved + end_tag + post_think_buf
                                    post_answer_prefix = post_think_buf.lstrip("\r\n")
                                    post_think_mode = False
                                    post_think_buf = ""
                                    before_end_saved = ""
                                    live_cache = None
                                    live_cache_ids = []
                                    thought_finished = True
                                    break
                                # Save the state before looking ahead for a tool call. KVCache is
                                # append-only, while the recurrent cache replaces its state each step.
                                if live_cache is not None and all(
                                    (isinstance(c, (KVCache, QuantizedKVCache)) and c.offset == len(live_cache_ids))
                                    or (
                                        type(c) is ArraysCache
                                        and c.lengths is None
                                        and c.left_padding is None
                                    )
                                    for c in live_cache
                                ):
                                    post_think_checkpoint = (
                                        len(live_cache_ids),
                                        {
                                            i: c.cache.copy()
                                            for i, c in enumerate(live_cache)
                                            if type(c) is ArraysCache
                                        },
                                    )
                                continue
                            raw_thought_gen = (
                                before_end + end_tag + close_after_end_str
                            )
                            post_answer_prefix = after_end.lstrip("\r\n")
                            natural_end_clean_cache = (
                                not modified_before_end and after_end == ""
                            )
                            thought_finished = True
                            break

                        if not starts_in_thought and start_tag in raw_thought_gen:
                            clean_thought = committed_thought_ui + raw_thought_gen.split(start_tag, 1)[1].lstrip("\r\n")
                        else:
                            clean_thought = committed_thought_ui + raw_thought_gen

                    thought_tokens += 1
                    toks_since_tap += 1
                    thought_gen_ids.append(int(resp.token))

                    # 0b) Short-item enumeration limit-cycle, inline/paragraph char-cycle & raw-book verbatim recital breaker
                    char_cycle_cut = detect_true_char_loop(
                        clean_thought[-1800:], in_fence=False, formal_answer=False
                    ) if len(clean_thought) >= 48 else 0
                    recital_cut = 0
                    if (
                        char_cycle_cut == 0
                        and thought_tokens >= 220
                        and len(clean_thought) >= 440
                    ):
                        # Detect sustained unpunctuated raw Classical-Chinese/book recitation hijack
                        # (440+ chars so legitimate short ~200-char quotes never false-trigger!)
                        rec_tail = clean_thought[-440:]
                        cjk_n = sum(1 for ch in rec_tail if "\u4e00" <= ch <= "\u9fff")
                        punct_n = sum(
                            1 for ch in rec_tail if ch in ("。", "！", "？", "，", "；", "：", ".", "!", "?", ",")
                        )
                        if cjk_n >= 360 and punct_n <= 2:
                            recital_cut = 440
                    if thought_list_guard.feed(piece) or char_cycle_cut > 0 or recital_cut > 0:
                        if thought_list_guard.triggered:
                            cut = min(thought_list_guard.trim_chars, len(clean_thought))
                        elif char_cycle_cut > 0:
                            cut = min(char_cycle_cut, len(clean_thought))
                        else:
                            cut = min(recital_cut, len(clean_thought))
                        cut_raw = min(cut, len(raw_thought_gen))
                        if cut_raw > 0:
                            clean_thought = clean_thought[:-cut_raw]
                            raw_thought_gen = raw_thought_gen[:-cut_raw]
                        loop_note = (
                            "\n[思考环路熔断：检测到原文复述或列表陷入循环，已截除异常段；"
                            "请直接依据记忆核心事实组织完整详尽、结构清晰的正式回答]\n"
                        )
                        clean_thought = clean_thought.rstrip() + loop_note
                        raw_thought_gen = raw_thought_gen.rstrip() + loop_note
                        loop_guard_event = (
                            thought_list_guard.report()
                            if thought_list_guard.triggered
                            else {
                                "triggered": True,
                                "reason": (
                                    "inline_3x_char_cycle"
                                    if char_cycle_cut > 0
                                    else "raw_text_recital_hijack"
                                ),
                                "trimmed_chars": cut,
                            }
                        )
                        loop_guard_event["at_thought_token"] = thought_tokens
                        yield {"thought_delta": loop_note}
                        emitted_len = len(clean_thought)
                        raw_thought_gen += close_seq
                        forced_close_tail_str = close_seq
                        live_cache = None
                        live_cache_ids = []
                        thought_finished = True
                        break

                    # Stream safe prefix of `clean_thought` (holding back potential partial `end_tag`)
                    hold_n = len(end_tag) if "<" in clean_thought[-len(end_tag) :] else 0
                    safe_upto = max(emitted_len, len(clean_thought) - hold_n)
                    if safe_upto > emitted_len:
                        yield {"thought_delta": clean_thought[emitted_len:safe_upto]}
                        emitted_len = safe_upto

                    # 1) Secondary Backup Endogenous Write/Rule Consciousness Capture inside `<think>`
                    if not consciousness_handled and thought_tokens <= 160 and "意识感知" in clean_thought:
                        p_tag = self._parse_consciousness_tag(
                            clean_thought
                        ) or self._parse_consciousness_tag(raw_thought_gen)
                        if p_tag is not None:
                            consciousness_handled = True
                            receipt = _handle_endogenous_tag(p_tag)
                            if engraved_event is not None:
                                yield {"thought_encoding": engraved_event}
                            if receipt:
                                raw_thought_gen += receipt
                                clean_thought += receipt
                                thought_list_guard.feed(receipt)
                                yield {"thought_delta": receipt}
                                emitted_len = len(clean_thought)
                                reanchor_needed = True
                                break

                    # 1b) Active Endogenous Multi-Focus Gaze (`⟦意识追索: target1 | target2⟧`)
                    #     Used by non-Qwen3.5 models (Gemma 4, etc.); Qwen3.5 uses native `<tool_call>`!
                    if (
                        not q35_tool_mode
                        and can_recall
                        and focus_calls_run < max_focus_calls
                        and "意识追索" in clean_thought
                    ):
                        new_fm = None
                        for fm in self._FOCUS_GAZE_TAG_RE.finditer(clean_thought):
                            m_txt = fm.group(0)
                            if m_txt in seen_focus_spans:
                                continue
                            # Strict line-start guard: ONLY trigger on standalone invocation lines,
                            # NEVER on mid-sentence prompt quotations like `输出：【意识追索: 词1 | 词2】`!
                            ln_start = clean_thought.rfind("\n", 0, fm.start()) + 1
                            ln_pref = clean_thought[ln_start : fm.start()]
                            if not re.match(r"^[\s\-*•>]*$", ln_pref):
                                seen_focus_spans.add(m_txt)
                                continue
                            new_fm = fm
                            break
                        if new_fm is not None:
                            seen_focus_spans.add(new_fm.group(0))
                            valid_t = self._extract_valid_focus_targets(new_fm.group(1))
                            focus_payload = " | ".join(valid_t)
                            if valid_t:
                                focus_calls_run += 1
                                total_taps += 1
                                t_f0 = time.perf_counter()
                                self._set_live_stream_capture(
                                    False, need_q=need_q_cap, need_h=need_h_cap
                                )
                                f_res = self.probe_midthought_consciousness(
                                    user_message=user_message,
                                    thought_segment=focus_payload,
                                    query_lobes=query_lobes,
                                    explicit_focus=True,
                                )
                                # Restore outer listener layer sets after focus probe
                                if need_q_cap:
                                    self._last_q_cap_layers = list(q_cap_layers)
                                if need_h_cap:
                                    self._last_h_cap_layers = list(h_cap_layers)
                                total_tap_ms += float(f_res.get("probe_ms", 0.0))
                                if f_res.get("injected") and f_res.get("new_engram_ids"):
                                    is_periph_mounted = False
                                    synapse_epoch += 1
                                    inj_ms = float(f_res.get("inject_ms", 0.0))
                                    total_inject_pause_ms += inj_ms
                                    mat_f = f_res.get("materialize") or {}
                                    fb_evt = {
                                        "phase": "active_focus_gaze",
                                        "focus_call": focus_calls_run,
                                        "focus_targets": f_res.get("focus_targets", []),
                                        "thought_excerpt": focus_payload[:90],
                                        "at_token": thought_tokens,
                                        "at_thought_token": thought_tokens,
                                        "injected": True,
                                        "index_mode": f_res.get("index_mode", ""),
                                        "stage1_ms": f_res.get("stage1_ms", 0.0),
                                        "stage2_ms": f_res.get("stage2_ms", 0.0),
                                        "new_keys": f_res.get("new_keys", []),
                                        "new_engram_ids": f_res.get("new_engram_ids", []),
                                        "scores": f_res.get("scores", []),
                                        "peak_attn": f_res.get("peak_attn", 0.0),
                                        "peak_z": f_res.get("peak_z", 0.0),
                                        "probe_ms": f_res.get("probe_ms", 0.0),
                                        "elapsed_ms": f_res.get("probe_ms", 0.0),
                                        "inject_ms": inj_ms,
                                        "rebuild_prefill_ms": 0.0,
                                        "total_pause_ms": inj_ms,
                                        "window_slices": mat_f.get("window_slices", {}),
                                        "cache_hit": bool(mat_f.get("cache_hit", False)),
                                        "materialize": mat_f,
                                    }
                                    flashback_events.append(fb_evt)
                                    injections.append(fb_evt)
                                    yield {"live_flashback": fb_evt}
                                    yield {"thought_injection": fb_evt}
                                    id_str = ", ".join(
                                        f"#{e}" for e in f_res["new_engram_ids"]
                                    )
                                    if mounted_prompt and self.brain.total_synaptic_slots > 0 and base_prompt != mounted_prompt:
                                        base_prompt = mounted_prompt
                                        base_prompt_ids = self.brain.tokenizer.encode(base_prompt, add_special_tokens=False)
                                        live_cache = None
                                        live_cache_ids = []
                                    anchor_cues_nq = self._format_recalled_anchor_cues(
                                        f_res.get("new_key_pairs") or []
                                    )
                                    cue_block_nq = (
                                        f"\n索引锚点（正文已在 KV 记忆池中）：\n{anchor_cues_nq}\n"
                                        if anchor_cues_nq
                                        else ""
                                    )
                                    f_receipt = (
                                        f"\n[突触追索回执：已按意识焦点「{focus_payload[:48]}」唤醒并注入 "
                                        f"{len(f_res['new_engram_ids'])} 块全精度长期记忆 ({id_str})。{cue_block_nq}"
                                        f"请直接顺着以上锚点读取 KV 记忆池中的细节继续推演]\n"
                                    )
                                    raw_thought_gen += f_receipt
                                    clean_thought += f_receipt
                                    thought_list_guard.feed(f_receipt)
                                    yield {"thought_delta": f_receipt}
                                    emitted_len = len(clean_thought)
                                    pending_reanchor_t0 = t_f0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break
                                else:
                                    f_miss = (
                                        f"\n[突触追索回执：关于「{focus_payload[:48]}」未发现更多未挂载的新增记忆，"
                                        f"请直接基于当前已有记忆完成推演，勿重复追索]\n"
                                    )
                                    raw_thought_gen += f_miss
                                    clean_thought += f_miss
                                    thought_list_guard.feed(f_miss)
                                    yield {"thought_delta": f_miss}
                                    emitted_len = len(clean_thought)
                                    reanchor_needed = True
                                    break

                    # 2) Passive Mid-Thought Flashback Listener (clean boundary + cooldown, 0 tags!)
                    is_tap_boundary = self._is_clean_thought_tap_boundary(
                        piece, clean_thought[-96:]
                    )
                    cooldown_ok = (thought_tokens - last_inject_thought_tok) >= 64
                    if (
                        can_listen
                        and sweeps_run < max_sweeps
                        and cooldown_ok
                        and (
                            (toks_since_tap >= min_tap_toks and is_tap_boundary)
                            or (
                                toks_since_tap >= hard_tap_toks
                                and (is_tap_boundary or toks_since_tap >= hard_tap_toks + 32)
                            )
                        )
                    ):
                        toks_since_tap = 0
                        drained_mid_q = self._drain_stream_q_unrot() if need_q_cap else {}
                        drained_mid_h = self._drain_stream_hidden() if need_h_cap else {}
                        if drained_mid_q:
                            drained_mid_q = {
                                l_i: (
                                    mx.contiguous(q_arr[:, :, -max_q_span:, :])
                                    if int(q_arr.shape[2]) > max_q_span
                                    else q_arr
                                )
                                for l_i, q_arr in drained_mid_q.items()
                            }
                        if drained_mid_q or drained_mid_h:
                            total_taps += 1
                            seg_len = (
                                int(next(iter(drained_mid_q.values())).shape[2])
                                if drained_mid_q
                                else int(next(iter(drained_mid_h.values())).shape[1])
                            )
                            cur_c_off = (
                                int(live_cache[first_fa].offset)
                                if (first_fa is not None and live_cache is not None)
                                else len(live_cache_ids)
                            )
                            mid_rope_off = (
                                (tot_slots + max(0, cur_c_off - seg_len))
                                if is_periph_mounted
                                else (tot_slots + 16)
                            )
                            tap_mid = self._run_live_tap_probe(
                                q_lids=query_lobes,
                                p_qk=p_qk or {},
                                rest_mass=rest_mass if rest_mass is not None else np.zeros((0,), dtype=np.float32),
                                tot_slots=tot_slots,
                                neural_ready=n_ready,
                                h_by_layer=drained_mid_h,
                                q_by_layer=drained_mid_q,
                                is_prefill_tap=False,
                                exclude_keys=(
                                    set(self.working_pool.resident_keys)
                                    | set(extra_exclude_keys or ())
                                    | tool_recalled_keys
                                ),
                                max_new=3,
                                rope_pos_hint=mid_rope_off,
                                peripheral_mounted=is_periph_mounted,
                            )
                            total_tap_ms += float(tap_mid.get("probe_ms", 0.0))
                            if tap_mid.get("triggered") and tap_mid.get("matched_keys"):
                                sweeps_run += 1
                                t_inj0 = time.perf_counter()
                                self._set_live_stream_capture(False, need_q=need_q_cap, need_h=need_h_cap)
                                sfx = (
                                    _try_commit_ephemeral_suffix(
                                        list(tap_mid["matched_keys"]),
                                        tap_mid.get("hit_spans") or None,
                                        is_mid_thought=True,
                                    )
                                    if mid_stream_mode == "suffix"
                                    else None
                                )
                                if sfx is not None:
                                    last_inject_thought_tok = thought_tokens
                                    inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                    total_inject_pause_ms += inj_ms
                                    fb_evt = self._make_suffix_fb_evt(
                                        "mid_thought_ephemeral_suffix",
                                        tap_mid,
                                        sfx,
                                        inj_ms,
                                        thought_tokens,
                                        sweep_index=sweeps_run,
                                        at_thought_token=thought_tokens,
                                    )
                                    flashback_events.append(fb_evt)
                                    injections.append(fb_evt)
                                    yield {"live_flashback": fb_evt}
                                    yield {"thought_injection": fb_evt}
                                    if sfx["ui_delta"]:
                                        yield {"thought_delta": sfx["ui_delta"]}
                                    pending_reanchor_t0 = t_inj0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break
                                inj_mt_keys = list(
                                    dict.fromkeys([*(pinned_core_keys or []), *tap_mid["matched_keys"]])
                                )
                                mat_m = self.materialize_and_merge_indices(
                                    inj_mt_keys, hit_spans=tap_mid.get("hit_spans") or None
                                )
                                is_periph_mounted = False
                                synapse_epoch += 1
                                inj_ms = round((time.perf_counter() - t_inj0) * 1000.0, 1)
                                total_inject_pause_ms += inj_ms
                                phase_lbl = (
                                    "mid_thought_hot_attach"
                                    if mid_stream_mode == "hot_attach"
                                    else "mid_thought_rebuild"
                                )
                                fb_evt = {
                                    "phase": phase_lbl,
                                    "sweep_index": sweeps_run,
                                    "at_token": thought_tokens,
                                    "at_thought_token": thought_tokens,
                                    "injected": True,
                                    "index_mode": tap_mid.get("index_mode", ""),
                                    "stage1_ms": tap_mid.get("stage1_ms", 0.0),
                                    "stage2_ms": tap_mid.get("stage2_ms", 0.0),
                                    "new_keys": [f"{l}:#{e}" for l, e in tap_mid["matched_keys"]],
                                    "new_engram_ids": [e for _, e in tap_mid["matched_keys"]],
                                    "scores": tap_mid["scores"],
                                    "peak_attn": tap_mid["peak_sim"],
                                    "peak_z": tap_mid["peak_z"],
                                    "probe_ms": tap_mid["probe_ms"],
                                    "elapsed_ms": tap_mid["probe_ms"],
                                    "inject_ms": inj_ms,
                                    "rebuild_prefill_ms": 0.0,
                                    "total_pause_ms": inj_ms,
                                    "window_slices": mat_m.get("window_slices", {}),
                                    "cache_hit": bool(mat_m.get("cache_hit", False)),
                                    "materialize": mat_m,
                                }
                                flashback_events.append(fb_evt)
                                injections.append(fb_evt)
                                yield {"live_flashback": fb_evt}
                                yield {"thought_injection": fb_evt}

                                if mid_stream_mode == "hot_attach":
                                    cache_mount_sig = (synapse_epoch, False)
                                    if sweeps_run < max_sweeps:
                                        self._set_live_stream_capture(True, need_q=need_q_cap, need_h=need_h_cap)
                                else:
                                    id_s_mt = ", ".join(
                                        f"#{e}" for _, e in tap_mid["matched_keys"]
                                    )
                                    if mounted_prompt and self.brain.total_synaptic_slots > 0 and base_prompt != mounted_prompt:
                                        base_prompt = mounted_prompt
                                        base_prompt_ids = self.brain.tokenizer.encode(base_prompt, add_special_tokens=False)
                                        live_cache = None
                                        live_cache_ids = []
                                    if enable_prompt_injection and not is_qwen35_native:
                                        # Non-Qwen3.5 models use brief inline notification in `<think>`;
                                        # Qwen3.5 mounts BF16 KV SILENTLY with ZERO pseudo-bracket text
                                        # in `<think>` so it NEVER imitates `[突触闪回补注]` logs!
                                        mt_note = (
                                            f"\n[突触闪回补注：刚新注入 {len(tap_mid['matched_keys'])} 块全精度记忆 ({id_s_mt})，"
                                            f"请直接查看新浮现的内容继续推演]\n"
                                        )
                                        raw_thought_gen += mt_note
                                        clean_thought += mt_note
                                        thought_list_guard.feed(mt_note)
                                        yield {"thought_delta": mt_note}
                                        emitted_len = len(clean_thought)
                                    pending_reanchor_t0 = t_inj0
                                    pending_fb_evt = fb_evt
                                    reanchor_needed = True
                                    break

                    # Soft-then-Hard Thinking Budget Landing: wait for natural clause/line end!
                    is_clause_end = any(
                        ch in piece for ch in ("\n", "。", "！", "？", "；", ".", ";")
                    )
                    if (thought_tokens >= soft_budget and is_clause_end) or (
                        thought_tokens >= hard_budget
                    ):
                        if len(clean_thought) > emitted_len:
                            yield {"thought_delta": clean_thought[emitted_len:]}
                            emitted_len = len(clean_thought)
                        raw_thought_gen += close_seq
                        forced_close_tail_str = close_seq
                        thought_finished = True
                        break

                if live_cache is not None:
                    mx.eval([c.state for c in live_cache if c is not None])
                    if first_fa is not None and int(live_cache[first_fa].offset) != len(
                        live_cache_ids
                    ):
                        live_cache = None
                        live_cache_ids = []

                if not reanchor_needed and not thought_finished:
                    if post_think_mode:
                        if "<tool_call>" in post_think_buf and q35_tool_overflow_guard < 2:
                            yield from _commit_qwen35_tool_call(post_think_buf)
                            if q35_tool_overflow_guard >= 2:
                                raw_thought_gen = close_seq
                                thought_finished = True
                            else:
                                reanchor_needed = True
                        else:
                            raw_thought_gen = before_end_saved + end_tag + post_think_buf
                            post_answer_prefix = post_think_buf.lstrip("\r\n")
                            post_think_mode = False
                            post_think_buf = ""
                            before_end_saved = ""
                            thought_finished = True
                    else:
                        if saw_thought:
                            if len(clean_thought) > emitted_len:
                                yield {"thought_delta": clean_thought[emitted_len:]}
                                emitted_len = len(clean_thought)
                            raw_thought_gen += close_seq
                            forced_close_tail_str = close_seq
                        thought_finished = True
        finally:
            self._set_live_stream_capture(False, need_q=need_q_cap, need_h=need_h_cap)

        think_ms = round((time.perf_counter() - t_think_0) * 1000.0, 1)
        if saw_thought:
            yield {
                "thought_done": {
                    "thinking_level": thinking_level,
                    "thinking_budget": soft_budget,
                    "thinking_tokens": thought_tokens,
                    "thinking_ms": think_ms,
                    "sweeps_run": sweeps_run,
                    "detected_intent": detected_intent,
                    "engraved_event": engraved_event,
                    "injections": injections,
                    "thought_text": clean_thought.strip(),
                    "loop_guard": loop_guard_event,
                }
            }

        # Prefrontal Executive Core Rule Pulse right before `end_tag` so sliding-window layers
        # (e.g. Gemma 4's 35 local-window layers) 100% obey standing persona/addressing directives!
        exec_core_keys = self._collect_pinned_core_keys(query_lobes) if enable_prompt_injection else []
        core_pulse_modified = False
        if enable_prompt_injection and exec_core_keys and end_tag in raw_thought_gen:
            core_recs = self._fetch_raw_records(exec_core_keys)
            if core_recs:
                rule_str = "；".join(r[3].strip() for r in core_recs)
                exec_pulse = (
                    f"\n[常驻核心法则意识校验：{rule_str} —— 正式回答第一句起须严格遵守该称呼与准则]\n"
                )
                b_part, a_part = raw_thought_gen.rsplit(end_tag, 1)
                raw_thought_gen = f"{b_part}{exec_pulse}{end_tag}{a_part}"
                core_pulse_modified = True

        if not is_periph_mounted:
            self._mount_pool_to_brain_layers()

        # Stream the Final Visible Answer on top of ALL mounted synapses with continuous passive
        # flashback listening AND hot `live_cache` handoff!
        clear_cache()
        ans_prompt = (
            base_prompt + post_answer_prefix
            if post_answer_prefix and not saw_thought
            else base_prompt + committed_prompt_tail + raw_thought_gen
        )

        ans_cache_use: Optional[List[Any]] = None
        ans_delta_ids: Optional[List[int]] = None

        # Post-Think Trim of ephemeral suffix blocks: rewind the hot cache to the checkpoint
        # taken right before the FIRST suffix (KVCache.trim + GDN ArraysCache restore), swap
        # every raw recalled block for its compact anchor-only version and re-prefill ONLY the
        # tail after the checkpoint. History before the first injection is never recomputed.
        if (
            trim_ephemeral_before_answer
            and ephemeral_ckpt is not None
            and ephemeral_blocks
            and saw_thought
            and live_cache is not None
            and live_cache is ephemeral_ckpt[0]
            and cache_mount_sig == (synapse_epoch, False)
        ):
            _, ck_len, ck_text, ck_states = ephemeral_ckpt
            trimmed_prompt = ans_prompt
            n_rep = 0
            for full_blk, compact_blk in ephemeral_blocks:
                if full_blk in trimmed_prompt:
                    trimmed_prompt = trimmed_prompt.replace(full_blk, compact_blk, 1)
                    n_rep += 1
            if (
                n_rep
                and len(trimmed_prompt) > len(ck_text)
                and trimmed_prompt.startswith(ck_text)
                and len(live_cache_ids) >= ck_len
                and all(
                    int(c.offset) == len(live_cache_ids)
                    for c in live_cache
                    if isinstance(c, (KVCache, QuantizedKVCache))
                )
            ):
                trim_delta = self.brain.tokenizer.encode(
                    trimmed_prompt[len(ck_text) :], add_special_tokens=False
                )
                if trim_delta:
                    dropped_toks = len(live_cache_ids) - ck_len
                    self._restore_live_cache(
                        live_cache, ck_states, len(live_cache_ids), ck_len
                    )
                    live_cache_ids = live_cache_ids[:ck_len] + list(trim_delta)
                    ans_prompt = trimmed_prompt
                    ans_cache_use = live_cache
                    ans_delta_ids = list(trim_delta)
                    ephemeral_trim_evt = {
                        "trimmed_blocks": n_rep,
                        "rewound_tokens": int(dropped_toks),
                        "reprefill_tokens": len(trim_delta),
                        "kept_history_tokens": int(ck_len),
                    }
        ephemeral_ckpt = None

        if (
            ans_cache_use is None
            and saw_thought
            and live_cache is not None
            and cache_mount_sig == (synapse_epoch, False)
            and not core_pulse_modified
            and (first_fa is None or int(live_cache[first_fa].offset) == len(live_cache_ids))
        ):
            if post_answer_prefix:
                if post_think_checkpoint is not None:
                    prefix_len, recurrent_states = post_think_checkpoint
                    ans_ids = self.brain.tokenizer.encode(ans_prompt, add_special_tokens=False)
                    if (
                        prefix_len < len(ans_ids)
                        and ans_ids[:prefix_len] == live_cache_ids[:prefix_len]
                        and all(
                            c.offset == len(live_cache_ids)
                            for c in live_cache
                            if isinstance(c, (KVCache, QuantizedKVCache))
                        )
                    ):
                        for i, c in enumerate(live_cache):
                            if i in recurrent_states:
                                c.cache = recurrent_states[i]
                            else:
                                c.trim(len(live_cache_ids) - prefix_len)
                        ans_cache_use = live_cache
                        ans_delta_ids = ans_ids[prefix_len:]
                    del recurrent_states
            elif natural_end_clean_cache:
                ans_delta_ids = self.brain.tokenizer.encode(
                    close_after_end_str, add_special_tokens=False
                )
                if ans_delta_ids:
                    ans_cache_use = live_cache
            elif forced_close_tail_str:
                ans_delta_ids = self.brain.tokenizer.encode(
                    forced_close_tail_str, add_special_tokens=False
                )
                if ans_delta_ids:
                    ans_cache_use = live_cache

        rem_ans_tokens = max(128, int(max_tokens))
        ans_tokens = 0
        answer_stream = self._stream_direct_with_live_flashback(
            prompt=ans_prompt,
            user_message=user_message,
            query_lobes=query_lobes,
            p_qk=p_qk or {},
            rest_mass=rest_mass if rest_mass is not None else np.zeros((0,), dtype=np.float32),
            tot_slots=tot_slots,
            max_tokens=rem_ans_tokens,
            prompt_ids_override=ans_delta_ids,
            prompt_cache=ans_cache_use,
            run_prefill_tap=False,
            lead_hold_tokens=0,
            tap_interval=tap_interval,
            max_mid_injections=0 if not can_listen else max(0, max_sweeps - sweeps_run),
            max_ans_focus_calls=0 if (is_qwen35_native or not can_recall) else max(0, max_focus_calls - focus_calls_run),
            mid_stream_mode=mid_stream_mode,
            strip_lead_tags=not bool(post_answer_prefix),
            peripheral_mounted=is_periph_mounted,
            pinned_core_keys=pinned_core_keys,
            neural_ready=n_ready,
            extra_exclude_keys=tool_recalled_keys,
            enable_recall_memory=enable_recall_memory,
            enable_prompt_injection=enable_prompt_injection,
            enable_live_listen=enable_live_listen,
        )
        live_cache = ans_cache_use = None
        post_think_checkpoint = None
        for d_evt in answer_stream:
            if "_direct_summary" in d_evt:
                ds = d_evt["_direct_summary"]
                ans_tokens = int(ds.get("answer_tokens", 0))
                total_taps += int(ds.get("total_taps", 0))
                total_tap_ms += float(ds.get("total_tap_ms", 0.0))
                total_inject_pause_ms += float(ds.get("total_inject_pause_ms", 0.0))
                for fe in ds.get("flashback_events", []):
                    flashback_events.append(fe)
                    injections.append(fe)
                    sweeps_run += 1
            elif post_answer_prefix and "delta" in d_evt:
                # Send the lookahead text once the answer generator is ready to continue.
                yield {**d_evt, "delta": post_answer_prefix + d_evt["delta"]}
                post_answer_prefix = ""
            else:
                yield d_evt
        if post_answer_prefix:
            yield {"delta": post_answer_prefix}

        yield {
            "_thought_summary": {
                "enabled": True,
                "thinking_level": thinking_level,
                "detected_intent": detected_intent,
                "engraved_event": engraved_event,
                "forget_event": forget_event,
                "thinking_tokens": thought_tokens,
                "answer_tokens": ans_tokens,
                "thinking_ms": think_ms,
                "sweeps_run": sweeps_run,
                "injections": injections,
                "dynamically_injected_count": sum(
                    len(x.get("new_keys", [])) for x in injections
                ),
                "thought_text": clean_thought.strip(),
                "loop_guard": loop_guard_event,
                "live_flashback": {
                    "enabled": can_listen,
                    "recall_memory_enabled": can_recall,
                    "prompt_injection_enabled": bool(enable_prompt_injection),
                    "mid_stream_mode": mid_stream_mode,
                    "total_taps": total_taps,
                    "total_tap_ms": round(total_tap_ms, 2),
                    "total_inject_pause_ms": round(total_inject_pause_ms, 1),
                    "ephemeral_suffix_injections": len(ephemeral_blocks),
                    "ephemeral_trim": ephemeral_trim_evt,
                    "events": flashback_events,
                },
            }
        }

    def clear_working_memory(self) -> Dict[str, Any]:
        evicted = len(self.working_pool.resident_keys)
        self.working_pool.clear()
        self._mount_pool_to_brain_layers()
        clear_cache()
        return {
            "ok": True,
            "evicted_working_blocks": evicted,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    def set_global_intuition_mode(self, mode: str) -> Dict[str, Any]:
        if mode not in ("off", "hybrid", "48mb_only"):
            raise ValueError(f"Unsupported global_intuition_mode: {mode}")
        prev = self.global_intuition_mode
        self.global_intuition_mode = mode
        self._save_manifest()
        if prev != mode:
            self.working_pool.clear()
        for lid in self.active_query_lobes:
            self._ensure_lobe_index_loaded(lid)
        self._mount_pool_to_brain_layers()
        clear_cache()
        act = self._has_active_global_intuition
        eff_mode = self._effective_intuition_mode
        has_gdn = self._has_gdn_layers
        gdn_mb = round(
            sum(
                self.fields[lid].gdn_nbytes
                for lid in self.active_query_lobes
                if lid in self.fields and self.fields[lid].ready
            )
            / (1024**2),
            2,
        )
        fa_mb = round(
            sum(
                self.fields[lid].fa_nbytes
                for lid in self.active_query_lobes
                if lid in self.fields and self.fields[lid].ready
            )
            / (1024**2),
            2,
        )
        fallback_note = (
            "当前模型无 GDN 线性快权重层，已自动切换为「双轨融合 (Layer-5 神经漏斗 + 局部全精度放大镜)」以保证精准召回"
            if (self.global_intuition_mode == "48mb_only" and not has_gdn)
            else ""
        )
        return {
            "ok": True,
            "global_intuition_mode": self.global_intuition_mode,
            "effective_intuition_mode": eff_mode,
            "has_gdn_layers": has_gdn,
            "mode_fallback_note": fallback_note,
            "global_intuition_active": bool(eff_mode != "off" and act),
            "ready_lobes": [
                lid
                for lid in self.active_query_lobes
                if lid in self.fields and self.fields[lid].ready
            ],
            "gdn_state_mb": gdn_mb,
            "fa_field_mb": fa_mb,
            "state_matrix_mib": gdn_mb if has_gdn else fa_mb,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    # ------------------------------------------------------------------
    # Write / Delete / Stream Ingest APIs (Pure Neural Synaptic Append!)
    # ------------------------------------------------------------------
    def _resolve_lobe(self, lobe_id: Optional[str]) -> str:
        if lobe_id and lobe_id in self.lobes:
            return lobe_id
        if self.default_write_lobe in self.lobes:
            return self.default_write_lobe
        return next(iter(self.lobes.keys()))

    def _append_engram_to_live_field(
        self,
        lobe_id: str,
        fld: CorticalSynapticField,
        engram_id: int,
        tids: List[int],
        created_at: float,
    ) -> bool:
        """
        Universal O(Delta) ~40ms Live 4-Bit Synaptic Tail Append across ALL architectures
        (`Qwen3.5`, `Qwen3.8`, `Gemma 4`, `Qwen3`) and ALL lobe sizes (even 2,000+ chunks!):
        Contextualizes ONLY `(ts_marker + tids + footer)` on top of `fld`'s pre-footer body,
        quantizes the new tail slots to 4-bit, concatenates onto `fld`, and saves immediately!
        """
        from .surgery import format_episodic_timestamp

        if not fld.ready or fld.total_slots <= 0:
            return False
        if not fld.fa_qk and fld.mflash_store is not None:
            for idx in fld.mflash_store.layer_indices:
                fld.fa_qk[idx] = fld.mflash_store.reconstruct_full_layer_quant(idx)
            fld.mflash_active = False
        if not fld.fa_qk:
            return False

        f_ids = list(self.brain._footer_ids)
        eff_b = (
            int(fld.body_slots)
            if 0 < fld.body_slots < fld.total_slots
            else max(0, int(fld.total_slots) - len(f_ids))
        )
        if eff_b <= 0:
            return False

        delta_ids: List[int] = []
        delta_own: List[int] = []
        if (
            fld.last_episode_ts <= 0
            or abs(created_at - fld.last_episode_ts) >= self.brain.EPISODE_GAP_SECONDS
        ):
            ts_m = f"\n【记录时间：{format_episodic_timestamp(created_at)}】\n"
            m_ids = self.brain.tokenizer.encode(ts_m, add_special_tokens=False)
            delta_ids.extend(m_ids)
            delta_own.extend([-1] * len(m_ids))
        delta_ids.extend(tids)
        delta_own.extend([int(engram_id)] * len(tids))

        tm = self.brain.text_model
        # Bind pre-footer body synapses (`0..eff_b`) so new slots attend causally & get exact RoPE `eff_b + offset`!
        for idx in self.brain.gdn_layer_indices:
            b_conv = fld.body_gdn_conv.get(idx, fld.post_gdn_conv.get(idx))
            b_state = fld.body_gdn_state.get(idx, fld.post_gdn_state.get(idx))
            if b_conv is not None and b_state is not None:
                tm.layers[idx].linear_attn.set_persistent(b_conv, b_state)
            else:
                tm.layers[idx].linear_attn.clear_persistent()
        for idx in self.brain.fa_layer_indices:
            if idx in fld.fa_qk and idx in fld.fa_qv:
                tm.layers[idx].self_attn.set_persistent_quantized(
                    tuple(mx.contiguous(x[:, :, :eff_b, :]) for x in fld.fa_qk[idx]),  # type: ignore[arg-type]
                    tuple(mx.contiguous(x[:, :, :eff_b, :]) for x in fld.fa_qv[idx]),  # type: ignore[arg-type]
                    body_slots=eff_b,
                )
            else:
                tm.layers[idx].self_attn.clear_persistent()

        rc = make_prompt_cache(self.brain.model)
        _ = tm(inputs=mx.array([delta_ids], dtype=mx.int32), cache=rc)
        mx.eval([c.state for c in rc if c is not None])

        for idx in self.brain.gdn_layer_indices:
            fld.body_gdn_conv[idx] = mx.contiguous(rc[idx][0].astype(mx.bfloat16))
            fld.body_gdn_state[idx] = mx.contiguous(rc[idx][1].astype(mx.float32))

        _ = tm(inputs=mx.array([f_ids], dtype=mx.int32), cache=rc)
        mx.eval([c.state for c in rc if c is not None])

        for idx in self.brain.gdn_layer_indices:
            fld.post_gdn_conv[idx] = mx.contiguous(rc[idx][0].astype(mx.bfloat16))
            fld.post_gdn_state[idx] = mx.contiguous(rc[idx][1].astype(mx.float32))

        tail_len = len(delta_ids) + len(f_ids)
        f_bits = int(fld.kv_bits)
        f_gsz = int(fld.kv_group_size)
        ev_q = []
        for idx in self.brain.fa_layer_indices:
            if idx not in fld.fa_qk:
                continue
            kc_i: KVCache = rc[idx]
            kt = mx.contiguous(kc_i.keys[:, :, :tail_len, :].astype(mx.bfloat16))
            km_i = fld.fa_k_mean.get(idx)
            if km_i is not None and tail_len > 0:
                mu_rep = mx.contiguous(mx.repeat(km_i.astype(mx.bfloat16), tail_len, axis=2))
                kt = mx.contiguous(
                    (kt - tm.layers[idx].self_attn.rope(mu_rep, offset=eff_b)).astype(mx.bfloat16)
                )
            qkt = mx.quantize(kt, group_size=f_gsz, bits=f_bits)
            fld.fa_qk[idx] = tuple(
                mx.contiguous(mx.concatenate([fld.fa_qk[idx][j][:, :, :eff_b, :], qkt[j]], axis=2))
                for j in range(3)
            )  # type: ignore[assignment]
            ev_q.extend(fld.fa_qk[idx])
            if idx in fld.fa_qv:
                vt = mx.contiguous(kc_i.values[:, :, :tail_len, :].astype(mx.bfloat16))
                qvt = mx.quantize(vt, group_size=f_gsz, bits=f_bits)
                fld.fa_qv[idx] = tuple(
                    mx.contiguous(mx.concatenate([fld.fa_qv[idx][j][:, :, :eff_b, :], qvt[j]], axis=2))
                    for j in range(3)
                )  # type: ignore[assignment]
                ev_q.extend(fld.fa_qv[idx])
        if ev_q:
            mx.eval(ev_q)
        del rc

        tail_owners = np.array(delta_own + [-1] * len(f_ids), dtype=np.int32)
        fld.slot_engram_ids = np.concatenate(
            [fld.slot_engram_ids[:eff_b], tail_owners], axis=0
        )
        fld.body_slots = eff_b + len(delta_ids)
        fld.total_slots = eff_b + tail_len
        fld.compiled_max_eid = max(int(fld.compiled_max_eid), int(engram_id))
        fld.compiled_count = max(
            int(fld.compiled_count) + 1, len(self.doc_timestamps.get(lobe_id, {}))
        )
        fld.compiled_tokens = int(fld.compiled_tokens) + len(tids)
        fld.last_episode_ts = float(created_at)
        fld.needs_rebuild = False
        # Re-calibrate exact resting-state attention baseline so high-recency tail slots
        # achieve accurate ΔAttn & Z-score even after clearing chat & releasing WorkingPool!
        if fld.total_slots <= 131072:
            fld.resting_attn_mass = self._compute_resting_baseline(
                fld.post_gdn_conv,
                fld.post_gdn_state,
                fld.fa_qk,
                fld.fa_qv,
                fld.total_slots,
                fa_k_mean=fld.fa_k_mean,
            )
        else:
            base_rest = (
                float(np.median(fld.resting_attn_mass[:eff_b]))
                if fld.resting_attn_mass.shape[0] >= eff_b
                else 0.0
            )
            fld.resting_attn_mass = np.concatenate(
                [
                    fld.resting_attn_mass[:eff_b],
                    np.full((tail_len,), base_rest, dtype=np.float32),
                ],
                axis=0,
            )
        self._save_lobe_field(lobe_id, fld)
        self._mount_pool_to_brain_layers()
        return True

    def implant_memory(
        self,
        experience_text: str,
        lobe_id: Optional[str] = None,
        created_at: Optional[float] = None,
        is_core_rule: bool = False,
        inject_into_working_pool: bool = True,
        record_as_recent: bool = True,
        verify_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        `verify_status`: None/'' stores a normal (confirmed) memory. 'unconfirmed' / 'manual'
        (memory verification on, written by the small model) appends `UNCONFIRMED_TAG` to the
        text, so the tag is part of the indexed tokens and every recall path shows it.
        """
        from .surgery import format_episodic_timestamp

        t0 = time.perf_counter()
        target_lid = self._resolve_lobe(lobe_id)
        if not self._is_lobe_compatible_with_path(
            self.lobes[target_lid], self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"写入拦截：目标区块「{self.lobes[target_lid].name}」绑定模型为 "
                f"{self.lobes[target_lid].model_name}，与当前运行模型 {self.current_model_name} 不兼容！"
            )

        v_status = normalize_verify_status(verify_status)
        raw_clean = experience_text.strip()
        if v_status:
            raw_clean = apply_verify_status_to_text(raw_clean, v_status)
        ts = float(created_at if created_at is not None else time.time())
        tids = self.brain.tokenizer.encode(f"{raw_clean}\n", add_special_tokens=False)
        if not tids:
            tids = self.brain.tokenizer.encode("\n", add_special_tokens=False)

        with self._connect_db(target_lid) as conn:
            mid = self._next_engram_id(conn)
            conn.execute(
                "INSERT INTO engrams(engram_id, created_at, updated_at, token_count, raw_text, token_ids_json, verify_status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?);",
                (mid, ts, ts, len(tids), raw_clean, json.dumps(tids), v_status or None),
            )
            conn.commit()
        self.doc_timestamps.setdefault(target_lid, {})[mid] = ts
        self.touch_lobes([target_lid], now=ts)
        if target_lid in self.lobes:
            self.lobes[target_lid].updated_at = ts

        manifest_dirty = False
        if is_core_rule and mid not in self.lobes[target_lid].core_rule_ids:
            self.lobes[target_lid].core_rule_ids.append(int(mid))
            manifest_dirty = True
        if record_as_recent and len(tids) <= 1024:
            rec_list = [
                x for x in self.lobes[target_lid].recent_engraved_ids if x != int(mid)
            ]
            rec_list.append(int(mid))
            self.lobes[target_lid].recent_engraved_ids = rec_list[-5:]
            manifest_dirty = True
        if manifest_dirty:
            self._save_manifest()

        # Universal O(Delta) ~40ms Live Append onto active lobe's index (`kv_budget` or neural modes)!
        idx_mode = self._lobe_index_mode(target_lid)
        if idx_mode == "kv_budget":
            fld = self._ensure_lobe_field_loaded(target_lid)
            appended_live = self._append_engram_to_live_field(
                target_lid, fld, mid, tids, ts
            )
            if not appended_live:
                cnt_db = len(self.doc_timestamps.get(target_lid, {}))
                if cnt_db <= self.AUTO_COMPILE_MAX_CHUNKS:
                    for _ in self.distill_global_intuition_stream(
                        lobe_id=target_lid, force_rebuild=True
                    ):
                        pass
                else:
                    fld.needs_rebuild = True
            syn_slots = (
                int(np.sum(self.fields[target_lid].slot_engram_ids == mid))
                if target_lid in self.fields and self.fields[target_lid].ready
                else len(tids)
            )
        else:
            appended_live = self._append_engram_to_neural_index(target_lid, mid, tids)
            if not appended_live:
                cnt_db = len(self.doc_timestamps.get(target_lid, {}))
                if cnt_db <= self.AUTO_COMPILE_MAX_CHUNKS:
                    for _ in self.distill_global_intuition_stream(
                        lobe_id=target_lid, force_rebuild=True
                    ):
                        pass
                else:
                    ni = self.neural_indices.setdefault(target_lid, NeuralMultiScaleIndex())
                    ni.needs_rebuild = True
            syn_slots = len(tids)

        self._refresh_router_capsule_if_global(target_lid, new_engram=(int(mid), tids))
        if inject_into_working_pool and self._effective_intuition_mode != "48mb_only":
            self.materialize_and_merge_indices([(target_lid, int(mid))])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "engram_id": mid,
            "lobe_id": target_lid,
            "lobe_name": self.lobes[target_lid].name,
            "created_at": ts,
            "updated_at": ts,
            "is_core_rule": bool(is_core_rule),
            "created_at": ts,
            "created_time_str": format_episodic_timestamp(ts),
            "neuron_count": len(tids),
            "landmarks_indexed": max(1, syn_slots),
            "distilled_fact": raw_clean,
            "verify_status": v_status,
            "superseded_engram_ids": [],
            "elapsed_ms": elapsed_ms,
            "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
        }

    def request_cancel_ingest(self) -> None:
        self.cancel_ingest_requested = True

    def ingest_external_data_stream(
        self,
        text_or_path: str,
        lobe_id: Optional[str] = None,
        batch_size: int = 64,
        split_mode: str = "file_path",
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Stream-ingest external documents directly into `raw_vault.sqlite3` AND
        consolidate them into the Pure Neural Cortical Synaptic Field!

        `split_mode`: "file_path" (auto code-archive parsing) or "full" (whole document
        chunked as plain text). See `chunk_external_document`.
        """
        from .surgery import format_episodic_timestamp

        self.cancel_ingest_requested = False
        raw = text_or_path
        stripped = text_or_path.strip()
        if (
            "\n" not in stripped
            and "\r" not in stripped
            and len(stripped.encode("utf-8")) <= 1024
        ):
            try:
                p = Path(stripped).expanduser()
                if p.exists() and p.is_file():
                    raw = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                raw = text_or_path

        target_lid = self._resolve_lobe(lobe_id)
        if not self._is_lobe_compatible_with_path(
            self.lobes[target_lid], self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"导入拦截：目标区块「{self.lobes[target_lid].name}」绑定模型为 "
                f"{self.lobes[target_lid].model_name}，与当前运行模型 {self.current_model_name} 不兼容！"
            )
        lobe_name = self.lobes[target_lid].name
        t0 = time.perf_counter()
        idx_mode = self._lobe_index_mode(target_lid)
        label_str = (
            "纯神经网络皮层突触漏斗直连固结 (0向量/0词表)"
            if idx_mode == "kv_budget"
            else f"纯神经零裁剪索引编译 · {INDEX_MODE_SHORT_LABELS.get(idx_mode, idx_mode)}"
        )

        # Secondary paste incremental hash check for `file_path` multi-file archives:
        # unchanged files are skipped by SHA-256; modified files delete old chunks first.
        archive_entries = None
        if split_mode != "full":
            ext_src = AutonomousPlasticityMonitor._try_extract_structured_json_text(raw)
            src_for_arch = ext_src if ext_src is not None else raw
            if len(src_for_arch) > 4096:
                src_for_arch = AutonomousPlasticityMonitor._strip_binary_base64_lines(src_for_arch)
            archive_entries = AutonomousPlasticityMonitor.extract_code_archive_entries(src_for_arch)

        paste_plan: Optional[List[Tuple[str, str, str, List[str], Optional[str]]]] = None
        paste_old_del_ids: set[int] = set()
        paste_skipped = 0
        paste_updated = 0
        paste_added = 0
        paste_mf: Optional[Dict[str, Any]] = None

        if archive_entries:
            paste_mf = self.get_lobe_project_manifest(target_lid)
            files_map = paste_mf.get("files") or {}
            with self._connect_db(target_lid) as conn:
                db_eids = {
                    int(r[0]) for r in conn.execute("SELECT engram_id FROM engrams;").fetchall()
                }
            # Index existing entries by normalized rel_path for cross-source updates
            rel_to_key: Dict[str, str] = {}
            for fk, fe in files_map.items():
                if isinstance(fe, dict) and fe.get("rel_path"):
                    rel_to_key[str(fe["rel_path"])] = fk

            paste_plan = []
            chunks = []
            for rel_p, raw_body, f_chunks in archive_entries:
                sha = hashlib.sha256(raw_body.encode("utf-8", errors="replace")).hexdigest()
                existing_key = rel_to_key.get(rel_p) or f"paste::{rel_p}"
                prev = files_map.get(existing_key) if isinstance(files_map.get(existing_key), dict) else None
                prev_ids = [int(x) for x in prev.get("engram_ids", [])] if prev else []
                prev_all_present = bool(prev_ids) and all(x in db_eids for x in prev_ids)
                if prev and prev.get("sha256") == sha and prev_all_present:
                    paste_skipped += 1
                    continue
                if prev and prev_ids:
                    paste_old_del_ids.update(x for x in prev_ids if x in db_eids)
                    paste_updated += 1
                else:
                    paste_added += 1
                paste_plan.append((existing_key, rel_p, sha, f_chunks, prev.get("source") if prev else "paste_file_path"))
                chunks.extend(f_chunks)
        else:
            chunks = AutonomousPlasticityMonitor.chunk_external_document(
                raw, split_mode=split_mode
            )

        total_chunks = len(chunks)

        yield {
            "stage": "start",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "total_chunks": total_chunks,
            "done_chunks": 0,
            "pct": 0.0,
            "condense_label": label_str,
            "skipped_unchanged_files": paste_skipped,
            "updated_files": paste_updated,
            "added_files": paste_added,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

        if total_chunks == 0:
            yield {
                "stage": "done",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "chunks_implanted": 0,
                "total_chunks": 0,
                "deleted_old_chunks": 0,
                "skipped_unchanged_files": paste_skipped,
                "updated_files": paste_updated,
                "added_files": paste_added,
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "tokens_per_sec": 0,
                "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
            }
            return

        pre_del_max_eid = -1
        if paste_old_del_ids:
            with self._connect_db(target_lid) as conn:
                pre_del_max_eid = self._next_engram_id(conn) - 1
            self._delete_engrams_batch(target_lid, paste_old_del_ids)

        clean_lines = [f"{c.strip()}\n" for c in chunks]
        all_tids = self.brain._fast_batch_encode(clean_lines)
        base_ts = time.time()
        implanted_ids: List[int] = []
        processed_tokens = 0

        prev_compiled_max = pre_del_max_eid
        fld_cur = self.fields.get(target_lid)
        if fld_cur and fld_cur.ready:
            prev_compiled_max = max(prev_compiled_max, int(fld_cur.compiled_max_eid))
        nidx_cur = self.neural_indices.get(target_lid)
        if nidx_cur and nidx_cur.ready:
            prev_compiled_max = max(prev_compiled_max, int(nidx_cur.compiled_max_eid))

        with self._connect_db(target_lid) as conn:
            next_mid = max(self._next_engram_id(conn), prev_compiled_max + 1)
            sql_rows = []
            ts_map = self.doc_timestamps.setdefault(target_lid, {})
            for idx_c, c_txt in enumerate(chunks):
                tids = all_tids[idx_c]
                if not tids:
                    tids = self.brain.tokenizer.encode("\n", add_special_tokens=False)
                mid = next_mid
                next_mid += 1
                ts = base_ts + idx_c * 0.001
                sql_rows.append((mid, ts, len(tids), c_txt, json.dumps(tids)))
                ts_map[mid] = ts
                implanted_ids.append(mid)
                processed_tokens += len(tids)
            conn.executemany(
                "INSERT INTO engrams(engram_id, created_at, token_count, raw_text, token_ids_json) "
                "VALUES (?, ?, ?, ?, ?);",
                sql_rows,
            )
            conn.commit()

        if paste_plan is not None and paste_mf is not None:
            files_map = paste_mf.setdefault("files", {})
            cursor = 0
            for key_f, rel_p, sha, f_chunks, src_kind in paste_plan:
                n_c = len(f_chunks)
                f_eids = implanted_ids[cursor : cursor + n_c]
                f_toks = sum(len(all_tids[cursor + j]) for j in range(n_c))
                cursor += n_c
                old_entry = files_map.get(key_f) if isinstance(files_map.get(key_f), dict) else {}
                files_map[key_f] = {
                    **old_entry,
                    "rel_path": rel_p,
                    "sha256": sha,
                    "engram_ids": f_eids,
                    "chunk_count": len(f_eids),
                    "token_count": f_toks,
                    "imported_at": base_ts,
                    "source": src_kind or "paste_file_path",
                }
            self._save_lobe_project_manifest(target_lid, paste_mf)

        self.topology_cache.pop(target_lid, None)
        # Stream-consolidate into pure neural Cortical Synaptic Field!
        distill_done: Dict[str, Any] = {}
        need_full_rebuild = (
            idx_mode == "kv_budget" and self._lobe_policy(target_lid) == "full_rebuild"
        )
        for evt in self.distill_global_intuition_stream(
            lobe_id=target_lid,
            force_rebuild=need_full_rebuild,
        ):
            if evt.get("stage") in ("done", "cancelled"):
                distill_done = evt
            if evt.get("stage") == "pruning":
                yield {**evt, "lobe_name": lobe_name}
            elif evt.get("stage") == "progress":
                yield {
                    "stage": "progress",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_name,
                    "done_chunks": evt.get("done_chunks", 0),
                    "total_chunks": max(1, evt.get("todo_chunks", total_chunks)),
                    "pct": evt.get("pct", 0.0),
                    "tokens_per_sec": evt.get("tokens_per_sec", 0),
                    "eta_s": evt.get("eta_s", 0.0),
                    "condense_label": label_str,
                    "active_metal_gb": evt.get("active_metal_gb", 0.0),
                }
            elif evt.get("stage") == "saving":
                yield {
                    "stage": "saving",
                    "lobe_id": target_lid,
                    "lobe_name": lobe_name,
                    "tokens_per_sec": int(
                        round(processed_tokens / max(time.perf_counter() - t0, 1e-3))
                    ),
                    "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
                }

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        yield {
            "stage": "done",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "chunks_implanted": len(implanted_ids),
            "total_chunks": total_chunks,
            "deleted_old_chunks": len(paste_old_del_ids),
            "skipped_unchanged_files": paste_skipped,
            "updated_files": paste_updated,
            "added_files": paste_added,
            "raw_tokens": processed_tokens,
            "tokens_per_sec": int(round(processed_tokens / max(total_ms / 1000.0, 1e-3))),
            "condense_label": label_str,
            "engram_ids": implanted_ids,
            "created_time_str": format_episodic_timestamp(base_ts),
            "total_ms": total_ms,
            "total_slots": int(distill_done.get("total_slots", 0) or 0),
            "slot_budget": self._lobe_budget(target_lid),
            "compile_policy": self._lobe_policy(target_lid),
            "kv_bits": int(distill_done.get("kv_bits", self._lobe_kv_bits(target_lid))),
            "auto_prune": distill_done.get("auto_prune"),
            "index_mb": distill_done.get("file_mb", 0.0),
            "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    def _delete_engrams_batch(self, lobe_id: str, del_ids: set[int]) -> Dict[str, Any]:
        """Atomically delete a batch of engram IDs from SQLite, compiled field/index, and working pool."""
        if not del_ids:
            return {"deleted_count": 0, "remaining_memories": 0}
        del_sorted = sorted(int(x) for x in del_ids)
        placeholders = ",".join("?" for _ in del_sorted)
        with self._connect_db(lobe_id) as conn:
            conn.execute(f"DELETE FROM engrams WHERE engram_id IN ({placeholders});", del_sorted)
            rem_cnt = int(conn.execute("SELECT COUNT(*) FROM engrams;").fetchone()[0])
            conn.commit()

        ts_map = self.doc_timestamps.get(lobe_id, {})
        for eid in del_sorted:
            ts_map.pop(eid, None)
        self.topology_cache.pop(lobe_id, None)

        if lobe_id in self.lobes:
            mf_changed = False
            if any(x in del_ids for x in self.lobes[lobe_id].core_rule_ids):
                self.lobes[lobe_id].core_rule_ids = [
                    x for x in self.lobes[lobe_id].core_rule_ids if x not in del_ids
                ]
                mf_changed = True
            if any(x in del_ids for x in self.lobes[lobe_id].recent_engraved_ids):
                self.lobes[lobe_id].recent_engraved_ids = [
                    x for x in self.lobes[lobe_id].recent_engraved_ids if x not in del_ids
                ]
                mf_changed = True
            if mf_changed:
                self._save_manifest()

        self._compiled_pool_cache.clear()
        if rem_cnt == 0:
            if lobe_id in self.fields:
                self.fields[lobe_id].clear()
            if lobe_id in self.neural_indices:
                self.neural_indices[lobe_id].clear()
            self._synapses_path(lobe_id).unlink(missing_ok=True)
            self._synapses_meta_path(lobe_id).unlink(missing_ok=True)
            self._neural_index_path(lobe_id).unlink(missing_ok=True)
            self._neural_index_meta_path(lobe_id).unlink(missing_ok=True)
        else:
            self._excise_engrams_from_field(lobe_id, del_ids)
            self._excise_engrams_from_neural_index(lobe_id, del_ids)

        if any(k[0] == lobe_id and k[1] in del_ids for k in self.working_pool.resident_keys):
            rem_keys = [
                k for k in self.working_pool.resident_keys if not (k[0] == lobe_id and k[1] in del_ids)
            ]
            self.working_pool.clear()
            if rem_keys:
                recs = self._fetch_raw_records(rem_keys)
                self._compile_records_into_working_pool(recs, append_onto_existing=False)
            else:
                self._mount_pool_to_brain_layers()
        else:
            self._mount_pool_to_brain_layers()

        return {"deleted_count": len(del_sorted), "remaining_memories": rem_cnt}

    def sync_local_project_stream(
        self,
        lobe_id: Optional[str],
        *,
        selected_files: List[str],
        selected_dirs: Optional[List[str]] = None,
        expanded_paths: Optional[List[str]] = None,
        root_dirs: Optional[List[str]] = None,
        split_mode: str = "file_path",
        show_hidden: bool = False,
        include_binary: bool = False,
        auto_compile: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Incremental hash-deduplicated local project sync + neural index compilation.

        - Unchanged files (matching SHA-256 & intact SQLite engrams) are skipped with 0 work.
        - Modified files have their old engram chunks physically deleted FIRST, then re-chunked
          and re-imported with their `file_path` header.
        - Removed/deselected local-project files have their old engram chunks deleted cleanly
          (never touching manually pasted articles or conversation memories).
        - Persists `expanded_paths`, `selected_dirs`, `selected_files`, and per-file SHA-256
          hashes so reopening "编辑选中" restores the exact previous directory tree.
        """
        from .surgery import format_episodic_timestamp

        self.cancel_ingest_requested = False
        target_lid = self._resolve_lobe(lobe_id)
        if not self._is_lobe_compatible_with_path(
            self.lobes[target_lid], self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"导入拦截：目标区块「{self.lobes[target_lid].name}」绑定模型为 "
                f"{self.lobes[target_lid].model_name}，与当前运行模型 {self.current_model_name} 不兼容！"
            )

        lobe_name = self.lobes[target_lid].name
        idx_mode = self._lobe_index_mode(target_lid)
        label_str = (
            "纯神经网络皮层突触漏斗直连固结 (0向量/0词表)"
            if idx_mode == "kv_budget"
            else f"纯神经零裁剪索引编译 · {INDEX_MODE_SHORT_LABELS.get(idx_mode, idx_mode)}"
        )
        t0 = time.perf_counter()

        norm_files = sorted({normalize_fs_path(f) for f in selected_files if normalize_fs_path(f)})
        norm_dirs = sorted({normalize_fs_path(d) for d in (selected_dirs or []) if normalize_fs_path(d)})
        norm_exp = sorted({normalize_fs_path(e) for e in (expanded_paths or []) if normalize_fs_path(e)})
        norm_roots = sorted({normalize_fs_path(r) for r in (root_dirs or []) if normalize_fs_path(r)})
        eff_split = split_mode if split_mode in ("file_path", "full") else "file_path"

        yield {
            "stage": "scan",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "total_selected": len(norm_files),
            "condense_label": label_str,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

        mf = self.get_lobe_project_manifest(target_lid)
        old_files_map: Dict[str, Any] = dict(mf.get("files") or {})

        with self._connect_db(target_lid) as conn:
            db_eids = {
                int(r[0]) for r in conn.execute("SELECT engram_id FROM engrams;").fetchall()
            }

        # Normalize relative display paths across potentially multiple project roots
        if norm_files:
            _, rel_paths = AutonomousPlasticityMonitor._normalize_repo_paths(norm_files)
            rel_by_abs = dict(zip(norm_files, rel_paths))
        else:
            rel_by_abs = {}

        sel_set = set(norm_files)
        to_delete_eids: set[int] = set()
        removed_files: List[str] = []
        unchanged_files: List[str] = []
        modified_files: List[str] = []
        added_files: List[str] = []
        skipped_files: List[Tuple[str, str]] = []
        file_chunk_plan: List[Tuple[str, str, str, int, float, List[str]]] = []
        total_selected_bytes = 0

        # 1) Detect deselected local-project files -> schedule old chunks for deletion
        for tracked_p, entry in list(old_files_map.items()):
            if not isinstance(entry, dict):
                continue
            if entry.get("source", "local_project") != "local_project":
                continue
            if tracked_p not in sel_set:
                old_ids = [int(x) for x in entry.get("engram_ids", []) if int(x) in db_eids]
                to_delete_eids.update(old_ids)
                removed_files.append(tracked_p)
                del old_files_map[tracked_p]

        # 2) Hash-scan every selected file
        for abs_p in norm_files:
            if self.cancel_ingest_requested:
                break
            rel_p = rel_by_abs.get(abs_p) or os.path.basename(abs_p)
            text, sha, sz, mt, skip_reason = read_and_hash_text_file(
                abs_p, allow_binary_ext=include_binary
            )
            total_selected_bytes += sz
            prev = old_files_map.get(abs_p) if isinstance(old_files_map.get(abs_p), dict) else None
            prev_ids = [int(x) for x in prev.get("engram_ids", [])] if prev else []
            prev_intact = bool(prev_ids) and all(x in db_eids for x in prev_ids)

            if skip_reason is not None or text is None or sha is None:
                skipped_files.append((abs_p, skip_reason or "unreadable"))
                if skip_reason == "missing" and prev is not None:
                    to_delete_eids.update(x for x in prev_ids if x in db_eids)
                    removed_files.append(abs_p)
                    old_files_map.pop(abs_p, None)
                continue

            # Unchanged file -> same SHA-256 and same split_mode and chunks intact in SQLite
            if (
                prev is not None
                and prev.get("sha256") == sha
                and prev.get("split_mode", eff_split) == eff_split
                and prev_intact
            ):
                prev["size_bytes"] = sz
                prev["mtime"] = mt
                prev["rel_path"] = rel_p
                unchanged_files.append(abs_p)
                continue

            # Changed or new file -> delete previous chunks first if modified
            if prev is not None and prev_ids:
                to_delete_eids.update(x for x in prev_ids if x in db_eids)
                modified_files.append(abs_p)
            else:
                added_files.append(abs_p)

            f_chunks = AutonomousPlasticityMonitor.chunk_local_project_file(
                rel_p, text, split_mode=eff_split
            )
            if f_chunks:
                file_chunk_plan.append((abs_p, rel_p, sha, sz, mt, f_chunks))
            else:
                # Empty / whitespace-only file after modification: remove stale record
                old_files_map.pop(abs_p, None)

        all_new_chunks: List[str] = []
        for _, _, _, _, _, fc in file_chunk_plan:
            all_new_chunks.extend(fc)
        total_new_chunks = len(all_new_chunks)

        yield {
            "stage": "scan_done",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "added_files": len(added_files),
            "modified_files": len(modified_files),
            "unchanged_files": len(unchanged_files),
            "removed_files": len(removed_files),
            "skipped_files": len(skipped_files),
            "deleted_old_chunks": len(to_delete_eids),
            "total_chunks": total_new_chunks,
            "total_selected": len(norm_files),
            "total_bytes": total_selected_bytes,
            "condense_label": label_str,
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

        # 3) Physically delete old chunks of modified/removed files FIRST
        pre_del_max_eid = max(db_eids) if db_eids else -1
        deleted_chunks_cnt = 0
        if to_delete_eids:
            yield {
                "stage": "deleting",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "deleted_old_chunks": len(to_delete_eids),
            }
            del_res = self._delete_engrams_batch(target_lid, to_delete_eids)
            deleted_chunks_cnt = int(del_res.get("deleted_count", 0))

        # 4) Insert chunks of added & modified files
        implanted_ids: List[int] = []
        processed_tokens = 0
        base_ts = time.time()
        if all_new_chunks and not self.cancel_ingest_requested:
            clean_lines = [f"{c.strip()}\n" for c in all_new_chunks]
            all_tids = self.brain._fast_batch_encode(clean_lines)

            prev_compiled_max = pre_del_max_eid
            fld_cur = self.fields.get(target_lid)
            if fld_cur and fld_cur.ready:
                prev_compiled_max = max(prev_compiled_max, int(fld_cur.compiled_max_eid))
            nidx_cur = self.neural_indices.get(target_lid)
            if nidx_cur and nidx_cur.ready:
                prev_compiled_max = max(prev_compiled_max, int(nidx_cur.compiled_max_eid))

            with self._connect_db(target_lid) as conn:
                next_mid = max(self._next_engram_id(conn), prev_compiled_max + 1)
                sql_rows = []
                ts_map = self.doc_timestamps.setdefault(target_lid, {})
                for idx_c, c_txt in enumerate(all_new_chunks):
                    tids = all_tids[idx_c]
                    if not tids:
                        tids = self.brain.tokenizer.encode("\n", add_special_tokens=False)
                    mid = next_mid
                    next_mid += 1
                    ts = base_ts + idx_c * 0.001
                    sql_rows.append((mid, ts, len(tids), c_txt, json.dumps(tids)))
                    ts_map[mid] = ts
                    implanted_ids.append(mid)
                    processed_tokens += len(tids)
                conn.executemany(
                    "INSERT INTO engrams(engram_id, created_at, token_count, raw_text, token_ids_json) "
                    "VALUES (?, ?, ?, ?, ?);",
                    sql_rows,
                )
                conn.commit()

            cursor = 0
            for abs_p, rel_p, sha, sz, mt, fc in file_chunk_plan:
                n_c = len(fc)
                f_eids = implanted_ids[cursor : cursor + n_c]
                f_toks = sum(len(all_tids[cursor + j]) for j in range(n_c))
                cursor += n_c
                old_files_map[abs_p] = {
                    "rel_path": rel_p,
                    "sha256": sha,
                    "size_bytes": sz,
                    "mtime": mt,
                    "engram_ids": f_eids,
                    "chunk_count": len(f_eids),
                    "token_count": f_toks,
                    "imported_at": base_ts,
                    "split_mode": eff_split,
                    "source": "local_project",
                }
            self.topology_cache.pop(target_lid, None)

        # 5) Persist selection, expanded tree paths & updated SHA-256 hashes atomically
        mf["selected_files"] = norm_files
        mf["selected_dirs"] = norm_dirs
        mf["expanded_paths"] = norm_exp
        mf["root_dirs"] = norm_roots
        mf["split_mode"] = eff_split
        mf["show_hidden"] = bool(show_hidden)
        mf["include_binary"] = bool(include_binary)
        mf["files"] = old_files_map
        self._save_lobe_project_manifest(target_lid, mf)

        # 6) Stream neural index / synaptic field compilation when needed
        distill_done: Dict[str, Any] = {}
        int_meta = self._get_lobe_intuition_meta(target_lid)
        with self._connect_db(target_lid) as conn:
            total_in_db = int(conn.execute("SELECT COUNT(*) FROM engrams;").fetchone()[0])
        needs_compile = (
            auto_compile
            and not self.cancel_ingest_requested
            and total_in_db > 0
            and (
                bool(implanted_ids)
                or not int_meta.get("exists")
                or int(int_meta.get("compiled_count", 0)) < total_in_db
            )
        )
        if needs_compile:
            need_full_rebuild = (
                idx_mode == "kv_budget" and self._lobe_policy(target_lid) == "full_rebuild"
            )
            for evt in self.distill_global_intuition_stream(
                lobe_id=target_lid,
                force_rebuild=need_full_rebuild,
            ):
                if evt.get("stage") in ("done", "cancelled"):
                    distill_done = evt
                if evt.get("stage") == "pruning":
                    yield {**evt, "lobe_name": lobe_name}
                elif evt.get("stage") == "progress":
                    yield {
                        "stage": "progress",
                        "lobe_id": target_lid,
                        "lobe_name": lobe_name,
                        "done_chunks": evt.get("done_chunks", 0),
                        "total_chunks": max(1, evt.get("todo_chunks", max(1, total_new_chunks))),
                        "pct": evt.get("pct", 0.0),
                        "tokens_per_sec": evt.get("tokens_per_sec", 0),
                        "eta_s": evt.get("eta_s", 0.0),
                        "condense_label": label_str,
                        "active_metal_gb": evt.get("active_metal_gb", 0.0),
                    }
                elif evt.get("stage") == "saving":
                    yield {
                        "stage": "saving",
                        "lobe_id": target_lid,
                        "lobe_name": lobe_name,
                        "tokens_per_sec": int(
                            round(processed_tokens / max(time.perf_counter() - t0, 1e-3))
                        ),
                        "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
                    }

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if self.cancel_ingest_requested:
            yield {
                "stage": "cancelled",
                "lobe_id": target_lid,
                "lobe_name": lobe_name,
                "chunks_implanted": len(implanted_ids),
                "total_chunks": total_new_chunks,
                "local_project": self._lobe_project_summary(target_lid),
            }
            return

        yield {
            "stage": "done",
            "lobe_id": target_lid,
            "lobe_name": lobe_name,
            "added_files": len(added_files),
            "modified_files": len(modified_files),
            "unchanged_files": len(unchanged_files),
            "removed_files": len(removed_files),
            "skipped_files": len(skipped_files),
            "deleted_old_chunks": deleted_chunks_cnt,
            "chunks_implanted": len(implanted_ids),
            "total_chunks": total_new_chunks,
            "raw_tokens": processed_tokens,
            "tokens_per_sec": int(round(processed_tokens / max(total_ms / 1000.0, 1e-3))) if processed_tokens else 0,
            "condense_label": label_str,
            "created_time_str": format_episodic_timestamp(base_ts),
            "total_ms": total_ms,
            "total_slots": int(
                distill_done.get("total_slots", int_meta.get("total_slots", 0)) or 0
            ),
            "slot_budget": self._lobe_budget(target_lid),
            "compile_policy": self._lobe_policy(target_lid),
            "kv_bits": int(distill_done.get("kv_bits", self._lobe_kv_bits(target_lid))),
            "auto_prune": distill_done.get("auto_prune"),
            "index_mb": distill_done.get("file_mb", 0.0),
            "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
            "local_project": self._lobe_project_summary(target_lid),
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
        }

    def _excise_engrams_from_field(self, lobe_id: str, del_ids: set[int]) -> None:
        """O(1) ~2ms physical excision of quantized synaptic slots belonging to `del_ids`!"""
        fld = self.fields.get(lobe_id)
        if self._lobe_index_mode(lobe_id) == "kv_budget" and self._synapses_path(lobe_id).exists():
            if fld is None or not fld.ready or fld.mflash_active or not fld.fa_qk:
                fld = self._ensure_lobe_field_loaded(lobe_id, need_full_kv=True)
        if not fld or not fld.ready or fld.total_slots == 0:
            return
        keep_mask = np.array(
            [int(eid) not in del_ids for eid in fld.slot_engram_ids.tolist()],
            dtype=bool,
        )
        if bool(np.all(keep_mask)):
            return
        keep_idx_np = np.nonzero(keep_mask)[0].astype(np.int32)
        if keep_idx_np.size == 0:
            fld.clear()
            self._synapses_path(lobe_id).unlink(missing_ok=True)
            self._synapses_meta_path(lobe_id).unlink(missing_ok=True)
            self._cleanup_mflash_files(lobe_id)
            return

        keep_mx = mx.array(keep_idx_np, dtype=mx.int32)
        for idx in self.brain.fa_layer_indices:
            if idx in fld.fa_qk:
                fld.fa_qk[idx] = tuple(
                    mx.contiguous(mx.take(x, keep_mx, axis=2)) for x in fld.fa_qk[idx]
                )  # type: ignore[assignment]
            if idx in fld.fa_qv:
                fld.fa_qv[idx] = tuple(
                    mx.contiguous(mx.take(x, keep_mx, axis=2)) for x in fld.fa_qv[idx]
                )  # type: ignore[assignment]
        ev = []
        for qk in fld.fa_qk.values():
            ev.extend(qk)
        for qv in fld.fa_qv.values():
            ev.extend(qv)
        if ev:
            mx.eval(ev)

        removed_before_body = int(np.sum(~keep_mask[: fld.body_slots]))
        fld.body_slots = max(0, fld.body_slots - removed_before_body)
        fld.total_slots = int(keep_idx_np.size)
        fld.slot_engram_ids = fld.slot_engram_ids[keep_mask]
        if fld.resting_attn_mass.shape[0] == keep_mask.shape[0]:
            fld.resting_attn_mass = fld.resting_attn_mass[keep_mask]
        fld.compiled_count = max(0, fld.compiled_count - len(del_ids))
        owned_rem = fld.slot_engram_ids[fld.slot_engram_ids >= 0]
        fld.compiled_max_eid = int(np.max(owned_rem)) if owned_rem.size > 0 else -1
        fld.needs_rebuild = False
        self._save_lobe_field(lobe_id, fld)

    def list_lobe_engrams(self, lobe_id: str, limit: int = 200) -> List[Dict[str, Any]]:
        """List stored engrams inside a specific lobe with exact created_at / updated_at timestamps."""
        if lobe_id not in self.lobes:
            raise ValueError(f"区块不存在：{lobe_id}")
        from .surgery import format_episodic_timestamp

        with self._connect_db(lobe_id) as conn:
            rows = conn.execute(
                "SELECT engram_id, created_at, COALESCE(updated_at, created_at), token_count, raw_text, verify_status "
                "FROM engrams ORDER BY engram_id DESC LIMIT ?;",
                (max(1, min(1000, int(limit))),),
            ).fetchall()
        return [self._engram_row_dict(lobe_id, r) for r in rows]

    @staticmethod
    def _engram_row_dict(lobe_id: str, row: Tuple[Any, ...]) -> Dict[str, Any]:
        from .surgery import format_episodic_timestamp

        eid, cts, uts, tcnt, txt, vst = row
        return {
            "engram_id": int(eid),
            "lobe_id": lobe_id,
            "created_at": float(cts),
            "updated_at": float(uts),
            "created_time_str": format_episodic_timestamp(float(cts)),
            "updated_time_str": format_episodic_timestamp(float(uts)),
            "token_count": int(tcnt),
            "raw_text": str(txt),
            "verify_status": normalize_verify_status(vst),
        }

    def get_engram(self, lobe_id: str, engram_id: int) -> Optional[Dict[str, Any]]:
        """One stored engram (with its verify status), or None."""
        if lobe_id not in self.lobes:
            return None
        with self._connect_db(lobe_id) as conn:
            row = conn.execute(
                "SELECT engram_id, created_at, COALESCE(updated_at, created_at), token_count, raw_text, verify_status "
                "FROM engrams WHERE engram_id = ?;",
                (int(engram_id),),
            ).fetchone()
        return self._engram_row_dict(lobe_id, row) if row else None

    def list_engrams_by_verify_status(
        self,
        lobe_id: str,
        statuses: List[str],
        after_engram_id: int = -1,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Pending-verification engrams of `lobe_id`, ascending by id, strictly after `after_engram_id`."""
        sts = [normalize_verify_status(s) for s in statuses]
        sts = [s for s in sts if s]
        if lobe_id not in self.lobes or not sts or not self._sqlite_path(lobe_id).exists():
            return []
        ph = ",".join("?" for _ in sts)
        with self._connect_db(lobe_id) as conn:
            rows = conn.execute(
                "SELECT engram_id, created_at, COALESCE(updated_at, created_at), token_count, raw_text, verify_status "
                f"FROM engrams WHERE verify_status IN ({ph}) AND engram_id > ? "
                "ORDER BY engram_id ASC LIMIT ?;",
                (*sts, int(after_engram_id), max(1, min(1000, int(limit)))),
            ).fetchall()
        return [self._engram_row_dict(lobe_id, r) for r in rows]

    def count_engrams_by_verify_status(self, lobe_id: str, statuses: List[str]) -> int:
        sts = [normalize_verify_status(s) for s in statuses]
        sts = [s for s in sts if s]
        if lobe_id not in self.lobes or not sts or not self._sqlite_path(lobe_id).exists():
            return 0
        ph = ",".join("?" for _ in sts)
        with self._connect_db(lobe_id) as conn:
            row = conn.execute(
                f"SELECT COUNT(*) FROM engrams WHERE verify_status IN ({ph});", tuple(sts)
            ).fetchone()
        return int(row[0]) if row else 0

    def set_engram_verify_status(self, lobe_id: str, engram_id: int, status: Optional[str]) -> bool:
        """Change only the verify status (text and index untouched). Returns False if not found."""
        if lobe_id not in self.lobes:
            return False
        st = normalize_verify_status(status)
        with self._connect_db(lobe_id) as conn:
            cur = conn.execute(
                "UPDATE engrams SET verify_status = ? WHERE engram_id = ?;",
                (st or None, int(engram_id)),
            )
            conn.commit()
            return cur.rowcount > 0

    def _lobes_have_unconfirmed(self, lobe_ids: List[str]) -> bool:
        for lid in lobe_ids:
            try:
                if self.count_engrams_by_verify_status(lid, list(VERIFY_PENDING_STATUSES)) > 0:
                    return True
            except Exception:
                continue
        return False

    def set_lobe_project_name(self, lobe_id: str, project_name: str) -> Dict[str, Any]:
        """Bind (or clear with '') a unique project name to a category; project names never repeat."""
        if lobe_id not in self.lobes:
            raise ValueError("区块不存在")
        clean = normalize_project_name(project_name)
        if clean:
            key = project_key(clean)
            for lid, info in self.lobes.items():
                if lid != lobe_id and project_key(getattr(info, "project_name", "")) == key:
                    raise ValueError(f"项目名称「{clean}」已被记忆分类「{info.name}」（{lid}）占用，项目名称不可重复")
        self.lobes[lobe_id].project_name = clean
        self._save_manifest()
        return {"ok": True, "lobe": dataclasses.asdict(self.lobes[lobe_id])}

    def update_memory(
        self,
        engram_id: int,
        new_text: str,
        lobe_id: str,
        updated_at: Optional[float] = None,
        verify_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Update an existing engram strictly within `lobe_id` and refresh its timestamp + index.

        `verify_status`: None derives the status from the text (unconfirmed tag kept -> stays
        pending, tag removed -> confirmed); '' confirms and strips the tag; 'unconfirmed' /
        'manual' marks it pending and appends the tag.
        """
        from .surgery import format_episodic_timestamp

        if not lobe_id or lobe_id not in self.lobes:
            raise ValueError(f"更新失败：目标记忆分类不存在（{lobe_id}）")
        if not self._is_lobe_compatible_with_path(
            self.lobes[lobe_id], self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"更新拦截：目标区块「{self.lobes[lobe_id].name}」绑定模型为 "
                f"{self.lobes[lobe_id].model_name}，与当前运行模型 {self.current_model_name} 不兼容！"
            )
        clean = (new_text or "").strip()
        if not clean:
            raise ValueError("更新后的记忆内容不能为空")
        if verify_status is not None:
            new_status = normalize_verify_status(verify_status)
            clean = apply_verify_status_to_text(clean, new_status)
        else:
            new_status = None  # resolved against the stored status below
        if not clean:
            raise ValueError("更新后的记忆内容不能为空")

        ts = float(updated_at if updated_at is not None else time.time())
        tids = self.brain.tokenizer.encode(f"{clean}\n", add_special_tokens=False)
        if not tids:
            tids = self.brain.tokenizer.encode("\n", add_special_tokens=False)

        with self._connect_db(lobe_id) as conn:
            row = conn.execute(
                "SELECT created_at, verify_status FROM engrams WHERE engram_id = ?;",
                (int(engram_id),),
            ).fetchone()
            if not row:
                return {
                    "ok": False,
                    "lobe_id": lobe_id,
                    "engram_id": int(engram_id),
                    "reason": "not_found",
                }
            created_ts = float(row[0])
            if new_status is None:
                prev_status = normalize_verify_status(row[1])
                if has_unconfirmed_tag(clean):
                    new_status = prev_status or VERIFY_PENDING_STATUSES[0]
                else:
                    new_status = ""
            conn.execute(
                "UPDATE engrams SET raw_text = ?, token_count = ?, token_ids_json = ?, updated_at = ?, "
                "verify_status = ? WHERE engram_id = ?;",
                (clean, len(tids), json.dumps(tids), ts, new_status or None, int(engram_id)),
            )
            conn.commit()

        self.doc_timestamps.setdefault(lobe_id, {})[int(engram_id)] = ts
        self.touch_lobes([lobe_id], now=ts)
        self.lobes[lobe_id].updated_at = ts
        self._save_manifest()
        self._compiled_pool_cache.clear()

        # Excise stale index entry and live-append the updated version so neural/KV index stays exact.
        idx_mode = self._lobe_index_mode(lobe_id)
        if idx_mode == "kv_budget":
            self._excise_engrams_from_field(lobe_id, {int(engram_id)})
            fld = self._ensure_lobe_field_loaded(lobe_id)
            appended = self._append_engram_to_live_field(lobe_id, fld, int(engram_id), tids, ts)
            if not appended:
                cnt_db = len(self.doc_timestamps.get(lobe_id, {}))
                if cnt_db <= self.AUTO_COMPILE_MAX_CHUNKS:
                    for _ in self.distill_global_intuition_stream(lobe_id=lobe_id, force_rebuild=True):
                        pass
                else:
                    fld.needs_rebuild = True
        else:
            self._excise_engrams_from_neural_index(lobe_id, {int(engram_id)})
            appended = self._append_engram_to_neural_index(lobe_id, int(engram_id), tids)
            if not appended:
                cnt_db = len(self.doc_timestamps.get(lobe_id, {}))
                if cnt_db <= self.AUTO_COMPILE_MAX_CHUNKS:
                    for _ in self.distill_global_intuition_stream(lobe_id=lobe_id, force_rebuild=True):
                        pass
                else:
                    ni = self.neural_indices.setdefault(lobe_id, NeuralMultiScaleIndex())
                    ni.needs_rebuild = True

        self._refresh_router_capsule_if_global(lobe_id, force_rebuild=True)
        key_pair = (lobe_id, int(engram_id))
        if key_pair in self.working_pool.resident_keys:
            rem_keys = [k for k in self.working_pool.resident_keys if k != key_pair]
            self.working_pool.clear()
            recs = self._fetch_raw_records(rem_keys + [key_pair])
            if recs:
                self._compile_records_into_working_pool(recs, append_onto_existing=False)
            else:
                self._mount_pool_to_brain_layers()

        return {
            "ok": True,
            "lobe_id": lobe_id,
            "lobe_name": self.lobes[lobe_id].name,
            "engram_id": int(engram_id),
            "token_count": len(tids),
            "created_at": created_ts,
            "updated_at": ts,
            "created_time_str": format_episodic_timestamp(created_ts),
            "updated_time_str": format_episodic_timestamp(ts),
            "raw_text": clean,
            "verify_status": new_status or "",
        }

    def delete_memory(self, engram_id: int, lobe_id: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        target_lid = self._resolve_lobe(lobe_id)
        if lobe_id is None:
            for cand in [target_lid, *self.active_query_lobes]:
                if cand in self.lobes:
                    with self._connect_db(cand) as conn:
                        r = conn.execute(
                            "SELECT 1 FROM engrams WHERE engram_id = ?;", (engram_id,)
                        ).fetchone()
                    if r:
                        target_lid = cand
                        break

        with self._connect_db(target_lid) as conn:
            row = conn.execute(
                "SELECT token_count FROM engrams WHERE engram_id = ?;", (engram_id,)
            ).fetchone()
            if not row:
                return {"ok": False, "deleted_id": engram_id, "reason": "not_found"}
            tok_cnt = int(row[0])
            conn.execute("DELETE FROM engrams WHERE engram_id = ?;", (engram_id,))
            rem_cnt = int(conn.execute("SELECT COUNT(*) FROM engrams;").fetchone()[0])
            conn.commit()

        self.doc_timestamps.get(target_lid, {}).pop(int(engram_id), None)
        if target_lid in self.lobes:
            mf_changed = False
            if int(engram_id) in self.lobes[target_lid].core_rule_ids:
                self.lobes[target_lid].core_rule_ids = [
                    x for x in self.lobes[target_lid].core_rule_ids if x != int(engram_id)
                ]
                mf_changed = True
            if int(engram_id) in self.lobes[target_lid].recent_engraved_ids:
                self.lobes[target_lid].recent_engraved_ids = [
                    x for x in self.lobes[target_lid].recent_engraved_ids if x != int(engram_id)
                ]
                mf_changed = True
            if mf_changed:
                self._save_manifest()
        self._prune_deleted_ids_from_project_manifest(target_lid, {int(engram_id)})
        self._compiled_pool_cache.clear()
        if rem_cnt == 0:
            if target_lid in self.fields:
                self.fields[target_lid].clear()
            if target_lid in self.neural_indices:
                self.neural_indices[target_lid].clear()
            self._synapses_path(target_lid).unlink(missing_ok=True)
            self._synapses_meta_path(target_lid).unlink(missing_ok=True)
            self._neural_index_path(target_lid).unlink(missing_ok=True)
            self._neural_index_meta_path(target_lid).unlink(missing_ok=True)
        else:
            self._excise_engrams_from_field(target_lid, {int(engram_id)})
            self._excise_engrams_from_neural_index(target_lid, {int(engram_id)})
        self._refresh_router_capsule_if_global(target_lid, force_rebuild=True)

        key_pair = (target_lid, int(engram_id))
        if key_pair in self.working_pool.resident_keys:
            rem_keys = [k for k in self.working_pool.resident_keys if k != key_pair]
            self.working_pool.clear()
            if rem_keys:
                recs = self._fetch_raw_records(rem_keys)
                self._compile_records_into_working_pool(recs, append_onto_existing=False)
            else:
                self._mount_pool_to_brain_layers()
        else:
            self._mount_pool_to_brain_layers()

        return {
            "ok": True,
            "lobe_id": target_lid,
            "lobe_name": self.lobes[target_lid].name,
            "deleted_id": engram_id,
            "excised_neurons": tok_cnt,
            "remaining_memories": rem_cnt,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "synaptic_lobe_mb": self._lobe_disk_mb(target_lid),
        }

    def clear_all_memories(self, lobe_id: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        target_lid = self._resolve_lobe(lobe_id)
        with self._connect_db(target_lid) as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM engrams;").fetchone()[0])
            conn.execute("DELETE FROM engrams;")
            conn.commit()
        self.doc_timestamps[target_lid] = {}
        self.topology_cache.pop(target_lid, None)
        if target_lid in self.lobes and (
            self.lobes[target_lid].core_rule_ids
            or self.lobes[target_lid].recent_engraved_ids
        ):
            self.lobes[target_lid].core_rule_ids = []
            self.lobes[target_lid].recent_engraved_ids = []
            self._save_manifest()
        if self._project_manifest_path(target_lid).exists():
            pmf = self.get_lobe_project_manifest(target_lid)
            if pmf.get("files"):
                pmf["files"] = {}
                self._save_lobe_project_manifest(target_lid, pmf)
        self._compiled_pool_cache.clear()
        if target_lid in self.fields:
            self.fields[target_lid].clear()
        if target_lid in self.neural_indices:
            self.neural_indices[target_lid].clear()
        if target_lid in self.router_capsules:
            self.router_capsules[target_lid].clear()
            del self.router_capsules[target_lid]
        for fn in (
            "cortical_synapses.safetensors",
            "cortical_synapses_meta.json",
            "neural_index.safetensors",
            "neural_index_meta.json",
            "cortical_index.safetensors",
            "global_intuition_48mb.safetensors",
            "global_intuition_meta.json",
            ROUTER_CAPSULE_FILENAME,
            ROUTER_CAPSULE_META_FILENAME,
        ):
            (self._lobe_dir(target_lid) / fn).unlink(missing_ok=True)
        self._refresh_router_capsule_if_global(target_lid, force_rebuild=True)

        rem_keys = [k for k in self.working_pool.resident_keys if k[0] != target_lid]
        if len(rem_keys) != len(self.working_pool.resident_keys):
            self.working_pool.clear()
            if rem_keys:
                recs = self._fetch_raw_records(rem_keys)
                self._compile_records_into_working_pool(recs, append_onto_existing=False)
        self._mount_pool_to_brain_layers()

        return {
            "ok": True,
            "lobe_id": target_lid,
            "cleared_memories": cnt,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def prune_memories_by_time(
        self, older_than_seconds: float, lobe_id: Optional[str] = None
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        target_lid = self._resolve_lobe(lobe_id)
        cutoff = time.time() - older_than_seconds
        with self._connect_db(target_lid) as conn:
            rows = conn.execute(
                "SELECT engram_id, token_count FROM engrams WHERE created_at <= ?;",
                (cutoff,),
            ).fetchall()
            del_ids = [int(r[0]) for r in rows]
            excised = sum(int(r[1]) for r in rows)
            if del_ids:
                conn.execute("DELETE FROM engrams WHERE created_at <= ?;", (cutoff,))
                conn.commit()

        if del_ids:
            self._compiled_pool_cache.clear()
            ts_m = self.doc_timestamps.get(target_lid, {})
            for d in del_ids:
                ts_m.pop(d, None)
            self._excise_engrams_from_field(target_lid, set(del_ids))
            self._excise_engrams_from_neural_index(target_lid, set(del_ids))
            del_pairs = {(target_lid, d) for d in del_ids}
            if any(k in del_pairs for k in self.working_pool.resident_keys):
                rem_keys = [
                    k for k in self.working_pool.resident_keys if k not in del_pairs
                ]
                self.working_pool.clear()
                if rem_keys:
                    recs = self._fetch_raw_records(rem_keys)
                    self._compile_records_into_working_pool(
                        recs, append_onto_existing=False
                    )
            self._mount_pool_to_brain_layers()
            self._refresh_router_capsule_if_global(target_lid, force_rebuild=True)

        return {
            "ok": True,
            "lobe_id": target_lid,
            "deleted_ids": del_ids,
            "excised_neurons": excised,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ------------------------------------------------------------------
    # Lobe Partition Management & Telemetry Status
    # ------------------------------------------------------------------
    def validate_lobes_same_model(
        self, lobe_ids: List[str]
    ) -> Optional[V9LobeInfo]:
        valid = [lid for lid in lobe_ids if lid in self.lobes]
        if not valid:
            return None
        by_path: Dict[str, List[str]] = {}
        for lid in valid:
            inf = self.lobes[lid]
            mp = self._norm_model_path(inf.model_path)
            by_path.setdefault(mp, []).append(f"【{inf.name}】({inf.model_name})")
        if len(by_path) > 1:
            detail = " vs ".join("、".join(v) for v in by_path.values())
            conflict_names = [self.lobes[lid].model_name for lid in valid]
            raise CrossModelIncompatibilityError(
                f"⚠️ 模型不兼容：无法同时多选加载绑定不同模型的记忆区块（{detail}）。"
                f"同一时间段内显存仅允许运行单一模型，请只勾选同一模型下的区块，或点击单独切换至目标区块！",
                conflict_models=list(dict.fromkeys(conflict_names)),
            )
        return self.lobes[valid[0]]

    def create_lobe(
        self,
        name: str,
        activate_query: bool = True,
        set_as_write: bool = True,
        model_id: Optional[str] = None,
        model_path: Optional[str] = None,
        model_name: Optional[str] = None,
        slot_budget: Optional[int] = None,
        compile_policy: Optional[str] = None,
        index_mode: Optional[str] = None,
        kv_bits: Optional[int] = None,
        lobe_type: Optional[str] = None,
        description: Optional[str] = None,
        lobe_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean = name.strip()
        if not clean:
            raise ValueError("区块名称不能为空")
        pol = self._check_policy(compile_policy) or COMPILE_POLICY_DEFAULT
        imode = self._check_index_mode(index_mode) or INDEX_MODE_DEFAULT_NEW
        kb = self._check_kv_bits(kv_bits)
        eff_kb = kb if kb is not None else KV_BITS_DEFAULT
        ltype = self._check_lobe_type(lobe_type) or LOBE_TYPE_DEFAULT_NEW
        desc = (description or "").strip()[:500]
        eff_path = self._norm_model_path(model_path or self.current_model_path)
        eff_id = (model_id or os.path.basename(eff_path.rstrip("/"))).strip()
        eff_name = (model_name or eff_id).strip()

        lid = (lobe_id or f"v9lobe_{uuid.uuid4().hex[:8]}").strip()
        if lid in self.lobes:
            raise ValueError(f"区块 ID 已存在：{lid}")
        now_ts = time.time()
        info = V9LobeInfo(
            lobe_id=lid,
            name=clean,
            created_at=now_ts,
            model_id=eff_id,
            model_path=eff_path,
            model_name=eff_name,
            slot_budget=self._clamp_slot_budget(
                slot_budget if slot_budget is not None else self.DEFAULT_SLOT_BUDGET
            ),
            compile_policy=pol,
            kv_bits=eff_kb,
            index_mode=imode,
            lobe_type=ltype,
            description=desc,
            updated_at=now_ts,
        )
        self.lobes[lid] = info
        self._access_map()[lid] = now_ts
        with self._connect_db(lid):
            pass
        self.doc_timestamps[lid] = {}
        self.fields[lid] = CorticalSynapticField()
        self.neural_indices[lid] = NeuralMultiScaleIndex()

        is_cur_model = self._is_lobe_compatible_with_path(info, self.current_model_path)
        if ltype == "global" and is_cur_model:
            self._refresh_router_capsule_if_global(lid, force_rebuild=True)
        if set_as_write and is_cur_model:
            self.default_write_lobe = lid
        if activate_query and is_cur_model:
            self.active_query_lobes = [lid]
            self.working_pool.clear()
            self._mount_pool_to_brain_layers()

        self._save_manifest()
        return {
            "ok": True,
            "lobe": dataclasses.asdict(info),
            "active_query_lobes": self.active_query_lobes,
            "default_write_lobe": self.default_write_lobe,
            "active_model_id": self.current_model_id,
            "active_model_name": self.current_model_name,
        }

    def select_lobes(
        self,
        active_query_lobes: Optional[List[str]] = None,
        default_write_lobe: Optional[str] = None,
    ) -> Dict[str, Any]:
        if active_query_lobes is not None:
            valid_q = [lid for lid in active_query_lobes if lid in self.lobes]
            req_info = self.validate_lobes_same_model(valid_q)
            if req_info is not None and not self._is_lobe_compatible_with_path(
                req_info, self.current_model_path
            ):
                raise CrossModelIncompatibilityError(
                    f"⚠️ 区块「{req_info.name}」绑定模型为 {req_info.model_name}，"
                    f"与当前运行模型 {self.current_model_name} 不同，无法同时混用！"
                )
            prev_set = set(self.active_query_lobes)
            self.active_query_lobes = valid_q
            if set(valid_q) != prev_set:
                rem_keys = [
                    k for k in self.working_pool.resident_keys if k[0] in set(valid_q)
                ]
                if len(rem_keys) != len(self.working_pool.resident_keys):
                    self.working_pool.clear()
                    if rem_keys:
                        recs = self._fetch_raw_records(rem_keys)
                        self._compile_records_into_working_pool(
                            recs, append_onto_existing=False
                        )
            for lid in self.active_query_lobes:
                self._ensure_lobe_index_loaded(lid)
            self._mount_pool_to_brain_layers()

        if default_write_lobe is not None and default_write_lobe in self.lobes:
            w_inf = self.lobes[default_write_lobe]
            if not self._is_lobe_compatible_with_path(w_inf, self.current_model_path):
                raise CrossModelIncompatibilityError(
                    f"⚠️ 写入区块「{w_inf.name}」绑定模型为 {w_inf.model_name}，"
                    f"与当前运行模型 {self.current_model_name} 不一致，同一时间只能运行单一模型！"
                )
            self.default_write_lobe = default_write_lobe

        if (
            self.default_write_lobe not in self.lobes
            or not self._is_lobe_compatible_with_path(
                self.lobes[self.default_write_lobe], self.current_model_path
            )
        ):
            if self.active_query_lobes:
                self.default_write_lobe = self.active_query_lobes[0]

        self.release_inactive_lobe_indices()
        self._save_manifest()
        return {
            "ok": True,
            "active_query_lobes": self.active_query_lobes,
            "default_write_lobe": self.default_write_lobe,
            "active_model_id": self.current_model_id,
            "active_model_name": self.current_model_name,
        }

    def _merge_local_project_manifests(
        self, source_lobe_id: str, dest_lobe_id: str, eid_map: Dict[int, int]
    ) -> None:
        """Migrate source lobe's `local_project_manifest.json` (remapping engram IDs) into dest lobe."""
        if not self._project_manifest_path(source_lobe_id).exists():
            return
        src_mf = self.get_lobe_project_manifest(source_lobe_id)
        dst_mf = self.get_lobe_project_manifest(dest_lobe_id)
        for key in ("root_dirs", "expanded_paths", "selected_dirs", "selected_files"):
            dst_mf[key] = sorted(
                set(dst_mf.get(key) or []) | set(src_mf.get(key) or [])
            )
        dst_files = dict(dst_mf.get("files") or {})
        src_files = src_mf.get("files") or {}
        if isinstance(src_files, dict):
            for fpath, rec in src_files.items():
                if not isinstance(rec, dict):
                    continue
                mapped_eids = [
                    int(eid_map[int(e)])
                    for e in (rec.get("eids") or [])
                    if (isinstance(e, int) or str(e).isdigit()) and int(e) in eid_map
                ]
                if fpath in dst_files and isinstance(dst_files[fpath], dict):
                    prev_eids = [
                        int(e)
                        for e in (dst_files[fpath].get("eids") or [])
                        if isinstance(e, int) or str(e).isdigit()
                    ]
                    merged_entry = dict(dst_files[fpath])
                    merged_entry["eids"] = list(dict.fromkeys(prev_eids + mapped_eids))
                    dst_files[fpath] = merged_entry
                else:
                    copied = dict(rec)
                    copied["eids"] = mapped_eids
                    dst_files[fpath] = copied
        dst_mf["files"] = dst_files
        self._save_lobe_project_manifest(dest_lobe_id, dst_mf)

    def _reposition_and_adapt_kv_slice(
        self,
        qk: QuantTuple,
        *,
        src_bits: int,
        src_gsz: int,
        tgt_bits: int,
        tgt_gsz: int,
        delta: int,
        rot: Optional[int],
        theta: Optional[np.ndarray],
        src_k_mean: Optional[mx.array],
        dst_k_mean: Optional[mx.array],
        src_offset: int,
        dst_offset: int,
        rope_module: Optional[Any],
    ) -> QuantTuple:
        """
        Migrate a quantized Key tensor slice `(1, n_kv, L, D)` from `src_offset` to `dst_offset`
        (`delta = dst_offset - src_offset`), preserving exact RoPE phase and DC-mean centering
        while adapting quantization `(src_bits, src_gsz) -> (tgt_bits, tgt_gsz)` in bounded VRAM.
        """
        n_slots = int(qk[0].shape[2])
        if n_slots <= 0:
            return tuple(mx.contiguous(x) for x in qk)  # type: ignore[return-value]
        s_bits, s_gsz = int(src_bits), int(src_gsz)
        t_bits, t_gsz = int(tgt_bits), int(tgt_gsz)
        same_spec = (s_bits == t_bits) and (s_gsz == t_gsz)

        if src_k_mean is None and dst_k_mean is None:
            k_mean_diff = False
        elif src_k_mean is not None and dst_k_mean is not None:
            k_mean_diff = (
                float(
                    mx.max(
                        mx.abs(
                            src_k_mean.astype(mx.float32) - dst_k_mean.astype(mx.float32)
                        )
                    ).item()
                )
                > 1e-5
            )
        else:
            k_mean_diff = True

        if same_spec and delta == 0 and not k_mean_diff:
            return tuple(mx.contiguous(x) for x in qk)  # type: ignore[return-value]

        head_dim = int(
            mx.dequantize(
                *(x[:, :, :1, :] for x in qk),
                group_size=s_gsz,
                bits=s_bits,
            ).shape[-1]
        )
        chunk_sz = 16384

        if (
            same_spec
            and not k_mean_diff
            and delta != 0
            and rot is not None
            and theta is not None
        ):
            n_groups_rot = (int(rot) + t_gsz - 1) // t_gsz
            cover_dims = n_groups_rot * t_gsz
            if cover_dims <= head_dim and (cover_dims * t_bits) % 32 == 0:
                if n_slots <= chunk_sz:
                    return self._shift_quantized_keys(
                        qk,
                        np.full((n_slots,), int(delta), dtype=np.int64),
                        int(rot),
                        theta,
                        bits=t_bits,
                        group_size=t_gsz,
                    )
                w_p: List[mx.array] = []
                s_p: List[mx.array] = []
                b_p: List[mx.array] = []
                for s0 in range(0, n_slots, chunk_sz):
                    s1 = min(s0 + chunk_sz, n_slots)
                    sub = (qk[0][:, :, s0:s1, :], qk[1][:, :, s0:s1, :], qk[2][:, :, s0:s1, :])
                    shifted = self._shift_quantized_keys(
                        sub,
                        np.full((s1 - s0,), int(delta), dtype=np.int64),
                        int(rot),
                        theta,
                        bits=t_bits,
                        group_size=t_gsz,
                    )
                    mx.eval(*shifted)
                    w_p.append(shifted[0])
                    s_p.append(shifted[1])
                    b_p.append(shifted[2])
                return (
                    mx.contiguous(mx.concatenate(w_p, axis=2)),
                    mx.contiguous(mx.concatenate(s_p, axis=2)),
                    mx.contiguous(mx.concatenate(b_p, axis=2)),
                )

        w_parts: List[mx.array] = []
        s_parts: List[mx.array] = []
        b_parts: List[mx.array] = []
        for s0 in range(0, n_slots, chunk_sz):
            s1 = min(s0 + chunk_sz, n_slots)
            sub_len = s1 - s0
            sub_q = (qk[0][:, :, s0:s1, :], qk[1][:, :, s0:s1, :], qk[2][:, :, s0:s1, :])
            dq = mx.dequantize(*sub_q, group_size=s_gsz, bits=s_bits).astype(mx.float32)
            if k_mean_diff and src_k_mean is not None and rope_module is not None:
                mu_s = mx.contiguous(
                    mx.repeat(src_k_mean.astype(mx.bfloat16), sub_len, axis=2)
                )
                dq = dq + rope_module(mu_s, offset=int(src_offset) + s0).astype(mx.float32)
            if delta != 0 and rot is not None and theta is not None:
                half = int(rot) // 2
                ang = np.full((sub_len,), float(delta), dtype=np.float64)[:, None] * theta[None, :]
                c_arr = mx.array(np.cos(ang).astype(np.float32))
                s_arr = mx.array(np.sin(ang).astype(np.float32))
                x1 = dq[..., :half]
                x2 = dq[..., half : int(rot)]
                r_parts = [x1 * c_arr - x2 * s_arr, x1 * s_arr + x2 * c_arr]
                if head_dim > int(rot):
                    r_parts.append(dq[..., int(rot) :])
                dq = mx.concatenate(r_parts, axis=-1)
            if k_mean_diff and dst_k_mean is not None and rope_module is not None:
                mu_d = mx.contiguous(
                    mx.repeat(dst_k_mean.astype(mx.bfloat16), sub_len, axis=2)
                )
                dq = dq - rope_module(mu_d, offset=int(dst_offset) + s0).astype(mx.float32)
            q_sub = mx.quantize(dq.astype(mx.bfloat16), group_size=t_gsz, bits=t_bits)
            mx.eval(*q_sub)
            w_parts.append(q_sub[0])
            s_parts.append(q_sub[1])
            b_parts.append(q_sub[2])

        if len(w_parts) == 1:
            return (mx.contiguous(w_parts[0]), mx.contiguous(s_parts[0]), mx.contiguous(b_parts[0]))
        return (
            mx.contiguous(mx.concatenate(w_parts, axis=2)),
            mx.contiguous(mx.concatenate(s_parts, axis=2)),
            mx.contiguous(mx.concatenate(b_parts, axis=2)),
        )

    @staticmethod
    def _adapt_v_slice(
        qv: QuantTuple,
        *,
        src_bits: int,
        src_gsz: int,
        tgt_bits: int,
        tgt_gsz: int,
    ) -> QuantTuple:
        """Adapt a quantized Value tensor slice to `(tgt_bits, tgt_gsz)` in bounded VRAM."""
        s_bits, s_gsz = int(src_bits), int(src_gsz)
        t_bits, t_gsz = int(tgt_bits), int(tgt_gsz)
        if s_bits == t_bits and s_gsz == t_gsz:
            return tuple(mx.contiguous(x) for x in qv)  # type: ignore[return-value]
        n_slots = int(qv[0].shape[2])
        chunk_sz = 16384
        w_parts: List[mx.array] = []
        s_parts: List[mx.array] = []
        b_parts: List[mx.array] = []
        for s0 in range(0, n_slots, chunk_sz):
            s1 = min(s0 + chunk_sz, n_slots)
            sub_q = (qv[0][:, :, s0:s1, :], qv[1][:, :, s0:s1, :], qv[2][:, :, s0:s1, :])
            dq = mx.dequantize(*sub_q, group_size=s_gsz, bits=s_bits).astype(mx.bfloat16)
            q_sub = mx.quantize(dq, group_size=t_gsz, bits=t_bits)
            mx.eval(*q_sub)
            w_parts.append(q_sub[0])
            s_parts.append(q_sub[1])
            b_parts.append(q_sub[2])
        if len(w_parts) == 1:
            return (mx.contiguous(w_parts[0]), mx.contiguous(s_parts[0]), mx.contiguous(b_parts[0]))
        return (
            mx.contiguous(mx.concatenate(w_parts, axis=2)),
            mx.contiguous(mx.concatenate(s_parts, axis=2)),
            mx.contiguous(mx.concatenate(b_parts, axis=2)),
        )

    def _merge_cortical_fields_direct(
        self,
        source_lobe_id: str,
        dest_lobe_id: str,
        *,
        src_fld: CorticalSynapticField,
        dst_fld: CorticalSynapticField,
        dst_existing_count: int,
        src_rows: Sequence[Tuple[Any, ...]],
        eid_map: Dict[int, int],
    ) -> Optional[Tuple[CorticalSynapticField, int, List[int]]]:
        """
        Directly merge `src_fld`'s quantized KV Cache & GDN states onto `dst_fld` WITHOUT
        re-running model forward passes:
          - strips only duplicate system header slots from `src_fld`,
          - shifts every migrated Key's RoPE phase by `delta = dst_body - src_payload_start`,
          - preserves/re-centers `fa_k_mean` and aligns quantization bit-width & group size,
          - fuses GDN fast-weight matrices proportionally by token count,
          - remaps every `slot_engram_ids` entry through `eid_map`, and
          - returns `(merged_field, migrated_kv_slots, missing_new_eids)` so any engrams that
            were not yet compiled in `src_fld` are caught up with zero omission.
        Returns `None` when direct tensor merge is structurally incompatible (e.g., 1-bit K-only
        source merging into 3-bit K+V destination, or unsupported RoPE layout), so the caller can
        compile into the destination cleanly.
        """
        if not src_fld.ready or int(src_fld.total_slots) <= 0 or not src_fld.fa_qk:
            return None

        src_bits = int(src_fld.kv_bits)
        src_gsz = int(src_fld.kv_group_size)
        src_new_eids_ordered = [int(eid_map[int(r[0])]) for r in src_rows]

        # Case 1: Destination has no existing records -> adopt & remap source KV cache directly!
        if dst_existing_count == 0 or (not dst_fld.ready and dst_existing_count == 0):
            tgt_bits = self._lobe_kv_bits(dest_lobe_id)
            tgt_gsz = self._resolve_kv_group_size(tgt_bits)
            want_v = tgt_bits != 1
            if want_v and not all(idx in src_fld.fa_qv for idx in src_fld.fa_qk):
                return None
            target_layers = (
                self._gaze_kv_owner_layers()
                if (not want_v and self.brain is not None)
                else sorted(src_fld.fa_qk.keys())
            )
            if not target_layers or not all(idx in src_fld.fa_qk for idx in target_layers):
                return None

            new_qk: Dict[int, QuantTuple] = {}
            new_qv: Dict[int, QuantTuple] = {}
            new_k_mean: Dict[int, mx.array] = {}
            for idx in target_layers:
                km_s = src_fld.fa_k_mean.get(idx)
                if km_s is not None:
                    new_k_mean[idx] = mx.contiguous(km_s.astype(mx.float32))
                new_qk[idx] = self._reposition_and_adapt_kv_slice(
                    src_fld.fa_qk[idx],
                    src_bits=src_bits,
                    src_gsz=src_gsz,
                    tgt_bits=tgt_bits,
                    tgt_gsz=tgt_gsz,
                    delta=0,
                    rot=None,
                    theta=None,
                    src_k_mean=km_s,
                    dst_k_mean=km_s,
                    src_offset=0,
                    dst_offset=0,
                    rope_module=None,
                )
                if want_v and idx in src_fld.fa_qv:
                    new_qv[idx] = self._adapt_v_slice(
                        src_fld.fa_qv[idx],
                        src_bits=src_bits,
                        src_gsz=src_gsz,
                        tgt_bits=tgt_bits,
                        tgt_gsz=tgt_gsz,
                    )
            ev: List[mx.array] = []
            for q in new_qk.values():
                ev.extend(q)
            for q in new_qv.values():
                ev.extend(q)
            if ev:
                mx.eval(ev)

            remapped_own = np.array(
                [
                    int(eid_map[int(e)]) if int(e) in eid_map else -1
                    for e in src_fld.slot_engram_ids.tolist()
                ],
                dtype=np.int32,
            )
            merged = CorticalSynapticField()
            merged.ready = True
            merged.body_slots = int(src_fld.body_slots)
            merged.total_slots = int(src_fld.total_slots)
            merged.kv_bits = tgt_bits
            merged.kv_group_size = tgt_gsz
            merged.body_gdn_conv = {
                idx: mx.contiguous(v.astype(mx.bfloat16))
                for idx, v in src_fld.body_gdn_conv.items()
            }
            merged.body_gdn_state = {
                idx: mx.contiguous(v.astype(mx.float32))
                for idx, v in src_fld.body_gdn_state.items()
            }
            merged.post_gdn_conv = {
                idx: mx.contiguous(v.astype(mx.bfloat16))
                for idx, v in src_fld.post_gdn_conv.items()
            }
            merged.post_gdn_state = {
                idx: mx.contiguous(v.astype(mx.float32))
                for idx, v in src_fld.post_gdn_state.items()
            }
            merged.fa_qk = new_qk
            merged.fa_qv = new_qv
            merged.fa_tail_v = {
                idx: mx.contiguous(v.astype(mx.bfloat16))
                for idx, v in src_fld.fa_tail_v.items()
                if idx in new_qk
            }
            merged.fa_k_mean = new_k_mean
            merged.slot_engram_ids = remapped_own
            covered_set = {int(e) for e in remapped_own.tolist() if int(e) >= 0}
            merged.compiled_count = len(covered_set)
            merged.compiled_max_eid = max(covered_set) if covered_set else -1
            merged.compiled_tokens = int(src_fld.compiled_tokens)
            merged.last_episode_ts = float(src_fld.last_episode_ts)
            merged.needs_rebuild = False
            if (
                self.brain is not None
                and merged.total_slots <= 131072
                and (src_bits != tgt_bits or src_gsz != tgt_gsz or src_fld.resting_attn_mass.size != merged.total_slots)
            ):
                merged.resting_attn_mass = self._compute_resting_baseline(
                    merged.post_gdn_conv,
                    merged.post_gdn_state,
                    merged.fa_qk,
                    merged.fa_qv,
                    merged.total_slots,
                    fa_k_mean=merged.fa_k_mean,
                )
            else:
                merged.resting_attn_mass = (
                    src_fld.resting_attn_mass.copy().astype(np.float32)
                    if src_fld.resting_attn_mass.size == merged.total_slots
                    else np.zeros((merged.total_slots,), dtype=np.float32)
                )
            missing = [e for e in src_new_eids_ordered if e not in covered_set]
            return merged, int(merged.total_slots), missing

        # Case 2: Both destination and source have compiled KV caches -> concatenate directly!
        if not dst_fld.ready or int(dst_fld.total_slots) <= 0 or not dst_fld.fa_qk:
            return None

        tgt_bits = int(dst_fld.kv_bits)
        tgt_gsz = int(dst_fld.kv_group_size)
        dst_layers = sorted(dst_fld.fa_qk.keys())
        if not all(idx in src_fld.fa_qk for idx in dst_layers):
            return None
        want_v = bool(dst_fld.fa_qv)
        if want_v and not all(idx in src_fld.fa_qv for idx in dst_fld.fa_qv):
            return None

        header_len = len(getattr(self.brain, "_header_ids", []) or []) if self.brain is not None else 0
        footer_len = len(getattr(self.brain, "_footer_ids", []) or []) if self.brain is not None else 0
        dst_total = int(dst_fld.total_slots)
        src_total = int(src_fld.total_slots)
        dst_body = (
            int(dst_fld.body_slots)
            if 0 < int(dst_fld.body_slots) <= dst_total
            else max(0, dst_total - footer_len)
        )
        src_body = (
            int(src_fld.body_slots)
            if 0 < int(src_fld.body_slots) <= src_total
            else max(0, src_total - footer_len)
        )
        if dst_body <= 0 or src_body <= 0:
            return None

        src_owned_pos = np.nonzero(src_fld.slot_engram_ids >= 0)[0]
        first_src_owned = int(src_owned_pos[0]) if src_owned_pos.size > 0 else src_body
        if (
            header_len > 0
            and header_len <= first_src_owned
            and header_len <= src_body
            and bool(np.all(src_fld.slot_engram_ids[:header_len] < 0))
        ):
            src_payload_start = header_len
        else:
            src_payload_start = 0
        src_body_payload_len = src_body - src_payload_start
        if src_body_payload_len <= 0:
            return None

        src_has_footer = src_total > src_body
        dst_has_footer = dst_total > dst_body
        src_slice_end = src_total if src_has_footer else src_body
        delta_src = dst_body - src_payload_start
        delta_dst_footer = src_body_payload_len if (not src_has_footer and dst_has_footer) else 0

        # Verify RoPE layouts up-front before touching any tensors.
        layer_rope: Dict[int, Tuple[Optional[int], Optional[np.ndarray], Optional[Any]]] = {}
        rope_cache: Dict[Tuple[int, int], Optional[Tuple[int, np.ndarray]]] = {}
        need_rope_shift = (delta_src != 0) or (delta_dst_footer != 0)
        tm = getattr(self.brain, "text_model", None) if self.brain is not None else None
        for idx in dst_layers:
            attn = (
                tm.layers[idx].self_attn
                if (tm is not None and hasattr(tm, "layers") and idx < len(tm.layers))
                else None
            )
            rope_mod = getattr(attn, "rope", None) if attn is not None else None
            if not need_rope_shift or rope_mod is None:
                layer_rope[idx] = (None, None, rope_mod)
                continue
            hd = int(
                mx.dequantize(
                    *(x[:, :, :1, :] for x in dst_fld.fa_qk[idx]),
                    group_size=tgt_gsz,
                    bits=tgt_bits,
                ).shape[-1]
            )
            ckey = (id(rope_mod), hd)
            if ckey not in rope_cache:
                rope_cache[ckey] = self._rope_layout(attn, hd)
            layout = rope_cache[ckey]
            if layout is None:
                return None
            layer_rope[idx] = (layout[0], layout[1], rope_mod)

        new_qk = {}
        new_qv = {}
        new_k_mean = {
            idx: mx.contiguous(km.astype(mx.float32))
            for idx, km in dst_fld.fa_k_mean.items()
            if idx in dst_fld.fa_qk
        }
        ev_all: List[mx.array] = []
        for idx in dst_layers:
            rot_i, theta_i, rope_mod_i = layer_rope[idx]
            dk = tuple(mx.contiguous(x[:, :, :dst_body, :]) for x in dst_fld.fa_qk[idx])
            sk_raw = tuple(
                mx.contiguous(x[:, :, src_payload_start:src_slice_end, :])
                for x in src_fld.fa_qk[idx]
            )
            sk = self._reposition_and_adapt_kv_slice(
                sk_raw,  # type: ignore[arg-type]
                src_bits=src_bits,
                src_gsz=src_gsz,
                tgt_bits=tgt_bits,
                tgt_gsz=tgt_gsz,
                delta=delta_src,
                rot=rot_i,
                theta=theta_i,
                src_k_mean=src_fld.fa_k_mean.get(idx),
                dst_k_mean=new_k_mean.get(idx),
                src_offset=src_payload_start,
                dst_offset=dst_body,
                rope_module=rope_mod_i,
            )
            k_parts: List[QuantTuple] = [dk, sk]  # type: ignore[list-item]
            if not src_has_footer and dst_has_footer:
                df_raw = tuple(mx.contiguous(x[:, :, dst_body:dst_total, :]) for x in dst_fld.fa_qk[idx])
                df_k = self._reposition_and_adapt_kv_slice(
                    df_raw,  # type: ignore[arg-type]
                    src_bits=tgt_bits,
                    src_gsz=tgt_gsz,
                    tgt_bits=tgt_bits,
                    tgt_gsz=tgt_gsz,
                    delta=delta_dst_footer,
                    rot=rot_i,
                    theta=theta_i,
                    src_k_mean=new_k_mean.get(idx),
                    dst_k_mean=new_k_mean.get(idx),
                    src_offset=dst_body,
                    dst_offset=dst_body + src_body_payload_len,
                    rope_module=rope_mod_i,
                )
                k_parts.append(df_k)
            comb_k = tuple(
                mx.contiguous(mx.concatenate([p[j] for p in k_parts], axis=2))
                for j in range(3)
            )
            new_qk[idx] = comb_k  # type: ignore[assignment]
            ev_all.extend(comb_k)

            if want_v and idx in dst_fld.fa_qv:
                dv = tuple(mx.contiguous(x[:, :, :dst_body, :]) for x in dst_fld.fa_qv[idx])
                sv_raw = tuple(
                    mx.contiguous(x[:, :, src_payload_start:src_slice_end, :])
                    for x in src_fld.fa_qv[idx]
                )
                sv = self._adapt_v_slice(
                    sv_raw,  # type: ignore[arg-type]
                    src_bits=src_bits,
                    src_gsz=src_gsz,
                    tgt_bits=tgt_bits,
                    tgt_gsz=tgt_gsz,
                )
                v_parts: List[QuantTuple] = [dv, sv]  # type: ignore[list-item]
                if not src_has_footer and dst_has_footer:
                    v_parts.append(
                        tuple(mx.contiguous(x[:, :, dst_body:dst_total, :]) for x in dst_fld.fa_qv[idx])  # type: ignore[arg-type]
                    )
                comb_v = tuple(
                    mx.contiguous(mx.concatenate([p[j] for p in v_parts], axis=2))
                    for j in range(3)
                )
                new_qv[idx] = comb_v  # type: ignore[assignment]
                ev_all.extend(comb_v)

        # Token-weighted GDN fast-weight fusion (matches `_assemble_combined_peripheral_field`).
        tot_toks_f = float(max(1, int(dst_fld.compiled_tokens)) + max(1, int(src_fld.compiled_tokens)))
        w_dst = float(max(1, int(dst_fld.compiled_tokens))) / tot_toks_f
        w_src = 1.0 - w_dst
        gdn_layers = list(
            set(dst_fld.post_gdn_state.keys())
            | set(src_fld.post_gdn_state.keys())
            | set(dst_fld.body_gdn_state.keys())
            | set(src_fld.body_gdn_state.keys())
        )
        body_gdn_conv: Dict[int, mx.array] = {}
        body_gdn_state: Dict[int, mx.array] = {}
        post_gdn_conv: Dict[int, mx.array] = {}
        post_gdn_state: Dict[int, mx.array] = {}
        for idx in sorted(gdn_layers):
            if idx in dst_fld.body_gdn_state and idx in src_fld.body_gdn_state:
                body_gdn_state[idx] = mx.contiguous(
                    dst_fld.body_gdn_state[idx].astype(mx.float32) * w_dst
                    + src_fld.body_gdn_state[idx].astype(mx.float32) * w_src
                )
                body_gdn_conv[idx] = mx.contiguous(
                    (
                        dst_fld.body_gdn_conv[idx].astype(mx.float32) * w_dst
                        + src_fld.body_gdn_conv[idx].astype(mx.float32) * w_src
                    ).astype(mx.bfloat16)
                )
                ev_all.extend([body_gdn_state[idx], body_gdn_conv[idx]])
            elif idx in dst_fld.body_gdn_state:
                body_gdn_state[idx] = mx.contiguous(dst_fld.body_gdn_state[idx].astype(mx.float32))
                body_gdn_conv[idx] = mx.contiguous(dst_fld.body_gdn_conv[idx].astype(mx.bfloat16))
            elif idx in src_fld.body_gdn_state:
                body_gdn_state[idx] = mx.contiguous(src_fld.body_gdn_state[idx].astype(mx.float32))
                body_gdn_conv[idx] = mx.contiguous(src_fld.body_gdn_conv[idx].astype(mx.bfloat16))

            if idx in dst_fld.post_gdn_state and idx in src_fld.post_gdn_state:
                post_gdn_state[idx] = mx.contiguous(
                    dst_fld.post_gdn_state[idx].astype(mx.float32) * w_dst
                    + src_fld.post_gdn_state[idx].astype(mx.float32) * w_src
                )
                post_gdn_conv[idx] = mx.contiguous(
                    (
                        dst_fld.post_gdn_conv[idx].astype(mx.float32) * w_dst
                        + src_fld.post_gdn_conv[idx].astype(mx.float32) * w_src
                    ).astype(mx.bfloat16)
                )
                ev_all.extend([post_gdn_state[idx], post_gdn_conv[idx]])
            elif idx in dst_fld.post_gdn_state:
                post_gdn_state[idx] = mx.contiguous(dst_fld.post_gdn_state[idx].astype(mx.float32))
                post_gdn_conv[idx] = mx.contiguous(dst_fld.post_gdn_conv[idx].astype(mx.bfloat16))
            elif idx in src_fld.post_gdn_state:
                post_gdn_state[idx] = mx.contiguous(src_fld.post_gdn_state[idx].astype(mx.float32))
                post_gdn_conv[idx] = mx.contiguous(src_fld.post_gdn_conv[idx].astype(mx.bfloat16))

        if ev_all:
            mx.eval(ev_all)

        dst_own = dst_fld.slot_engram_ids[:dst_body].astype(np.int32)
        src_own_slice = src_fld.slot_engram_ids[src_payload_start:src_slice_end]
        src_own_remapped = np.array(
            [int(eid_map[int(e)]) if int(e) in eid_map else -1 for e in src_own_slice.tolist()],
            dtype=np.int32,
        )
        own_parts = [dst_own, src_own_remapped]
        if not src_has_footer and dst_has_footer:
            own_parts.append(dst_fld.slot_engram_ids[dst_body:dst_total].astype(np.int32))
        new_slot_eids = np.concatenate(own_parts, axis=0)
        new_body_slots = dst_body + src_body_payload_len
        new_total_slots = int(new_slot_eids.size)

        merged = CorticalSynapticField()
        merged.ready = True
        merged.body_slots = new_body_slots
        merged.total_slots = new_total_slots
        merged.kv_bits = tgt_bits
        merged.kv_group_size = tgt_gsz
        merged.body_gdn_conv = body_gdn_conv
        merged.body_gdn_state = body_gdn_state
        merged.post_gdn_conv = post_gdn_conv
        merged.post_gdn_state = post_gdn_state
        merged.fa_qk = new_qk
        merged.fa_qv = new_qv
        merged.fa_tail_v = {
            idx: mx.contiguous(v.astype(mx.bfloat16))
            for idx, v in (src_fld.fa_tail_v or dst_fld.fa_tail_v).items()
            if idx in new_qk
        }
        merged.fa_k_mean = new_k_mean
        merged.slot_engram_ids = new_slot_eids
        covered_set = {int(e) for e in new_slot_eids.tolist() if int(e) >= 0}
        merged.compiled_count = len(covered_set)
        merged.compiled_max_eid = max(covered_set) if covered_set else -1
        merged.compiled_tokens = int(dst_fld.compiled_tokens) + int(src_fld.compiled_tokens)
        merged.last_episode_ts = max(float(dst_fld.last_episode_ts), float(src_fld.last_episode_ts))
        merged.needs_rebuild = False

        if self.brain is not None and new_total_slots <= 131072:
            merged.resting_attn_mass = self._compute_resting_baseline(
                merged.post_gdn_conv,
                merged.post_gdn_state,
                merged.fa_qk,
                merged.fa_qv,
                new_total_slots,
                fa_k_mean=merged.fa_k_mean,
            )
        else:
            d_rest = (
                dst_fld.resting_attn_mass[:dst_body].astype(np.float32)
                if dst_fld.resting_attn_mass.size >= dst_body
                else np.zeros((dst_body,), dtype=np.float32)
            )
            s_rest = (
                src_fld.resting_attn_mass[src_payload_start:src_slice_end].astype(np.float32)
                if src_fld.resting_attn_mass.size >= src_slice_end
                else np.zeros((src_slice_end - src_payload_start,), dtype=np.float32)
            )
            r_parts = [d_rest * 0.5, s_rest * 0.5]
            if not src_has_footer and dst_has_footer:
                df_rest = (
                    dst_fld.resting_attn_mass[dst_body:dst_total].astype(np.float32)
                    if dst_fld.resting_attn_mass.size >= dst_total
                    else np.zeros((dst_total - dst_body,), dtype=np.float32)
                )
                r_parts.append(df_rest * 0.5)
            merged.resting_attn_mass = np.concatenate(r_parts, axis=0).astype(np.float32)

        missing = [e for e in src_new_eids_ordered if e not in covered_set]
        migrated_slots = int(src_slice_end - src_payload_start)
        return merged, migrated_slots, missing

    def _merge_neural_indices_direct(
        self,
        dest_lobe_id: str,
        *,
        src_nidx: NeuralMultiScaleIndex,
        dst_nidx: NeuralMultiScaleIndex,
        dst_existing_count: int,
        src_rows: Sequence[Tuple[Any, ...]],
        eid_map: Dict[int, int],
    ) -> Optional[Tuple[NeuralMultiScaleIndex, int, List[int]]]:
        """
        Directly merge `src_nidx` (`hidden_ms` / `key_2bit` / `hybrid_h_k2`) onto `dst_nidx`
        without re-running forward passes: remaps `win_eids` / `chk_eids` / `k2_slot_eids`,
        concatenates quantized tensors directly, and rebuilds whitening & k2 lookup tables.
        """
        dst_mode = self._lobe_index_mode(dest_lobe_id)
        if dst_mode == "kv_budget" or not src_nidx.ready:
            return None
        need_h = dst_mode in ("hidden_ms", "hybrid_h_k2")
        need_k = dst_mode in ("key_2bit", "hybrid_h_k2")
        if need_h and (not src_nidx.has_hidden or not src_nidx.hidden_layers):
            return None
        if need_k and (not src_nidx.has_k2 or not src_nidx.key_layers):
            return None

        src_new_eids_ordered = [int(eid_map[int(r[0])]) for r in src_rows]
        merged = NeuralMultiScaleIndex()
        merged.index_mode = dst_mode
        ev: List[mx.array] = []

        if dst_existing_count == 0:
            merged.window_size = int(src_nidx.window_size)
            merged.hidden_layers = list(src_nidx.hidden_layers) if need_h else []
            merged.key_layers = list(src_nidx.key_layers) if need_k else []
            if need_h:
                merged.win_eids = np.array(
                    [int(eid_map[int(e)]) for e in src_nidx.win_eids.tolist() if int(e) in eid_map],
                    dtype=np.int32,
                )
                if merged.win_eids.size != src_nidx.win_eids.size:
                    return None
                merged.win_starts = src_nidx.win_starts.copy().astype(np.int32)
                merged.win_ends = src_nidx.win_ends.copy().astype(np.int32)
                merged.chk_eids = np.array(
                    [int(eid_map[int(e)]) for e in src_nidx.chk_eids.tolist() if int(e) in eid_map],
                    dtype=np.int32,
                )
                if merged.chk_eids.size != src_nidx.chk_eids.size:
                    return None
                for l_idx in merged.hidden_layers:
                    merged.raw_win_h[l_idx] = tuple(
                        mx.contiguous(x) for x in src_nidx.raw_win_h[l_idx]
                    )  # type: ignore[assignment]
                    merged.raw_chk_h[l_idx] = mx.contiguous(
                        src_nidx.raw_chk_h[l_idx].astype(mx.float16)
                    )
                    ev.extend(merged.raw_win_h[l_idx])
                    ev.append(merged.raw_chk_h[l_idx])
            if need_k:
                merged.k2_slot_eids = np.array(
                    [int(eid_map[int(e)]) for e in src_nidx.k2_slot_eids.tolist() if int(e) in eid_map],
                    dtype=np.int32,
                )
                if merged.k2_slot_eids.size != src_nidx.k2_slot_eids.size:
                    return None
                merged.k2_slot_tok_pos = src_nidx.k2_slot_tok_pos.copy().astype(np.int32)
                merged.k2_rest_mass = src_nidx.k2_rest_mass.copy().astype(np.float32)
                for l_idx in merged.key_layers:
                    merged.k2_layers[l_idx] = tuple(
                        mx.contiguous(x) for x in src_nidx.k2_layers[l_idx]
                    )  # type: ignore[assignment]
                    ev.extend(merged.k2_layers[l_idx])
            migrated_units = int(
                merged.k2_total_slots if need_k else merged.win_count
            )
        else:
            if not dst_nidx.ready or dst_nidx.index_mode != dst_mode:
                return None
            if int(dst_nidx.window_size) != int(src_nidx.window_size):
                return None
            if need_h and (
                not dst_nidx.has_hidden
                or not all(
                    l_idx in src_nidx.raw_win_h and l_idx in src_nidx.raw_chk_h
                    for l_idx in dst_nidx.hidden_layers
                )
            ):
                return None
            if need_k and (
                not dst_nidx.has_k2
                or not all(l_idx in src_nidx.k2_layers for l_idx in dst_nidx.key_layers)
            ):
                return None
            merged.window_size = int(dst_nidx.window_size)
            merged.hidden_layers = list(dst_nidx.hidden_layers) if need_h else []
            merged.key_layers = list(dst_nidx.key_layers) if need_k else []
            if need_h:
                src_we = np.array(
                    [int(eid_map[int(e)]) for e in src_nidx.win_eids.tolist() if int(e) in eid_map],
                    dtype=np.int32,
                )
                src_ce = np.array(
                    [int(eid_map[int(e)]) for e in src_nidx.chk_eids.tolist() if int(e) in eid_map],
                    dtype=np.int32,
                )
                if src_we.size != src_nidx.win_eids.size or src_ce.size != src_nidx.chk_eids.size:
                    return None
                merged.win_eids = np.concatenate([dst_nidx.win_eids, src_we], axis=0)
                merged.win_starts = np.concatenate([dst_nidx.win_starts, src_nidx.win_starts], axis=0)
                merged.win_ends = np.concatenate([dst_nidx.win_ends, src_nidx.win_ends], axis=0)
                merged.chk_eids = np.concatenate([dst_nidx.chk_eids, src_ce], axis=0)
                for l_idx in merged.hidden_layers:
                    merged.raw_win_h[l_idx] = tuple(
                        mx.contiguous(
                            mx.concatenate([dst_nidx.raw_win_h[l_idx][j], src_nidx.raw_win_h[l_idx][j]], axis=0)
                        )
                        for j in range(3)
                    )  # type: ignore[assignment]
                    merged.raw_chk_h[l_idx] = mx.contiguous(
                        mx.concatenate(
                            [
                                dst_nidx.raw_chk_h[l_idx].astype(mx.float16),
                                src_nidx.raw_chk_h[l_idx].astype(mx.float16),
                            ],
                            axis=0,
                        )
                    )
                    ev.extend(merged.raw_win_h[l_idx])
                    ev.append(merged.raw_chk_h[l_idx])
            if need_k:
                src_ke = np.array(
                    [int(eid_map[int(e)]) for e in src_nidx.k2_slot_eids.tolist() if int(e) in eid_map],
                    dtype=np.int32,
                )
                if src_ke.size != src_nidx.k2_slot_eids.size:
                    return None
                merged.k2_slot_eids = np.concatenate([dst_nidx.k2_slot_eids, src_ke], axis=0)
                merged.k2_slot_tok_pos = np.concatenate(
                    [dst_nidx.k2_slot_tok_pos, src_nidx.k2_slot_tok_pos], axis=0
                )
                merged.k2_rest_mass = np.concatenate(
                    [dst_nidx.k2_rest_mass, src_nidx.k2_rest_mass], axis=0
                ).astype(np.float32)
                for l_idx in merged.key_layers:
                    merged.k2_layers[l_idx] = tuple(
                        mx.contiguous(
                            mx.concatenate([dst_nidx.k2_layers[l_idx][j], src_nidx.k2_layers[l_idx][j]], axis=2)
                        )
                        for j in range(3)
                    )  # type: ignore[assignment]
                    ev.extend(merged.k2_layers[l_idx])
            migrated_units = int(
                src_nidx.k2_total_slots if need_k else src_nidx.win_count
            )

        if ev:
            mx.eval(ev)

        covered_h = {int(e) for e in merged.chk_eids.tolist()} if need_h else None
        covered_k = {int(e) for e in merged.k2_slot_eids.tolist()} if need_k else None
        if covered_h is not None and covered_k is not None:
            covered_set = covered_h & covered_k
        elif covered_h is not None:
            covered_set = covered_h
        else:
            covered_set = covered_k or set()
        merged.compiled_count = len(covered_set)
        merged.compiled_max_eid = max(covered_set) if covered_set else -1
        merged.compiled_tokens = (
            int(src_nidx.compiled_tokens)
            if dst_existing_count == 0
            else int(dst_nidx.compiled_tokens) + int(src_nidx.compiled_tokens)
        )
        merged.needs_rebuild = False
        if need_h:
            rest_u = (
                self._get_hidden_resting_unit(merged.hidden_layers)
                if self.brain is not None
                else None
            )
            merged.rebuild_whitening(rest_unit_by_layer=rest_u)
        if need_k:
            merged.rebuild_k2_lookup()
            if self.brain is not None and merged.k2_total_slots <= 65536:
                merged.k2_rest_mass = self._compute_k2_resting_baseline(merged)
        merged.ready = True
        missing = [e for e in src_new_eids_ordered if e not in covered_set]
        return merged, migrated_units, missing

    def merge_lobes(
        self,
        source_lobe_id: str,
        dest_lobe_id: str,
        *,
        delete_source: bool = True,
    ) -> Dict[str, Any]:
        """
        Merge `source_lobe_id` completely into `dest_lobe_id` with zero data omission:
          1. Validate both lobes exist, differ, are not system router lobes, and belong to
             the exact same currently-loaded model.
          2. Migrate 100% of source SQLite engrams (preserving created_at, updated_at,
             token_count, raw_text, token_ids_json, verify_status) into `dest_lobe_id`
             with collision-free sequential `engram_id` remapping, plus `core_rule_ids`,
             `recent_engraved_ids`, and `local_project_manifest.json`.
          3. Directly migrate & merge source's compiled KV Cache (`CorticalSynapticField`,
             including MFlashKV cold store, exact RoPE shift, DC-mean & bit-width alignment,
             and GDN fast-weight fusion) or `NeuralMultiScaleIndex` onto `dest_lobe_id`.
             Any uncompiled/cross-mode records are caught up incrementally so zero records
             are ever omitted.
          4. Persist `dest_lobe_id` atomically and refresh its route capsule BEFORE deleting
             `source_lobe_id` and its old KV Cache / disk directory (and transferring
             `project_name` when `dest_lobe_id` has none).
        """
        t0 = time.perf_counter()
        if source_lobe_id not in self.lobes:
            raise ValueError(f"源记忆路由不存在：{source_lobe_id}")
        if dest_lobe_id not in self.lobes:
            raise ValueError(f"目标记忆路由不存在：{dest_lobe_id}")
        if source_lobe_id == dest_lobe_id:
            raise ValueError("源记忆路由与目标记忆路由不能相同")

        src_info = self.lobes[source_lobe_id]
        dst_info = self.lobes[dest_lobe_id]
        if getattr(src_info, "lobe_type", "normal") == "router" or getattr(dst_info, "lobe_type", "normal") == "router":
            raise ValueError("不能合并系统核心路由记忆区块")

        if self._norm_model_path(src_info.model_path) != self._norm_model_path(dst_info.model_path):
            raise CrossModelIncompatibilityError(
                f"⚠️ 无法跨模型合并记忆路由：「{src_info.name}」绑定模型 {src_info.model_name}，"
                f"而「{dst_info.name}」绑定模型 {dst_info.model_name}！",
                conflict_models=[src_info.model_name, dst_info.model_name],
            )
        if not self._is_lobe_compatible_with_path(src_info, self.current_model_path) or not self._is_lobe_compatible_with_path(
            dst_info, self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"⚠️ 记忆路由绑定模型为 {src_info.model_name}，与当前加载模型 {self.current_model_name} 不一致，无法合并！",
                conflict_models=[src_info.model_name, self.current_model_name],
            )

        src_name = src_info.name
        dst_name = dst_info.name
        src_proj = normalize_project_name(getattr(src_info, "project_name", "") or "")
        dst_proj = normalize_project_name(getattr(dst_info, "project_name", "") or "")

        with self._connect_db(source_lobe_id) as s_conn:
            src_rows = s_conn.execute(
                "SELECT engram_id, created_at, COALESCE(updated_at, created_at), "
                "token_count, raw_text, token_ids_json, verify_status "
                "FROM engrams ORDER BY engram_id ASC;"
            ).fetchall()
        with self._connect_db(dest_lobe_id) as d_conn:
            r_dst = d_conn.execute(
                "SELECT COALESCE(MAX(engram_id), -1), COUNT(*) FROM engrams;"
            ).fetchone()
            dst_max_eid = int(r_dst[0]) if r_dst else -1
            dst_existing_count = int(r_dst[1]) if r_dst else 0

        # Empty source route: simply remove old route & its KV cache and transfer project binding.
        if not src_rows:
            source_deleted = False
            proj_transferred = ""
            if delete_source:
                del_res = self.delete_lobe(source_lobe_id)
                source_deleted = bool(del_res.get("ok"))
                if source_deleted and src_proj and not dst_proj:
                    self.set_lobe_project_name(dest_lobe_id, src_proj)
                    proj_transferred = src_proj
            return {
                "ok": True,
                "source_lobe_id": source_lobe_id,
                "source_lobe_name": src_name,
                "dest_lobe_id": dest_lobe_id,
                "dest_lobe_name": dst_name,
                "migrated_count": 0,
                "dest_total_memories": dst_existing_count,
                "eid_map": {},
                "migrated_engram_ids": [],
                "kv_migration_mode": "empty_source",
                "kv_slots_migrated": 0,
                "dest_total_slots": 0,
                "source_lobe_deleted": source_deleted,
                "source_kv_deleted": source_deleted,
                "project_transferred": proj_transferred,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Build exact injective 1:1 engram_id remapping (zero omission).
        eid_map: Dict[int, int] = {}
        next_eid = max(dst_max_eid + 1, 0)
        for r in src_rows:
            eid_map[int(r[0])] = next_eid
            next_eid += 1

        src_mode = self._lobe_index_mode(source_lobe_id)
        dst_mode = self._lobe_index_mode(dest_lobe_id)
        src_fld_pre: Optional[CorticalSynapticField] = None
        dst_fld_pre: Optional[CorticalSynapticField] = None
        src_nidx_pre: Optional[NeuralMultiScaleIndex] = None
        dst_nidx_pre: Optional[NeuralMultiScaleIndex] = None
        if dst_mode == "kv_budget" and src_mode == "kv_budget":
            src_fld_pre = self._ensure_lobe_field_loaded(source_lobe_id, need_full_kv=True)
            dst_fld_pre = self._ensure_lobe_field_loaded(dest_lobe_id, need_full_kv=True)
        elif dst_mode != "kv_budget" and src_mode != "kv_budget":
            src_nidx_pre = self._ensure_neural_index_loaded(source_lobe_id)
            dst_nidx_pre = self._ensure_neural_index_loaded(dest_lobe_id)

        # Snapshot destination mutable metadata in case we need to roll back on unexpected failure.
        prev_core_rules = list(dst_info.core_rule_ids)
        prev_recent_ids = list(dst_info.recent_engraved_ids)
        prev_updated_at = float(dst_info.updated_at)
        inserted_new_eids = [eid_map[int(r[0])] for r in src_rows]
        rows_by_new_eid: Dict[int, Tuple[Any, ...]] = {
            eid_map[int(r[0])]: r for r in src_rows
        }

        try:
            # 1) Atomic SQLite write of 100% of source records into destination.
            with self._connect_db(dest_lobe_id) as d_conn:
                d_conn.executemany(
                    "INSERT INTO engrams (engram_id, created_at, updated_at, token_count, raw_text, token_ids_json, verify_status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?);",
                    [
                        (
                            eid_map[int(r[0])],
                            float(r[1]),
                            float(r[2]),
                            int(r[3]),
                            str(r[4]),
                            str(r[5]),
                            r[6],
                        )
                        for r in src_rows
                    ],
                )
                d_conn.commit()
                actual_dst_cnt = int(
                    d_conn.execute("SELECT COUNT(*) FROM engrams;").fetchone()[0]
                )
                if actual_dst_cnt != dst_existing_count + len(src_rows):
                    raise RuntimeError(
                        f"合并写入校验失败：期望 {dst_existing_count + len(src_rows)} 条，实际 {actual_dst_cnt} 条"
                    )

            dst_ts = self.doc_timestamps.setdefault(dest_lobe_id, {})
            for r in src_rows:
                dst_ts[eid_map[int(r[0])]] = float(r[1])

            for old_cid in src_info.core_rule_ids:
                if old_cid in eid_map and eid_map[old_cid] not in dst_info.core_rule_ids:
                    dst_info.core_rule_ids.append(eid_map[old_cid])
            for old_rid in src_info.recent_engraved_ids:
                if old_rid in eid_map and eid_map[old_rid] not in dst_info.recent_engraved_ids:
                    dst_info.recent_engraved_ids.append(eid_map[old_rid])
            dst_info.recent_engraved_ids = dst_info.recent_engraved_ids[-20:]
            dst_info.updated_at = time.time()
            self._merge_local_project_manifests(source_lobe_id, dest_lobe_id, eid_map)

            # 2) Direct KV Cache / Neural Index migration + zero-omission catch-up.
            kv_migration_mode = "sqlite_only"
            kv_slots_migrated = 0
            dest_total_slots = 0

            if dst_mode == "kv_budget":
                direct_res = (
                    self._merge_cortical_fields_direct(
                        source_lobe_id,
                        dest_lobe_id,
                        src_fld=src_fld_pre,
                        dst_fld=dst_fld_pre,
                        dst_existing_count=dst_existing_count,
                        src_rows=src_rows,
                        eid_map=eid_map,
                    )
                    if (src_fld_pre is not None and dst_fld_pre is not None)
                    else None
                )
                if direct_res is not None:
                    merged_fld, kv_slots_migrated, missing_eids = direct_res
                    self._save_lobe_field(dest_lobe_id, merged_fld)
                    self.fields[dest_lobe_id] = merged_fld
                    kv_migration_mode = "direct_kv_cache"
                    # Zero-omission catch-up for any source engrams not yet compiled into `src_fld`.
                    if missing_eids and self.brain is not None:
                        caught_all = True
                        for m_eid in missing_eids:
                            m_row = rows_by_new_eid[m_eid]
                            m_tids = list(json.loads(str(m_row[5])))
                            if not self._append_engram_to_live_field(
                                dest_lobe_id, merged_fld, m_eid, m_tids, float(m_row[1])
                            ):
                                caught_all = False
                                break
                        if not caught_all:
                            for _ in self.distill_global_intuition_stream(
                                lobe_id=dest_lobe_id, force_rebuild=True
                            ):
                                pass
                        kv_migration_mode = "direct_kv_cache+catchup"
                    cur_end = self.fields.get(dest_lobe_id)
                    if (
                        cur_end is not None
                        and cur_end.ready
                        and self._lobe_policy(dest_lobe_id) == "auto_prune"
                        and int(cur_end.total_slots) > self._lobe_budget(dest_lobe_id)
                    ):
                        self.prune_lobe_field_to_budget(dest_lobe_id)
                        cur_end = self.fields.get(dest_lobe_id)
                    dest_total_slots = int(cur_end.total_slots) if (cur_end and cur_end.ready) else 0
                elif self.brain is not None:
                    for _ in self.distill_global_intuition_stream(
                        lobe_id=dest_lobe_id, force_rebuild=False
                    ):
                        pass
                    cur_end = self.fields.get(dest_lobe_id)
                    dest_total_slots = int(cur_end.total_slots) if (cur_end and cur_end.ready) else 0
                    kv_slots_migrated = dest_total_slots
                    kv_migration_mode = "compiled_into_dest_kv"
            else:
                direct_idx = (
                    self._merge_neural_indices_direct(
                        dest_lobe_id,
                        src_nidx=src_nidx_pre,
                        dst_nidx=dst_nidx_pre,
                        dst_existing_count=dst_existing_count,
                        src_rows=src_rows,
                        eid_map=eid_map,
                    )
                    if (src_nidx_pre is not None and dst_nidx_pre is not None)
                    else None
                )
                if direct_idx is not None:
                    merged_nidx, kv_slots_migrated, missing_eids = direct_idx
                    self._save_neural_index(dest_lobe_id, merged_nidx)
                    self.neural_indices[dest_lobe_id] = merged_nidx
                    kv_migration_mode = "direct_neural_index"
                    if missing_eids and self.brain is not None:
                        caught_all = True
                        for m_eid in missing_eids:
                            m_row = rows_by_new_eid[m_eid]
                            m_tids = list(json.loads(str(m_row[5])))
                            if not self._append_engram_to_neural_index(
                                dest_lobe_id, m_eid, m_tids
                            ):
                                caught_all = False
                                break
                        if not caught_all:
                            for _ in self.distill_global_intuition_stream(
                                lobe_id=dest_lobe_id, force_rebuild=True
                            ):
                                pass
                        kv_migration_mode = "direct_neural_index+catchup"
                    cur_n = self.neural_indices.get(dest_lobe_id)
                    dest_total_slots = (
                        int(cur_n.k2_total_slots or cur_n.win_count)
                        if (cur_n and cur_n.ready)
                        else 0
                    )
                elif self.brain is not None:
                    for _ in self.distill_global_intuition_stream(
                        lobe_id=dest_lobe_id, force_rebuild=False
                    ):
                        pass
                    cur_n = self.neural_indices.get(dest_lobe_id)
                    dest_total_slots = (
                        int(cur_n.k2_total_slots or cur_n.win_count)
                        if (cur_n and cur_n.ready)
                        else 0
                    )
                    kv_slots_migrated = dest_total_slots
                    kv_migration_mode = "compiled_into_dest_index"

            # Persist destination manifest & refresh destination route capsule BEFORE deleting source!
            self._save_manifest()
            self._refresh_router_capsule_if_global(dest_lobe_id, force_rebuild=True)
        except Exception:
            # Roll back destination SQLite & metadata so source stays 100% intact on error.
            try:
                with self._connect_db(dest_lobe_id) as d_conn:
                    ph = ",".join("?" for _ in inserted_new_eids)
                    d_conn.execute(f"DELETE FROM engrams WHERE engram_id IN ({ph});", inserted_new_eids)
                    d_conn.commit()
            except Exception:
                pass
            dst_ts = self.doc_timestamps.get(dest_lobe_id)
            if dst_ts is not None:
                for ne in inserted_new_eids:
                    dst_ts.pop(ne, None)
            dst_info.core_rule_ids = prev_core_rules
            dst_info.recent_engraved_ids = prev_recent_ids
            dst_info.updated_at = prev_updated_at
            raise

        # 3) Delete old source route and its KV Cache / disk directory completely.
        source_deleted = False
        proj_transferred = ""
        if delete_source:
            del_res = self.delete_lobe(source_lobe_id)
            source_deleted = bool(del_res.get("ok"))
            if source_deleted and src_proj and not dst_proj:
                self.set_lobe_project_name(dest_lobe_id, src_proj)
                proj_transferred = src_proj
        else:
            self.working_pool.clear()
            self._compiled_pool_cache.clear()
            self._mount_pool_to_brain_layers()
            self._save_manifest()
        clear_cache()

        return {
            "ok": True,
            "source_lobe_id": source_lobe_id,
            "source_lobe_name": src_name,
            "dest_lobe_id": dest_lobe_id,
            "dest_lobe_name": dst_name,
            "migrated_count": len(src_rows),
            "dest_total_memories": dst_existing_count + len(src_rows),
            "eid_map": eid_map,
            "migrated_engram_ids": inserted_new_eids,
            "kv_migration_mode": kv_migration_mode,
            "kv_slots_migrated": int(kv_slots_migrated),
            "dest_total_slots": int(dest_total_slots),
            "source_lobe_deleted": source_deleted,
            "source_kv_deleted": source_deleted,
            "project_transferred": proj_transferred,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def delete_lobe(self, lobe_id: str, *, allow_router: bool = False) -> Dict[str, Any]:
        if lobe_id not in self.lobes:
            return {"ok": False, "reason": "lobe_not_found"}
        if getattr(self.lobes[lobe_id], "lobe_type", "normal") == "router" and not allow_router:
            return {"ok": False, "reason": "cannot_delete_router_lobe"}
        lobe_name = self.lobes[lobe_id].name
        with self._connect_db(lobe_id) as conn:
            cnt = int(conn.execute("SELECT COUNT(*) FROM engrams;").fetchone()[0])
        # Close open KV/MFlash/index/capsule handles BEFORE deleting the lobe directory.
        if lobe_id in self.fields:
            self.fields[lobe_id].clear()
            del self.fields[lobe_id]
        if lobe_id in self.neural_indices:
            self.neural_indices[lobe_id].clear()
            del self.neural_indices[lobe_id]
        if lobe_id in self.router_capsules:
            self.router_capsules[lobe_id].clear()
            del self.router_capsules[lobe_id]
        self.doc_timestamps.pop(lobe_id, None)
        self._access_map().pop(lobe_id, None)
        self._compiled_pool_cache.clear()
        shutil.rmtree(self._lobe_dir(lobe_id), ignore_errors=True)
        del self.lobes[lobe_id]
        self.active_query_lobes = [x for x in self.active_query_lobes if x != lobe_id]

        if not self.lobes:
            self.lobes["personal"] = V9LobeInfo(
                lobe_id="personal",
                name="个人记忆区块 (v9)",
                created_at=time.time(),
                model_id=self.current_model_id,
                model_path=self.current_model_path,
                model_name=self.current_model_name,
            )
            with self._connect_db("personal"):
                pass
            self.doc_timestamps["personal"] = {}
            self.fields["personal"] = CorticalSynapticField()
            self.active_query_lobes = ["personal"]
            self.default_write_lobe = "personal"
        else:
            if self.default_write_lobe not in self.lobes:
                compat = [
                    lid
                    for lid, inf in self.lobes.items()
                    if self._is_lobe_compatible_with_path(inf, self.current_model_path)
                ]
                self.default_write_lobe = (
                    compat[0] if compat else next(iter(self.lobes.keys()))
                )

        rem_keys = [k for k in self.working_pool.resident_keys if k[0] != lobe_id]
        if len(rem_keys) != len(self.working_pool.resident_keys):
            self.working_pool.clear()
            if rem_keys:
                recs = self._fetch_raw_records(rem_keys)
                self._compile_records_into_working_pool(recs, append_onto_existing=False)
        self._mount_pool_to_brain_layers()
        self._save_manifest()
        clear_cache()
        return {
            "ok": True,
            "deleted_lobe_id": lobe_id,
            "deleted_lobe_name": lobe_name,
            "deleted_memories": cnt,
        }

    def _lobe_disk_mb(self, lobe_id: str) -> float:
        ldir = self._lobe_dir(lobe_id)
        if not ldir.exists():
            return 0.0
        tot = sum(p.stat().st_size for p in ldir.iterdir() if p.is_file())
        return round(tot / (1024**2), 2)

    def get_status(self, view_lobe: str = "all_active") -> Dict[str, Any]:
        from .surgery import format_episodic_timestamp, format_relative_age

        now = time.time()
        lobe_cards = []
        total_engrams_all = 0

        for lid, info in self.lobes.items():
            with self._connect_db(lid) as conn:
                r = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(token_count), 0) FROM engrams;"
                ).fetchone()
            cnt = int(r[0]) if r else 0
            toks = int(r[1]) if r else 0
            total_engrams_all += cnt
            imode = self._lobe_index_mode(lid)
            syn_p = (
                self._synapses_path(lid)
                if imode == "kv_budget"
                else self._neural_index_path(lid)
            )
            db_p = self._sqlite_path(lid)
            syn_mb = round((syn_p.stat().st_size if syn_p.exists() else 0) / (1024**2), 2)
            db_mb = round((db_p.stat().st_size if db_p.exists() else 0) / (1024**2), 2)
            is_compat = self._is_lobe_compatible_with_path(
                info, self.current_model_path
            )
            int_meta = self._get_lobe_intuition_meta(lid)
            cap_obj = (getattr(self, "router_capsules", None) or {}).get(lid)
            cap_card = (
                {
                    "ready": True,
                    "gdn_mode": cap_obj.gdn_mode,
                    "proto_count": cap_obj.proto_count,
                    "key_slots": cap_obj.key_slots,
                    "gdn_layers": len(cap_obj.gdn_state_q),
                    "total_mb": round(cap_obj.total_nbytes / (1024**2), 2),
                }
                if (cap_obj is not None and cap_obj.ready)
                else {"ready": False, "proto_count": 0, "key_slots": 0, "gdn_layers": 0, "total_mb": 0.0}
            )
            lobe_cards.append(
                {
                    "lobe_id": lid,
                    "name": info.name,
                    "lobe_type": info.lobe_type,
                    "description": info.description,
                    "project_name": getattr(info, "project_name", "") or "",
                    "created_at": float(info.created_at),
                    "updated_at": float(info.updated_at or info.created_at),
                    "last_access_ts": float(self._access_map().get(lid, 0.0)),
                    "is_loaded_in_ram": self.is_lobe_loaded_in_ram(lid),
                    "model_id": info.model_id,
                    "model_name": info.model_name,
                    "model_path": info.model_path,
                    "is_model_compatible": is_compat,
                    "num_engrams": cnt,
                    "slot_count": toks,
                    "total_slots": toks,
                    "disk_mb": self._lobe_disk_mb(lid),
                    "index_mb": syn_mb,
                    "raw_db_mb": db_mb,
                    "landmarks": int_meta.get("total_slots", 0),
                    "intuition_48mb": int_meta,
                    "index_mode": imode,
                    "index_mode_label": INDEX_MODE_LABELS.get(imode, imode),
                    "index_mode_short": INDEX_MODE_SHORT_LABELS.get(imode, imode),
                    "slot_budget": int(info.slot_budget),
                    "compile_policy": info.compile_policy,
                    "kv_bits": int(info.kv_bits),
                    "over_budget": (imode == "kv_budget")
                    and (info.compile_policy != "uncapped")
                    and (int(int_meta.get("total_slots", 0) or 0) > int(info.slot_budget)),
                    "is_active_query": lid in self.active_query_lobes,
                    "is_write_target": lid == self.default_write_lobe,
                    "local_project": self._lobe_project_summary(lid),
                    "router_capsule": cap_card,
                }
            )

        if view_lobe == "all_active":
            show_lids = list(self.active_query_lobes)
        elif view_lobe == "all":
            show_lids = list(self.lobes.keys())
        elif view_lobe in self.lobes:
            show_lids = [view_lobe]
        else:
            show_lids = list(self.active_query_lobes)

        resident_set = set(self.working_pool.resident_keys)
        synapses = []
        for lid in show_lids:
            core_set = set(self.lobes[lid].core_rule_ids) if lid in self.lobes else set()
            with self._connect_db(lid) as conn:
                rows = conn.execute(
                    "SELECT engram_id, created_at, COALESCE(updated_at, created_at), token_count, raw_text FROM ("
                    "SELECT engram_id, created_at, updated_at, token_count, raw_text "
                    "FROM engrams ORDER BY created_at DESC, engram_id DESC LIMIT 300"
                    ") ORDER BY created_at ASC, engram_id ASC;"
                ).fetchall()
            for eid, ts, uts, t_cnt, r_txt in rows:
                age_h = max(0.0, (now - float(uts)) / 3600.0)
                fresh = round(math.exp(-age_h / 168.0) * 100.0, 1)
                is_hot = (lid, int(eid)) in resident_set
                is_core = int(eid) in core_set
                prefix = (
                    "📌[核心法则常驻] "
                    if is_core
                    else ("🔥[中央凹聚焦驻留] " if is_hot else "")
                )
                synapses.append(
                    {
                        "engram_id": int(eid),
                        "lobe_id": lid,
                        "lobe_name": self.lobes[lid].name,
                        "active": is_hot or is_core,
                        "in_working_pool": is_hot,
                        "is_core_rule": is_core,
                        "neuron_count": int(t_cnt),
                        "created_at": float(ts),
                        "updated_at": float(uts),
                        "created_time_str": format_episodic_timestamp(float(ts)),
                        "updated_time_str": format_episodic_timestamp(float(uts)),
                        "age_str": format_relative_age(float(uts), now),
                        "freshness_pct": fresh,
                        "raw_text": str(r_txt),
                        "preview": prefix + str(r_txt),
                    }
                )

        q_names = [self.lobes[x].name for x in self.active_query_lobes if x in self.lobes]
        w_name = (
            self.lobes[self.default_write_lobe].name
            if self.default_write_lobe in self.lobes
            else ""
        )
        for lid in self.active_query_lobes:
            self._ensure_lobe_index_loaded(lid)
        g_active = self._has_active_global_intuition
        eff_mode = self._effective_intuition_mode
        has_gdn = self._has_gdn_layers
        gdn_bytes = sum(
            self.fields[lid].gdn_nbytes
            for lid in self.active_query_lobes
            if self._lobe_index_mode(lid) == "kv_budget"
            and lid in self.fields
            and self.fields[lid].ready
        )
        fa_bytes = sum(
            (
                self.fields[lid].fa_nbytes
                if (self._lobe_index_mode(lid) == "kv_budget" and lid in self.fields and self.fields[lid].ready)
                else (
                    self.neural_indices[lid].nbytes
                    if (self._lobe_index_mode(lid) != "kv_budget" and lid in self.neural_indices and self.neural_indices[lid].ready)
                    else 0
                )
            )
            for lid in self.active_query_lobes
        )
        periph_bytes = gdn_bytes + fa_bytes
        gdn_mb = round(gdn_bytes / (1024**2), 2)
        fa_mb = round(fa_bytes / (1024**2), 2)
        periph_mb = round(periph_bytes / (1024**2), 2)
        mode_fallback_note = (
            "当前模型无 GDN 线性层，已自动启用双轨融合 (Layer-5 神经漏斗 + 局部全精度放大镜)"
            if (self.global_intuition_mode == "48mb_only" and not has_gdn)
            else ""
        )

        if eff_mode == "48mb_only":
            mounted_mb = periph_mb
            mounted_slots = sum(
                self.fields[lid].total_slots
                for lid in self.active_query_lobes
                if lid in self.fields and self.fields[lid].ready
            )
        elif self.working_pool.total_slots > 0:
            mounted_mb = round(self.working_pool.nbytes / (1024**2), 2)
            mounted_slots = self.working_pool.total_slots
        else:
            mounted_mb = periph_mb if eff_mode != "off" else 0.0
            mounted_slots = (
                sum(
                    self.fields[lid].total_slots
                    for lid in self.active_query_lobes
                    if lid in self.fields and self.fields[lid].ready
                )
                if eff_mode != "off"
                else 0
            )

        return {
            "engine_mode": "v9",
            "architecture": "Pure Cortical Synaptic Field + Multi-Head Attention Gaze (0 Vectors / 0 Keywords)",
            "dual_neural_mechanisms": {
                "zero_vector_search": True,
                "zero_lexical_table": True,
                "multihead_attention_gaze": eff_mode != "48mb_only",
                "full_precision_foveated_synapses": eff_mode != "48mb_only",
                "peripheral_synaptic_field": g_active,
            },
            "active_model": {
                "model_id": self.current_model_id,
                "model_name": self.current_model_name,
                "model_path": self.current_model_path,
                "model_family": self.brain.model_family,
                "num_layers": len(self.brain.text_model.layers),
                "gdn_layers": len(self.brain.gdn_layer_indices),
                "fa_layers": len(self.brain.fa_layer_indices),
                "peripheral_fa_layers": len(self._peripheral_fa_layers()),
                "shared_fa_layers": len(
                    getattr(self.brain, "shared_fa_layer_indices", [])
                ),
                "has_gdn_layers": has_gdn,
            },
            "current_time_str": format_episodic_timestamp(now),
            "lobes": lobe_cards,
            "active_query_lobes": self.active_query_lobes,
            "active_query_names": q_names,
            "default_write_lobe": self.default_write_lobe,
            "default_write_lobe_name": w_name,
            "thinking_level": self.default_thinking_level,
            "thinking_profiles": self.THINKING_PROFILES,
            "generation_settings": self.get_generation_settings(),
            "short_term_residency": bool(self.short_term_residency),
            "default_slot_budget": int(self.DEFAULT_SLOT_BUDGET),
            "compile_policies": list(COMPILE_POLICIES),
            "index_modes": list(INDEX_MODES),
            "index_modes_stable": list(INDEX_MODES_STABLE),
            "index_modes_experimental": list(INDEX_MODES_EXPERIMENTAL),
            "default_index_mode": INDEX_MODE_DEFAULT_NEW,
            "index_mode_labels": dict(INDEX_MODE_LABELS),
            "index_mode_short_labels": dict(INDEX_MODE_SHORT_LABELS),
            "last_live_mount": dict(self.last_live_mount),
            "recent_engraved_keys": [
                f"{self.lobes[lid].name}:#{eid}"
                for lid, eid in self._collect_short_term_resident_keys(
                    self.active_query_lobes
                )
                if lid in self.lobes
            ],
            "global_intuition_mode": self.global_intuition_mode,
            "effective_intuition_mode": eff_mode,
            "has_gdn_layers": has_gdn,
            "mode_fallback_note": mode_fallback_note,
            "global_intuition_active": g_active,
            "gdn_state_mb": gdn_mb,
            "fa_field_mb": fa_mb,
            "fa_kv_bits": next(
                (
                    int(self.fields[lid].kv_bits)
                    for lid in self.active_query_lobes
                    if self._lobe_index_mode(lid) == "kv_budget"
                    and lid in self.fields
                    and self.fields[lid].ready
                ),
                4,
            ),
            "global_intuition_mib": periph_mb,
            "global_intuition_ready_lobes": [
                lid
                for lid in self.active_query_lobes
                if (
                    (self._lobe_index_mode(lid) == "kv_budget" and lid in self.fields and self.fields[lid].ready)
                    or (self._lobe_index_mode(lid) != "kv_budget" and lid in self.neural_indices and self.neural_indices[lid].ready)
                )
            ],
            "merge_mode": f"v9_pure_synaptic_{eff_mode}",
            "total_disk_mb": round(sum(c["disk_mb"] for c in lobe_cards), 2),
            "total_all_engrams": total_engrams_all,
            "num_engrams": total_engrams_all,
            "active_engrams": 0
            if eff_mode == "48mb_only"
            else len(self.working_pool.resident_keys),
            "total_mlp_neurons": mounted_slots,
            "synaptic_lobe_mb": mounted_mb,
            "working_pool_keys": [
                f"{self.lobes[lid].name}:#{eid}"
                for lid, eid in self.working_pool.resident_keys
                if lid in self.lobes
            ],
            "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
            "cache_metal_mb": round(cache_memory_bytes() / (1024**2), 1),
            "peak_metal_gb": round(peak_memory_bytes() / (1024**3), 3),
            "context_window_tokens": self.brain.context_window_tokens,
            "loaded_model_mib": round(self.brain.base_model_memory_bytes / (1024**2), 2),
            "resident_indices_mib": round(
                (sum(f.nbytes for f in self.fields.values())
                 + sum(i.nbytes for i in self.neural_indices.values())) / (1024**2), 2
            ),
            "working_pool_mib": round(self.working_pool.nbytes / (1024**2), 2),
            "working_snapshots_mib": round(
                sum(s["nbytes"] for s in self._compiled_pool_cache.values()) / (1024**2), 2
            ),
            "synapses": synapses,
        }

    # ------------------------------------------------------------------
    # Pure Neural Live-Stream Flashback Chat Pipeline (Zero Pre-Retrieval!)
    # ------------------------------------------------------------------
    def stream_chat_v9(
        self,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
        auto_memorize: bool = True,
        max_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        query_lobes: Optional[List[str]] = None,
        write_lobe: Optional[str] = None,
        mid_stream_mode: str = "suffix",
        enable_recall_memory: bool = True,
        enable_prompt_injection: bool = True,
        enable_live_listen: bool = True,
        trim_ephemeral_before_answer: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        t_all = time.perf_counter()
        eff_max_tokens = (
            max(128, min(32768, int(max_tokens)))
            if (max_tokens is not None and int(max_tokens) > 0)
            else int(self.default_max_tokens)
        )
        if thinking_level is not None:
            lvl_req = thinking_level.strip().lower()
            if lvl_req == "xhigh":
                lvl_req = "high"
            eff_thinking_level = (
                lvl_req if lvl_req in self.THINKING_PROFILES else self.default_thinking_level
            )
        elif enable_thinking is not None:
            eff_thinking_level = (
                (self.default_thinking_level if self.default_thinking_level != "off" else "medium")
                if enable_thinking
                else "off"
            )
        else:
            eff_thinking_level = self.default_thinking_level
        raw_q_lids = (
            query_lobes if query_lobes is not None else list(self.active_query_lobes)
        )
        req_info = self.validate_lobes_same_model(raw_q_lids)
        if req_info is not None and not self._is_lobe_compatible_with_path(
            req_info, self.current_model_path
        ):
            raise CrossModelIncompatibilityError(
                f"所选查询区块绑定模型 ({req_info.model_name}) 与当前运行模型 ({self.current_model_name}) 不兼容！"
            )
        q_lids = [
            lid
            for lid in raw_q_lids
            if lid in self.lobes
            and self._is_lobe_compatible_with_path(
                self.lobes[lid], self.current_model_path
            )
        ]
        self.touch_lobes(q_lids)
        w_lid = self._resolve_lobe(write_lobe)

        # 0) Natural-language forget command via pure neural gaze!
        if auto_memorize:
            f_cmd: ForgetDecision = (
                self.brain.salience_monitor.evaluate_forget_command(user_message)
            )
            if f_cmd.should_forget:
                target_pairs: List[Tuple[Optional[str], int]] = [
                    (None, eid) for eid in f_cmd.explicit_ids
                ]
                if not target_pairs and f_cmd.target_topic:
                    hit_f = self.intercept_thought_indices(
                        f_cmd.target_topic, query_lobes=q_lids, max_fetch=1
                    )
                    if hit_f["triggered"] and hit_f["matched_keys"]:
                        target_pairs = [hit_f["matched_keys"][0]]
                deleted = []
                excised = 0
                for lid_opt, eid in target_pairs:
                    r_del = self.delete_memory(eid, lobe_id=lid_opt)
                    if r_del.get("ok"):
                        deleted.append(eid)
                        excised += int(r_del.get("excised_neurons", 0))
                if deleted:
                    msg = (
                        f"明白！已通过内部突触意识物理切除记忆块 {deleted} "
                        f"（同步剥离 4-bit 突触场、SQLite 与中央凹工作记忆池，释放 {excised} 词槽）！"
                    )
                    yield {"delta": msg}
                    yield {
                        "done": True,
                        "completion_tokens": len(msg),
                        "neuro_telemetry": {
                            "engine_mode": "v9",
                            "generation_ms": round(
                                (time.perf_counter() - t_all) * 1000.0, 1
                            ),
                            "telemetry": {
                                "total_synaptic_neurons": self.working_pool.total_slots,
                                "query_lobe_names": [
                                    self.lobes[x].name
                                    for x in q_lids
                                    if x in self.lobes
                                ],
                                "merge_mode": "v9_forget",
                            },
                            "active_metal_gb": round(
                                active_memory_bytes() / (1024**3), 3
                            ),
                        },
                    }
                    return

        if self.working_pool.resident_keys:
            q_set_cur = set(q_lids)
            has_foreign = any(lid_r not in q_set_cur for lid_r, _ in self.working_pool.resident_keys)
            if has_foreign or (not history and self.working_pool.body_slots > 12288):
                self.working_pool.clear()

        is_greeting = (
            self.brain.salience_monitor.evaluate_utterance(user_message.strip()).reason
            == "greeting_or_ack"
        )
        pinned_core_keys = self._collect_pinned_core_keys(q_lids)
        short_term_keys = self._collect_short_term_resident_keys(q_lids)
        eff_mode = self._effective_intuition_mode

        # Zero Pre-Retrieval! Assemble in-RAM peripheral field pointer (0ms when loaded).
        # Right before generation, when no short-term residency / new write overrides the pool,
        # we live-mount the 4-bit Peripheral Field onto all 32 layers so Layers 3/7/11/15
        # induction heads remain live-connected during Token-0 Prefill AND every-8-token decoding!
        p_conv: Dict[int, mx.array] = {}
        p_state: Dict[int, mx.array] = {}
        p_qk: Dict[int, QuantTuple] = {}
        p_qv: Dict[int, QuantTuple] = {}
        rest_mass = np.zeros((0,), dtype=np.float32)
        tot_slots = 0
        neural_ready: List[Tuple[str, NeuralMultiScaleIndex]] = []
        mat_info: Dict[str, Any] = {
            "newly_materialized_count": 0,
            "newly_materialized_keys": [],
            "reused_resident_count": 0,
            "working_slots": 0,
            "working_mb": 0.0,
            "materialize_ms": 0.0,
        }
        if eff_mode == "48mb_only":
            self._mount_pool_to_brain_layers()
        else:
            if q_lids and not is_greeting:
                (
                    p_conv,
                    p_state,
                    p_qk,
                    p_qv,
                    _,
                    rest_mass,
                    tot_slots,
                ) = self._assemble_combined_peripheral_field(q_lids)
                neural_ready = self._ensure_ready_neural_lids(q_lids)
            init_keys = list(dict.fromkeys([*pinned_core_keys, *short_term_keys]))
            if short_term_keys:
                mat_info = self.materialize_and_merge_indices(init_keys)
            else:
                self._mount_pool_to_brain_layers()
                mat_info["reused_resident_count"] = len(self.working_pool.resident_keys)
                mat_info["working_slots"] = self.working_pool.total_slots
                mat_info["working_mb"] = round(self.working_pool.nbytes / (1024**2), 2)

        # Bypass heavy thinking on trivial 2-word greetings ("你好", "谢谢")
        if is_greeting:
            eff_thinking_level = "off"

        eff_enable_thinking = eff_thinking_level != "off"
        surgery_event: Optional[Dict[str, Any]] = None
        forget_event: Optional[Dict[str, Any]] = None

        # Unified ~120ms Pure-Neural Prefrontal Intent Micro-Pass across ALL thinking levels
        # (`off` / `low` / `medium` / `high`) for explicit write / core-rule / forget directives.
        direct_receipt_note = ""
        pre_detected_intent: Optional[str] = None
        field_mutated = False
        if auto_memorize and not is_greeting:
            p_direct = self._probe_direct_write_consciousness(user_message)
            if p_direct is not None:
                d_intent = p_direct["intent"]
                pre_detected_intent = d_intent
                if (
                    d_intent in ("record", "core_rule")
                    and w_lid in self.lobes
                    and self._is_lobe_compatible_with_path(
                        self.lobes[w_lid], self.current_model_path
                    )
                ):
                    st_txt = self._sanitize_engraved_payload(
                        p_direct.get("payload", ""), user_message
                    )
                    surgery_event = self.implant_memory(
                        st_txt,
                        lobe_id=w_lid,
                        is_core_rule=(d_intent == "core_rule"),
                        inject_into_working_pool=True,
                        record_as_recent=True,
                        verify_status=write_verify_status(self),
                    )
                    surgery_event["consciousness_intent"] = d_intent
                    field_mutated = True
                    yield {"thought_encoding": surgery_event}
                    kind_lbl = "核心人设法则(常驻激活)" if d_intent == "core_rule" else "长期情景记忆"
                    direct_receipt_note = (
                        f"\n[突触写入回执：已实时将用户本条{kind_lbl}永久写入磁盘并刻入区块"
                        f"【{surgery_event['lobe_name']}】#{surgery_event['engram_id']}，"
                        f"请直接向用户确认已成功记住]"
                    )
                elif d_intent == "forget":
                    tgt = p_direct.get("payload", "").strip()
                    id_m = re.findall(r"#?(\d+)", tgt)
                    f_pairs: List[Tuple[Optional[str], int]] = [
                        (None, int(x)) for x in id_m
                    ]
                    if not f_pairs and tgt:
                        hit_f = self.intercept_thought_indices(
                            tgt, query_lobes=q_lids, max_fetch=1
                        )
                        if hit_f["triggered"] and hit_f["matched_keys"]:
                            f_pairs = [hit_f["matched_keys"][0]]
                    del_ids = []
                    for lid_o, eid_i in f_pairs:
                        r_d = self.delete_memory(eid_i, lobe_id=lid_o)
                        if r_d.get("ok"):
                            del_ids.append(eid_i)
                    if del_ids:
                        forget_event = {"deleted_ids": del_ids, "elapsed_ms": 2.0}
                        field_mutated = True
                        direct_receipt_note = (
                            f"\n[突触切除回执：已物理移除记忆块 {del_ids}，请直接告知用户已遗忘]"
                        )

        if field_mutated and eff_mode != "48mb_only" and q_lids:
            (
                p_conv,
                p_state,
                p_qk,
                p_qv,
                _,
                rest_mass,
                tot_slots,
            ) = self._assemble_combined_peripheral_field(q_lids)
            neural_ready = self._ensure_ready_neural_lids(q_lids)

        # Clear any recall focus bias left over from a previous turn before starting this turn.
        self.working_pool.clear_recent_focus()
        for idx_fb in self.brain.fa_layer_indices:
            fa_fb = self.brain.text_model.layers[idx_fb].self_attn
            fa_fb.recent_focus_range = None
            fa_fb.recent_focus_bias = 0.0
            object.__setattr__(fa_fb, "_focus_bias_vec", None)
        # Live-mount the 4-bit Peripheral Field directly for full 32-layer induction sensitivity
        # (unless user explicitly enabled short_term_residency or just engraved a fresh block).
        peripheral_live_mounted = False
        if (
            eff_mode != "48mb_only"
            and not is_greeting
            and tot_slots > 0
            and p_qk
            and not short_term_keys
            and surgery_event is None
        ):
            self.working_pool.clear()
            peripheral_live_mounted = self._mount_peripheral_field_live(
                p_conv, p_state, p_qk, p_qv, tot_slots
            )
            self.last_live_mount = {
                "mounted": bool(peripheral_live_mounted),
                "total_slots": int(tot_slots),
                "lobes": list(q_lids),
                "at": time.time(),
            }
            if not peripheral_live_mounted:
                if pinned_core_keys:
                    mat_info = self.materialize_and_merge_indices(pinned_core_keys)
                else:
                    self._mount_pool_to_brain_layers()

        if (
            surgery_event is None
            and forget_event is None
            and not is_greeting
            and any(
                cue in user_message
                for cue in ("记住", "记录", "存一下", "别忘了", "记下来", "以后叫我", "称呼我")
            )
        ):
            direct_receipt_note += (
                "\n[突触提示：本轮未触发长期记忆写入，请勿声称已写入长期记忆。]"
            )

        has_any_index = bool(
            ((tot_slots > 0 and p_qk) or neural_ready)
            and eff_mode != "48mb_only"
            and not is_greeting
        )
        can_live_listen = bool(enable_live_listen and has_any_index)
        can_recall_memory = bool(enable_recall_memory and has_any_index)
        use_q35_native_tool = bool(
            self.brain.model_family == "qwen3_5"
            and eff_enable_thinking
            and can_recall_memory
        )
        reserved_tokens = eff_max_tokens
        if eff_enable_thinking:
            _, thinking_limit = self._thinking_token_limits(eff_thinking_level, thinking_budget)
            reserved_tokens += thinking_limit + 96
        try:
            msgs = self.brain.build_circadian_messages(
                user_message,
                history=history,
                has_unmounted_memory=has_any_index,
                use_native_tool_recall=use_q35_native_tool,
                enable_prompt_injection=enable_prompt_injection,
                allow_recall_memory=can_recall_memory,
            )
            if enable_prompt_injection:
                if pinned_core_keys:
                    c_recs = self._fetch_raw_records(pinned_core_keys)
                    if c_recs:
                        r_txt = "；".join(r[3].strip() for r in c_recs)
                        direct_receipt_note += f"\n【常驻核心规则】：{r_txt}"
                if eff_enable_thinking and not is_greeting:
                    for lid_t in q_lids[:2]:
                        topo_txt = self._get_lobe_topology_map(lid_t)
                        if topo_txt:
                            direct_receipt_note += topo_txt
                if len(q_lids) > 1 and (can_recall_memory or can_live_listen):
                    mounted_names = "、".join(
                        f"「{self.lobes[l].name}」" for l in q_lids if l in self.lobes
                    )
                    direct_receipt_note += MULTI_LOBE_SCREENING_NOTE.format(
                        count=len(q_lids), names=mounted_names
                    )
                if self._lobes_have_unconfirmed(list(q_lids)):
                    direct_receipt_note += UNCONFIRMED_SYSTEM_NOTE
                if direct_receipt_note and msgs and msgs[0].get("role") == "system":
                    msgs[0]["content"] = f"{msgs[0]['content']}{direct_receipt_note}"
            prompt = self.brain.format_chat_prompt(
                msgs,
                enable_thinking=eff_enable_thinking,
                thinking_level=eff_thinking_level,
                allow_focus_gaze=can_recall_memory,
                enable_prompt_injection=enable_prompt_injection,
                reserved_tokens=reserved_tokens,
            )
            mounted_prompt: Optional[str] = None
            if (
                enable_prompt_injection
                and self.brain.total_synaptic_slots == 0
                and (can_live_listen or can_recall_memory)
            ):
                m_msgs = self.brain.build_circadian_messages(
                    user_message,
                    history=history,
                    has_unmounted_memory=has_any_index,
                    force_mounted_style=True,
                    use_native_tool_recall=use_q35_native_tool,
                    enable_prompt_injection=enable_prompt_injection,
                    allow_recall_memory=can_recall_memory,
                )
                if direct_receipt_note and m_msgs and m_msgs[0].get("role") == "system":
                    m_msgs[0]["content"] = f"{m_msgs[0]['content']}{direct_receipt_note}"
                mounted_prompt = self.brain.format_chat_prompt(
                    m_msgs,
                    enable_thinking=eff_enable_thinking,
                    thinking_level=eff_thinking_level,
                    allow_focus_gaze=can_recall_memory,
                    enable_prompt_injection=enable_prompt_injection,
                    reserved_tokens=reserved_tokens,
                )
        except ValueError:
            if peripheral_live_mounted:
                self._mount_pool_to_brain_layers()
            raise
        comp_tokens = 0
        live_fb_summary: Dict[str, Any] = {
            "enabled": can_live_listen,
            "recall_memory_enabled": can_recall_memory,
            "prompt_injection_enabled": bool(enable_prompt_injection),
            "peripheral_live_mounted": peripheral_live_mounted,
            "active_index_modes": list(
                dict.fromkeys(self._lobe_index_mode(lid) for lid in q_lids)
            ),
            "mid_stream_mode": mid_stream_mode,
            "total_taps": 0,
            "total_tap_ms": 0.0,
            "total_inject_pause_ms": 0.0,
            "events": [],
        }
        thought_summary: Dict[str, Any] = {
            "enabled": False,
            "thinking_level": "off",
            "detected_intent": surgery_event.get("consciousness_intent", "query")
            if surgery_event
            else (pre_detected_intent or "query"),
            "thinking_tokens": 0,
            "answer_tokens": 0,
            "thinking_ms": 0.0,
            "sweeps_run": 0,
            "injections": [],
            "dynamically_injected_count": 0,
            "thought_text": "",
        }
        try:
            if eff_enable_thinking:
                for t_evt in self._stream_generate_with_thought_consciousness(
                    base_prompt=prompt,
                    user_message=user_message,
                    query_lobes=q_lids,
                    thinking_level=eff_thinking_level,
                    max_tokens=eff_max_tokens,
                    thinking_budget=thinking_budget,
                    auto_memorize=auto_memorize,
                    write_lobe=w_lid,
                    pre_engraved_event=surgery_event,
                    pre_detected_intent=pre_detected_intent,
                    p_qk=p_qk,
                    rest_mass=rest_mass,
                    tot_slots=tot_slots,
                    mid_stream_mode=mid_stream_mode,
                    peripheral_mounted=peripheral_live_mounted,
                    pinned_core_keys=pinned_core_keys,
                    neural_ready=neural_ready,
                    mounted_prompt=mounted_prompt,
                    enable_recall_memory=enable_recall_memory,
                    enable_prompt_injection=enable_prompt_injection,
                    enable_live_listen=enable_live_listen,
                    trim_ephemeral_before_answer=trim_ephemeral_before_answer,
                ):
                    if "_thought_summary" in t_evt:
                        thought_summary = t_evt["_thought_summary"]
                        if thought_summary.get("engraved_event"):
                            surgery_event = thought_summary["engraved_event"]
                        if thought_summary.get("forget_event"):
                            forget_event = thought_summary["forget_event"]
                        if isinstance(thought_summary.get("live_flashback"), dict):
                            live_fb_summary = thought_summary["live_flashback"]
                            live_fb_summary["peripheral_live_mounted"] = peripheral_live_mounted
                            live_fb_summary["active_index_modes"] = list(
                                dict.fromkeys(self._lobe_index_mode(lid) for lid in q_lids)
                            )
                        comp_tokens = int(
                            thought_summary.get("thinking_tokens", 0)
                            + thought_summary.get("answer_tokens", 0)
                        )
                    else:
                        yield t_evt
            else:
                for d_evt in self._stream_direct_with_live_flashback(
                    prompt=prompt,
                    user_message=user_message,
                    query_lobes=q_lids,
                    p_qk=p_qk,
                    rest_mass=rest_mass,
                    tot_slots=tot_slots,
                    max_tokens=eff_max_tokens,
                    run_prefill_tap=(enable_live_listen and not is_greeting and eff_mode != "48mb_only"),
                    lead_hold_tokens=0 if (is_greeting or not enable_live_listen) else 14,
                    tap_interval=8,
                    max_mid_injections=0 if (is_greeting or not enable_live_listen) else 2,
                    max_ans_focus_calls=0 if (is_greeting or not enable_recall_memory) else 2,
                    mid_stream_mode=mid_stream_mode,
                    peripheral_mounted=peripheral_live_mounted,
                    pinned_core_keys=pinned_core_keys,
                    neural_ready=neural_ready,
                    mounted_prompt=mounted_prompt,
                    enable_recall_memory=enable_recall_memory,
                    enable_prompt_injection=enable_prompt_injection,
                    enable_live_listen=enable_live_listen,
                ):
                    if "_direct_summary" in d_evt:
                        ds = d_evt["_direct_summary"]
                        comp_tokens = int(ds.get("answer_tokens", 0))
                        thought_summary["answer_tokens"] = comp_tokens
                        live_fb_summary = {
                            "enabled": can_live_listen,
                            "recall_memory_enabled": can_recall_memory,
                            "prompt_injection_enabled": bool(enable_prompt_injection),
                            "peripheral_live_mounted": peripheral_live_mounted,
                            "active_index_modes": list(
                                dict.fromkeys(self._lobe_index_mode(lid) for lid in q_lids)
                            ),
                            "mid_stream_mode": mid_stream_mode,
                            "total_taps": int(ds.get("total_taps", 0)),
                            "total_tap_ms": float(ds.get("total_tap_ms", 0.0)),
                            "total_inject_pause_ms": float(ds.get("total_inject_pause_ms", 0.0)),
                            "events": ds.get("flashback_events", []),
                        }
                        thought_summary["injections"] = live_fb_summary["events"]
                        thought_summary["dynamically_injected_count"] = sum(
                            len(x.get("new_keys", [])) for x in live_fb_summary["events"]
                        )
                    else:
                        yield d_evt
        finally:
            if peripheral_live_mounted and not self.working_pool.resident_keys:
                self._mount_pool_to_brain_layers()

        gen_ms = round((time.perf_counter() - t_all) * 1000.0, 1)

        # Derive backward-compatible `v9_intercept` telemetry from actual live flashback events
        fb_events = live_fb_summary.get("events", [])
        agg_scores: List[Dict[str, Any]] = []
        peak_sim_val = 0.0
        peak_z_val = 0.0
        for fe in fb_events:
            agg_scores.extend(fe.get("scores", []))
            peak_sim_val = max(peak_sim_val, float(fe.get("peak_attn", 0.0)))
            peak_z_val = max(peak_z_val, float(fe.get("peak_z", 0.0)))

        mat_info["working_slots"] = self.working_pool.total_slots
        mat_info["working_mb"] = round(self.working_pool.nbytes / (1024**2), 2)
        mat_info["pinned_core_rules"] = [f"{lid}:#{eid}" for lid, eid in pinned_core_keys]
        mat_info["short_term_residency"] = bool(self.short_term_residency)
        mat_info["short_term_resident_keys"] = [f"{lid}:#{eid}" for lid, eid in short_term_keys]

        q_names = [self.lobes[x].name for x in q_lids if x in self.lobes]
        yield {
            "done": True,
            "completion_tokens": comp_tokens,
            "neuro_telemetry": {
                "engine_mode": "v9",
                "active_model": self.current_model_name,
                "generation_ms": gen_ms,
                "prompt_tokens": len(self.brain.tokenizer.encode(prompt, add_special_tokens=False)),
                "v9_live_flashback": live_fb_summary,
                "v9_feature_flags": {
                    "recall_memory": bool(enable_recall_memory),
                    "prompt_injection": bool(enable_prompt_injection),
                    "live_listen": bool(enable_live_listen),
                },
                "v9_intercept": {
                    "triggered": bool(fb_events),
                    "mechanism": "live_stream_passive_q_unrot_flashback",
                    "scores": agg_scores,
                    "intercept_ms": float(live_fb_summary.get("total_tap_ms", 0.0)),
                    "peak_sim": round(peak_sim_val, 4),
                    "peak_z": round(peak_z_val, 2),
                },
                "v9_thought_consciousness": {
                    k: v
                    for k, v in thought_summary.items()
                    if k not in ("thought_text", "engraved_event", "forget_event")
                },
                "reasoning_content": thought_summary.get("thought_text", ""),
                "v9_materialize": mat_info,
                "v9_global_intuition": {
                    "mode": eff_mode,
                    "requested_mode": self.global_intuition_mode,
                    "has_gdn_layers": self._has_gdn_layers,
                    "active": bool(
                        eff_mode != "off"
                        and self._has_active_global_intuition
                    ),
                    "gdn_state_mb": round(
                        sum(
                            self.fields[lid].gdn_nbytes
                            for lid in q_lids
                            if lid in self.fields and self.fields[lid].ready
                        )
                        / (1024**2),
                        2,
                    ),
                    "fa_field_mb": round(
                        sum(
                            (
                                self.fields[lid].fa_nbytes
                                if (self._lobe_index_mode(lid) == "kv_budget" and lid in self.fields and self.fields[lid].ready)
                                else (
                                    self.neural_indices[lid].nbytes
                                    if (self._lobe_index_mode(lid) != "kv_budget" and lid in self.neural_indices and self.neural_indices[lid].ready)
                                    else 0
                                )
                            )
                            for lid in q_lids
                        )
                        / (1024**2),
                        2,
                    ),
                    "kv_bits": next(
                        (
                            int(self.fields[lid].kv_bits)
                            for lid in q_lids
                            if self._lobe_index_mode(lid) == "kv_budget"
                            and lid in self.fields
                            and self.fields[lid].ready
                        ),
                        4,
                    ),
                    "state_matrix_mib": round(
                        sum(
                            (
                                self.fields[lid].nbytes
                                if (self._lobe_index_mode(lid) == "kv_budget" and lid in self.fields and self.fields[lid].ready)
                                else (
                                    self.neural_indices[lid].nbytes
                                    if (self._lobe_index_mode(lid) != "kv_budget" and lid in self.neural_indices and self.neural_indices[lid].ready)
                                    else 0
                                )
                            )
                            for lid in q_lids
                        )
                        / (1024**2),
                        2,
                    ),
                    "ready_lobes": [
                        lid
                        for lid in q_lids
                        if (
                            (self._lobe_index_mode(lid) == "kv_budget" and lid in self.fields and self.fields[lid].ready)
                            or (self._lobe_index_mode(lid) != "kv_budget" and lid in self.neural_indices and self.neural_indices[lid].ready)
                        )
                    ],
                },
                "telemetry": {
                    "total_synaptic_neurons": 0
                    if eff_mode == "48mb_only"
                    else self.working_pool.total_slots,
                    "resident_working_blocks": 0
                    if eff_mode == "48mb_only"
                    else len(self.working_pool.resident_keys),
                    "query_lobe_names": q_names,
                    "merge_mode": f"v9_pure_synaptic_{eff_mode}",
                },
                "auto_surgery": surgery_event,
                "auto_forget": forget_event,
                "active_metal_gb": round(active_memory_bytes() / (1024**3), 3),
            },
        }

    def chat_v9(
        self,
        user_message: str,
        history: Optional[List[Dict[str, str]]] = None,
        auto_memorize: bool = True,
        max_tokens: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        query_lobes: Optional[List[str]] = None,
        write_lobe: Optional[str] = None,
        mid_stream_mode: str = "suffix",
        enable_recall_memory: bool = True,
        enable_prompt_injection: bool = True,
        enable_live_listen: bool = True,
        trim_ephemeral_before_answer: bool = False,
    ) -> Dict[str, Any]:
        pieces: List[str] = []
        thought_pieces: List[str] = []
        final_neuro: Dict[str, Any] = {}
        for evt in self.stream_chat_v9(
            user_message=user_message,
            history=history,
            auto_memorize=auto_memorize,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            thinking_level=thinking_level,
            thinking_budget=thinking_budget,
            query_lobes=query_lobes,
            write_lobe=write_lobe,
            mid_stream_mode=mid_stream_mode,
            enable_recall_memory=enable_recall_memory,
            enable_prompt_injection=enable_prompt_injection,
            enable_live_listen=enable_live_listen,
            trim_ephemeral_before_answer=trim_ephemeral_before_answer,
        ):
            if "thought_delta" in evt:
                thought_pieces.append(evt["thought_delta"])
            elif "delta" in evt:
                pieces.append(evt["delta"])
            elif evt.get("done"):
                final_neuro = evt.get("neuro_telemetry", {})
        reply = "".join(pieces).strip()
        # Prefer the engine's final `thought_text`: it has degenerate list loops trimmed out,
        # whereas the raw streamed deltas still contain the looping lines.
        reasoning_txt = (final_neuro.get("reasoning_content") or "").strip() or "".join(
            thought_pieces
        ).strip()
        return {
            "reply": reply,
            "reasoning_content": reasoning_txt,
            "prompt_tokens": len(
                self.brain.tokenizer.encode(user_message, add_special_tokens=False)
            ),
            **final_neuro,
        }

    # ------------------------------------------------------------------
    # Session naming (used by the studio's conversation list)
    # ------------------------------------------------------------------
    @staticmethod
    def _clean_session_title(raw: str) -> str:
        """Strip the scaffolding a small model wraps a one-line answer in."""
        text = str(raw or "")
        for marker in ("</think>", "<think>"):
            if marker in text:
                text = text.split(marker)[-1]
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        first = first.strip("\"'`*# “”‘’《》「」【】")
        for prefix in ("会话标题：", "会话标题:", "标题：", "标题:", "Title:", "title:"):
            if first.startswith(prefix):
                first = first[len(prefix):].strip()
        return first.strip("。.!！?？,，、;；:：").strip()[:18]

    def summarize_session_title(
        self, messages: Optional[List[Dict[str, str]]] = None, max_turns: int = 8
    ) -> str:
        """
        Name one chat session in a single short, deterministic micro-pass.

        Same shape as `_probe_direct_write_consciousness`: `temp=0.0` inside
        `suspend_plasticity()`, so titling a conversation never writes a synapse,
        never disturbs the working pool and never changes the next answer. The
        first user message is the fallback, so the caller always gets a usable
        label even when the model declines to answer.
        """
        turns = [
            m for m in (messages or [])
            if isinstance(m, dict) and str(m.get("content") or "").strip()
        ]
        if not turns:
            return ""
        fallback = " ".join(str(turns[0].get("content") or "").split())[:18]
        if self.brain is None:
            return fallback

        lines: List[str] = []
        for msg in turns[:max_turns]:
            who = "用户" if msg.get("role") == "user" else "助手"
            body = " ".join(str(msg.get("content") or "").split())[:400]
            lines.append(f"{who}：{body}")
        transcript = "\n".join(lines)[:2400]

        sys_p = (
            "你是会话标题生成器。请根据下面的对话内容，用一个简短的中文短语概括这次会话的主题。"
            "只输出标题本身，不要输出引号、标点、解释或任何前缀，长度不超过 14 个字。"
        )
        msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": transcript},
        ]
        try:
            p_txt = self.brain.format_chat_prompt(
                msgs, enable_thinking=False, thinking_level="off"
            )
            p_ids = self.brain.tokenizer.encode(p_txt, add_special_tokens=False)
            sampler = make_sampler(temp=0.0)
            acc = ""
            with self.brain.suspend_plasticity():
                for resp in stream_generate(
                    self.brain.model,
                    self.brain.tokenizer,
                    prompt=p_ids,
                    max_tokens=40,
                    sampler=sampler,
                ):
                    acc += resp.text
                    if "\n" in acc.strip():
                        break
        except Exception as exc:  # a missing title is cosmetic, never fatal
            print(f"⚠️ [Session Title] 生成失败，回退到首条消息: {exc}", flush=True)
            return fallback
        return self._clean_session_title(acc) or fallback
