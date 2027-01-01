"""
Constant-Size Per-Route Neural Perception Capsules (`RoutingSynapseCapsule`)
for NeuroQwen v9 Global Memory Routing.

Architecture (Zero external vector DB, Zero Embeddings, Pure-Neural):
  Every global memory category (`lobe_type == "global"`) maintains a strictly
  fixed-size neural capsule (`router_capsule.safetensors`) whose RAM and disk
  footprint NEVER grows with the category's KV cache or token count:

    - Layer A (Required, All Model Architectures — Qwen3.5 / Gemma 4 / Qwen3 / Llama):
        * A1 (`hidden_protos`): <= 128 diversity-preserving (FPS) deep hidden-state
          prototypes (`L24/L28` etc.) with `proto_eids` & resting `DIFF_COS` baseline
          (~0.56 MiB on disk 4-bit / ~1.06 MiB in RAM 8-bit).
        * A2 (`key_q2`): <= 512 water-filled novelty-selected 2-bit position-free
          semantic Keys (`k_unrot`) across the semantic gaze layers with `key_eids`
          (~0.63 MiB). Supports zero-RoPE cross-route Softmax competition!
    - Layer B (Optional Enhancement on GDN Hybrid Models — Qwen3.5 / Qwen3.8):
        * Configurable via `router_capsule_gdn_mode`:
            - `"off"`  : A-only (~1.2 MiB / route)
            - `"top4"` : A + upper 4 GDN layers 8-bit fast-weight state (~2.2 MiB extra)
            - `"all"`  : A + all GDN layers 8-bit fast-weight state (~13.9 MiB extra on 24-GDN 9B)
        * Scored via zero-dequantization 8-bit `mx.quantized_matmul` associative
          readout energy (`||S_r @ q|| - ||S_r @ q_rest||`).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from .index_storage import load_index, save_index
from .layers import PersistentGatedDeltaNet
from .payloads import atomic_write_json

ROUTER_CAPSULE_GDN_MODES: Tuple[str, ...] = ("off", "top4", "all")
ROUTER_CAPSULE_GDN_MODE_DEFAULT: str = "top4"
ROUTER_CAPSULE_MAGIC_VER: int = 302
ROUTER_CAPSULE_FILENAME: str = "router_capsule.safetensors"
ROUTER_CAPSULE_META_FILENAME: str = "router_capsule_meta.json"

CAPSULE_MAX_HIDDEN_PROTOS: int = 128
CAPSULE_MAX_KEY_SLOTS: int = 512
CAPSULE_MAX_SEED_KEY_SLOTS: int = 16
CAPSULE_GDN_TOP_K_LAYERS: int = 4
CAPSULE_SEED_EID: int = -1

CAPSULE_H_DISK_BITS: int = 4
CAPSULE_H_DISK_GROUP: int = 64
CAPSULE_H_RUN_BITS: int = 8
CAPSULE_H_RUN_GROUP: int = 64
CAPSULE_K_BITS: int = 2
CAPSULE_K_GROUP: int = 64


def normalize_router_capsule_gdn_mode(value: Any) -> str:
    """Coerce any stored/posted capsule GDN mode to 'off' | 'top4' | 'all'."""
    s = str(value or "").strip().lower()
    if s in ROUTER_CAPSULE_GDN_MODES:
        return s
    return ROUTER_CAPSULE_GDN_MODE_DEFAULT


def select_capsule_gdn_layers(
    all_gdn_layers: Sequence[int], gdn_mode: str
) -> List[int]:
    """Select which GDN layers belong in a route capsule for the configured mode."""
    mode = normalize_router_capsule_gdn_mode(gdn_mode)
    if mode == "off" or not all_gdn_layers:
        return []
    ordered = sorted(int(x) for x in all_gdn_layers)
    if mode == "all" or len(ordered) <= CAPSULE_GDN_TOP_K_LAYERS:
        return ordered
    return ordered[-CAPSULE_GDN_TOP_K_LAYERS:]


def _array_or_tuple_nbytes(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, (tuple, list)):
        return sum(int(getattr(x, "nbytes", 0)) for x in val)
    return int(getattr(val, "nbytes", 0))


def _matmul_unit_8bit(q_f16: mx.array, mat: Any) -> mx.array:
    if isinstance(mat, (tuple, list)):
        return mx.quantized_matmul(
            q_f16,
            *mat,
            transpose=True,
            group_size=CAPSULE_H_RUN_GROUP,
            bits=CAPSULE_H_RUN_BITS,
        ).astype(mx.float32)
    return (q_f16 @ mx.transpose(mat)).astype(mx.float32)


def pack_hidden_4bit(arr: mx.array) -> Any:
    """Pack `(N, D)` hidden prototypes into 4-bit `(w, s, b)` for compact disk storage."""
    f16 = mx.contiguous(arr.astype(mx.float16))
    if f16.ndim != 2:
        f16 = mx.contiguous(f16.reshape(-1, int(f16.shape[-1])))
    if int(f16.shape[-1]) % CAPSULE_H_DISK_GROUP == 0:
        return tuple(
            mx.contiguous(x)
            for x in mx.quantize(
                f16, group_size=CAPSULE_H_DISK_GROUP, bits=CAPSULE_H_DISK_BITS
            )
        )
    return f16


def unpack_hidden_f32(val: Any) -> mx.array:
    """Restore `(N, D)` float32 hidden prototypes from 4-bit tuple or dense array."""
    if isinstance(val, (tuple, list)):
        out = mx.dequantize(
            *val, group_size=CAPSULE_H_DISK_GROUP, bits=CAPSULE_H_DISK_BITS
        ).astype(mx.float32)
    else:
        out = val.astype(mx.float32)
    if out.ndim != 2:
        out = out.reshape(-1, int(out.shape[-1]))
    return mx.contiguous(out)


def pack_keys_2bit(arr: mx.array) -> Any:
    """Pack `(1, n_kv, M, D_head)` unrotated keys into 2-bit `(kw, ks, kb)`."""
    bf = mx.contiguous(arr.astype(mx.bfloat16))
    if int(bf.shape[-1]) % CAPSULE_K_GROUP == 0:
        return tuple(
            mx.contiguous(x)
            for x in mx.quantize(bf, group_size=CAPSULE_K_GROUP, bits=CAPSULE_K_BITS)
        )
    return bf


def unpack_keys_f32(val: Any) -> mx.array:
    """Restore `(1, n_kv, M, D_head)` float32 keys from 2-bit tuple or dense array."""
    if isinstance(val, (tuple, list)):
        return mx.contiguous(
            mx.dequantize(
                *val, group_size=CAPSULE_K_GROUP, bits=CAPSULE_K_BITS
            ).astype(mx.float32)
        )
    return mx.contiguous(val.astype(mx.float32))


def slice_key_tensor(val: Any, keep_idx: np.ndarray) -> Any:
    """Slice axis-2 slots from either a 2-bit QuantTuple or dense `(1, n_kv, M, D)` array."""
    idx_mx = mx.array(keep_idx.astype(np.int32))
    if isinstance(val, (tuple, list)):
        return tuple(mx.contiguous(mx.take(x, idx_mx, axis=2)) for x in val)
    return mx.contiguous(mx.take(val, idx_mx, axis=2))


def concat_key_tensors(parts: Sequence[Any]) -> Any:
    """Concatenate axis-2 slots across compatible 2-bit tuples or dense arrays."""
    if not parts:
        raise ValueError("concat_key_tensors requires at least one tensor")
    if len(parts) == 1:
        return parts[0]
    if all(isinstance(p, (tuple, list)) for p in parts):
        return tuple(
            mx.contiguous(mx.concatenate([p[j] for p in parts], axis=2))
            for j in range(3)
        )
    dense = [unpack_keys_f32(p).astype(mx.bfloat16) for p in parts]
    return pack_keys_2bit(mx.contiguous(mx.concatenate(dense, axis=2)))


def compact_hidden_prototypes(
    proto_eids: np.ndarray,
    h_by_layer: Dict[int, Any],
    max_protos: int = CAPSULE_MAX_HIDDEN_PROTOS,
) -> Tuple[np.ndarray, Dict[int, Any]]:
    """
    Strictly bound hidden prototypes to `<= max_protos` using Max-Min Cosine
    Farthest-Point Sampling (FPS) so rare/early topics are never drowned out by
    dominant or recent memories. Preserves at most 1 metadata seed (`eid == -1`).
    """
    n_tot = int(proto_eids.size)
    if n_tot == 0 or not h_by_layer:
        return proto_eids.astype(np.int32, copy=False), dict(h_by_layer)
    # Enforce strict 2D `(N, D)` invariant on dense hidden prototype tensors.
    norm_h: Dict[int, Any] = {}
    for l_idx, arr in h_by_layer.items():
        if isinstance(arr, (tuple, list)):
            norm_h[l_idx] = arr
        elif arr.ndim != 2:
            norm_h[l_idx] = mx.contiguous(arr.reshape(-1, int(arr.shape[-1])))
        else:
            norm_h[l_idx] = arr
    h_by_layer = norm_h
    if n_tot <= max_protos:
        return proto_eids.astype(np.int32, copy=False), dict(h_by_layer)

    seed_pos = np.nonzero(proto_eids < 0)[0]
    real_pos = np.nonzero(proto_eids >= 0)[0]
    keep_seed = seed_pos[:1].tolist() if seed_pos.size > 0 else []
    rem = max(1, int(max_protos) - len(keep_seed))

    if real_pos.size <= rem:
        chosen = np.sort(
            np.concatenate([np.array(keep_seed, dtype=np.int32), real_pos.astype(np.int32)])
        )
    else:
        # Pre-stride if massive (> 2048) to guarantee <5ms compaction while covering full timeline + tail.
        if real_pos.size > 2048:
            tail_n = min(256, real_pos.size // 4)
            head_pool = real_pos[:-tail_n] if tail_n > 0 else real_pos
            head_pick = np.linspace(0, head_pool.size - 1, 2048 - tail_n, dtype=np.int32)
            cand_pos = np.unique(
                np.concatenate([head_pool[head_pick], real_pos[-tail_n:]])
            ).astype(np.int32)
        else:
            cand_pos = real_pos.astype(np.int32)

        ref_layer = max(h_by_layer.keys())
        ref_arr = unpack_hidden_f32(h_by_layer[ref_layer])
        cand_mx = mx.take(ref_arr, mx.array(cand_pos), axis=0)
        mx.eval(cand_mx)
        vecs = np.array(cand_mx, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-6
        unit = vecs / norms  # (M_cand, D)

        # Start FPS from the candidate farthest from the corpus centroid.
        centroid = unit.mean(axis=0)
        c_norm = float(np.linalg.norm(centroid)) + 1e-6
        centroid = centroid / c_norm
        first_local = int(np.argmin(unit @ centroid))
        selected_local: List[int] = [first_local]
        max_sim = unit @ unit[first_local]
        max_sim[first_local] = 2.0

        for _ in range(1, min(rem, int(cand_pos.size))):
            nxt = int(np.argmin(max_sim))
            selected_local.append(nxt)
            sim_nxt = unit @ unit[nxt]
            np.maximum(max_sim, sim_nxt, out=max_sim)
            max_sim[nxt] = 2.0

        chosen_real = cand_pos[np.array(selected_local, dtype=np.int32)]
        if keep_seed:
            chosen = np.sort(np.concatenate([np.array(keep_seed, dtype=np.int32), chosen_real]))
        else:
            chosen = np.sort(chosen_real)

    idx_mx = mx.array(chosen.astype(np.int32))
    out_h: Dict[int, Any] = {}
    for l_idx, arr in h_by_layer.items():
        if isinstance(arr, (tuple, list)):
            out_h[l_idx] = tuple(mx.contiguous(mx.take(x, idx_mx, axis=0)) for x in arr)
        else:
            out_h[l_idx] = mx.contiguous(mx.take(arr, idx_mx, axis=0))
    return proto_eids[chosen].astype(np.int32), out_h


def compact_key_slots(
    key_eids: np.ndarray,
    k_by_layer: Dict[int, Any],
    max_slots: int = CAPSULE_MAX_KEY_SLOTS,
    max_seed_slots: int = CAPSULE_MAX_SEED_KEY_SLOTS,
) -> Tuple[np.ndarray, Dict[int, Any]]:
    """
    Strictly bound 2-bit unrotated Key slots to `<= max_slots` via water-filling
    per-episode quotas + per-slot Key novelty (L2 distance from mean key).
    Operates directly on 2-bit QuantTuples when possible with zero RoPE shift!
    """
    n_tot = int(key_eids.size)
    if n_tot == 0 or not k_by_layer:
        return key_eids.astype(np.int32, copy=False), dict(k_by_layer)

    seed_pos = np.nonzero(key_eids < 0)[0].astype(np.int32)
    real_pos = np.nonzero(key_eids >= 0)[0].astype(np.int32)
    if n_tot <= max_slots and seed_pos.size <= max_seed_slots:
        return key_eids.astype(np.int32, copy=False), dict(k_by_layer)

    if seed_pos.size > max_seed_slots:
        sp_pick = np.linspace(0, seed_pos.size - 1, max_seed_slots, dtype=np.int32)
        keep_seed = seed_pos[sp_pick]
    else:
        keep_seed = seed_pos

    rem = max(1, int(max_slots) - int(keep_seed.size))
    if real_pos.size <= rem:
        chosen = np.sort(np.concatenate([keep_seed, real_pos]))
    else:
        # Compute Key novelty on the deepest key layer (float32 [M_real]).
        ref_layer = max(k_by_layer.keys())
        ref_k = unpack_keys_f32(k_by_layer[ref_layer])  # (1, n_kv, M, D)
        ref_real = mx.take(ref_k, mx.array(real_pos), axis=2)[0]  # (n_kv, M_real, D)
        mu_k = mx.mean(ref_real, axis=1, keepdims=True)
        diff_k = ref_real - mu_k
        nov_mx = mx.mean(mx.linalg.norm(diff_k, axis=-1), axis=0)  # (M_real,)
        mx.eval(nov_mx)
        novelty = np.array(nov_mx, dtype=np.float32)

        r_eids = key_eids[real_pos]
        uniq_eids, inv, counts = np.unique(r_eids, return_inverse=True, return_counts=True)
        n_eps = int(uniq_eids.size)
        chosen_real_parts: List[np.ndarray] = []

        if n_eps <= rem:
            # Water-filling quota: guarantee >= 1 slot per episode, distribute remainder proportionally.
            quotas = np.ones((n_eps,), dtype=np.int32)
            extra = rem - n_eps
            if extra > 0:
                spare = np.maximum(0, counts.astype(np.int32) - 1)
                tot_spare = int(spare.sum())
                if tot_spare > 0:
                    add = np.floor(spare.astype(np.float64) * extra / tot_spare).astype(np.int32)
                    add = np.minimum(add, spare)
                    quotas += add
                    leftover = rem - int(quotas.sum())
                    if leftover > 0:
                        rem_cap = np.nonzero(quotas < counts)[0]
                        if rem_cap.size > 0:
                            order_c = rem_cap[np.argsort(-counts[rem_cap])]
                            for ci in order_c[:leftover]:
                                quotas[ci] += 1
            order = np.argsort(inv, kind="mergesort")
            sorted_inv = inv[order]
            starts = np.searchsorted(sorted_inv, np.arange(n_eps), side="left")
            ends = np.searchsorted(sorted_inv, np.arange(n_eps), side="right")
            for ep_i in range(n_eps):
                seg = order[starts[ep_i] : ends[ep_i]]
                q_i = int(quotas[ep_i])
                if seg.size <= q_i:
                    chosen_real_parts.append(real_pos[seg])
                else:
                    top_loc = np.argpartition(-novelty[seg], q_i - 1)[:q_i]
                    chosen_real_parts.append(real_pos[seg[top_loc]])
        else:
            # More distinct episodes than slots: evenly cover full timeline + top-novelty peak per episode.
            ep_pick = np.linspace(0, n_eps - 1, rem, dtype=np.int32)
            pick_set = set(ep_pick.tolist())
            order = np.argsort(inv, kind="mergesort")
            sorted_inv = inv[order]
            starts = np.searchsorted(sorted_inv, np.arange(n_eps), side="left")
            ends = np.searchsorted(sorted_inv, np.arange(n_eps), side="right")
            for ep_i in sorted(pick_set):
                seg = order[starts[ep_i] : ends[ep_i]]
                if seg.size > 0:
                    best_loc = seg[int(np.argmax(novelty[seg]))]
                    chosen_real_parts.append(np.array([real_pos[best_loc]], dtype=np.int32))

        chosen_real = (
            np.concatenate(chosen_real_parts, axis=0)
            if chosen_real_parts
            else np.zeros((0,), dtype=np.int32)
        )
        chosen = np.sort(np.concatenate([keep_seed, chosen_real]))[:max_slots]

    out_k: Dict[int, Any] = {
        l_idx: slice_key_tensor(val, chosen) for l_idx, val in k_by_layer.items()
    }
    return key_eids[chosen].astype(np.int32), out_k


class RoutingSynapseCapsule:
    """
    Constant-size per-route neural memory representation kept resident with the Core Router:
      - A1: `<= 128` deep hidden prototypes (4-bit disk / 8-bit RAM)
      - A2: `<= 512` 2-bit position-free semantic Keys (`k_unrot`)
      - B : Optional 8-bit GDN fast-weight states (`off` | `top4` | `all`)
    """

    def __init__(self) -> None:
        self.ready: bool = False
        self.lobe_id: str = ""
        self.gdn_mode: str = ROUTER_CAPSULE_GDN_MODE_DEFAULT
        self.source_sig: str = ""
        self.num_engrams: int = 0
        self.compiled_max_eid: int = -1
        self.hidden_layers: List[int] = []
        self.key_layers: List[int] = []
        self.gdn_layers: List[int] = []
        self.updated_at: float = 0.0

        # Layer A1: constant-size hidden prototypes
        self.proto_eids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.proto_h_raw: Dict[int, Any] = {}  # 4-bit QuantTuple or float16 [N_p, D]
        self.proto_u: Dict[int, Any] = {}      # runtime 8-bit QuantTuple or float16 [N_p, D]
        self.rest_cos_proto: Dict[int, np.ndarray] = {}

        # Layer A2: constant-size 2-bit position-free keys
        self.key_eids: np.ndarray = np.zeros((0,), dtype=np.int32)
        self.key_q2: Dict[int, Any] = {}  # 2-bit QuantTuple or bf16 [1, n_kv, M_k, D_head]

        # Layer B: optional 8-bit GDN fast-weight states (0 / top4 / all)
        self.gdn_state_q: Dict[int, Any] = {}        # 8-bit QuantTuple or bf16 [1, Hv, Dv, Dk]
        self.gdn_conv: Dict[int, mx.array] = {}      # bf16 [1, K-1, conv_dim]
        self.gdn_rest_energy: Dict[int, np.ndarray] = {}  # float32 [Hv]

    def clear(self) -> None:
        self.ready = False
        self.source_sig = ""
        self.num_engrams = 0
        self.compiled_max_eid = -1
        self.hidden_layers = []
        self.key_layers = []
        self.gdn_layers = []
        self.updated_at = 0.0
        self.proto_eids = np.zeros((0,), dtype=np.int32)
        self.proto_h_raw.clear()
        self.proto_u.clear()
        self.rest_cos_proto.clear()
        self.key_eids = np.zeros((0,), dtype=np.int32)
        self.key_q2.clear()
        self.gdn_state_q.clear()
        self.gdn_conv.clear()
        self.gdn_rest_energy.clear()

    @property
    def proto_count(self) -> int:
        return int(self.proto_eids.size)

    @property
    def key_slots(self) -> int:
        return int(self.key_eids.size)

    @property
    def has_hidden(self) -> bool:
        return bool(self.ready and self.proto_eids.size > 0 and self.proto_h_raw)

    @property
    def has_keys(self) -> bool:
        return bool(self.ready and self.key_eids.size > 0 and self.key_q2)

    @property
    def has_gdn(self) -> bool:
        return bool(self.ready and self.gdn_state_q)

    @property
    def hidden_nbytes(self) -> int:
        if not self.ready:
            return 0
        tot = sum(_array_or_tuple_nbytes(v) for v in self.proto_h_raw.values())
        tot += sum(_array_or_tuple_nbytes(v) for v in self.proto_u.values())
        return tot

    @property
    def key_nbytes(self) -> int:
        if not self.ready:
            return 0
        return sum(_array_or_tuple_nbytes(v) for v in self.key_q2.values())

    @property
    def gdn_nbytes(self) -> int:
        if not self.ready:
            return 0
        tot = sum(_array_or_tuple_nbytes(v) for v in self.gdn_state_q.values())
        tot += sum(_array_or_tuple_nbytes(v) for v in self.gdn_conv.values())
        return tot

    @property
    def total_nbytes(self) -> int:
        if not self.ready:
            return 0
        return self.hidden_nbytes + self.key_nbytes + self.gdn_nbytes

    def rebuild_runtime_hidden_cache(
        self, rest_unit_by_layer: Optional[Dict[int, mx.array]] = None
    ) -> None:
        """Build 8-bit runtime unit prototype matrices + resting cosines (<1ms per route)."""
        self.proto_u.clear()
        self.rest_cos_proto.clear()
        if self.proto_eids.size == 0 or not self.proto_h_raw:
            return
        ev: List[mx.array] = []
        for l_idx in sorted(self.proto_h_raw.keys()):
            raw_f32 = unpack_hidden_f32(self.proto_h_raw[l_idx])
            unit = raw_f32 / (mx.linalg.norm(raw_f32, axis=-1, keepdims=True) + 1e-6)
            u_f16 = unit.astype(mx.float16)
            if int(u_f16.shape[-1]) % CAPSULE_H_RUN_GROUP == 0:
                qt = tuple(
                    mx.contiguous(x)
                    for x in mx.quantize(
                        u_f16,
                        group_size=CAPSULE_H_RUN_GROUP,
                        bits=CAPSULE_H_RUN_BITS,
                    )
                )
                self.proto_u[l_idx] = qt
                ev.extend(qt)
            else:
                arr = mx.contiguous(u_f16)
                self.proto_u[l_idx] = arr
                ev.append(arr)
        if ev:
            mx.eval(ev)
        if rest_unit_by_layer:
            self.apply_hidden_resting_baseline(rest_unit_by_layer)

    def apply_hidden_resting_baseline(
        self, rest_unit_by_layer: Optional[Dict[int, mx.array]]
    ) -> None:
        self.rest_cos_proto.clear()
        if not rest_unit_by_layer or not self.proto_u:
            return
        for l_idx, r_u in rest_unit_by_layer.items():
            pu = self.proto_u.get(l_idx)
            if pu is None:
                continue
            cos_p = _matmul_unit_8bit(r_u[None, :].astype(mx.float16), pu)[0]
            mx.eval(cos_p)
            self.rest_cos_proto[l_idx] = np.array(cos_p, dtype=np.float32).reshape(-1)

    def apply_gdn_resting_baseline(
        self, rest_q_gdn_by_layer: Optional[Dict[int, mx.array]]
    ) -> None:
        self.gdn_rest_energy.clear()
        if not rest_q_gdn_by_layer or not self.gdn_state_q:
            return
        ev: List[Tuple[int, mx.array]] = []
        for l_idx, sq in self.gdn_state_q.items():
            rq = rest_q_gdn_by_layer.get(l_idx)
            if rq is None:
                continue
            e_h = PersistentGatedDeltaNet.compute_state_readout_energy(rq, sq)
            ev.append((l_idx, e_h))
        if ev:
            mx.eval([x[1] for x in ev])
            for l_idx, e_h in ev:
                self.gdn_rest_energy[l_idx] = np.array(e_h, dtype=np.float32)

    def trim_gdn_layers(
        self, target_mode: str, all_gdn_layers: Sequence[int]
    ) -> bool:
        """
        Fast zero-forward downgrade (`all` -> `top4` / `off`, or `top4` -> `off`).
        Returns True if satisfied in place, False if caller must rebuild/extract GDN.
        """
        mode = normalize_router_capsule_gdn_mode(target_mode)
        desired = select_capsule_gdn_layers(all_gdn_layers, mode)
        if not desired:
            self.gdn_state_q.clear()
            self.gdn_conv.clear()
            self.gdn_rest_energy.clear()
            self.gdn_layers = []
            self.gdn_mode = mode
            return True
        if all(idx in self.gdn_state_q for idx in desired):
            keep = set(desired)
            self.gdn_state_q = {k: v for k, v in self.gdn_state_q.items() if k in keep}
            self.gdn_conv = {k: v for k, v in self.gdn_conv.items() if k in keep}
            self.gdn_rest_energy = {
                k: v for k, v in self.gdn_rest_energy.items() if k in keep
            }
            self.gdn_layers = list(desired)
            self.gdn_mode = mode
            return True
        return False

    def to_meta_dict(self, file_mb: float = 0.0) -> Dict[str, Any]:
        return {
            "magic": ROUTER_CAPSULE_MAGIC_VER,
            "lobe_id": self.lobe_id,
            "ready": bool(self.ready),
            "gdn_mode": self.gdn_mode,
            "source_sig": self.source_sig,
            "num_engrams": int(self.num_engrams),
            "compiled_max_eid": int(self.compiled_max_eid),
            "proto_count": self.proto_count,
            "key_slots": self.key_slots,
            "hidden_layers": list(self.hidden_layers),
            "key_layers": list(self.key_layers),
            "gdn_layers": list(self.gdn_layers),
            "gdn_layer_count": len(self.gdn_state_q),
            "has_gdn": bool(self.gdn_state_q),
            "hidden_mb": round(self.hidden_nbytes / (1024**2), 3),
            "key_mb": round(self.key_nbytes / (1024**2), 3),
            "gdn_mb": round(self.gdn_nbytes / (1024**2), 3),
            "total_mb": round(self.total_nbytes / (1024**2), 3),
            "file_mb": round(float(file_mb), 3),
            "updated_at": float(self.updated_at or time.time()),
        }


def save_router_capsule(lobe_dir: Path, cap: RoutingSynapseCapsule) -> Dict[str, Any]:
    """Atomically persist a RoutingSynapseCapsule to `<lobe_dir>/router_capsule.*`."""
    lobe_dir = Path(lobe_dir)
    lobe_dir.mkdir(parents=True, exist_ok=True)
    st_path = lobe_dir / ROUTER_CAPSULE_FILENAME
    meta_path = lobe_dir / ROUTER_CAPSULE_META_FILENAME

    tensors: Dict[str, mx.array] = {
        "capsule_magic": mx.array([ROUTER_CAPSULE_MAGIC_VER], dtype=mx.int32),
        "proto_eids": mx.array(cap.proto_eids.astype(np.int32), dtype=mx.int32),
        "key_eids": mx.array(cap.key_eids.astype(np.int32), dtype=mx.int32),
    }
    for l_idx in sorted(cap.proto_h_raw.keys()):
        val = cap.proto_h_raw[l_idx]
        if isinstance(val, (tuple, list)):
            tensors[f"h.{l_idx}.w"] = val[0]
            tensors[f"h.{l_idx}.s"] = val[1]
            tensors[f"h.{l_idx}.b"] = val[2]
        else:
            tensors[f"h.{l_idx}.raw"] = val
    for l_idx in sorted(cap.key_q2.keys()):
        val = cap.key_q2[l_idx]
        if isinstance(val, (tuple, list)):
            tensors[f"k.{l_idx}.w"] = val[0]
            tensors[f"k.{l_idx}.s"] = val[1]
            tensors[f"k.{l_idx}.b"] = val[2]
        else:
            tensors[f"k.{l_idx}.raw"] = val
    for l_idx in sorted(cap.gdn_state_q.keys()):
        sq = cap.gdn_state_q[l_idx]
        if isinstance(sq, (tuple, list)):
            tensors[f"gdn.{l_idx}.sw"] = sq[0]
            tensors[f"gdn.{l_idx}.ss"] = sq[1]
            tensors[f"gdn.{l_idx}.sb"] = sq[2]
        else:
            tensors[f"gdn.{l_idx}.sraw"] = sq
        if l_idx in cap.gdn_conv:
            tensors[f"gdn.{l_idx}.conv"] = mx.contiguous(cap.gdn_conv[l_idx].astype(mx.bfloat16))
        if l_idx in cap.gdn_rest_energy:
            tensors[f"gdn.{l_idx}.re"] = mx.array(
                cap.gdn_rest_energy[l_idx].astype(np.float32), dtype=mx.float32
            )

    cap.updated_at = time.time()
    meta_hdr = {
        "lobe_id": cap.lobe_id,
        "gdn_mode": cap.gdn_mode,
        "source_sig": cap.source_sig,
        "hidden_layers": json.dumps(list(cap.hidden_layers)),
        "key_layers": json.dumps(list(cap.key_layers)),
        "gdn_layers": json.dumps(list(cap.gdn_layers)),
    }
    save_index(st_path, tensors, metadata=meta_hdr)
    file_mb = (st_path.stat().st_size / (1024**2)) if st_path.exists() else 0.0
    meta = cap.to_meta_dict(file_mb=file_mb)
    atomic_write_json(meta_path, meta)
    return meta


def load_router_capsule(
    lobe_dir: Path,
    lobe_id: str,
    *,
    rest_unit_by_layer: Optional[Dict[int, mx.array]] = None,
) -> Optional[RoutingSynapseCapsule]:
    """Load `<lobe_dir>/router_capsule.safetensors` and rebuild runtime caches (<2ms)."""
    lobe_dir = Path(lobe_dir)
    st_path = lobe_dir / ROUTER_CAPSULE_FILENAME
    meta_path = lobe_dir / ROUTER_CAPSULE_META_FILENAME
    if not st_path.is_file() or not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("magic", 0)) != ROUTER_CAPSULE_MAGIC_VER:
            return None
        t = load_index(st_path)
    except Exception:
        return None

    cap = RoutingSynapseCapsule()
    cap.lobe_id = lobe_id
    cap.gdn_mode = normalize_router_capsule_gdn_mode(meta.get("gdn_mode"))
    cap.source_sig = str(meta.get("source_sig") or "")
    cap.num_engrams = int(meta.get("num_engrams", 0))
    cap.compiled_max_eid = int(meta.get("compiled_max_eid", -1))
    cap.hidden_layers = [int(x) for x in (meta.get("hidden_layers") or [])]
    cap.key_layers = [int(x) for x in (meta.get("key_layers") or [])]
    cap.gdn_layers = [int(x) for x in (meta.get("gdn_layers") or [])]
    cap.updated_at = float(meta.get("updated_at", 0.0))

    if "proto_eids" in t:
        cap.proto_eids = np.array(t["proto_eids"], dtype=np.int32)
    if "key_eids" in t:
        cap.key_eids = np.array(t["key_eids"], dtype=np.int32)

    ev: List[mx.array] = []
    for l_idx in cap.hidden_layers:
        if f"h.{l_idx}.w" in t:
            qt = (
                mx.contiguous(t[f"h.{l_idx}.w"]),
                mx.contiguous(t[f"h.{l_idx}.s"]),
                mx.contiguous(t[f"h.{l_idx}.b"]),
            )
            cap.proto_h_raw[l_idx] = qt
            ev.extend(qt)
        elif f"h.{l_idx}.raw" in t:
            arr = mx.contiguous(t[f"h.{l_idx}.raw"])
            cap.proto_h_raw[l_idx] = arr
            ev.append(arr)
    for l_idx in cap.key_layers:
        if f"k.{l_idx}.w" in t:
            qt = (
                mx.contiguous(t[f"k.{l_idx}.w"]),
                mx.contiguous(t[f"k.{l_idx}.s"]),
                mx.contiguous(t[f"k.{l_idx}.b"]),
            )
            cap.key_q2[l_idx] = qt
            ev.extend(qt)
        elif f"k.{l_idx}.raw" in t:
            arr = mx.contiguous(t[f"k.{l_idx}.raw"])
            cap.key_q2[l_idx] = arr
            ev.append(arr)
    for l_idx in cap.gdn_layers:
        if f"gdn.{l_idx}.sw" in t:
            qt = (
                mx.contiguous(t[f"gdn.{l_idx}.sw"]),
                mx.contiguous(t[f"gdn.{l_idx}.ss"]),
                mx.contiguous(t[f"gdn.{l_idx}.sb"]),
            )
            cap.gdn_state_q[l_idx] = qt
            ev.extend(qt)
        elif f"gdn.{l_idx}.sraw" in t:
            arr = mx.contiguous(t[f"gdn.{l_idx}.sraw"])
            cap.gdn_state_q[l_idx] = arr
            ev.append(arr)
        if f"gdn.{l_idx}.conv" in t:
            cv = mx.contiguous(t[f"gdn.{l_idx}.conv"].astype(mx.bfloat16))
            cap.gdn_conv[l_idx] = cv
            ev.append(cv)
        if f"gdn.{l_idx}.re" in t:
            cap.gdn_rest_energy[l_idx] = np.array(t[f"gdn.{l_idx}.re"], dtype=np.float32)

    if ev:
        mx.eval(ev)
    cap.ready = bool(cap.proto_h_raw or cap.key_q2 or cap.gdn_state_q)
    if cap.ready and cap.proto_h_raw:
        cap.rebuild_runtime_hidden_cache(rest_unit_by_layer=rest_unit_by_layer)
    return cap if cap.ready else None


def _pool_query_hidden(
    h_q: mx.array, rest_unit: Optional[mx.array] = None
) -> mx.array:
    """Causal-recency + resting-salience query pooling matching `_score_hidden_lobe`."""
    h_tok = h_q[0].astype(mx.float32) if h_q.ndim == 3 else h_q.astype(mx.float32)
    l_q = int(h_tok.shape[0])
    if l_q <= 1:
        q_mean = h_tok if h_tok.ndim == 2 else h_tok[None, :]
    else:
        w_pos = mx.linspace(0.65, 1.35, l_q).astype(mx.float32)
        if rest_unit is not None:
            h_u = h_tok / (mx.linalg.norm(h_tok, axis=-1, keepdims=True) + 1e-6)
            c_rest = h_u @ rest_unit.astype(mx.float32)
            w_sal = mx.clip(1.0 - c_rest, 0.05, 1.5)
            w_tok = w_pos * w_sal
        else:
            w_tok = w_pos
        w_tok = w_tok / (mx.sum(w_tok) + 1e-6)
        q_mean = mx.sum(h_tok * w_tok[:, None], axis=0, keepdims=True)
    return (q_mean / (mx.linalg.norm(q_mean, axis=-1, keepdims=True) + 1e-6)).astype(mx.float16)


def _compute_unified_key_softmax_mass(
    q_u: mx.array,
    comb_k: Any,
    *,
    head_dim: int,
) -> np.ndarray:
    """
    Compute position-free multi-head Softmax attention mass `[M_total]` across ALL
    routes concatenated into one unified 2-bit Key bank (zero dequantization!).
    Shapes:
      - `q_u`: `(1, H_q, T_q, D_head)`
      - `comb_k`: 2-bit QuantTuple or bf16 `(1, H_kv, M_total, D_head)`
    """
    h_q = int(q_u.shape[1])
    t_q = int(q_u.shape[2])
    scale = float(head_dim) ** -0.5
    if isinstance(comb_k, (tuple, list)):
        h_kv = int(comb_k[0].shape[1])
        m_tot = int(comb_k[0].shape[2])
    else:
        h_kv = int(comb_k.shape[1])
        m_tot = int(comb_k.shape[2])
    if t_q <= 0 or m_tot <= 0 or h_kv <= 0:
        return np.zeros((0,), dtype=np.float32)

    g_rep = max(1, h_q // h_kv)
    # Reshape q_u -> (H_kv, g_rep * T_q, D_head)
    q_grp = mx.contiguous(q_u.reshape(h_kv, g_rep * t_q, head_dim)).astype(mx.bfloat16)
    if isinstance(comb_k, (tuple, list)):
        logits = mx.quantized_matmul(
            q_grp,
            comb_k[0][0],
            comb_k[1][0],
            comb_k[2][0],
            transpose=True,
            group_size=CAPSULE_K_GROUP,
            bits=CAPSULE_K_BITS,
        ).astype(mx.float32)
    else:
        logits = (
            q_grp.astype(mx.float32)
            @ mx.transpose(comb_k[0].astype(mx.float32), axes=(0, 2, 1))
        )
    logits = logits * scale
    probs = mx.softmax(logits, axis=-1)
    # Average across query tokens and heads -> [M_total]
    mass = mx.mean(probs, axis=1)
    mass = mx.sum(mass, axis=0) * (float(g_rep) / max(1.0, float(h_q)))
    mx.eval(mass)
    return np.array(mass, dtype=np.float32)


def score_router_capsules(
    capsules: Sequence[Tuple[str, str, RoutingSynapseCapsule]],
    *,
    q_hidden: Dict[int, mx.array],
    q_unrot: Dict[int, mx.array],
    q_gdn: Dict[int, mx.array],
    rest_unit_by_layer: Optional[Dict[int, mx.array]] = None,
    rest_q_unrot: Optional[Dict[int, mx.array]] = None,
    gdn_mode: str = ROUTER_CAPSULE_GDN_MODE_DEFAULT,
) -> Dict[str, Any]:
    """
    Score all resident route capsules across 3 pure-neural channels in one shot:
      - A1: Hidden-state prototype resting-calibrated `DIFF_COS`
      - A2: Cross-route unified 2-bit `k_unrot` multi-head Softmax gain (`task - rest`)
      - B : Optional 8-bit GDN associative readout relative energy gain (`top4` / `all`)
    Returns ranked route dicts with per-channel telemetry & matched representative `engram_ids`.
    """
    n_routes = len(capsules)
    if n_routes == 0:
        return {
            "ok": True,
            "probed_count": 0,
            "gdn_mode": normalize_router_capsule_gdn_mode(gdn_mode),
            "has_gdn_signal": False,
            "has_hidden_signal": False,
            "has_key_signal": False,
            "total_capsule_mb": 0.0,
            "resting": True,
            "rankings": [],
        }

    # --- Channel A1: Hidden prototypes DIFF_COS ---
    h_scores = np.zeros((n_routes,), dtype=np.float32)
    h_used = False
    h_top_eids: List[List[int]] = [[] for _ in range(n_routes)]

    q_u_h: Dict[int, mx.array] = {}
    for l_idx, h_arr in q_hidden.items():
        if h_arr is not None and int(h_arr.shape[1]) > 0:
            r_u = rest_unit_by_layer.get(l_idx) if rest_unit_by_layer else None
            q_u_h[l_idx] = _pool_query_hidden(h_arr, rest_unit=r_u)

    if q_u_h:
        for r_i, (_, _, cap) in enumerate(capsules):
            common_h = sorted(l for l in cap.proto_u.keys() if l in q_u_h)
            if not common_h or cap.proto_eids.size == 0:
                continue
            h_used = True
            n_hl = len(common_h)
            acc = np.zeros((cap.proto_eids.size,), dtype=np.float32)
            w_sum = 0.0
            for pos_h, l_idx in enumerate(common_h):
                lw = 0.84 + 0.32 * (float(pos_h) / float(n_hl - 1)) if n_hl > 1 else 1.0
                cos_p = _matmul_unit_8bit(q_u_h[l_idx], cap.proto_u[l_idx])[0]
                mx.eval(cos_p)
                c_np = np.array(cos_p, dtype=np.float32).reshape(-1)
                if c_np.size != cap.proto_eids.size:
                    continue
                rc = cap.rest_cos_proto.get(l_idx)
                rc_1d = rc.reshape(-1) if rc is not None else None
                diff = (c_np - rc_1d) if (rc_1d is not None and rc_1d.size == c_np.size) else c_np
                acc += lw * diff
                w_sum += lw
            if w_sum > 0.0:
                acc /= w_sum
            # Weight metadata seed slightly below real engrams so actual content leads
            eff_acc = np.where(cap.proto_eids >= 0, acc, acc * 0.85)
            k_top = min(2, int(eff_acc.size))
            top_idx = np.argsort(-eff_acc)[:k_top]
            h_scores[r_i] = float(np.mean(eff_acc[top_idx]))
            eids_r: List[int] = []
            for ti in top_idx.tolist():
                eid_v = int(cap.proto_eids[ti])
                if eid_v >= 0 and eid_v not in eids_r and float(acc[ti]) > 0.015:
                    eids_r.append(eid_v)
            h_top_eids[r_i] = eids_r

    # --- Channel A2: Cross-route unified 2-bit k_unrot Softmax ---
    k_scores = np.zeros((n_routes,), dtype=np.float32)
    k_used = False
    k_top_eids: List[List[int]] = [[] for _ in range(n_routes)]

    if q_unrot:
        cand_k_layers = sorted(
            l
            for l in q_unrot.keys()
            if q_unrot[l] is not None
            and int(q_unrot[l].shape[2]) > 0
            and any(l in cap.key_q2 and cap.key_eids.size > 0 for _, _, cap in capsules)
        )
        if cand_k_layers:
            route_slices: List[Tuple[int, int, int]] = []  # (route_idx, start, end)
            slot_eids_parts: List[np.ndarray] = []
            cursor = 0
            for r_i, (_, _, cap) in enumerate(capsules):
                if cap.key_eids.size > 0 and all(l in cap.key_q2 for l in cand_k_layers):
                    m_r = int(cap.key_eids.size)
                    route_slices.append((r_i, cursor, cursor + m_r))
                    slot_eids_parts.append(cap.key_eids)
                    cursor += m_r
            if route_slices and cursor > 0:
                k_used = True
                all_slot_eids = np.concatenate(slot_eids_parts, axis=0)
                acc_diff = np.zeros((cursor,), dtype=np.float32)
                n_kl = len(cand_k_layers)
                w_sum_k = 0.0
                for pos_k, l_idx in enumerate(cand_k_layers):
                    lw = 0.85 + 0.30 * (float(pos_k) / float(n_kl - 1)) if n_kl > 1 else 1.0
                    comb_k = concat_key_tensors(
                        [capsules[r_i][2].key_q2[l_idx] for r_i, _, _ in route_slices]
                    )
                    hd = int(q_unrot[l_idx].shape[-1])
                    task_m = _compute_unified_key_softmax_mass(q_unrot[l_idx], comb_k, head_dim=hd)
                    if (
                        rest_q_unrot
                        and l_idx in rest_q_unrot
                        and rest_q_unrot[l_idx] is not None
                    ):
                        rest_m = _compute_unified_key_softmax_mass(
                            rest_q_unrot[l_idx], comb_k, head_dim=hd
                        )
                        diff_m = np.maximum(0.0, task_m - rest_m)
                    else:
                        diff_m = np.maximum(0.0, task_m - (1.0 / max(1.0, float(cursor))))
                    acc_diff += lw * diff_m
                    w_sum_k += lw
                if w_sum_k > 0.0:
                    acc_diff *= 4.0 / w_sum_k
                for r_i, s0, s1 in route_slices:
                    seg = acc_diff[s0:s1]
                    seg_eids = all_slot_eids[s0:s1]
                    k_top = min(4, int(seg.size))
                    if k_top <= 0:
                        continue
                    # Weight real engram key slots ahead of metadata seed slots (consistent with A1)
                    eff_seg = np.where(seg_eids >= 0, seg, seg * 0.85)
                    top_p = np.argsort(-eff_seg)[:k_top]
                    k_scores[r_i] = float(np.sum(eff_seg[top_p]))
                    keids: List[int] = []
                    for tp in top_p.tolist():
                        eid_v = int(seg_eids[tp])
                        if eid_v >= 0 and eid_v not in keids and float(seg[tp]) > 0.002:
                            keids.append(eid_v)
                            if len(keids) >= 2:
                                break
                    k_top_eids[r_i] = keids

    # --- Channel B: Optional 8-bit GDN Fast-Weight Readout Resonance ---
    # Gather raw per-head resting-relative gains across all routes first so that when
    # `n_routes >= 3`, we subtract the cross-route per-head median to cancel 100% of
    # shared `HEADER`/`FOOTER`/length background and isolate route-unique associative resonance!
    gdn_scores = np.zeros((n_routes,), dtype=np.float32)
    gdn_used = False
    eff_gdn_mode = normalize_router_capsule_gdn_mode(gdn_mode)
    if eff_gdn_mode != "off" and q_gdn:
        raw_gdn_rel: List[Dict[int, np.ndarray]] = [{} for _ in range(n_routes)]
        layer_rel_vecs: Dict[int, List[np.ndarray]] = {}
        for r_i, (_, _, cap) in enumerate(capsules):
            common_g = sorted(l for l in cap.gdn_state_q.keys() if l in q_gdn)
            if not common_g:
                continue
            gdn_used = True
            for l_idx in common_g:
                e_h = PersistentGatedDeltaNet.compute_state_readout_energy(
                    q_gdn[l_idx], cap.gdn_state_q[l_idx]
                )
                mx.eval(e_h)
                e_np = np.array(e_h, dtype=np.float32).reshape(-1)
                re_np = cap.gdn_rest_energy.get(l_idx)
                if re_np is not None and re_np.size == e_np.size:
                    rel = (e_np - re_np.reshape(-1)) / (re_np.reshape(-1) + 1e-4)
                else:
                    rel = e_np
                raw_gdn_rel[r_i][l_idx] = rel
                layer_rel_vecs.setdefault(l_idx, []).append(rel)

        gdn_layer_bg: Dict[int, np.ndarray] = {}
        for l_idx, vecs in layer_rel_vecs.items():
            if len(vecs) >= 3 and all(v.shape == vecs[0].shape for v in vecs):
                gdn_layer_bg[l_idx] = np.median(np.stack(vecs, axis=0), axis=0)

        for r_i in range(n_routes):
            rmap = raw_gdn_rel[r_i]
            if not rmap:
                continue
            common_g = sorted(rmap.keys())
            n_gl = len(common_g)
            g_acc = 0.0
            gw_sum = 0.0
            for pos_g, l_idx in enumerate(common_g):
                lw = 0.85 + 0.30 * (float(pos_g) / float(n_gl - 1)) if n_gl > 1 else 1.0
                rel = rmap[l_idx]
                bg = gdn_layer_bg.get(l_idx)
                uniq = (rel - bg) if bg is not None else rel
                pos_rel = np.maximum(0.0, uniq)
                k_heads = min(8, int(pos_rel.size))
                top_rel = np.sort(pos_rel)[-k_heads:]
                g_acc += lw * float(np.mean(top_rel))
                gw_sum += lw
            if gw_sum > 0.0:
                gdn_scores[r_i] = max(0.0, g_acc / gw_sum)

    # --- Multi-Channel Fusion & Cross-Route Contrast Calibration ---
    # For >= 3 routes, normalize cross-route *excess above median* rather than raw `pos / peak`
    # so uniform flat background noise `[0.132, 0.130, 0.126, ...]` collapses to `~0.0` (resting)
    # instead of inflating all routes to `1.00 / 0.98 / 0.95`!
    def _norm_channel(
        vals: np.ndarray, floor_scale: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if vals.size >= 3:
            med = float(np.median(vals))
            excess = np.maximum(0.0, vals - max(0.0, med))
            peak = float(np.max(excess)) if excess.size else 0.0
            scaled = excess / max(peak, floor_scale)
            sd = float(np.std(vals))
            z = (vals - med) / max(sd, floor_scale * 0.35)
        else:
            excess = np.maximum(0.0, vals)
            peak = float(np.max(excess)) if excess.size else 0.0
            scaled = excess / max(peak, floor_scale)
            z = np.zeros_like(vals)
        return (
            scaled.astype(np.float32),
            z.astype(np.float32),
            excess.astype(np.float32),
        )

    h_norm, h_z, h_excess = _norm_channel(h_scores, floor_scale=0.06)
    k_norm, k_z, k_excess = _norm_channel(k_scores, floor_scale=0.035)
    g_norm, g_z, g_excess = _norm_channel(gdn_scores, floor_scale=0.09)

    w_h = 0.45 if (h_used and gdn_used) else (0.55 if h_used else 0.0)
    w_k = 0.35 if (k_used and gdn_used) else (0.45 if k_used else 0.0)
    if gdn_used:
        w_g = 0.25 if eff_gdn_mode == "all" else 0.20
    else:
        w_g = 0.0
    w_tot = w_h + w_k + w_g
    if w_tot <= 0.0:
        combined = np.zeros((n_routes,), dtype=np.float32)
        z_comb = np.zeros((n_routes,), dtype=np.float32)
    else:
        combined = (w_h * h_norm + w_k * k_norm + w_g * g_norm) / w_tot
        z_comb = (w_h * h_z + w_k * k_z + w_g * g_z) / w_tot

    rankings: List[Dict[str, Any]] = []
    activated_any = False
    for r_i, (lid, name, cap) in enumerate(capsules):
        h_v = float(h_scores[r_i])
        k_v = float(k_scores[r_i])
        g_v = float(gdn_scores[r_i])
        h_ex = float(h_excess[r_i])
        k_ex = float(k_excess[r_i])
        g_ex = float(g_excess[r_i])
        c_v = float(combined[r_i])
        z_v = float(z_comb[r_i])

        # Determine activation tier strictly from resting-calibrated + cross-route contrast gains
        # so neutral queries or uniform background never trigger false "strong" resonance.
        if n_routes >= 3:
            strong_hit = (
                (h_used and h_v >= 0.055 and h_ex >= 0.032 and z_v >= 1.0)
                or (k_used and k_v >= 0.032 and k_ex >= 0.020 and z_v >= 1.0)
                or (gdn_used and g_ex >= 0.060 and z_v >= 1.15 and (h_ex >= 0.015 or k_ex >= 0.010))
                or (c_v >= 0.62 and z_v >= 1.15 and (h_ex >= 0.022 or k_ex >= 0.015 or g_ex >= 0.045))
            )
            weak_hit = not strong_hit and (
                (h_used and h_v >= 0.030 and h_ex >= 0.018 and z_v >= 0.55)
                or (k_used and k_v >= 0.015 and k_ex >= 0.010 and z_v >= 0.55)
                or (gdn_used and g_ex >= 0.038 and z_v >= 0.70)
                or (c_v >= 0.35 and z_v >= 0.65)
            )
        else:
            strong_hit = (
                (h_used and h_v >= 0.055)
                or (k_used and k_v >= 0.035)
                or (gdn_used and g_v >= 0.14 and (h_v >= 0.03 or k_v >= 0.015))
                or (c_v >= 0.60 and (h_v >= 0.04 or k_v >= 0.025))
            )
            weak_hit = not strong_hit and (
                (h_used and h_v >= 0.028)
                or (k_used and k_v >= 0.014)
                or (gdn_used and g_v >= 0.08)
            )
        level = "strong" if strong_hit else ("weak" if weak_hit else "resting")
        if level != "resting":
            activated_any = True

        merged_eids: List[int] = []
        for eid_v in [*k_top_eids[r_i], *h_top_eids[r_i]]:
            if eid_v >= 0 and eid_v not in merged_eids:
                merged_eids.append(eid_v)
            if len(merged_eids) >= 2:
                break

        rankings.append(
            {
                "lobe_id": lid,
                "name": name,
                "level": level,
                "score": round(c_v, 4),
                "z_score": round(z_v, 2),
                "hidden_diff": round(h_v, 4),
                "key_gain": round(k_v, 4),
                "gdn_gain": round(g_ex if n_routes >= 3 else g_v, 4),
                "proto_count": cap.proto_count,
                "key_slots": cap.key_slots,
                "gdn_layers": len(cap.gdn_state_q),
                "capsule_mb": round(cap.total_nbytes / (1024**2), 2),
                "matched_engram_ids": merged_eids,
                "evidence_snippets": [],
            }
        )

    rankings.sort(
        key=lambda x: (
            2 if x["level"] == "strong" else (1 if x["level"] == "weak" else 0),
            x["score"],
            x["hidden_diff"],
            x["key_gain"],
        ),
        reverse=True,
    )
    total_mb = round(sum(cap.total_nbytes for _, _, cap in capsules) / (1024**2), 2)
    return {
        "ok": True,
        "probed_count": n_routes,
        "gdn_mode": eff_gdn_mode,
        "has_gdn_signal": gdn_used,
        "has_hidden_signal": h_used,
        "has_key_signal": k_used,
        "total_capsule_mb": total_mb,
        "resting": not activated_any,
        "rankings": rankings,
    }


def compute_capsule_source_sig(
    *,
    lobe_id: str,
    name: str,
    description: str,
    num_engrams: int,
    compiled_max_eid: int,
    gdn_mode: str,
    model_path: str,
) -> str:
    raw = json.dumps(
        [
            ROUTER_CAPSULE_MAGIC_VER,
            str(lobe_id),
            str(name or "").strip(),
            str(description or "").strip(),
            int(num_engrams),
            int(compiled_max_eid),
            normalize_router_capsule_gdn_mode(gdn_mode),
            str(model_path or ""),
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]
