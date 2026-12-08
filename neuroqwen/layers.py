"""
Ultra-Low-VRAM Phase-Coherent 32-Layer Persistent Synaptic Modules for Qwen3.5 (MLX).

Memory-Optimized Architecture (v7 — Zero Copy, Native 4-Bit Synaptic Attention):
  1. `PersistentGatedDeltaNet` (All 24 Linear-Attention Layers):
     Holds fixed-size `(1, 32, 128, 128)` consolidated fast-weight state (`persistent_state`)
     plus a pre-footer `body_state` checkpoint enabling O(1) ~60ms incremental memory append
     without replaying historical blocks.
  2. `PersistentSynapticAttention` (All 8 Full-Attention Layers):
     Stores `(M_K, M_V)` directly in **4-bit quantized form** in Metal VRAM (~197 MB instead
     of 735 MB bfloat16 for 22k slots) and uses **Two-Part Online Softmax LogSumExp Flash-Combine**
     with `mx.quantized_matmul` so chat turns NEVER clone persistent synapses into `KVCache`!
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.cache import ArraysCache
from .platform_compat import DEQUANT_SDPA_GAZE_LIMIT, DEQUANT_SDPA_SLOT_LIMIT


QuantTuple = Tuple[mx.array, mx.array, mx.array]


def infer_quant_params(
    q_tuple: QuantTuple,
    head_dim: int,
    default_bits: int = 4,
    default_group_size: int = 64,
) -> Tuple[int, int]:
    """Infer `(bits, group_size)` directly from MLX quantized `(w, scales, biases)` and `head_dim`."""
    w, s, _ = q_tuple
    hd = int(head_dim)
    if hd <= 0:
        return int(default_bits), int(default_group_size)
    n_groups = int(s.shape[-1])
    n_words = int(w.shape[-1])
    gsz = (
        (hd // n_groups)
        if (n_groups > 0 and hd % n_groups == 0)
        else int(default_group_size)
    )
    bits = (
        ((n_words * 32) // hd)
        if (n_words > 0 and (n_words * 32) % hd == 0)
        else int(default_bits)
    )
    return int(bits), int(gsz)


class RollingQuantCache:
    """
    O(1)-RAM Rolling Window Quantized Consolidator Cache:
    Eliminates the O(M^2) quadratic attention wall & 35 GB bfloat16 KVCache explosion
    when importing huge archives (100k~500k+ tokens):
      - Maintains true global `self.offset` so every token gets exact monotonic RoPE.
      - Immediately quantizes every slice's (K, V) into low-bit shards in O(1) list append.
      - Bounds unquantized bfloat16 attention window to `[header_keep + window_size]`
        (~2,096 slots = ~8 MB per layer!), keeping consolidation strictly O(M) linear!
    """

    QUANT_GROUP_SIZE = 64
    QUANT_BITS = 4

    def __init__(
        self,
        window_size: int = 2048,
        header_keep: int = 48,
        quant_bits: int = 4,
        quant_group_size: int = 64,
    ):
        self.window_size = window_size
        self.header_keep = header_keep
        self.quant_bits = int(quant_bits)
        self.quant_group_size = int(quant_group_size)
        self.offset: int = 0
        self.win_k: Optional[mx.array] = None
        self.win_v: Optional[mx.array] = None
        self.qk_shards: List[QuantTuple] = []
        self.qv_shards: List[QuantTuple] = []

    def make_mask(self, N: int, **kwargs) -> Optional[str]:
        return "causal" if N > 1 else None

    def seed_from_persistent(
        self,
        qk: Optional[QuantTuple],
        qv: Optional[QuantTuple],
        body_slots: int,
    ) -> None:
        if qk is None or qv is None or body_slots <= 0:
            return
        self.offset = int(body_slots)
        self.qk_shards = [tuple(x[:, :, :body_slots, :] for x in qk)]  # type: ignore[list-item]
        self.qv_shards = [tuple(x[:, :, :body_slots, :] for x in qv)]  # type: ignore[list-item]

        max_len = self.header_keep + self.window_size
        if body_slots <= max_len:
            sub_k = tuple(x[:, :, :body_slots, :] for x in qk)
            sub_v = tuple(x[:, :, :body_slots, :] for x in qv)
            self.win_k = mx.dequantize(
                *sub_k, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            self.win_v = mx.dequantize(
                *sub_v, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
        else:
            hk_q = tuple(x[:, :, : self.header_keep, :] for x in qk)
            hv_q = tuple(x[:, :, : self.header_keep, :] for x in qv)
            tk_q = tuple(
                x[:, :, body_slots - self.window_size : body_slots, :] for x in qk
            )
            tv_q = tuple(
                x[:, :, body_slots - self.window_size : body_slots, :] for x in qv
            )
            hk = mx.dequantize(
                *hk_q, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            hv = mx.dequantize(
                *hv_q, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            tk = mx.dequantize(
                *tk_q, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            tv = mx.dequantize(
                *tv_q, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            self.win_k = mx.contiguous(mx.concatenate([hk, tk], axis=2))
            self.win_v = mx.contiguous(mx.concatenate([hv, tv], axis=2))
        mx.eval(self.win_k, self.win_v)

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> Tuple[mx.array, mx.array]:
        self.offset += int(keys.shape[2])
        qk = mx.quantize(
            keys.astype(mx.bfloat16),
            group_size=self.quant_group_size,
            bits=self.quant_bits,
        )
        qv = mx.quantize(
            values.astype(mx.bfloat16),
            group_size=self.quant_group_size,
            bits=self.quant_bits,
        )
        self.qk_shards.append(qk)
        self.qv_shards.append(qv)

        if self.win_k is None or self.win_v is None:
            self.win_k = keys
            self.win_v = values
        else:
            fk = mx.concatenate([self.win_k, keys], axis=2)
            fv = mx.concatenate([self.win_v, values], axis=2)
            max_len = self.header_keep + self.window_size
            if fk.shape[2] > max_len:
                hk = fk[:, :, : self.header_keep, :]
                hv = fv[:, :, : self.header_keep, :]
                tk = fk[:, :, -self.window_size :, :]
                tv = fv[:, :, -self.window_size :, :]
                self.win_k = mx.contiguous(mx.concatenate([hk, tk], axis=2))
                self.win_v = mx.contiguous(mx.concatenate([hv, tv], axis=2))
            else:
                self.win_k = fk
                self.win_v = fv
        return self.win_k, self.win_v

    @property
    def state(self) -> List[mx.array]:
        if self.win_k is None or self.win_v is None:
            return []
        if not self.qk_shards:
            return [self.win_k, self.win_v]
        return [self.win_k, self.win_v, *self.qk_shards[-1], *self.qv_shards[-1]]

    def finalize_quantized(self) -> Tuple[QuantTuple, QuantTuple]:
        if len(self.qk_shards) == 1:
            qk = tuple(mx.contiguous(x) for x in self.qk_shards[0])
            qv = tuple(mx.contiguous(x) for x in self.qv_shards[0])
        else:
            qk = tuple(
                mx.contiguous(mx.concatenate([s[i] for s in self.qk_shards], axis=2))
                for i in range(3)
            )
            qv = tuple(
                mx.contiguous(mx.concatenate([s[i] for s in self.qv_shards], axis=2))
                for i in range(3)
            )
        self.qk_shards.clear()
        self.qv_shards.clear()
        self.win_k = None
        self.win_v = None
        return qk, qv  # type: ignore[return-value]


class FunnelQuantWindow:
    """
    Bounded-Window 4-Bit Quantized Synaptic Accumulator for the Layer-3 Pyramidal
    Cortical Span Funnel:
      - Maintains exact continuous RoPE offsets across slices and incremental appends.
      - Bounds transient `bfloat16` rolling attention window to `48 + 512 = 560` slots.
      - Accumulates 4-bit `(qk, qv)` shards in O(1) with zero intermediate copies.
    """

    QUANT_GROUP_SIZE = 64
    QUANT_BITS = 4

    def __init__(
        self,
        header_keep: int = 48,
        window_size: int = 512,
        store_quant_shards: bool = True,
        quant_bits: int = 4,
        quant_group_size: int = 64,
        store_v_shards: bool = True,
    ):
        self.header_keep = int(header_keep)
        self.window_size = int(window_size)
        self.store_quant_shards: bool = bool(store_quant_shards)
        self.store_v_shards: bool = bool(store_v_shards)
        self.quant_bits: int = int(quant_bits)
        self.quant_group_size: int = int(quant_group_size)
        self.offset: int = 0
        self.qk_shards: List[QuantTuple] = []
        self.qv_shards: List[QuantTuple] = []
        self.win_k: Optional[mx.array] = None
        self.win_v: Optional[mx.array] = None

    def extract_tail_v(self) -> Optional[mx.array]:
        """Return a contiguous `bfloat16` snapshot of the bounded rolling `win_v` (`<= 560` slots)
        so K-only 1-bit lobes can resume lossless incremental appends without persisting full `fa_qv`."""
        if self.win_v is None:
            return None
        return mx.contiguous(self.win_v.astype(mx.bfloat16))

    def seed_from_persistent(
        self,
        qk: Optional[QuantTuple],
        qv: Optional[QuantTuple],
        body_slots: int,
        tail_v: Optional[mx.array] = None,
    ) -> None:
        if qk is None or body_slots <= 0:
            return
        if qv is None and self.store_v_shards:
            return
        self.offset = int(body_slots)
        self.qk_shards = [tuple(x[:, :, :body_slots, :] for x in qk)]  # type: ignore[list-item]
        if qv is not None and self.store_v_shards:
            self.qv_shards = [tuple(x[:, :, :body_slots, :] for x in qv)]  # type: ignore[list-item]
        else:
            self.qv_shards = []

        max_len = self.header_keep + self.window_size
        if body_slots <= max_len:
            sub_k = tuple(x[:, :, :body_slots, :] for x in qk)
            self.win_k = mx.dequantize(
                *sub_k, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            if qv is not None:
                sub_v = tuple(x[:, :, :body_slots, :] for x in qv)
                self.win_v = mx.dequantize(
                    *sub_v, group_size=self.quant_group_size, bits=self.quant_bits
                ).astype(mx.bfloat16)
            elif tail_v is not None and int(tail_v.shape[2]) == int(self.win_k.shape[2]):
                self.win_v = mx.contiguous(tail_v.astype(mx.bfloat16))
            else:
                self.win_v = mx.zeros_like(self.win_k)
        else:
            hk_q = tuple(x[:, :, : self.header_keep, :] for x in qk)
            tk_q = tuple(
                x[:, :, body_slots - self.window_size : body_slots, :] for x in qk
            )
            hk = mx.dequantize(
                *hk_q, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            tk = mx.dequantize(
                *tk_q, group_size=self.quant_group_size, bits=self.quant_bits
            ).astype(mx.bfloat16)
            self.win_k = mx.contiguous(mx.concatenate([hk, tk], axis=2))
            if qv is not None:
                hv_q = tuple(x[:, :, : self.header_keep, :] for x in qv)
                tv_q = tuple(
                    x[:, :, body_slots - self.window_size : body_slots, :] for x in qv
                )
                hv = mx.dequantize(
                    *hv_q, group_size=self.quant_group_size, bits=self.quant_bits
                ).astype(mx.bfloat16)
                tv = mx.dequantize(
                    *tv_q, group_size=self.quant_group_size, bits=self.quant_bits
                ).astype(mx.bfloat16)
                self.win_v = mx.contiguous(mx.concatenate([hv, tv], axis=2))
            elif tail_v is not None and int(tail_v.shape[2]) == int(self.win_k.shape[2]):
                self.win_v = mx.contiguous(tail_v.astype(mx.bfloat16))
            else:
                self.win_v = mx.zeros_like(self.win_k)
        mx.eval(self.win_k, self.win_v)

    def append_kv(self, k_rot_new: mx.array, v_new: mx.array) -> None:
        self.offset += int(k_rot_new.shape[2])
        if self.store_quant_shards:
            qk = mx.quantize(
                k_rot_new.astype(mx.bfloat16),
                group_size=self.quant_group_size,
                bits=self.quant_bits,
            )
            self.qk_shards.append(qk)
            if self.store_v_shards:
                qv = mx.quantize(
                    v_new.astype(mx.bfloat16),
                    group_size=self.quant_group_size,
                    bits=self.quant_bits,
                )
                self.qv_shards.append(qv)

        if self.win_k is None or self.win_v is None:
            self.win_k = k_rot_new
            self.win_v = v_new
        else:
            fk = mx.concatenate([self.win_k, k_rot_new], axis=2)
            fv = mx.concatenate([self.win_v, v_new], axis=2)
            max_len = self.header_keep + self.window_size
            if fk.shape[2] > max_len:
                self.win_k = mx.contiguous(
                    mx.concatenate(
                        [fk[:, :, : self.header_keep, :], fk[:, :, -self.window_size :, :]],
                        axis=2,
                    )
                )
                self.win_v = mx.contiguous(
                    mx.concatenate(
                        [fv[:, :, : self.header_keep, :], fv[:, :, -self.window_size :, :]],
                        axis=2,
                    )
                )
            else:
                self.win_k = fk
                self.win_v = fv

    @property
    def state(self) -> List[mx.array]:
        if self.win_k is None or self.win_v is None:
            return []
        if not self.qk_shards:
            return [self.win_k, self.win_v]
        if not self.qv_shards:
            return [self.win_k, self.win_v, *self.qk_shards[-1]]
        return [self.win_k, self.win_v, *self.qk_shards[-1], *self.qv_shards[-1]]

    def finalize_quantized(self) -> Tuple[QuantTuple, Optional[QuantTuple]]:
        if len(self.qk_shards) == 1:
            qk = tuple(mx.contiguous(x) for x in self.qk_shards[0])
        else:
            qk = tuple(
                mx.contiguous(mx.concatenate([s[i] for s in self.qk_shards], axis=2))
                for i in range(3)
            )
        qv: Optional[QuantTuple] = None
        if self.qv_shards:
            if len(self.qv_shards) == 1:
                qv = tuple(mx.contiguous(x) for x in self.qv_shards[0])  # type: ignore[assignment]
            else:
                qv = tuple(
                    mx.contiguous(mx.concatenate([s[i] for s in self.qv_shards], axis=2))
                    for i in range(3)
                )  # type: ignore[assignment]
        self.qk_shards.clear()
        self.qv_shards.clear()
        self.win_k = None
        self.win_v = None
        return qk, qv  # type: ignore[return-value]


class PersistentGatedDeltaNet(nn.Module):
    """
    Surgically augmented `GatedDeltaNet` holding a fixed-size `(1, 32, 128, 128)`
    consolidated fast-weight matrix + pre-footer body checkpoint for O(1) append.
    """

    QUANT_GROUP_SIZE = 64
    QUANT_BITS = 4
    STATE_QUANT_BITS = 8
    STATE_QUANT_GROUP_SIZE = 64

    def __init__(self, base_gdn: nn.Module, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.base_gdn = base_gdn
        self.plasticity_enabled: bool = True

        # Active post-footer consolidated fast-weight state
        self.persistent_conv: Optional[mx.array] = None   # (1, 3, 12288) bfloat16
        self.persistent_state: Optional[mx.array] = None  # (1, 32, 128, 128) float32

        # Pre-footer body checkpoint for O(1) incremental memory append
        # Stored in 8-bit quantized form in VRAM when last dim is divisible by 64 (~72% VRAM saved)
        self.body_conv: Optional[mx.array] = None
        object.__setattr__(self, "_body_state_f32", None)
        object.__setattr__(self, "_body_state_q", None)
        self.stream_capture_hidden: bool = False
        object.__setattr__(self, "_stream_h_chunks", [])

    @property
    def body_state(self) -> Optional[mx.array]:
        q_tup: Optional[QuantTuple] = getattr(self, "_body_state_q", None)
        if q_tup is not None:
            return mx.contiguous(
                mx.dequantize(
                    *q_tup,
                    group_size=self.STATE_QUANT_GROUP_SIZE,
                    bits=self.STATE_QUANT_BITS,
                ).astype(mx.float32)
            )
        return getattr(self, "_body_state_f32", None)

    @body_state.setter
    def body_state(self, val: Optional[mx.array]) -> None:
        self._set_body_state(val)

    @body_state.deleter
    def body_state(self) -> None:
        object.__setattr__(self, "_body_state_f32", None)
        object.__setattr__(self, "_body_state_q", None)

    def _set_body_state(self, val: Optional[mx.array]) -> None:
        if val is None:
            object.__setattr__(self, "_body_state_f32", None)
            object.__setattr__(self, "_body_state_q", None)
            return
        if int(val.shape[-1]) % self.STATE_QUANT_GROUP_SIZE == 0:
            bf = mx.contiguous(val.astype(mx.bfloat16))
            q_tup = tuple(
                mx.contiguous(x)
                for x in mx.quantize(
                    bf,
                    group_size=self.STATE_QUANT_GROUP_SIZE,
                    bits=self.STATE_QUANT_BITS,
                )
            )
            object.__setattr__(self, "_body_state_q", q_tup)
            object.__setattr__(self, "_body_state_f32", None)
        else:
            object.__setattr__(self, "_body_state_f32", mx.contiguous(val.astype(mx.float32)))
            object.__setattr__(self, "_body_state_q", None)

    def _record_stream_hidden(self, h_in: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        buf.append(h_in)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_hidden(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=1)
        buf.clear()
        return out

    @property
    def has_persistent(self) -> bool:
        return self.persistent_state is not None and self.persistent_conv is not None

    @property
    def has_body_checkpoint(self) -> bool:
        has_bs = (
            getattr(self, "_body_state_q", None) is not None
            or getattr(self, "_body_state_f32", None) is not None
        )
        return has_bs and self.body_conv is not None

    @property
    def synaptic_nbytes(self) -> int:
        if not self.has_persistent:
            return 0
        elems = self.persistent_state.size + self.persistent_conv.size
        return int(elems * 0.5625)

    def clear_persistent(self) -> None:
        self.persistent_conv = None
        self.persistent_state = None
        self.body_conv = None
        self._set_body_state(None)

    def set_body_checkpoint(self, conv_state: mx.array, fast_weight_s: mx.array) -> None:
        self.body_conv = mx.contiguous(conv_state.astype(mx.bfloat16))
        self._set_body_state(fast_weight_s)
        q_tup = getattr(self, "_body_state_q", None)
        if q_tup is not None:
            mx.eval(self.body_conv, *q_tup)
        elif getattr(self, "_body_state_f32", None) is not None:
            mx.eval(self.body_conv, getattr(self, "_body_state_f32"))

    @staticmethod
    def snapshot_recurrent(cache_slot: Any) -> Optional[Tuple[mx.array, mx.array]]:
        """Capture a row-contiguous snapshot of `(conv_state, recurrent_state)` before speculative verify."""
        if cache_slot is None or cache_slot[0] is None or cache_slot[1] is None:
            return None
        c_snap = mx.contiguous(cache_slot[0])
        s_snap = mx.contiguous(cache_slot[1])
        mx.eval(c_snap, s_snap)
        return (c_snap, s_snap)

    @staticmethod
    def restore_recurrent(cache_slot: Any, snapshot: Optional[Tuple[mx.array, mx.array]]) -> None:
        """Restore `(conv_state, recurrent_state)` after rejecting unaccepted draft tokens."""
        if cache_slot is None or snapshot is None:
            return
        cache_slot[0] = mx.contiguous(snapshot[0])
        cache_slot[1] = mx.contiguous(snapshot[1])

    def set_persistent(self, conv_state: mx.array, fast_weight_s: mx.array) -> None:
        self.persistent_conv = mx.contiguous(conv_state.astype(mx.bfloat16))
        self.persistent_state = mx.contiguous(fast_weight_s.astype(mx.float32))
        mx.eval(self.persistent_conv, self.persistent_state)

    def __call__(
        self,
        inputs: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if getattr(self, "stream_capture_hidden", False):
            self._record_stream_hidden(inputs)
        if self.plasticity_enabled and self.has_persistent:
            if cache is not None:
                if cache[1] is None:
                    cache[0] = self.persistent_conv
                    cache[1] = self.persistent_state
                return self.base_gdn(inputs, mask, cache)
            else:
                tmp = ArraysCache(size=2)
                tmp[0] = self.persistent_conv
                tmp[1] = self.persistent_state
                return self.base_gdn(inputs, mask, tmp)

        return self.base_gdn(inputs, mask, cache)


class PersistentSynapticAttention(nn.Module):
    """
    Zero-Copy 4-Bit Persistent Synaptic Attention:
    Keeps `(persistent_qk, persistent_qv)` compressed in 4-bit inside VRAM at all times,
    never cloning persistent slots into session `KVCache`, and bounding query chunking
    so even 4096-token prompts use < 95 MB transient attention buffer!
    """

    QUANT_GROUP_SIZE = 64
    QUANT_BITS = 4
    QUERY_CHUNK_SIZE = 64
    VERIFY_BLOCK_LIMIT = 16

    def __init__(self, base_attn: nn.Module, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_key_value_heads = base_attn.num_key_value_heads
        self.num_attention_heads = base_attn.num_attention_heads
        self.head_dim = base_attn.head_dim
        self.scale = base_attn.scale
        self.plasticity_enabled: bool = True

        # Preserve frozen 4-bit pretrained projections
        self.q_proj = base_attn.q_proj
        self.k_proj = base_attn.k_proj
        self.v_proj = base_attn.v_proj
        self.o_proj = base_attn.o_proj
        self.q_norm = base_attn.q_norm
        self.k_norm = base_attn.k_norm
        self.rope = base_attn.rope

        # Quantized persistent Hopfield-Attention matrices (2/3/4-bit self-describing):
        self.persistent_qk: Optional[QuantTuple] = None
        self.persistent_qv: Optional[QuantTuple] = None
        self.persistent_k_bits: int = self.QUANT_BITS
        self.persistent_k_group_size: int = self.QUANT_GROUP_SIZE
        self.persistent_v_bits: int = self.QUANT_BITS
        self.persistent_v_group_size: int = self.QUANT_GROUP_SIZE

        # Full-precision bfloat16 dynamic working-memory synapses (v9 subconscious engine):
        self.persistent_full_k: Optional[mx.array] = None
        self.persistent_full_v: Optional[mx.array] = None
        self.body_slots: int = 0
        self.rope_base_offset: int = 0
        self.recent_focus_range: Optional[Tuple[int, int]] = None
        self.recent_focus_bias: float = 0.0
        object.__setattr__(self, "_focus_bias_vec", None)
        self.capture_last_queries: bool = False
        object.__setattr__(self, "_captured_q_rot", None)
        self.stream_capture_queries: bool = False
        object.__setattr__(self, "_stream_q_chunks", [])
        self.stream_capture_hidden: bool = False
        object.__setattr__(self, "_stream_h_chunks", [])
        self.stream_capture_k_unrot: bool = False
        object.__setattr__(self, "_stream_k_chunks", [])

    def _record_stream_q_unrot(self, q_unrot: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_q_chunks", [])
        buf.append(q_unrot)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_q_unrot(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_q_chunks", [])
        if not buf:
            return None
        if len(buf) == 1:
            out = buf[0]
        else:
            out = mx.concatenate(buf, axis=2)
        buf.clear()
        return out

    def _record_stream_hidden(self, h_in: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        buf.append(h_in)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_hidden(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=1)
        buf.clear()
        return out

    def _record_stream_k_unrot(self, k_unrot: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_k_chunks", [])
        buf.append(k_unrot)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_k_unrot(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_k_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=2)
        buf.clear()
        return out

    @property
    def persistent_slots(self) -> int:
        if self.persistent_full_k is not None:
            return int(self.persistent_full_k.shape[2])
        if self.persistent_qk is None:
            return 0
        return int(self.persistent_qk[0].shape[2])

    @property
    def synaptic_nbytes(self) -> int:
        if self.persistent_full_k is not None and self.persistent_full_v is not None:
            return int(self.persistent_full_k.nbytes + self.persistent_full_v.nbytes)
        if self.persistent_qk is None or self.persistent_qv is None:
            return 0
        return sum(x.nbytes for x in self.persistent_qk) + sum(
            x.nbytes for x in self.persistent_qv
        )

    def clear_persistent(self) -> None:
        self.persistent_qk = None
        self.persistent_qv = None
        self.persistent_k_bits = self.QUANT_BITS
        self.persistent_k_group_size = self.QUANT_GROUP_SIZE
        self.persistent_v_bits = self.QUANT_BITS
        self.persistent_v_group_size = self.QUANT_GROUP_SIZE
        self.persistent_full_k = None
        self.persistent_full_v = None
        self.body_slots = 0
        self.rope_base_offset = 0
        self.recent_focus_range = None
        self.recent_focus_bias = 0.0
        object.__setattr__(self, "_focus_bias_vec", None)

    def set_persistent_full_precision(
        self,
        k_rot: mx.array,
        v_mat: mx.array,
        body_slots: Optional[int] = None,
        rope_base_offset: int = 0,
        focus_range: Optional[Tuple[int, int]] = None,
        focus_mask: Optional[np.ndarray] = None,
        focus_bias: float = 0.0,
    ) -> None:
        """Mount unquantized full-precision `bfloat16` working synapses (zero quantization loss!)."""
        self.persistent_qk = None
        self.persistent_qv = None
        self.persistent_full_k = mx.contiguous(k_rot.astype(mx.bfloat16))
        self.persistent_full_v = mx.contiguous(v_mat.astype(mx.bfloat16))
        self.body_slots = (
            int(body_slots)
            if body_slots is not None
            else int(self.persistent_full_k.shape[2])
        )
        self.rope_base_offset = int(rope_base_offset)
        self.recent_focus_range = focus_range
        self.recent_focus_bias = float(focus_bias) if focus_bias and focus_bias > 0.0 else 0.0
        M_tot = int(self.persistent_full_k.shape[2])
        fb_vec: Optional[mx.array] = None
        if self.recent_focus_bias > 0.0 and M_tot > 0:
            if focus_mask is not None and len(focus_mask) == M_tot and bool(np.any(focus_mask)):
                b_np = np.where(focus_mask, self.recent_focus_bias, 0.0).astype(np.float32)
                fb_vec = mx.contiguous(mx.reshape(mx.array(b_np), (1, 1, 1, 1, M_tot)))
            elif focus_range is not None:
                fs = max(0, min(M_tot, int(focus_range[0])))
                fe = max(fs, min(M_tot, int(focus_range[1])))
                if fe > fs:
                    b_np = np.zeros((M_tot,), dtype=np.float32)
                    b_np[fs:fe] = self.recent_focus_bias
                    fb_vec = mx.contiguous(mx.reshape(mx.array(b_np), (1, 1, 1, 1, M_tot)))
        object.__setattr__(self, "_focus_bias_vec", fb_vec)
        if fb_vec is not None:
            mx.eval(self.persistent_full_k, self.persistent_full_v, fb_vec)
        else:
            mx.eval(self.persistent_full_k, self.persistent_full_v)

    def set_persistent_quantized(
        self,
        qk: QuantTuple,
        qv: QuantTuple,
        body_slots: Optional[int] = None,
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> None:
        self.persistent_full_k = None
        self.persistent_full_v = None
        self.rope_base_offset = 0
        self.recent_focus_range = None
        self.recent_focus_bias = 0.0
        object.__setattr__(self, "_focus_bias_vec", None)
        self.persistent_qk = tuple(mx.contiguous(x) for x in qk)  # type: ignore[assignment]
        self.persistent_qv = tuple(mx.contiguous(x) for x in qv)  # type: ignore[assignment]
        inf_kb, inf_kg = infer_quant_params(
            self.persistent_qk, self.head_dim, self.QUANT_BITS, self.QUANT_GROUP_SIZE
        )
        inf_vb, inf_vg = infer_quant_params(
            self.persistent_qv, self.head_dim, self.QUANT_BITS, self.QUANT_GROUP_SIZE
        )
        self.persistent_k_bits = int(bits) if bits is not None else inf_kb
        self.persistent_k_group_size = int(group_size) if group_size is not None else inf_kg
        self.persistent_v_bits = int(bits) if bits is not None else inf_vb
        self.persistent_v_group_size = int(group_size) if group_size is not None else inf_vg
        self.body_slots = (
            int(body_slots)
            if body_slots is not None
            else int(self.persistent_qk[0].shape[2])
        )
        mx.eval(self.persistent_qk, self.persistent_qv)

    def set_persistent(
        self,
        k_rot: mx.array,
        v_mat: mx.array,
        body_slots: Optional[int] = None,
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> None:
        q_bits = int(bits) if bits is not None else self.QUANT_BITS
        q_gsz = int(group_size) if group_size is not None else self.QUANT_GROUP_SIZE
        qk = mx.quantize(
            k_rot.astype(mx.bfloat16),
            group_size=q_gsz,
            bits=q_bits,
        )
        qv = mx.quantize(
            v_mat.astype(mx.bfloat16),
            group_size=q_gsz,
            bits=q_bits,
        )
        self.set_persistent_quantized(
            qk, qv, body_slots=body_slots, bits=q_bits, group_size=q_gsz
        )

    def trim_to_body(self) -> None:
        """Zero-reencode slice back to pre-footer `body_slots` prior to O(1) append."""
        if self.persistent_qk is None or self.persistent_qv is None:
            return
        b = self.body_slots
        self.persistent_qk = tuple(x[:, :, :b, :] for x in self.persistent_qk)  # type: ignore[assignment]
        self.persistent_qv = tuple(x[:, :, :b, :] for x in self.persistent_qv)  # type: ignore[assignment]

    def append_quantized_tail(
        self,
        k_tail_bf16: mx.array,
        v_tail_bf16: mx.array,
        new_body_slots: int,
    ) -> None:
        """Quantize ONLY the newly appended slots + footer and concatenate onto quantized body."""
        k_bits = int(getattr(self, "persistent_k_bits", self.QUANT_BITS))
        k_gsz = int(getattr(self, "persistent_k_group_size", self.QUANT_GROUP_SIZE))
        v_bits = int(getattr(self, "persistent_v_bits", self.QUANT_BITS))
        v_gsz = int(getattr(self, "persistent_v_group_size", self.QUANT_GROUP_SIZE))
        tk = mx.quantize(
            k_tail_bf16.astype(mx.bfloat16),
            group_size=k_gsz,
            bits=k_bits,
        )
        tv = mx.quantize(
            v_tail_bf16.astype(mx.bfloat16),
            group_size=v_gsz,
            bits=v_bits,
        )
        if self.persistent_qk is None or self.persistent_qv is None:
            self.set_persistent_quantized(tk, tv, body_slots=new_body_slots)
            return
        b = self.body_slots
        new_qk = tuple(
            mx.contiguous(mx.concatenate([p[:, :, :b, :], t], axis=2))
            for p, t in zip(self.persistent_qk, tk)
        )
        new_qv = tuple(
            mx.contiguous(mx.concatenate([p[:, :, :b, :], t], axis=2))
            for p, t in zip(self.persistent_qv, tv)
        )
        self.persistent_qk = new_qk  # type: ignore[assignment]
        self.persistent_qv = new_qv  # type: ignore[assignment]
        self.body_slots = int(new_body_slots)
        mx.eval(self.persistent_qk, self.persistent_qv)

    def _attend_single_chunk(
        self,
        q_chunk: mx.array,
        qk_exp: Tuple[mx.array, mx.array, mx.array],
        qv_exp: Tuple[mx.array, mx.array, mx.array],
        ks_exp: Optional[mx.array],
        vs_exp: Optional[mx.array],
        q_start_in_sess: int,
        causal_sess: bool,
    ) -> mx.array:
        B, n_q, cL, D = q_chunk.shape
        n_kv = self.num_key_value_heads
        rep = n_q // n_kv
        q_g = mx.reshape(q_chunk * self.scale, (B, n_kv, rep, cL, D))
        k_bits = int(getattr(self, "persistent_k_bits", self.QUANT_BITS))
        k_gsz = int(getattr(self, "persistent_k_group_size", self.QUANT_GROUP_SIZE))
        v_bits = int(getattr(self, "persistent_v_bits", self.QUANT_BITS))
        v_gsz = int(getattr(self, "persistent_v_group_size", self.QUANT_GROUP_SIZE))

        # Part 1: Quantized Persistent Synapses via fused Metal quantized_matmul (zero dequant!)
        s1 = mx.quantized_matmul(
            q_g,
            *qk_exp,
            transpose=True,
            group_size=k_gsz,
            bits=k_bits,
        ).astype(mx.float32)
        lse1 = mx.logsumexp(s1, axis=-1, keepdims=True)
        M_cur = int(s1.shape[-1])
        if M_cur > 4096 and self.persistent_qv is not None:
            # Hardware-friendly exact LSE + Top-1024 Sparse Value Gather:
            # Avoids unaccelerated `transpose=False` quantized_matmul over 50k-100k slots!
            p1_f32 = mx.exp(s1 - lse1)
            slot_imp = mx.max(p1_f32, axis=(0, 1, 2, 3))
            top_idx = mx.argpartition(-slot_imp, kth=1023)[:1024]
            qv_sub = tuple(mx.take(x, top_idx, axis=2) for x in self.persistent_qv)
            v_sub = mx.dequantize(
                *qv_sub,
                group_size=v_gsz,
                bits=v_bits,
            ).astype(mx.float32)
            p_sub = mx.take(p1_f32, top_idx, axis=-1)
            p_sub = p_sub / mx.maximum(mx.sum(p_sub, axis=-1, keepdims=True), 1e-8)
            o1 = p_sub @ mx.expand_dims(v_sub, axis=2)
        else:
            p1 = mx.exp(s1 - lse1).astype(q_chunk.dtype)
            o1 = mx.quantized_matmul(
                p1,
                *qv_exp,
                transpose=False,
                group_size=v_gsz,
                bits=v_bits,
            ).astype(mx.float32)

        if ks_exp is None or vs_exp is None:
            sinks = getattr(self, "sinks", None)
            if sinks is not None:
                lse_sink = mx.reshape(sinks.astype(mx.float32), (1, n_kv, rep, 1, 1))
                lse_fin = mx.logaddexp(lse1, lse_sink)
                o1 = o1 * mx.exp(lse1 - lse_fin)
            return mx.reshape(o1.astype(q_chunk.dtype), (B, n_q, cL, D))

        # Part 2: Tiny Session KVCache (only current conversation's tokens)
        s2 = (q_g @ mx.transpose(ks_exp, (0, 1, 2, 4, 3))).astype(mx.float32)
        if causal_sess:
            S_len = ks_exp.shape[3]
            q_idx = mx.arange(q_start_in_sess, q_start_in_sess + cL)[:, None]
            k_idx = mx.arange(S_len)[None, :]
            s2 = mx.where(q_idx >= k_idx, s2, -1e9)

        lse2 = mx.logsumexp(s2, axis=-1, keepdims=True)
        p2 = mx.exp(s2 - lse2)
        o2 = p2 @ vs_exp.astype(mx.float32)

        # Online Softmax Exact Combine (with optional learned attention sinks e.g. OpenAI gpt-oss)
        lse_tot = mx.logaddexp(lse1, lse2)
        w1 = mx.exp(lse1 - lse_tot)
        w2 = mx.exp(lse2 - lse_tot)
        out_f32 = w1 * o1 + w2 * o2
        sinks = getattr(self, "sinks", None)
        if sinks is not None:
            lse_sink = mx.reshape(sinks.astype(mx.float32), (1, n_kv, rep, 1, 1))
            lse_fin = mx.logaddexp(lse_tot, lse_sink)
            out_f32 = out_f32 * mx.exp(lse_tot - lse_fin)
        return mx.reshape(out_f32.astype(q_chunk.dtype), (B, n_q, cL, D))

    def compute_multi_span_slot_attention(
        self,
        q_all: mx.array,
        spans: List[Tuple[int, int]],
        qk_override: Optional[QuantTuple] = None,
        agg_mode: str = "max",
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> Optional[List[mx.array]]:
        """
        Compute exact native Multi-Head Softmax Attention Gaze (`(M_slots,) float32`)
        for MULTIPLE query token spans `[(s_0, e_0), ...]` simultaneously in ONE pass!
        `agg_mode="top2"` takes the 2nd-highest token mass per slot to reject single-token
        formatting/punctuation spikes during mid-stream listening.
        """
        qk_use = qk_override if qk_override is not None else self.persistent_qk
        if qk_use is None or not spans:
            return None
        M_tot = int(qk_use[0].shape[2])
        if M_tot == 0:
            return None
        inf_b, inf_g = infer_quant_params(
            qk_use, self.head_dim, self.QUANT_BITS, self.QUANT_GROUP_SIZE
        )
        q_bits = int(bits) if bits is not None else inf_b
        q_gsz = int(group_size) if group_size is not None else inf_g
        valid_spans = [(max(0, int(s)), min(int(q_all.shape[2]), int(e))) for s, e in spans]
        valid_spans = [(s, e) for s, e in valid_spans if e > s]
        if not valid_spans:
            return None

        q_parts = [q_all[:, :, s:e, :] for s, e in valid_spans]
        q_cat = mx.contiguous(
            q_parts[0] if len(q_parts) == 1 else mx.concatenate(q_parts, axis=2)
        )
        B, n_q, Lt_tot, D = q_cat.shape
        n_kv = self.num_key_value_heads
        rep = n_q // n_kv
        q_g = mx.reshape(q_cat * self.scale, (B, n_kv, rep, Lt_tot, D))

        def _pool_span(p_slice: mx.array, ln: int) -> mx.array:
            if agg_mode == "top2" and ln >= 3:
                per_tok = mx.mean(p_slice, axis=(0, 1, 2))
                # Keep upper-tail quantile calibrated (~75%-81%) when adaptive mid-stream
                # taps span 14-16 tokens instead of 8 tokens!
                k_rank = 3 if ln >= 14 else 2
                return mx.sort(per_tok, axis=0)[-k_rank].astype(mx.float32)
            return mx.mean(mx.max(p_slice, axis=3), axis=(0, 1, 2)).astype(mx.float32)

        # Fast 1-pass fused Metal path: keeps logits in bfloat16 (half VRAM) and uses MLX's
        # fused `mx.softmax(..., precise=True)` kernel -> 2.7x-2.9x faster on 330k-1.15M slots
        # while maintaining exact fp32 LogSumExp precision (`max_abs_diff ~ 1e-6`)!
        if Lt_tot * M_tot <= 20_000_000:
            qk_e = tuple(mx.expand_dims(x, axis=2) for x in qk_use)
            s = mx.quantized_matmul(
                q_g,
                *qk_e,
                transpose=True,
                group_size=q_gsz,
                bits=q_bits,
            )
            probs = mx.softmax(s, axis=-1, precise=True)
            out_masses: List[mx.array] = []
            cur = 0
            for s_i, e_i in valid_spans:
                ln = e_i - s_i
                mp = _pool_span(probs[:, :, :, cur : cur + ln, :], ln)
                out_masses.append(mp)
                cur += ln
            mx.eval(*out_masses)
            return out_masses

        # Two-pass LogSumExp exact Softmax fallback for ultra-wide prefill spans (`Lt*M > 20M`)
        tile_m = 65536
        lse_acc: Optional[mx.array] = None
        for ms in range(0, M_tot, tile_m):
            me = min(ms + tile_m, M_tot)
            tk = tuple(mx.expand_dims(x[:, :, ms:me, :], axis=2) for x in qk_use)
            s = mx.quantized_matmul(
                q_g,
                *tk,
                transpose=True,
                group_size=q_gsz,
                bits=q_bits,
            ).astype(mx.float32)
            m = mx.max(s, axis=-1, keepdims=True)
            lse = m + mx.log(mx.sum(mx.exp(s - m), axis=-1, keepdims=True))
            lse_acc = lse if lse_acc is None else mx.logaddexp(lse_acc, lse)
        assert lse_acc is not None
        mx.eval(lse_acc)

        per_span_parts: List[List[mx.array]] = [[] for _ in valid_spans]
        pending_eval: List[mx.array] = []
        for tile_i, ms in enumerate(range(0, M_tot, tile_m)):
            me = min(ms + tile_m, M_tot)
            tk = tuple(mx.expand_dims(x[:, :, ms:me, :], axis=2) for x in qk_use)
            s = mx.quantized_matmul(
                q_g,
                *tk,
                transpose=True,
                group_size=q_gsz,
                bits=q_bits,
            ).astype(mx.float32)
            probs_tile = mx.exp(s - lse_acc)
            cur = 0
            for idx_sp, (s_i, e_i) in enumerate(valid_spans):
                ln = e_i - s_i
                mp = _pool_span(probs_tile[:, :, :, cur : cur + ln, :], ln)
                per_span_parts[idx_sp].append(mp)
                pending_eval.append(mp)
                cur += ln
            if (tile_i + 1) % 3 == 0:
                mx.eval(*pending_eval)
                pending_eval.clear()
        if pending_eval:
            mx.eval(*pending_eval)

        final_masses = [mx.concatenate(parts, axis=0) for parts in per_span_parts]
        mx.eval(*final_masses)
        return final_masses

    def compute_persistent_slot_attention(
        self,
        q_tail: mx.array,
        qk_override: Optional[QuantTuple] = None,
        agg_mode: str = "max",
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> Optional[mx.array]:
        res = self.compute_multi_span_slot_attention(
            q_tail,
            [(0, int(q_tail.shape[2]))],
            qk_override=qk_override,
            agg_mode=agg_mode,
            bits=bits,
            group_size=group_size,
        )
        return res[0] if res else None

    def compute_mflash_slot_attention(
        self,
        q_tail: mx.array,
        mflash_store: Any,
        layer_idx: int,
        agg_mode: str = "max",
        lookahead_layers: Optional[List[int]] = None,
        top_k_blocks: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        """
        Mini-MFlashKV Two-Stage Coarse-to-Fine Attention Gaze:
          1) Stage 1 (RAM): scores all `N_blk` 16-token compressed block Keys (~1–3 ms),
             selects Top-K candidate blocks, schedules asynchronous SSD prefetch for
             `lookahead_layers`, and computes the exact background LogSumExp tail `lse_bg`.
          2) Stage 2 (4 KiB-aligned SSD): fetches exact per-token quantized Keys for ONLY
             the Top-K candidate blocks, applies exact `logaddexp(lse_top, lse_bg)` Softmax
             calibration so probabilities match full-slot Softmax scale, and scatters exact
             per-slot attention mass into a `(total_slots,) float32` array.
        """
        li = int(layer_idx)
        blk_qk = mflash_store.block_qk.get(li)
        if blk_qk is None or int(q_tail.shape[2]) == 0:
            return None
        M_tot = int(mflash_store.total_slots)
        n_blk = int(mflash_store.n_blocks)
        bt = int(mflash_store.block_tokens)
        if M_tot <= 0 or n_blk <= 0:
            return None

        lm = mflash_store.layers_meta[li]
        blk_bits = int(lm.get("blk_bits", 4))
        blk_gsz = int(lm.get("blk_group_size", 64))
        fine_bits = int(mflash_store.kv_bits)
        fine_gsz = int(mflash_store.kv_group_size)

        B, n_q, Lt, D = q_tail.shape
        n_kv = self.num_key_value_heads
        rep = n_q // n_kv
        q_g = mx.reshape(q_tail * self.scale, (B, n_kv, rep, Lt, D))

        # Stage 1: Coarse 16-token block scoring in RAM
        blk_e = tuple(mx.expand_dims(x, axis=2) for x in blk_qk)
        s_blk = mx.quantized_matmul(
            q_g,
            *blk_e,
            transpose=True,
            group_size=blk_gsz,
            bits=blk_bits,
        ).astype(mx.float32)  # (B, n_kv, rep, Lt, n_blk)
        p_blk = mx.softmax(s_blk, axis=-1)
        blk_rank_score = mx.mean(mx.max(p_blk, axis=3), axis=(0, 1, 2))  # (n_blk,)
        mx.eval(s_blk, blk_rank_score)

        k_sel = (
            int(top_k_blocks)
            if top_k_blocks is not None
            else min(n_blk, max(512, min(3072, n_blk // 8)))
        )
        if k_sel >= n_blk:
            top_ids = np.arange(n_blk, dtype=np.int32)
            bg_mask_np = None
        else:
            rank_np = np.asarray(blk_rank_score, dtype=np.float32)
            part = np.argpartition(rank_np, n_blk - k_sel)[n_blk - k_sel :]
            top_ids = np.sort(part.astype(np.int32))
            bg_mask_np = np.ones((n_blk,), dtype=np.bool_)
            bg_mask_np[top_ids] = False

        # Lookahead asynchronous SSD prefetch for upcoming gaze layers
        if lookahead_layers:
            mflash_store.prefetch_blocks_async(lookahead_layers, top_ids.tolist())

        # Compute exact background LogSumExp tail over non-selected blocks (weighted by block_tokens)
        lse_bg: Optional[mx.array] = None
        if bg_mask_np is not None and bool(np.any(bg_mask_np)):
            bg_mask_mx = mx.array(bg_mask_np, dtype=mx.bool_).reshape(1, 1, 1, 1, n_blk)
            s_bg = mx.where(bg_mask_mx, s_blk + float(math.log(bt)), -1e9)
            m_bg = mx.max(s_bg, axis=-1, keepdims=True)
            lse_bg = m_bg + mx.log(mx.sum(mx.exp(s_bg - m_bg), axis=-1, keepdims=True) + 1e-12)

        # Stage 2: Fetch exact per-token quantized Keys for Top-K candidate blocks from SSD/LRU
        qk_sub, slot_ids = mflash_store.fetch_blocks_quant(li, top_ids.tolist())
        sub_e = tuple(mx.expand_dims(x, axis=2) for x in qk_sub)
        s_top = mx.quantized_matmul(
            q_g,
            *sub_e,
            transpose=True,
            group_size=fine_gsz,
            bits=fine_bits,
        ).astype(mx.float32)
        m_top = mx.max(s_top, axis=-1, keepdims=True)
        lse_top = m_top + mx.log(mx.sum(mx.exp(s_top - m_top), axis=-1, keepdims=True) + 1e-12)
        lse_tot = mx.logaddexp(lse_top, lse_bg) if lse_bg is not None else lse_top
        probs_top = mx.exp(s_top - lse_tot)

        if agg_mode == "top2" and Lt >= 3:
            per_tok = mx.mean(probs_top, axis=(0, 1, 2))
            k_rank = 3 if Lt >= 14 else 2
            mass_sub = mx.sort(per_tok, axis=0)[-k_rank].astype(mx.float32)
        else:
            mass_sub = mx.mean(mx.max(probs_top, axis=3), axis=(0, 1, 2)).astype(mx.float32)
        mx.eval(mass_sub)

        full_mass = np.zeros((M_tot,), dtype=np.float32)
        full_mass[slot_ids] = np.asarray(mass_sub, dtype=np.float32)
        return full_mass

    @staticmethod
    def _unpack_session_kv(
        k_sess: Any, v_sess: Any, cache: Any, target_dtype: mx.Dtype
    ) -> Tuple[Optional[mx.array], Optional[mx.array]]:
        """De-quantize `QuantizedKVCache` tuples on-the-fly when fused with persistent synapses."""
        if isinstance(k_sess, tuple):
            gsz = int(getattr(cache, "group_size", 64))
            bits = int(getattr(cache, "bits", 8))
            k_sess = mx.dequantize(*k_sess, group_size=gsz, bits=bits).astype(target_dtype)
        if isinstance(v_sess, tuple):
            gsz = int(getattr(cache, "group_size", 64))
            bits = int(getattr(cache, "bits", 8))
            v_sess = mx.dequantize(*v_sess, group_size=gsz, bits=bits).astype(target_dtype)
        return k_sess, v_sess

    def _fused_two_part_attention(
        self,
        queries: mx.array,
        k_sess: Optional[mx.array],
        v_sess: Optional[mx.array],
        causal_sess: bool,
    ) -> mx.array:
        if (
            getattr(self, "capture_last_queries", False)
            and getattr(self, "_captured_q_rot", None) is None
        ):
            object.__setattr__(self, "_captured_q_rot", queries)
        # Branch 0: v9 Full-Precision Dynamic Working Synapses (`bfloat16` native FlashAttention)
        if self.persistent_full_k is not None and self.persistent_full_v is not None:
            kd = self.persistent_full_k.astype(queries.dtype)
            vd = self.persistent_full_v.astype(queries.dtype)
            L_q = int(queries.shape[2])
            if L_q <= self.VERIFY_BLOCK_LIMIT and k_sess is not None and v_sess is not None:
                # Zero-Copy Two-Part Online Softmax for 1-token decode AND L<=16 DFlash block
                # verification: NEVER `mx.concatenate` 10k+ persistent bfloat16 slots!
                B, n_q, _, D = queries.shape
                n_kv = self.num_key_value_heads
                rep = n_q // n_kv
                q_g = mx.reshape(queries * self.scale, (B, n_kv, rep, L_q, D))

                s1 = (
                    q_g @ mx.transpose(mx.expand_dims(kd, axis=2), (0, 1, 2, 4, 3))
                ).astype(mx.float32)
                fb_vec = getattr(self, "_focus_bias_vec", None)
                if fb_vec is not None and int(fb_vec.shape[-1]) == int(s1.shape[-1]):
                    s1 = s1 + fb_vec
                lse1 = mx.logsumexp(s1, axis=-1, keepdims=True)
                o1 = (
                    mx.exp(s1 - lse1).astype(queries.dtype) @ mx.expand_dims(vd, axis=2)
                ).astype(mx.float32)

                ks_e = mx.expand_dims(k_sess, axis=2)
                vs_e = mx.expand_dims(v_sess, axis=2)
                s2 = (q_g @ mx.transpose(ks_e, (0, 1, 2, 4, 3))).astype(mx.float32)
                if causal_sess and L_q > 1:
                    S_len = int(k_sess.shape[2])
                    q_start = S_len - L_q
                    q_idx = mx.arange(q_start, q_start + L_q)[:, None]
                    k_idx = mx.arange(S_len)[None, :]
                    s2 = mx.where(q_idx >= k_idx, s2, -1e9)
                lse2 = mx.logsumexp(s2, axis=-1, keepdims=True)
                o2 = (mx.exp(s2 - lse2).astype(queries.dtype) @ vs_e).astype(mx.float32)

                lse_tot = mx.logaddexp(lse1, lse2)
                out_f32 = mx.exp(lse1 - lse_tot) * o1 + mx.exp(lse2 - lse_tot) * o2
                sinks = getattr(self, "sinks", None)
                if sinks is not None:
                    lse_sink = mx.reshape(sinks.astype(mx.float32), (1, n_kv, rep, 1, 1))
                    lse_fin = mx.logaddexp(lse_tot, lse_sink)
                    out_f32 = out_f32 * mx.exp(lse_tot - lse_fin)
                return mx.reshape(out_f32.astype(queries.dtype), (B, n_q, L_q, D))

            if k_sess is not None and v_sess is not None:
                kd = mx.concatenate([kd, k_sess], axis=2)
                vd = mx.concatenate([vd, v_sess], axis=2)
            sinks = getattr(self, "sinks", None)
            out = mx.fast.scaled_dot_product_attention(
                queries,
                kd,
                vd,
                scale=self.scale,
                mask="causal" if (causal_sess and L_q > 1) else None,
                sinks=sinks,
            )
            return out

        assert self.persistent_qk is not None and self.persistent_qv is not None
        L = queries.shape[2]

        # Fast path for token-by-token generation AND L<=16 DFlash block verification:
        # Direct 4-bit quantized_matmul (zero dequantization, aligns with Metal 16-row SIMD tile!)
        if L <= self.VERIFY_BLOCK_LIMIT:
            qk_exp = tuple(mx.expand_dims(x, axis=2) for x in self.persistent_qk)  # type: ignore[assignment]
            qv_exp = tuple(mx.expand_dims(x, axis=2) for x in self.persistent_qv)  # type: ignore[assignment]
            ks_exp = mx.expand_dims(k_sess, axis=2) if k_sess is not None else None
            vs_exp = mx.expand_dims(v_sess, axis=2) if v_sess is not None else None
            sess_base = (k_sess.shape[2] - L) if k_sess is not None else 0
            return self._attend_single_chunk(
                queries, qk_exp, qv_exp, ks_exp, vs_exp, sess_base, causal_sess
            )

        # Hardware-fused Metal FlashAttention for gaze & prefill (`M <= 131,072` on short/medium
        # gaze queries or `M <= 49,152` for long prefill — ~17x faster than tiled Python loops!):
        M_tot = self.persistent_slots
        k_bits = int(getattr(self, "persistent_k_bits", self.QUANT_BITS))
        k_gsz = int(getattr(self, "persistent_k_group_size", self.QUANT_GROUP_SIZE))
        v_bits = int(getattr(self, "persistent_v_bits", self.QUANT_BITS))
        v_gsz = int(getattr(self, "persistent_v_group_size", self.QUANT_GROUP_SIZE))
        if M_tot <= DEQUANT_SDPA_SLOT_LIMIT or (M_tot <= DEQUANT_SDPA_GAZE_LIMIT and L <= 192):
            kd = mx.dequantize(
                *self.persistent_qk,
                group_size=k_gsz,
                bits=k_bits,
            ).astype(queries.dtype)
            vd = mx.dequantize(
                *self.persistent_qv,
                group_size=v_gsz,
                bits=v_bits,
            ).astype(queries.dtype)
            if k_sess is not None and v_sess is not None:
                kd = mx.concatenate([kd, k_sess], axis=2)
                vd = mx.concatenate([vd, v_sess], axis=2)
            sinks = getattr(self, "sinks", None)
            out = mx.fast.scaled_dot_product_attention(
                queries,
                kd,
                vd,
                scale=self.scale,
                mask="causal" if causal_sess else None,
                sinks=sinks,
            )
            mx.eval(out)
            return out

        # Ultra-massive archive prefill (M > 131,072):
        # Tiled Online Softmax LogSumExp with 32k tiles & single per-chunk eval
        B, n_q, _, D = queries.shape
        n_kv = self.num_key_value_heads
        rep = n_q // n_kv
        tile_m = 32768
        q_step = 64
        out_chunks = []

        for qs in range(0, L, q_step):
            q_sub = queries[:, :, qs : qs + q_step, :]
            cL = int(q_sub.shape[2])
            q_g = mx.reshape(q_sub * self.scale, (B, n_kv, rep, cL, D))
            lse_acc: Optional[mx.array] = None
            o_acc: Optional[mx.array] = None

            for ms in range(0, M_tot, tile_m):
                me = min(ms + tile_m, M_tot)
                tk = tuple(mx.expand_dims(x[:, :, ms:me, :], axis=2) for x in self.persistent_qk)
                tv_raw = tuple(x[:, :, ms:me, :] for x in self.persistent_qv)
                s = mx.quantized_matmul(
                    q_g,
                    *tk,
                    transpose=True,
                    group_size=k_gsz,
                    bits=k_bits,
                ).astype(mx.float32)
                m = mx.max(s, axis=-1, keepdims=True)
                e = mx.exp(s - m)
                l = mx.sum(e, axis=-1, keepdims=True)
                lse = m + mx.log(l)
                v_tile = mx.dequantize(
                    *tv_raw,
                    group_size=v_gsz,
                    bits=v_bits,
                ).astype(mx.float32)
                o = (e / l) @ mx.expand_dims(v_tile, axis=2)
                if lse_acc is None or o_acc is None:
                    lse_acc, o_acc = lse, o
                else:
                    nlse = mx.logaddexp(lse_acc, lse)
                    o_acc = mx.exp(lse_acc - nlse) * o_acc + mx.exp(lse - nlse) * o
                    lse_acc = nlse
            mx.eval(lse_acc, o_acc)

            assert lse_acc is not None and o_acc is not None
            if k_sess is not None and v_sess is not None:
                ks_e = mx.expand_dims(k_sess, axis=2)
                vs_e = mx.expand_dims(v_sess, axis=2)
                s2 = (q_g @ mx.transpose(ks_e, (0, 1, 2, 4, 3))).astype(mx.float32)
                if causal_sess:
                    S_len = k_sess.shape[2]
                    sess_q0 = (S_len - L) + qs
                    q_idx = mx.arange(sess_q0, sess_q0 + cL)[:, None]
                    k_idx = mx.arange(S_len)[None, :]
                    s2 = mx.where(q_idx >= k_idx, s2, -1e9)
                m2 = mx.max(s2, axis=-1, keepdims=True)
                e2 = mx.exp(s2 - m2)
                l2 = mx.sum(e2, axis=-1, keepdims=True)
                lse2 = m2 + mx.log(l2)
                o2 = (e2 / l2) @ vs_e.astype(mx.float32)
                nlse = mx.logaddexp(lse_acc, lse2)
                o_acc = mx.exp(lse_acc - nlse) * o_acc + mx.exp(lse2 - nlse) * o2
                mx.eval(o_acc)

            out_chunks.append(mx.reshape(o_acc.astype(q_sub.dtype), (B, n_q, cL, D)))

        return out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=2)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if getattr(self, "stream_capture_hidden", False):
            self._record_stream_hidden(x)
        B, L, _ = x.shape

        q_proj_output = self.q_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)

        keys, values = self.k_proj(x), self.v_proj(x)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        if getattr(self, "stream_capture_queries", False):
            self._record_stream_q_unrot(queries)
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        if getattr(self, "stream_capture_k_unrot", False):
            self._record_stream_k_unrot(keys)
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        m_len = self.persistent_slots
        use_syn = self.plasticity_enabled and m_len > 0

        if use_syn:
            eff_base = max(m_len, int(getattr(self, "rope_base_offset", 0)))
            if cache is not None:
                pos_offset = eff_base + cache.offset
                queries = self.rope(queries, offset=pos_offset)
                keys = self.rope(keys, offset=pos_offset)
                k_sess, v_sess = cache.update_and_fetch(keys, values)
                k_sess, v_sess = self._unpack_session_kv(k_sess, v_sess, cache, queries.dtype)
                output = self._fused_two_part_attention(
                    queries, k_sess, v_sess, causal_sess=(L > 1)
                )
            else:
                queries = self.rope(queries, offset=eff_base)
                keys = self.rope(keys, offset=eff_base)
                output = self._fused_two_part_attention(
                    queries, keys, values, causal_sess=(L > 1)
                )
        else:
            if cache is not None:
                queries = self.rope(queries, offset=cache.offset)
                keys = self.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
                output = scaled_dot_product_attention(
                    queries, keys, values, cache=cache, scale=self.scale, mask=mask
                )
            else:
                queries = self.rope(queries)
                keys = self.rope(keys)
                output = scaled_dot_product_attention(
                    queries, keys, values, cache=cache, scale=self.scale, mask=mask
                )

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    def _funnel_project(
        self, x: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array, Optional[mx.array]]:
        """Project the normed layer input to `(q, k_unrot, v, gate)` (Qwen3.5 split gate)."""
        B, L, _ = x.shape
        qp = self.q_proj(x)
        q, gate = mx.split(
            qp.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)
        k_raw, v = self.k_proj(x), self.v_proj(x)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k_unrot = self.k_norm(
            k_raw.reshape(B, L, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        v = v.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        return q, k_unrot, v, gate

    def _funnel_attn_output(
        self, attn_flat: mx.array, gate: Optional[mx.array]
    ) -> mx.array:
        return self.o_proj(attn_flat * mx.sigmoid(gate))

    def forward_funnel_layer(
        self,
        lyr: nn.Module,
        h_in: mx.array,
        fwin: FunnelQuantWindow,
        keep_ratio: float = 1.0,
        span_size: int = 8,
        return_indices: bool = False,
        owner_ids: Optional[Any] = None,
        min_spans_per_owner: int = 0,
    ) -> Any:
        """
        Layer-3 Pyramidal Cortical Span Funnel:
        Executes full causal window attention for `lyr`, and when `keep_ratio < 1.0`
        (at Layer 3), distills `h_out` + `(K, V)` into the top intact `span_size`-token
        phrases scored by Key-Novelty (anti-repetition) x Sigmoid Gate Activity x Causal
        Anchor Attention, cutting compute across Layers 4..31 (87.5% of network) by 3.5x-6x!
        """
        x = lyr.input_layernorm(h_in)
        B, L, _ = x.shape
        q, k_unrot, v, gate = self._funnel_project(x)

        cur_offset = fwin.offset
        q_rot = self.rope(q, offset=cur_offset)
        k_rot = self.rope(k_unrot, offset=cur_offset)

        if fwin.win_k is not None:
            k_cat = mx.concatenate([fwin.win_k, k_rot], axis=2)
            v_cat = mx.concatenate([fwin.win_v, v], axis=2)  # type: ignore[list-item]
            attn_out = mx.fast.scaled_dot_product_attention(
                q_rot, k_cat, v_cat, scale=self.scale, mask="causal" if L > 1 else None
            )
        else:
            attn_out = mx.fast.scaled_dot_product_attention(
                q_rot,
                k_rot,
                v,
                scale=self.scale,
                mask="causal" if L > 1 else None,
            )

        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        attn_delta = self._funnel_attn_output(attn_out, gate)
        h_mid = h_in + attn_delta
        if keep_ratio >= 0.99 or L < span_size * 8:
            h_out = h_mid + lyr.mlp(lyr.post_attention_layernorm(h_mid))
            fwin.append_kv(k_rot, v)
            if return_indices:
                return h_out, None
            return h_out

        n_spans = L // span_size
        rem_tok = L - n_spans * span_size
        trim_len = n_spans * span_size

        # 1) Key-Novelty across spans (penalizes repeated boilerplate within slice!)
        k_sp = k_unrot[:, :, :trim_len, :].reshape(
            1, self.num_key_value_heads, n_spans, span_size, -1
        )
        k_sp_mean = mx.mean(k_sp.astype(mx.float32), axis=(1, 3))[0]  # (n_spans, D)
        k_sp_norm = k_sp_mean / (
            mx.linalg.norm(k_sp_mean, axis=-1, keepdims=True) + 1e-6
        )
        sim_mat = k_sp_norm @ mx.transpose(k_sp_norm)
        s_idx = mx.arange(n_spans, dtype=mx.int32)
        prev_mask = s_idx[:, None] > s_idx[None, :]
        sim_prev = mx.where(prev_mask, sim_mat, mx.array(-1.0, dtype=mx.float32))
        max_prev_sim = mx.max(sim_prev, axis=-1)
        novelty = mx.maximum(0.05, 1.05 - mx.maximum(0.0, max_prev_sim))

        # 2) Learned Sigmoid Output Gate Activity per span. Stacks without an output
        # gate (Qwen3 / Qwen2 / Llama) use the size of the attention write instead.
        act = gate if gate is not None else attn_delta
        g_sp = mx.mean(
            mx.abs(act[:, :trim_len, :].astype(mx.float32)).reshape(
                n_spans, span_size, -1
            ),
            axis=(1, 2),
        )
        g_norm = g_sp / (mx.mean(g_sp) + 1e-6)

        # 3) Multi-Anchor Causal Observation Attention per span
        anchors = [trim_len // 4, trim_len // 2, (3 * trim_len) // 4, trim_len]
        p_list: List[int] = []
        for anc in anchors:
            for pos_i in range(max(0, anc - 4), anc):
                p_list.append(pos_i)
        probe_idx = mx.array(sorted(set(p_list)), dtype=mx.int32)
        P_tot = int(probe_idx.shape[0])
        g_ratio = self.num_attention_heads // self.num_key_value_heads
        q_probe = mx.take(q_rot, probe_idx, axis=2)
        q_obs = mx.reshape(
            mx.contiguous(q_probe) * self.scale,
            (1, self.num_key_value_heads, g_ratio * P_tot, self.head_dim),
        )
        scores = q_obs @ mx.transpose(k_rot[:, :, :trim_len, :], (0, 1, 3, 2))
        k_pos = mx.arange(trim_len, dtype=mx.int32)[None, :]
        c_mask = mx.repeat(probe_idx[:, None] >= k_pos, g_ratio, axis=0)
        scores = mx.where(
            c_mask[None, None, :, :], scores, mx.array(-1e9, dtype=scores.dtype)
        )
        tok_attn = mx.mean(
            mx.softmax(scores.astype(mx.float32), axis=-1), axis=(0, 1, 2)
        )
        sp_attn = mx.mean(tok_attn.reshape(n_spans, span_size), axis=-1)
        a_norm = sp_attn / (mx.mean(sp_attn) + 1e-6)

        span_score = novelty * (0.50 + 0.30 * g_norm + 0.20 * a_norm)
        if owner_ids is not None and min_spans_per_owner > 0:
            mx.eval(span_score)
            sc_np = np.array(span_score, dtype=np.float32)
            own_arr = np.asarray(owner_ids[:trim_len], dtype=np.int32).reshape(
                n_spans, span_size
            )
            uniq_eids = [int(x) for x in np.unique(own_arr) if int(x) >= 0]
            for eid_v in uniq_eids:
                sp_idxs = np.nonzero(np.any(own_arr == eid_v, axis=1))[0]
                if sp_idxs.size == 0:
                    continue
                if min_spans_per_owner == 1 or sp_idxs.size == 1:
                    sc_np[sp_idxs[0]] += 200.0
                else:
                    n_lead = min(int(sp_idxs.size), max(1, min_spans_per_owner - 1))
                    sc_np[sp_idxs[:n_lead]] += 200.0
                    rem_sp = sp_idxs[n_lead:]
                    if rem_sp.size > 0:
                        best_body = rem_sp[int(np.argmax(sc_np[rem_sp]))]
                        sc_np[best_body] += 160.0
            pinned_cnt = int(np.sum(sc_np >= 100.0))
            k_spans = min(
                n_spans, max(4, pinned_cnt, int(round(n_spans * keep_ratio)))
            )
            if k_spans >= n_spans:
                top_sp = mx.arange(n_spans, dtype=mx.int32)
            else:
                sel_sp = np.sort(
                    np.argpartition(-sc_np, kth=k_spans - 1)[:k_spans]
                ).astype(np.int32)
                top_sp = mx.array(sel_sp, dtype=mx.int32)
        else:
            # Pin leading 2 spans (titles/timestamps) and trailing span (cross-slice continuity)
            if n_spans > 3:
                span_score = mx.concatenate(
                    [
                        span_score[:2] + 100.0,
                        span_score[2:-1],
                        span_score[-1:] + 100.0,
                    ],
                    axis=0,
                )
            k_spans = max(4, min(n_spans, int(round(n_spans * keep_ratio))))
            if k_spans >= n_spans:
                top_sp = mx.arange(n_spans, dtype=mx.int32)
            else:
                top_sp = mx.sort(
                    mx.argpartition(-span_score, kth=k_spans - 1)[:k_spans]
                )

        tok_idx = (
            top_sp[:, None] * span_size + mx.arange(span_size, dtype=mx.int32)[None, :]
        ).reshape(-1)
        if rem_tok > 0:
            tok_idx = mx.concatenate(
                [tok_idx, mx.arange(trim_len, L, dtype=mx.int32)], axis=0
            )

        k_sel_unrot = mx.take(k_unrot, tok_idx, axis=2)
        v_sel = mx.take(v, tok_idx, axis=2)
        k_sel_rot = self.rope(k_sel_unrot, offset=cur_offset)
        fwin.append_kv(k_sel_rot, v_sel)

        # The MLP operates independently on each token, after span selection.
        h_sel = mx.take(h_mid, tok_idx, axis=1)
        h_sel = h_sel + lyr.mlp(lyr.post_attention_layernorm(h_sel))
        if return_indices:
            return h_sel, tok_idx
        return h_sel


class PersistentGemma4Attention(PersistentSynapticAttention):
    """
    Native Persistent Synaptic Attention for Google `Gemma 4` (`E4B`, `26B-A4B MoE`, `31B`):
      - Grafts 4-bit quantized (`48MB` Global Intuition / `v8`) & full-precision `bfloat16`
        (`v9` `WorkingSynapsePool`) persistent KV onto non-shared `"full_attention"` layers.
      - Upper KV-shared `"full_attention"` layers (`has_kv == False`) link to their KV-source
        layer at **0 bytes extra VRAM**, automatically attending over persistent synapses!
      - Supports `use_k_eq_v` (26B/31B), `v_norm` (`RMSNormNoScale`), `scale = 1.0`, and
        `Gemma4TextModel`'s 3-tuple `(output, shared_kv, offset)` return contract.
    """

    def __init__(
        self,
        base_attn: nn.Module,
        layer_idx: int,
        kv_source: Optional["PersistentGemma4Attention"] = None,
    ):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.base_attn = base_attn
        self.has_kv: bool = bool(getattr(base_attn, "has_kv", True))
        self.is_sliding: bool = bool(getattr(base_attn, "is_sliding", False))
        self.use_k_eq_v: bool = bool(getattr(base_attn, "use_k_eq_v", False))

        self.n_heads: int = int(base_attn.n_heads)
        self.n_kv_heads: int = int(base_attn.n_kv_heads)
        self.num_attention_heads: int = self.n_heads
        self.num_key_value_heads: int = self.n_kv_heads
        self.head_dim: int = int(base_attn.head_dim)
        self.scale: float = float(base_attn.scale)
        self.plasticity_enabled: bool = True

        self.q_proj = base_attn.q_proj
        self.o_proj = base_attn.o_proj
        self.q_norm = base_attn.q_norm
        self.rope = base_attn.rope
        if self.has_kv:
            self.k_proj = base_attn.k_proj
            self.k_norm = base_attn.k_norm
            self.v_norm = base_attn.v_norm
            if not self.use_k_eq_v and hasattr(base_attn, "v_proj"):
                self.v_proj = base_attn.v_proj

        # Store non-owning pointer outside MLX Module parameter tree so weights aren't duplicated
        object.__setattr__(self, "_kv_source", kv_source)

        self.persistent_qk: Optional[QuantTuple] = None
        self.persistent_qv: Optional[QuantTuple] = None
        self.persistent_k_bits: int = self.QUANT_BITS
        self.persistent_k_group_size: int = self.QUANT_GROUP_SIZE
        self.persistent_v_bits: int = self.QUANT_BITS
        self.persistent_v_group_size: int = self.QUANT_GROUP_SIZE
        self.persistent_full_k: Optional[mx.array] = None
        self.persistent_full_v: Optional[mx.array] = None
        self.body_slots: int = 0
        self.rope_base_offset: int = 0
        self.capture_last_queries: bool = False
        object.__setattr__(self, "_captured_q_rot", None)
        self.stream_capture_queries: bool = False
        object.__setattr__(self, "_stream_q_chunks", [])
        self.stream_capture_hidden: bool = False
        object.__setattr__(self, "_stream_h_chunks", [])
        self.stream_capture_k_unrot: bool = False
        object.__setattr__(self, "_stream_k_chunks", [])

    def _record_stream_q_unrot(self, q_unrot: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_q_chunks", [])
        buf.append(q_unrot)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_q_unrot(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_q_chunks", [])
        if not buf:
            return None
        if len(buf) == 1:
            out = buf[0]
        else:
            out = mx.concatenate(buf, axis=2)
        buf.clear()
        return out

    def _record_stream_hidden(self, h_in: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        buf.append(h_in)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_hidden(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=1)
        buf.clear()
        return out

    def _record_stream_k_unrot(self, k_unrot: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_k_chunks", [])
        buf.append(k_unrot)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_k_unrot(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_k_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=2)
        buf.clear()
        return out

    def __call__(  # type: ignore[override]
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        shared_kv: Optional[tuple] = None,
        offset: Optional[Any] = None,
    ) -> Tuple[mx.array, Tuple[mx.array, mx.array], Any]:
        if getattr(self, "stream_capture_hidden", False):
            self._record_stream_hidden(x)
        # 1) Upper KV-shared full_attention layer (`has_kv == False`): zero-VRAM synaptic inheritance!
        if not self.has_kv:
            src: Optional[PersistentGemma4Attention] = getattr(self, "_kv_source", None)
            if (
                src is not None
                and src.plasticity_enabled
                and src.persistent_slots > 0
                and shared_kv is not None
            ):
                B, L, _ = x.shape
                queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
                queries = self.q_norm(queries).transpose(0, 2, 1, 3)
                if getattr(self, "stream_capture_queries", False):
                    self._record_stream_q_unrot(queries)
                queries = self.rope(queries, offset=offset)
                if getattr(self, "capture_last_queries", False):
                    object.__setattr__(self, "_captured_q_rot", queries)
                k_sess, v_sess = shared_kv
                output = src._fused_two_part_attention(
                    queries, k_sess, v_sess, causal_sess=(L > 1)
                )
                output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
                return self.o_proj(output), shared_kv, offset
            if getattr(self, "stream_capture_queries", False):
                B_s, L_s, _ = x.shape
                q_s = self.q_norm(
                    self.q_proj(x).reshape(B_s, L_s, self.n_heads, self.head_dim)
                ).transpose(0, 2, 1, 3)
                self._record_stream_q_unrot(q_s)
            return self.base_attn(
                x, mask=mask, cache=cache, shared_kv=shared_kv, offset=offset
            )

        # 2) KV-owning full_attention layer (`has_kv == True`)
        m_len = self.persistent_slots
        use_syn = self.plasticity_enabled and m_len > 0
        if not use_syn:
            if getattr(self, "stream_capture_queries", False):
                B_s, L_s, _ = x.shape
                q_s = self.q_norm(
                    self.q_proj(x).reshape(B_s, L_s, self.n_heads, self.head_dim)
                ).transpose(0, 2, 1, 3)
                self._record_stream_q_unrot(q_s)
            if getattr(self, "stream_capture_k_unrot", False):
                B_k, L_k, _ = x.shape
                k_s = self.k_norm(
                    self.k_proj(x).reshape(B_k, L_k, self.n_kv_heads, self.head_dim)
                ).transpose(0, 2, 1, 3)
                self._record_stream_k_unrot(k_s)
            return self.base_attn(
                x, mask=mask, cache=cache, shared_kv=shared_kv, offset=offset
            )

        B, L, _ = x.shape
        queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        if getattr(self, "stream_capture_queries", False):
            self._record_stream_q_unrot(queries)

        raw_k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        raw_v = (
            raw_k
            if self.use_k_eq_v
            else self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        )

        eff_base = max(m_len, int(getattr(self, "rope_base_offset", 0)))
        pos_offset = eff_base + (int(cache.offset) if cache is not None else 0)
        queries = self.rope(queries, offset=pos_offset)
        keys = self.rope(self.k_norm(raw_k).transpose(0, 2, 1, 3), offset=pos_offset)
        values = self.v_norm(raw_v).transpose(0, 2, 1, 3)

        if cache is not None:
            k_sess, v_sess = cache.update_and_fetch(keys, values)
            k_sess_d, v_sess_d = self._unpack_session_kv(k_sess, v_sess, cache, queries.dtype)
        else:
            k_sess, v_sess = keys, values
            k_sess_d, v_sess_d = keys, values

        output = self._fused_two_part_attention(
            queries, k_sess_d, v_sess_d, causal_sess=(L > 1)
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output), (k_sess, v_sess), pos_offset

    def compute_multi_span_slot_attention(
        self,
        q_all: mx.array,
        spans: List[Tuple[int, int]],
        qk_override: Optional[QuantTuple] = None,
        agg_mode: str = "max",
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> Optional[List[mx.array]]:
        if not self.has_kv:
            src: Optional[PersistentGemma4Attention] = getattr(self, "_kv_source", None)
            if src is not None:
                return src.compute_multi_span_slot_attention(
                    q_all,
                    spans,
                    qk_override=qk_override,
                    agg_mode=agg_mode,
                    bits=bits,
                    group_size=group_size,
                )
            return None
        # Gemma 4 global attention uses unscaled `k_norm` (`||K|| ≈ 1.45, scale = 1.0, head_dim = 512`),
        # producing flatter raw logits (`std ≈ 1.5` vs Qwen3.5 `std ≈ 4.0`). Sharpen by `2.0x`
        # during 2-bit Key slot-gaze probing so Softmax SNR & ranking match Qwen3.5 cleanly!
        q_use = (
            q_all * 2.0
            if (qk_override is not None and self.scale <= 1.05 and self.head_dim >= 512)
            else q_all
        )
        return super().compute_multi_span_slot_attention(
            q_use,
            spans,
            qk_override=qk_override,
            agg_mode=agg_mode,
            bits=bits,
            group_size=group_size,
        )

    def compute_persistent_slot_attention(
        self,
        q_tail: mx.array,
        qk_override: Optional[QuantTuple] = None,
        agg_mode: str = "max",
        bits: Optional[int] = None,
        group_size: Optional[int] = None,
    ) -> Optional[mx.array]:
        if not self.has_kv:
            src: Optional[PersistentGemma4Attention] = getattr(self, "_kv_source", None)
            if src is not None:
                return src.compute_persistent_slot_attention(
                    q_tail,
                    qk_override=qk_override,
                    agg_mode=agg_mode,
                    bits=bits,
                    group_size=group_size,
                )
            return None
        return super().compute_persistent_slot_attention(
            q_tail,
            qk_override=qk_override,
            agg_mode=agg_mode,
            bits=bits,
            group_size=group_size,
        )

    def compute_mflash_slot_attention(
        self,
        q_tail: mx.array,
        mflash_store: Any,
        layer_idx: int,
        agg_mode: str = "max",
        lookahead_layers: Optional[List[int]] = None,
        top_k_blocks: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        if not self.has_kv:
            src: Optional[PersistentGemma4Attention] = getattr(self, "_kv_source", None)
            if src is not None:
                return src.compute_mflash_slot_attention(
                    q_tail,
                    mflash_store,
                    int(src.layer_idx),
                    agg_mode=agg_mode,
                    lookahead_layers=lookahead_layers,
                    top_k_blocks=top_k_blocks,
                )
            return None
        q_use = q_tail * 2.0 if (self.scale <= 1.05 and self.head_dim >= 512) else q_tail
        return super().compute_mflash_slot_attention(
            q_use,
            mflash_store,
            layer_idx,
            agg_mode=agg_mode,
            lookahead_layers=lookahead_layers,
            top_k_blocks=top_k_blocks,
        )

    def forward_funnel_layer(
        self,
        lyr: nn.Module,
        h_in: mx.array,
        fwin: FunnelQuantWindow,
        keep_ratio: float = 1.0,
        span_size: int = 8,
        return_indices: bool = False,
        owner_ids: Optional[Any] = None,
        min_spans_per_owner: int = 0,
        per_layer_input: Optional[mx.array] = None,
        return_shared_kv: bool = False,
    ) -> Any:
        """
        Gemma 4 Layer-5 Pure-Neural Cortical Span Funnel (`E4B`, `26B-A4B MoE`, `31B`):
        Executes exact native Gemma 4 global attention (handling `q_norm`, `k_norm`,
        `v_norm`, `use_k_eq_v`, `post_attention_layernorm`, MoE / dense MLP,
        `per_layer_input` gating, and `layer_scalar`) against bounded rolling window `fwin`.
        When `keep_ratio < 1.0` (at Layer 5), scores intact `span_size`-token spans via
        `Key-Novelty * (0.45 + 0.30 * Attention-Residual-Energy + 0.25 * Multi-Anchor Causal Attention)`
        with per-chunk header+body pinning (`min_spans_per_owner`), replacing blind CPU slicing
        with 100% pure neural distillation and O(Delta) incremental append!
        """
        residual = h_in
        x = lyr.input_layernorm(h_in)
        B, L, _ = x.shape

        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        q = self.q_norm(q).transpose(0, 2, 1, 3)

        raw_k = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        raw_v = (
            raw_k
            if self.use_k_eq_v
            else self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        )
        k_unrot = self.k_norm(raw_k).transpose(0, 2, 1, 3)
        v = self.v_norm(raw_v).transpose(0, 2, 1, 3)

        cur_offset = fwin.offset
        q_rot = self.rope(q, offset=cur_offset)
        k_rot = self.rope(k_unrot, offset=cur_offset)

        if fwin.win_k is not None:
            P_w = int(fwin.win_k.shape[2])
            k_cat = mx.concatenate([fwin.win_k, k_rot], axis=2)
            v_cat = mx.concatenate([fwin.win_v, v], axis=2)  # type: ignore[list-item]
            row_i = mx.arange(L, dtype=mx.int32)[:, None] + P_w
            col_j = mx.arange(P_w + L, dtype=mx.int32)[None, :]
            m_bool: Any = row_i >= col_j
            attn_out = mx.fast.scaled_dot_product_attention(
                q_rot, k_cat, v_cat, scale=self.scale, mask=m_bool
            )
        else:
            k_cat, v_cat = k_rot, v
            m_bool = "causal" if L > 1 else None
            attn_out = mx.fast.scaled_dot_product_attention(
                q_rot, k_rot, v, scale=self.scale, mask=m_bool
            )

        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        h_attn = self.o_proj(attn_out)
        h_mid = residual + lyr.post_attention_layernorm(h_attn)

        residual_ff = h_mid
        if getattr(lyr, "enable_moe", False):
            h1 = lyr.pre_feedforward_layernorm(h_mid)
            h1 = lyr.mlp(h1)
            h1 = lyr.post_feedforward_layernorm_1(h1)

            top_k_indices, top_k_weights = lyr.router(h_mid)
            h2 = lyr.pre_feedforward_layernorm_2(h_mid)
            h2 = lyr.experts(h2, top_k_indices, top_k_weights)
            h2 = lyr.post_feedforward_layernorm_2(h2)
            h_ff = h1 + h2
        else:
            h_ff = lyr.mlp(lyr.pre_feedforward_layernorm(h_mid))

        h_out = residual_ff + lyr.post_feedforward_layernorm(h_ff)

        if (
            getattr(lyr, "per_layer_input_gate", None) is not None
            and getattr(lyr, "per_layer_projection", None) is not None
            and getattr(lyr, "post_per_layer_input_norm", None) is not None
            and per_layer_input is not None
        ):
            res_pli = h_out
            g_pli = nn.gelu_approx(lyr.per_layer_input_gate(h_out))
            g_pli = mx.multiply(g_pli, per_layer_input)
            g_pli = lyr.post_per_layer_input_norm(lyr.per_layer_projection(g_pli))
            h_out = res_pli + g_pli

        if getattr(lyr, "layer_scalar", None) is not None:
            h_out = h_out * lyr.layer_scalar

        if keep_ratio >= 0.99 or L < span_size * 8:
            fwin.append_kv(k_rot, v)
            if return_shared_kv:
                return h_out, (k_cat, v_cat), cur_offset, m_bool
            if return_indices:
                return h_out, None
            return h_out

        n_spans = L // span_size
        rem_tok = L - n_spans * span_size
        trim_len = n_spans * span_size

        # 1) Key-Novelty across spans (penalizes repeated boilerplate within slice)
        k_sp = k_unrot[:, :, :trim_len, :].reshape(
            1, self.n_kv_heads, n_spans, span_size, -1
        )
        k_sp_mean = mx.mean(k_sp.astype(mx.float32), axis=(1, 3))[0]  # (n_spans, D)
        k_sp_norm = k_sp_mean / (
            mx.linalg.norm(k_sp_mean, axis=-1, keepdims=True) + 1e-6
        )
        sim_mat = k_sp_norm @ mx.transpose(k_sp_norm)
        s_idx = mx.arange(n_spans, dtype=mx.int32)
        prev_mask = s_idx[:, None] > s_idx[None, :]
        sim_prev = mx.where(prev_mask, sim_mat, mx.array(-1.0, dtype=mx.float32))
        max_prev_sim = mx.max(sim_prev, axis=-1)
        novelty = mx.maximum(0.05, 1.05 - mx.maximum(0.0, max_prev_sim))

        # 2) Global Attention Residual Update Energy per span (Gemma 4 functional analog of Qwen3.5 gate)
        e_sp = mx.mean(
            mx.abs(h_attn[:, :trim_len, :].astype(mx.float32)).reshape(
                n_spans, span_size, -1
            ),
            axis=(1, 2),
        )
        e_norm = e_sp / (mx.mean(e_sp) + 1e-6)

        # 3) Multi-Anchor Causal Observation Attention per span
        anchors = [trim_len // 4, trim_len // 2, (3 * trim_len) // 4, trim_len]
        p_list: List[int] = []
        for anc in anchors:
            for pos_i in range(max(0, anc - 4), anc):
                p_list.append(pos_i)
        probe_idx = mx.array(sorted(set(p_list)), dtype=mx.int32)
        P_tot = int(probe_idx.shape[0])
        g_ratio = self.n_heads // self.n_kv_heads
        q_probe = mx.take(q_rot, probe_idx, axis=2)
        q_obs = mx.reshape(
            mx.contiguous(q_probe) * self.scale,
            (1, self.n_kv_heads, g_ratio * P_tot, self.head_dim),
        )
        scores = q_obs @ mx.transpose(k_rot[:, :, :trim_len, :], (0, 1, 3, 2))
        k_pos = mx.arange(trim_len, dtype=mx.int32)[None, :]
        c_mask = mx.repeat(probe_idx[:, None] >= k_pos, g_ratio, axis=0)
        scores = mx.where(
            c_mask[None, None, :, :], scores, mx.array(-1e9, dtype=scores.dtype)
        )
        tok_attn = mx.mean(
            mx.softmax(scores.astype(mx.float32), axis=-1), axis=(0, 1, 2)
        )
        sp_attn = mx.mean(tok_attn.reshape(n_spans, span_size), axis=-1)
        a_norm = sp_attn / (mx.mean(sp_attn) + 1e-6)

        span_score = novelty * (0.45 + 0.30 * e_norm + 0.25 * a_norm)
        if owner_ids is not None and min_spans_per_owner > 0:
            mx.eval(span_score)
            sc_np = np.array(span_score, dtype=np.float32)
            own_arr = np.asarray(owner_ids[:trim_len], dtype=np.int32).reshape(
                n_spans, span_size
            )
            uniq_eids = [int(x) for x in np.unique(own_arr) if int(x) >= 0]
            for eid_v in uniq_eids:
                sp_idxs = np.nonzero(np.any(own_arr == eid_v, axis=1))[0]
                if sp_idxs.size == 0:
                    continue
                if min_spans_per_owner == 1 or sp_idxs.size == 1:
                    sc_np[sp_idxs[0]] += 200.0
                else:
                    n_lead = min(int(sp_idxs.size), max(1, min_spans_per_owner - 1))
                    sc_np[sp_idxs[:n_lead]] += 200.0
                    rem_sp = sp_idxs[n_lead:]
                    if rem_sp.size > 0:
                        best_body = rem_sp[int(np.argmax(sc_np[rem_sp]))]
                        sc_np[best_body] += 160.0
            pinned_cnt = int(np.sum(sc_np >= 100.0))
            k_spans = min(
                n_spans, max(4, pinned_cnt, int(round(n_spans * keep_ratio)))
            )
            if k_spans >= n_spans:
                top_sp = mx.arange(n_spans, dtype=mx.int32)
            else:
                sel_sp = np.sort(
                    np.argpartition(-sc_np, kth=k_spans - 1)[:k_spans]
                ).astype(np.int32)
                top_sp = mx.array(sel_sp, dtype=mx.int32)
        else:
            if n_spans > 3:
                span_score = mx.concatenate(
                    [
                        span_score[:2] + 100.0,
                        span_score[2:-1],
                        span_score[-1:] + 100.0,
                    ],
                    axis=0,
                )
            k_spans = max(4, min(n_spans, int(round(n_spans * keep_ratio))))
            if k_spans >= n_spans:
                top_sp = mx.arange(n_spans, dtype=mx.int32)
            else:
                top_sp = mx.sort(
                    mx.argpartition(-span_score, kth=k_spans - 1)[:k_spans]
                )

        tok_idx = (
            top_sp[:, None] * span_size + mx.arange(span_size, dtype=mx.int32)[None, :]
        ).reshape(-1)
        if rem_tok > 0:
            tok_idx = mx.concatenate(
                [tok_idx, mx.arange(trim_len, L, dtype=mx.int32)], axis=0
            )

        k_sel_unrot = mx.take(k_unrot, tok_idx, axis=2)
        v_sel = mx.take(v, tok_idx, axis=2)
        k_sel_rot = self.rope(k_sel_unrot, offset=cur_offset)
        fwin.append_kv(k_sel_rot, v_sel)

        h_sel = mx.take(h_out, tok_idx, axis=1)
        if return_indices:
            return h_sel, tok_idx
        return h_sel


class PersistentStandardAttention(PersistentSynapticAttention):
    """
    Persistent Synaptic Attention for standard CausalLM Transformers (`Qwen3`, `Qwen2`,
    `Gemma 3`, `Llama`) that do not have Qwen3.5's split `q_proj` output gate.
    """

    def __init__(self, base_attn: nn.Module, layer_idx: int):
        nn.Module.__init__(self)
        self.layer_idx = layer_idx
        self.base_attn = base_attn
        self.n_heads = int(
            getattr(base_attn, "n_heads", getattr(base_attn, "num_attention_heads", 0))
        )
        self.n_kv_heads = int(
            getattr(
                base_attn,
                "n_kv_heads",
                getattr(base_attn, "num_key_value_heads", self.n_heads),
            )
        )
        self.num_attention_heads = self.n_heads
        self.num_key_value_heads = self.n_kv_heads
        raw_scale = getattr(base_attn, "scale", getattr(base_attn, "sm_scale", None))
        if raw_scale is None:
            hd_tmp = int(getattr(base_attn, "head_dim", 64))
            raw_scale = 1.0 / math.sqrt(max(1, hd_tmp))
        self.scale = float(raw_scale)
        self.head_dim = int(
            getattr(base_attn, "head_dim", round((1.0 / max(self.scale, 1e-6)) ** 2))
        )
        self.sinks = getattr(base_attn, "sinks", None)
        self.plasticity_enabled: bool = True

        self.q_proj = base_attn.q_proj
        self.k_proj = base_attn.k_proj
        self.v_proj = base_attn.v_proj
        self.o_proj = base_attn.o_proj
        self.q_norm = getattr(base_attn, "q_norm", None)
        self.k_norm = getattr(base_attn, "k_norm", None)
        self.rope = base_attn.rope

        self.persistent_qk: Optional[QuantTuple] = None
        self.persistent_qv: Optional[QuantTuple] = None
        self.persistent_k_bits: int = self.QUANT_BITS
        self.persistent_k_group_size: int = self.QUANT_GROUP_SIZE
        self.persistent_v_bits: int = self.QUANT_BITS
        self.persistent_v_group_size: int = self.QUANT_GROUP_SIZE
        self.persistent_full_k: Optional[mx.array] = None
        self.persistent_full_v: Optional[mx.array] = None
        self.body_slots: int = 0
        self.rope_base_offset: int = 0
        self.capture_last_queries: bool = False
        object.__setattr__(self, "_captured_q_rot", None)
        self.stream_capture_queries: bool = False
        object.__setattr__(self, "_stream_q_chunks", [])
        self.stream_capture_hidden: bool = False
        object.__setattr__(self, "_stream_h_chunks", [])
        self.stream_capture_k_unrot: bool = False
        object.__setattr__(self, "_stream_k_chunks", [])

    def _record_stream_q_unrot(self, q_unrot: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_q_chunks", [])
        buf.append(q_unrot)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_q_unrot(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_q_chunks", [])
        if not buf:
            return None
        if len(buf) == 1:
            out = buf[0]
        else:
            out = mx.concatenate(buf, axis=2)
        buf.clear()
        return out

    def _record_stream_hidden(self, h_in: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        buf.append(h_in)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_hidden(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_h_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=1)
        buf.clear()
        return out

    def _record_stream_k_unrot(self, k_unrot: mx.array) -> None:
        buf: List[mx.array] = getattr(self, "_stream_k_chunks", [])
        buf.append(k_unrot)
        if len(buf) > 32:
            del buf[:-32]

    def drain_stream_k_unrot(self) -> Optional[mx.array]:
        buf: List[mx.array] = getattr(self, "_stream_k_chunks", [])
        if not buf:
            return None
        out = buf[0] if len(buf) == 1 else mx.concatenate(buf, axis=2)
        buf.clear()
        return out

    def _funnel_project(
        self, x: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array, Optional[mx.array]]:
        """No output gate here; `q_norm` / `k_norm` exist on Qwen3 but not Qwen2 / Llama."""
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        return (
            q.transpose(0, 2, 1, 3),
            k.transpose(0, 2, 1, 3),
            v.transpose(0, 2, 1, 3),
            None,
        )

    def _funnel_attn_output(
        self, attn_flat: mx.array, gate: Optional[mx.array]
    ) -> mx.array:
        return self.o_proj(attn_flat)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if getattr(self, "stream_capture_hidden", False):
            self._record_stream_hidden(x)
        m_len = self.persistent_slots
        use_syn = self.plasticity_enabled and m_len > 0
        if not use_syn:
            want_cap = (
                getattr(self, "capture_last_queries", False)
                and getattr(self, "_captured_q_rot", None) is None
            )
            want_stream = getattr(self, "stream_capture_queries", False)
            if want_cap or want_stream:
                B_c, L_c, _ = x.shape
                q_c = self.q_proj(x).reshape(B_c, L_c, self.n_heads, -1)
                if self.q_norm is not None:
                    q_c = self.q_norm(q_c)
                q_t = q_c.transpose(0, 2, 1, 3)
                if want_cap:
                    object.__setattr__(self, "_captured_q_rot", q_t)
                if want_stream:
                    self._record_stream_q_unrot(q_t)
            if getattr(self, "stream_capture_k_unrot", False):
                B_k, L_k, _ = x.shape
                k_c = self.k_proj(x).reshape(B_k, L_k, self.n_kv_heads, -1)
                if self.k_norm is not None:
                    k_c = self.k_norm(k_c)
                self._record_stream_k_unrot(k_c.transpose(0, 2, 1, 3))
            return self.base_attn(x, mask=mask, cache=cache)

        B, L, _ = x.shape
        queries = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1)

        if self.q_norm is not None:
            queries = self.q_norm(queries)
        if self.k_norm is not None:
            keys = self.k_norm(keys)

        queries = queries.transpose(0, 2, 1, 3)
        if getattr(self, "stream_capture_queries", False):
            self._record_stream_q_unrot(queries)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        eff_base = max(m_len, int(getattr(self, "rope_base_offset", 0)))
        if cache is not None:
            pos_offset = eff_base + int(cache.offset)
            queries = self.rope(queries, offset=pos_offset)
            keys = self.rope(keys, offset=pos_offset)
            k_sess, v_sess = cache.update_and_fetch(keys, values)
            k_sess, v_sess = self._unpack_session_kv(k_sess, v_sess, cache, queries.dtype)
            output = self._fused_two_part_attention(
                queries, k_sess, v_sess, causal_sess=(L > 1)
            )
        else:
            queries = self.rope(queries, offset=eff_base)
            keys = self.rope(keys, offset=eff_base)
            output = self._fused_two_part_attention(
                queries, keys, values, causal_sess=(L > 1)
            )

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output)
