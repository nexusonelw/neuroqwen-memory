"""
Mini-MFlashKV: 16-Token Block-Compressed Key Index + 4 KiB-Aligned SSD Cold KV Paging.

Inspired by MiniMax M4's MSA2 (16-token block-sparse indexing) and MFlashKV
(4 KiB NVMe page-aligned SSD KV offloading with lookahead async prefetch):

  - Tier 1 (Hot in RAM): 16-token block-compressed quantized Key summaries across
    the semantic gaze layers (~16x–40x smaller than full per-token K/V).
  - Tier 2 (Cold on SSD): 100% lossless full-token quantized Keys stored in a
    4 KiB page-aligned binary file (`mflash_cold_kv.bin`), one contiguous record
    per 16-token block to eliminate read amplification.
  - Two-Stage Coarse-to-Fine Gaze:
      1) Stage 1 scores all `N_blk` 16-token blocks in RAM (~1–3 ms), selecting
         Top-K candidate blocks AND computing the exact background LogSumExp tail
         `lse_bg` so Stage-2 probabilities match full-slot Softmax calibration.
      2) Lookahead async prefetch schedules background `os.pread` I/O for upcoming
         gaze layers into a bounded LRU hot-page cache.
      3) Stage 2 fetches only the Top-K exact per-token quantized Key pages from
         SSD and runs exact quantized matmul + LogSumExp-calibrated Softmax.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from .index_storage import load_index, save_index
from .platform_compat import atomic_replace

QuantTuple = Tuple[mx.array, mx.array, mx.array]

MFLASH_BLOCK_TOKENS: int = 16
MFLASH_PAGE_ALIGN: int = 4096
MFLASH_FORMAT_VER: int = 1
MFLASH_COLD_BIN_NAME: str = "mflash_cold_kv.bin"
MFLASH_COLD_META_NAME: str = "mflash_cold_kv.json"
MFLASH_BLOCK_IDX_NAME: str = "mflash_block_idx.safetensors"
MFLASH_HOT_META_NAME: str = "mflash_hot_meta.safetensors"

_STR_TO_MX_DTYPE: Dict[str, mx.Dtype] = {
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
    "float32": mx.float32,
}
_MX_TO_STR_DTYPE: Dict[str, str] = {
    str(mx.bfloat16): "bfloat16",
    str(mx.float16): "float16",
    str(mx.float32): "float32",
}


def _align_up(n: int, align: int = MFLASH_PAGE_ALIGN) -> int:
    return ((int(n) + align - 1) // align) * align


def _resolve_block_idx_quant(head_dim: int, n_kv: int) -> Tuple[int, int]:
    """Choose compact high-SNR quantization for the hot 16-token block summaries."""
    gsz = 64 if (head_dim >= 64 and head_dim % 64 == 0) else (32 if head_dim % 32 == 0 else 64)
    # 4-bit block summaries stay ~73 MB for 508k tokens on Qwen3.5 (n_kv*D=1024);
    # for wide-head models like Gemma-4-12B/31B (n_kv*D=4096), use 2-bit (~160 MB vs 4 GB).
    bits = 2 if (int(n_kv) * int(head_dim) > 2048) else 4
    return bits, gsz


def build_block_summary_quant(
    qk: QuantTuple,
    total_slots: int,
    kv_bits: int,
    kv_group_size: int,
    head_dim: int,
    block_tokens: int = MFLASH_BLOCK_TOKENS,
) -> Tuple[QuantTuple, int, int]:
    """
    Build a 16-token block-compressed quantized Key tensor `(1, n_kv, N_blk, D)`
    in bounded-VRAM chunks (never dequantizing all slots at once).
    Returns `(block_qk, blk_bits, blk_gsz)`.
    """
    kw, ks, kb = qk
    n_kv = int(kw.shape[1])
    M = int(total_slots)
    n_blk = max(1, (M + block_tokens - 1) // block_tokens)
    blk_bits, blk_gsz = _resolve_block_idx_quant(head_dim, n_kv)

    chunk_blks = 2048  # 32,768 tokens per chunk -> bounded transient VRAM
    kw_parts: List[mx.array] = []
    ks_parts: List[mx.array] = []
    kb_parts: List[mx.array] = []

    for b0 in range(0, n_blk, chunk_blks):
        b1 = min(b0 + chunk_blks, n_blk)
        s0 = b0 * block_tokens
        s1 = min(b1 * block_tokens, M)
        sub_q = (kw[:, :, s0:s1, :], ks[:, :, s0:s1, :], kb[:, :, s0:s1, :])
        dq = mx.dequantize(*sub_q, group_size=int(kv_group_size), bits=int(kv_bits)).astype(
            mx.float32
        )
        cur_n = b1 - b0
        need_toks = cur_n * block_tokens
        got_toks = int(dq.shape[2])
        if got_toks < need_toks:
            pad = mx.zeros((1, n_kv, need_toks - got_toks, int(dq.shape[3])), dtype=mx.float32)
            dq = mx.concatenate([dq, pad], axis=2)
            # Adjust mean denominator on the single trailing partial block
            dq_r = dq.reshape(1, n_kv, cur_n, block_tokens, int(dq.shape[3]))
            valid_last = got_toks - (cur_n - 1) * block_tokens
            if cur_n > 1:
                head_m = mx.mean(dq_r[:, :, :-1, :, :], axis=3)
                tail_m = mx.sum(dq_r[:, :, -1:, :, :], axis=3) / float(max(1, valid_last))
                blk_m = mx.concatenate([head_m, tail_m], axis=2)
            else:
                blk_m = mx.sum(dq_r, axis=3) / float(max(1, valid_last))
        else:
            blk_m = mx.mean(
                dq.reshape(1, n_kv, cur_n, block_tokens, int(dq.shape[3])), axis=3
            )
        q_blk = mx.quantize(
            blk_m.astype(mx.bfloat16), group_size=blk_gsz, bits=blk_bits
        )
        mx.eval(*q_blk)
        kw_parts.append(q_blk[0])
        ks_parts.append(q_blk[1])
        kb_parts.append(q_blk[2])

    if len(kw_parts) == 1:
        out_qk: QuantTuple = (
            mx.contiguous(kw_parts[0]),
            mx.contiguous(ks_parts[0]),
            mx.contiguous(kb_parts[0]),
        )
    else:
        out_qk = (
            mx.contiguous(mx.concatenate(kw_parts, axis=2)),
            mx.contiguous(mx.concatenate(ks_parts, axis=2)),
            mx.contiguous(mx.concatenate(kb_parts, axis=2)),
        )
    mx.eval(*out_qk)
    return out_qk, blk_bits, blk_gsz


class MFlashKVStore:
    """
    Two-tier RAM+SSD Key Store for zero-drop million-token lobes:
      - Hot RAM: 16-token block-compressed quantized Key index (`block_qk`) + bounded LRU page cache.
      - Cold SSD: 4 KiB page-aligned binary file (`mflash_cold_kv.bin`) accessed via parallel `os.pread`.
    """

    def __init__(
        self,
        lobe_dir: Path,
        meta: Dict[str, Any],
        block_qk: Dict[int, QuantTuple],
        *,
        max_lru_bytes: int = 64 * 1024 * 1024,
        io_workers: int = 4,
    ) -> None:
        self.lobe_dir: Path = Path(lobe_dir)
        self.bin_path: Path = self.lobe_dir / MFLASH_COLD_BIN_NAME
        self.meta: Dict[str, Any] = dict(meta)
        self.total_slots: int = int(meta["total_slots"])
        self.block_tokens: int = int(meta.get("block_tokens", MFLASH_BLOCK_TOKENS))
        self.n_blocks: int = int(meta["n_blocks"])
        self.kv_bits: int = int(meta["kv_bits"])
        self.kv_group_size: int = int(meta["kv_group_size"])
        self.source_sig: str = str(meta.get("source_sig", ""))
        self.layers_meta: Dict[int, Dict[str, Any]] = {
            int(k): v for k, v in (meta.get("layers") or {}).items()
        }
        self.block_qk: Dict[int, QuantTuple] = dict(block_qk)
        self.max_lru_bytes: int = max(4 * 1024 * 1024, int(max_lru_bytes))

        self._lock = threading.Lock()
        self._fd: Optional[int] = os.open(str(self.bin_path), os.O_RDONLY)
        self._lru: "OrderedDict[Tuple[int, int], bytes]" = OrderedDict()
        self._lru_bytes: int = 0
        self._io_pool = ThreadPoolExecutor(max_workers=max(1, int(io_workers)))
        self._pending_prefetch: Dict[Tuple[int, int], Any] = {}
        self.ssd_read_pages: int = 0
        self.lru_hit_pages: int = 0

    @property
    def layer_indices(self) -> List[int]:
        return sorted(self.layers_meta.keys())

    @property
    def nbytes(self) -> int:
        tot = 0
        for qk in self.block_qk.values():
            for x in qk:
                tot += int(x.nbytes)
        with self._lock:
            tot += self._lru_bytes
        return tot

    @property
    def disk_bytes(self) -> int:
        tot = 0
        for p in (
            self.bin_path,
            self.lobe_dir / MFLASH_BLOCK_IDX_NAME,
            self.lobe_dir / MFLASH_COLD_META_NAME,
        ):
            if p.exists():
                tot += int(p.stat().st_size)
        return tot

    def close(self) -> None:
        with self._lock:
            fd = self._fd
            self._fd = None
            self._lru.clear()
            self._lru_bytes = 0
            self._pending_prefetch.clear()
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self._io_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.block_qk.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _pread_raw(fd: int, nbytes: int, offset: int, lock: threading.Lock) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(fd, nbytes, offset)
        with lock:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, nbytes)

    def _lru_put(self, key: Tuple[int, int], data: bytes) -> None:
        sz = len(data)
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                return
            self._lru[key] = data
            self._lru_bytes += sz
            while self._lru_bytes > self.max_lru_bytes and self._lru:
                _, old = self._lru.popitem(last=False)
                self._lru_bytes -= len(old)

    def _read_contiguous_run(
        self, layer_idx: int, start_blk: int, count: int
    ) -> List[Tuple[int, bytes]]:
        lm = self.layers_meta[layer_idx]
        base = int(lm["base_offset"])
        page_b = int(lm["page_bytes"])
        raw_b = int(lm["raw_bytes"])
        with self._lock:
            fd = self._fd
        if fd is None:
            raise RuntimeError("MFlashKVStore is closed")
        total_read = (count - 1) * page_b + raw_b
        blob = self._pread_raw(fd, total_read, base + start_blk * page_b, self._lock)
        out: List[Tuple[int, bytes]] = []
        for i in range(count):
            off = i * page_b
            rec = blob[off : off + raw_b]
            b_id = start_blk + i
            self._lru_put((layer_idx, b_id), rec)
            out.append((b_id, rec))
        return out

    @staticmethod
    def _coalesce_runs(sorted_ids: Sequence[int], max_run: int = 32) -> List[Tuple[int, int]]:
        runs: List[Tuple[int, int]] = []
        if not sorted_ids:
            return runs
        r_start = int(sorted_ids[0])
        r_len = 1
        for b in sorted_ids[1:]:
            bi = int(b)
            if bi == r_start + r_len and r_len < max_run:
                r_len += 1
            else:
                runs.append((r_start, r_len))
                r_start = bi
                r_len = 1
        runs.append((r_start, r_len))
        return runs

    def prefetch_blocks_async(
        self, layer_indices: Sequence[int], block_ids: Sequence[int]
    ) -> None:
        """
        Lookahead asynchronous prefetch (MiniMax M4 MFlashKV pattern):
        schedules background `os.pread` runs for upcoming gaze layers so SSD pages
        land in the bounded LRU cache while the GPU executes the current layer.
        """
        if not block_ids:
            return
        uniq = sorted({int(b) for b in block_ids if 0 <= int(b) < self.n_blocks})
        if not uniq:
            return
        for l_idx in layer_indices:
            li = int(l_idx)
            if li not in self.layers_meta:
                continue
            missing: List[int] = []
            with self._lock:
                if self._fd is None:
                    return
                for b in uniq:
                    k = (li, b)
                    if k not in self._lru and k not in self._pending_prefetch:
                        missing.append(b)
            if not missing:
                continue
            for r_s, r_len in self._coalesce_runs(missing):
                fut = self._io_pool.submit(self._read_contiguous_run, li, r_s, r_len)
                with self._lock:
                    for b in range(r_s, r_s + r_len):
                        self._pending_prefetch[(li, b)] = fut

    def fetch_blocks_quant(
        self, layer_idx: int, block_ids: Sequence[int]
    ) -> Tuple[QuantTuple, np.ndarray]:
        """
        Fetch exact per-token quantized Keys for `block_ids` from LRU cache / 4 KiB-aligned SSD.
        Returns `(qk_subset, slot_indices_np)` where `slot_indices_np` maps each fetched
        token position back to its original global slot index `< total_slots`.
        """
        li = int(layer_idx)
        lm = self.layers_meta[li]
        uniq = sorted({int(b) for b in block_ids if 0 <= int(b) < self.n_blocks})
        if not uniq:
            raise ValueError("block_ids must be non-empty")

        pages: Dict[int, bytes] = {}
        wait_futs = set()
        missing: List[int] = []
        with self._lock:
            for b in uniq:
                k = (li, b)
                hit = self._lru.get(k)
                if hit is not None:
                    self._lru.move_to_end(k)
                    pages[b] = hit
                    self.lru_hit_pages += 1
                elif k in self._pending_prefetch:
                    wait_futs.add(self._pending_prefetch[k])
                else:
                    missing.append(b)

        # Wait on any in-flight lookahead prefetches for this layer
        for fut in wait_futs:
            try:
                for b_id, rec in fut.result():
                    if b_id in uniq:
                        pages[b_id] = rec
            except Exception:
                pass
        with self._lock:
            for b in uniq:
                self._pending_prefetch.pop((li, b), None)
                if b not in pages:
                    hit = self._lru.get((li, b))
                    if hit is not None:
                        pages[b] = hit
                    elif b not in missing:
                        missing.append(b)

        if missing:
            missing.sort()
            runs = self._coalesce_runs(missing)
            if len(runs) == 1:
                for b_id, rec in self._read_contiguous_run(li, runs[0][0], runs[0][1]):
                    pages[b_id] = rec
            else:
                futs = [
                    self._io_pool.submit(self._read_contiguous_run, li, rs, rl)
                    for rs, rl in runs
                ]
                for fut in futs:
                    for b_id, rec in fut.result():
                        pages[b_id] = rec
            self.ssd_read_pages += len(missing)

        n_sel = len(uniq)
        n_kv = int(lm["n_kv"])
        bt = self.block_tokens
        dw = int(lm["dw"])
        dg = int(lm["dg"])
        kw_b = int(lm["kw_bytes"])
        ks_b = int(lm["ks_bytes"])
        raw_b = int(lm["raw_bytes"])
        s_dt = _STR_TO_MX_DTYPE[str(lm["s_dtype"])]

        joined = np.frombuffer(b"".join(pages[b] for b in uniq), dtype=np.uint8).reshape(
            n_sel, raw_b
        )
        kw_raw = np.ascontiguousarray(joined[:, :kw_b])
        ks_raw = np.ascontiguousarray(joined[:, kw_b : kw_b + ks_b])
        kb_raw = np.ascontiguousarray(joined[:, kw_b + ks_b : raw_b])

        kw_mx = (
            mx.array(kw_raw)
            .view(mx.uint32)
            .reshape(n_sel, n_kv, bt, dw)
            .transpose(1, 0, 2, 3)
            .reshape(1, n_kv, n_sel * bt, dw)
        )
        ks_mx = (
            mx.array(ks_raw)
            .view(s_dt)
            .reshape(n_sel, n_kv, bt, dg)
            .transpose(1, 0, 2, 3)
            .reshape(1, n_kv, n_sel * bt, dg)
        )
        kb_mx = (
            mx.array(kb_raw)
            .view(s_dt)
            .reshape(n_sel, n_kv, bt, dg)
            .transpose(1, 0, 2, 3)
            .reshape(1, n_kv, n_sel * bt, dg)
        )

        # Build exact global slot map (trimming padding slots past `total_slots` if last block selected)
        starts = np.array(uniq, dtype=np.int32)[:, None] * bt
        slot_ids = (starts + np.arange(bt, dtype=np.int32)[None, :]).reshape(-1)
        if int(slot_ids[-1]) >= self.total_slots:
            valid_n = int(np.count_nonzero(slot_ids < self.total_slots))
            slot_ids = slot_ids[:valid_n]
            kw_mx = kw_mx[:, :, :valid_n, :]
            ks_mx = ks_mx[:, :, :valid_n, :]
            kb_mx = kb_mx[:, :, :valid_n, :]

        qk_out: QuantTuple = (
            mx.contiguous(kw_mx),
            mx.contiguous(ks_mx),
            mx.contiguous(kb_mx),
        )
        return qk_out, slot_ids

    def reconstruct_full_layer_quant(self, layer_idx: int) -> QuantTuple:
        """Read all blocks of `layer_idx` from SSD sequentially (used for incremental append)."""
        qk_all, _ = self.fetch_blocks_quant(layer_idx, range(self.n_blocks))
        mx.eval(*qk_all)
        return qk_all

    @classmethod
    def build_and_save(
        cls,
        lobe_dir: Path,
        fa_qk: Dict[int, QuantTuple],
        total_slots: int,
        kv_bits: int,
        kv_group_size: int,
        head_dim_by_layer: Dict[int, int],
        source_sig: str,
        *,
        block_tokens: int = MFLASH_BLOCK_TOKENS,
        max_lru_bytes: int = 64 * 1024 * 1024,
    ) -> "MFlashKVStore":
        """
        Atomically build and persist:
          1) `mflash_cold_kv.bin` (4 KiB page-aligned full-token quantized Keys per 16-token block)
          2) `mflash_block_idx.safetensors` (compact 16-token block summaries hot in RAM)
          3) `mflash_cold_kv.json` (layout + signature metadata)
        """
        ldir = Path(lobe_dir)
        ldir.mkdir(parents=True, exist_ok=True)
        M = int(total_slots)
        bt = int(block_tokens)
        n_blk = max(1, (M + bt - 1) // bt)
        m_pad = n_blk * bt

        block_qk: Dict[int, QuantTuple] = {}
        block_tensors: Dict[str, mx.array] = {}
        layers_meta: Dict[str, Dict[str, Any]] = {}

        tmp_bin_fd, tmp_bin_name = tempfile.mkstemp(
            dir=str(ldir), prefix="mflash_cold_kv.tmp.", suffix=".bin"
        )
        tmp_bin_p = Path(tmp_bin_name)
        cur_offset = 0
        try:
            with os.fdopen(tmp_bin_fd, "wb") as f_bin:
                for idx in sorted(fa_qk.keys()):
                    kw, ks, kb = fa_qk[idx]
                    n_kv = int(kw.shape[1])
                    dw = int(kw.shape[3])
                    dg = int(ks.shape[3])
                    hd = int(head_dim_by_layer.get(idx, dg * int(kv_group_size)))

                    # 1) Build hot 16-token block summary
                    b_qk, b_bits, b_gsz = build_block_summary_quant(
                        (kw, ks, kb), M, kv_bits, kv_group_size, hd, block_tokens=bt
                    )
                    block_qk[idx] = b_qk
                    block_tensors[f"blk.{idx}.kw"] = b_qk[0]
                    block_tensors[f"blk.{idx}.ks"] = b_qk[1]
                    block_tensors[f"blk.{idx}.kb"] = b_qk[2]

                    # 2) Write 4 KiB-aligned 16-token cold KV pages in bounded chunks
                    s_dtype_str = _MX_TO_STR_DTYPE.get(str(ks.dtype), "bfloat16")
                    kw_bytes = n_kv * bt * dw * 4
                    s_item = 4 if s_dtype_str == "float32" else 2
                    ks_bytes = n_kv * bt * dg * s_item
                    kb_bytes = ks_bytes
                    raw_bytes = kw_bytes + ks_bytes + kb_bytes
                    page_bytes = _align_up(raw_bytes, MFLASH_PAGE_ALIGN)

                    layers_meta[str(idx)] = {
                        "base_offset": cur_offset,
                        "page_bytes": page_bytes,
                        "raw_bytes": raw_bytes,
                        "kw_bytes": kw_bytes,
                        "ks_bytes": ks_bytes,
                        "kb_bytes": kb_bytes,
                        "n_kv": n_kv,
                        "dw": dw,
                        "dg": dg,
                        "head_dim": hd,
                        "s_dtype": s_dtype_str,
                        "blk_bits": b_bits,
                        "blk_group_size": b_gsz,
                    }

                    write_chunk_blks = 4096
                    for b0 in range(0, n_blk, write_chunk_blks):
                        b1 = min(b0 + write_chunk_blks, n_blk)
                        c_blks = b1 - b0
                        s0 = b0 * bt
                        s1 = min(b1 * bt, M)
                        c_kw = kw[:, :, s0:s1, :]
                        c_ks = ks[:, :, s0:s1, :]
                        c_kb = kb[:, :, s0:s1, :]
                        need_t = c_blks * bt
                        got_t = int(c_kw.shape[2])
                        if got_t < need_t:
                            pad_t = need_t - got_t
                            c_kw = mx.concatenate(
                                [c_kw, mx.zeros((1, n_kv, pad_t, dw), dtype=c_kw.dtype)], axis=2
                            )
                            c_ks = mx.concatenate(
                                [c_ks, mx.zeros((1, n_kv, pad_t, dg), dtype=c_ks.dtype)], axis=2
                            )
                            c_kb = mx.concatenate(
                                [c_kb, mx.zeros((1, n_kv, pad_t, dg), dtype=c_kb.dtype)], axis=2
                            )
                        kw_u8 = mx.contiguous(
                            c_kw.reshape(n_kv, c_blks, bt, dw).transpose(1, 0, 2, 3)
                        ).view(mx.uint8)
                        ks_u8 = mx.contiguous(
                            c_ks.reshape(n_kv, c_blks, bt, dg).transpose(1, 0, 2, 3)
                        ).view(mx.uint8)
                        kb_u8 = mx.contiguous(
                            c_kb.reshape(n_kv, c_blks, bt, dg).transpose(1, 0, 2, 3)
                        ).view(mx.uint8)
                        mx.eval(kw_u8, ks_u8, kb_u8)

                        buf = np.zeros((c_blks, page_bytes), dtype=np.uint8)
                        buf[:, :kw_bytes] = np.asarray(kw_u8).reshape(c_blks, kw_bytes)
                        buf[:, kw_bytes : kw_bytes + ks_bytes] = np.asarray(ks_u8).reshape(
                            c_blks, ks_bytes
                        )
                        buf[:, kw_bytes + ks_bytes : raw_bytes] = np.asarray(kb_u8).reshape(
                            c_blks, kb_bytes
                        )
                        f_bin.write(buf.tobytes())
                        cur_offset += c_blks * page_bytes

            atomic_replace(tmp_bin_p, ldir / MFLASH_COLD_BIN_NAME)
        finally:
            tmp_bin_p.unlink(missing_ok=True)

        save_index(ldir / MFLASH_BLOCK_IDX_NAME, block_tensors)
        del block_tensors

        meta = {
            "format_ver": MFLASH_FORMAT_VER,
            "total_slots": M,
            "block_tokens": bt,
            "n_blocks": n_blk,
            "kv_bits": int(kv_bits),
            "kv_group_size": int(kv_group_size),
            "page_align": MFLASH_PAGE_ALIGN,
            "source_sig": str(source_sig),
            "layers": layers_meta,
        }
        tmp_meta = ldir / "mflash_cold_kv.tmp.json"
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_replace(tmp_meta, ldir / MFLASH_COLD_META_NAME)
        return cls(ldir, meta, block_qk, max_lru_bytes=max_lru_bytes)

    @classmethod
    def load_if_valid(
        cls,
        lobe_dir: Path,
        expected_sig: str,
        required_layers: Optional[Sequence[int]] = None,
        *,
        max_lru_bytes: int = 64 * 1024 * 1024,
    ) -> Optional["MFlashKVStore"]:
        """Load an existing on-disk MFlashKVStore in <50ms if signature & layers match."""
        ldir = Path(lobe_dir)
        meta_p = ldir / MFLASH_COLD_META_NAME
        bin_p = ldir / MFLASH_COLD_BIN_NAME
        idx_p = ldir / MFLASH_BLOCK_IDX_NAME
        if not (meta_p.exists() and bin_p.exists() and idx_p.exists()):
            return None
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if int(meta.get("format_ver", 0)) != MFLASH_FORMAT_VER:
                return None
            if expected_sig and str(meta.get("source_sig", "")) != str(expected_sig):
                return None
            l_keys = {int(k) for k in (meta.get("layers") or {}).keys()}
            if required_layers and not all(int(r) in l_keys for r in required_layers):
                return None
            raw = load_index(idx_p)
            block_qk: Dict[int, QuantTuple] = {}
            ev: List[mx.array] = []
            for li in sorted(l_keys):
                if f"blk.{li}.kw" not in raw:
                    return None
                tup: QuantTuple = (
                    mx.contiguous(raw[f"blk.{li}.kw"]),
                    mx.contiguous(raw[f"blk.{li}.ks"]),
                    mx.contiguous(raw[f"blk.{li}.kb"]),
                )
                block_qk[li] = tup
                ev.extend(tup)
            if ev:
                mx.eval(ev)
            return cls(ldir, meta, block_qk, max_lru_bytes=max_lru_bytes)
        except Exception:
            return None
