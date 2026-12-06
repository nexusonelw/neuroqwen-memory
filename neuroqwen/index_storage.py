"""Lossless disk representation for v9 indexes. MLX always receives the original tensor bits."""

import json
import math
import os
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from .platform_compat import (
    active_memory_bytes,
    atomic_replace,
    cache_memory_bytes,
    clear_cache,
    peak_memory_bytes,
    reset_peak_memory,
    set_cache_limit,
)


_FORMAT = "neuro.deflate.v1"
_BLOCK_BYTES = 1 << 20
_MIN_BYTES = 16 << 10
_DTYPES = {str(dt): dt for dt in (mx.uint8, mx.uint32, mx.int32, mx.bfloat16, mx.float16, mx.float32)}


def _block_layout(shape, itemsize):
    # Adjacent tokens have similarly distributed values in the same channel.
    # Transpose byte columns within a block before entropy coding.
    stride = shape[-1] * itemsize if len(shape) > 1 else itemsize
    stride = stride if 0 < stride <= 256 else itemsize
    return stride, (_BLOCK_BYTES // stride) * stride


def _encode(raw, stride, huffman):
    shuffled = raw.reshape(-1, stride).T.tobytes()
    strategy = zlib.Z_HUFFMAN_ONLY if huffman else zlib.Z_DEFAULT_STRATEGY
    codec = zlib.compressobj(1, strategy=strategy)
    return codec.compress(shuffled) + codec.flush()


def _decode(block, dest, stride):
    if block.size == dest.size:
        dest[:] = block
        return
    decoder = zlib.decompressobj()
    data = decoder.decompress(block, dest.size + 1)
    if len(data) != dest.size or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid compressed index block")
    dest.reshape(-1, stride)[:] = np.frombuffer(data, np.uint8).reshape(stride, -1).T


def save_index(path, tensors, metadata=None, *, only_if_smaller=False):
    """Publish one safetensors file atomically, with optional lossless byte blocks."""
    path = Path(path)
    packed = {}
    layout = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, tensor in tensors.items():
            dtype = str(tensor.dtype)
            if tensor.nbytes < _MIN_BYTES or dtype not in _DTYPES:
                packed[key] = tensor
                continue
            flat = np.asarray(mx.contiguous(tensor).view(mx.uint8)).reshape(-1)
            stride, step = _block_layout(tensor.shape, tensor.itemsize)
            blocks = [flat[i:i + step] for i in range(0, flat.size, step)]
            # Only CPU buffers reach the workers. All MLX operations stay on the caller thread.
            encode = partial(_encode, stride=stride, huffman=tensor.ndim > 1)
            compressed = pool.map(encode, blocks)
            layout[key] = [dtype, tensor.shape, stride, step]
            for i, (raw, data) in enumerate(zip(blocks, compressed)):
                buf = np.frombuffer(data, np.uint8) if len(data) < raw.size else raw
                packed[f"{key}/{i}"] = mx.array(buf)

    meta = dict(metadata or {})
    meta[_FORMAT] = json.dumps(layout, separators=(",", ":"))
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".tmp.",
                                     suffix=".safetensors", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        mx.save_safetensors(str(tmp_path), packed, metadata=meta)
        if not only_if_smaller or tmp_path.stat().st_size < path.stat().st_size:
            if path.exists():
                tmp_path.chmod(path.stat().st_mode & 0o777)
            atomic_replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_index(path):
    tensors, meta = mx.load(str(path), return_metadata=True)
    if _FORMAT not in (meta or {}):
        return tensors
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key, (dtype_name, shape, stride, step) in json.loads(meta[_FORMAT]).items():
            dtype = _DTYPES[dtype_name]
            flat = np.empty(math.prod(shape) * dtype.size, dtype=np.uint8)
            jobs = []
            for i, start in enumerate(range(0, flat.size, step)):
                block = np.asarray(tensors.pop(f"{key}/{i}"))
                jobs.append(pool.submit(_decode, block, flat[start:start + step], stride))
            for job in jobs:
                job.result()
            tensors[key] = mx.array(flat).view(dtype).reshape(shape)
    return tensors


def compact_index(path):
    """Repack an existing legacy index without instantiating the model or re-quantizing GDN."""
    path = Path(path)
    before = path.stat().st_size
    tensors, meta = mx.load(str(path), return_metadata=True)
    if _FORMAT not in (meta or {}):
        save_index(path, tensors, meta, only_if_smaller=True)
    return before, path.stat().st_size
