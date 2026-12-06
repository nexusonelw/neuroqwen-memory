"""
Backend-agnostic shims so one codebase runs on Metal (macOS arm64) and on the
pure-CPU MLX backend (Linux x86_64/aarch64, Windows x86_64/arm64).

Every helper here is an **exact passthrough on Metal**. The CPU branches only
ever execute when ``mx.default_device()`` is not the GPU, which guarantees that
recall results on Apple Silicon stay bit-identical to the legacy tree.

Three real incompatibilities are covered:

  1. ``mx.get_active_memory()`` / ``mx.get_cache_memory()`` return ``0`` under the
     CPU backend, so every memory read-out in the UI and API would show ``0.0G``.
     On CPU we report the process RSS instead, which is the honest number.
  2. The dequantise-then-full-SDPA fast path in :mod:`layers` materialises 4-bit
     persistent synapses as ``bfloat16``. On Metal's unified memory that is cheap
     up to 49152 slots; on a 16 GB CPU box it OOMs, so the threshold drops.
  3. ``os.replace()`` onto a file that still has an open handle raises
     ``PermissionError`` on Windows (mmap not yet released, or an antivirus
     scanner briefly holding the freshly written temp file).
"""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

import mlx.core as mx


class PlatformFloor(NamedTuple):
    """Typed OS/architecture/version floor enforced across packaging scripts and CI."""

    architectures: Tuple[str, ...]
    backend: str
    min_os_version: Optional[Tuple[int, ...]] = None
    min_glibc_version: Optional[Tuple[int, ...]] = None
    native_build_only: bool = True


#: Single source of truth for supported release targets (no cross-compilation).
PLATFORM_SUPPORT_FLOORS: Dict[str, PlatformFloor] = {
    "darwin": PlatformFloor(
        architectures=("arm64",),
        backend="metal",
        min_os_version=(14, 0),
    ),
    "linux": PlatformFloor(
        architectures=("x86_64", "aarch64"),
        backend="cpu",
        min_glibc_version=(2, 35),
    ),
    "windows": PlatformFloor(
        architectures=("x86_64", "arm64"),
        backend="cpu",
        min_os_version=(10, 0),
    ),
}

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is a hard requirement in practice
    psutil = None  # type: ignore[assignment]


# --------------------------------------------------------------------------- #
# Device selection — must happen before anything below is evaluated
# --------------------------------------------------------------------------- #

ENV_DEVICE = "NEURO_DEVICE"

#: Set ``NEURO_DEVICE=cpu`` to force the CPU backend even on Apple Silicon. This is
#: how the CPU code paths (the lower dequantise thresholds, the RSS-based memory
#: telemetry) get exercised on a Mac, and how someone deliberately avoids the GPU.
#:
#: It is read here, at import time, and not from a command-line flag, because
#: `DEQUANT_SDPA_SLOT_LIMIT` below is a module constant that :mod:`layers` reads at
#: its call site. Switching devices after this module is imported would leave those
#: thresholds set for the wrong backend — so `configure_backend` checks for exactly
#: that mistake and says so rather than silently running with Metal limits on CPU.
_requested_device = (os.environ.get(ENV_DEVICE) or "auto").strip().lower()
if _requested_device == "cpu":
    try:
        mx.set_default_device(mx.cpu)
    except Exception:  # pragma: no cover
        pass
elif _requested_device in ("gpu", "metal"):
    try:
        mx.set_default_device(mx.gpu)
    except Exception:  # pragma: no cover
        pass


# --------------------------------------------------------------------------- #
# Backend detection
# --------------------------------------------------------------------------- #

def is_metal() -> bool:
    """True when MLX will execute on Apple's Metal GPU backend."""
    try:
        return mx.default_device().type == mx.DeviceType.gpu and sys.platform == "darwin"
    except Exception:
        return False


def backend_name() -> str:
    return "metal" if is_metal() else "cpu"


# --------------------------------------------------------------------------- #
# Memory telemetry
# --------------------------------------------------------------------------- #

_proc = psutil.Process(os.getpid()) if psutil is not None else None

#: CPU-backend high-water mark, maintained by us. MLX's own peak counter is a
#: Metal allocator statistic and reads 0 on CPU, and neither macOS nor Linux hands
#: a process its RSS high-water mark through psutil portably, so the only honest
#: number available is the largest value we have actually observed.
_rss_high_water: int = 0


def _rss_bytes() -> int:
    global _rss_high_water
    if _proc is None:
        return 0
    try:
        rss = int(_proc.memory_info().rss)
    except Exception:
        return 0
    if rss > _rss_high_water:
        _rss_high_water = rss
    return rss


def active_memory_bytes() -> int:
    """
    Drop-in replacement for ``mx.get_active_memory()``.

    Metal: identical value. CPU: resident set size of this process, which is
    where MLX's CPU allocator actually puts tensors.
    """
    if is_metal():
        return int(mx.get_active_memory())
    return _rss_bytes()


def cache_memory_bytes() -> int:
    """Drop-in replacement for ``mx.get_cache_memory()`` (always 0 on CPU)."""
    if is_metal():
        return int(mx.get_cache_memory())
    return 0


def peak_memory_bytes() -> int:
    """
    Drop-in replacement for ``mx.get_peak_memory()``.

    On CPU, Windows exposes a true peak working set (``peak_wset``); elsewhere we
    report our own observed high-water mark. Note what this is *not*: virtual size
    (``vms``) is address space, not memory in use, and reporting it as a peak would
    overstate usage by an order of magnitude.
    """
    if is_metal():
        return int(mx.get_peak_memory())
    current = _rss_bytes()
    if _proc is not None:
        try:
            peak_wset = getattr(_proc.memory_info(), "peak_wset", 0)
            if peak_wset:
                return int(peak_wset)
        except Exception:
            pass
    return max(current, _rss_high_water)


def reset_peak_memory() -> None:
    """Restart peak tracking (called after unloading a model, before loading another)."""
    global _rss_high_water
    if is_metal():
        mx.reset_peak_memory()
    else:
        _rss_high_water = 0
        _rss_high_water = _rss_bytes()


def clear_cache() -> None:
    """
    Release MLX's buffer pool. On CPU the allocator hands memory back to the OS
    only after Python drops its references, so a ``gc`` pass is part of the job.
    """
    mx.clear_cache()
    if not is_metal():
        gc.collect()


def set_cache_limit(nbytes: int) -> int:
    """
    Set the MLX buffer-pool cap and return the previous one, mirroring
    ``mx.set_cache_limit`` so ``_boost_scratch_cache`` can restore it.

    Harmless on the CPU backend, where the pool is not what holds memory.
    """
    try:
        return int(mx.set_cache_limit(int(nbytes)))
    except Exception:
        return 0


def memory_stats_gb() -> dict:
    """Snapshot for API payloads. Field names keep the legacy ``*_metal_gb`` spelling
    so the existing frontend keeps working unchanged across backends."""
    gib = 1024 ** 3
    return {
        "backend": backend_name(),
        "active_metal_gb": round(active_memory_bytes() / gib, 3),
        "cache_metal_gb": round(cache_memory_bytes() / gib, 3),
        "peak_metal_gb": round(peak_memory_bytes() / gib, 3),
    }


# --------------------------------------------------------------------------- #
# CPU tuning
# --------------------------------------------------------------------------- #

#: Slot count above which :mod:`layers` must stay on the chunked 4-bit online-softmax
#: path instead of dequantising persistent synapses to bfloat16 for one fused SDPA.
#: Metal keeps the legacy 49152/131072 pair; CPU drops to a quarter of that so a
#: 16 GB box cannot OOM while materialising dequantised K/V for a large archive.
DEQUANT_SDPA_SLOT_LIMIT: int = 49152 if is_metal() else 8192
#: Same idea for the short-query gaze path, which tolerates a larger field.
DEQUANT_SDPA_GAZE_LIMIT: int = 131072 if is_metal() else 16384


def configure_backend(*, threads: Optional[int] = None, disable_compile: Optional[bool] = None) -> dict:
    """
    Apply CPU-backend environment tuning. Must be called **before** the first MLX
    array is materialised, because MLX reads these variables at backend init.

    Graph compilation on the CPU backend is considerably less battle-tested than
    on Metal, so it is disabled by default off-Metal unless explicitly forced on.
    """
    applied: dict = {"backend": backend_name()}
    if is_metal():
        if _requested_device == "cpu":
            # The env var arrived after this module was imported, so the thresholds
            # above were already fixed at their Metal values. Fail loudly: running
            # with 49152-slot dequantisation on a CPU box is an OOM waiting to happen.
            applied["warning"] = (
                f"{ENV_DEVICE}=cpu was set too late to take effect — it must be in the "
                "environment before neuroqwen is imported. Still on the Metal backend."
            )
            print(f"⚠️  {applied['warning']}", flush=True)
        return applied

    if disable_compile is None:
        disable_compile = os.environ.get("MLX_DISABLE_COMPILE") is None
    if disable_compile:
        os.environ.setdefault("MLX_DISABLE_COMPILE", "1")
        applied["MLX_DISABLE_COMPILE"] = os.environ["MLX_DISABLE_COMPILE"]

    if threads is None:
        threads = max(1, (os.cpu_count() or 4))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(threads))
    applied["threads"] = threads
    applied["dequant_sdpa_slot_limit"] = DEQUANT_SDPA_SLOT_LIMIT
    return applied


# --------------------------------------------------------------------------- #
# Filesystem
# --------------------------------------------------------------------------- #

_REPLACE_RETRIES = 6 if os.name == "nt" else 1
_REPLACE_BACKOFF = 0.12


def atomic_replace(src: str | Path, dst: str | Path) -> None:
    """
    ``os.replace`` with a short Windows retry loop.

    On POSIX this is a single rename and behaves exactly like ``os.replace``. On
    Windows the destination may momentarily be locked by a still-unreleased mmap,
    an open SQLite connection, or a realtime antivirus scan of the new temp file;
    those are transient, so a bounded backoff is correct rather than a workaround.
    """
    last: Optional[BaseException] = None
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:  # pragma: no cover - Windows-only path
            last = exc
            gc.collect()
            time.sleep(_REPLACE_BACKOFF * (attempt + 1))
    raise last if last is not None else OSError(f"could not replace {dst}")
