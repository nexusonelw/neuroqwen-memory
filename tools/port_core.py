#!/usr/bin/env python3
"""
Re-derive the v9 core modules from the legacy dual-engine tree.

``engram_v9.py``, ``layers.py``, ``salience.py`` and ``index_storage.py`` carry the
entire recall pipeline. They are deliberately **not** rewritten for this project:
they are copied and then put through a small, fully enumerated set of mechanical
rewrites. Every rewrite is a no-op on Metal, so recall on Apple Silicon is
provably identical to the legacy tree — which is exactly what the side-by-side
comparison in ``tools/compare_recall.py`` then verifies empirically.

Usage
-----
    python tools/port_core.py --legacy ../neuro_qwen            # apply
    python tools/port_core.py --legacy ../neuro_qwen --check    # verify only

``--check`` exits non-zero if the ported files have drifted from what the legacy
sources plus these rules would produce, which makes the port auditable in CI.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TARGET_PKG = PROJECT / "neuroqwen"

# Import shim appended under the last stdlib/3rd-party import of a patched module.
_COMPAT_IMPORT = (
    "from .platform_compat import (\n"
    "    active_memory_bytes,\n"
    "    atomic_replace,\n"
    "    cache_memory_bytes,\n"
    "    clear_cache,\n"
    "    peak_memory_bytes,\n"
    "    reset_peak_memory,\n"
    "    set_cache_limit,\n"
    ")\n"
)

#: ``(pattern, replacement)`` pairs applied to MLX memory + atomic-write call sites.
#: Each right-hand side is an exact passthrough to the MLX original on Metal.
_BACKEND_REWRITES: Tuple[Tuple[str, str], ...] = (
    (r"\bmx\.get_active_memory\(\)", "active_memory_bytes()"),
    (r"\bmx\.get_cache_memory\(\)", "cache_memory_bytes()"),
    (r"\bmx\.get_peak_memory\(\)", "peak_memory_bytes()"),
    (r"\bmx\.reset_peak_memory\(\)", "reset_peak_memory()"),
    (r"\bmx\.set_cache_limit\(", "set_cache_limit("),
    (r"\bmx\.clear_cache\(\)", "clear_cache()"),
    (r"\bos\.replace\(", "atomic_replace("),
)


#: Populated by :func:`_apply_backend_rewrites` so the port prints an exact,
#: per-pattern tally instead of a misleading whole-file line count.
_rewrite_tally: Dict[str, int] = {}


def _apply_backend_rewrites(text: str) -> str:
    for pattern, replacement in _BACKEND_REWRITES:
        text, n = re.subn(pattern, replacement, text)
        if n:
            _rewrite_tally[replacement.rstrip("(")] = _rewrite_tally.get(replacement.rstrip("("), 0) + n
    return text


def _insert_compat_import(text: str, anchor: str) -> str:
    """Place the compat import immediately after `anchor`, preserving import order."""
    if "from .platform_compat import" in text:
        return text
    idx = text.index(anchor) + len(anchor)
    return text[:idx] + "\n" + _COMPAT_IMPORT.rstrip("\n") + text[idx:]


def port_engram_v9(text: str) -> str:
    text = _apply_backend_rewrites(text)
    return _insert_compat_import(text, "from .model_registry import DEFAULT_QWEN9B_ID, DEFAULT_QWEN9B_PATH")


def port_layers(text: str) -> str:
    # The only change: the dequantise-to-bfloat16 fused-SDPA thresholds become
    # backend-dependent so the CPU backend falls back to chunked online softmax.
    _rewrite_tally["dequant_sdpa_threshold"] = 1
    old = "        if M_tot <= 49152 or (M_tot <= 131072 and L <= 192):"
    new = (
        "        if M_tot <= DEQUANT_SDPA_SLOT_LIMIT or ("
        "M_tot <= DEQUANT_SDPA_GAZE_LIMIT and L <= 192):"
    )
    if old not in text:
        raise SystemExit("layers.py: fused-SDPA threshold line not found — legacy tree changed")
    text = text.replace(old, new, 1)
    anchor = "from mlx_lm.models.cache import ArraysCache"
    idx = text.index(anchor) + len(anchor)
    shim = "\nfrom .platform_compat import DEQUANT_SDPA_GAZE_LIMIT, DEQUANT_SDPA_SLOT_LIMIT\n"
    return text[:idx] + shim + text[idx:]


def port_index_storage(text: str) -> str:
    text = _apply_backend_rewrites(text)
    return _insert_compat_import(text, "import numpy as np")


def port_salience(text: str) -> str:
    return text  # Pure text/logit heuristics: no backend or path coupling at all.


PORTS: Dict[str, Callable[[str], str]] = {
    "engram_v9.py": port_engram_v9,
    "layers.py": port_layers,
    "salience.py": port_salience,
    "index_storage.py": port_index_storage,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy",
        default=str(PROJECT.parent / "neuro_qwen"),
        help="path to the legacy neuro_qwen package directory",
    )
    parser.add_argument("--check", action="store_true", help="verify only, write nothing")
    args = parser.parse_args()

    legacy = Path(args.legacy).expanduser().resolve()
    if not legacy.is_dir():
        print(f"legacy package not found: {legacy}", file=sys.stderr)
        return 2

    drift: List[str] = []
    for name, port in PORTS.items():
        src = legacy / name
        if not src.is_file():
            print(f"missing legacy source: {src}", file=sys.stderr)
            return 2
        original = src.read_text(encoding="utf-8")
        _rewrite_tally.clear()
        ported = port(original)
        tally = dict(_rewrite_tally)
        dst = TARGET_PKG / name
        same = dst.is_file() and dst.read_text(encoding="utf-8") == ported

        if args.check:
            if not same:
                drift.append(name)
                current = dst.read_text(encoding="utf-8") if dst.is_file() else ""
                diff = difflib.unified_diff(
                    current.splitlines(), ported.splitlines(),
                    fromfile=f"{name} (on disk)", tofile=f"{name} (expected)", lineterm="", n=1,
                )
                print("\n".join(list(diff)[:40]))
            continue

        dst.write_text(ported, encoding="utf-8")
        detail = ", ".join(f"{k}x{v}" for k, v in sorted(tally.items())) or "verbatim copy"
        print(
            f"{name:<18} sha256={hashlib.sha256(ported.encode()).hexdigest()[:16]}  "
            f"call_sites_rewritten={sum(tally.values()):<3} [{detail}]"
        )

    if drift:
        print(f"\nDRIFT: {', '.join(drift)}", file=sys.stderr)
        return 1
    print("\nport_core: OK" if args.check else "\nport_core: written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
