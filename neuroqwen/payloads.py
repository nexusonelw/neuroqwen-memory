"""
Turning engine results into JSON without reshaping them.

The gaze and status structures the engine returns are not plain JSON: match keys
are tuples, per-hit metrics are nested dicts, and numeric fields arrive as numpy
or MLX scalars. Two call sites need the same conversion — the server's
``/api/v9/recall_probe`` route and the ``recall`` CLI command — and both
previously hand-picked a few fields and coerced them with ``float()``, which broke
the moment the engine reported a dict under ``scores``.

Normalising the whole structure instead means new fields appear automatically, and
``tools/compare_recall.py`` can diff everything the engine reports rather than a
subset someone remembered to list.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .platform_compat import atomic_replace


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """
    Atomically write JSON to `path` with fsync, parent directory creation, upfront
    directory validation, and guaranteed temp-file cleanup on any error.
    """
    raw = str(path).strip()
    if not raw:
        raise ValueError("export path must not be empty")
    target = Path(raw).expanduser().resolve()
    if target.exists() and target.is_dir():
        raise IsADirectoryError(f"target path is a directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(jsonable(payload), ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        atomic_replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def jsonable(value: Any) -> Any:
    """Recursively convert `value` to JSON-serialisable types, preserving structure."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    item = getattr(value, "item", None)  # numpy / MLX 0-d scalars
    if callable(item):
        try:
            return jsonable(item())
        except Exception:
            pass
    return str(value)
