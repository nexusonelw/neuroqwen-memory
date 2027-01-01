"""
Single source of truth for every filesystem location the v9 runtime touches.

The legacy tree resolved everything from ``Path(__file__).resolve().parents[1]``,
which silently breaks in three situations this module exists to handle:

  1. **Frozen builds** — under PyInstaller the package lives inside a zip archive
     (``sys._MEIPASS``), so ``parents[1]`` points at a scratch extraction dir that
     is wiped on exit. Read-only resources and writable state must be split.
  2. **Installed / read-only app bundles** — ``NeuroQwen.app/Contents/...`` is not
     writable, so ``brain_state_v9/`` cannot live next to the code.
  3. **Headless Linux servers** — several instances may share one image, so the
     data root has to be overridable per process.

Three distinct roots are therefore resolved independently:

  ``bundle_dir()``  read-only resources shipped with the program (icons, assets)
  ``data_dir()``    writable persistent state (``brain_state_v9/``, logs, lock)
  ``model_dirs()``  directories scanned for local MLX model weights

Model weights are **never** bundled: a 5.6 GB ``.safetensors`` set stays on disk
and is discovered at runtime.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional

APP_NAME = "NeuroQwen"
STATE_DIR_NAME = "brain_state_v9"

ENV_DATA_DIR = "NEURO_DATA_DIR"
ENV_MODEL_DIRS = "NEURO_MODEL_DIRS"
#: Name only. Declared here so entry points can set it before importing
#: `platform_compat`, which reads it at import time to pick the MLX device.
ENV_DEVICE_HINT = "NEURO_DEVICE"

_data_dir_override: Optional[Path] = None


def is_frozen() -> bool:
    """True when running from a PyInstaller/Nuitka one-file or one-dir build."""
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """Read-only resource root (icons, static assets). Never written to."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    # Development layout: <repo>/neuroqwen/runtime_paths.py -> <repo>
    return Path(__file__).resolve().parents[1]


def executable_dir() -> Path:
    """Directory holding the running binary (frozen) or the project root (dev)."""
    if is_frozen():
        exe = Path(sys.executable).resolve()
        # macOS .app: <App>.app/Contents/MacOS/NeuroQwen -> alongside the .app
        for parent in exe.parents:
            if parent.suffix == ".app":
                return parent.parent
        return exe.parent
    return Path(__file__).resolve().parents[1]


def _platform_data_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / APP_NAME.lower()


def set_data_dir(path: Optional[str | Path]) -> None:
    """Pin the writable root for this process (``--data-dir`` wins over everything)."""
    global _data_dir_override
    _data_dir_override = Path(os.path.expanduser(str(path))).resolve() if path else None


def data_dir(*, create: bool = True) -> Path:
    """
    Writable persistent root, resolved in strict precedence order:

      1. ``set_data_dir()`` / ``--data-dir``
      2. ``$NEURO_DATA_DIR``
      3. portable mode — an existing ``brain_state_v9/`` next to the binary
      4. the OS-conventional per-user application data directory
    """
    if _data_dir_override is not None:
        resolved = _data_dir_override
    elif os.environ.get(ENV_DATA_DIR):
        resolved = Path(os.path.expanduser(os.environ[ENV_DATA_DIR])).resolve()
    else:
        portable = executable_dir()
        resolved = (
            portable
            if (portable / STATE_DIR_NAME).is_dir() and os.access(portable, os.W_OK)
            else _platform_data_dir()
        )
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def state_dir(*, create: bool = True) -> Path:
    """The ``brain_state_v9/`` root holding lobes, manifest and model registry."""
    path = data_dir(create=create) / STATE_DIR_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def log_path() -> Path:
    return data_dir() / "app.log"


def lock_path() -> Path:
    return data_dir() / "app.lock"


def _dedup_existing(candidates: List[Path]) -> List[Path]:
    seen: set[str] = set()
    out: List[Path] = []
    for cand in candidates:
        try:
            key = str(cand.resolve())
        except OSError:
            continue
        if key in seen or not cand.is_dir():
            continue
        seen.add(key)
        out.append(Path(key))
    return out


def model_dirs() -> List[Path]:
    """
    Directories to scan for local MLX model folders, highest priority first.

    Replaces the legacy hardcoded ``/Volumes/<external-disk>/lmstudio_modal_cache`` entries
    with portable locations plus an explicit ``$NEURO_MODEL_DIRS`` escape hatch
    (``os.pathsep``-separated), so a user can point at any external volume without
    editing source.
    """
    candidates: List[Path] = []
    for raw in (os.environ.get(ENV_MODEL_DIRS) or "").split(os.pathsep):
        if raw.strip():
            candidates.append(Path(os.path.expanduser(raw.strip())))

    candidates.append(executable_dir() / "models")
    candidates.append(data_dir() / "models")
    if not is_frozen():
        src_parents = Path(__file__).resolve().parents
        candidates.append(src_parents[1] / "models")
        # Support monorepo/workspace checkout layout (<workspace>/models alongside <workspace>/neuroqwen_v9).
        if len(src_parents) > 2:
            candidates.append(src_parents[2] / "models")

    home = Path.home()
    candidates += [
        home / ".cache" / "lm-studio" / "models",
        home / ".lmstudio" / "models",
        home / ".cache" / "huggingface" / "hub",
    ]
    if sys.platform == "darwin":
        candidates.append(home / "Library" / "Caches" / "lm-studio" / "models")
    return _dedup_existing(candidates)


def describe() -> dict:
    """Diagnostic snapshot surfaced by ``/api/status`` and ``--print-paths``."""
    return {
        "frozen": is_frozen(),
        "bundle_dir": str(bundle_dir()),
        "executable_dir": str(executable_dir()),
        "data_dir": str(data_dir()),
        "state_dir": str(state_dir()),
        "log_path": str(log_path()),
        "model_dirs": [str(p) for p in model_dirs()],
    }
