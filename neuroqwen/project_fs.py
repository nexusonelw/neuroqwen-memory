"""
Cross-platform local filesystem tree scanner for NeuroQwen v9 Local Project import.

Provides fast, cycle-safe directory listing, recursive subtree expansion (for right-click
"expand all"), recursive file collection with exact byte sizes, and saved-path restoration
without hardcoding any machine-specific paths.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

# Directories skipped by default during recursive expand / folder multi-select
# (still accessible if the user explicitly clicks into them with `show_hidden=True`).
IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "dist",
        "build",
        ".next",
        ".nuxt",
        ".svelte-kit",
        "target",
        ".gradle",
        ".idea",
        ".vs",
        ".cache",
        "coverage",
        "htmlcov",
        ".egg-info",
    }
)

# Extensions treated as binary (excluded from text/code ingestion unless explicitly forced).
BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".icns",
        ".tiff",
        ".tif",
        ".heic",
        ".avif",
        ".psd",
        ".ai",
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".dmg",
        ".iso",
        ".pkg",
        ".deb",
        ".rpm",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".a",
        ".o",
        ".obj",
        ".lib",
        ".class",
        ".jar",
        ".war",
        ".wasm",
        ".pyc",
        ".pyo",
        ".pyd",
        ".safetensors",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".npy",
        ".npz",
        ".h5",
        ".hdf5",
        ".parquet",
        ".feather",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".db-wal",
        ".db-shm",
        ".mp3",
        ".wav",
        ".flac",
        ".ogg",
        ".m4a",
        ".aac",
        ".mp4",
        ".mov",
        ".avi",
        ".mkv",
        ".webm",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".eot",
        ".ds_store",
    }
)


def normalize_fs_path(raw: str) -> str:
    """Normalize a local path cleanly without following symlinks on the leaf itself."""
    s = (raw or "").strip()
    if not s:
        return ""
    expanded = os.path.expanduser(s)
    # Keep root `/` or drive roots `C:\` normalized cleanly.
    norm = os.path.normpath(os.path.abspath(expanded))
    return norm


def is_binary_extension(name_or_path: str) -> bool:
    low = os.path.basename(name_or_path).lower()
    if low in (".ds_store", "thumbs.db"):
        return True
    _, ext = os.path.splitext(low)
    return ext in BINARY_EXTENSIONS


def is_binary_bytes(sample: bytes) -> bool:
    """Fast heuristic check for binary content (NUL bytes or high control-byte ratio)."""
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    # Allow standard whitespace (tab, LF, CR, FF) and UTF-8 multibyte (>= 0x80).
    ctrl = sum(1 for b in sample if b < 32 and b not in (9, 10, 12, 13))
    return (ctrl / float(len(sample))) > 0.12


def is_ignored_dir_name(name: str) -> bool:
    return name in IGNORED_DIR_NAMES or name.endswith(".egg-info")


def _entry_is_hidden(name: str) -> bool:
    return name.startswith(".") and name not in (".", "..")


def _dir_has_children(path: str, show_hidden: bool = False) -> bool:
    try:
        with os.scandir(path) as it:
            for de in it:
                if not show_hidden and _entry_is_hidden(de.name):
                    continue
                return True
    except OSError:
        return False
    return False


def list_fs_roots() -> List[Dict[str, Any]]:
    """
    Return default filesystem roots (disks + user home) for the file browser modal.

    - macOS: `/` (system disk), mounted external volumes discovered dynamically, and `~`.
    - Windows: existing drive letters (`C:\\`, `D:\\`, ...) and user home.
    - Linux: `/`, user home, and mounted subdirs under `/mnt` / `/media` when present.
    """
    roots: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _add(p_str: str, label: str, kind: str = "disk") -> None:
        norm = normalize_fs_path(p_str)
        if not norm or norm in seen or not os.path.isdir(norm):
            return
        seen.add(norm)
        roots.append(
            {
                "path": norm,
                "name": label,
                "is_dir": True,
                "is_root": True,
                "root_kind": kind,
                "size_bytes": None,
                "has_children": _dir_has_children(norm, show_hidden=False),
            }
        )

    if sys.platform == "win32":
        import string

        for letter in string.ascii_uppercase:
            drv = f"{letter}:\\"
            if os.path.isdir(drv):
                _add(drv, f"本地磁盘 ({letter}:)", kind="disk")
        home = str(Path.home())
        _add(home, f"用户目录 ({os.path.basename(home) or home})", kind="home")
        return roots

    # POSIX (macOS & Linux): system root first, then external mounts, then user home.
    _add(os.sep, "系统根目录 (/)", kind="disk")

    if sys.platform == "darwin":
        vol_root = os.path.join(os.sep, "Volumes")
        if os.path.isdir(vol_root):
            try:
                for de in sorted(os.scandir(vol_root), key=lambda e: e.name.lower()):
                    if de.name.startswith("."):
                        continue
                    try:
                        # Skip macOS symlink back to `/` (e.g. Macintosh HD -> /)
                        if os.path.realpath(de.path) == os.sep:
                            continue
                        if de.is_dir():
                            _add(de.path, f"磁盘 · {de.name}", kind="volume")
                    except OSError:
                        continue
            except OSError:
                pass
    else:
        for mnt_base in (os.path.join(os.sep, "mnt"), os.path.join(os.sep, "media")):
            if os.path.isdir(mnt_base):
                try:
                    for de in sorted(os.scandir(mnt_base), key=lambda e: e.name.lower()):
                        if not de.name.startswith(".") and de.is_dir():
                            _add(de.path, f"挂载 · {de.name}", kind="volume")
                except OSError:
                    continue

    home = str(Path.home())
    _add(home, f"用户目录 (~/{os.path.basename(home)})" if os.path.basename(home) else "用户目录 (~)", kind="home")
    return roots


def list_dir_entries(
    dir_path: str,
    *,
    show_hidden: bool = False,
) -> Dict[str, Any]:
    """List immediate children of `dir_path`, dirs first then files, with exact file sizes."""
    norm = normalize_fs_path(dir_path)
    if not norm or not os.path.isdir(norm):
        raise ValueError(f"目录不存在或不可访问：{dir_path}")

    dirs: List[Dict[str, Any]] = []
    files: List[Dict[str, Any]] = []
    direct_files_bytes = 0
    error_count = 0

    try:
        with os.scandir(norm) as it:
            for de in it:
                name = de.name
                if not show_hidden and _entry_is_hidden(name):
                    continue
                full_p = os.path.join(norm, name)
                try:
                    is_link = de.is_symlink()
                    is_d = de.is_dir(follow_symlinks=True)
                except OSError:
                    error_count += 1
                    continue
                if is_d:
                    ign = is_ignored_dir_name(name)
                    dirs.append(
                        {
                            "path": full_p,
                            "name": name,
                            "is_dir": True,
                            "is_symlink": is_link,
                            "is_ignored": ign,
                            "size_bytes": None,
                            "has_children": False if is_link else _dir_has_children(full_p, show_hidden=show_hidden),
                        }
                    )
                else:
                    try:
                        st = de.stat(follow_symlinks=True)
                        sz = int(st.st_size)
                        mt = float(st.st_mtime)
                    except OSError:
                        error_count += 1
                        continue
                    direct_files_bytes += sz
                    files.append(
                        {
                            "path": full_p,
                            "name": name,
                            "is_dir": False,
                            "is_symlink": is_link,
                            "is_binary": is_binary_extension(name),
                            "size_bytes": sz,
                            "mtime": mt,
                        }
                    )
    except PermissionError as exc:
        raise PermissionError(f"无权限读取目录：{norm}") from exc
    except OSError as exc:
        raise ValueError(f"读取目录失败：{norm} ({exc})") from exc

    dirs.sort(key=lambda x: (x["is_ignored"], x["name"].lower()))
    files.sort(key=lambda x: x["name"].lower())
    return {
        "path": norm,
        "parent": os.path.dirname(norm) if os.path.dirname(norm) != norm else None,
        "entries": dirs + files,
        "dir_count": len(dirs),
        "file_count": len(files),
        "direct_files_bytes": direct_files_bytes,
        "error_count": error_count,
    }


def expand_subtree(
    dir_path: str,
    *,
    show_hidden: bool = False,
    max_nodes: int = 3500,
    max_depth: int = 12,
) -> Dict[str, Any]:
    """
    Recursively expand a directory for right-click "expand all subdirectories and files".

    Returns:
      - `children_by_dir`: `{dir_path: [entries...]}` for every expanded directory
      - `dir_sizes`: `{dir_path: total_bytes}` aggregated bottom-up for every directory
      - `dir_file_counts`: `{dir_path: total_file_count}`
      - `expanded_dirs`: list of all expanded directory paths
      - `all_files`: list of `{path, size_bytes, is_binary}` under the subtree
      - `truncated`: True if safety node limit was reached
    """
    root = normalize_fs_path(dir_path)
    if not root or not os.path.isdir(root):
        raise ValueError(f"目录不存在或不可访问：{dir_path}")

    children_by_dir: Dict[str, List[Dict[str, Any]]] = {}
    dir_sizes: Dict[str, int] = {}
    dir_file_counts: Dict[str, int] = {}
    expanded_dirs: List[str] = []
    all_files: List[Dict[str, Any]] = []
    visited_real: Set[str] = set()
    node_count = 0
    truncated = False

    def _walk(cur_dir: str, depth: int) -> Tuple[int, int]:
        nonlocal node_count, truncated
        try:
            real_d = os.path.realpath(cur_dir)
        except OSError:
            return 0, 0
        if real_d in visited_real:
            return 0, 0
        visited_real.add(real_d)

        try:
            listing = list_dir_entries(cur_dir, show_hidden=show_hidden)
        except (PermissionError, ValueError, OSError):
            return 0, 0

        entries = listing["entries"]
        children_by_dir[cur_dir] = entries
        expanded_dirs.append(cur_dir)
        node_count += len(entries)

        sub_bytes = 0
        sub_files = 0
        for ent in entries:
            if not ent["is_dir"]:
                sz = int(ent.get("size_bytes") or 0)
                sub_bytes += sz
                sub_files += 1
                all_files.append(
                    {
                        "path": ent["path"],
                        "size_bytes": sz,
                        "is_binary": bool(ent.get("is_binary", False)),
                    }
                )
            else:
                if ent.get("is_symlink"):
                    continue
                if not show_hidden and ent.get("is_ignored"):
                    continue
                if depth >= max_depth or node_count >= max_nodes:
                    truncated = True
                    continue
                cb, cf = _walk(ent["path"], depth + 1)
                ent["size_bytes"] = cb
                ent["file_count"] = cf
                sub_bytes += cb
                sub_files += cf

        dir_sizes[cur_dir] = sub_bytes
        dir_file_counts[cur_dir] = sub_files
        return sub_bytes, sub_files

    tot_bytes, tot_files = _walk(root, 0)
    return {
        "root": root,
        "children_by_dir": children_by_dir,
        "dir_sizes": dir_sizes,
        "dir_file_counts": dir_file_counts,
        "expanded_dirs": expanded_dirs,
        "all_files": all_files,
        "total_bytes": tot_bytes,
        "total_files": tot_files,
        "truncated": truncated,
    }


def collect_dir_files(
    dir_path: str,
    *,
    include_binary: bool = False,
    show_hidden: bool = False,
    max_files: int = 8000,
) -> Dict[str, Any]:
    """
    Collect all eligible files under `dir_path` for one-click directory selection,
    returning exact per-file sizes and per-directory aggregated sizes.
    """
    root = normalize_fs_path(dir_path)
    if not root or not os.path.isdir(root):
        raise ValueError(f"目录不存在或不可访问：{dir_path}")

    files: List[Dict[str, Any]] = []
    dir_sizes: Dict[str, int] = {}
    dir_file_counts: Dict[str, int] = {}
    visited_real: Set[str] = set()
    skipped_binary = 0
    truncated = False

    def _scan(cur_dir: str) -> Tuple[int, int]:
        nonlocal skipped_binary, truncated
        try:
            real_d = os.path.realpath(cur_dir)
        except OSError:
            return 0, 0
        if real_d in visited_real:
            return 0, 0
        visited_real.add(real_d)

        tot_b = 0
        tot_f = 0
        try:
            with os.scandir(cur_dir) as it:
                des = sorted(it, key=lambda e: e.name.lower())
        except OSError:
            return 0, 0

        for de in des:
            name = de.name
            if not show_hidden and _entry_is_hidden(name):
                continue
            full_p = os.path.join(cur_dir, name)
            try:
                is_link = de.is_symlink()
                is_d = de.is_dir(follow_symlinks=True)
            except OSError:
                continue
            if is_d:
                if is_link:
                    continue
                if not show_hidden and is_ignored_dir_name(name):
                    continue
                if len(files) >= max_files:
                    truncated = True
                    continue
                cb, cf = _scan(full_p)
                tot_b += cb
                tot_f += cf
            else:
                is_bin = is_binary_extension(name)
                if is_bin and not include_binary:
                    skipped_binary += 1
                    continue
                if len(files) >= max_files:
                    truncated = True
                    continue
                try:
                    st = de.stat(follow_symlinks=True)
                    sz = int(st.st_size)
                except OSError:
                    continue
                files.append({"path": full_p, "size_bytes": sz, "is_binary": is_bin})
                tot_b += sz
                tot_f += 1

        dir_sizes[cur_dir] = tot_b
        dir_file_counts[cur_dir] = tot_f
        return tot_b, tot_f

    total_bytes, total_files = _scan(root)
    return {
        "root": root,
        "files": files,
        "dir_sizes": dir_sizes,
        "dir_file_counts": dir_file_counts,
        "total_bytes": total_bytes,
        "total_files": total_files,
        "skipped_binary": skipped_binary,
        "truncated": truncated,
    }


def restore_tree_paths(
    expanded_paths: Iterable[str],
    selected_files: Iterable[str],
    *,
    show_hidden: bool = False,
    max_dirs: int = 400,
) -> Dict[str, Any]:
    """
    Restore all previously expanded directories and ancestor chains of selected files
    in a single round-trip so "编辑选中" opens with the exact prior directory tree intact.
    """
    roots = list_fs_roots()
    root_paths = {r["path"] for r in roots}

    dirs_to_load: List[str] = []
    seen_dirs: Set[str] = set()

    def _add_chain(p_str: str, include_self: bool) -> None:
        norm = normalize_fs_path(p_str)
        if not norm:
            return
        cur = norm if include_self else os.path.dirname(norm)
        chain: List[str] = []
        while cur and cur not in seen_dirs:
            chain.append(cur)
            if cur in root_paths:
                break
            parent = os.path.dirname(cur)
            if not parent or parent == cur:
                break
            cur = parent
        for d in reversed(chain):
            if d not in seen_dirs and os.path.isdir(d):
                seen_dirs.add(d)
                dirs_to_load.append(d)

    for ep in expanded_paths:
        _add_chain(ep, include_self=True)
    for sf in selected_files:
        _add_chain(sf, include_self=False)

    children_by_dir: Dict[str, List[Dict[str, Any]]] = {}
    valid_expanded: List[str] = []
    for d in dirs_to_load[:max_dirs]:
        try:
            listing = list_dir_entries(d, show_hidden=show_hidden)
            children_by_dir[d] = listing["entries"]
            valid_expanded.append(d)
        except (PermissionError, ValueError, OSError):
            continue

    file_sizes: Dict[str, int] = {}
    missing_files: List[str] = []
    for sf in selected_files:
        norm = normalize_fs_path(sf)
        if not norm:
            continue
        try:
            st = os.stat(norm)
            if os.path.isfile(norm):
                file_sizes[norm] = int(st.st_size)
            else:
                missing_files.append(norm)
        except OSError:
            missing_files.append(norm)

    return {
        "roots": roots,
        "children_by_dir": children_by_dir,
        "expanded_dirs": valid_expanded,
        "file_sizes": file_sizes,
        "missing_files": missing_files,
    }


def read_and_hash_text_file(
    file_path: str,
    *,
    max_bytes: int = 32 * 1024 * 1024,
    allow_binary_ext: bool = False,
) -> Tuple[Optional[str], Optional[str], int, float, Optional[str]]:
    """
    Read a local file and return `(text, sha256_hex, size_bytes, mtime, skip_reason)`.

    Returns `(None, None, size_bytes, mtime, reason)` if the file is missing, oversized,
    or binary.
    """
    norm = normalize_fs_path(file_path)
    if not norm or not os.path.isfile(norm):
        return None, None, 0, 0.0, "missing"
    try:
        st = os.stat(norm)
        sz = int(st.st_size)
        mt = float(st.st_mtime)
    except OSError:
        return None, None, 0, 0.0, "unreadable"

    if not allow_binary_ext and is_binary_extension(norm):
        return None, None, sz, mt, "binary_ext"
    if sz > max_bytes:
        return None, None, sz, mt, "too_large"

    try:
        with open(norm, "rb") as f:
            raw_bytes = f.read()
    except OSError:
        return None, None, sz, mt, "unreadable"

    if not allow_binary_ext and is_binary_bytes(raw_bytes[:4096]):
        return None, None, sz, mt, "binary_content"

    sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8", errors="replace")
    return text, sha, sz, mt, None


def derive_folder_groups(
    selected_files: Iterable[str],
    selected_dirs: Iterable[str],
    file_sizes: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """
    Group selected files under their highest selected directories (or parent directories
    when individual files were picked) for concise display with per-folder edit actions.
    """
    files_norm = sorted({normalize_fs_path(f) for f in selected_files if normalize_fs_path(f)})
    dirs_norm = sorted(
        {normalize_fs_path(d) for d in selected_dirs if normalize_fs_path(d)},
        key=lambda p: (len(p), p),
    )

    # Keep only top-level selected directories (drop nested dirs covered by an ancestor).
    top_dirs: List[str] = []
    for d in dirs_norm:
        if any(d == anc or d.startswith(anc.rstrip(os.sep) + os.sep) for anc in top_dirs):
            continue
        top_dirs.append(d)

    sizes = file_sizes or {}
    groups: Dict[str, Dict[str, Any]] = {}
    for d in top_dirs:
        groups[d] = {
            "path": d,
            "name": os.path.basename(d.rstrip(os.sep)) or d,
            "is_dir": True,
            "file_count": 0,
            "total_bytes": 0,
        }

    for f in files_norm:
        sz = int(sizes.get(f, 0))
        if sz == 0 and f not in sizes:
            try:
                sz = int(os.path.getsize(f))
            except OSError:
                sz = 0
        matched_dir = None
        for d in top_dirs:
            prefix = d if d.endswith(os.sep) else (d + os.sep)
            if f.startswith(prefix):
                matched_dir = d
                break
        if matched_dir is not None:
            groups[matched_dir]["file_count"] += 1
            groups[matched_dir]["total_bytes"] += sz
        else:
            parent = os.path.dirname(f) or f
            if parent not in groups:
                groups[parent] = {
                    "path": parent,
                    "name": os.path.basename(parent.rstrip(os.sep)) or parent,
                    "is_dir": True,
                    "file_count": 0,
                    "total_bytes": 0,
                }
            groups[parent]["file_count"] += 1
            groups[parent]["total_bytes"] += sz

    out = [g for g in groups.values() if g["file_count"] > 0 or g["path"] in top_dirs]
    out.sort(key=lambda g: g["path"].lower())
    return out
