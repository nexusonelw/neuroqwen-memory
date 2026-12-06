#!/usr/bin/env python3
"""
Executable architecture, packaging, and cross-platform invariant linter for NeuroQwen v9.

Replaces prose rules with fast (<0.5s), zero-model-load static checks.

Run:
    .venv/bin/python tools/lint_invariants.py
"""

from __future__ import annotations

import ast
import hashlib
import io
import re
import sys
import tokenize
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "neuroqwen"
SPEC_PATH = ROOT / "packaging" / "neuroqwen.spec"

EXCLUDED_HEAVY_DEPS = frozenset(
    {"torch", "tensorflow", "jax", "scipy", "pandas", "matplotlib", "datasets", "accelerate"}
)

# Read-only / control FastAPI routes that intentionally do not acquire `gpu_lock`.
# Notably, `api_ingest_cancel` MUST stay lock-free so it can interrupt in-flight ingest.
UNLOCKED_ENGINE_ROUTE_ALLOWLIST = frozenset(
    {
        "list_models",
        "api_runtime",
        "api_shutdown",
        "api_probe_health",
        "api_ingest_cancel",
        "api_get_lobe_project",
    }
)


def code_lines(path: Path) -> Dict[int, str]:
    """Executable tokens per line with comments and string literals removed."""
    source = path.read_text(encoding="utf-8")
    kept: Dict[int, List[str]] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE):
            continue
        if tok.type == getattr(tokenize, "FSTRING_START", -1):
            continue
        kept.setdefault(tok.start[0], []).append(tok.string)
    return {num: " ".join(parts) for num, parts in kept.items()}


def check_platform_compat_shims(pkg: Path = PKG) -> List[str]:
    """Enforce that memory telemetry, cache control, and atomic file replaces go through platform_compat."""
    errors: List[str] = []
    mlx_mem_re = re.compile(
        r"\bmx \. (get_active_memory|get_cache_memory|get_peak_memory|reset_peak_memory|clear_cache|set_cache_limit)\b"
    )
    for path in sorted(pkg.glob("*.py")):
        if path.name == "platform_compat.py":
            continue
        for ln, line in code_lines(path).items():
            if mlx_mem_re.search(line):
                errors.append(f"{path.name}:{ln}: bare MLX memory/cache call; use platform_compat shim")
            if "os . replace" in line:
                errors.append(f"{path.name}:{ln}: bare os.replace(); use platform_compat.atomic_replace()")
    return errors


def check_runtime_paths_and_frozen_boot(pkg: Path = PKG) -> List[str]:
    """Enforce frozen-binary safety rules in __main__.py, launcher.py, model_registry.py, and runtime_paths."""
    errors: List[str] = []

    # 1) __main__.py: absolute imports only + multiprocessing.freeze_support() before neuroqwen imports.
    main_path = pkg / "__main__.py"
    if main_path.is_file():
        main_src = main_path.read_text(encoding="utf-8")
        main_tree = ast.parse(main_src, filename=str(main_path))
        for node in ast.walk(main_tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                errors.append(
                    f"__main__.py:{node.lineno}: relative import breaks PyInstaller frozen entry point"
                )
        freeze_line = None
        first_nq_import_line = None
        for node in ast.walk(main_tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "freeze_support"
            ):
                freeze_line = min(freeze_line, node.lineno) if freeze_line else node.lineno
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("neuroqwen"):
                first_nq_import_line = (
                    min(first_nq_import_line, node.lineno) if first_nq_import_line else node.lineno
                )
            if isinstance(node, ast.Import) and any(
                a.name.startswith("neuroqwen") for a in node.names
            ):
                first_nq_import_line = (
                    min(first_nq_import_line, node.lineno) if first_nq_import_line else node.lineno
                )
        if freeze_line is None:
            errors.append("__main__.py: missing multiprocessing.freeze_support() call")
        elif first_nq_import_line is not None and freeze_line > first_nq_import_line:
            errors.append(
                f"__main__.py:{freeze_line}: freeze_support() must run before importing neuroqwen (line {first_nq_import_line})"
            )

    # 2) launcher.py: never import mlx at module top level (main thread owns GUI tray);
    #    must redirect std streams for Windows --noconsole builds.
    launcher_path = pkg / "launcher.py"
    if launcher_path.is_file():
        l_src = launcher_path.read_text(encoding="utf-8")
        l_tree = ast.parse(l_src, filename=str(launcher_path))
        for node in l_tree.body:
            if isinstance(node, ast.Import) and any(
                a.name == "mlx" or a.name.startswith("mlx.") for a in node.names
            ):
                errors.append(
                    f"launcher.py:{node.lineno}: top-level mlx import violates main-thread tray isolation"
                )
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mlx"):
                errors.append(
                    f"launcher.py:{node.lineno}: top-level mlx import violates main-thread tray isolation"
                )
        if "redirect_std_streams" not in l_src:
            errors.append("launcher.py: missing redirect_std_streams() for Windows --noconsole safety")

    # 2b) __init__.py: must NOT eagerly import mlx/platform_compat/layers/surgery/engram_v9
    #     at module top level, or `neuroqwen --device cpu` freezes NEURO_DEVICE before CLI parsing
    #     and touches MLX on thread 0 (violating main-thread tray isolation).
    init_path = pkg / "__init__.py"
    if init_path.is_file():
        init_tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
        eager_banned = {"mlx", "platform_compat", "layers", "surgery", "engram_v9"}
        for node in init_tree.body:
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in eager_banned:
                    errors.append(
                        f"__init__.py:{node.lineno}: eager import of `{node.module}` freezes NEURO_DEVICE before CLI parsing; use lazy __getattr__"
                    )
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in eager_banned:
                        errors.append(
                            f"__init__.py:{node.lineno}: eager import of `{a.name}` freezes NEURO_DEVICE before CLI parsing"
                        )

    # 3) model_registry.py: must enumerate mlx_lm.models via pkgutil.iter_modules (frozen PYZ safe).
    reg_path = pkg / "model_registry.py"
    if reg_path.is_file():
        reg_src = reg_path.read_text(encoding="utf-8")
        if "pkgutil.iter_modules" not in reg_src:
            errors.append(
                "model_registry.py: must enumerate mlx_lm.models via pkgutil.iter_modules for frozen builds"
            )

    # 4) No Path(__file__).parent(s) app-root lookups outside runtime_paths.py.
    for path in sorted(pkg.glob("*.py")):
        if path.name == "runtime_paths.py":
            continue
        for ln, line in code_lines(path).items():
            if "__file__" in line and "mlx_lm . __file__" not in line:
                errors.append(
                    f"{path.name}:{ln}: direct __file__ path resolution; use neuroqwen.runtime_paths"
                )

    return errors


def check_fastapi_metal_thread_safety(pkg: Path = PKG) -> List[str]:
    """
    Enforce Metal thread-safety in server.py:
      - Every FastAPI route must be `async def` (sync `def` runs on AnyIO worker threads and races Metal).
      - Every route touching `v9_engine` or `brain` must acquire `gpu_lock`, except the explicit allowlist.
      - `/api/ingest/cancel` must remain lock-free so cancel interrupts in-flight ingest.
    """
    errors: List[str] = []
    server_path = pkg / "server.py"
    if not server_path.is_file():
        return errors
    src = server_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(server_path))
    saw_cancel = False

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        route_decs = []
        for dec in node.decorator_list:
            d_src = ast.unparse(dec)
            if d_src.startswith("app.") and any(
                m in d_src for m in (".get(", ".post(", ".delete(", ".put(", ".patch(")
            ):
                route_decs.append(d_src)
        if not route_decs:
            continue

        if isinstance(node, ast.FunctionDef):
            errors.append(
                f"server.py:{node.lineno}: sync FastAPI route `{node.name}` races Metal threadpool; use `async def`"
            )

        body = ast.get_source_segment(src, node) or ""
        has_lock = "gpu_lock" in body
        touches_engine = ("v9_engine" in body) or ("brain" in body)
        is_cancel = any("/api/ingest/cancel" in d for d in route_decs)
        if is_cancel:
            saw_cancel = True
            if has_lock:
                errors.append(
                    f"server.py:{node.lineno}: `/api/ingest/cancel` must be lock-free so it can stop active ingest"
                )
        elif touches_engine and not has_lock and node.name not in UNLOCKED_ENGINE_ROUTE_ALLOWLIST:
            errors.append(
                f"server.py:{node.lineno}: route `{node.name}` touches engine/brain without `gpu_lock`"
            )

    if not saw_cancel:
        errors.append("server.py: expected lock-free `/api/ingest/cancel` route")
    return errors


def check_mlx_kernel_and_quant_safety(pkg: Path = PKG) -> List[str]:
    """
    Enforce MLX Metal kernel and 4-bit quantization invariants:
      - No `mx.broadcast_to` in layers.py (breaks row-contiguous `gated_delta_update` kernel).
      - No `.embed_tokens.weight.shape[-1]` (4-bit QuantizedEmbedding stores uint32 packed width).
      - No hardcoded 49152 / 131072 SDPA dequant thresholds in layers.py (must use platform_compat).
    """
    errors: List[str] = []
    layers_path = pkg / "layers.py"
    if layers_path.is_file():
        for ln, line in code_lines(layers_path).items():
            if "broadcast_to" in line:
                errors.append(
                    f"layers.py:{ln}: mx.broadcast_to creates 0-stride views that crash gated_delta_update; use mx.contiguous(mx.repeat(...))"
                )
            if re.search(r"\b(49152|131072)\b", line):
                errors.append(
                    f"layers.py:{ln}: hardcoded SDPA dequant limit; use DEQUANT_SDPA_SLOT_LIMIT / DEQUANT_SDPA_GAZE_LIMIT"
                )
    for path in sorted(pkg.glob("*.py")):
        for ln, line in code_lines(path).items():
            if "embed_tokens . weight . shape" in line:
                errors.append(
                    f"{path.name}:{ln}: reading embed_tokens.weight.shape returns packed uint32 width on 4-bit models"
                )
    return errors


def check_dependency_and_spec_hygiene(pkg: Path = PKG, spec_path: Path = SPEC_PATH) -> List[str]:
    """Enforce no heavy excluded dependency imports and validate PyInstaller spec critical entries."""
    errors: List[str] = []
    for path in sorted(pkg.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in EXCLUDED_HEAVY_DEPS:
                        errors.append(f"{path.name}:{node.lineno}: forbidden heavy import `{top}`")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in EXCLUDED_HEAVY_DEPS:
                    errors.append(f"{path.name}:{node.lineno}: forbidden heavy import `{top}`")

    if spec_path.is_file():
        spec = spec_path.read_text(encoding="utf-8")
        required_tokens = (
            '"mlx"',
            '"mlx_lm"',
            '"tokenizers"',
            '"safetensors"',
            'collect_data_files("transformers")',
            '"uvicorn.logging"',
            '"uvicorn.loops.auto"',
            '"uvicorn.protocols.http.auto"',
            '"uvicorn.lifespan.on"',
            '"mlx_lm.models"',
            '"LSUIElement": True',
            'target_arch="arm64"',
        )
        for tok in required_tokens:
            if tok not in spec:
                errors.append(f"packaging/neuroqwen.spec: missing required packaging entry `{tok}`")
        for dep in ("torch", "tensorflow", "jax", "scipy", "pandas", "matplotlib"):
            if f'"{dep}"' not in spec:
                errors.append(f"packaging/neuroqwen.spec: missing excluded heavy dep `{dep}`")

    # Enforce typed platform support floors in platform_compat.py and packaging scripts.
    compat_path = pkg / "platform_compat.py"
    if compat_path.is_file():
        compat_src = compat_path.read_text(encoding="utf-8")
        for required in ("PLATFORM_SUPPORT_FLOORS", "(14, 0)", "(2, 35)", "(10, 0)"):
            if required not in compat_src:
                errors.append(f"platform_compat.py: missing platform floor token `{required}`")

    pkg_dir = spec_path.parent
    script_checks = (
        ("build_macos.sh", ("Darwin", "arm64", "14.0")),
        ("build_linux.sh", ("Linux", "2.35")),
        ("build_windows.ps1", ("$IsWindows", "Major -lt 10", "X64", "Arm64")),
    )
    for script_name, tokens in script_checks:
        sp = pkg_dir / script_name
        if sp.is_file():
            content = sp.read_text(encoding="utf-8")
            for tok in tokens:
                if tok not in content:
                    errors.append(f"packaging/{script_name}: missing platform guard `{tok}`")
    return errors


def check_no_duplicate_docs(search_root: Path = ROOT) -> List[str]:
    """Flag byte-identical duplicate Markdown docs and dangling links to pruned docs."""
    errors: List[str] = []
    seen: Dict[str, Path] = {}
    skip_dirs = {".venv", "venv", "node_modules", "dist", "build", "__pycache__", ".git", "models"}
    for path in sorted(search_root.rglob("*.md")):
        if any(part in skip_dirs for part in path.parts):
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            errors.append(
                f"duplicate markdown doc: {path.relative_to(search_root)} == {seen[digest].relative_to(search_root)}"
            )
        else:
            seen[digest] = path

    # Ensure no dangling references to pruned markdown files remain in code/README.
    pruned_names = ("docs/DEPLOYMENT.md", "docs/PORTING.md", "TECHNICAL_REPORT.md")
    for sub in ("neuroqwen", "tools", "README.md"):
        target = search_root / sub
        paths = [target] if target.is_file() else (sorted(target.glob("*.py")) if target.is_dir() else [])
        for p in paths:
            if p.name == "lint_invariants.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pruned in pruned_names:
                if pruned in txt and not (search_root / pruned).exists():
                    errors.append(f"{p.relative_to(search_root)}: dangling reference to removed doc `{pruned}`")
    return errors


def run_all_checks(
    pkg: Path = PKG, spec_path: Path = SPEC_PATH, doc_root: Path = ROOT
) -> List[Tuple[str, List[str]]]:
    return [
        ("platform_compat_shims", check_platform_compat_shims(pkg)),
        ("runtime_paths_and_frozen_boot", check_runtime_paths_and_frozen_boot(pkg)),
        ("fastapi_metal_thread_safety", check_fastapi_metal_thread_safety(pkg)),
        ("mlx_kernel_and_quant_safety", check_mlx_kernel_and_quant_safety(pkg)),
        ("dependency_and_spec_hygiene", check_dependency_and_spec_hygiene(pkg, spec_path)),
        ("no_duplicate_docs", check_no_duplicate_docs(doc_root)),
    ]


def main() -> int:
    results = run_all_checks()
    total_err = 0
    for name, errs in results:
        if errs:
            total_err += len(errs)
            print(f"[FAIL] {name} ({len(errs)} violation(s)):")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"[OK]   {name}")
    return 1 if total_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
