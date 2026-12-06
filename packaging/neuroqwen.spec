# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for all three targets. Build on the target platform —
PyInstaller cannot cross-compile, and neither can the MLX backend libraries.

    pyinstaller packaging/neuroqwen.spec --noconfirm

Produces, depending on host:
    macOS    dist/NeuroQwen.app          (one-dir .app, LSUIElement menu-bar only)
    Windows  dist/NeuroQwen.exe          (one-file, no console window)
    Linux    dist/neuroqwen              (one-file, console)

Model weights are never bundled. They are discovered at runtime by
``neuroqwen.runtime_paths.model_dirs()``.

Why each collection below is required — every one of these is a crash, not a
nicety:

``mlx``        ships the native backend as data, not as an importable module:
               ``libmlx.dylib`` + ``mlx.metallib`` on macOS, ``libmlx.so`` on
               Linux, ``mlx.dll`` on Windows. Without ``collect_all`` the import
               succeeds and the first array allocation fails.
``mlx_lm``     resolves architectures by importing ``mlx_lm.models.<model_type>``
               at load time. A static analyser sees no reference to any of them,
               so none are collected and every model fails as "unsupported".
``tokenizers`` / ``safetensors``  carry compiled Rust extensions.
``transformers``  reads JSON/template data files at runtime.
``uvicorn``    picks its event loop, HTTP protocol and lifespan implementation by
               string name, so none of them are statically reachable.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files

SPEC_DIR = Path(SPECPATH).resolve()
PROJECT = SPEC_DIR.parent
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"

binaries = []
datas = []
hiddenimports = []

# Native backends + dynamically imported model classes.
for package in ("mlx", "mlx_lm", "tokenizers", "safetensors"):
    pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hidden

# The macOS Metal backend lives in a separate distribution.
if IS_MAC:
    for package in ("mlx_metal",):
        try:
            pkg_datas, pkg_binaries, pkg_hidden = collect_all(package)
            datas += pkg_datas
            binaries += pkg_binaries
            hiddenimports += pkg_hidden
        except Exception:
            pass  # older wheels fold Metal into `mlx` itself

datas += collect_data_files("transformers")

# Uvicorn's auto-selected implementations, chosen by string at startup.
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    # Tray backend, imported lazily per platform by `neuroqwen.launcher`.
    # Pillow is a pystray dependency and is not installed on macOS, so listing it
    # unconditionally makes every macOS build log two spurious hidden-import errors.
    "rumps" if IS_MAC else "pystray",
    # `neuroqwen.model_registry` enumerates these through pkgutil, not by import.
    "mlx_lm.models",
    "mlx_lm.utils",
]
if not IS_MAC:
    hiddenimports += ["PIL.Image", "PIL.ImageDraw"]

# Tray icon, read via `runtime_paths.bundle_dir()`.
icon_png = SPEC_DIR / "assets" / "tray.png"
if icon_png.is_file():
    datas += [(str(icon_png), "packaging/assets")]

block_cipher = None

a = Analysis(
    [str(PROJECT / "neuroqwen" / "__main__.py")],
    pathex=[str(PROJECT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    # Heavy transitive deps that nothing in this program touches. Each one saves
    # 30-150 MB and, in torch's case, several seconds of cold start.
    excludes=[
        "torch", "tensorflow", "jax", "matplotlib", "scipy", "pandas",
        "IPython", "notebook", "pytest", "tkinter", "datasets", "accelerate",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

if IS_MAC:
    # One-dir: a 200 MB --onefile bundle re-extracts to a temp dir on every launch,
    # which for a tray app the user opens repeatedly is the wrong trade.
    exe = EXE(
        pyz, a.scripts, [],
        exclude_binaries=True,
        name="NeuroQwen",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        target_arch="arm64",  # mlx 0.32+ publishes no macOS x86_64 wheel
    )
    coll = COLLECT(
        exe, a.binaries, a.zipfiles, a.datas,
        strip=False, upx=False, name="NeuroQwen",
    )
    app = BUNDLE(
        coll,
        name="NeuroQwen.app",
        icon=str(SPEC_DIR / "assets" / "NeuroQwen.icns")
        if (SPEC_DIR / "assets" / "NeuroQwen.icns").is_file()
        else None,
        bundle_identifier="com.neuroqwen.studio",
        info_plist={
            # Menu-bar resident: no Dock tile, no app switcher entry.
            "LSUIElement": True,
            "CFBundleName": "NeuroQwen",
            "CFBundleDisplayName": "NeuroQwen",
            "CFBundleShortVersionString": "9.1.0",
            "CFBundleVersion": "9.1.0",
            "LSMinimumSystemVersion": "14.0",
            "NSHighResolutionCapable": True,
        },
    )
else:
    exe = EXE(
        pyz, a.scripts, a.binaries, a.zipfiles, a.datas, [],
        name="NeuroQwen" if IS_WIN else "neuroqwen",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        runtime_tmpdir=None,
        # Windows: no console window. Linux: keep stdout, it is a server binary.
        console=not IS_WIN,
        icon=str(SPEC_DIR / "assets" / "NeuroQwen.ico")
        if IS_WIN and (SPEC_DIR / "assets" / "NeuroQwen.ico").is_file()
        else None,
    )
