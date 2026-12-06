#!/usr/bin/env bash
# Build NeuroQwen.app (Apple Silicon only) and optionally a .dmg.
#
# mlx 0.32+ publishes no macOS x86_64 wheel, so Intel Macs are out of scope: the
# bundle is arm64 and requires macOS 14.0+.
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT="$PWD"
VENV="${VENV:-$PROJECT/.venv}"
PY="$VENV/bin/python"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "error: run this on macOS; PyInstaller cannot cross-compile." >&2
  exit 1
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "error: Apple Silicon required (no macOS x86_64 wheel exists for mlx 0.32+)." >&2
  exit 1
fi
[[ -x "$PY" ]] || { echo "error: no interpreter at $PY (set VENV=...)" >&2; exit 1; }

echo "==> installing build dependencies"
"$PY" -m pip install --quiet --upgrade "pyinstaller>=6.11" >/dev/null 2>&1 \
  || uv pip install --python "$PY" "pyinstaller>=6.11"

echo "==> cleaning previous output"
rm -rf build dist

echo "==> freezing"
"$VENV/bin/pyinstaller" packaging/neuroqwen.spec --noconfirm --clean

APP="dist/NeuroQwen.app"
[[ -d "$APP" ]] || { echo "error: $APP was not produced" >&2; exit 1; }

echo "==> ad-hoc signing (keeps the bundle launchable on this machine)"
codesign --force --deep --sign - "$APP" 2>/dev/null || \
  echo "    note: codesign unavailable; run 'xattr -cr $APP' on the target Mac"

echo "==> result"
du -sh "$APP"
echo "    $PWD/$APP"

if [[ "${MAKE_DMG:-0}" == "1" ]]; then
  echo "==> packing dmg"
  rm -f dist/NeuroQwen.dmg
  hdiutil create -volname NeuroQwen -srcfolder "$APP" -ov -format UDZO dist/NeuroQwen.dmg
  du -sh dist/NeuroQwen.dmg
fi

cat <<'NOTE'

Distribution notes
  * Unsigned bundles are blocked by Gatekeeper after transfer. For internal use the
    recipient runs:  xattr -cr /Applications/NeuroQwen.app
    For public distribution you need an Apple Developer ID plus notarisation.
  * The app is menu-bar resident (LSUIElement), so no Dock icon appears.
  * Model weights are NOT bundled. On first launch the app opens the workbench with
    its model manager: pick a model found on disk, or paste the absolute path of any
    local MLX directory. Paths are remembered in
    ~/Library/Application Support/NeuroQwen/brain_state_v9/models_registry.json
    and several can be registered and switched between (one resident at a time).
NOTE
