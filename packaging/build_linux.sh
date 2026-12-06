#!/usr/bin/env bash
# Build the single-file `neuroqwen` ELF for Linux (CPU backend).
#
# Build on Ubuntu 22.04 / Debian 12 / RHEL 9 or newer. The mlx CPU wheels are
# manylinux_2_35, so the HOST needs glibc >= 2.35 and so does every target. Building
# on the oldest supported distro gives the widest forward compatibility; building on
# a newer one raises the glibc floor of the artifact.
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT="$PWD"
VENV="${VENV:-$PROJECT/.venv}"
PY="$VENV/bin/python"

[[ "$(uname -s)" == "Linux" ]] || { echo "error: run this on Linux." >&2; exit 1; }
[[ -x "$PY" ]] || { echo "error: no interpreter at $PY (set VENV=...)" >&2; exit 1; }

GLIBC="$(ldd --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo 0)"
if [[ "$(printf '%s\n2.35\n' "$GLIBC" | sort -V | head -1)" != "2.35" ]]; then
  echo "error: glibc $GLIBC < 2.35; mlx CPU wheels are manylinux_2_35." >&2
  echo "       Build on Ubuntu 22.04+, Debian 12+, RHEL/Rocky 9+." >&2
  exit 1
fi
echo "==> glibc $GLIBC (ok)"

echo "==> installing build dependencies"
uv pip install --python "$PY" "pyinstaller>=6.11" 2>/dev/null \
  || "$PY" -m pip install --upgrade "pyinstaller>=6.11"

echo "==> cleaning previous output"
rm -rf build dist

echo "==> freezing"
"$VENV/bin/pyinstaller" packaging/neuroqwen.spec --noconfirm --clean

BIN="dist/neuroqwen"
[[ -f "$BIN" ]] || { echo "error: $BIN was not produced" >&2; exit 1; }
chmod +x "$BIN"
echo "==> result"
du -sh "$BIN"

cat <<'NOTE'

Headless usage
  ./neuroqwen --headless --host 0.0.0.0 --port 8765 \
              --model /srv/models/Qwen3.5-2B-MLX-4bit \
              --data-dir /var/lib/neuroqwen

  The tray is never loaded without DISPLAY/WAYLAND_DISPLAY, so --headless is
  implied on a bare server; pass it anyway in unit files to be explicit.

Performance
  There is no Metal here. Qwen3.5 linear layers fall back from the fused Metal
  kernel to an op loop, so a 9B-4bit model generates roughly 1-4 tok/s. Prefer
  Qwen3.5-2B-4bit or Qwen3.5-0.8B-4bit, or a high-core-count server CPU.
NOTE
