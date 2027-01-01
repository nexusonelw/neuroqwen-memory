#!/usr/bin/env bash
# Rebuild the vertical cut's audio/soundtrack.m4a from its own beat timeline,
# using the shared renderer in ../tools/make_music.py.
#   tools/build_music.sh            (uses ../../.venv/bin/python, override with PYTHON=…)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-../../.venv/bin/python}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
node tools/export_timeline.js > "$tmp/timeline.json"
"$PY" ../tools/make_music.py "$tmp/timeline.json" "$tmp/raw.wav"
ffmpeg -hide_banner -loglevel error -y -i "$tmp/raw.wav" \
  -af loudnorm=I=-16:TP=-1.5:LRA=11 -ar 44100 -c:a aac -b:a 192k -movflags +faststart audio/soundtrack.m4a
echo "wrote audio/soundtrack.m4a"
