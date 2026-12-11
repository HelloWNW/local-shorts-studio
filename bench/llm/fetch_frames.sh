#!/usr/bin/env bash
# Download the Sintel trailer (c) Blender Foundation, CC-BY 3.0, https://durian.blender.org
# and extract the 4 test frames used by bench.py's vision task into testdata/frames/.
set -euo pipefail
cd "$(dirname "$0")"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
curl -fsSL -o "$TMP/sintel.mp4" https://download.blender.org/durian/trailer/sintel_trailer-480p.mp4
mkdir -p testdata/frames
for t in 8 20 31 42; do
  ffmpeg -v error -y -ss "$t" -i "$TMP/sintel.mp4" -frames:v 1 -vf scale=448:-2 -q:v 3 "testdata/frames/f_$t.jpg"
done
ls testdata/frames
