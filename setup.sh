#!/usr/bin/env bash
# Local Shorts Studio — bootstrap for the benchmark tooling (bench/)
# Usage: ./setup.sh
# Does not use sudo and does not install system packages.
set -euo pipefail

cd "$(dirname "$0")"

echo "=== Local Shorts Studio Setup ==="

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: '$1' is required but was not found on PATH. $2"
    exit 1
  fi
}

# Check prerequisites
need python3 "Install Python 3 (bench scripts use the standard library only)."
need ffmpeg  "Install ffmpeg; it is used to extract test frames."
need curl    "Install curl; it is used to download the test video."
need ssh     "Install an OpenSSH client; bench/llm/run_candidate.sh needs it."

# Regenerate the synthetic transcript (deterministic: fixed random seed)
echo "Generating bench/llm/testdata/transcript.json..."
python3 bench/llm/make_transcript.py

# Fetch and extract the vision test frames (skipped if already present)
FRAMES_DIR="bench/llm/testdata/frames"
if [ -d "$FRAMES_DIR" ] && [ "$(find "$FRAMES_DIR" -name '*.jpg' | wc -l | tr -d ' ')" -ge 4 ]; then
  echo "Test frames already present in $FRAMES_DIR, skipping download."
  echo "  (delete that folder and re-run ./setup.sh to fetch them again)"
else
  echo "Fetching test frames (Sintel, CC-BY 3.0)..."
  bash bench/llm/fetch_frames.sh
fi

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. GPU stability test (WSL/Linux GPU host): see bench/README.md"
echo "  2. LLM benchmark: export LSS_HOST=user@gpu-host, then see bench/README.md"
echo "  3. Using Claude Code? CLAUDE.md has the commands and architecture."
