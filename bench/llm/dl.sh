#!/usr/bin/env bash
# Usage: dl.sh <repo> <local-dir-name> <include-pattern>...
# Downloads into $LSS_MODELS_DIR. Refuses if that disk would drop below MIN_FREE_GB (default 50) afterwards.
set -uo pipefail
REPO="$1"; NAME="$2"; shift 2
MIN_FREE_GB="${MIN_FREE_GB:-50}"
HF="${HF_CLI:-/opt/lss-bench/bin/hf}"
MODELS_DIR="${LSS_MODELS_DIR:?set LSS_MODELS_DIR to the models folder}"
cd "$MODELS_DIR" || { echo "models dir $MODELS_DIR not found"; exit 1; }
INC=(); for p in "$@"; do INC+=(--include "$p"); done
SIZE_GB=$("$HF" download "$REPO" "${INC[@]}" --dry-run 2>/dev/null | sed -nE 's/.*totalling ([0-9.]+)([KMGT])\.?$/\1 \2/p' | awk '{f=$1; u=$2; if(u=="K")f/=1048576; else if(u=="M")f/=1024; else if(u=="T")f*=1024; printf "%.1f", f}' | head -1)
FREE_GB=$(df -BG --output=avail "$MODELS_DIR" | tail -1 | tr -dc '0-9')
echo "need=${SIZE_GB:-?}G free=${FREE_GB}G min_after=${MIN_FREE_GB}G"
if [ -z "$SIZE_GB" ] || awk -v f="$FREE_GB" -v s="$SIZE_GB" -v m="$MIN_FREE_GB" 'BEGIN{exit !(f - s < m)}'; then
  echo "REFUSED: not enough free space (or size unknown)"; exit 3
fi
START=$(date +%s)
"$HF" download "$REPO" "${INC[@]}" --local-dir "$NAME" 2>&1 | grep -vE 'it/s|B/s' | tail -5
echo "rc=${PIPESTATUS[0]} secs=$(( $(date +%s) - START ))"
du -sh "$NAME"; df -BG --output=avail "$MODELS_DIR" | tail -1 | sed 's/^/free after = /'
