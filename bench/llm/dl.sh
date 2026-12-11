#!/usr/bin/env bash
# Usage: dl.sh <repo> <local-dir-name> <include-pattern>...
# Refuses to download if C: would drop below MIN_FREE_GB (default 50) afterwards.
set -uo pipefail
REPO="$1"; NAME="$2"; shift 2
MIN_FREE_GB="${MIN_FREE_GB:-50}"
HF=/opt/lss-bench/bin/hf
cd /mnt/c/lss/models || { echo "models dir /mnt/c/lss/models not found"; exit 1; }
INC=(); for p in "$@"; do INC+=(--include "$p"); done
SIZE_GB=$("$HF" download "$REPO" "${INC[@]}" --dry-run 2>/dev/null | sed -nE 's/.*totalling ([0-9.]+)([KMGT])\.?$/\1 \2/p' | awk '{f=$1; u=$2; if(u=="K")f/=1048576; else if(u=="M")f/=1024; else if(u=="T")f*=1024; printf "%.1f", f}' | head -1)
FREE_GB=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc '0-9')
echo "need=${SIZE_GB:-?}G free=${FREE_GB}G min_after=${MIN_FREE_GB}G"
if [ -z "$SIZE_GB" ] || awk -v f="$FREE_GB" -v s="$SIZE_GB" -v m="$MIN_FREE_GB" 'BEGIN{exit !(f - s < m)}'; then
  echo "REFUSED: not enough space on C: (or size unknown)"; exit 3
fi
START=$(date +%s)
"$HF" download "$REPO" "${INC[@]}" --local-dir "$NAME" 2>&1 | grep -vE 'it/s|B/s' | tail -5
echo "rc=${PIPESTATUS[0]} secs=$(( $(date +%s) - START ))"
du -sh "$NAME"; df -BG --output=avail /mnt/c | tail -1 | sed 's/^/C: free after = /'
