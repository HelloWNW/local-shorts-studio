#!/usr/bin/env bash
# Usage: run_stress.sh <GPU-UUID> [burn_sec]
set -euo pipefail
UUID="$1"; BURN="${2:-600}"
DIR="${LSS_BENCH_DIR:-$(cd "$(dirname "$0")" && pwd)}"   # folder with gpu_stress.py; logs go here
VENV="${LSS_VENV:-/opt/lss-bench}"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q "cupy-cuda12x[ctk]"
fi
TS=$(date +%Y%m%d-%H%M%S)
MON="$DIR/monitor-$TS.csv"; OUT="$DIR/stress-$TS.log"
nvidia-smi -i "$UUID" --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv -l 5 > "$MON" &
MPID=$!
trap 'kill $MPID 2>/dev/null || true' EXIT
set +e
CUDA_VISIBLE_DEVICES="$UUID" BURN_SEC="$BURN" "$VENV/bin/python" -I "$DIR/gpu_stress.py" 2>&1 | tee "$OUT"
RC=${PIPESTATUS[0]}
set -e
echo "monitor: $MON"
echo "--- monitor summary (max temp / max power / min link width) ---"
tail -n +2 "$MON" | awk -F', ' '{t=$2+0; p=$3+0; w=$7+0; if(t>mt)mt=t; if(p>mp)mp=p; if(mw==""||w<mw)mw=w} END{print "maxTemp="mt"C maxPower="mp"W minLinkWidth=x"mw" samples="NR}'
exit $RC
