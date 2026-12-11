#!/usr/bin/env bash
# Run one benchmark candidate on the GPU server over SSH (set LSS_HOST=user@host).
# Usage: run_candidate.sh <label> <gpu-uuids-comma> <tasks> <model-path-under-/models> [mmproj-path] [-- extra llama-server args]
set -uo pipefail
LABEL="$1"; GPUS="$2"; TASKS="$3"; MODEL="$4"; shift 4
MMPROJ=""; if [ $# -gt 0 ] && [ "$1" != "--" ]; then MMPROJ="$1"; shift; fi
[ "${1:-}" = "--" ] && shift
EXTRA="$*"
H="${LSS_HOST:?set LSS_HOST=user@host of the GPU server}"
HM="${LSS_HOST_MODELS_DIR:?set LSS_HOST_MODELS_DIR to the models folder as docker on the GPU host sees it}"
HB="${LSS_HOST_BENCH_DIR:?set LSS_HOST_BENCH_DIR to the folder holding bench.py and testdata/ on the GPU host}"
IMG="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1}"
LOG="$(cd "$(dirname "$0")" && pwd)/logs"; mkdir -p "$LOG"
R() { ssh -o BatchMode=yes "$H" "$1" 2>&1 | sed 's/\r$//'; }

MM_ARG=""; [ -n "$MMPROJ" ] && MM_ARG="--mmproj /models/$MMPROJ"
echo "### $LABEL  gpus=$GPUS tasks=$TASKS model=$MODEL mmproj=${MMPROJ:-none} extra=$EXTRA"
R "docker network create lss-bench" >/dev/null
R "docker rm -f lss-llm" >/dev/null
T0=$(date +%s)
R "docker run -d --name lss-llm --network lss-bench --gpus all -e CUDA_VISIBLE_DEVICES=$GPUS -v \"$HM\":/models --entrypoint /app/llama-server $IMG -m /models/$MODEL $MM_ARG --host 0.0.0.0 --port 8080 -c 16384 -np 1 --fit on --fit-ctx 16384 --load-mode none --jinja $EXTRA" >/dev/null
for _ in $(seq 1 360); do
  st=$(R "docker exec lss-llm curl -s -o /dev/null -w %{http_code} http://localhost:8080/health" | tail -1)
  [ "$st" = "200" ] && break
  running=$(R "docker inspect -f {{.State.Running}} lss-llm" | tail -1)
  [ "$running" != "true" ] && { echo "SERVER EXITED"; R "docker logs --tail 40 lss-llm"; R "docker rm -f lss-llm" >/dev/null; exit 1; }
  sleep 5
done
LOAD=$(( $(date +%s) - T0 ))
echo "load_s=$LOAD"
R "docker logs lss-llm" > "$LOG/$LABEL.server.log"
grep -E "fit|offload|model buffer size|KV buffer|CUDA[0-9].*buffer|CPU.*buffer|n_ctx|flash" "$LOG/$LABEL.server.log" | tail -25
echo "--- memory after load ---"
R "nvidia-smi --query-gpu=uuid,memory.used,memory.total --format=csv,noheader"
R "docker stats --no-stream --format {{.Name}}={{.MemUsage}} lss-llm"
R "docker run --rm --network lss-bench -v \"$HB\":/b python:3-alpine python /b/bench.py --url http://lss-llm:8080 --label $LABEL --tasks $TASKS --repeat 3" | tee "$LOG/$LABEL.bench.txt"
echo "--- peak memory ---"
R "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader"
R "docker stats --no-stream --format {{.Name}}={{.MemUsage}} lss-llm"
R "docker logs lss-llm" > "$LOG/$LABEL.server.log"
R "docker rm -f lss-llm" >/dev/null
echo "LOADSEC $LABEL $LOAD" >> "$LOG/loadtimes.txt"
echo "### done $LABEL"
