# Benchmark tooling

Two benchmarks used to choose GPUs and models for the planned service described in the top-level [README](../README.md). They are not part of a running server.

- `gpu/`: single-GPU stability test (CuPy). Runs under WSL/Linux.
- `llm/`: task benchmark against a llama.cpp OpenAI-compatible server. `bench.py` uses only the Python standard library.

Run `./setup.sh` from the repository root first. It checks for `python3`, `ffmpeg`, `curl`, and `ssh`, regenerates `llm/testdata/transcript.json`, and fetches the vision test frames.

## Requirements

| Piece | Needs |
|---|---|
| Workstation | `python3`, `ffmpeg`, `curl`, `ssh` (checked by `setup.sh`) |
| GPU stress test | WSL2 with an NVIDIA driver that supports CUDA in WSL, `python3 -m venv`, network access on first run (installs `cupy-cuda12x`) |
| LLM benchmark | GPU host reachable over SSH with key-based login (`BatchMode=yes`, so no password prompts), Docker with GPU support (`docker run --gpus all`), GGUF models on disk |
| Model download (`dl.sh`) | Hugging Face CLI (`hf`) in `/opt/lss-bench`. `run_stress.sh` does not install it. |

### Host layout the scripts expect

The scripts take their folders from environment variables:

| Machine | Path | Used by |
|---|---|---|
| GPU machine | `LSS_BENCH_DIR` (default: the script's folder; must contain `gpu_stress.py`; logs are written here) | `gpu/run_stress.sh` |
| GPU machine | `LSS_VENV` (default `/opt/lss-bench`, Python venv created on first run; `HF_CLI` overrides the `hf` path) | `gpu/run_stress.sh`, `llm/dl.sh` |
| GPU machine | `LSS_MODELS_DIR` (download target) | `llm/dl.sh` |
| GPU host | `LSS_HOST_MODELS_DIR`: the same models folder as Docker on the GPU host sees it, mounted at `/models` | `llm/run_candidate.sh` |
| GPU host | `LSS_HOST_BENCH_DIR`, mounted at `/b` (copy `llm/bench.py` and `llm/testdata/` here) | `llm/run_candidate.sh` |

## GPU stability test

`gpu/gpu_stress.py` runs on one GPU, selected by UUID. `gpu/run_stress.sh` wraps it: it sets `CUDA_VISIBLE_DEVICES`, starts an `nvidia-smi` monitor, and prints a summary.

```bash
# On the GPU machine: run from a checkout (gpu_stress.py sits next to run_stress.sh),
# or copy both scripts into a folder and point LSS_BENCH_DIR at it

# Find the UUID of the GPU under test
nvidia-smi -L

# Run for 600 seconds (default); replace the placeholder UUID
bash bench/gpu/run_stress.sh GPU-00000000-0000-0000-0000-000000000000 600
```

Environment variables read by `gpu_stress.py`:

| Variable | Default | Meaning |
|---|---|---|
| `BURN_SEC` | `600` | Length of the SGEMM burn phase (`run_stress.sh` sets it from its second argument) |
| `MEM_PASSES` | `3` | Number of passes over the VRAM pattern test |
| `MEM_FRACTION` | `0.85` | Fraction of free VRAM used by the pattern test |

Phases, in order: device query, PCIe bandwidth, VRAM pattern test, SGEMM burn with result check.

### Metrics

| Metric | What it means |
|---|---|
| `PCIe H2D` / `D2H` (GB/s) | Throughput of 256 MiB copies between pinned host memory and the GPU. Much lower than the link should allow suggests a link or slot problem. Compare with the monitor's PCIe gen and width. |
| `VRAM ... errors` | Words that did not read back what was written. The test writes four bit patterns across about 85% of free VRAM and checks each one. Any error is a FAIL. |
| `SGEMM ... TFLOPS` | Average FP32 matrix-multiply throughput (n = 8192) since the burn started. A steady decline over time points to thermal or power throttling. |
| `RESULT MISMATCH` / `sgemm_mismatches` | Every 10th product is compared bit-for-bit with a reference. Any difference is a computation error and a FAIL. |
| `monitor-*.csv` | Sampled every 5 s: temperature, power draw, SM and memory clocks, PCIe gen and width, utilization, memory used, and active throttle reasons. |
| `maxTemp`, `maxPower`, `minLinkWidth` | Summary of the monitor CSV, printed at the end of `run_stress.sh`. |

Exit codes: `0` PASS, `1` a data mismatch was found, `2` a CUDA runtime error. `run_stress.sh` returns the exit code of the Python process. A warning is printed if more than one device is visible, which means the UUID pinning did not take effect.

## LLM benchmark

The benchmark has two parts:

1. `llm/run_candidate.sh` runs on your workstation. Over SSH it starts a llama.cpp server container on the GPU host, waits for `/health`, and then runs `bench.py` in a second container on the same Docker network. It saves logs to `llm/logs/`, which is ignored by git.
2. `llm/bench.py` sends chat requests to the server and writes one JSON line per run to `results.jsonl`.

Results measured on the reference build are in [docs/benchmarks.md](../docs/benchmarks.md).

### Environment variables

| Variable | Required | Default | Meaning |
|---|---|---|---|
| `LSS_HOST` | yes (for `run_candidate.sh`) | none | SSH target of the GPU host, in the form `user@host` |
| `LLAMA_IMAGE` | no | `ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1` | llama.cpp image to run on the GPU host |

### Example: one candidate

```bash
export LSS_HOST=user@gpu-host.example

# label, GPU UUIDs (comma-separated), tasks, model path under /models, [mmproj path or --], [-- extra llama-server args]
bash bench/llm/run_candidate.sh example-7b \
  GPU-00000000-0000-0000-0000-000000000000 \
  highlight,narration,vision \
  example/text-model-Q4_K_M.gguf \
  example/mmproj-f16.gguf
```

For a text-only model, omit the mmproj argument. To add extra `llama-server` flags without an mmproj file, write `--` directly after the model path, for example `... example/text-model-Q4_K_M.gguf -- <flags>`.

### Example: run `bench.py` against any OpenAI-compatible server

`bench.py` has no third-party dependencies. Its defaults point at container paths, so pass `--data` and `--out` when you run it locally:

```bash
python3 bench/llm/bench.py \
  --url http://gpu-host.example:8080 \
  --label example-7b \
  --tasks highlight,narration,vision \
  --repeat 3 \
  --data bench/llm/testdata \
  --out results.jsonl
```

The `vision` task reads `testdata/frames/*.jpg`. Run `./setup.sh` first, or it sends no images.

### Tasks

Each task runs `--repeat` times (default 3). The first run is a warm-up. The summary reports the median wall time of the remaining runs.

| Task | Input | Output | Check |
|---|---|---|---|
| `highlight` | 15-minute synthetic cooking transcript (`testdata/transcript.json`) | Up to 3 clips as schema-constrained JSON | `top1_hits_planted_highlight`: the top clip overlaps the planted highlight (460–506 s) by at least 50% |
| `narration` | Japanese subtitles and a scene note | Japanese narration and title as JSON | `narration_chars` (at most 100 is the target), `within_100`, `title_chars` |
| `vision` | 4 frames from the Sintel trailer | Scene description as JSON | `reads_title_SINTEL`: the title card text "SINTEL" is read |

### Metrics

Each line in `results.jsonl` has these fields:

| Field | Meaning |
|---|---|
| `wall_s` | Wall-clock time of one request, including prompt processing and generation |
| `pp_tps` | Prompt-processing speed in tokens per second, from the server's `timings` |
| `tg_tps` | Generation speed in tokens per second, from the server's `timings` |
| `prompt_tokens`, `completion_tokens` | Token counts from the server's usage report |
| `valid_json` | Whether the reply parsed as JSON. Each request asks for JSON-schema output, so `false` means the model or server did not honor the request. |
| `check` | The task-specific check listed above |
| `error` | Present if the request failed |

`run_candidate.sh` also prints the model load time (`load_s`) and GPU memory before and after the run. Load times are appended to `llm/logs/loadtimes.txt`.

### Other scripts

- `llm/dl.sh <hf-repo> <local-dir> <include-pattern>...` downloads a model into `$LSS_MODELS_DIR`. It refuses to download if that disk would have less than `MIN_FREE_GB` (default 50) free afterwards. Example: `bash bench/llm/dl.sh example-org/example-model-GGUF example-model "*Q4_K_M*"`.
- `llm/make_transcript.py` regenerates the synthetic transcript. The output is deterministic.
- `llm/fetch_frames.sh` downloads the Sintel trailer and extracts the four frames used by the `vision` task.

## Credits

The vision test frames come from *Sintel* (© Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), https://durian.blender.org). `llm/fetch_frames.sh` downloads the trailer at setup time. The video and extracted frames are not stored in this repository.

The transcript (`llm/testdata/transcript.json`) is synthetic and was generated by `llm/make_transcript.py`.
