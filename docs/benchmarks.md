# LLM / VLM benchmark results

Measured timings for the `text_llm` and `vlm` tasks on one reference machine. Use them to choose models for your own GPUs (README §2.3). This page makes no recommendation: the numbers depend heavily on the hardware, and the choice is yours.

## Method

**Hardware.** RTX 3060 12 GB + 2x GTX 1080 Ti 11 GB, plus system RAM for MoE expert weights. One of the 1080 Ti cards also drives the display, so about 1 GB less VRAM is free on it. Each run is pinned to one or more GPUs by UUID with `CUDA_VISIBLE_DEVICES`. The other GPUs stay idle.

**Runtime.** llama.cpp server in Docker (`ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1`, a CUDA 12 build), started by [`bench/llm/run_candidate.sh`](../bench/llm/run_candidate.sh) with:

```
-c 16384 -np 1 --fit on --fit-ctx 16384 --load-mode none --jinja [--mmproj <file>]
```

`--fit on` keeps attention and the KV cache on the GPU and moves whatever does not fit (for MoE models, the expert weights) to system RAM. No other flags were tuned.

**Tasks and checks.** [`bench/llm/bench.py`](../bench/llm/bench.py) sends OpenAI-compatible chat requests with a JSON schema at temperature 0.3:

| Task | Input | Check |
|---|---|---|
| `highlight` | 15-minute synthetic cooking-stream transcript with a planted highlight at 460–506 s | The top clip overlaps the planted highlight by at least 50% |
| `narration` | Japanese subtitles + an English scene note | Japanese narration of at most 100 characters, plus a title |
| `vision` | 4 frames from the Sintel trailer (CC-BY, Blender Foundation) | The title card text "SINTEL" is read |

**Warm vs cold.** Each task runs 3 times. The first run is a warm-up (it includes prompt-cache and CUDA-graph setup) and is left out. Times below are the **median wall time of the 2 warm runs**. Wall time covers the whole request: prompt processing plus generation.

**Load** is the time from `docker run` until `/health` returns 200, read from local disk. It includes `--fit` placement and moving weights to the GPU.

## Results

| Model | GPUs | Load | Highlight | Narration | Vision | tg tok/s | VRAM / RAM | Checks |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M | 3060 + RAM | 423 s | 37 s | 6.3 s | 37 s | 8–10 | 10.8 / 15 GB | all pass |
| Qwen4-35B-A3B UD-Q5_K_M | 3060 + RAM | 496 s | 48 s | 8.3 s | 35 s | 5–7 | 10.8 / 18 GB | all pass |
| Qwen3.5-35B-A3B Q4_K_M | 3060 + RAM | 288 s | 42 s | 10.6 s | 37 s | 8–10 | 10.7 / 14 GB | highlight 2/3 |
| Qwen3-VL-8B Q4_K_M | 1080 Ti (display) | 126 s | – | – | 6.7 s | ~35 | 8.6 / 1 GB | pass |
| Qwen3-VL-8B Q8_0 | 1080 Ti (display) | 177 s | – | – | 62 s | ~4.5 | 9.4 / 3.9 GB (spill) | pass |
| Qwen3-VL-30B-A3B Q4_K_M | 1080 Ti (display) + RAM | 319 s | – | – | 31 s | ~5.4 | 9.4 / 12.3 GB | pass |
| Qwen3.8-Flash-Next UD-IQ2_XS | 3060 + 2x 1080 Ti + RAM | 1732 s | 342 s | 26.8 s | 191 s | 0.5–2.7 | 25.6 / 35 GB | all pass |

"–" means the task was not run. Text-only tasks were not run on the VL models. "Checks" counts all 3 runs, warm-up included. All replies in every run were valid JSON.

## Notes

- **MoE generation is CPU / RAM bound.** On the 35B-A3B runs GPU utilization stayed around 17%. Most expert weights sit in system RAM, so token generation speed depends on CPU and memory bandwidth, not the GPU. More cores or faster RAM help more than a faster GPU here.
- **Display GPU has less VRAM.** The 1080 Ti that drives the display has about 1 GB less free VRAM than an identical headless card. Budget for that when you assign a model to it.
- **Q8 spill.** Qwen3-VL-8B Q8_0 did not fit in the display GPU's free VRAM, so part of it ran from system RAM. Generation fell from ~35 to ~4.5 tok/s and vision took 62 s instead of 6.7 s. The quality check passed with both quants. When a model barely fits, a smaller quant that stays fully on the GPU is often much faster.
- **Timestamp format matters.** The first highlight run of Qwen4-35B-A3B Q4_K_M failed 3/3: the transcript used `MM:SS` timestamps, and the model returned clip times in a different unit than it was asked for. The transcript now gives `[start-end]` in plain seconds. After that change the same model passed 3/3, and the results above all use the seconds format. The pipeline should give the LLM plain seconds too.
- **Load time varies.** Loads were measured with a cold or partly warm OS file cache. One repeat load of Qwen4-35B-A3B Q4_K_M took about 25 minutes, so treat load times as rough. A resident model (README §5.5) pays this cost only once.
- **Qwen3.8-Flash-Next (75.8 GB at UD-IQ2_XS) barely fits.** It needs all 3 GPUs plus system RAM. With the default `--load-mode none` it failed twice with CUDA out of memory during load, also with `--fit-target 2048`. It loaded with `--load-mode mmap --fit-target 2048`, so its row uses those two extra flags. VRAM is the total over the 3 GPUs (about 9.7 + 8.1 + 8.0 GB). Generation ran at about 1.8 tok/s, so it was far slower than the 35B-A3B models.
- **Run-to-run variance.** Warm wall times sometimes differ by 1.5–2x between runs (for example Qwen4 Q5_K_M vision: 53 s and 18 s). Use the table for broad comparisons, not small differences.

## Reproduce

See [bench/README.md](../bench/README.md). In short:

```bash
export LSS_HOST=user@gpu-host.example
export LSS_HOST_MODELS_DIR=<models folder as Docker on the GPU host sees it>
export LSS_HOST_BENCH_DIR=<folder holding bench.py and testdata/ on the GPU host>
bash bench/llm/run_candidate.sh <label> <gpu-uuid>[,<gpu-uuid>...] highlight,narration,vision <model.gguf> [<mmproj.gguf>]
```
