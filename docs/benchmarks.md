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
| Qwen4-35B-A3B Compact, Strata (cuda12), defaults | 3060 + RAM | 240 s | 9.5 s | 1.7 s | – | 37–62 | ~12 / ~22 GB | narration 2/3 |
| Qwen4-35B-A3B Compact, Strata (cuda12), `spec=2` | 3060 + RAM | 413 s | 9.3 s | 1.7 s | – | 36–59 | ~12 / ~22 GB | all pass |
| Qwen4-35B-A3B Compact, Strata (cuda12), `spec=5` | 3060 + RAM | 186 s | 9.1 s | 1.9 s | – | 37–62 | ~12 / ~22 GB | all pass |
| Qwen3.8-Flash-Next UD-IQ2_XS | 3060 + 2x 1080 Ti + RAM | 1732 s | 342 s | 26.8 s | 191 s | 0.5–2.7 | 25.6 / 35 GB | all pass |

"–" means the task was not run. Text-only tasks were not run on the VL models. "Checks" counts all 3 runs, warm-up included. All replies in every run were valid JSON. Rows marked Strata use a different engine (see Notes); all other rows use llama.cpp.

## All three tasks at once

The table above measures one model at a time. This test keeps `text_llm`, `vlm` and `asr` loaded on one GPU each and compares each task alone with all three running non-stop for 15 minutes. Every LLM request starts with a unique prefix, so no prompt is reused, as with a new video each time. That is one reason these times are longer than the warm times above.

| Task | Model | GPU | Alone | All three | Slowdown |
|---|---|---|---|---|---|
| highlight | Qwen4-35B-A3B UD-Q4_K_M | 3060 + RAM | 63 s | 220 s | 3.5x |
| narration | Qwen4-35B-A3B UD-Q4_K_M | 3060 + RAM | 11 s | 39 s | 3.4x |
| vision (4 frames, 540 px wide) | Qwen3-VL-8B Q4_K_M | 1080 Ti (display) | 15–17 s | 16–17 s | none |
| ASR, 17.5 s clip with speech | faster-whisper large-v3-turbo int8 | 1080 Ti | 1.7 s | 2.1 s | 1.3x |
| ASR, 12 s clip without speech | faster-whisper large-v3-turbo int8 | 1080 Ti | 0.55 s | 0.60 s | 1.1x |

Times are median wall times. The text rows rest on only 3–5 jobs each. No job failed, and every text check passed.

| GPU | Average load | Peak VRAM | Peak temperature |
|---|---|---|---|
| 3060 (text) | 22% | 10.6 GB | 67 °C |
| 1080 Ti, display (vision) | 57% | 8.9 GB | 81 °C |
| 1080 Ti (ASR) | 43% | 1.6 GB | 49 °C |

- **The CPU is the likely bottleneck, not the GPUs.** Unrelated work already kept the CPU about two-thirds busy before the test, and with all three tasks it reached 89%. The text model needs the CPU for the expert weights in RAM, so it suffers most. Expect a smaller slowdown on an otherwise idle machine.
- **Cap the saved-prompt cache.** llama-server keeps old prompts in system RAM, up to 8 GB per server by default. During this test the vision server grew from 1.5 to 9.5 GB and the text server from 15.4 to 19.6 GB. Every video has a different prompt, so `compose/llm-common.yaml` sets `--cache-ram 1024` (1 GB per model server). All results on this page were measured with the default, before the cap.

## Notes

- **MoE generation is CPU / RAM bound.** On the 35B-A3B runs GPU utilization stayed around 17%. Most expert weights sit in system RAM, so token generation speed depends on CPU and memory bandwidth, not the GPU. More cores or faster RAM help more than a faster GPU here.
- **Display GPU has less VRAM.** The 1080 Ti that drives the display has about 1 GB less free VRAM than an identical headless card. Budget for that when you assign a model to it.
- **Q8 spill.** Qwen3-VL-8B Q8_0 did not fit in the display GPU's free VRAM, so part of it ran from system RAM. Generation fell from ~35 to ~4.5 tok/s and vision took 62 s instead of 6.7 s. The quality check passed with both quants. When a model barely fits, a smaller quant that stays fully on the GPU is often much faster.
- **Timestamp format matters.** The first highlight run of Qwen4-35B-A3B Q4_K_M failed 3/3: the transcript used `MM:SS` timestamps, and the model returned clip times in a different unit than it was asked for. The transcript now gives `[start-end]` in plain seconds. After that change the same model passed 3/3, and the results above all use the seconds format. The pipeline should give the LLM plain seconds too.
- **Load time varies.** Loads were measured with a cold or partly warm OS file cache. One repeat load of Qwen4-35B-A3B Q4_K_M took about 25 minutes, so treat load times as rough. A resident model (README §5.5) pays this cost only once.
- **Qwen3.8-Flash-Next (75.8 GB at UD-IQ2_XS) barely fits.** It needs all 3 GPUs plus system RAM. With the default `--load-mode none` it failed twice with CUDA out of memory during load, also with `--fit-target 2048`. It loaded with `--load-mode mmap --fit-target 2048`, so its row uses those two extra flags. VRAM is the total over the 3 GPUs (about 9.7 + 8.1 + 8.0 GB). Generation ran at about 1.8 tok/s, so it was far slower than the 35B-A3B models.
- **Strata.** [Strata](https://github.com/Niko1221/Strata) 0.2.29 ran the same tasks with its own Compact pack of Qwen4-35B-A3B (16K context, 1 request at a time, int8 KV cache). It was about 4x faster than llama.cpp on the 3060 and processed prompts at about 730–865 tok/s. `spec` is the depth of its built-in draft model (`DRAFTING=mtp`, `STRATA_SET=spec=N`); 2 and 5 performed alike. One narration with default settings had 109 characters, over the limit of 100.
  - **Its Japanese is poor.** The checks behind the "all pass" above only measure length and format. The narrations often mix Chinese or English words, while llama.cpp's are fluent Japanese. See [strata-text.md](strata-text.md).
  - The `cuda13` image failed on the 3060 with `gdn_run(conv): no kernel image is available for execution on the device`; the `cuda12` image works.
  - Vision with the same pack on a 1080 Ti has no row: it loaded in 543 s, but the engine restarted during the test, two of three requests failed with HTTP 503, and the third took 795 s.
  - One server serves one model, so swapping models on a shared GPU means a restart. llama.cpp stays the default; [Strata can be switched on for the text slot](strata-text.md).
- **Run-to-run variance.** Warm wall times sometimes differ by 1.5–2x between runs (for example Qwen4 Q5_K_M vision: 53 s and 18 s). Use the table for broad comparisons, not small differences.

## Reproduce

See [bench/README.md](../bench/README.md). In short:

```bash
export LSS_HOST=user@gpu-host.example
export LSS_HOST_MODELS_DIR=<models folder as Docker on the GPU host sees it>
export LSS_HOST_BENCH_DIR=<folder holding bench.py and testdata/ on the GPU host>
bash bench/llm/run_candidate.sh <label> <gpu-uuid>[,<gpu-uuid>...] highlight,narration,vision <model.gguf> [<mmproj.gguf>]
```
