# Pipeline scheduling: 1, 2 or 3 GPUs

How the pipeline uses the GPUs when **3 videos are queued in a row**, where GPUs sit **idle**, and where the **voice-over (TTS)** fits. The output language is configurable (any language), so TTS is a multilingual neural model and may run on a GPU.

- [1 GPU](gpu-1.md)
- [2 GPUs](gpu-2.md)
- [3 GPUs](gpu-3.md)

## Summary

| GPUs | Best layout found | 3 videos done | First video done | Baseline (TTS on CPU / naive) |
|---|---|---|---|---|
| [1 GPU](gpu-1.md) | batched by stage, TTS on GPU 1 after the LLM batch | **16:42** | 15:12 | 25:06 |
| [2 GPUs](gpu-2.md) | 4B vision model, TTS on GPU 2 | **8:58** | 6:51 | 9:55 |
| [3 GPUs](gpu-3.md) | TTS on GPU 2 next to the vision model | **8:05** | 5:05 | 8:55 |

What decides it:

1. **Model swaps are the biggest cost on 1 GPU** (the text LLM takes ~4 minutes to load). Batch the queue by stage so each model loads once per queue.
2. **VRAM, not compute, decides where TTS can go.** Put it on the GPU that has both free memory and idle time: GPU 1 after the LLM batch (1 GPU), GPU 2 with a smaller vision model (2 GPUs), GPU 2 next to the vision model (3 GPUs).
3. **The text-LLM GPU is the critical path** once there are 2+ GPUs (highlight, translate, script). DeepL translation or a faster text model shortens it most.
4. **The CPU becomes a bottleneck** when it renders and voices every video; moving TTS to a GPU frees it.

## What the orchestrator does

It keeps all queued jobs in flight and runs their stages as they become ready; every video is delivered as soon as it is done.

- **A GPU whose models all fit on it at once** (asked of the broker, which knows the card's capacity): each model serves its own queue, oldest job first. Nothing is swapped, so there is no reason to batch.
- **A GPU whose models do not fit together:** one stage at a time, batched by model, to keep swaps rare.
- **Jobs on the same source** (the same URL in two languages) share download, ASR, reframe, scene description and text positions. The second job copies the files of the first. Results are kept in memory for 6 hours, and a restart forgets them.
- **A stage that needs no model for this job** (a short video is not searched for highlights, subtitles already in the target language, lines that fit) does not queue for a GPU.
- **Exact positions of burned-in text** (`locate`, one vision request per frame) only matter for placing subtitles. The script starts without them, and they give way to the next job's scene until the voice is ready.
- **Renders** run `render.concurrency` (2) at a time.

`job.json` `timings` has for every finished stage:

| Field | Meaning |
|---|---|
| `queued_at` | its inputs were ready |
| `start`, `end`, `seconds` | the run, after the GPU lease was granted |
| `wait_sec` | waiting between `queued_at` and `end`: for its turn, a lease, a busy service or a retry |
| `work_sec` | `seconds` without the waits inside the stage |
| `gpu_wait_sec` | the part of `wait_sec` spent on a GPU lease |
| `lane` | the GPU, or `net`, `local`, `render` |
| `shared_from` | the job it was copied from |

`live` lists the stages that wait (`queued_at`) or run (`queued_at`, `start`, `lane`) right now. `GET /jobs/<id>/timings` returns both. The charts below and in the per-layout pages are the earlier estimates for a different workload; see *Measured* for the first real batch.

## Measured: first end-to-end batch

Four queued jobs on 3 GPUs (RTX 3060 12 GB: text LLM; GTX 1080 Ti: vision; GTX 1080 Ti: ASR, reframe, TTS): two short vertical sources (12 s and 18 s), each in Japanese and English. All four succeeded without a retry. These sources are far shorter than the 10-minute one assumed below, so the two sets of numbers are not comparable stage by stage.

| Stage | Seconds (min–max over the jobs) | Note |
|---|---|---|
| fetch | 9–10 | |
| ASR | 3–240 | 3 s when there is no speech |
| highlight | under 1 | sources of 60 s or less are taken whole |
| translate | 308 | one job; the others needed none |
| reframe | 18–48 | |
| describe frames | 29–52 | |
| script | 1062–1186 | text LLM |
| TTS | 77–371 | 3–4 short lines |
| fit (shorten long lines) | 0 or 1124 | waits for the text LLM when a line is too long |
| render | 40–62 | NVENC |

| | |
|---|---|
| Whole batch | 93 min |
| First video ready | 35 min |
| Mean GPU utilisation: text LLM / vision / ASR+TTS card | 13 % / 1 % / 2 % |

**The text LLM is the bottleneck by a wide margin**: the four script stages alone take about 75 of the 93 minutes. It generated about 1 token/s during this batch, far slower than the earlier benchmarks. The cause is not established (other disk and CPU work ran on the machine at the same time). Until it is, these times are an upper bound, not a capacity figure.

## Stage order

**Measured since** (the charts below still use the 2 GB estimate): the TTS model (fp32) needs about 7 GB (9 GB for long lines), so it does not fit next to the 8B vision model on an 11 GB card. It runs on the ASR card by default and stays loaded between jobs ([services/tts](../../services/tts/README.md)).

Per video: fetch → ASR → classify → highlight → (reframe, translate, describe frames) → script → TTS → render → upload.

## Assumptions

Each video: a 10-minute landscape source, cut to one ~45 s short. Models stay loaded unless VRAM forces a swap (least recently used model is unloaded first). Each GPU starts with its first model already loaded (service is warm). One CPU lane for render/reframe/TTS on CPU, one network lane for fetch/upload.

| Stage | Where | Time | Source |
|---|---|---|---|
| fetch | network | 30 s | estimate (short public videos took 4–18 s) |
| ASR | GPU | 90 s | measured: faster-whisper large-v3-turbo, real-time factor 0.15 on a GTX 1080 Ti |
| highlight | GPU (text LLM) | 37 s | measured: Qwen4-35B-A3B Q4 (llama.cpp) on a 12 GB card + system RAM, 15-min transcript |
| translate | GPU (text LLM) | 30 s | estimate (`translate.backend: local_llm`; DeepL would move it off the GPU) |
| describe frames | GPU (vision) | 7 s | measured: Qwen3-VL-8B Q4 on a GTX 1080 Ti (4B model: 6 s estimate) |
| script | GPU (text LLM) | 13 s | measured 6.3 s per pass, 2 passes |
| reframe | GPU / CPU | 30 s / 90 s | estimate ⚠️ |
| TTS | GPU / CPU | 10 s / 60 s | estimate for a multilingual neural TTS ⚠️ |
| render | CPU | 45 s | estimate |
| upload | network | 20 s | estimate |

| Model | VRAM | Load time | Source |
|---|---|---|---|
| text LLM (Qwen4-35B-A3B, Strata Compact, multimodal on 1 GPU) | 11.2 GB | 240 s | measured |
| vision 8B (Qwen3-VL-8B Q4) | 8.6 GB | 126 s | measured |
| vision 4B (Qwen3-VL-4B Q4) | 3.3 GB | 60 s | estimate |
| ASR (whisper turbo) | 1.6 GB | 30 s | VRAM measured, load estimate ⚠️ |
| reframe (face detection) | 0.5 GB | 5 s | estimate |
| TTS (multilingual) | 2.0 GB | 20 s | estimate ⚠️ |

GPU sizes: GPU 1 = 12 GB, GPU 2 and GPU 3 = 11 GB. Items marked ⚠️ are to be measured when the services exist; the charts are regenerated then.
