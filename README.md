# Local Shorts Studio (working title)

An MCP server that takes a video URL and produces a short-form vertical video with **Japanese subtitles, narration, and sound effects**. All inference runs **on local hardware**. The finished clip is uploaded to YouTube as a **private** video and the link is returned to the calling AI client.

| | |
|---|---|
| **Status** | Phase 0 (environment) in progress; see epic #14 |
| **Purpose** | Personal experiment. Not a public service; outputs aren't published. |
| **Created** | 2026-12-10 |
| **Last revised** | 2026-12-11 (rev. 3: hardware-agnostic 1+ GPU profiles, per-task GPU priority, optional DeepL translation) |

**Legend used throughout**

- ✅ **Verified**: confirmed in official docs or a project README
- ⚠️ **Unverified**: must be tested on real hardware or re-checked before relying on it
- ❓ **Open decision**: still needs an answer from the owner (see [§16](#16-open-decisions))

---

## Containers at a glance

With three GPUs (the default placement from `lss init`; GPU 1 = the card with the most VRAM). With one GPU, every GPU task shares GPU 1 in turn. Solid boxes are in the repo; dashed boxes are planned.

```mermaid
flowchart LR
  client(["AI client"])
  phone(["Owner's phone"])
  sites(["Video sites<br/>YouTube, TikTok, Instagram, X"])
  deepl(["DeepL API"])
  youtube(["YouTube<br/>private upload"])

  subgraph g1["GPU 1"]
    llma["llm-a<br/>text LLM"]
  end
  subgraph g2["GPU 2"]
    llmb["llm-b<br/>vision LLM"]
  end
  subgraph g3["GPU 3"]
    llmc["llm-c<br/>optional extra LLM slot"]
    asr["asr<br/>speech to text"]
    reframe["reframe<br/>face tracking, 9:16"]
    render["render<br/>subtitles, audio mix"]
    tts["tts<br/>narration voice"]
  end
  subgraph nogpu["No GPU (CPU)"]
    cloudflared["cloudflared<br/>MCP tunnel"]
    gateway["mcp-gateway<br/>MCP endpoint"]
    orchestrator["orchestrator<br/>job queue, stage runner"]
    fetch["fetch<br/>download bundle"]
    translate["translate<br/>DeepL client"]
        uploader["uploader<br/>YouTube"]
    cflogin["cloudflared-login<br/>login tunnel"]
    sessionlogin["session-login<br/>remote browser login"]
    egressproxy["egress-proxy<br/>allowlist proxy"]
    sessioncheck["session-check<br/>session health"]
    store[("encrypted<br/>session store")]
  end

  client -- "MCP call: URL + options" --> cloudflared
  cloudflared -- "forwards request" --> gateway
  gateway -- "starts job, returns link" --> orchestrator
  orchestrator -- "get video, subtitles, comments" --> fetch
  fetch -- "download" --> sites
  orchestrator -- "transcribe audio" --> asr
  orchestrator -- "highlight, translate, narration script" --> llma
  orchestrator -- "describe frames" --> llmb
  orchestrator -. "extra capacity" .-> llmc
  orchestrator -- "cut + reframe to 9:16" --> reframe
  orchestrator -- "captions, mix, encode" --> render
  orchestrator -- "translate to Japanese" --> translate
  translate -- "API call" --> deepl
  orchestrator -- "narration audio" --> tts
  orchestrator -- "upload finished short" --> uploader
  uploader -- "private video" --> youtube

  phone -- "owner logs in to X / TikTok / Instagram" --> cflogin
  cflogin -- "forwards" --> sessionlogin
  sessionlogin -- "browser traffic" --> egressproxy
  egressproxy -- "allowlisted login sites only" --> sites
  sessionlogin -- "saves cookies, encrypted" --> store
  store -. "read-only, for comments" .-> fetch
  sessioncheck -- "checks sessions still valid" --> store

  classDef planned stroke-dasharray: 5 5
  class cloudflared,gateway,translate,uploader planned
```

| Container | GPU | Status |
|---|---|---|
| `llm-a` | GPU 1 | in repo |
| `llm-b` | GPU 2 | in repo |
| `llm-c` | GPU 3 (optional extra slot) | in repo |
| `asr` | GPU 3, else the next free GPU | in repo |
| `reframe` | GPU 3 (shared with `asr`), else the next GPU | in repo |
| `fetch` | none | in repo |
| `session-login`, `egress-proxy`, `cloudflared-login`, `session-check` | none | in repo |
| `render` | GPU 2 (NVENC, about 0.6 GB) | in repo |
| `tts` | GPU 3, else the next GPU with enough free VRAM | in repo |
| `orchestrator` | none | in repo |
| `monitor` | none (reads `nvidia-smi` only) | in repo, [docs/monitor.md](docs/monitor.md) |
| `mcp-gateway`, `translate`, `uploader`, `cloudflared` | none | planned |

`translate` with `translate.backend: local_llm` uses the text LLM slot (`llm-a`) instead of DeepL.

Full network map: [§4.1 Container service map](#container-service-map).

GPU scheduling for 1, 2 or 3 GPUs (Gantt charts for a 3-video queue, idle time, where the voice-over runs): [docs/pipeline/](docs/pipeline/README.md).

---

## Table of contents

1. [Goals and constraints](#1-goals-and-constraints)
2. [Hardware and GPU profiles](#2-hardware-and-gpu-profiles)
3. [Pipeline overview](#3-pipeline-overview)
4. [Architecture and containers](#4-architecture-and-containers) · [service map](#container-service-map)
5. [GPU scheduling](#5-gpu-scheduling)
6. [MCP interface](#6-mcp-interface)
7. [Stage details](#7-stage-details)
8. [Delivery: YouTube private upload](#8-delivery-youtube-private-upload)
9. [Storage and cleanup](#9-storage-and-cleanup)
10. [Configuration](#10-configuration)
11. [Observability and failure handling](#11-observability-and-failure-handling)
12. [Rights, licensing, and platform terms](#12-rights-licensing-and-platform-terms)
13. [Publishing (out of scope)](#13-publishing-out-of-scope)
14. [Implementation plan](#14-implementation-plan)
15. [Verification backlog](#15-verification-backlog)
16. [Open decisions](#16-open-decisions)
17. [Reference projects](#17-reference-projects)

## Repository layout

- `src/lss/`: the `lss` package (CLI: `doctor`, `init`, `config validate`; pipeline stages are added per §14). Tests in `tests/`.
- `config/`: example `config.yaml` files (single GPU, three GPUs).
- `bench/gpu/`: single-GPU stability test (CuPy, run under WSL/Linux). See [bench/README.md](bench/README.md).
- `bench/llm/`: task benchmark against a llama.cpp server (stdlib Python). See [bench/README.md](bench/README.md).
- `setup.sh`: one-command bootstrap for the benchmark tooling.
- `CLAUDE.md`, `CONTRIBUTING.md`: context for Claude Code and notes for contributors.

---

## 1. Goals and constraints

### 1.1 What it does

1. Any MCP-capable AI client (Claude, Meta's Muse, others) calls the server with a source URL and optional settings.
2. The server runs: metadata → preflight → download → transcription → highlight selection → cut/reframe → translation → scene description → narration script → TTS → SFX → render → upload.
3. The server returns a private YouTube link for each clip, plus a text summary (Japanese subtitles and narration script) so the AI can talk about the clip without watching it.

### 1.2 Hard constraints

| # | Constraint | Implication |
|---|---|---|
| C1 | **All inference runs locally**, except one opt-in exception: **translation may use the DeepL API** (`translate.backend: deepl`). No external LLM, vision, ASR, or TTS APIs. | Gemini, OpenAI, ElevenLabs, and **Edge-TTS** are not allowed. Edge-TTS calls Microsoft's online service. With `translate.backend: local_llm` the whole pipeline stays offline. |
| C2 | Network egress is limited to **fetching the source** (yt-dlp), **uploading to YouTube**, the **Cloudflare tunnel** for the MCP endpoint, and **DeepL** when enabled. | No telemetry, no cloud fallbacks. Containers that don't need network access should have none. |
| C3 | **Finished videos don't stay on local disk.** | Upload, verify, delete. Intermediates are deleted when each job ends (§9). |
| C4 | **Hardware-agnostic: one GPU or more.** GPUs may also be shared with other workloads (e.g. video transcoding or a desktop session). | One GPU means a single sequential pipeline; several GPUs get a per-task priority list. Which GPU does what, and which GPUs carry outside work, is **configuration, not code** (§2, §5, §10). Check before every GPU stage. Back off rather than compete. |
| C5 | **Source-agnostic.** | Any source language, any of the supported platforms, landscape or vertical. |
| C6 | **Use only sources you have rights to**, even for experiments. | See §12. |

### 1.3 Non-goals

- Full-dialogue dubbing. Original audio is kept and Japanese subtitles plus a short narration are added.
- Public posting (§13).
- AI-chosen visual styling. Subtitle look is fixed by templates (§7.7).
- Multiple users or a public service.

---

## 2. Hardware and GPU profiles

### 2.1 Minimum and recommended

| | Minimum | Recommended |
|---|---|---|
| GPU | **1** NVIDIA GPU with a CUDA 12.x driver, 8 GB VRAM | 2–3 GPUs, 11–12 GB+ each |
| System RAM | 16 GB | 32–64 GB (MoE LLMs keep their expert weights in RAM, §2.3) |
| CPU | 4 cores | More cores = faster MoE generation and CPU stages (face tracking, TTS, x264) |
| Disk | ~60 GB free (images + one model set) | More if you keep several models |

### 2.2 Profiles: how the pipeline uses your GPUs

The **tasks** that need a GPU are: `text_llm` (highlight selection, narration script, SFX picks, and translation when `translate.backend: local_llm`), `vlm` (scene description), and `asr` (speech recognition). Each task has an **ordered GPU priority list** in `config.yaml` (§10). The orchestrator walks the list and takes the first GPU that passes admission (§5.2).

| Profile | What happens | Typical config |
|---|---|---|
| **Single GPU** | One sequential pipeline. Each stage loads its model, runs, and releases the GPU before the next stage (one resident model per GPU unless VRAM budgets fit two). Optional `combined` mode: one natively multimodal model does both `text_llm` and `vlm`, so no swap is needed. | every task: `[gpu0, cpu]` (ASR may fall back to CPU) |
| **Multi-GPU** | Tasks run on their own GPUs, so a job's stages run back to back without swaps, and several jobs can overlap. If a GPU is busy, the task moves down its priority list. | e.g. `text_llm: [gpu0, gpu1]`, `vlm: [gpu1, gpu0]`, `asr: [gpu2, gpu1, cpu]` |

Adding, removing, or re-assigning a card is a config change, not a code change.

### 2.3 Choosing models that fit

Pick a model per task to fit the GPU at the top of its priority list. MoE text models can exceed VRAM: with llama.cpp's `--fit on` / `--n-cpu-moe`, attention stays on the GPU and expert weights live in system RAM. Generation speed is then bounded by CPU and RAM bandwidth rather than the GPU.

| Task | ~8 GB GPU | ~12 GB GPU | 24 GB+ or multi-GPU |
|---|---|---|---|
| `text_llm` | small dense model, or a 30–35B-A3B MoE at Q4 with experts in RAM | 30–35B-A3B MoE at Q4–Q5 with experts in RAM | larger MoE, or more layers on GPU |
| `vlm` | Qwen3-VL 4B–8B at Q4 | Qwen3-VL 8B at Q8, or a 30B-A3B VL MoE with experts in RAM | larger VL models |
| `asr` | faster-whisper `large-v3-turbo` int8 (~2–3 GB); `medium` below 4 GB | same | same |

⚠️ These tiers are a starting point. Measured timings per model and quantization on the reference build (§2.4) are in [docs/benchmarks.md](docs/benchmarks.md). To measure your own hardware, use `bench/llm` (see [bench/README.md](bench/README.md)).

### 2.4 Example setup (reference build)

One tested configuration. Yours can differ. A GPU in a narrow PCIe slot (e.g. x1) works for ASR but loads models slowly, so give it the task with the smallest model.

| GPU | Arch / CC | VRAM | Role (priority 1) | Notes |
|---|---|---|---|---|
| RTX 3060 | Ampere / 8.6 | 12 GB | `text_llm` (MoE, experts in RAM) | |
| GTX 1080 Ti | Pascal / 6.1 | 11 GB | `vlm` | |
| GTX 1080 Ti | Pascal / 6.1 | 11 GB | `asr` | |

### 2.5 Pascal caveats (GTX 10-series and similar) ⚠️

Only relevant if any of your GPUs is Pascal (compute capability 6.x).

- **CUDA / driver ceiling.** NVIDIA has moved Maxwell, Pascal, and Volta to legacy status. The CUDA 13 toolkit no longer targets them. The **host driver must stay on a branch that still supports Pascal** (R580 is the last), and every GPU container image must use a **CUDA 12.x** runtime. One driver serves all GPUs, so newer cards in the same box are held to the same ceiling.
- **Pin image tags.** Don't track `latest` for llama.cpp, Ollama, CTranslate2, or PyTorch images. A future release could drop CUDA 12 or Pascal kernels.
- **FP16 is very slow on GTX 10-series.** Use `int8` in faster-whisper/CTranslate2 on Pascal.
- **Flash attention / KV-cache quantization** may not be available on Pascal. Budget VRAM without them.
- **Fallback:** if something won't run on Pascal, move that task to a newer GPU or the CPU in its priority list.

---

## 3. Pipeline overview

```
Input: URL (YouTube, YouTube Shorts, TikTok, Instagram Reels, X) + options
  │
  ├─ 1. metadata      title, description, uploader, tags, comments/replies  yt-dlp (no download)
  ├─ 2. preflight     duration, orientation, size, site support,            orchestrator
  │                   GPU + disk + upload-quota admission
  ├─ 3. download      capped resolution / file size                         yt-dlp
  ├─ 4. asr           language detection, SRT, word timestamps              faster-whisper
  │     classify      which class (edit preset) the video belongs to;        local vision model
  │                   none: the job is held (docs/classes.md)
  ├─ 5. highlight     choose segments (skipped for short sources)           local text LLM
  ├─ 6. cut/reframe   trim; landscape → 9:16 with face tracking             OpenShorts TRACK (MediaPipe)
  ├─ 7. translate     any language → Japanese, re-segmented                 local text LLM
  ├─ 8. describe      scene description from a few frames                   local vision model
  ├─ 9. script        narration script fitted to clip length                local text LLM
  ├─ 10. tts          narration audio                                       Irodori-TTS v5
  ├─ 11. sfx          tagged SFX + timings (capped)                         LLM picks, ffmpeg mixes
  ├─ 12. render       burn ASS subtitles, duck original audio, loudness     ffmpeg (CPU)
  └─ 13. upload       YouTube private → verify → delete local → return link
```

### 3.1 Both input shapes are supported

The orchestrator detects the shape in **preflight** and picks a path:

| Shape | Detection | Highlight (5) | Reframe (6) |
|---|---|---|---|
| **Long-form landscape** | width > height, or duration > `short_max_sec` | Chunked LLM pass | Face-tracked 9:16 crop |
| **Vertical short** | height ≥ width and duration ≤ `short_max_sec` (default 180 s) | Skipped; whole clip, optional trim to `clip_duration_sec.max` | Skipped |
| **Landscape short** (common on X) | width > height, short | Skipped | Face-tracked crop |
| **Square / other** | aspect near 1:1 | Optional | Pad to 9:16 (blurred background) |

The caller can override this with `mode: auto | highlight | whole`.

### 3.2 Information sources, cheapest first

1. **Transcript text.** Essentially free; the main signal.
2. **Metadata** (title, description, top comments/replies). Short.
3. **Video frames.** A few low-resolution frames from the selected segment, only for scene description.

When a video has little or no speech (music, ASMR, visual gags), 1 is empty. Highlight and narration then fall back to 2 + 3 (§7.5).

---

## 4. Architecture and containers

### 4.1 Target architecture

| Service | Responsibility | GPU |
|---|---|---|
| `mcp-gateway` | MCP endpoint (Streamable HTTP) behind Cloudflare. Job tools. | — |
| `orchestrator` | Queue, stage sequencing, GPU admission and locks, retries, cleanup, YouTube quota tracking. SQLite state. | Read-only NVML on all GPUs |
| `fetch` | yt-dlp; ffmpeg (cut, render, mix) | — |
| `reframe` | Face tracking and 9:16 reframing | per `reframe` priority list (may share with `asr`) |
| `asr` | faster-whisper | per `asr` priority list |
| `llm-<slot>` | One inference server per GPU slot (llama.cpp server; Ollama also works for dense models). Loads whichever model the orchestrator asks for: text, vision, or a combined multimodal model. | 1 GPU (+ system RAM for MoE experts) |
| `translate` | DeepL client (when `translate.backend: deepl`); otherwise translation runs on `text_llm` | — |
| `tts` | Irodori-TTS v5 (narration voice) | per `tts` priority list |
| `uploader` | YouTube Data API upload + status polling | — |
| `cloudflared` | Tunnel to Cloudflare (no open inbound ports) | — |

Inference services are named by **slot** (`llm-a`, `llm-b`, …), one per GPU listed in config, instead of by GPU model. With one GPU there is a single `llm-a`; swapping or adding a card only changes config. llama.cpp is the default runtime because it can keep MoE expert weights in system RAM (`--fit on` / `--n-cpu-moe`), which Ollama doesn't expose.

```
AI client (Claude / Muse / any MCP client)
   │  HTTPS + OAuth (Cloudflare)
   ▼
cloudflared ──► mcp-gateway ──► orchestrator ──┬─► fetch      (yt-dlp, ffmpeg)
                               (queue, GPU,    ├─► reframe    (face tracking)
                                quota, SQLite) ├─► asr
                                               ├─► llm-a…n    (text / vision, one per GPU)
                                               ├─► translate  (DeepL, optional)
                                               ├─► tts        (Irodori-TTS v5)
                                               └─► uploader ──► YouTube (private)
            shared volume: /data/jobs/<job_id>/{src,work,out}
```

#### Container service map

Solid boxes exist in `compose/` today; dashed boxes are planned (§14). Only the services in **egress** can reach the internet (C2); everything else sits on the internal network `lss-internal` (`internal: true`).

```mermaid
flowchart LR
  client["AI client<br/>(any MCP client)"]
  yt[("YouTube<br/>(private upload)")]
  src[("Source sites<br/>(yt-dlp)")]
  deepl[("DeepL API<br/>(optional)")]
  cf[("Cloudflare")]

  subgraph egress["egress network (internet allowed)"]
    cloudflared["cloudflared"]
    fetch["fetch<br/>yt-dlp + ffmpeg"]
    translate["translate<br/>DeepL client"]
    uploader["uploader<br/>YouTube Data API"]
  end

  subgraph internal["lss-internal (internal: true, no internet)"]
    gateway["mcp-gateway<br/>Streamable HTTP"]
    orch["orchestrator<br/>queue, GPU admission,<br/>retries, SQLite"]
    reframe["reframe<br/>face tracking"]
    asr["asr<br/>faster-whisper"]
    tts["tts<br/>Irodori-TTS v5"]
    subgraph slots["llm-&lt;slot&gt;: one llama.cpp server per GPU"]
      llma["llm-a<br/>GPU_SLOT_A_UUID"]
      llmb["llm-b<br/>GPU_SLOT_B_UUID<br/>(2+ GPUs)"]
      llmc["llm-c<br/>GPU_SLOT_C_UUID<br/>(3 GPUs)"]
    end
  end

  vol[("/data/jobs/&lt;job_id&gt;<br/>src / work / out")]
  models[("models/ (read-only)<br/>*.gguf + mmproj")]

  client -- "HTTPS + OAuth" --> cf --> cloudflared --> gateway --> orch
  orch --> fetch & reframe & asr & translate & tts & uploader
  orch --> llma & llmb & llmc
  fetch --> src
  translate --> deepl
  uploader --> yt
  models -.-> llma & llmb & llmc
  fetch & reframe & asr & tts & uploader -.-> vol

  classDef planned stroke-dasharray: 5 5
  class translate,uploader planned
```

| Service | Compose file | Network | GPU | Status |
|---|---|---|---|---|
| `llm-a` | `compose/compose.yaml` | `lss-internal` | `GPU_SLOT_A_UUID` | in repo |
| `llm-b` | `compose/gpu2.yaml` | `lss-internal` | `GPU_SLOT_B_UUID` | in repo |
| `llm-c` | `compose/gpu3.yaml` | `lss-internal` | `GPU_SLOT_C_UUID` | in repo |
| `asr` | `compose/compose.yaml` | `lss-internal` | first free GPU in `placement.asr` | in repo (`services/asr/`, `compose/compose.yaml`) |
| `reframe` | `compose/compose.yaml` | `lss-internal` | first working GPU in `placement.reframe` | in repo (`services/reframe/`): `POST /reframe` → vertical clip, port 8092 (not published) |
| `fetch` | `compose/compose.yaml` | `lss-internal` + `lss-egress` | — | in repo: `POST /fetch` → ingest bundle, `GET /health` on port 8090 (not published) |
| `session-login`, `egress-proxy` (+ `cloudflared-login`, `session-check`) | `compose/session-login.yaml` (own project `lss-login`) | own internal networks; never `lss-internal`; out only through the allowlist proxy | — | in repo (#26); see [docs/security/session-login.md](docs/security/session-login.md) |
| `mcp-gateway` (+ `mcp-egress-proxy`, `cloudflared-mcp`) | `compose/mcp.yaml` (overlay) | `lss-internal` + own networks | — | in repo (`src/lss/mcp_gateway/`): MCP at `/mcp`, port 8096 (not published); see [docs/mcp.md](docs/mcp.md) |
| `orchestrator` | `compose/compose.yaml` | `lss-internal` | — | in repo (`services/orchestrator/`): `POST /jobs`, `GET /jobs/<id>` on port 8095 (not published) |
| `translate`, `uploader` | — | see map | — | planned (§14) |

`compose/host-ports*.yaml` are debug overlays that publish slots on `127.0.0.1:18080+` for `lss slots check`; they attach the slot to a normal network, so leave them out in normal operation.

#### Running a job

```bash
docker compose up -d                                                # all services of the chain
docker compose exec orchestrator lss run <url> --lang ja            # one job, waits for the result
```

The finished video is `data/jobs/<job_id>/out/final.mp4`; `result.json` next to it has the texts, credits and warnings. The same over HTTP, from another container on `lss-internal`: `POST http://orchestrator:8095/jobs {"url": "…", "target_lang": "ja"}` → `job_id`, poll `GET /jobs/<job_id>`, then `GET /jobs/<job_id>/result`; `POST /jobs/<job_id>/cancel` stops a job and deletes its files.

Built so far (prototype): queued jobs are in flight together. Each stage runs on the GPU its task prefers. If all models placed on a GPU fit on it together, they run side by side and the oldest job goes first; otherwise the GPU runs one stage at a time and finishes all queued work for its loaded model before it swaps (all transcriptions, then all scripts, ...). Stages on different GPUs overlap, and each video is delivered when it finishes (`src/lss/orchestrator/scheduler.py`). Jobs on the same source share download, ASR, reframe and scene description (`share.py`). With `LSS_GPU_BROKER_URL` set, the orchestrator holds the GPU leases (`docs/gpu-broker.md`). ASR, reframe and TTS wait for a GPU and never fall back to the CPU unless `allow_cpu_fallback: true`. Also built: retries, `deferred_gpu_busy`, cancel, resume after a restart (§5.4). Not built yet: the outside-workload policy of §5.2, the CPU-spill check (§5.3), the janitor (§9), upload. The chain ends at `out/final.mp4`.

Editing style: a source of up to 60 s is used whole. Speech is subtitled, never dubbed; the voice-over is commentary, also shown on screen, with a few sound effects. `narration.voiceover`, `captions.enabled` and `sfx` in the request control the parts. `voiceover: once` (class `edit.voiceover` or the request) limits the commentary to one hook or payoff ([docs/classes.md](docs/classes.md#one-spoken-comment)).

### 4.2 When to split a service

Split only if one of these applies:

- **It updates often.** yt-dlp breaks regularly as sites change, so it gets its own image.
- **Its runtime conflicts with others.** For example, CUDA 12 for Pascal vs. newer stacks.
- **It's pinned to a GPU.** One inference server per GPU.

### 4.3 Incremental rollout

| Step | Services | Purpose |
|---|---|---|
| 0. Spike | `app` (gateway + orchestrator + fetch + uploader) + one `llm-a`, local only | End-to-end on one GPU (single-GPU profile), called from a local MCP client |
| 1. Minimum viable | `app`, `asr`, `llm-a…n`, `tts`, `cloudflared` (+ `reframe`) | Per-task GPU priority lists, remote clients |
| 2. Split on pain | e.g. split `fetch` out when yt-dlp updates become annoying | Operability |

---

## 5. GPU scheduling

> **GPU broker ([docs/gpu-broker.md](docs/gpu-broker.md)).** Every GPU use takes a lease from the `gpu-broker` service: VRAM per GPU, a priority queue, expiry, and LRU eviction of resident models through their unload URLs. It is the one source of truth for what is free; it replaces the per-GPU orchestrator lock of §5.2 and the manual checks of containers. §5.1 placement lists still say which GPU a task prefers.

### 5.1 Data-driven placement

Each task has an ordered **GPU priority list** in config (`placement`, §10), set by the user. At each GPU stage the orchestrator goes through the list and picks the first GPU that passes admission (§5.2).

| Task | Single-GPU default | Multi-GPU example | If none pass |
|---|---|---|---|
| `vlm` (scene description) | `[gpu0]` | `[gpu1, gpu0]` | **`busy` at submit time** (job not started) |
| `text_llm` (highlight, script, SFX; translation if local) | `[gpu0]` | `[gpu0, gpu1]` | Wait (bounded), then `deferred_gpu_busy` |
| `asr` | `[gpu0, cpu]` | `[gpu2, gpu1, cpu]` | Run on CPU |
| `reframe` (decode, encode, shot detection; face detection itself is CPU) | `[gpu0, cpu]` | `[gpu2, gpu1, cpu]` | Run on CPU |
| `tts` | `[gpu0, cpu]` | `[gpu2, gpu1, gpu0, cpu]` | Run on CPU |
| Final render | CPU | CPU | — |

- **Single GPU:** every list starts with the same GPU, so stages run strictly in sequence. The orchestrator holds that GPU's lock for one stage at a time and unloads the previous model before loading the next, unless `vram_budget_mb` shows both fit. `priority: batch` (§5.5) groups queued jobs by stage to cut the number of swaps. A `combined` model (one multimodal model for `text_llm` and `vlm`) avoids the swap entirely.
- **Multi-GPU:** giving tasks different first choices lets a job's stages run back to back without swaps. If one GPU is unavailable, tasks take turns on the next GPU in their lists.

Jobs that don't need vision (`narration.scene_description: false`) are never rejected because no vision GPU is free.

### 5.2 Admission rules

A GPU passes admission for a stage if **all** of these hold:

1. `free_vram ≥ stage_budget + safety_margin`. Budgets are measured in Phase 1.
2. The orchestrator's own lock for that GPU is free.
3. **Outside-workload policy** is satisfied. NVML lists processes using each GPU. Any process that isn't one of our containers counts as an outside workload (e.g. a video transcoder). On Windows + WSL2 hosts, NVML inside containers can't see Windows processes, so a small host-side probe reports them instead ⚠️. Each GPU has a policy:
   - `coexist`: allowed if VRAM fits. Good for light outside work.
   - `avoid`: use this GPU only if no other candidate passes.
   - `never`: skip this GPU while outside work is running.
   
   Suggested default for a GPU that also does video transcoding: `avoid`. A tone-mapped 4K transcode can stutter when an LLM is saturating the same GPU's compute, even if VRAM fits. On a single-GPU box, `avoid` behaves like `coexist` because there is no other candidate.

Checks run **at submit time** and **immediately before each GPU stage**, because outside work can start mid-job. These checks race with outside processes, so they're best-effort. Failure detection and retry (§5.4) are the real safety net.

### 5.3 Silent CPU spill ⚠️

**When VRAM runs short, inference servers often don't fail. They quietly put layers on the CPU** and keep running, much slower. After every model load the orchestrator compares the actual GPU/CPU split with the model's configured plan (Ollama: `/api/ps` `size_vram == size`; llama.cpp: the buffer sizes it logs at load). A dense model that spilled, or an MoE model whose non-expert layers spilled, is unloaded; the GPU is treated as busy and the next candidate is tried. MoE expert weights in system RAM are intended, not a spill.

### 5.4 Retry and back-off

- A stage that fails from GPU contention (OOM, CPU spill) goes back to waiting with exponential back-off, then tries the next candidate GPU.
- After `N` attempts (default 3) the job becomes `deferred_gpu_busy`. It stays resumable.
- Stages are idempotent and checkpointed, so a retry resumes from the last completed stage.

### 5.5 Model residency

- One loaded model per inference server by default; idle models unload after `keep_alive` (default 2 min).
- **Load time matters.** A 30B-class MoE can take minutes to load (longer from a Windows bind mount under Docker Desktop). If a GPU serves only one task, keep its model resident (`keep_alive: forever`); swap only on single-GPU or shared GPUs.
- `priority: batch` groups queued jobs by stage (5× highlight → 5× describe) to minimize model swaps. `fast` processes one job end to end.

### 5.6 Pinning GPUs to containers

GPUs are pinned by **UUID** (`nvidia-smi -L`), never by index. One `llm-<slot>` service per GPU; a single-GPU install has only `llm-a`. Set `CUDA_VISIBLE_DEVICES=<UUID>` as well as `device_ids`: under Docker Desktop + WSL2, every container sees every GPU, and the environment variable is what actually isolates it.

```yaml
# Skeleton — one llm-<slot> per GPU in config.yaml. Pin image tags.
x-llm: &llm
  image: ghcr.io/ggml-org/llama.cpp:<pinned full-cuda tag>
  entrypoint: /app/llama-server
  volumes: [./models:/models:ro]

services:
  llm-a:               # GPU slot A (the only slot on a single-GPU box)
    <<: *llm
    environment: { CUDA_VISIBLE_DEVICES: "${GPU_SLOT_A_UUID}" }
    deploy:
      resources:
        reservations:
          devices:
            - { driver: nvidia, device_ids: ["${GPU_SLOT_A_UUID}"], capabilities: [gpu] }

  llm-b:               # GPU slot B — remove on a single-GPU box; copy for slot C, D…
    <<: *llm
    environment: { CUDA_VISIBLE_DEVICES: "${GPU_SLOT_B_UUID}" }
    deploy:
      resources:
        reservations:
          devices:
            - { driver: nvidia, device_ids: ["${GPU_SLOT_B_UUID}"], capabilities: [gpu] }

  orchestrator:
    build: ./orchestrator
    runtime: nvidia
    environment:
      NVIDIA_VISIBLE_DEVICES: all
      NVIDIA_DRIVER_CAPABILITIES: utility   # monitoring only
```

The working files are in `compose/`: `compose.yaml` runs `llm-a`, and `gpu2.yaml` / `gpu3.yaml` add `llm-b` / `llm-c`. `lss init` writes the matching `COMPOSE_FILE` into `.env`. Each slot runs llama-server in router mode over the models directory, and `src/lss/slots` loads and unloads models per `placement`. Slots sit on an internal network with no route out.

> When a task falls back to a GPU whose slot is serving another model, the orchestrator asks that slot to swap models (§5.5). Two models stay loaded together on one GPU only when their `vram_budget_mb` values fit.

---

## 6. MCP interface

### 6.1 Transport, exposure, and auth

The client isn't fixed, so the server follows the standard: **Streamable HTTP** at `https://<your-domain>/mcp`.

- **Exposure:** a Cloudflare Tunnel (`cloudflared`). Your home network opens no inbound ports.
- **Auth:** Cloudflare Access with **Managed OAuth** is the authorization server in front of the MCP endpoint; the gateway verifies the Access JWT again (setup: [docs/mcp.md](docs/mcp.md); ⚠️ not yet verified against a live Access application). Restrict sign-in to your own identity.
- **Fallback auth:** a long random bearer token, for clients that only support static headers. Disabled by default.
- **Client compatibility** ⚠️:
  - Claude (web, mobile, desktop) custom connectors: remote MCP over HTTPS with OAuth.
  - Meta Muse: whether and how it connects to custom MCP servers isn't confirmed. Check before relying on it.
  - Local clients (Claude Code / Desktop) can also connect directly over the LAN during development.

### 6.2 Tools (async job pattern)

Jobs take minutes, so the client submits and then polls. (The MCP spec now has experimental native support for long-running tasks ⚠️. Revisit once clients support it.)

| Tool | Purpose | Returns |
|---|---|---|
| `submit_job` | Enqueue | `{ job_id, status: "queued" \| "busy", reason?, retry_after_sec? }` |
| `get_status` | Poll | `{ job_id, status, stage, progress, message, eta_sec? }` |
| `get_result` | Outputs | `{ clips: [...], notes, warnings }` |
| `cancel_job` | Cancel + clean up | `{ job_id, status: "cancelled" }` |
| `list_options` | Valid voices, styles, sound categories, edit choices, limits, remaining upload quota | `{ ... }` |

### 6.3 `submit_job` input

```jsonc
{
  "url": "https://…",                         // required: YouTube, Shorts, TikTok, Reels, X
  "rights_confirmed": true,                   // required (§12)
  "mode": "auto",                             // auto | highlight | whole
  "clip_count": 1,                            // 1–3 (highlight mode)
  "clip_duration_sec": { "min": 20, "max": 60 },
  "focus": "punchline",                       // free-text hint
  "source_lang": "auto",                      // or an ISO code to force
  "target_lang": "ja",                        // ja | en (prototype)
  "captions": { "enabled": true, "style": "standard", "position": "auto" },
  "narration": { "enabled": true, "voice": "<voice description>", "voiceover": "auto", "scene_description": true },
                                              // voiceover: auto | none | minimal | full
  "sfx": { "enabled": true, "max": 4 },
  "priority": "fast"                          // fast | batch
}
```

### 6.4 Job states

```
queued → running(stage) → uploading → succeeded
            │                  ↘ waiting_quota (YouTube quota exhausted; §8.4)
            ├→ waiting_gpu → running
            ├→ deferred_gpu_busy             (resumable)
            └→ failed                        (non-retryable)
busy        (submit-time only; nothing enqueued)
cancelled
```

### 6.5 `get_result` output

```jsonc
{
  "clips": [
    {
      "title": "…",
      "duration_sec": 42.3,
      "youtube_url": "https://youtu.be/…",    // private: plays only for the signed-in owner
      "youtube_video_id": "…",
      "thumbnail_url": "…",
      "source_url": "…",
      "source_range": { "start": 312.4, "end": 354.7 },
      "source_lang": "en",
      "highlight_reason": "…",
      "subtitles": "1\n00:00:00,000 --> …",     // full SRT text of the translated speech (never dubbed)
      "subtitles_lang": "ja",
      "voiceover": "minimal",                 // none | minimal | full
      "narration_script": "…",                // the spoken commentary
      "hook_title": ["…", "…"],
      "commentary": [{ "start": 3.1, "end": 4.6, "text": "…", "kind": "reaction", "speaker": null }],
      "sfx": [{ "category": "pop", "clip": "pop", "time_sec": 3.1 }],
      "credits": ["Narration: Irodori-TTS (Aratako, MIT)", "Source: …"]
    }
  ],
  "notes": "…",
  "warnings": ["comments unavailable for this platform"]
}
```

The AI client can't open a private YouTube video. It gets the **subtitle and narration text** directly, which is small and lets it summarize or critique the clip.

---

## 7. Stage details

### 7.1 Supported sources

| Platform | Metadata | Comments | Notes ⚠️ (verify in Phase 2) |
|---|---|---|---|
| YouTube / Shorts | ✅ rich | ✅ top-N via yt-dlp | Most reliable |
| TikTok | usually | often unavailable | Extractor breaks periodically |
| Instagram Reels | usually | rarely | Often needs login cookies |
| **X (Twitter)** | post text, author | replies generally not available | Many posts need login cookies; videos are often landscape or square; post text is short, so metadata is thin |

- Cookies (when needed) come from a file mounted read-only into `fetch`. Use a throwaway account where possible.
- Unsupported or failing URLs fail in **preflight** with a clear `non_retryable_input` reason.
- **Ingest bundle:** `lss fetch <url>` / `POST /fetch` writes `src/video.<ext>`, `src/subtitles/`, `src/meta.json` and `src/comments.json` (top-X comments, replies Y levels deep). Missing parts are reported with a reason in `meta.json` and the job still succeeds.
- **Phase 2 results (2026-12-11):** all five platforms work for public posts without cookies; Instagram gives no duration or size up front. Per-URL table and findings: [`docs/fetch-platforms.md`](docs/fetch-platforms.md).
- **Comments on X and TikTok (#22):** yt-dlp extracts none for either. Decided: TikTok via Evil0ctal/Douyin_TikTok_Download_API (self-hosted sidecar, imported cookies; fallback TikTok-Api), X via twscrape with a logged-in account's cookies. Details and owner decisions: [`docs/research/comments-x-tiktok.md`](docs/research/comments-x-tiktok.md).

### 7.2 Metadata and preflight

- `yt-dlp --dump-json --skip-download` for title, description, duration, width/height, uploader.
- YouTube comments: `--write-comments --extractor-args "youtube:max_comments=…;comment_sort=top"`.
- Preflight checks: site supported, duration ≤ limit, `rights_confirmed`, GPU admission (vision if needed), free disk, **YouTube upload quota remaining** (§8.4).

### 7.3 Download

- Capped format, e.g. `-f "bv*[height<=1080]+ba/b[height<=1080]"`, plus `--max-filesize`.
- `fetch` image rebuilt frequently: yt-dlp is pinned in `docker/fetch/requirements.txt`; bump it and `docker compose build fetch`.

### 7.4 ASR: any language

- faster-whisper with **automatic language detection**. `source_lang` can force a language when detection is unreliable (short clips, mixed languages, music intros).
- Detect language on a speech-only window (after VAD), not just the first 30 s.
- Model ⚠️: `large-v3-turbo` int8 as default (multilingual, ~2–3 GB; on GPUs under 4 GB or CPU-only, use `medium`). Accuracy drops for low-resource languages. Record per-language results in Phase 3.
- Output: SRT, word timestamps, detected language + confidence. A low-confidence result adds a warning.
- **No-speech detection:** if speech coverage < `min_speech_ratio` (e.g. 10%), mark the job `speechless` (§7.5).
- CLI: `lss asr <audio-or-video> [--device cpu|gpuN] [--model …] [--language …]` writes `<name>.srt` and `<name>.asr.json` (device, compute type, language + confidence, speech ratio, per-step timings, attempts). Each device runs in its own worker process with `CUDA_VISIBLE_DEVICES=<UUID>`; on failure the next entry in `placement.asr` is tried, then CPU. Needs the `asr` extra.
- Service: the `asr` container (`services/asr/`, `http://asr:8091` on `lss-internal`): `POST /transcribe {job_id}` writes `<job>/asr/source.srt`, `source.vtt` and `transcript.json` (words, sentences for translation, cues). Uploaded platform subtitles in the spoken language are used when they pass quality checks; mixed-language audio is split per language. Decision and trial numbers: [docs/decisions/subtitle-approach.md](docs/decisions/subtitle-approach.md).

### 7.5 Highlight selection

- Input: timestamped transcript + metadata + `focus`.
- The prompt is in English and the transcript stays in its original language. Ask the model to reason about the content in any language. No translation is needed before this step.
- Long transcripts are chunked with overlap (openshorts uses 20-min chunks with 60 s overlap for videos over 30 min).
- Output uses the inference server's **structured output** (llama.cpp `response_format: json_schema`, or Ollama `format: <JSON schema>`):

```json
{ "segments": [ { "start": 312.4, "end": 354.7, "score": 0.86, "reason": "…", "hook": "…" } ] }
```

- Post-processing: snap to sentence/word boundaries, enforce duration bounds, merge overlaps (keep highest score), take top `clip_count`.
- **Whole video, no LLM call:** sources that fit in one clip (≤ `clip_duration_sec.max`, 60 s by default) and speechless videos use `mode: whole`; the title comes from the metadata. A speechless video longer than the limit adds a warning. Picking moments by visual activity is not built yet.
- **Built in `lss.brain`** (`src/lss/brain/highlight.py`): 20-minute windows with 60 s overlap (shorter if the text would not fit a 16k context), timestamps in plain seconds, top viewer comments as a signal. Output: `highlight/segments.json`. CLI: `lss highlight <job_dir> [--focus …] [--min-sec …] [--max-sec …]`.
- Model ⚠️: a multilingual 7–8B+ instruct model (Q4). MoE models (30–35B-A3B) with expert weights in system RAM give larger-model quality on an 8–12 GB GPU; see §2.3 and `bench/llm`. Choose empirically for JSON reliability **and** translation quality across several languages.

### 7.6 Cut and reframe

Built as the `reframe` service ([services/reframe/README.md](services/reframe/README.md)).

- **Landscape** → face-tracked 9:16 crop with smoothing. Face tracking and reframing are **OpenShorts' TRACK code** (MIT), vendored at a pinned commit in [third_party/openshorts/](third_party/openshorts/README.md). It runs locally: MediaPipe for faces, TransNetV2 for shot changes, and optionally YOLOv8 as a person fallback (off by default: AGPL-3.0). Shots with no face, or with several, get a blurred background.
- **Square** (and 4:5) → padded to 9:16 over a blurred background. **Vertical** → trim only.
- Cut and face tracking do work on their own, without OpenShorts' LLM parts (2026-12-12).
- **Not included yet:** OpenShorts' three frame-based features (the layout picker, the screencast detector and clips from silent videos) use Gemini upstream, which isn't allowed here (§1.2). They are planned to go through our local vision model (`llm-b`).

### 7.7 Subtitles: any language → target language

- **Appearance is fixed** by versioned ASS templates in `styles/*.ass` (minimum `standard`, `emphasis`). The AI may only pick top or bottom (`position: auto` uses face boxes and detected burned-in text).
- **Translation:**
  - Backend is configurable (`translate.backend`): **`local_llm`** (default; fully offline, runs on `text_llm`) or **`deepl`** (DeepL API, sends subtitle text only). The rules below apply to `local_llm`; DeepL output still goes through the same line rules.
  - Translate directly from the source language to the target language, as **localization with the situation** (issue #50; text alone does not carry it: "double pet" became ダブルペット, with DeepL too). The subs stage waits for the scene stage and sends all lines of the clip in one call (up to 40, neighbouring lines across a split) with a **situation brief** from the vision model (who is who to whom, what they do, where, what is funny), the post title, the 5 most liked comments, and per line what the picture shows while it is said.
  - A **check pass** then flags lines translated word by word, English spelled out in katakana (a program marks candidates such as ダブルペット), Chinese or English words inside Japanese, and stiff lines, and rewrites them with the situation; a second round handles Chinese/English still left. `cues.json` lists the changes in `checked`. A failed check keeps the translation.
  - This is the only translation path (`lss.subs.translate.localize`, or a `LocalLlmTranslator` with a `Situation`): speech, text burned into the picture, and the script's dialogue all use it. The script reuses the subs stage's localized lines for its dialogue (`cues.json` `localized: true`), so subtitles and dialogue never disagree.
  - For languages where the model is weak ⚠️, a pivot through English is an option (`translate.pivot: en`). Compare quality in Phase 6.
  - If the source is already in the target language, skip translation. Only re-segment the subtitles and optionally clean them up.
  - A glossary file keeps names and recurring terms consistent.
- **Line rules per language** (`src/lss/subs/lines.py`): ja = 16 characters per line, breaks after particles or punctuation, kinsoku; en = 32 per line, breaks at spaces. Both: 2 lines, 0.8–6 s on screen. A new language needs a rule and a font entry.
- **Burned-in source text:** the ocr stage reads it with its exact box and frame times ([docs/ocr.md](docs/ocr.md)), and render places our text where none is shown at that moment. Each kind of text (dialogue, voice-over, ...) keeps one place for the clip where possible. Burned-in text in another language than the output is translated on top of the original, centred on each detected line in white with a black stroke (the source text is left as it is, or blurred under the translation: `captions.burned_in_mode`); other text of ours keeps clear of it and off the main subject ([docs/classes.md](docs/classes.md#where-our-text-goes)).
- **Effects** (per class, `edit.effects`): cut transitions, punch-ins, shakes, text animation; [docs/classes.md](docs/classes.md#effects).
- **Burned-in subtitles of the speech:** when text in the picture says what is said at that time (in the source language), it gets no translation of its own; the speaker subtitle stays. `render.json` lists them in `matched_blocks`.
- **No subtitles for sounds:** text that is only punctuation, sound notes or fillers is dropped. ASR also drops sentences with very low word confidence (text invented for animal sounds or noise), and no word lasts longer than 1.5 s.
- **Fonts:** Noto Sans CJK JP (ja) and Noto Sans (en) in the render image. libass silently substitutes missing fonts, so `render.json` lists the fonts really used.

### 7.8 Narration

The voice is a **commentator** (reaction, opinion, the twist viewers point out in the comments), not a neutral description. Original speech is never dubbed, only subtitled. The code is in `src/lss/brain/`; the output language is `target_lang` (`ja` or `en` now; one entry in `lang.py` per language).

1. Sample **3–12 low-res frames**: about one per 2.5 s, evenly inside each shot, and at least one for every shot. Cuts come from the reframe stage's shot detector if it ran (landscape sources), else from ffmpeg's scene score. **Few comments** (fewer than `LSS_COMMENT_THRESHOLD`, default 5, useful comments: text with letters, not only a mention, no duplicates; or under 20 likes in total; `0` switches this off): about **one frame a second, up to 30** (384 px wide), and the vision model also says what happens between neighbouring frames (`frames[].then`), so the script gets the timeline of the visual joke. `scene.json` records `sampling` (`normal`/`dense`) and `sampling_reason`.
2. Vision model → `scene/scene.json`, in English: what happens in each frame, a `situation` brief for the translation (§7.7), setting, people, action, objects, and **burned-in text** (`top`, `bottom` and the frame times of every text block, plus the main `region`: `top`, `middle` or `bottom`). If there is any, the model is asked once more per frame, because positions are only reliable with one image per request. CLI: `lss scene <job_dir>`.
3. Text LLM → `narration/script.json` in the target language, from subtitles + metadata + comments + scene description. CLI: `lss script <job_dir> --lang ja|en`. Three calls, four if somebody speaks, now and then a fifth about two voices:
   - **Plan:** the joke in one sentence, with the viewer comments that support it (up to 15; a comment that is only a GIF or sticker is kept once as `[GIF reaction]`), the funniest detail viewers point out (`key_detail`, which the payoff keeps; the joke may not rest on an overstated claim) (the most liked comments come first in every prompt, numbered and with their likes: a weak model gets the humour from them; for the joke the comments win over the frame descriptions, for what is on screen the frames win), our angle, a small story (setup, twist, verdict), a callback for the last line, and whether the speech or the event carries the video.
   - **Dialogue:** whether each line is `key` (needed to get the joke or the story). The text is the localized one from §7.7; for cues without it (an older subs stage) the script localizes them the same way, with the plan's joke added to the situation. If this fails, the plain translation from §7.7 is used and all speech counts as key.
   - **Speakers:** every detected voice gets its own subtitle colour, with no name label; only a phrase restarted and extended under a second voice id may be merged, after one short call (`lss.brain.speakers`, [docs/classes.md](docs/classes.md#who-is-talking)).
   - **Write:** voice lines, on-screen captions (inner voice, emphasis, reaction), sound effect times, the two-line hook title, and the upload title and description. Commenter names are never sent to the model. Markdown, emoji and stray quotation marks are removed from everything that is shown or spoken (`lang.plain`), and narration captions break only where the line rules of §7.7 allow it. The voice is written for teens and people in their 20s: simple everyday words, short casual sentences; Japanese never holds Chinese characters or words (`lss.subs.native`), and rare kanji or long kanji compounds in our own texts are rewritten in simpler words.
   - **Checked and enforced** (one repair round, then the code): the hook (slot 1, said in the first ~2 s) is at most 12 characters (`ja`) / 6 words (`en`), a twist or a question, else it is shortened; hook-title lines at most 11 characters (`ja`); no generic praise (`Language.generic`: 最高, 別格, 可愛い, かっこいい...); no detail sold as proof (`Language.proof`: 証拠, proof...); our voice at least every 4 s (`layers.voice_silences`: key dialogue holds it back only up to 6 s; the code plans a slot in every short pause of 1 s or more, or, with full voice-over, over the ducked speech where there is none; a slot the writer leaves empty in such a stretch is written by one short `gapfill` call; a short line starts later in its slot when that closes a silence), except a pause of up to 1.5 s more before the punchline; no stretch longer than 3 s without our voice or a caption, except one pause of up to 4.5 s right before the punchline (left-over stretches are warnings).
   - **Joke check:** with two or more voice lines, one short call names the setup, misdirection and payoff lines, whether the payoff says the joke (and keeps `key_detail`), the lines that go against it, the line with our own take (an opinion, comparison, prediction or callback, not visible on screen), the lines that only restate what the frames show (the setup may), and whether the titles give the payoff away or miss the real joke. If any of that fails, the write reply is sent back once with those problems (`jokefix`). Recorded in `joke_check` (`fixed: true` after a rewrite).
   - **Fact check:** one short call looks only for wrong, unsure or overstated claims about the real world (animals, cars, facts; a guess stated as a fact, "it is colour-blind"), and for claims that do not follow (a detail as "proof" of an opinion), in the titles, lines and captions; a flagged text is rewritten, or dropped when there is no fix (a title stays, with a warning). Recorded in `fact_check`.
   - **One caption layer at a time** (`lss.brain.layers`): narration text, translated dialogue and the script's own captions never show together. Narration wins, then dialogue (the part of a cue under our voice is cut, a cue with less than 0.8 s left is hidden); a caption moves up to 1.5 s to a free moment or is left out. Done again after TTS with the measured voice lengths.
   - **How much voice** (`narration.voiceover`: `auto`, `none`, `minimal`, `full`): `auto` gives talking videos at most two short remarks, and tells the whole story for videos without meaningful speech and for clips cut from a much longer source.
   - **Fit to length:** the code places lines in gaps between key speech (exclamations, cheering and other speech that carries no plot are talked over, ducked), in slots of about 4 s across the clip, and gives each a length budget from the speaking rate (`narration.units_per_sec`; defaults 7.6 characters/s for `ja`, 3.2 words/s for `en`, matching the default voice at speed 1.4). A closing remark may hold the last frame for up to 3 s.
   - Loop: synthesize → measure → shorten via LLM (`lss.brain.shorten`, max 2 rounds) → else time-stretch within ±10%.
4. tts → ffmpeg mix with **ducking** (original audio lowered under narration).

**Vision model candidates** (llama.cpp with `--mmproj`, or Ollama; image input = sampled frames)

| Model | Approx. VRAM (Q4) | Notes |
|---|---|---|
| Qwen3-VL 8B | ~6 GB | Primary; fits 8 GB+ GPUs |
| Qwen3-VL 4B / 2B | ~3.3 / ~1.9 GB | Tight VRAM |
| Gemma 4 E4B | ~6–10 GB | Multimodal; check runtime support ⚠️ |
| SmolVLM2 2.2B | ~5 GB | Small |

**TTS:** Irodori-TTS v5 (MIT) in the `tts` service, for `ja` and `en`. The voice is set per target language (`tts.voices.<lang>`): a caption, or a built-in reference clip the project synthesized itself (the default, so every line sounds the same), with a fixed seed; no cloning of real people. It runs on the first GPU in `placement.tts` with enough free VRAM (on the CPU only with `allow_cpu_fallback: true`). The credit `Irodori-TTS (Aratako, MIT)` is returned in `credits` and written into the YouTube description. See [services/tts](services/tts/README.md).

### 7.9 Sound effects and music

- Clips come from a library of categories (`surprise`, `funny`, ... for effects; `upbeat`, `calm`, ... for music): built-in ones in `sounds/`, plus the user's uploads. Never generated at run time. See [docs/sounds.md](docs/sounds.md).
- The LLM outputs `[{ "time_sec", "category" }]` (schema-validated; only the categories the class enables, listed with their descriptions) and one music mood. A clip inside the category is chosen at random, seeded by the job, so a re-render is identical.
- Enforced: `sfx.max`, minimum spacing, no collision with narration peaks, snapped to subtitle boundaries. Music is looped to the video, faded and ducked under the narration.
- `sounds/LICENSES.csv` is required for built-in files. Unlisted files aren't loaded.

### 7.10 Render

- ffmpeg: trim/crop → burn ASS → mix (ducked original + narration + SFX) → `loudnorm` (≈ −14 LUFS) → H.264/AAC MP4, 1080×1920, ≤ 60 s by default.
- **NVENC encoding** (`h264_nvenc`, NVDEC decode) on a gpu-broker lease; libx264 only with `render.allow_cpu_fallback`.
- Service `render` (`services/render/`, port 8094). Layout: two-line hook title in a top band, video cropped to fit, dialogue and commentary placed clear of burned-in text, source credit.

---

## 8. Delivery: YouTube private upload

### 8.1 Why YouTube

- Nothing needs to stay on local disk (C3).
- Free storage, plays on any device for the owner.
- Uploads from API projects that haven't passed YouTube's audit are restricted to private ✅. That's the visibility we want anyway.

### 8.2 Flow

```
render → videos.insert (privacyStatus=private, resumable upload)
       → poll videos.list(part=status,processingDetails) until processed
       → (optional) playlistItems.insert into a "Local Shorts Studio" playlist
       → verify (video exists, uploadStatus=processed, privacy=private)
       → delete local file → return link
```

- Title: generated Japanese title, with a `[LSS]` prefix to make the clips easy to filter.
- Description: source URL, source credit, narration and SFX credits, job ID.
- Use a dedicated channel (or Brand Account) for experiments so these uploads stay separate from your main channel ❓.

### 8.3 Google OAuth setup ⚠️

- A Google Cloud project with the YouTube Data API v3 enabled, an OAuth client, and scope `youtube.upload` (+ `youtube.readonly` for status polling).
- The uploader keeps a **refresh token** (encrypted at rest; mounted secret).
- **Pitfall:** while the OAuth consent screen is in **"Testing"** status, refresh tokens expire after about **7 days**, so uploads silently stop working each week. Options:
  - set the app to **"In production"** (unverified; you'll see a warning screen at consent, which is fine for personal use), or
  - accept a weekly re-auth, with `get_status` reporting `reauth_required` clearly.
- Verify the current rules in Phase 11.

### 8.4 Quota ⚠️

- Uploads cost a large number of API quota units, and the daily quota is limited. Exact current numbers must be checked, because the figures in the earlier draft weren't verified.
- The orchestrator tracks quota used per day (in Pacific time, when YouTube's quota resets) and exposes the remainder in `list_options`.
- **When quota runs out:**
  - if remaining quota is too low for the job's clip count, `submit_job` returns `busy` (reason: `upload_quota`) **before** processing, so no rendered file has to sit on disk;
  - if quota runs out mid-job, the clip waits in `waiting_quota` and is held locally until reset (bounded by `max_pending_upload_gb`). This is the only case where a finished file stays locally.

### 8.5 Limitations

- The AI client can't watch the result. It receives the text outputs instead (§6.5).
- Content ID can still match private uploads. That's harmless for experiments with licensed sources, but you may see claims.
- Optional fallback backend: object storage with expiring links (e.g. Cloudflare R2), selectable via `delivery.backend`. Not needed for v1.

---

## 9. Storage and cleanup

- Per-job workspace: `/data/jobs/<job_id>/{src,work,out}`.
- **Disk guard** before download: `free_disk ≥ max_filesize × 3 + reserve`.
- On success: delete `src/` and `work/` immediately; delete `out/` after a verified upload.
- On failure: keep `work/` for `debug_retention_hours` (default 24), then the janitor removes it.
- Janitor: hourly and at startup; removes orphaned workspaces.
- Models: one read-only models folder shared by all `llm-<slot>` services (~20–40 GB for one text + one vision model; MoE files are larger).

---

## 10. Configuration

`config.yaml`; secrets via environment variables or mounted files.

**Single GPU (minimum):**

```yaml
gpus:
  gpu0: { uuid: "GPU-…", slot: llm-a, outside_policy: coexist }
placement:              # ordered GPU priority list per task
  text_llm: [gpu0]
  vlm:      [gpu0]
  asr:      [gpu0, cpu]
  reframe:  [gpu0, cpu] # default: same list as asr
models:                 # pick models that fit your VRAM (§2.3)
  text_llm: { file: "<text model>.gguf", moe_experts_in_ram: true }
  vlm:      { file: "<vl model>.gguf", mmproj: "<mmproj>.gguf" }
  asr:      "large-v3-turbo"
  combined: false       # true = one multimodal model serves text_llm and vlm (no swap)
```

**Multi-GPU (example: three cards, one task each):**

```yaml
gpus:
  gpu0: { uuid: "GPU-…", slot: llm-a, outside_policy: avoid }    # shared with other GPU work
  gpu1: { uuid: "GPU-…", slot: llm-b, outside_policy: coexist }
  gpu2: { uuid: "GPU-…", slot: asr,   outside_policy: coexist }
placement:
  text_llm: [gpu0, gpu1]
  vlm:      [gpu1, gpu0]
  asr:      [gpu2, gpu1, cpu]
  reframe:  [gpu2, gpu1, cpu]   # small enough to share a card with asr
```

**Common settings:**

```yaml
vram_budget_mb: { text_llm: 10500, vlm: 7000, asr: 2500 }   # measured per model with bench/llm
safety_margin_mb: 768
keep_alive: { default: 2m, dedicated_gpu: forever }          # §5.5
input:
  short_max_sec: 180
  min_speech_ratio: 0.10
  cookies_file: /secrets/cookies.txt   # optional
defaults:
  mode: auto
  clip_count: 1
  clip_duration_sec: { min: 20, max: 60 }
  target_lang: ja
  captions: { style: standard, position: auto, max_chars_per_line: 16, max_lines: 2 }
  narration: { enabled: true, voice: "<speaker>", speed: 1.1, scene_description: true }
  sfx: { enabled: true, max: 4, min_gap_sec: 3 }
fetch:
  comments: { top: 50, depth: 2, max_replies: 3 }    # per request: --comments-top / --comments-depth
  subtitle_langs: [ja, en]   # besides the source language
reframe:
  yolo: false          # person fallback; ultralytics is AGPL-3.0 (§7.6)
narration:
  voiceover: auto      # auto | none | minimal | full (§7.8)
  units_per_sec: { ja: 9.5, en: 4.0 }   # speaking rate: characters/s (ja), words/s (en)
translate:
  backend: deepl       # deepl (API key via secret DEEPL_API_KEY) | local_llm
  pivot: none          # local_llm only: none | en
limits:
  max_source_duration_sec: 3600
  max_filesize_mb: 1500
  max_concurrent_jobs: 1    # raise on multi-GPU boxes
  max_pending_upload_gb: 5
delivery:
  backend: youtube     # youtube | r2 | local
  youtube:
    privacy: private
    playlist: "Local Shorts Studio"
    title_prefix: "[LSS] "
```

---

## 11. Observability and failure handling

- Structured JSON logs per job: stage timings, GPU used, model, detected language.
- `get_status.message` is human-readable; the AI relays it to the user.
- Error classes: `retryable_gpu`, `retryable_network`, `retryable_quota`, `reauth_required`, `non_retryable_input`, `non_retryable_internal`.
- Prompts and their output are kept in `work/` for debugging and deleted with the workspace.

---

## 12. Rights, licensing, and platform terms

> Not legal advice.

- This is a **personal experiment** and outputs stay private. Even so, use only sources you have permission to use or that carry an explicit license. Downloading may itself break some platforms' terms.
- `rights_confirmed: true` is required on every job and logged. It's a deliberate pause, not a technical check.
- Asset terms (SFX, fonts) still apply to private videos. Credits are written into each upload's description.
- Code licenses: GPL/AGPL projects (pyvideotrans, Postiz) are kept out of the core. Private use is generally unaffected; distribution or hosting would be.
- If the project ever goes public, revisit this section first: re-upload/derivative-work issues, YouTube's reused-content policy, and TikTok's API guidelines (which reject apps that re-post cross-platform content wholesale or post only to the developer's own accounts).

---

## 13. Publishing (out of scope)

Not planned. If it's ever needed, options were: official platform APIs (all restricted until audited), Postiz (AGPL-3.0), and Upload-Post. Browser-automation uploaders (e.g. social-auto-upload) are **rejected** because they break terms of service and risk account bans.

---

## 14. Implementation plan

### 14.1 Rules for the implementer (human or AI)

- Follow §1.2. **No external inference APIs.**
- Test every ⚠️ item and **write the result back here** (date, hardware, outcome).
- Meet each phase's acceptance criteria before moving on.
- When a decision has trade-offs, write the options and a recommendation, then ask.
- If something won't run on Pascal, propose a newer GPU or the CPU in that task's priority list instead.
- Phases 2–8 are built as a **CLI first** (`lss run <url>`) and later wrapped by the orchestrator and MCP.

### 14.2 Phases

| Phase | Scope | Acceptance criteria |
|---|---|---|
| **0. Environment** | GPU UUIDs/VRAM; driver branch supports Pascal; Container Toolkit; CUDA 12 test container per GPU | Every configured GPU (1+) visible alone in its container (`lss doctor --containers`); versions recorded |
| **1. Inference slots** | One `llm-<slot>` per GPU; text model and Qwen3-VL loaded per placement; keep-alive; CPU-spill check; single-GPU swap path tested | Schema-valid JSON; image description; VRAM freed after idle; per-stage VRAM budgets measured |
| **2. Fetch** | Metadata + download for YouTube, Shorts, TikTok, Reels, **X**; cookie support | Results table per platform (what works, what needs cookies, what fails) |
| **3. ASR** | int8 on the first GPU in the `asr` list → others → CPU; **at least 4 languages** (e.g. EN, KO, ES, JA) + one speechless clip | SRT + language detection per sample; device and time recorded; speechless flagged |
| **4. Highlight** | Prompt, schema, chunking, dedupe, speechless path, shape detection | Plausible segments on 5 videos (mixed languages, both shapes); JSON failure rate recorded |
| **5. Cut/reframe** | openshorts extraction or in-house; vertical/square paths | Smooth face-following 9:16; vertical inputs untouched; square padded |
| **6. Subtitles** | Translation (direct vs. EN pivot comparison), segmentation, 2 ASS styles, fonts, burned-in sub detection | 10 clips identically styled; limits respected; per-language quality notes |
| **7. Narration** | Frames → description → length-fitted script → Irodori-TTS v5 → ducked mix | 30–60 s clip, narration never overruns; vision model comparison recorded |
| **8. SFX** | Tagged library, placement, caps | Never exceeds `sfx.max`; spacing respected |
| **9. Orchestrator** | Placement lists, admission (VRAM + locks + outside-workload policy), CPU-spill check, retries, `busy`, disk guard, janitor | Multi-GPU: with outside work on a task's first GPU, that task moves down its priority list; vision jobs get `busy` before starting only when no vision GPU passes. Single-GPU: stages run in sequence with one model resident at a time |
| **10. MCP + Cloudflare** | 5 tools; Streamable HTTP; Cloudflare Tunnel + OAuth | From Claude (web or mobile): submit → status → result works; unauthenticated requests rejected |
| **11. YouTube delivery** | OAuth (production status), resumable upload, processing poll, playlist, quota tracking, `waiting_quota` | Private video plays for the owner; local file deleted; quota exhaustion handled without losing the clip |

---

## 15. Verification backlog

- [ ] Single-GPU profile end to end on an 8 GB card (swap time per stage)
- [ ] Host driver branch supports Pascal; CUDA 12 images on Pascal cards
- [ ] Pinned llama.cpp (and Ollama, if used) version that runs on Pascal; flash attention / KV-cache quantization availability on Pascal
- [x] openshorts: cut and face tracking usable on their own (2026-12-12: yes, §7.6)
- [ ] Per-platform fetch reliability incl. **X**; which need cookies; comment/reply availability
- [ ] Whisper accuracy and language-ID reliability across languages; `large-v3-turbo` int8 fits in 4 GB
- [ ] Text model: JSON reliability + multilingual → Japanese translation quality; direct vs. English pivot
- [ ] Vision model Japanese quality; Gemma 4 frame handling in the chosen runtime
- [ ] YouTube: private-only rule for projects that haven't passed audit; current upload quota cost and daily limit; refresh-token expiry in "Testing" vs "In production"
- [ ] Cloudflare: exact product/flow for OAuth in front of a remote MCP server
- [ ] Meta Muse: support for custom/remote MCP connectors
- [ ] MCP native task support in target clients

---

## 16. Open decisions

| # | Question | Status |
|---|---|---|
| Q1 | Input shapes | ✅ Both supported, auto-detected (§3.1) |
| Q2 | AI clients | ✅ Generic remote MCP + Cloudflare OAuth; Muse compatibility ⚠️ |
| Q3 | Source languages | ✅ Any; output Japanese |
| Q4 | GPU assignment | ✅ Hardware-agnostic: 1+ GPUs, per-task priority lists in config (§2.2) |
| Q5 | Narration voice | ✅ Irodori-TTS v5, voice described by a caption per target language (§7.8); ja + en for the prototype |
| Q6 | Delivery | ✅ YouTube private. ❓ Which channel: a dedicated channel / Brand Account, or your main one? |
| Q7 | Disk | ✅ Enough; nothing kept long-term |
| Q8 | Test videos with permission or license, ideally covering several languages, both shapes, and one speechless clip | ❓ |
| Q9 | Purpose | ✅ Personal experiment, private only |

---

## 17. Reference projects

Snapshot from the December 2026 survey. Star counts are approximate.

| Project | Stars | License | Relevance |
|---|---|---|---|
| mutonby/openshorts | ~10.3k | MIT (`cloud/` separately licensed) | Cut, face tracking, 9:16 |
| Anil-matcha/AI-Youtube-Shorts-Generator | ~5.6–6.7k | MIT | Simple local-mode reference |
| SYSTRAN/faster-whisper | ~26k | MIT | ASR |
| Huanshere/VideoLingo | ~19.5k | Apache-2.0 | Subtitle translation/segmentation reference |
| jianchang512/pyvideotrans | ~19.6k | GPL-3.0 | Only if full dubbing is ever needed |
| gitroomhq/postiz-app | ~43.3k | AGPL-3.0 | Publishing (not planned) |
| RayVentura/ShortGPT | ~8.1k | MIT | Different use case |
| ClipsAI/clipsai | ~581 | MIT | Last updated Jan 2024; not used |