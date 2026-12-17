# Local Shorts Studio

**Version:** none yet (design only) | **Port:** not assigned (no server yet) | **Stack:** Bash, Python 3 (stdlib), CuPy, Docker + llama.cpp; planned: Python service, Ollama, yt-dlp, ffmpeg, faster-whisper, cloudflared

## What
A planned MCP server that turns a video URL into a Japanese-subtitled vertical short. All inference runs on local GPUs, and the finished clip is uploaded to YouTube as a private video.

**Status: Phase 0 (environment) in progress.** Code: the `lss` package skeleton in `src/lss/` (GPU discovery, config schema, CLI) plus GPU and LLM benchmark tooling in `bench/`. Work is tracked in epic #14. The design is in `README.md`, and its section 14 sets the rules for implementers.

## Quick Start

```bash
./setup.sh                                 # Check tools, regenerate test transcript, fetch test frames
bash bench/gpu/run_stress.sh <GPU-UUID> 60 # GPU stress test (on the WSL/Linux GPU host)
uv venv .venv --python 3.12 && uv pip install -p .venv -e '.[dev]'   # Python package + dev tools
.venv/bin/pytest                           # Unit tests
.venv/bin/lss doctor                       # List GPUs; add --containers to check per-GPU isolation
.venv/bin/lss init                         # Write config.yaml + .env (GPU UUIDs, COMPOSE_FILE) for the detected GPUs
docker compose up -d                       # Start one llama.cpp slot (llm-a, llm-b, ...) per GPU; models in ./models
.venv/bin/lss slots check                  # JSON + image smoke test against running slots (needs compose/host-ports*.yaml)
# Text slot on PolyStrata (3 GPUs): add compose/polystrata-text.yaml to COMPOSE_FILE, see docs/polystrata-text.md
uv pip install -p .venv -e '.[dev,asr]'    # Optional: faster-whisper for `lss asr` (add `voices` for speaker ids)
.venv/bin/lss asr clip.mp4 --device cpu --model base   # Writes clip.srt + clip.asr.json
lss gpu status                             # GPU leases (LSS_GPU_BROKER_URL); lss gpu run -- <cmd>, docs/gpu-broker.md
docker compose up -d asr                   # ASR service on lss-internal (:8091); models in ./models/hf, see services/asr/README.md
uv pip install -p .venv -e '.[fetch]'      # yt-dlp for the fetch stage
.venv/bin/lss fetch <url> --meta-only      # Probe metadata + limits only
.venv/bin/lss fetch <url> --out DIR --comments-top 20 --comments-depth 2   # Ingest bundle in DIR/src/
docker compose up -d orchestrator          # Job queue + stage runner (POST /jobs, GET /jobs/<id> on lss-internal:8095); no GPU
docker compose exec orchestrator lss run <url> --lang ja   # URL -> data/jobs/<id>/out/final.mp4 (needs the stage services)
uv pip install -p .venv -e '.[reframe]'    # MediaPipe, TransNetV2, torch for `lss reframe`
.venv/bin/lss reframe video.mp4 --start 30 --end 60   # Writes video.reframe.mp4 (9:16) + video.reframe.json
docker compose up -d tts                   # Narration voice on lss-internal (:8093); model download: services/tts/README.md
.venv/bin/lss tts <job_dir>                # narration/script.json -> narration/line_<i>.wav + narration.json (LSS_TTS_URL)
docker compose up -d reframe               # Reframe service on lss-internal (:8092), see services/reframe/README.md
docker compose up -d fetch                 # Fetch service (POST /fetch, GET /health on lss-internal:8090); no GPU
docker compose exec orchestrator lss run <url> --class cats   # force a class instead of finding it (docs/classes.md)
uv pip install -p .venv -e '.[ocr]'        # RapidOCR for the ocr stage (burned-in text); models: docs/ocr.md
.venv/bin/lss highlight <job_dir>          # LLM stages on a job folder: highlight/segments.json
.venv/bin/lss scene <job_dir>              # scene/scene.json (vision model, needs ffmpeg)
.venv/bin/lss script <job_dir> --lang ja   # narration/script.json; LSS_LLM_TEXT_URL / LSS_LLM_VISION_URL override slot URLs
docker compose -f compose/compose.yaml -f compose/mcp.yaml --profile mcp-tunnel up -d --build   # MCP gateway + tunnel, docs/mcp.md
LSS_MONITOR_AUTH=token docker compose --profile monitor-local up -d --build monitor monitor-local   # monitor on 127.0.0.1:8097 (add compose/monitor.yaml, docs/monitor.md)
docker compose -f compose/session-login.yaml --profile local up -d --build   # session-login on 127.0.0.1:8090 (LSS_LOGIN_AUTH=token)
LSS_DOCKER_TESTS=1 .venv/bin/pytest -m integration                         # Docker isolation checks for session-login
```

On macOS, if `lss` can't be imported from the venv, run `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`.

## Commands

```bash
# Setup
./setup.sh                                  # Prerequisites, transcript, frames (no sudo)
python3 bench/llm/make_transcript.py        # Regenerate bench/llm/testdata/transcript.json
bash bench/llm/fetch_frames.sh              # Download Sintel trailer, extract 4 frames (needs ffmpeg, curl)

# GPU stability test (on the GPU machine; gpu_stress.py next to the script or in $LSS_BENCH_DIR)
bash bench/gpu/run_stress.sh <GPU-UUID> [burn_sec]

# LLM benchmark (remote llama.cpp server on a GPU host over SSH)
export LSS_HOST=user@gpu-host               # SSH target, required by run_candidate.sh
bash bench/llm/run_candidate.sh <label> <gpu-uuids-comma> <tasks> <model-under-/models> [mmproj | --] [-- extra llama-server args]
python3 bench/llm/bench.py --url http://<host>:8080 --label <label> --tasks highlight,narration,vision --data bench/llm/testdata --out results.jsonl

# Checks (CI runs all of these)
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
.venv/bin/pytest
python3 -m py_compile bench/llm/bench.py bench/llm/make_transcript.py bench/gpu/gpu_stress.py
bash -n setup.sh bench/gpu/run_stress.sh bench/llm/run_candidate.sh bench/llm/dl.sh bench/llm/fetch_frames.sh
```

Replace `<...>` placeholders before running. Details, host layout, and metric definitions: `bench/README.md`.

## Architecture

```
src/lss/
  gpus.py                  nvidia-smi parsing, per-GPU container isolation check
  config.py                config.yaml schema (gpus, per-task placement lists, models, translate) + defaults
  jobscope.py              cancel + time limits: services kill a cancelled job's process groups; ffmpeg < HTTP < stage limit
  cli.py                   `lss doctor | init | config validate | slots plan|check | asr | reframe | tts | fetch | run`
  slots/client.py          stdlib client for llama-server in router mode (models load/unload, chat, json_schema, images)
  slots/manager.py         which slot serves text_llm / vlm; one resident model per slot (swap), combined mode, keep-alive
  slots/check.py           `lss slots check` smoke test (schema-valid JSON, test-image description)
  slots/compose.py         COMPOSE_FILE for the GPU count
compose/                   compose.yaml (llm-a, asr, reframe, fetch) + gpu2.yaml / gpu3.yaml overlays; host-ports*.yaml debug overlays;
                           asr-cpu.yaml, reframe-cpu.yaml (without a GPU); polystrata-text.yaml (Gemma 4 text slot,
                           docs/polystrata-text.md), strata-text*.yaml older text backend (docs/strata-text.md)
services/polystrata/       image of the Gemma 4 text engine, built from a pinned upstream commit
  gpu/                     GPU broker: broker.py (leases, queue, eviction), server.py (:8098), client.py (`lease()`),
                           cli.py (`lss gpu`), forward.py (loopback port); docs/gpu-broker.md
  asr/                     faster-whisper ASR: devices.py (placement.asr -> candidates, UUID pinning),
                           core.py (speech ratio, speechless, language windows), srt.py, engine.py
                           (VAD -> language runs -> transcript), worker.py (child process), runner.py (fallback),
                           voices.py (who is talking: S1, S2, ... per word; speechbrain | pyannote, CPU),
                          segment.py (sentences + cues), subs.py (VTT, SRT/VTT parsing), platform.py (uploaded
                           subtitle checks), service.py (HTTP API: POST /transcribe, GET /health)
  fetch/                   fetcher.py (yt-dlp probe, preflight + disk guard, capped download), errors.py,
                           bundle.py (ingest bundle: video, subtitles, meta.json, comments.json),
                           comments.py (tree + top-X/depth-Y trim), comment_sources.py (pluggable
                           sources: yt-dlp now; X/TikTok in #22), server.py (HTTP API), settings.py,
                           instagram_comments.py (saved session -> 150 comments ranked by likes + replies of
                           the top 5; falls back to yt-dlp with warning comments_anonymous; compose/fetch-sessions.yaml)
  mcp_gateway/             MCP server (README §6): service.py (Streamable HTTP /mcp, :8096), server.py (tools), media.py (signed /m/ links), auth.py
                           (Access JWT / bearer); compose/mcp.yaml, services/mcp-gateway/, docs/mcp.md
  subs/restore.py          restore the spoken sentence (docs/restore.md): sentences, pairing with printed lines, one validated text-model call
  subs/pieces.py           restored sentence -> display pieces at the old cue places (docs/restore.md §7)
  subs/anchor.py           rules a-d: window + anchor of each translation (mean of lines / caption / same-voice donors / unpaired > 3 s)
  subs/overlay.py          translations over burned-in text: draws (centre of each line, fit, frames, blur region), ffmpeg blur graph (docs/ocr.md)
  qa/                      last stage: checks the video and its texts, sends model faults back to subs/script (docs/qa.md)
  review/                  approve (answers at once, copies in the background) -> library (verified copy, then the job folder is deleted), reject with a reason: service.py,
                           library.py, routes.py (reviews, media with Range, /system), youtube.py (mock); docs/mcp.md
  monitor/                 web page of queue, GPUs and timeline (:8097, /monitor/): jobs.py (job folders),
                           system.py (nvidia-smi, broker), collector.py (shared cached reading), server.py, static/;
                           class editor tab (/monitor/editor): editor.py = checked proxy to the orchestrator
  orchestrator/            store.py (SQLite queue), scheduler.py (lanes, what runs next), share.py (jobs on
                           one source share stages), leases.py (broker), runner.py (retries, cancel, resume), stages.py (the only
                           module that knows the other packages' APIs), fit.py (TTS fit loop), preview.py (POST /tts/preview), held.py (out_of_class jobs, rerun), propose.py (auto-proposed classes, sample.jpg), result.py, service.py, cli.py
  ocr/                     text in the picture (docs/ocr.md): engine.py (RapidOCR, PP-OCR models, Korean fallback),
                           change.py (pixel tests on every frame), stage.py (detect on change -> ocr/ocr.json), track.py (lines -> timed blocks, kind)
  reframe/                 cut + 9:16 (#7): core.py (trim / pad / track choice, trajectory summary), engine.py (worker
                           side: ffmpeg cut, OpenShorts TRACK), vendor.py (path + env of the vendored code),
                           devices.py (placement.reframe), runner.py (fallback), service.py (POST /reframe, GET /health)
  tts/                     narration voice: engine.py (Irodori-TTS-Server child, GPU by UUID, fallback),
                           service.py (HTTP API, captions only, /unload, model download), client.py (script -> wavs)
third_party/openshorts/    vendored OpenShorts TRACK modules (MIT, pinned commit; patches listed in its README)
  subs/                    translation (local_llm | deepl; translate.localize = situation.py brief + check pass, native.py checks),
                           per-language line rules, ASS layout and styles/ (root `styles` links here),
                           burned.py (burned-in text zones, subject zones, repeated subtitles), animate.py (text effects)
                           schedule.py (all text placed together after TTS, readability limits; docs/classes.md)
  subs/place.py            rows of one caption -> one text; printed subtitle completed with the speech -> one matched message drawn on it (docs/ocr.md)
  render/                  final mix and encode: audio.py (plan), ffmpeg.py (graphs), effects.py (cuts, punch-ins, shakes,
                           freezes: times + filters), stage.py, service.py (POST /render)
services/render/           render image (ffmpeg, libass, Noto fonts); sounds/ = CC0 effects + music loops + LICENSES.csv
  sounds/                  sound library (docs/sounds.md): builtin.py (categories, old tags), library.py (user clips, library.json),
                           media.py (upload check + ffmpeg convert), choice.py (seeded clip), routes.py (/sounds, /render/options)
  classes/                 edit presets: model.py (class file, fallback to cats, job copy), store.py ($LSS_CLASSES_DIR, built-in cats)
  brain/                   LLM stages: classify.py (frames -> class or "none fits"), propose.py (held video -> proposed class), highlight.py, scene.py (frames -> vision model), script.py (commentary script, shorten),
                           speakers.py (subtitle colour per detected voice; one narrow merge check),
                           lang.py (per-language rates, limits, hook, generic praise, caption chunks), layers.py (one caption layer at a
                           time, quiet stretches), llm.py (schema calls, repair round), job.py (comments ranked by likes)
docker/fetch/             fetch image: Dockerfile + pinned yt-dlp (requirements.txt)
  sessions/                platform login sessions (#26): sealed-box store, per-platform cookie extraction,
                           cookies.txt parsing, log redaction, Access JWT check, health check, controller (web.py)
                           usage.py: consumers' last use + "Check now" requests (session-checker, `check --watch`)
services/session-login/    session-login image (Chromium + Xvnc + noVNC), seccomp profile, egress proxy (squid allowlist)
services/tts/              tts image (Irodori-TTS v5, torch cu126 for Pascal), pinned requirements, README
services/orchestrator/     orchestrator image (CPU, ffmpeg)
services/asr/              asr image (CUDA 12 + cuDNN 9, Python 3.12), pinned requirements, README
services/reframe/          reframe image (torch cu126 on Debian 12, or CPU build), pinned requirements, README
config/                    example configs (single GPU, three GPUs)
tests/                     pytest suite
bench/
  gpu/gpu_stress.py        CuPy stress test: PCIe, VRAM patterns, SGEMM burn + checks
  gpu/run_stress.sh        WSL wrapper: venv, nvidia-smi monitor, summary
  llm/bench.py             stdlib client: highlight / narration / vision tasks
  llm/run_candidate.sh     starts llama-server in Docker on GPU host over SSH, runs bench.py
  llm/make_transcript.py   builds synthetic 15-min transcript with planted highlight
  llm/dl.sh                Hugging Face download with free-space guard
  llm/fetch_frames.sh      downloads Sintel CC-BY trailer, extracts frames
  llm/testdata/            transcript.json (generated); frames/ (fetched, gitignored)
```

The benchmark is the only running code. `run_candidate.sh` starts a llama.cpp container on the GPU host, then runs `bench.py` in a second container on the same Docker network. `bench.py` posts OpenAI-compatible chat requests and appends one JSON line per run to `results.jsonl`. The planned service (README section 4) is an MCP endpoint behind a Cloudflare Tunnel, with per-GPU model slots.

## Key Files

- `README.md`: full design; the source of truth for the planned system (sections 4, 5, 14)
- `docs/qa.md`: automatic quality check after render: checks, retries with feedback, `qa_failed`
- `docs/classes.md`: classes: file format, how classify decides, held jobs, HTTP API
- `docs/fetch-platforms.md`: Phase 2 per-platform fetch results (works / needs cookies / fails)
- `docs/research/comments-x-tiktok.md`: how to get X and TikTok comments with reply trees (#22)
- `docs/security/session-login.md`: remote-browser login (#26): threat model, isolation controls, checks, Cloudflare Access setup
- `bench/README.md`: how to run both benchmarks, env vars, metric meanings
- `bench/llm/bench.py`: task benchmark and checks
- `bench/gpu/gpu_stress.py`: single-GPU stability test
- `bench/llm/run_candidate.sh`: remote llama-server lifecycle over SSH
- `bench/llm/testdata/transcript.json`: fixture with a planted highlight at 460–506 s
- `setup.sh`: workstation bootstrap for the bench tooling
- `.env.example`: planned service configuration (no code reads it yet)

## Configuration

Bench tooling uses two environment variables: `LSS_HOST` (required by `run_candidate.sh`) and `LLAMA_IMAGE` (optional). Neither is in `.env.example`.

`.env.example` holds the planned service settings. Copy it to `.env` once the service exists:

| Variable | Required | Description |
|----------|----------|-------------|
| `PUBLIC_DOMAIN` | when built | Domain that fronts the MCP endpoint (Cloudflare Tunnel) |
| `GPU_SLOT_A_UUID` | when built | First (or only) GPU, pinned by UUID. One GPU is enough: tasks run in sequence |
| `GPU_SLOT_B_UUID`, `GPU_SLOT_C_UUID` | optional | Extra GPUs; which task uses which GPU first is set by per-task priority lists in `config.yaml` |
| `DEEPL_API_KEY` | optional | Only when `translate.backend: deepl` |
| `CLOUDFLARE_TUNNEL_TOKEN` | when built | Token for the cloudflared service |
| `MCP_BEARER_TOKEN` | no | Optional static bearer token; empty disables it |
| `YOUTUBE_CLIENT_ID` | when built | Google OAuth client ID for YouTube upload |
| `YOUTUBE_CLIENT_SECRET` | when built | Google OAuth client secret |
| `YOUTUBE_REFRESH_TOKEN` | when built | OAuth refresh token, encrypted at rest |
| `TOKEN_ENCRYPTION_KEY` | when built | Key for encrypting the refresh token (name inferred from the design) |
| `SESSION_PUBLIC_KEY` / `SESSION_ENCRYPTION_KEY` | for session-login | Sealed-box key pair from `lss sessions keygen`; session-login gets only the public key |
| `CLOUDFLARE_LOGIN_TUNNEL_TOKEN`, `ACCESS_TEAM_DOMAIN`, `ACCESS_AUD` | for session-login | Separate tunnel + Cloudflare Access app for the login host |
| `MCP_MEDIA_KEY`, `LSS_LIBRARY_DIR` | no | Key for signed video links; host folder for approved videos |
| `LSS_TTS_URL`, `LSS_TTS_API_KEY` | no | tts service address for `lss tts`; optional bearer token |
| `LSS_OCR_MIN_FRAMES` | no | Still frames a text needs to be stored, blurred and translated (default 3; docs/ocr.md) |
| `LSS_COMMENT_THRESHOLD` | no | Scene stage: fewer useful comments than this (default 5; 0 = off) means about 1 frame/s, up to 30 |
| `COOKIES_FILE` | no | Optional Netscape cookies file for sites that need login; read by `lss fetch` and the fetch container (path inside it: `/secrets/<name>`, from `./secrets/`) |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
