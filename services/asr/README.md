# asr service

Audio or video from an ingest bundle (#21) in, timed source-language subtitles out (issue #23).
Choices and their evidence: [docs/decisions/subtitle-approach.md](../../docs/decisions/subtitle-approach.md).

- **Engine:** faster-whisper `large-v3-turbo` int8 on GPU, `small` int8 on CPU (`models.asr`, `models.asr_cpu`).
- **Devices:** `placement.asr` from `config.yaml`, with fallback down the list, then CPU. Each attempt runs in a
  worker process pinned to one GPU by UUID.
- **The model stays loaded** between requests when the caller asks for it (`keep_loaded`). The orchestrator does so when
  a GPU broker is in use: it registers asr as a resident (1.9 GB), and the broker calls `/unload` when it needs the
  room. Loading can take far longer than transcribing a short clip (46-52 s against 8 s from a slow disk).
- **Uploaded platform subtitles in the spoken language** replace ASR when they pass the quality checks
  (`asr.platform_subtitles: prefer_manual | never`).
- **Language:** detected per 30 s chunk of speech. Audio that switches language is split and each part is
  transcribed in its own language. Hindi/Urdu near-ties are resolved by the bundle's subtitle tracks or
  title/description script, then `asr.hi_ur_default`.
- **Who is talking** (`lss.asr.voices`): every word (platform tracks: every cue) gets a voice id `S1`, `S2`, ... in
  order of first speech; sentences and cues never mix two voices, and `transcript.json` lists `voices`
  (`{id, seconds}`) and the `diarizer` that found them. It runs on the CPU after transcription. If it fails (model not
  downloaded), the transcript is written without voices and `warnings` says why.
- **Output** in `<job>/asr/`: `source.srt`, `source.vtt`, and `transcript.json` with words, sentences
  (translation units for #8), cues, language windows and runs, device and timings.

## API (on `lss-internal`, `http://asr:8091`)

```
POST /transcribe   {"job_id": "<id>"}  or  {"path": "<id>/src/video.mp4"}
                   optional: "language": "en" (force), "model": "small" (all devices), "device": "cpu" | "<gpu name>",
                             "keep_loaded": true (leave the model on the GPU for the next request)
POST /unload       {"unloaded": true | false}   free a kept model
GET  /health       {"status": "ok" | "degraded", "busy", "loaded", "devices", "cuda_devices", "models": {..., "present"}}
```

One transcription runs at a time; a second request gets `503 busy`. Errors use
`{"error": {"code", "class", "message"}}`. If ASR fails on every device and the bundle has the platform's
automatic track in the original language, that track is used (`source: platform_auto`). Otherwise the response
is `503 asr_failed` with the attempts.

## Models (explicit download; the service is offline)

The container reads faster-whisper weights from `${LSS_MODELS_DIR:-./models}/hf`, in the Hugging Face cache
layout. It sets `HF_HUB_OFFLINE=1` and never downloads. Download once, from a container that has network access:

```bash
docker compose build asr
docker run --rm -v "$PWD/models:/models" lss-asr:local python -m lss.asr.service download large-v3-turbo small speechbrain
```

### Speaker models

`LSS_ASR_DIARIZER` picks the backend: `speechbrain` (default), `pyannote`, or `none`. Both run on the CPU, are pinned
to the revisions in `lss/asr/voices.py`, and are only read from `$HF_HOME` at run time.

| Backend | Models | Account |
|---------|--------|---------|
| `speechbrain` | `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0), with our own grouping of the speech | none |
| `pyannote` | `pyannote/speaker-diarization-3.1` + `segmentation-3.0` (MIT, gated) + `wespeaker-voxceleb-resnet34-LM` (CC-BY-4.0) | Hugging Face token; accept the terms of the two gated models first |

For pyannote, give the token to the download only, never to the running service. It is read from `HF_TOKEN` or from
the file named by `LSS_HF_TOKEN_FILE`:

```bash
# HF_TOKEN set in your shell; `-e HF_TOKEN` passes it without putting it on the command line
docker run --rm -e HF_TOKEN -v "$PWD/models:/models" -e HF_HUB_OFFLINE=0 lss-asr:local \
    python -m lss.asr.service download pyannote
```

If `pyannote` is chosen and fails, `speechbrain` is used and `warnings` says so. pyannote's usage reporting is off
(`PYANNOTE_METRICS_ENABLED=0`).

## Run

```bash
docker compose up -d asr                                              # GPU host (config.yaml from `lss init`)
docker compose -f compose/compose.yaml -f compose/asr-cpu.yaml up -d asr   # machine without an NVIDIA GPU
```

`compose.yaml` needs `GPU_SLOT_A_UUID` to parse. On a CPU-only machine, any placeholder works when only `asr` is
started. The CLI does the same work without the service: `lss asr <file>`.
