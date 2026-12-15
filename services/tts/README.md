# tts service

Narration voice for `ja` and `en`: [Irodori-TTS v5](https://github.com/Aratako/Irodori-TTS) through
[Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server), both pinned by commit in `requirements.txt`.
Japanese is the model's strong language; English quality is expected to be lower.

- **Devices:** `placement.tts` from `config.yaml` (default: same order as `asr`), then CPU. The model runs in a child
  process pinned to one GPU by UUID. A GPU with less than `tts.min_free_vram_mb` free is skipped.
- **VRAM:** the model loads on the first request and stays loaded (`tts.idle_unload_sec: 0`), because loading takes far
  longer than a job's narration. `POST /unload` frees it.
- **Voices:** `tts.voices.<lang>`, with a fixed seed. A voice is a caption (words) or a built-in `reference` clip. The
  built-in `ja` and `en` voices are one young woman with a cute, girlish voice, from the reference `cute` (`bubbly` is the earlier voice).
- **Same voice on every line:** with a caption alone the voice changes from text to text, even with a fixed seed. A
  reference clip holds it. The clips in `src/lss/tts/voices/` are audio this project synthesized itself from a
  caption; they ship with the service. Audio or file paths sent by a client are refused: no cloning of real people.
- **No cut-off lines:** the model speaks into a predicted length. If a line is still loud at its very end, the service
  generates it again with a longer one (at most twice).
- **Speed:** `tts.voices.<lang>.speed` (built-in: 1.4; a voice you add: 1.0). The model speaks at its own pace and the
  service time-stretches the audio with ffmpeg `atempo`, pitch kept. After changing it, set
  `narration.units_per_sec` (the script's length budget) to match.

## API (on `lss-internal`, `http://tts:8093`)

```
POST /v1/audio/speech            OpenAI-compatible, voice "none" + irodori.voice_caption or .reference; header X-LSS-TTS-Device
POST /v1/audio/speech/duration   predicted length, without synthesizing
POST /unload                     free the VRAM
GET  /health
```

If `LSS_TTS_API_KEY` is set, POST requests need `Authorization: Bearer <key>`.

One request is synthesized at a time. A request with `X-LSS-Priority: preview` (the class editor's voice preview,
sent by the orchestrator's `POST /tts/preview`) is served next, right after the one in progress and before the job
lines that wait; the running request is never stopped.

GPU leases ([docs/gpu-broker.md](../../docs/gpu-broker.md)): the service does not take one itself. Whoever uses it on a
shared machine registers it as a resident (7500 MB; int8: 6000) with `POST http://tts:8093/unload` as its unload URL;
the orchestrator does this. The broker sends no token, so that only works with `LSS_TTS_API_KEY` unset.

## Models (explicit download; the service is offline)

```bash
docker compose build tts
docker run --rm -e HF_HOME=/models/hf -v "$PWD/models:/models" lss-tts:local python -m lss.tts.service download
```

| Model | License |
|---|---|
| `Aratako/Irodori-TTS-v5-Small` | MIT, plus ethical rules (no impersonation, no misinformation) |
| `Aratako/Semantic-DACVAE-Japanese-32dim` (codec) | MIT |
| `sony/silentcipher` (inaudible watermark) | code MIT; the model page states no license |

The default checkpoint is `Aratako/Irodori-TTS-v5-Small` (fp32). `models.tts` or `LSS_TTS_MODEL` can select
`Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only` (MIT) for a card with less than 8 GB free; set
`tts.min_free_vram_mb: 6000` with it.

**Keep the model files where the container reads them fast.** A bind-mounted model folder can be very slow to read in
some Docker setups (we measured about 8 MB/s: the model then takes minutes to load). If loading is slow, copy
`hf/` into a named volume and mount that at `/models`.

## Measured (GTX 1080 Ti, 2 CPUs, other load on the machine, narration lines of 3-4 s)

| | fp32 (default) | bf16 | int8 |
|---|---|---|---|
| Seconds per line, 40 steps | 6 | 5-14 | 8-23 |
| Peak VRAM | 6.9 GB (8.9 GB with 9 s lines) | 5.0 GB | 3.6 GB (5.6 GB with 9 s lines) |
| Model load from a named volume | 80-115 s | 80 s | 40-175 s |

- int8 is CPU-bound (weights are dequantized layer by layer), so it suffers most when CPU is scarce. The server does
  not offer fp16.
- With the model loaded, a 3-4 line job takes about 25 s. 16 steps with `t_schedule_mode: sway` halves that again; it
  is not the default because nobody has compared the sound.
- ASR character/word error rate on 10 ja + 10 en lines (fp32 and int8 alike, normal speed): 2.0% / 0.5%.

### Speed: time stretch, not the model's rate control

Error rate of speech recognition on 3 ja + 3 en lines of a caption voice:

| Speed | 1.0 | 1.5 | 1.75 | 2.0 |
|---|---|---|---|---|
| Model's own (`duration_scale`), ja / en | 0% / 0% | 2% / 11% | 31% / 11% | 52% / 37% |
| ffmpeg `atempo`, ja / en | (same) | 0% / 0% | 0% / 0% | 0% / 5% |

Use `speed` (the time stretch) to make a voice faster, never `irodori.duration_scale` below 1.

Reference against caption alone (5 ja + 5 en lines, one of 2 characters to one of 50, normal speed): recognition error
ja 5.4% / en 2.6% with the reference, 6.5% / 2.6% with the caption.

- CPU fallback (only with `allow_cpu_fallback: true`): about 25-35x real time on a busy machine.
- With the vision model (about 8.9 GB) on an 11 GB card, tts does not fit next to it.
