# tts service

Narration voice for `ja` and `en`: [Irodori-TTS v5](https://github.com/Aratako/Irodori-TTS) through
[Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server), both pinned by commit in `requirements.txt`.
Japanese is the model's strong language; English quality is expected to be lower.

- **Devices:** `placement.tts` from `config.yaml` (default: same order as `asr`), then CPU. The model runs in a child
  process pinned to one GPU by UUID. A GPU with less than `tts.min_free_vram_mb` free is skipped.
- **VRAM:** the model loads on the first request and unloads after `tts.idle_unload_sec`, or on `POST /unload`.
- **Voices:** described by captions (`tts.voices.<lang>`), with a fixed seed. Reference audio and voice uploads are
  refused: no cloning of real people.

## API (on `lss-internal`, `http://tts:8093`)

```
POST /v1/audio/speech            OpenAI-compatible, voice "none" + irodori.voice_caption; header X-LSS-TTS-Device
POST /v1/audio/speech/duration   predicted length, without synthesizing
POST /unload                     free the VRAM
GET  /health
```

If `LSS_TTS_API_KEY` is set, POST requests need `Authorization: Bearer <key>`.

GPU leases ([docs/gpu-broker.md](../../docs/gpu-broker.md)): the service does not take one itself. Whoever uses it on a
shared machine takes a lease (6000 MB for int8) and may register `POST http://tts:8093/unload` as its unload URL.
The broker sends no token, so that only works with `LSS_TTS_API_KEY` unset.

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

The default checkpoint is `Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only` (MIT). The fp32
`Irodori-TTS-v5-Small` is also downloaded: the CPU fallback uses it. Override with `models.tts` or `LSS_TTS_MODEL`.

## Measured (GTX 1080 Ti, 10 ja + 10 en narration lines of 5-9 s audio, 40 steps)

| | int8 (default) | fp32 |
|---|---|---|
| VRAM loaded / synthesis peak | 2.2 / 5.6 GB | 5.4 / 8.9 GB |
| First request (model load) | 75 s | 120 s |
| Real-time factor, ja (min / mean / max) | 0.89 / 1.13 / 1.25 | 0.84 / 1.08 / 1.34 |
| Real-time factor, en (min / mean / max) | 1.31 / 1.55 / 1.86 | 0.93 / 1.21 / 1.87 |
| ASR character error rate, ja | 2.0% | 2.0% |
| ASR word error rate, en | 0.5% | 0.5% |

- Intelligibility check: each wav transcribed with faster-whisper `large-v3-turbo` and compared with the text. The few
  differences are spelling variants (e.g. 30分 for 三十分). Nobody has judged naturalness by this table.
- 16-33% of each line is silence (pauses); at most one full-scale sample per line. Same seed, same audio.
- CPU fallback (fp32): about 25-35x real time on a busy host. Usable only for a line or two.
- With the vision model (about 8.9 GB) on an 11 GB card, neither variant fits next to it.
