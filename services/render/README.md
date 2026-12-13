# render service

CPU-only ffmpeg service on `lss-internal`, port 8094: `POST /render {"job_id"}`, `GET /health`.

Reads `reframe/clip.mp4` and `subs/cues.json`; optional `narration/` (script, wavs), `scene/scene.json`, `src/meta.json`
(credit) and `job.json` (`request.captions`, `request.sfx`). Writes `out/final.mp4`, `out/thumb.jpg`, `out/render.json`.

The ASS is rebuilt here from `cues.json`, because burned-in text and commentary are only known after the subs stage.

    docker compose build render && docker compose up -d render

Sound effects come from `sfx/`; only files listed in `sfx/LICENSES.csv` are used.
