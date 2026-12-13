# render service

ffmpeg service on `lss-internal`, port 8094: `POST /render {"job_id"}`, `GET /health`.

Reads `reframe/clip.mp4` and `subs/cues.json`; optional `narration/` (script, wavs), `scene/scene.json`, `src/meta.json`
(credit) and `job.json` (`request.captions`, `request.sfx`). Writes `out/final.mp4`, `out/thumb.jpg`, `out/render.json`.

The ASS is rebuilt here from `cues.json`, because burned-in text and commentary are only known after the subs stage.

    docker compose build render && docker compose up -d render
    docker compose -f compose/compose.yaml -f compose/render-cpu.yaml up -d --build render   # no NVIDIA GPU

## GPU use
Decode (NVDEC) and encode (`h264_nvenc`) run on a gpu-broker lease of `render.vram_mb` on the first card in
`placement.render` with room (default: the list of `placement.vlm`). The libass burn, scaling and the audio mix stay
on the CPU, at low priority (`nice`) and within the container's `cpus` limit. With no lease within
`render.gpu_wait_sec` the service answers 503 `gpu_unavailable` (retryable). libx264 is used only with
`render.allow_cpu_fallback: true`, `LSS_RENDER_ALLOW_CPU_FALLBACK=1` or `lss render --cpu`.

Sound effects come from `sfx/`; only files listed in `sfx/LICENSES.csv` are used.
