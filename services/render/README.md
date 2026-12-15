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

`render.concurrency` (default 2) renders run at once; a further request gets `503 busy`. They share the container's
`cpus` limit, and each takes its own lease, on another card when the first has no room left.

Sound effects and background music come from the job's class (docs/sounds.md): built-in clips from `sounds/` in the image (only files listed in `sounds/LICENSES.csv`), the user's clips from `/data/sounds`, mounted read-only.

## NVENC against libx264
Measured on a GTX 1080 Ti: an 18.5 s 1080x1920 video with all text layers, container capped at 2 CPUs. SSIM and PSNR
are against a lossless encode of the same frames. One run each; encode times on a shared host vary by several seconds.

| Encoder | Encode | CPU time (whole render) | Size | SSIM | PSNR |
|---|---|---|---|---|---|
| libx264 medium, CRF 20 (CPU) | 75 s | 155 s | 15.6 MB | 0.9924 | 46.0 dB |
| NVENC p5, CQ 19 | 21 s | 22 s | 35.4 MB | 0.9952 | 48.6 dB |
| NVENC p5, CQ 21 | 23 s | 22 s | 28.4 MB | 0.9941 | 47.3 dB |
| **NVENC p5, CQ 23** (used) | 29 s | 24 s | 22.7 MB | 0.9928 | 46.0 dB |
| NVENC p5, CQ 25 | 31 s | 27 s | 18.4 MB | 0.9912 | 44.7 dB |

CQ 23 matches libx264's measured quality with about a seventh of the CPU time, in a file about 45% larger.

NVDEC + NVENC peaked at 571 MB of VRAM on that card, so the lease (`render.vram_mb`) is 700 MB.
