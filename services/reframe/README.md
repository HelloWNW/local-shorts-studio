# reframe service

A time range of the source video in, a vertical clip out (issue #7). Design: README §7.6.

| Source (width / height) | Path |
|---|---|
| Vertical (≤ 0.65) | `trim`: cut only, same size. The whole video is stream-copied, untouched. |
| Square or near it (0.65–1.2, including 4:5) | `pad`: full frame over a blurred 1080x1920 backdrop |
| Landscape (> 1.2) | `track`: 9:16 crop that follows the face, at least 1080 wide |

`track` is [OpenShorts'](../../third_party/openshorts/README.md) TRACK code. It finds the shots (TransNetV2) and faces
(MediaPipe), then smooths the camera. The camera holds still while the face stays near the middle of the crop and cuts
with the shot. Shots with no face, or with more than one, get a blurred background instead of a crop (`general`).

## API (on `lss-internal`, `http://reframe:8092`)

```
POST /reframe   {"job_id": "<id>", "start": 12.5, "end": 42.0}
                start/end in seconds, optional (default: the whole video); optional "device": "cpu" | "<gpu name>"
GET  /health    {"status": "ok" | "degraded", "busy", "devices", "cuda_devices", "models", "yolo_enabled", ...}
```

Reads `<job>/src/video.*`, writes `<job>/reframe/clip.mp4` (H.264 8-bit + AAC, or a copy of the source streams) and
`reframe.json`: path taken, device, encoder, every attempt, timings, and the crop trajectory (per-shot layout and x range, plus
key frames). The response is the same JSON. One job runs at a time; a second request gets `503 busy`. Errors use
`{"error": {"code", "class", "message"}}`.

## Devices

`placement.reframe` in `config.yaml`, default the same list as `asr`; the two can share a card. Each attempt runs in a
worker process pinned to one GPU by UUID. If it fails, the next entry is tried, then CPU.

A vertical source that is used whole is stream-copied: no GPU work, no quality loss, about a second. torch is only
imported for tracking, since that alone takes 10-20 s.

The GPU does video decoding, encoding (NVENC) and shot detection. **MediaPipe face detection always runs on the CPU.**
If NVDEC or NVENC is not usable, that step runs on the CPU; `encoder`, `gpu_decode` and `warnings` in `reframe.json`
show it.

## Run

```bash
docker compose build reframe && docker compose up -d reframe        # GPU host (config.yaml from `lss init`)
docker compose -f compose/compose.yaml -f compose/reframe-cpu.yaml up -d --build reframe   # no NVIDIA GPU
lss reframe video.mp4 --start 30 --end 60                           # CLI, needs: uv pip install -e '.[reframe]'
```

Models: none to download by default. MediaPipe's face model and the TransNetV2 weights ship inside their packages.

## Measured on a GTX 1080 Ti

Landscape 1080p sources through the API. The machine was shared with other GPU and CPU work, so timings vary a lot
between runs: read them as rough.

| Job | Device | cut | reframe | total |
|---|---|---|---|---|
| 30 s, one shot | GPU | 21 s | 109 s | 149 s |
| 30 s, one shot | CPU (fallback run) | 68 s | 190 s | 268 s |
| 45 s, three shots | GPU | 46 s | 84 s | 146 s |

- The fastest 30 s GPU run took 78 s; one taken while another model was loading on the same card took 283 s.
- GPU memory: about 600 MB above idle at the peak (228 MB of it torch). The other cards' usage did not change.
- A wrong GPU UUID fails that attempt in about 8 s and the job finishes on CPU; `attempts` records both.
- torch `2.11.0+cu126` runs on this Pascal card, and NVENC and NVDEC work.

## Licenses

| Part | License |
|---|---|
| OpenShorts code, TransNetV2 | MIT |
| MediaPipe, OpenCV | Apache-2.0 |
| PySceneDetect, PyTorch | BSD |
| ffmpeg (Debian package, called as a program) | GPL |
| **`ultralytics` (YOLOv8) and its weights** | **AGPL-3.0: optional, not in the default image** |

YOLO only helps when a tracked person's face is not visible for a moment: it keeps the camera on the body. Without it
the camera holds its position. To turn it on:

1. Build with it: `LSS_REFRAME_WITH_YOLO=1 docker compose build reframe`
2. Download the weights, from a container with network access:
   `docker run --rm --user 0 -v "$PWD/models:/models" lss-reframe:local python -m lss.reframe.service download`
3. Set `reframe.yolo: true` in `config.yaml`.

What AGPL means here (not legal advice): running it privately adds no obligation. Publishing an image that contains it
means offering the complete corresponding source under the AGPL, and letting others use a modified version over a
network does too. So do not publish an image built with `WITH_YOLO=1` as if it were MIT.
