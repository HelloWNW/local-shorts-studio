# OpenShorts (vendored subset)

Face-tracked 9:16 reframing ("TRACK") from [mutonby/openshorts](https://github.com/mutonby/openshorts), used by
`src/lss/reframe/`.

- **Commit:** `8779f2e6dd15e7ded49e63a41e964977025a3cd8` (2026-12-10)
- **License:** MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Nothing from upstream's separately licensed `cloud/`
  folder is included.

## Files

| File | State |
|---|---|
| `reframe_v2.py`, `active_speaker.py`, `camera_inset.py`, `ffmpeg_utils.py`, `frame_sampler.py`, `gpu_decode.py`, `gpu_render.py`, `layout_ranges.py`, `punch_in.py`, `scene_detection.py`, `screencast_layout.py`, `split_layout.py`, `LICENSE`, `NOTICE` | unchanged |
| `main.py` | **excerpt, patched** (below) |

`camera_inset.py`, `punch_in.py`, `screencast_layout.py` and `gpu_render.py` are here only because `reframe_v2.py` imports
them; `lss.reframe.vendor.FORCED_ENV` switches their features off. `screencast_layout.py` contains upstream's Gemini
call: it is unreachable with `SCREENCAST_LAYOUT=0`, its client library is not installed, and the container has no
internet access.

## Patches in `main.py`

Upstream's `main.py` is the whole application. Kept verbatim: `SmoothedCameraman`, `SpeakerTracker`, the MediaPipe and
YOLO detectors, `analyze_scenes_strategy`, `detect_scenes`, `get_video_resolution`. Changed, each marked `LOCAL PATCH`:

1. The import header: only what the kept code needs.
2. YOLO is optional. Upstream imports `ultralytics` (AGPL-3.0) and loads weights at import time; here that happens on
   first use and only with `LSS_REFRAME_YOLO=1`. Otherwise the person detector returns "nobody".

`lss.reframe.engine` also replaces one function at run time without editing the file: `gpu_decode._free_mb`, which
upstream reads with `nvidia-smi` from the first card listed. We ask torch for the pinned card: the container may have no
`nvidia-smi` at all, which would silently turn on-card decoding off.

## Updating

Copy the unchanged files from the new commit, redo the `main.py` excerpt, update the commit above, then run
`pytest tests/test_reframe.py` with the `reframe` extra installed (without it the two tracking tests are skipped).
