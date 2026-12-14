"""Cut a clip and make it vertical. Runs inside the worker process (lss.reframe.worker).

trim  (vertical source):  the range only, same size; a whole clip is stream-copied
pad   (near square):      the range over a blurred 9:16 backdrop
track (landscape):        the range, then OpenShorts' reframe_v2 (face-tracked crop;
                          GENERAL, a blurred background, where there is no single face)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from lss.reframe.core import TARGET_ASPECT, clip_range, mode_for, pad_graph, parse_probe, trajectory_summary
from lss.reframe.vendor import add_to_path

FFMPEG_TIMEOUT_SEC = 3600


class InputError(ValueError):
    """The request or the file is wrong: no other device would do better."""


def probe(path: str | Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        reason = (out.stderr.strip().splitlines() or ["unknown error"])[-1]
        raise InputError(f"not a readable video: {reason}")
    try:
        return parse_probe(json.loads(out.stdout))
    except ValueError as e:
        raise InputError(str(e)) from e


def _ffmpeg(args: list[str]) -> None:
    cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", *args]
    out = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=FFMPEG_TIMEOUT_SEC)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg exited {out.returncode}: {(out.stderr or '').strip()[-500:]}")


def _encode(src: str, dst: str, start: float, end: float, *, tier: str, on_gpu: bool, graph: str | None = None) -> None:
    """Cut [start, end] frame-accurately. Output is always 8-bit 4:2:0 H.264 + AAC, whatever the source is."""
    import ffmpeg_utils

    video = ffmpeg_utils.video_encode_args(tier)
    if "-pix_fmt" not in video:
        video += ["-pix_fmt", "yuv420p"]
    if tier == ffmpeg_utils.INTERMEDIATE:
        video += ffmpeg_utils.cut_gop_args()
    _ffmpeg(
        [
            # plain -hwaccel decodes on the CPU by itself when the card cannot (codec, memory)
            *(["-hwaccel", "cuda"] if on_gpu else []),
            *["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", src],
            *(["-filter_complex", graph, "-map", "[v]"] if graph else ["-map", "0:v:0"]),
            *["-map", "0:a:0?", *video, *ffmpeg_utils.audio_encode_args(), "-b:a", "192k"],
            *[*ffmpeg_utils.METADATA_SCRUB, "-movflags", "+faststart", dst],
        ]
    )


def _track(clip: str, dst: str, device: str) -> dict:
    """OpenShorts TRACK on an already cut clip. Returns trajectory, detector stats and the scene engine used."""
    import gpu_decode
    import main as m
    import reframe_v2
    import scene_detection

    if m.YOLO_ENABLED and not Path(os.environ.get("YOLO_MODEL_PATH") or "").is_file():
        raise RuntimeError("reframe.yolo is on but $YOLO_MODEL_PATH has no weights (run the `download` command)")
    if device == "cuda":
        # Load on the card now: an out-of-memory error must fail this device, not degrade to PySceneDetect.
        scene_detection.warm_model()
        # Upstream reads the free memory of the first card nvidia-smi lists; ask for the pinned one.
        gpu_decode._free_mb = _pinned_free_mb

    seen = {"frames_checked": 0, "frames_with_face": 0}
    xs: list = []
    info = {"scene_engine": "transnetv2"}
    detect, analyze, legacy = (
        m.detect_face_candidates,
        reframe_v2._analyze_trajectory,
        scene_detection._detect_pyscenedetect,
    )

    def counting_detect(frame):
        faces = detect(frame)
        seen["frames_checked"] += 1
        seen["frames_with_face"] += bool(faces)
        return faces

    def keeping_analyze(*args, **kwargs):
        xs[:] = analyze(*args, **kwargs)
        return xs

    def noting_legacy(path):
        info["scene_engine"] = "pyscenedetect"
        return legacy(path)

    m.detect_face_candidates = counting_detect
    reframe_v2._analyze_trajectory = keeping_analyze
    scene_detection._detect_pyscenedetect = noting_legacy
    try:
        reframe_v2.render(clip, dst, TARGET_ASPECT)
    finally:
        m.detect_face_candidates = detect
        reframe_v2._analyze_trajectory = analyze
        scene_detection._detect_pyscenedetect = legacy

    sidecar = Path(reframe_v2.layout_ranges.sidecar_path(dst))
    ranges = reframe_v2.layout_ranges.read(dst)
    sidecar.unlink(missing_ok=True)
    meta = probe(clip)
    w, h = meta["width"], meta["height"]
    cam = m.SmoothedCameraman(0, 0, w, h, aspect_ratio=TARGET_ASPECT)
    # Same rate the engine used to turn frames into the times in `ranges`.
    fps = len(xs) / ranges[-1]["end"] if ranges and ranges[-1]["end"] else meta["fps"]
    info["trajectory"] = trajectory_summary(xs, ranges, cam.crop_width, cam.crop_height, w, fps)
    info["detector"] = {"face": "mediapipe", "person_fallback": "yolo" if m.YOLO_ENABLED else None, **seen}
    info["gpu_decode"] = dict(gpu_decode.STATS)
    return info


def _pinned_free_mb() -> int | None:
    """Free memory (MB) of the worker's GPU, or None when it cannot be read.

    Asked through torch, which sees only the pinned card: the container may have no nvidia-smi.
    """
    import torch

    try:
        return torch.cuda.mem_get_info()[0] // 2**20
    except RuntimeError:
        return None


def _require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device visible to the worker (check CUDA_VISIBLE_DEVICES / driver)")
    torch.zeros(1, device="cuda").add_(1)  # a kernel for this architecture really runs


def reframe(src: str, dst: str, work_dir: str, *, start: float | None, end: float | None, device: str) -> dict:
    """Write the vertical clip to `dst`; `work_dir` holds the intermediate cut."""
    meta = probe(src)
    try:
        s, e, whole = clip_range(start, end, meta["duration_sec"])
        mode = mode_for(meta["width"], meta["height"])
    except ValueError as err:
        raise InputError(str(err)) from err
    on_gpu = device == "cuda"
    add_to_path()
    import ffmpeg_utils

    # Importing torch takes 10-20 s, and only tracking uses it. A copy needs no GPU; for a plain encode, a working
    # NVENC is proof enough that the card is there.
    if on_gpu and not (mode == "trim" and whole) and (mode == "track" or not ffmpeg_utils.nvenc_available()):
        _require_cuda()

    timings: dict[str, float] = {}
    info: dict = {"trajectory": None, "detector": None, "scene_engine": None}
    t = time.monotonic()
    if mode == "trim" and whole:
        _ffmpeg(["-i", src, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy", "-movflags", "+faststart", dst])
    elif mode == "trim":
        _encode(src, dst, s, e, tier=ffmpeg_utils.QUALITY_FAST, on_gpu=on_gpu)
    elif mode == "pad":
        graph = pad_graph(ffmpeg_utils.blurred_backdrop(1080, 1920, 12))
        _encode(src, dst, s, e, tier=ffmpeg_utils.QUALITY_FAST, on_gpu=on_gpu, graph=graph)
    else:
        cut = str(Path(work_dir) / "cut.mp4")
        _encode(src, cut, s, e, tier=ffmpeg_utils.INTERMEDIATE, on_gpu=on_gpu)
        timings["cut_sec"] = round(time.monotonic() - t, 3)
        t = time.monotonic()
        info |= _track(cut, dst, device)
    timings["reframe_sec" if mode == "track" else "encode_sec"] = round(time.monotonic() - t, 3)

    if mode == "trim" and whole:
        encoder = "copy"
    else:
        encoder = "h264_nvenc" if on_gpu and ffmpeg_utils.nvenc_available() else "libx264"
    if on_gpu and mode == "track":
        import torch

        info["torch_peak_vram_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
    out = probe(dst)
    return {
        "mode": mode,
        "start": s,
        "end": e,
        "source": meta,
        "output": {k: out[k] for k in ("width", "height", "fps", "duration_sec", "has_audio")},
        "encoder": encoder,
        **info,
        "timings": timings,
    }
