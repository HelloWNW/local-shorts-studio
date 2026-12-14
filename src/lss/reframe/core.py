"""Pure logic: which path a source takes, time range checks, pad filtergraph, crop trajectory summary."""

from __future__ import annotations

import math
from fractions import Fraction

TARGET_ASPECT = 9 / 16
OUT_W, OUT_H = 1080, 1920  # pad canvas
# width / height: up to VERTICAL_MAX is already a vertical short (trim only), up to PAD_MAX is "square or near it"
# (pad; a 9:16 crop would cut a third or more of a frame that was composed tight), anything wider is tracked.
VERTICAL_MAX = 0.65
PAD_MAX = 1.2
WHOLE_TOLERANCE_SEC = 0.05  # this close to the end is the end: the caller rounds the duration too
END_TOLERANCE_SEC = 0.5  # containers round durations; a range may end this much past the probed end
MAX_KEYFRAMES = 200


def mode_for(width: int, height: int) -> str:
    """trim | pad | track, from the displayed size."""
    if width <= 0 or height <= 0:
        raise ValueError(f"bad video size {width}x{height}")
    ratio = width / height
    if ratio <= VERTICAL_MAX:
        return "trim"
    return "pad" if ratio <= PAD_MAX else "track"


def parse_probe(data: dict) -> dict:
    """ffprobe JSON -> displayed width/height (rotation applied), fps, duration, has_audio."""
    streams = data.get("streams") or []
    video = next(
        (s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")),
        None,
    )
    if video is None:
        raise ValueError("no video stream")
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    rotation = next((s["rotation"] for s in video.get("side_data_list") or [] if "rotation" in s), 0)
    if round(float(rotation)) % 180:
        width, height = height, width
    duration = float((data.get("format") or {}).get("duration") or video.get("duration") or 0)
    if duration <= 0:
        raise ValueError("unknown video duration")
    try:
        fps = float(Fraction(video.get("avg_frame_rate") or "0/1"))
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_sec": round(duration, 3),
        "codec": video.get("codec_name"),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def clip_range(start: float | None, end: float | None, duration: float) -> tuple[float, float, bool]:
    """(start, end, whole): the range to cut inside the source; whole = nothing is trimmed."""
    s = 0.0 if start is None else float(start)
    e = duration if end is None else float(end)
    if s >= duration or e > duration + END_TOLERANCE_SEC:
        raise ValueError(f"range {s:g}..{'end' if end is None else f'{e:g}'} is outside the video ({duration:g} s)")
    e = min(e, duration)
    if not (math.isfinite(s) and math.isfinite(e)) or s < 0 or e <= s:
        raise ValueError(f"bad range {start}..{end}: need 0 <= start < end")
    if s == 0 and duration - e <= WHOLE_TOLERANCE_SEC:
        return s, duration, True
    return s, e, False


def pad_graph(backdrop: str) -> str:
    """Whole frame at full width over a blurred copy of itself; `backdrop` fills OUT_W x OUT_H."""
    return (
        f"[0:v]split=2[a][b];[a]{backdrop}[bg];"
        f"[b]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:force_divisible_by=2[fg];"
        f"[bg][fg]overlay=x=(W-w)/2:y=(H-h)/2,setsar=1[v]"
    )


def trajectory_summary(xs: list, ranges: list[dict], crop_w: int, crop_h: int, src_w: int, fps: float) -> dict:
    """Crop path in source pixels: per scene its layout and x range, plus change points (at most MAX_KEYFRAMES)."""
    scenes = []
    for r in ranges:
        a, b = round(r["start"] * fps), round(r["end"] * fps)
        part = [x for x in xs[a:b] if x is not None]
        scene = {"start": r["start"], "end": r["end"], "layout": r["layout"]}
        if part and r["layout"] == "track":
            travel = sum(abs(q - p) for p, q in zip(part, part[1:], strict=False))
            scene |= {"x_min": min(part), "x_max": max(part), "travel_px": travel}
        scenes.append(scene)
    points = [[round(i / fps, 3), x] for i, x in enumerate(xs) if i == 0 or x != xs[i - 1]]
    step = math.ceil(len(points) / MAX_KEYFRAMES) or 1
    return {
        "crop_w": crop_w,
        "crop_h": crop_h,
        "source_w": src_w,
        "frames": len(xs),
        "scenes": scenes,
        "keyframes": points[::step],  # [seconds, crop x]; x is null where the layout has no moving crop
        "keyframes_thinned": step > 1,
    }
