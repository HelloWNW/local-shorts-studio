"""The finished file itself: streams, format, a full decode, A/V sync and loudness (ffprobe and ffmpeg, CPU)."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from lss.qa.finding import WARN, finding

WIDTH, HEIGHT, FPS = 1080, 1920, 30.0
AV_START_TOL, AV_END_TOL, DURATION_TOL = 0.05, 0.10, 0.15  # s
LUFS_TOL = 1.0  # LU, measured against what render.json recorded
TARGET_LUFS, TARGET_TOL = -14.0, 2.0  # what the render aims at; further off is only a warning
GAP_SEC = 0.05  # a hole between two frames' timestamps
DECODE_TIMEOUT_SEC = 300.0

Run = Callable[[list[str]], subprocess.CompletedProcess]


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["nice", *cmd], capture_output=True, text=True, errors="replace", timeout=DECODE_TIMEOUT_SEC, check=False
    )


def probe(path: Path, *, run: Run = _run) -> dict:
    done = run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
    if done.returncode:
        return {"error": done.stderr.strip()[-300:]}
    try:
        return json.loads(done.stdout)
    except ValueError:
        return {"error": "ffprobe wrote no JSON"}


def decode(path: Path, *, run: Run = _run) -> dict:
    """Decode every video and audio frame once: errors, frame counts, first and last timestamps, gaps, loudness."""
    done = run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "level+info",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-i",
            str(path),
            "-filter_complex",
            "[0:a:0]ebur128=framelog=verbose[a]",
            "-map",
            "0:v:0",
            "-map",
            "[a]",
            "-f",
            "framecrc",
            "-",
        ]
    )
    base: dict[int, float] = {}
    streams: dict[int, dict] = {}
    for line in done.stdout.splitlines():
        if line.startswith("#"):
            if m := re.match(r"#tb (\d+): (\d+)/(\d+)", line):
                base[int(m[1])] = int(m[2]) / int(m[3])
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 6:
            continue
        index, pts, length = int(parts[0]), int(parts[2]), int(parts[3])
        tb = base.get(index, 1.0)
        start, end = pts * tb, (pts + length) * tb
        s = streams.setdefault(index, {"count": 0, "first": start, "end": start, "gaps": 0})
        if s["count"] and start - s["end"] > GAP_SEC:
            s["gaps"] += 1
        s["count"] += 1
        s["end"] = end
    errors = [x for x in done.stderr.splitlines() if x.startswith(("[error]", "[fatal]", "[panic]"))]
    loud = re.findall(r"Integrated loudness:.*?I:\s*(-?[\d.]+) LUFS", done.stderr, re.S)
    return {
        "returncode": done.returncode,
        "errors": errors[:5],
        "video": streams.get(0),
        "audio": streams.get(1),
        "lufs": float(loud[-1]) if loud else None,
    }


def _rate(text: object) -> float:
    try:
        a, _, b = str(text).partition("/")
        return float(a) / float(b or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def check_media(
    video: Path, render: dict, *, probe: Callable[[Path], dict] = probe, decode: Callable[[Path], dict] = decode
) -> list[dict]:
    """Everything wrong with the file: all of it is the pipeline's fault, a new text would not change it."""
    if not video.is_file() or not video.stat().st_size:
        return [finding("video", "out/final.mp4 is missing or empty")]
    info = probe(video)
    if "error" in info:
        return [finding("decode", f"the video cannot be read: {info['error']}")]
    found: list[dict] = []
    streams = info.get("streams") or []
    pictures = [s for s in streams if s.get("codec_type") == "video"]
    sounds = [s for s in streams if s.get("codec_type") == "audio"]
    if len(pictures) != 1 or len(sounds) != 1:
        return [finding("format", f"{len(pictures)} video and {len(sounds)} audio streams, expected one of each")]
    v, a = pictures[0], sounds[0]
    size = (v.get("width"), v.get("height"))
    if size != (WIDTH, HEIGHT):
        found.append(finding("format", f"size {size[0]}x{size[1]}, expected {WIDTH}x{HEIGHT}"))
    if v.get("sample_aspect_ratio") not in (None, "1:1", "0:1"):
        found.append(finding("format", f"sample aspect ratio {v['sample_aspect_ratio']}"))
    if any(x.get("rotation") for x in v.get("side_data_list") or []):
        found.append(finding("format", "the video carries rotation metadata"))
    fps = _rate(v.get("avg_frame_rate"))
    wanted = float(render.get("fps") or 0.0)  # the render keeps the frame rate of its source
    if wanted and abs(fps - wanted) > 0.05:
        found.append(finding("format", f"{fps:.3f} frames per second, the render planned {wanted:g}"))
    elif not wanted and abs(fps - FPS) > 0.05:
        found.append(finding("format", f"{fps:.3f} frames per second, not {FPS:g}", severity=WARN))
    if (v.get("pix_fmt"), v.get("codec_name"), a.get("codec_name")) != ("yuv420p", "h264", "aac"):
        got = f"{v.get('codec_name')} {v.get('pix_fmt')} / {a.get('codec_name')}"
        found.append(finding("format", f"{got}, expected h264 yuv420p / aac", severity=WARN))

    d = decode(video)
    if d["returncode"] or d["errors"]:
        found.append(finding("decode", f"decode errors (exit {d['returncode']}): {'; '.join(d['errors'][:2])}"))
    sv, sa = d.get("video"), d.get("audio")
    if not sv or not sa:
        return [*found, finding("decode", "decoding gave no video or no audio frames")]
    counted = int(v.get("nb_frames") or 0)
    if counted and counted != sv["count"]:
        found.append(finding("decode", f"decoded {sv['count']} frames, the file says {counted}"))
    for name, s in (("video", sv), ("audio", sa)):
        if s["gaps"]:
            found.append(finding("sync", f"{s['gaps']} gap(s) in the {name} timestamps"))
    if abs(start := sa["first"] - sv["first"]) > AV_START_TOL:
        found.append(finding("sync", f"audio starts {start:+.3f} s off the video"))
    if abs(end := sa["end"] - sv["end"]) > AV_END_TOL:
        found.append(finding("sync", f"audio ends {end:+.3f} s off the video"))
    length = sv["end"] - sv["first"]
    if (planned := render.get("duration_sec")) and abs(length - planned) > DURATION_TOL + AV_END_TOL:
        found.append(finding("format", f"{length:.2f} s long, the render planned {planned:.2f} s"))
    lufs, recorded = d.get("lufs"), (render.get("loudness") or {}).get("lufs")
    if lufs is not None and recorded is not None and abs(lufs - recorded) > LUFS_TOL:
        found.append(finding("loudness", f"{lufs:.1f} LUFS, the render measured {recorded:.1f}"))
    elif lufs is not None and lufs > -60 and abs(lufs - TARGET_LUFS) > TARGET_TOL:
        found.append(finding("loudness", f"{lufs:.1f} LUFS, the target is {TARGET_LUFS:g}", severity=WARN))
    return found
