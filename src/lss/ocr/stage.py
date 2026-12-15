"""ocr stage: reframe/clip.mp4 -> ocr/ocr.json, the text in the picture with its exact place and time.

The clip is sampled at FPS frames per second. Every frame goes through the detector; a line is only recognised again
when its picture changed since the previous frame, so a subtitle shown for two seconds costs one recognition.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from lss.ocr.engine import DET_MODEL, KOREAN_MODEL, MIN_SCORE, REC_MODEL, OcrError, Reader, Reading
from lss.ocr.track import Line, blocks, letters

FPS = 5.0
DECODE_THREADS = 1  # the detector runs at the same time on the other CPU
WIDTH = 540  # px of the sampled frames: recognition reads the lines at this size
PAD = 4  # px around a detected line for recognition
# A line whose box is where it was (the detector draws the same box around the same text) keeps its reading for up
# to REREAD_SEC. Comparing the pictures does not work: subtitles sit on a moving video.
SAME_BOX = 0.85
REREAD_SEC = 2.0


def probe(video: Path) -> tuple[int, int, float]:
    """(width, height, duration) of the video."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
        "-of", "json", str(video),
    ]  # fmt: skip
    try:
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout)
        s = out["streams"][0]
        return int(s["width"]), int(s["height"]), float(out["format"]["duration"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as e:
        raise OcrError(f"cannot read {video.name}: {e}") from e


def sample(video: Path, fps: float = FPS, width: int = WIDTH) -> Iterator[tuple[float, Any]]:
    """(clip time, RGB frame) at `fps`, `width` px wide, decoded once and streamed (a minute is 300 frames)."""
    import numpy as np

    w, h, _ = probe(video)
    height = max(2, round(h * width / w / 2) * 2)
    cmd = [
        # No deblocking and fast decoding tricks: less decode time, and text stays as readable.
        "ffmpeg", "-v", "error", "-nostdin", "-threads", str(DECODE_THREADS),
        "-skip_loop_filter", "all", "-flags2", "fast", "-i", str(video), "-an",
        "-vf", f"fps={fps},scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]  # fmt: skip
    size = width * height * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        i = 0
        while True:
            data = p.stdout.read(size) if p.stdout else b""
            if len(data) < size:
                break
            yield i / fps, np.frombuffer(data, np.uint8).reshape(height, width, 3)
            i += 1
        if p.stdout:
            p.stdout.close()
        err = p.stderr.read().decode(errors="replace") if p.stderr else ""
        if p.wait() != 0:
            raise OcrError(f"ffmpeg could not decode {video.name}: {err.strip()[-200:]}")


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return w * h / (area - w * h)


def read_frames(
    frames: Iterator[tuple[float, Any]], reader: Reader
) -> tuple[list[tuple[float, list[Line]]], dict[str, int]]:
    """Lines of every frame; a line whose box did not change keeps the text read before (for up to REREAD_SEC)."""
    import numpy as np

    out: list[tuple[float, list[Line]]] = []
    stats = {"frames": 0, "boxes": 0, "recognised": 0}
    previous: list[tuple[tuple[int, int, int, int], float, Reading]] = []
    size = (1, 1)
    for t, frame in frames:
        stats["frames"] += 1
        h, w = frame.shape[:2]
        size = (w, h)
        now, lines = [], []
        for box in reader.detect(frame):
            x0, y0 = max(0, box[0] - PAD), max(0, box[1] - PAD)
            x1, y1 = min(w, box[2] + PAD), min(h, box[3] + PAD)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            stats["boxes"] += 1
            got, read_at = None, t
            for old_box, old_t, old in previous:
                if t - old_t < REREAD_SEC - 1e-6 and _overlap(box, old_box) >= SAME_BOX:
                    got, read_at = old, old_t
                    break
            if got is None:
                got = reader.read(np.ascontiguousarray(frame[y0:y1, x0:x1]))
                stats["recognised"] += 1
            now.append((box, read_at, got))
            if got.score >= MIN_SCORE and letters(got.text):
                lines.append(Line((box[0] / w, box[1] / h, box[2] / w, box[3] / h), got.text, got.score))
        previous = now
        out.append((t, lines))
    stats["width"], stats["height"] = size
    return out, stats


def run_ocr(job_dir: str | Path, *, reader: Reader | None = None, fps: float = FPS,
            frames: Callable[[Path], Iterator[tuple[float, Any]]] | None = None) -> dict:  # fmt: skip
    """Write <job>/ocr/ocr.json from reframe/clip.mp4 and return its content."""
    t0 = time.monotonic()
    job_dir = Path(job_dir)
    clip = job_dir / "reframe" / "clip.mp4"
    if not clip.is_file():
        raise OcrError("reframe/clip.mp4 missing: reframe first")
    duration = probe(clip)[2]
    load = time.monotonic()
    reader = reader or Reader()
    load_sec = time.monotonic() - load
    seen, stats = read_frames((frames or (lambda v: sample(v, fps)))(clip), reader)
    found = blocks(seen, 1 / fps, duration, stats["height"] / max(1, stats["width"]))
    result = {
        "video": "reframe/clip.mp4",
        "duration_sec": round(duration, 3),
        "fps": fps,
        "blocks": found,
        "models": {"det": DET_MODEL, "rec": REC_MODEL, "rec_ko": KOREAN_MODEL},
        "stats": stats,
        "timings": {"load_sec": round(load_sec, 3), "total_sec": round(time.monotonic() - t0, 3)},
    }
    out = job_dir / "ocr"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "ocr.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / "ocr.json")
    return result
