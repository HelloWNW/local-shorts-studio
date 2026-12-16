"""ocr stage: reframe/clip.mp4 -> ocr/ocr.json, the text in the picture with its exact place and time.

Every frame of the clip is looked at, with cheap pixel tests (lss.ocr.change) that follow the text found so far. The
detector runs every DETECT_SEC and when those tests see a change, and a line is only recognised again when its pixels or
its box changed, so a subtitle shown for two seconds costs one recognition and starts and ends at its own frame.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lss.ocr.change import Surface, Template
from lss.ocr.engine import DET_MODEL, KOREAN_MODEL, MIN_SCORE, REC_MODEL, OcrError, Reader, Reading
from lss.ocr.track import Line, blocks, letters

MAX_FPS = 60.0  # frames looked at per second, at most
DECODE_THREADS = 1  # the detector runs at the same time on the other CPU
WIDTH = 540  # px of the sampled frames: recognition reads the lines at this size
PAD = 4  # px around a detected line for recognition
DETECT_SEC = 0.4  # the detector runs at least this often
GAP_SEC = 0.1  # and, when the pixel tests ask for it, at most this often
# A line whose box is where it was (the detector draws the same box around the same text) and whose pixels did not
# change keeps its reading for up to REREAD_SEC.
SAME_BOX = 0.85
SAME_PLACE = 0.6  # a box this much the same whose reading adds nothing is the same text still
REPLACED = 0.3  # a box that shares this much with a new one is that text, grown or moved
REREAD_SEC = 2.0
SIZE_PX, SIZE_SHARE = 4, 0.04  # how much a box may differ in width or height and still hold the same text
RECALL_SEC = 1.0  # text that ended this lately and shows again, moved a little, is not read again
LOST_SEC = 0.5  # text the detector no longer finds is dropped after this, even when its pixels still hold
STABLE_SEC = 0.15  # overlay text holds the same pixels in the same place for at least this long (change.Template)


def probe(video: Path) -> tuple[int, int, float, float]:
    """(width, height, duration, frames per second) of the video."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration", "-of", "json", str(video),
    ]  # fmt: skip
    try:
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout)
        s = out["streams"][0]
        num, _, den = str(s["r_frame_rate"]).partition("/")
        fps = float(num) / float(den or 1)
        return int(s["width"]), int(s["height"]), float(out["format"]["duration"]), fps
    except (OSError, subprocess.SubprocessError, ValueError, ZeroDivisionError, KeyError, IndexError) as e:
        raise OcrError(f"cannot read {video.name}: {e}") from e


def sample(video: Path, fps: float, width: int = WIDTH) -> Iterator[tuple[float, Any]]:
    """(clip time, RGB frame) at `fps`, `width` px wide, decoded once and streamed."""
    import numpy as np

    w, h, _, _ = probe(video)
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


@dataclass
class _Shown:
    """One reading of a box for as long as its pixels hold."""

    box: tuple[int, int, int, int]
    template: Template
    reading: Reading
    read_t: float
    born: int
    seen_t: float  # when the detector last found it
    frames: int = 0
    settled: bool = False
    ended_t: float = 0.0

    @property
    def readable(self) -> bool:
        return self.reading.score >= MIN_SCORE and bool(letters(self.reading.text))


def _touches(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Whether `b` is the same text as `a`, grown or moved (or a piece of it)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h >= REPLACED * small


def _fraction(box: tuple[int, int, int, int], w: int, h: int) -> tuple[float, float, float, float]:
    return (box[0] / w, box[1] / h, box[2] / w, box[3] / h)


def _same_size(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Boxes of about one size: a caption that got or lost a word is wider or narrower than this allows."""
    return all(abs((a[i + 2] - a[i]) - (b[i + 2] - b[i])) <= SIZE_PX + SIZE_SHARE * (b[i + 2] - b[i]) for i in (0, 1))


def read_frames(
    frames: Iterator[tuple[float, Any]], reader: Reader, fps: float
) -> tuple[list[tuple[float, list[Line]]], dict[str, int]]:
    """Lines of every frame. The text found by the detector is followed from frame to frame by its pixels, back to
    the frame where it appeared and on to the frame where it changes."""
    import numpy as np

    stats = {"frames": 0, "boxes": 0, "recognised": 0, "detections": 0}
    times: list[float] = []
    shown_at: list[list[_Shown]] = []
    history: deque[tuple[int, Any]] = deque(maxlen=max(2, round(fps * 2 * DETECT_SEC)))
    alive: list[_Shown] = []
    gone: deque[_Shown] = deque(maxlen=64)  # ended lately: nothing is followed back into the time of these
    surface = Surface()
    detect_t, pending, size = -math.inf, False, (1, 1)

    def add(k: int, s: _Shown) -> None:
        shown_at[k].append(s)
        s.frames += 1

    def backwards(s: _Shown) -> None:
        floor = max((g.born + g.frames for g in gone if _touches(g.box, s.box)), default=0)
        for k, grey in reversed(history):
            if k >= s.born:
                continue
            if k < floor or not s.template.holds(grey):
                return
            s.born = k
            add(k, s)

    for i, (t, frame) in enumerate(frames):
        stats["frames"] += 1
        h, w = frame.shape[:2]
        size = (w, h)
        grey = np.ascontiguousarray(frame[..., 1])
        times.append(t)
        shown_at.append([])
        for s in list(alive):
            first = not s.settled
            if first:
                s.settled = True
                s.template.settle(grey)
            if s.template.holds(grey):
                if first:
                    backwards(s)
                continue
            if first:
                backwards(s)
            alive.remove(s)
            s.ended_t = t
            gone.append(s)
            pending = pending or s.readable
        pending = surface.appeared(grey) or pending
        if t - detect_t >= DETECT_SEC - 1e-6 or (pending and t - detect_t >= GAP_SEC - 1e-6):
            stats["detections"] += 1
            detect_t, pending = t, False
            surface.mark()
            kept, found = [], []
            for box in reader.detect(frame):
                crop = (max(0, box[0] - PAD), max(0, box[1] - PAD), min(w, box[2] + PAD), min(h, box[3] + PAD))
                if crop[2] - crop[0] < 4 or crop[3] - crop[1] < 4:
                    continue
                stats["boxes"] += 1
                old = next((s for s in alive if s not in kept and _overlap(box, s.box) >= SAME_BOX), None)
                if old and t - old.read_t < REREAD_SEC - 1e-6:
                    old.seen_t = t
                    kept.append(old)
                    continue
                if not old:
                    same = next(
                        (
                            s
                            for s in alive
                            if s not in kept and _overlap(box, s.box) >= SAME_PLACE and _same_size(box, s.box)
                        ),
                        None,
                    )
                    if same and t - same.read_t < REREAD_SEC - 1e-6:
                        same.seen_t = t  # its pixels hold: the detector only drew its box a little differently
                        kept.append(same)
                        continue
                    template = Template(grey, crop)
                    before = next(
                        (
                            g
                            for g in reversed(gone)
                            if t - g.ended_t <= RECALL_SEC
                            and t - g.read_t < REREAD_SEC
                            and _touches(g.box, box)
                            and _same_size(crop, g.template.box)
                            and g.template.moved(grey, template)
                        ),
                        None,
                    )
                    if before:
                        found.append(_Shown(box, template, before.reading, before.read_t, i, t))
                        continue
                reading = reader.read(np.ascontiguousarray(frame[crop[1] : crop[3], crop[0] : crop[2]]))
                stats["recognised"] += 1
                old = old or next((s for s in alive if s not in kept and _overlap(box, s.box) >= SAME_PLACE), None)
                if old and letters(reading.text) in letters(old.reading.text):
                    # the same pixels hold and nothing new is read: the box wobbled, or a part of the text was found
                    if letters(reading.text) == letters(old.reading.text):
                        old.reading = max(old.reading, reading, key=lambda r: r.score)
                    old.read_t, old.seen_t = t, t
                    kept.append(old)
                    continue
                found.append(_Shown(box, Template(grey, crop), reading, t, i, t))
            for s in alive:
                if s in kept:
                    continue
                if t - s.seen_t > LOST_SEC or any(_touches(s.box, n.box) for n in [*found, *kept]):
                    s.ended_t = t
                    gone.append(s)
                else:
                    kept.append(s)
            alive = kept + found
        for s in alive:
            add(i, s)
        history.append((i, grey))

    stable = math.ceil(STABLE_SEC * fps - 1e-6)
    w, h = size
    out = [
        (
            t,
            [
                Line(_fraction(s.box, w, h), s.reading.text, s.reading.score, s.frames >= stable,
                     _fraction(s.template.tight(s.box), w, h))
                for s in found
                if s.readable
            ],
        )
        for t, found in zip(times, shown_at, strict=True)
    ]  # fmt: skip
    stats["width"], stats["height"] = size
    return out, stats


def run_ocr(job_dir: str | Path, *, reader: Reader | None = None, fps: float | None = None,
            frames: Callable[[Path], Iterator[tuple[float, Any]]] | None = None) -> dict:  # fmt: skip
    """Write <job>/ocr/ocr.json from reframe/clip.mp4 and return its content. `fps`: the frames looked at per
    second, by default those of the clip."""
    t0 = time.monotonic()
    job_dir = Path(job_dir)
    clip = job_dir / "reframe" / "clip.mp4"
    if not clip.is_file():
        raise OcrError("reframe/clip.mp4 missing: reframe first")
    _, _, duration, source_fps = probe(clip)
    fps = fps or min(source_fps, MAX_FPS)
    load = time.monotonic()
    reader = reader or Reader()
    load_sec = time.monotonic() - load
    seen, stats = read_frames((frames or (lambda v: sample(v, fps)))(clip), reader, fps)
    aspect = stats["height"] / max(1, stats["width"])
    found = blocks(seen, 1 / fps, duration, aspect, math.ceil(STABLE_SEC * fps - 1e-6))
    result = {
        "video": "reframe/clip.mp4",
        "duration_sec": round(duration, 3),
        "fps": round(fps, 3),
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
