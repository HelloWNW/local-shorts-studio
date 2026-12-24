"""ocr stage: reframe/clip.mp4 -> ocr/ocr.json, the text in the picture with its exact place and time.

Every frame of the clip is looked at, with cheap pixel tests (lss.ocr.change) that follow the text found so far. The
detector looks at the whole frame every DETECT_SEC, and at just the part that changed when those tests see a change
(small text shows up there that the whole frame, scaled down, does not). A line is only recognised again when its pixels
or its box changed, so a subtitle shown for two seconds costs one recognition and starts and ends at its own frame.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lss.ocr.change import QUIET, Surface, Template, edges, regions
from lss.ocr.engine import DET_MODEL, KOREAN_MODEL, MIN_SCORE, REC_MODEL, OcrError, Reader, Reading
from lss.ocr.track import Line, blocks, extends, letters, note, same_state
from lss.ocr.track import other_colour as _other_colour

MAX_FPS = 60.0  # frames looked at per second, at most
DECODE_THREADS = 1  # the detector runs at the same time on the other CPU
WIDTH = 540  # px of the sampled frames: recognition reads the lines at this size
PAD = 4  # px around a detected line for recognition
STILL_PART = 0.6  # text whose still pixels reach less than this share of its box is read again, as that part
DETECT_SEC = 0.4  # the detector sees the whole frame at least this often
GAP_SEC = 0.1  # and, when the pixel tests ask for it, parts of it at most this often
CROP_PAD = 16  # px around a changed part
WIDE_SHARE, MAX_PARTS = 0.25, 3  # changes over more of the frame, or in more places: the whole frame instead
CUT_PX = 2  # a box this close to the side of a part may be cut off: the whole frame instead
RECHECK_SEC = 0.3  # text the whole frame has not shown for this long is looked for on its own
# A line whose box is where it was (the detector draws the same box around the same text) and whose pixels did not
# change keeps its reading for up to REREAD_SEC.
SAME_BOX = 0.85
SAME_PLACE = 0.6  # a box this much the same whose reading adds nothing is the same text still
REPLACED = 0.3  # a box that shares this much with a new one is that text, grown or moved
REREAD_SEC = 2.0
TINT = 35  # mean step of R-G or B-G over a text's glyph pixels that makes it another colour (yellow -> white: ~80)
RETRIES = 2  # fresh reads of unreadable text at full looks, before it waits REREAD_SEC like any other
DEBUG_ENV = "LSS_OCR_DEBUG"  # "1": write ocr/ocr-debug.json beside ocr.json (docs/ocr.md)
SIZE_PX, SIZE_SHARE = 4, 0.04  # how much a box may differ in width or height and still hold the same text
RECALL_SEC = 1.0  # text that ended this lately and shows again, moved a little, is not read again
# A detector box this tall may hold two lines; they are read and followed one by one.
TWO_LINES, LINE_PART, GAP_ROWS = 44, 0.3, 3
LOST_SEC = 0.5  # text the detector no longer finds is dropped after this, even when its pixels still hold
MIN_STILL_FRAMES = 3  # the one minimum: a text is stored (and so blurred and translated) after this many still frames
MIN_STILL_ENV = "LSS_OCR_MIN_FRAMES"  # overrides MIN_STILL_FRAMES (a whole number, 1 or more); docs/ocr.md


def min_still_frames() -> int:
    """Consecutive frames a text must hold still in one place to be stored: MIN_STILL_FRAMES, or the environment's
    LSS_OCR_MIN_FRAMES when that is a whole number of 1 or more (anything else is ignored). Read on every call."""
    raw = os.environ.get(MIN_STILL_ENV, "").strip()
    return int(raw) if raw.isdigit() and int(raw) >= 1 else MIN_STILL_FRAMES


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


def _readable(reading: Reading) -> bool:
    return reading.score >= MIN_SCORE and bool(letters(reading.text))


def _decorated(before: Reading, now: Reading) -> bool:
    """Whether `now` is a worse read of `before`: all its words, with digits or marks stuck to them (an icon beside
    the line read as text). Added letters or whole words are a caption that grew."""
    a, b = letters(before.text), letters(now.text)
    if now.score >= before.score or a == b or a not in b or not any(c.isalpha() for c in a):
        return False
    return not extends(before.text, now.text) and not any(c.isalpha() for c in b.replace(a, "", 1))


def _same_pixels(then: Any, grey: Any, box: tuple[int, int, int, int]) -> bool:
    """Whether the text `box` shows in `grey` was all there in `then`: nothing grew."""
    return Template(grey, box, box).changed(then) <= QUIET


@dataclass
class _Shown:
    """One line of text for as long as its pixels are found."""

    box: tuple[int, int, int, int]
    template: Template
    reading: Reading
    read_t: float
    born: int
    seen_t: float  # when the detector last found it
    run: int  # the number of its template
    frames: int = 0
    settled: bool = False
    ended_t: float = 0.0
    offsets: tuple[int, int, int, int] = (0, 0, 0, 0)  # of the current frame, lss.ocr.change.Template.offsets
    retries: int = 0  # fresh reads spent on it while unreadable
    widest: int = 0  # the widest box that has been read
    backfill: Reading | None = None  # for its frames from before it could be read
    chroma: Any = None  # (R-G, B-G) of the template's box as first seen
    read_grey: Any = None  # the frame `reading` is from
    turn_over: bool = False  # another colour took its place: its template does not go on

    @property
    def readable(self) -> bool:
        return _readable(self.reading)


def _touches(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Whether `b` is the same text as `a`, grown or moved (or a piece of it)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h >= REPLACED * small


def split_lines(grey: Any, box: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """A detector box around two lines -> one box per line, at rows without any text edge between them."""
    import numpy as np

    x0, y0, x1, y1 = box
    height = y1 - y0
    if height < TWO_LINES:
        return [box]
    ink = edges(grey[y0:y1, x0:x1]).sum(1)
    empty = np.flatnonzero(ink <= max(1, 0.02 * (x1 - x0)))
    gaps = [g for g in np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1) if len(g) >= GAP_ROWS]
    for gap in sorted(gaps, key=len, reverse=True):
        top, bottom = int(gap[0]), int(gap[-1]) + 1
        if top >= LINE_PART * height and height - bottom >= LINE_PART * height:
            cut = y0 + (top + bottom) // 2
            return [*split_lines(grey, (x0, y0, x1, cut)), *split_lines(grey, (x0, cut, x1, y1))]
    return [box]


def _fraction(box: tuple[int, int, int, int], w: int, h: int) -> tuple[float, float, float, float]:
    return (box[0] / w, box[1] / h, box[2] / w, box[3] / h)


def _same_size(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Boxes of about one size: a caption that got or lost a word is wider or narrower than this allows."""
    return all(abs((a[i + 2] - a[i]) - (b[i + 2] - b[i])) <= SIZE_PX + SIZE_SHARE * (b[i + 2] - b[i]) for i in (0, 1))


def _area(box: tuple[int, int, int, int]) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


def _meet(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _within(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Whether `a` lies in `b`, a few px (of another drawing of the same box) aside."""
    slack = max(4, (b[3] - b[1]) // 4)
    return a[0] >= b[0] - slack and a[1] >= b[1] - slack and a[2] <= b[2] + slack and a[3] <= b[3] + slack


def _chroma(rgb: Any) -> Any:
    import numpy as np

    c = rgb.astype(np.int16)
    return np.stack((c[..., 0] - c[..., 1], c[..., 2] - c[..., 1]), -1)


def _glyphs_of(s: _Shown, frame: Any, offsets: tuple[int, int, int, int]) -> tuple[Any, Any] | None:
    """(colour now, colour as first seen) of the glyph pixels: the mean (R-G, B-G) over them. The templates compare
    the green channel alone, in which yellow and white are one."""
    import numpy as np

    rows, cols = np.nonzero(s.template.mask)
    if not len(rows):
        return None
    left, right, top, bottom = offsets
    y = np.clip(rows + s.template.box[1] + round((top + bottom) / 2), 0, frame.shape[0] - 1)
    x = np.clip(cols + s.template.box[0] + round((left + right) / 2), 0, frame.shape[1] - 1)
    return _chroma(frame[y, x]).mean(0), s.chroma[rows, cols].mean(0)


def _recoloured(s: _Shown, frame: Any, offsets: tuple[int, int, int, int]) -> bool:
    got = _glyphs_of(s, frame, offsets)
    return got is not None and float(abs(got[0] - got[1]).max()) > TINT


def _tint(s: _Shown) -> tuple[float, float] | None:
    import numpy as np

    rows, cols = np.nonzero(s.template.mask)
    if not len(rows):
        return None
    a, b = s.chroma[rows, cols].mean(0)
    return (round(float(a), 1), round(float(b), 1))


def _level(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Two boxes of one row and about one height."""
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.6 * max(a[3] - a[1], b[3] - b[1])


def _wider(box: tuple[int, int, int, int], than: int) -> bool:
    return box[2] - box[0] - than > SIZE_PX + SIZE_SHARE * than


def _crop(frame: Any, box: tuple[int, int, int, int]) -> Any:
    import numpy as np

    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box
    return np.ascontiguousarray(frame[max(0, y0 - PAD) : min(h, y1 + PAD), max(0, x0 - PAD) : min(w, x1 + PAD)])


def _parts(
    dirty: list[tuple[int, int, int, int]], known: list[tuple[int, int, int, int]], w: int, h: int
) -> list[tuple[int, int, int, int]]:
    """The changed boxes, each widened over the known text it meets (so that text is not cut), padded; boxes that
    meet are one."""
    out: list[tuple[int, int, int, int]] = []
    for box in dirty:
        x0, y0, x1, y1 = box
        for k in known:
            if _meet(k, box):
                x0, y0, x1, y1 = min(x0, k[0]), min(y0, k[1]), max(x1, k[2]), max(y1, k[3])
        part = (max(0, x0 - CROP_PAD), max(0, y0 - CROP_PAD), min(w, x1 + CROP_PAD), min(h, y1 + CROP_PAD))
        while met := next((o for o in out if _meet(o, part)), None):
            out.remove(met)
            part = (min(part[0], met[0]), min(part[1], met[1]), max(part[2], met[2]), max(part[3], met[3]))
        out.append(part)
    return out


def _detect(reader: Reader, frame: Any, part: tuple[int, int, int, int]) -> list[tuple[int, int, int, int]]:
    """Boxes of the text in one part of the frame, at the frame's own resolution, in frame pixels."""
    import numpy as np

    x0, y0, x1, y1 = part
    return [(a + x0, b + y0, c + x0, d + y0) for a, b, c, d in reader.detect(np.ascontiguousarray(frame[y0:y1, x0:x1]))]


def _cut(box: tuple[int, int, int, int], part: tuple[int, int, int, int], w: int, h: int) -> bool:
    return any(
        abs(box[i] - part[i]) <= CUT_PX and part[i] not in (0, (w, h, w, h)[i]) for i in range(4)
    )  # fmt: skip


def read_frames(
    frames: Iterator[tuple[float, Any]], reader: Reader, fps: float, trace: list | None = None
) -> tuple[list[tuple[float, list[Line]]], dict[str, int]]:
    """Lines of every frame. The text found by the detector is followed from frame to frame by its pixels, back to
    the frame where it appeared and on to the frame where it changes, and measured in each of them."""
    import numpy as np

    stats = {"frames": 0, "boxes": 0, "recognised": 0, "detections": 0, "crops": 0}
    times: list[float] = []
    shown_at: list[list[tuple[_Shown, Reading, tuple[int, int, int, int]]]] = []
    history: deque[tuple[int, Any]] = deque(maxlen=max(2, round(fps * 2 * DETECT_SEC)))
    alive: list[_Shown] = []
    gone: deque[_Shown] = deque(maxlen=64)  # ended lately: nothing is followed back into the time of these
    surface = Surface()
    full_t, scan_t, size = -math.inf, -math.inf, (1, 1)
    dirty: list[tuple[int, int, int, int]] = []  # changed since the last look
    runs = 0
    tight: dict[int, tuple[int, int, int, int]] = {}  # per run: the text itself where its template has it

    now = [0, 0.0]  # frame and time, for the trace

    def log(event: str, **fields: Any) -> None:
        note(trace, event, frame=now[0], t=round(now[1], 4), **fields)

    def read(crop: Any, reason: str, box: tuple[int, int, int, int], run: int | None = None) -> Reading:
        reading = reader.read(crop)
        stats["recognised"] += 1
        log("read", reason=reason, box=list(box), run=run, text=reading.text, score=reading.score,
            readable=_readable(reading))  # fmt: skip
        return reading

    def measure_as_before(s: _Shown) -> None:
        """A new template of text that was just there is placed by where the frame before shows it, so that only real
        movement makes the two differ, not another cut of the same text."""
        kept_greys = dict(history)
        for g in reversed(gone):
            last = g.born + g.frames - 1
            if (
                g.run == s.run
                or last not in kept_greys
                or not _touches(g.box, s.box)
                or not (
                    same_state(g.reading.text, s.reading.text)
                    # pixels of one size that could not be read, or were read in part: the pixels decide
                    or (
                        _same_size(s.box, g.box)
                        and (not g.readable or extends(s.reading.text, g.reading.text))
                    )
                )
            ):  # fmt: skip
                continue
            found = s.template.offsets(kept_greys[last])
            if found is None or _other_colour(_tint(g), _tint(s)):
                continue
            x0, y0, x1, y1 = tight.setdefault(g.run, g.template.tight(g.box))
            left, right, top, bottom = (a - b for a, b in zip(g.offsets, found, strict=True))
            tight[s.run] = (x0 + left, y0 + top, x1 + right, y1 + bottom)
            log("measured as before", run=s.run, source_run=g.run, offsets=list(found), ink=list(tight[s.run]))
            return

    def add(k: int, s: _Shown, offsets: tuple[int, int, int, int]) -> None:
        shown_at[k].append((s, s.reading, offsets))
        s.frames += 1

    def backwards(s: _Shown) -> None:
        floor = max((g.born + g.frames for g in gone if g.readable and _touches(g.box, s.box)), default=0)
        for k, grey in reversed(history):
            if k >= s.born:
                continue
            found = s.template.offsets(grey) if k >= floor else None
            if found is None:
                return
            s.born = k
            add(k, s, found)

    for i, (t, frame) in enumerate(frames):
        stats["frames"] += 1
        h, w = frame.shape[:2]
        size = (w, h)
        grey = np.ascontiguousarray(frame[..., 1])
        times.append(t)
        shown_at.append([])
        now[0], now[1] = i, t
        for s in list(alive):
            first = not s.settled
            if first:
                s.settled = True
                s.template.settle(grey)
                x0, y0, x1, y1 = s.template.tight(s.box)
                if (
                    s.readable
                    and min((x1 - x0) / (s.box[2] - s.box[0]), (y1 - y0) / (s.box[3] - s.box[1])) < STILL_PART
                ):
                    # something that moved was read with it (a book cover over a subtitle): read what stayed
                    s.reading = read(_crop(frame, (x0, y0, x1, y1)), "settled part", (x0, y0, x1, y1), s.run)
                    s.read_grey = grey
                if s.run not in tight:
                    measure_as_before(s)
            found = s.template.offsets(grey)
            if found is not None and _recoloured(s, frame, found):
                log("recoloured", run=s.run, box=list(s.box), text=s.reading.text, was=_tint(s),
                    now=[round(float(v), 1) for v in _glyphs_of(s, frame, found)[0]])  # fmt: skip
                found, s.turn_over = None, True
            if found is not None:
                s.offsets = found
                if found == (0, 0, 0, 0):
                    s.template.refine(grey)
                if first:
                    backwards(s)
                continue
            if first:
                backwards(s)
            alive.remove(s)
            s.ended_t = t
            gone.append(s)
            log("template lost", run=s.run, box=list(s.box), text=s.reading.text)
            if s.readable:
                dirty.append(s.box)
        cells = surface.appeared(grey)
        new = regions(surface.known(cells, [s.box for s in alive])) if cells is not None else []
        full = t - full_t >= DETECT_SEC - 1e-6
        parts: list[tuple[int, int, int, int]] = []
        boxes: list[tuple[int, int, int, int]] = []
        if not full and (dirty or new) and t - scan_t >= min(GAP_SEC, (min_still_frames() - 1) / fps) - 1e-6:
            parts = _parts([*dirty, *new], [s.box for s in alive], w, h)
            area = sum((p[2] - p[0]) * (p[3] - p[1]) for p in parts)
            full = len(parts) > MAX_PARTS or area > WIDE_SHARE * w * h
            if not full:
                for part in parts:
                    stats["crops"] += 1
                    got = _detect(reader, frame, part)
                    cut = [b for b in got if _cut(b, part, w, h)]
                    log("scan", kind="part", part=list(part), boxes=[list(b) for b in got], cut=[list(b) for b in cut])
                    full = full or bool(cut)
                    boxes.extend(got)
        if dirty or new:
            log("changed", dirty=[list(b) for b in dirty], new=[list(b) for b in new])
        if full or parts:
            scan_t = t
            if full:
                full_t = t
                stats["detections"] += 1
                boxes = reader.detect(frame)
                log("scan", kind="full", boxes=[list(b) for b in boxes])
                surface.mark()
                # text the whole frame does not show (small text), and changed parts, are looked at on their own
                missed = [
                    s.box
                    for s in alive
                    if t - s.seen_t >= RECHECK_SEC - 1e-6 and not any(_touches(s.box, b) for b in boxes)
                ]
                for part in _parts([*dirty, *missed, *new], [s.box for s in alive], w, h)[:MAX_PARTS]:
                    if (part[2] - part[0]) * (part[3] - part[1]) > WIDE_SHARE * w * h:
                        continue
                    stats["crops"] += 1
                    surface.mark([part])
                    got = _detect(reader, frame, part)
                    log("scan", kind="recheck", part=list(part), boxes=[list(b) for b in got])
                    for b in got:
                        other = next((o for o in boxes if _touches(b, o)), None)
                        if _cut(b, part, w, h):
                            log("dropped", reason="cut off by the part looked at", box=list(b))
                        elif other:
                            log("dropped", reason="duplicate box", box=list(b), winner=list(other))
                        else:
                            boxes.append(b)
                if new:
                    surface.mark(new)
                looked = [(0, 0, w, h)]
            else:
                surface.mark(parts)
                looked = parts
            dirty = []
            kept, fresh = [], []
            lines: list[tuple[tuple[int, int, int, int], Reading | None]] = []
            for found_box in boxes:
                split = split_lines(grey, found_box)
                if len(split) > 1:
                    log("split", box=list(found_box), into=[list(b) for b in split])
                lines += [(box, None) for box in split]
            # A new box beside or in a known line may be words added to it: the whole row is read once more.
            grown: list[_Shown] = []
            for box, _ in list(lines):
                if any(_overlap(box, s.box) >= SAME_PLACE for s in alive) or (box, None) not in lines:
                    continue
                for s in alive:
                    gap = max(box[0], s.box[0]) - min(box[2], s.box[2])
                    if s in grown or not (s.readable and _level(box, s.box) and gap <= s.box[3] - s.box[1]):
                        continue
                    if _within(s.box, box) or (not full and _within(box, s.box)):
                        continue  # wider than the line: read as it is; a piece seen by a look at a part: nothing new
                    row = (min(box[0], s.box[0]), min(box[1], s.box[1]), max(box[2], s.box[2]), max(box[3], s.box[3]))
                    reading = read(_crop(frame, row), "whole row", row, s.run)
                    worse = reading.score < s.reading.score and _same_pixels(s.read_grey, grey, row)
                    if _readable(reading) and extends(s.reading.text, reading.text) and not worse:
                        grown.append(s)
                        for other in [b for b in lines if _within(b[0], row)]:
                            lines.remove(other)
                            log("merged", reason="words added to a line", box=list(other[0]), winner=list(row))
                        lines.append((row, reading))
                        break
            for box, reading in lines:
                crop = (max(0, box[0] - PAD), max(0, box[1] - PAD), min(w, box[2] + PAD), min(h, box[3] + PAD))
                if crop[2] - crop[0] < 4 or crop[3] - crop[1] < 4:
                    log("dropped", reason="box too small", box=list(box))
                    continue
                stats["boxes"] += 1
                open_ = [s for s in alive if s not in kept and s not in grown]
                old = None
                if reading is None:
                    old = next((s for s in open_ if _overlap(box, s.box) >= SAME_BOX), None)
                    if not old and not full and (known := next((s for s in alive if _within(box, s.box)), None)):
                        # a look at a part shows (a piece of) text whose pixels hold: nothing to read
                        known.seen_t = t
                        if known not in kept:
                            kept.append(known)
                        age = round(t - known.read_t, 3)
                        log("reuse", reason="piece of a known line", box=list(box), run=known.run, age=age,
                            text=known.reading.text, score=known.reading.score)  # fmt: skip
                        continue
                    if not old:
                        old = next(
                            (s for s in open_ if _overlap(box, s.box) >= SAME_PLACE and _same_size(box, s.box)), None
                        )
                retry = bool(old) and full and not old.readable and old.retries < RETRIES
                if old and t - old.read_t < REREAD_SEC - 1e-6 and not retry and not _wider(box, old.widest):
                    old.seen_t = t  # its pixels hold: the detector only drew its box a little differently
                    kept.append(old)
                    log("reuse", reason="same box", box=list(box), run=old.run, age=round(t - old.read_t, 3),
                        text=old.reading.text, score=old.reading.score, readable=old.readable)  # fmt: skip
                    continue
                if not old and reading is None:
                    before = next(
                        (
                            g
                            for g in reversed(gone)
                            if t - g.ended_t <= RECALL_SEC
                            and not g.turn_over
                            and t - g.read_t < REREAD_SEC
                            and (g.readable or not full)
                            and _touches(g.box, box)
                            and _same_size(box, g.box)
                            and (at := g.template.offsets(grey)) is not None
                            and not _recoloured(g, frame, at)
                        ),
                        None,
                    )
                    if before:  # the same text again: its template goes on, so that how it moved is measured
                        back = _Shown(box, before.template, before.reading, before.read_t, i, t, before.run)
                        back.chroma, back.read_grey = before.chroma, before.read_grey
                        back.offsets = before.template.offsets(grey)
                        back.box, back.widest = before.box, before.widest
                        fresh.append(back)
                        log("reuse", reason="recalled", box=list(box), run=back.run, age=round(t - back.read_t, 3),
                            text=back.reading.text, score=back.reading.score)  # fmt: skip
                        continue
                if reading is None:
                    reading = read(_crop(frame, box), "reread" if old else "new", box, old.run if old else None)
                old = old or next((s for s in open_ if _overlap(box, s.box) >= SAME_PLACE), None)
                if old and not old.readable:
                    old.retries += 1
                    if _readable(reading) and _same_size(box, old.box):
                        # the pixels held all along: what they read now is what they showed before
                        old.reading = old.backfill = reading
                        old.read_grey = grey
                        old.read_t, old.seen_t = t, t
                        kept.append(old)
                        log("merged", reason="unreadable text read", box=list(box), run=old.run, text=reading.text)
                        continue
                if old and (
                    letters(reading.text) in letters(old.reading.text)
                    or (old.readable and _decorated(old.reading, reading))
                    # a worse read with added letters too: text that grew has changed pixels
                    or (old.readable and reading.score < old.reading.score and _same_pixels(old.read_grey, grey, box))
                    or (_same_size(box, old.box) and same_state(old.reading.text, reading.text))
                ):
                    # the same pixels hold and nothing new is read: the box wobbled, or a part of the text was found
                    if reading.score > old.reading.score and len(reading.text) >= len(old.reading.text):
                        old.reading, old.read_grey = reading, grey
                    # nothing read is no reason to trust the old reading for longer; text that stays unreadable after
                    # its retries is left for REREAD_SEC again
                    if _readable(reading) or (not old.readable and old.retries > RETRIES):
                        old.read_t = t
                    old.widest = max(old.widest, box[2] - box[0])
                    old.seen_t = t
                    kept.append(old)
                    log("merged", reason="nothing new read", box=list(box), run=old.run, text=reading.text,
                        score=reading.score, winner=old.reading.text)  # fmt: skip
                    continue
                again = next(
                    (
                        (g, found)
                        for g in [*(s for s in alive if s not in kept and s not in grown), *reversed(gone)]
                        if t - max(g.ended_t, g.seen_t) <= RECALL_SEC
                        and not g.turn_over
                        and _touches(g.box, box)
                        and (
                            same_state(g.reading.text, reading.text)
                            or (extends(reading.text, g.reading.text) and _same_size(box, g.box))
                        )
                        and (found := g.template.offsets(grey)) is not None
                        and not _recoloured(g, frame, found)
                    ),
                    None,
                )
                if again:  # its old template still shows it: that one goes on, so that only movement is measured
                    g, found = again
                    whole = extends(reading.text, g.reading.text)
                    best = g.reading if whole else max(g.reading, reading, key=lambda r: r.score)
                    back = _Shown(g.box, g.template, best, t, i, t, g.run, widest=g.widest, chroma=g.chroma)
                    back.read_grey = g.read_grey if best is g.reading else grey
                    back.offsets = found  # not yet settled: it is followed back like a new one
                    fresh.append(back)
                    log("merged", reason="old template still shows it", box=list(box), run=g.run, text=reading.text,
                        score=reading.score, winner=best.text)  # fmt: skip
                    continue
                runs += 1
                others = [
                    b
                    for b in [*boxes, *(s.box for s in alive)]
                    if _area(b) < 0.7 * _area(box)
                    and _meet(b, box)
                    and not (_level(b, box) and _within(b, box))  # its own words, not a line lying across it
                ]
                made = _Shown(box, Template(grey, crop, box, others), reading, t, i, t, runs, widest=box[2] - box[0])
                made.chroma = _chroma(frame[crop[1] : crop[3], crop[0] : crop[2]])
                made.read_grey = grey
                fresh.append(made)
                log("new template", box=list(box), run=runs, text=reading.text, colour=_tint(made))
            for s in alive:
                if s in kept:
                    continue
                winner = next((n for n in fresh if _touches(s.box, n.box)), None)
                replaced = winner is not None
                if not replaced and not any(_meet(s.box, part) for part in looked):
                    kept.append(s)
                elif replaced or t - s.seen_t > LOST_SEC or any(_touches(s.box, n.box) for n in kept):
                    s.ended_t = t
                    gone.append(s)
                    log("dropped", reason="superseded" if replaced else "no longer detected", run=s.run,
                        box=list(s.box), text=s.reading.text, winner=winner.run if winner else None)  # fmt: skip
                else:
                    kept.append(s)
            alive = kept + fresh
        for s in alive:
            add(i, s, s.offsets)
        history.append((i, grey))

    w, h = size

    def line(s: _Shown, reading: Reading, offsets: tuple[int, int, int, int]) -> Line:
        if s.run not in tight:
            tight[s.run] = s.template.tight(s.box)
        x0, y0, x1, y1 = tight[s.run]
        left, right, top, bottom = offsets
        dx, dy = (left + right) / 2, (top + bottom) / 2
        moved = (s.box[0] + dx, s.box[1] + dy, s.box[2] + dx, s.box[3] + dy)
        ink = (x0 + left, y0 + top, x1 + right, y1 + bottom)
        return Line(_fraction(moved, w, h), reading.text, reading.score, _fraction(ink, w, h), s.run, _tint(s))

    out = []
    unread: dict[tuple[int, str, float], list[int]] = {}
    for k, (t, found) in enumerate(zip(times, shown_at, strict=True)):
        lines = []
        for s, r, o in found:
            if not _readable(r) and s.backfill:
                r = s.backfill
            if _readable(r):
                lines.append(line(s, r, o))
            else:
                unread.setdefault((s.run, r.text, r.score), []).append(k)
        out.append((t, lines))
    for (run, text, score), ks in unread.items():
        note(trace, "dropped", reason="unreadable", run=run, text=text, score=score, frames=[ks[0], ks[-1]],
             t=round(times[ks[0]], 4), count=len(ks))  # fmt: skip
    stats["width"], stats["height"] = size
    return out, stats


def _write(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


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
    trace: list | None = [] if os.environ.get(DEBUG_ENV, "").strip() == "1" else None
    seen, stats = read_frames((frames or (lambda v: sample(v, fps)))(clip), reader, fps, trace)
    aspect = stats["height"] / max(1, stats["width"])
    found = blocks(seen, 1 / fps, duration, aspect, min_still_frames(), trace)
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
    _write(out / "ocr.json", result)
    if trace is not None:
        _write(out / "ocr-debug.json", {"fps": fps, "min_still_frames": min_still_frames(), "decisions": trace})
    return result
