"""Text lines found in sampled frames -> timed text blocks (ocr/ocr.json `blocks`). Pure: no models, no video.

A block is one piece of text at one place for one stretch of time: a subtitle line pair, a title, a sign. Lines that
sit right under each other in a frame are one block; a block in the next frame at the same place with the same (or a
longer, or a shorter) text continues it. Captions that appear word by word are one block with the longest text.
"""

from __future__ import annotations

import statistics
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from lss.asr.core import detect_script

Box = tuple[float, float, float, float]  # left, top, right, bottom as fractions (0-1) of the frame

LINE_GAP = 0.7  # of a line's height: lines closer than this under each other are one block
# Boxes side by side that share this much of their height, with a gap (or overlap) of at most this many line
# heights between them, are pieces of one line.
PIECE_LEVEL, PIECE_GAP, PIECE_OVERLAP = 0.6, 1.5, 0.8
ASPECT = 16 / 9  # height / width of a 9:16 frame: box fractions -> the same units across and down
INSIDE = 0.6  # share of a line's box inside a larger one that makes it a piece of that line
LINE_HEIGHTS = 1.8  # a line more than this many times as tall as its neighbour is another block
MAX_GAP_SEC = 0.5  # a block missing from frames for longer than this has ended
SAME_TEXT = 0.6  # similarity of two readings of the same text (OCR misreads a letter or a space now and then)
PIECES, MIN_PIECES = 0.8, 4  # share of the shorter reading found in the other one, in pieces; its least length
MIN_FRAMES = 2  # a text seen in fewer sampled frames is noise or a flash
# Editor overlay text (subtitles, titles) stays where it is; scene text moves with the camera, or is small or far off
# the middle (signs, labels, a watermark in a corner).
MAX_DRIFT = 0.03  # of the frame height: how far the centre of overlay text moves
MIN_HEIGHT = 0.018  # of the frame height: one line of overlay text is at least this tall
MAX_OFF_CENTRE = 0.3  # of the frame width: the centre of overlay text is at most this far from the middle
EDGE = 0.02  # of the frame: text that touches the edge is cut off by the frame, so it is part of the picture
MIN_LETTERS = 2  # a single letter is a sign or a logo
TITLE_SHARE, TITLE_SEC = 0.6, 3.0  # overlay text shown for this much of the clip (and this long) is a title
SCRIPT_LANG = {"Hang": "ko", "Jpan": "ja", "Hani": "zh", "Hira": "ja", "Kana": "ja", "Thai": "th", "Cyrl": "ru"}


@dataclass(frozen=True)
class Line:
    """One recognised text line in one frame."""

    box: Box
    text: str
    score: float

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class _Track:
    seen: list[tuple[float, Box, str, float, int]] = field(default_factory=list)  # t, box, text, score, lines

    @property
    def last(self) -> tuple[float, Box, str, float, int]:
        return self.seen[-1]


def letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _cjk(c: str) -> bool:
    return ord(c) >= 0x2E80


def join_lines(texts: Sequence[str]) -> str:
    """Lines of one block as one text: a space between words, none between CJK characters."""
    out = ""
    for t in (t.strip() for t in texts):
        if not t:
            continue
        out += ("" if not out or (_cjk(out[-1]) and _cjk(t[0])) else " ") + t
    return out


def join_pieces(lines: Sequence[Line], aspect: float = ASPECT) -> list[Line]:
    """Pieces of one line that the detector found as boxes side by side -> one line, left to right."""
    out: list[Line] = []
    for line in sorted(lines, key=lambda x: x.box[0]):
        for k, prev in enumerate(out):
            h = min(line.height, prev.height)
            level = min(line.box[3], prev.box[3]) - max(line.box[1], prev.box[1]) >= PIECE_LEVEL * h
            gap = (line.box[0] - prev.box[2]) / aspect  # in units of the frame height
            if level and -PIECE_OVERLAP * h <= gap <= PIECE_GAP * h:
                box = (prev.box[0], min(prev.box[1], line.box[1]), line.box[2], max(prev.box[3], line.box[3]))
                out[k] = Line(box, join_lines([prev.text, line.text]), (prev.score + line.score) / 2)
                break
        else:
            out.append(line)
    return out


def group_lines(lines: Sequence[Line], aspect: float = ASPECT) -> list[tuple[Box, str, float, int]]:
    """Lines of one frame -> blocks (box, text, mean score, number of lines), top to bottom."""
    groups: list[list[Line]] = []
    lines = [x for x in lines if not any(y is not x and _inside(x.box, y.box) for y in lines)]
    lines = join_pieces(lines, aspect)
    for line in sorted(lines, key=lambda x: (x.box[1], x.box[0])):
        g = groups[-1] if groups else None
        if g:
            prev = g[-1]
            gap = line.box[1] - prev.box[3]
            near = gap <= LINE_GAP * min(line.height, prev.height)
            similar = max(line.height, prev.height) <= LINE_HEIGHTS * min(line.height, prev.height)
            overlap = min(line.box[2], prev.box[2]) - max(line.box[0], prev.box[0]) > 0
            if near and similar and overlap:
                g.append(line)
                continue
        groups.append([line])
    out = []
    for g in groups:
        box = (min(x.box[0] for x in g), min(x.box[1] for x in g), max(x.box[2] for x in g), max(x.box[3] for x in g))
        out.append((box, join_lines([x.text for x in g]), sum(x.score for x in g) / len(g), len(g)))
    return out


def _inside(a: Box, b: Box) -> bool:
    """Most of `a` lies in the larger box `b` (the detector found a piece of a line twice)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area_a, area_b = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return w > 0 and h > 0 and area_a < area_b and w * h >= INSIDE * area_a


def _iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def same_place(a: Box, b: Box) -> bool:
    """Two boxes of one block: overlapping, or (a caption that grows word by word) on the same line."""
    if _iou(a, b) >= 0.3:
        return True
    ha, hb = a[3] - a[1], b[3] - b[1]
    level = abs((a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) <= 0.5 * min(ha, hb)
    return level and min(a[2], b[2]) - max(a[0], b[0]) > 0


def same_text(a: str, b: str) -> bool:
    """Two readings of one text: nearly equal, or one is a part of the other (shown word by word, or cut off)."""
    x, y = letters(a), letters(b)
    if not x or not y:
        return False
    if x in y or y in x:
        return True
    match = SequenceMatcher(None, x, y, autojunk=False)
    if match.ratio() >= SAME_TEXT:
        return True
    # A block wiped on or off line by line: each line is cut, so the shorter reading is a set of pieces of the other.
    shorter = min(len(x), len(y))
    return shorter >= MIN_PIECES and sum(m.size for m in match.get_matching_blocks()) >= PIECES * shorter


def track(frames: Sequence[tuple[float, Sequence[Line]]], aspect: float = ASPECT) -> list[_Track]:
    """Blocks of every frame (time, lines), in time order, linked into tracks."""
    done: list[_Track] = []
    active: list[_Track] = []
    for t, lines in frames:
        still = []
        for tr in active:
            (still if t - tr.last[0] <= MAX_GAP_SEC + 1e-6 else done).append(tr)
        active = still
        taken: set[int] = set()
        for box, text, score, n in group_lines(lines, aspect):
            best = None
            for k, tr in enumerate(active):
                if k in taken or tr.last[0] >= t:
                    continue
                _, last_box, last_text, _, _ = tr.last
                if same_place(box, last_box) and same_text(text, last_text):
                    overlap = _iou(box, last_box)
                    if best is None or overlap > best[0]:
                        best = (overlap, k)
            if best is None:
                active.append(_Track([(t, box, text, score, n)]))
                taken.add(len(active) - 1)
            else:
                active[best[1]].seen.append((t, box, text, score, n))
                taken.add(best[1])
    return sorted(done + active, key=lambda tr: (tr.seen[0][0], tr.seen[0][1][1]))


def best_text(texts: Sequence[str]) -> str:
    """The reading to keep: the longest one seen at least twice (a caption shown word by word ends with its whole
    text), else the longest; of the spellings of that reading, the most common one with the most spaces."""
    by_key: dict[str, list[str]] = {}
    for x in texts:
        by_key.setdefault(letters(x), []).append(x)
    repeated = [k for k, v in by_key.items() if len(v) >= 2 and k]
    key = max(repeated or [k for k in by_key if k] or [""], key=len)
    spellings = by_key.get(key) or [""]
    return max(set(spellings), key=lambda s: (spellings.count(s), s.count(" "), s))


def lang_of(text: str) -> tuple[str | None, str | None]:
    """(script, language guess) of a text. Latin text has no guess: which language it is needs more context."""
    script = detect_script(text)
    return script, SCRIPT_LANG.get(script or "")


def kind_of(text: str, boxes: Sequence[Box], lines: int, start: float, end: float, duration: float) -> str:
    """subtitle | title | scene: overlay text an editor put on the video, or text that is part of the picture."""
    if len(letters(text)) < MIN_LETTERS:
        return "scene"
    box = [statistics.median(b[i] for b in boxes) for i in range(4)]
    if box[0] < EDGE or box[1] < EDGE or box[2] > 1 - EDGE or box[3] > 1 - EDGE:
        return "scene"
    centres = [(b[1] + b[3]) / 2 for b in boxes]
    height = statistics.median((b[3] - b[1]) / max(1, lines) for b in boxes)
    middle = statistics.median((b[0] + b[2]) / 2 for b in boxes)
    if max(centres) - min(centres) > MAX_DRIFT * max(1, lines) or height < MIN_HEIGHT:
        return "scene"
    if abs(middle - 0.5) > MAX_OFF_CENTRE:
        return "scene"
    shown = end - start
    return "title" if duration > 0 and shown >= TITLE_SEC and shown >= TITLE_SHARE * duration else "subtitle"


def states(seen: Sequence[tuple[float, Box, str, float, int]], start: float, text: str) -> list[dict]:
    """The versions of a block that grows line by line (a list written item by item, a caption that adds a line):
    [{t, text}], each from the first frame that shows all of its lines (the first from `start`). A version is a new
    highest number of lines seen in at least MIN_FRAMES frames; the last one has the block's text. Empty when the
    block never grows: a caption shown word by word on one line is one text."""
    found: list[dict] = []
    for t, _, reading, _, n in seen:
        if found and n < found[-1]["n"]:
            continue  # the detector lost a line for a frame
        if found and n == found[-1]["n"]:
            found[-1]["texts"].append(reading)
        else:
            found.append({"t": t, "n": n, "texts": [reading]})
    found = [s for s in found if len(s["texts"]) >= MIN_FRAMES]
    out: list[dict] = []
    for i, s in enumerate(found):
        version = text if i == len(found) - 1 else best_text(s["texts"])
        if not letters(version):
            continue
        if out and letters(version) == letters(out[-1]["text"]):
            continue
        out.append({"t": round(start if not out else s["t"], 3), "text": version})
    return out if len(out) >= 2 else []


def blocks(
    frames: Sequence[tuple[float, Sequence[Line]]], step: float, duration: float, aspect: float = ASPECT
) -> list[dict]:
    """ocr.json `blocks`: every text seen in at least MIN_FRAMES frames, with the time it is on screen (half a step
    before the first frame that shows it to half a step after the last) and its box in every frame. A block that
    grows line by line also has its `states` (see `states`): what it says from when."""
    out = []
    for tr in track(frames, aspect):
        if len(tr.seen) < MIN_FRAMES:
            continue
        times = [s[0] for s in tr.seen]
        boxes = [s[1] for s in tr.seen]
        start = max(0.0, times[0] - step / 2)
        end = min(duration, times[-1] + step / 2) if duration else times[-1] + step / 2
        text = best_text([s[2] for s in tr.seen])
        if not letters(text):
            continue
        lines = max(s[4] for s in tr.seen)
        grown = states(tr.seen, round(start, 3), text)
        script, lang = lang_of(text)
        median = [round(statistics.median(b[i] for b in boxes), 4) for i in range(4)]
        out.append(
            {
                "id": len(out),
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text,
                "script": script,
                "lang": lang,
                "confidence": round(sum(s[3] for s in tr.seen) / len(tr.seen), 3),
                "kind": kind_of(text, boxes, lines, start, end, duration),
                "lines": lines,
                "line_height": round(statistics.median((s[1][3] - s[1][1]) / s[4] for s in tr.seen), 4),
                "box": median,
                "frames": [
                    {"t": round(t, 3), "box": [round(x, 4) for x in b]} for t, b in zip(times, boxes, strict=True)
                ],
                **({"states": grown} if grown else {}),
            }
        )
    return out
