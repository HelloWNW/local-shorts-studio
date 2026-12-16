"""Text lines found in sampled frames -> timed text blocks (ocr/ocr.json `blocks`). Pure: no models, no video.

A block is one piece of text at one place for one stretch of time: a subtitle line pair, a title, a sign. Lines that
sit right under each other in a frame are one block; a block in the next frame at the same place with the same (or a
longer, or a shorter) text continues it. Captions that appear word by word are one block with the longest text.
"""

from __future__ import annotations

import statistics
import unicodedata
from collections.abc import Callable, Sequence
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
PIECES, MIN_PIECES = 0.8, 8  # share of the shorter reading found in the other one, in pieces; its least length
PIECE_LETTERS = 3  # a shorter run of letters is found in any long text
MIN_FRAMES = 2  # a text seen in fewer sampled frames is noise or a flash
FRAME_SEC = 0.2  # ocr.json lists a box that stays where it is this often
REPEAT_SEC = 0.4  # a longer reading has to be on screen this long to beat a shorter one
# Editor overlay text (subtitles, titles) stays where it is; scene text moves with the camera, or is small or far off
# the middle (signs, labels, a watermark in a corner).
MAX_DRIFT = 0.03  # of the frame height: how far the centre of overlay text moves
# Text on a thing that is held or filmed moves both across and down; a caption that grows moves one way only.
MOVE_X, MOVE_Y = 0.004, 0.004  # of the frame: spread of the box centre between its 10th and 90th percentile
BREAK_SEC = 0.15  # text on new pixels after a longer gap is shown again, not still
MOVE = 0.004  # of the frame: a box that shifted this far, with the picture around it, is on something that moves
SHIFT_SLACK, SHIFT_SHARE = 0.006, 0.5  # how closely the picture's shift has to be the box's shift
ALIKE, ALIKE_LETTERS = 0.6, 5  # similarity to a text seen moving, and the shortest text compared
OFF_LINE = 0.6  # of a caption's line height: a centre this far from the captions' line is off it
ALMOST, ALMOST_LETTERS = 0.85, 10  # two readings of one long text whose pixels broke off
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
    still: bool = True  # its pixels held in place long enough (lss.ocr.stage.STABLE_SEC)
    ink: Box | None = None  # the text itself inside the detector's `box`, which has a margin around it

    run: int = -1  # the same number for as long as the same pixels hold (lss.ocr.stage); -1: not followed
    at: float = -1.0  # the frame `box` was measured in

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass
class _Track:
    seen: list[tuple[float, Box, str, float, int]] = field(default_factory=list)  # t, box, text, score, lines
    still: bool = False  # one of its lines held still
    tight: list[Box] = field(default_factory=list)  # per item of `seen`: the box of the text itself

    runs: set[int] = field(default_factory=set)  # of the lines of the last item of `seen`
    measured: dict[float, Box] = field(default_factory=dict)  # Line.at -> the box measured there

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


def _union(boxes: Sequence[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _centre_in(a: Box, b: Box) -> bool:
    return b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[1] <= (a[1] + a[3]) / 2 <= b[3]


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
    short, long = sorted((x, y), key=len)
    # A short part has to be where a caption grows or is cut off, at an end: "no" is inside many a sentence.
    if long.startswith(short) or long.endswith(short) or (len(short) >= MIN_PIECES and short in long):
        return True
    match = SequenceMatcher(None, x, y, autojunk=False)
    if match.ratio() >= SAME_TEXT:
        return True
    # A block wiped on or off line by line: each line is cut, so the shorter reading is a set of pieces of the other.
    shorter = min(len(x), len(y))
    found = sum(m.size for m in match.get_matching_blocks() if m.size >= PIECE_LETTERS)
    return shorter >= MIN_PIECES and found >= PIECES * shorter


def _lost_first_words(before: str, now: str) -> bool:
    """Whether a line is the end of the line before it without its first words: the next caption, since a caption
    grows at its end."""
    old, new = ([letters(w) for w in t.split() if letters(w)] for t in (before, now))
    return 0 < len(new) < len(old) and old[-len(new) :] == new


def reads_on(before: str, now: str) -> bool:
    """Whether `now`, on pixels that changed, is still the caption `before`: the same letters, or words added at its
    end. Anything else replaced it ("run" -> "running")."""
    x, y = letters(before), letters(now)
    if x == y:
        return True
    old, new = ([letters(w) for w in t.split() if letters(w)] for t in (before, now))
    if len(new) > len(old) and new[: len(old)] == old:
        return True
    if any(_cjk(c) for c in x) and y.startswith(x):
        return True
    return min(len(x), len(y)) >= ALMOST_LETTERS and SequenceMatcher(None, x, y, autojunk=False).ratio() >= ALMOST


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
        steady = [x.box for x in lines if x.still]
        for box, text, score, n in group_lines(lines, aspect):
            inside = [x for x in lines if _centre_in(x.box, box)]
            runs = {x.run for x in inside if x.run >= 0}
            best = None
            for k, tr in enumerate(active):
                if k in taken or tr.last[0] >= t:
                    continue
                _, last_box, last_text, _, last_n = tr.last
                if n == last_n == 1 and _lost_first_words(last_text, text):
                    continue
                # other pixels: the same text only right away (a re-render), with the same words or more
                broke = runs and tr.runs and not runs & tr.runs
                if broke and (t - tr.last[0] > BREAK_SEC or not reads_on(last_text, text)):
                    continue
                if same_place(box, last_box) and same_text(text, last_text):
                    overlap = _iou(box, last_box)
                    if best is None or overlap > best[0]:
                        best = (overlap, k)
            if best is None:
                active.append(_Track([(t, box, text, score, n)]))
                k = len(active) - 1
            else:
                k = best[1]
                active[k].seen.append((t, box, text, score, n))
            taken.add(k)
            inks = [x.ink or x.box for x in inside]
            active[k].runs = runs
            at = max((x.at for x in inside), default=-1.0)
            if at >= 0:  # the whole block as last measured: one of its lines alone would look like movement
                active[k].measured.setdefault(at, box)
            active[k].tight.append(_union(inks) if inks else box)
            active[k].still = active[k].still or any(_iou(box, b) > 0 for b in steady)
    return sorted(done + active, key=lambda tr: (tr.seen[0][0], tr.seen[0][1][1]))


def best_text(texts: Sequence[str], often: int = 2) -> str:
    """The reading to keep: the longest one seen at least `often` times (a caption shown word by word ends with its
    whole text), else the longest; of the spellings of that reading, the most common one with the most spaces."""
    by_key: dict[str, list[str]] = {}
    for x in texts:
        by_key.setdefault(letters(x), []).append(x)
    repeated = [k for k, v in by_key.items() if len(v) >= often and k]
    key = max(repeated or [k for k in by_key if k] or [""], key=len)
    common = max(by_key, key=lambda k: len(by_key[k]), default="")
    # a longer spelling that is not the common one grown at an end is a misreading ("Audli" for "Audi")
    if common and len(by_key[common]) > 2 * len(by_key.get(key, [])) and not (
        key.startswith(common) or key.endswith(common)
    ):  # fmt: skip
        if SequenceMatcher(None, common, key, autojunk=False).ratio() >= ALMOST:
            key = common
    spellings = by_key.get(key) or [""]
    return max(set(spellings), key=lambda s: (spellings.count(s), s.count(" "), s))


def lang_of(text: str) -> tuple[str | None, str | None]:
    """(script, language guess) of a text. Latin text has no guess: which language it is needs more context."""
    script = detect_script(text)
    return script, SCRIPT_LANG.get(script or "")


Background = Callable[[float, float, Box], "tuple[float, float] | None"]


def _edge_shift(a: float, b: float, c: float, d: float) -> float:
    """How far a box moved along one axis, its edges a..b then c..d: both edges the same way. A caption that grows
    moves one edge only, or the two apart."""
    first, second = c - a, d - b
    return min(first, second, key=abs) if first * second > 0 else 0.0


def moves_with_picture(measured: dict[float, Box], background: Background) -> bool:
    """Whether the box shifted along either axis and the picture around it shifted the same way."""
    times = sorted(measured)
    for t0, t1 in [(times[0], t) for t in times[1:]] + list(zip(times[1:], times[2:], strict=False)):
        a, b = measured[t0], measured[t1]
        move = (_edge_shift(a[0], a[2], b[0], b[2]), _edge_shift(a[1], a[3], b[1], b[3]))
        if max(map(abs, move)) <= MOVE:
            continue
        around = background(t0, t1, a)
        if around and all(
            abs(around[i] - move[i]) <= max(SHIFT_SLACK, SHIFT_SHARE * abs(move[i])) for i in (0, 1)
        ):  # fmt: skip
            return True
    return False


def drifts(boxes: Sequence[Box], lines: int) -> bool:
    """Whether a text's box wanders: far up or down, or both across and down."""
    centres = [(b[1] + b[3]) / 2 for b in boxes]
    if max(centres) - min(centres) > MAX_DRIFT * max(1, lines):
        return True
    return _spread([(b[0] + b[2]) / 2 for b in boxes]) > MOVE_X and _spread(centres) > MOVE_Y


def kind_of(text: str, boxes: Sequence[Box], lines: int, start: float, end: float, duration: float) -> str:
    """subtitle | title | scene: overlay text an editor put on the video, or text that is part of the picture."""
    if len(letters(text)) < MIN_LETTERS:
        return "scene"
    box = [statistics.median(b[i] for b in boxes) for i in range(4)]
    if box[0] < EDGE or box[1] < EDGE or box[2] > 1 - EDGE or box[3] > 1 - EDGE:
        return "scene"
    height = statistics.median((b[3] - b[1]) / max(1, lines) for b in boxes)
    middle = statistics.median((b[0] + b[2]) / 2 for b in boxes)
    if drifts(boxes, lines) or height < MIN_HEIGHT:
        return "scene"
    if abs(middle - 0.5) > MAX_OFF_CENTRE:
        return "scene"
    shown = end - start
    return "title" if duration > 0 and shown >= TITLE_SEC and shown >= TITLE_SHARE * duration else "subtitle"


def _spread(values: Sequence[float]) -> float:
    """Range between the 10th and the 90th percentile: a few odd boxes (a word popping in) do not count."""
    v = sorted(values)
    k = (len(v) - 1) // 10
    return v[-1 - k] - v[k]


def _alike(a: str, b: str) -> bool:
    x, y = letters(a), letters(b)
    if min(len(x), len(y)) < ALIKE_LETTERS:
        return False
    return SequenceMatcher(None, x, y, autojunk=False).ratio() >= ALIKE


def _spread_scene(found: list[dict], moving: Sequence[str]) -> None:
    """A thing that was seen moving (a book cover) is also read while it is held still: a subtitle that reads like it,
    off the line the video's captions are on, is that thing."""
    shown = [b for b in found if b["kind"] == "subtitle"]
    captions = sorted(((b["box"][1] + b["box"][3]) / 2, b["end"] - b["start"]) for b in shown)
    if not captions or not moving:
        return
    height = statistics.median(b["line_height"] for b in shown)
    half, line = sum(w for _, w in captions) / 2, captions[-1][0]
    for y, w in captions:
        half -= w
        if half <= 0:
            line = y
            break
    for b in found:
        off = abs((b["box"][1] + b["box"][3]) / 2 - line) > OFF_LINE * height
        if b["kind"] == "subtitle" and off and any(_alike(b["text"], m) for m in moving):
            b["kind"] = "scene"


def _keyframes(times: Sequence[float], boxes: Sequence[Box]) -> list[int]:
    """The frames of a block worth writing: first, last, both sides of a change of the box, one per FRAME_SEC."""
    out = [0]
    for i in range(1, len(times)):
        moved = boxes[i] != boxes[i - 1] or (i + 1 < len(times) and boxes[i + 1] != boxes[i])
        if moved or i == len(times) - 1 or times[i] - times[out[-1]] >= FRAME_SEC - 1e-6:
            out.append(i)
    return out


def states(
    seen: Sequence[tuple[float, Box, str, float, int]],
    start: float,
    text: str,
    min_frames: int = MIN_FRAMES,
    often: int = 2,
) -> list[dict]:
    """The versions of a block that grows line by line (a list written item by item, a caption that adds a line):
    [{t, text}], each from the first frame that shows all of its lines (the first from `start`). A version is a new
    highest number of lines seen in at least `min_frames` frames; the last one has the block's text. Empty when the
    block never grows: a caption shown word by word on one line is one text."""
    found: list[dict] = []
    for t, _, reading, _, n in seen:
        if found and n < found[-1]["n"]:
            continue  # the detector lost a line for a frame
        if found and n == found[-1]["n"]:
            found[-1]["texts"].append(reading)
        else:
            found.append({"t": t, "n": n, "texts": [reading]})
    found = [s for s in found if len(s["texts"]) >= min_frames]
    out: list[dict] = []
    for i, s in enumerate(found):
        version = text if i == len(found) - 1 else best_text(s["texts"], often)
        if not letters(version):
            continue
        if out and letters(version) == letters(out[-1]["text"]):
            continue
        out.append({"t": round(start if not out else s["t"], 3), "text": version})
    return out if len(out) >= 2 else []


def blocks(
    frames: Sequence[tuple[float, Sequence[Line]]],
    step: float,
    duration: float,
    aspect: float = ASPECT,
    min_frames: int = MIN_FRAMES,
    background: Background | None = None,
) -> list[dict]:
    """ocr.json `blocks`: every text seen in at least `min_frames` frames, with the time it is on screen (from the
    start of the first frame that shows it to the end of the last) and its box in every frame. A block that
    grows line by line also has its `states` (see `states`): what it says from when."""
    out: list[dict] = []
    moving: list[str] = []  # texts seen moving
    for tr in track(frames, aspect):
        if len(tr.seen) < min_frames:
            continue
        times = [s[0] for s in tr.seen]
        boxes = [s[1] for s in tr.seen]
        start = times[0]
        end = min(duration, times[-1] + step) if duration else times[-1] + step
        often = max(2, round(REPEAT_SEC / step))
        text = best_text([s[2] for s in tr.seen], often)
        if not letters(text):
            continue
        lines = max(s[4] for s in tr.seen)
        grown = states(tr.seen, round(start, 3), text, min_frames, often)
        script, lang = lang_of(text)
        carried = bool(background and tr.measured and moves_with_picture(tr.measured, background))
        if carried or drifts(boxes, lines):
            moving.append(text)
        kind = kind_of(text, boxes, lines, start, end, duration) if tr.still and not carried else "scene"
        median = [round(statistics.median(b[i] for b in tr.tight), 4) for i in range(4)]
        out.append(
            {
                "id": len(out),
                "start": round(start, 3),
                "end": round(end, 3),
                "text": text,
                "script": script,
                "lang": lang,
                "confidence": round(sum(s[3] for s in tr.seen) / len(tr.seen), 3),
                "kind": kind,
                "lines": lines,
                "line_height": round(statistics.median((s[1][3] - s[1][1]) / s[4] for s in tr.seen), 4),
                "box": median,
                "frames": [
                    {"t": round(times[k], 3), "box": [round(x, 4) for x in tr.tight[k]]}
                    for k in _keyframes(times, tr.tight)
                ],
                **({"states": grown} if grown else {}),
            }
        )
    _spread_scene(out, moving)
    return out
