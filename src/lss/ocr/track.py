"""Text lines found in every frame -> timed text blocks (ocr/ocr.json `blocks`). Pure: no models, no video.

A block is one line of text at one place for one stretch of time. A line in the next frame at the same place with the
same (or a longer, or a shorter) text continues it; captions that appear word by word are one block with the longest
text. Only a line that stands still is stored: one that shakes or wanders is something in the picture (a book cover),
not text an editor put on it.
"""

from __future__ import annotations

import statistics
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from lss.asr.core import detect_script

Box = tuple[float, float, float, float]  # left, top, right, bottom as fractions (0-1) of the frame

# Boxes side by side that share this much of their height, with a gap (or overlap) of at most this many line
# heights between them, are pieces of one line.
PIECE_LEVEL, PIECE_GAP, PIECE_OVERLAP = 0.6, 1.5, 0.8
ASPECT = 16 / 9  # height / width of a 9:16 frame: box fractions -> the same units across and down
INSIDE = 0.6  # share of a line's box inside a larger one that makes it a piece of that line
MAX_GAP_SEC = 0.5  # a block missing from frames for longer than this has ended
SAME_TEXT = 0.6  # similarity of two readings of the same text (OCR misreads a letter or a space now and then)
PIECES, MIN_PIECES = 0.8, 8  # share of the shorter reading found in the other one, in pieces; its least length
PIECE_LETTERS = 3  # a shorter run of letters is found in any long text
MIN_FRAMES = 2  # a text seen in fewer sampled frames is noise or a flash
FRAME_SEC = 0.2  # ocr.json lists a box that stays where it is this often
REPEAT_SEC = 0.4  # a longer reading has to be on screen this long to beat a shorter one
# The stillness test, in px of the frame as looked at (GRID). Measured on burned-in captions, the centre of a line that
# stands still varies by at most 3 px; the covers of filmed books moved 8.5-51 px.
GRID = (540, 960)
CENTRE_SPAN = 3  # px, across and down: the most the centre of a line moves while it is shown
SIZE_SPAN = 6  # px: the most its width or height differs from its median
STATE_ALIKE, STATE_EXTRA = 0.75, 2  # two readings of one text: similarity, difference in letters
BREAK_SEC = 0.15  # text on new pixels after a longer gap is shown again, not still
ALIKE, ALIKE_LETTERS = 0.6, 5  # similarity to a text seen moving, and the shortest text compared
ALIKE_EXACT = 3  # texts shorter than ALIKE_LETTERS are alike only when they are the same ones
ROWS = 1.5  # of a caption's line height: rows of the captions; a thing seen moving is looked for off them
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
    ink: Box | None = None  # the text itself inside the detector's `box`, measured in this frame
    run: int = -1  # the same number for as long as the same pixels are followed (lss.ocr.stage); -1: not followed

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass(frozen=True)
class _Seen:
    """A line of a track in one frame: the pieces of it the detector found."""

    t: float
    box: Box
    text: str
    score: float
    ink: Box
    runs: frozenset[int]
    pieces: int


@dataclass
class _Track:
    seen: list[_Seen] = field(default_factory=list)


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


def join_pieces(lines: Sequence[Line], aspect: float = ASPECT) -> list[tuple[Line, list[Line]]]:
    """Pieces of one line that the detector found as boxes side by side -> (the line, its pieces), left to right."""
    out: list[tuple[Line, list[Line]]] = []
    for line in sorted(lines, key=lambda x: x.box[0]):
        for k, (prev, pieces) in enumerate(out):
            h = min(line.height, prev.height)
            level = min(line.box[3], prev.box[3]) - max(line.box[1], prev.box[1]) >= PIECE_LEVEL * h
            gap = (line.box[0] - prev.box[2]) / aspect  # in units of the frame height
            if level and -PIECE_OVERLAP * h <= gap <= PIECE_GAP * h:
                box = (prev.box[0], min(prev.box[1], line.box[1]), line.box[2], max(prev.box[3], line.box[3]))
                joined = Line(box, join_lines([prev.text, line.text]), (prev.score + line.score) / 2)
                out[k] = (joined, [*pieces, line])
                break
        else:
            out.append((line, [line]))
    return out


def rows(lines: Sequence[Line], aspect: float = ASPECT) -> list[tuple[Line, list[Line]]]:
    """Lines of one frame, each with its pieces, top to bottom. A piece found twice is dropped; a line across a
    larger thing with other text (a caption over a book cover) is not."""
    lines = [
        x
        for x in lines
        if not any(y is not x and _inside(x.box, y.box) and letters(x.text) in letters(y.text) for y in lines)
    ]
    return sorted(join_pieces(lines, aspect), key=lambda x: (x[0].box[1], x[0].box[0]))


def _union(boxes: Sequence[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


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


_CONFUSED = str.maketrans("l1|0", "iiio")  # glyphs the reader takes for one another


def reads_on(before: str, now: str) -> bool:
    """Whether `now`, on pixels that changed, is still the caption `before`: the same letters, or words added at its
    end. Anything else replaced it ("run" -> "running")."""
    x, y = letters(before), letters(now)
    if x.translate(_CONFUSED) == y.translate(_CONFUSED):
        return True
    old, new = ([letters(w) for w in t.split() if letters(w)] for t in (before, now))
    if len(new) > len(old) and new[: len(old)] == old:
        return True
    if any(_cjk(c) for c in x) and y.startswith(x):
        return True
    return min(len(x), len(y)) >= ALMOST_LETTERS and SequenceMatcher(None, x, y, autojunk=False).ratio() >= ALMOST


def same_state(a: str, b: str) -> bool:
    """Whether two readings are one text as shown, apart from a misread letter or two: not a caption with a word
    more or less."""
    x, y = letters(a), letters(b)
    if x == y:
        return True
    old, new = ([letters(w) for w in t.split() if letters(w)] for t in (a, b))
    if len(old) != len(new) and (old[: len(new)] == new or new[: len(old)] == old):
        return False
    return abs(len(x) - len(y)) <= STATE_EXTRA and SequenceMatcher(None, x, y, autojunk=False).ratio() >= STATE_ALIKE


def track(frames: Sequence[tuple[float, Sequence[Line]]], aspect: float = ASPECT) -> list[_Track]:
    """Lines of every frame (time, lines), in time order, linked into tracks."""
    done: list[_Track] = []
    active: list[_Track] = []
    for t, lines in frames:
        still = []
        for tr in active:
            (still if t - tr.seen[-1].t <= MAX_GAP_SEC + 1e-6 else done).append(tr)
        active = still
        taken: set[int] = set()
        for row, pieces in rows(lines, aspect):
            now = _Seen(t, row.box, row.text, row.score, _union([x.ink or x.box for x in pieces]),
                        frozenset(x.run for x in pieces if x.run >= 0), len(pieces))  # fmt: skip
            best = None
            for k, tr in enumerate(active):
                last = tr.seen[-1]
                if k in taken or last.t >= t:
                    continue
                if _lost_first_words(last.text, now.text):
                    continue
                # other pixels: the same text only right away (a re-render), with the same words or more
                broke = now.runs and last.runs and not now.runs & last.runs
                # after other text stood in its place it is shown again, even when its pixels are the same ones
                if t - last.t > BREAK_SEC and any(
                    o is not tr
                    and o.seen[-1].t > last.t
                    and same_place(now.box, o.seen[-1].box)
                    and not same_text(now.text, o.seen[-1].text)  # a part of it read on its own is not other text
                    for o in active
                ):
                    continue
                if broke and not reads_on(last.text, now.text):
                    continue
                if same_place(now.box, last.box) and same_text(now.text, last.text):
                    overlap = _iou(now.box, last.box)
                    if best is None or overlap > best[0]:
                        best = (overlap, k)
            if best is None:
                active.append(_Track([now]))
                taken.add(len(active) - 1)
            else:
                active[best[1]].seen.append(now)
                taken.add(best[1])
    return sorted(done + active, key=lambda tr: (tr.seen[0].t, tr.seen[0].box[1]))


def moves(items: Sequence[_Seen]) -> bool:
    """Whether the text of these frames does not stand still: its centre or its size varies more than allowed."""
    most = statistics.mode(x.pieces for x in items)  # a piece missed in a frame is not movement
    boxes = [
        (b[0] * GRID[0], b[1] * GRID[1], b[2] * GRID[0], b[3] * GRID[1])
        for b in (x.ink for x in items if x.pieces == most)
    ]
    for axis in (0, 1):
        centres = [(b[axis] + b[axis + 2]) / 2 for b in boxes]
        sizes = [b[axis + 2] - b[axis] for b in boxes]
        middle = statistics.median(sizes)
        if max(centres) - min(centres) > CENTRE_SPAN + 1e-6:
            return True
        if max(abs(x - middle) for x in sizes) > SIZE_SPAN + 1e-6:
            return True
    return False


def longest_stretch(items: Sequence[_Seen], step: float) -> int:
    """The most frames in a row in which the same pixels were followed."""
    best = count = 0
    last: _Seen | None = None
    for x in items:
        joined = last is not None and x.t - last.t <= 1.5 * step and (not x.runs or bool(x.runs & last.runs))
        count = count + 1 if joined else 1
        best, last = max(best, count), x
    return best


def still_parts(tr: _Track, step: float, need: int) -> tuple[list[list[_Seen]], list[str]]:
    """(the stretches of a track to store, the texts of it seen moving). Each state of the text (a caption with a
    word more is another state) has to stand still on its own, for `need` frames in a row. A state that moves is
    dropped with every reading like it, and splits the track; a too brief one is just left out."""
    states: list[list[_Seen]] = []
    for x in tr.seen:
        # like what the state mostly reads, so that a chain of partial reads does not lead it elsewhere
        if states and same_state(Counter(s.text for s in states[-1]).most_common(1)[0][0], x.text):
            states[-1].append(x)
        else:
            states.append([x])
    moving = [best_text([x.text for x in s]) for s in states if moves(s)]
    parts: list[list[_Seen]] = [[]]
    for s in states:
        text = best_text([x.text for x in s])
        if moves(s) or any(_alike(text, m) and not _grown(text, m) for m in moving):
            parts.append([])
        elif longest_stretch(s, step) >= need:
            # a state that stands still, but not where the one before it did, as one growing centred: still one block
            parts[-1].extend(s)
    return [p for p in parts if p], moving


def _grown(a: str, b: str) -> bool:
    old, new = sorted(([letters(w) for w in t.split() if letters(w)] for t in (a, b)), key=len)
    return len(old) < len(new) and new[: len(old)] == old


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


def kind_of(text: str, boxes: Sequence[Box], start: float, end: float, duration: float) -> str:
    """subtitle | title | scene: overlay text an editor put on the video, or (still) text that is part of the
    picture."""
    if len(letters(text)) < MIN_LETTERS:
        return "scene"
    box = [statistics.median(b[i] for b in boxes) for i in range(4)]
    if box[0] < EDGE or box[1] < EDGE or box[2] > 1 - EDGE or box[3] > 1 - EDGE:
        return "scene"
    height = statistics.median(b[3] - b[1] for b in boxes)
    middle = statistics.median((b[0] + b[2]) / 2 for b in boxes)
    if height < MIN_HEIGHT:
        return "scene"
    if abs(middle - 0.5) > MAX_OFF_CENTRE:
        return "scene"
    shown = end - start
    return "title" if duration > 0 and shown >= TITLE_SEC and shown >= TITLE_SHARE * duration else "subtitle"


def _alike(a: str, b: str) -> bool:
    x, y = letters(a), letters(b)
    if x == y and len(x) >= ALIKE_EXACT:
        return True
    if min(len(x), len(y)) < ALIKE_LETTERS:
        return False
    return SequenceMatcher(None, x, y, autojunk=False).ratio() >= ALIKE


def _without_props(found: list[dict], moving: Sequence[str]) -> list[dict]:
    """A thing that was seen moving (a book cover) may also be held still for a moment: a text off the rows of the
    video's captions that reads like it is that thing, and is not stored."""
    shown = [b for b in found if b["kind"] != "scene" and not any(_alike(b["text"], m) for m in moving)]
    captions = sorted(((b["box"][1] + b["box"][3]) / 2, b["end"] - b["start"]) for b in shown)
    if not moving:
        return found
    height = statistics.median(b["line_height"] for b in shown) if shown else 0.0
    half, line = sum(w for _, w in captions) / 2, captions[-1][0] if captions else -1.0
    for y, w in captions:
        half -= w
        if half <= 0:
            line = y
            break
    return [
        b
        for b in found
        if abs((b["box"][1] + b["box"][3]) / 2 - line) <= ROWS * height or not any(_alike(b["text"], m) for m in moving)
    ]


def _without_parts(found: list[dict]) -> list[dict]:
    """A part of a line read on its own for a while the whole line is shown (something passes over it) is not stored."""
    return [
        b
        for b in found
        if not any(
            a is not b
            and a["start"] <= b["start"]
            and b["end"] <= a["end"]
            and _inside(tuple(b["box"]), tuple(a["box"]))
            and letters(b["text"]) in letters(a["text"])
            for a in found
        )
    ]


def _keyframes(times: Sequence[float], boxes: Sequence[Box]) -> list[int]:
    """The frames of a block worth writing: first, last, both sides of a change of the box, one per FRAME_SEC."""
    out = [0]
    for i in range(1, len(times)):
        moved = boxes[i] != boxes[i - 1] or (i + 1 < len(times) and boxes[i + 1] != boxes[i])
        if moved or i == len(times) - 1 or times[i] - times[out[-1]] >= FRAME_SEC - 1e-6:
            out.append(i)
    return out


def blocks(
    frames: Sequence[tuple[float, Sequence[Line]]],
    step: float,
    duration: float,
    aspect: float = ASPECT,
    min_frames: int = MIN_FRAMES,
) -> list[dict]:
    """ocr.json `blocks`: every line of text that stands still for at least `min_frames` frames, with the time it is
    on screen (from the start of its first frame to the end of its last) and its box."""
    out: list[dict] = []
    moving: list[str] = []
    moving_runs: set[int] = set()  # pixels seen on text that only ever moved
    of_runs: list[set[int]] = []
    for tr in track(frames, aspect):
        parts, moved = still_parts(tr, step, min_frames)
        moving.extend(moved)
        if moved and not parts:
            moving_runs.update(r for x in tr.seen for r in x.runs)
        for seen in parts:
            times = [x.t for x in seen]
            start = times[0]
            end = min(duration, times[-1] + step) if duration else times[-1] + step
            text = best_text([x.text for x in seen], max(2, round(REPEAT_SEC / step)))
            if not letters(text):
                continue
            tight = [x.ink for x in seen]
            median = [round(statistics.median(b[i] for b in tight), 4) for i in range(4)]
            script, lang = lang_of(text)
            of_runs.append({r for x in seen for r in x.runs})
            out.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "text": text,
                    "script": script,
                    "lang": lang,
                    "confidence": round(sum(x.score for x in seen) / len(seen), 3),
                    "kind": kind_of(text, [x.box for x in seen], start, end, duration),
                    "lines": 1,
                    "line_height": round(statistics.median(x.box[3] - x.box[1] for x in seen), 4),
                    "box": median,
                    "frames": [
                        {"t": round(times[k], 3), "box": [round(v, 4) for v in tight[k]]}
                        for k in _keyframes(times, tight)
                    ],
                }
            )
    # a moment's quiet read of a piece of such a thing is that thing
    out = [b for b, runs in zip(out, of_runs, strict=True) if b["kind"] != "scene" or not runs & moving_runs]
    out = _without_props(_without_parts(sorted(out, key=lambda b: (b["start"], b["box"][1]))), moving)
    return [{"id": i, **b} for i, b in enumerate(out)]
