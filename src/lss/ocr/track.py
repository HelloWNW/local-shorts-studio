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
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from itertools import pairwise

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
OTHER_COLOUR = 35  # step of a text's mean (R-G, B-G) that makes it another text: another speaker's line
ALMOST, ALMOST_LETTERS = 0.85, 10  # two readings of one long text whose pixels broke off
MIN_HEIGHT = 0.018  # of the frame height: one line of overlay text is at least this tall
MAX_OFF_CENTRE = 0.3  # of the frame width: the centre of overlay text is at most this far from the middle
EDGE = 0.02  # of the frame: text that touches the edge is cut off by the frame, so it is part of the picture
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
    colour: tuple[float, float] | None = None  # mean (R-G, B-G) of the glyph pixels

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
    colour: tuple[float, float] | None = None


@dataclass
class _Track:
    seen: list[_Seen] = field(default_factory=list)


def letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def note(trace: list | None, event: str, **fields) -> None:
    """One decision of LSS_OCR_DEBUG (docs/ocr.md). Does nothing without a trace."""
    if trace is not None:
        trace.append({"event": event, **fields})


def other_colour(a: tuple[float, float] | None, b: tuple[float, float] | None) -> bool:
    return a is not None and b is not None and max(abs(x - y) for x, y in zip(a, b, strict=True)) > OTHER_COLOUR


def _words(text: str) -> list[str]:
    return [letters(w) for w in text.split() if letters(w)]


def extends(old: str, new: str) -> bool:
    """Whether `new` is `old` with whole words added before or after it."""
    a, b = _words(old), _words(new)
    return 0 < len(a) < len(b) and (b[: len(a)] == a or b[-len(a) :] == a)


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


def rows(lines: Sequence[Line], aspect: float = ASPECT, dropped: list | None = None) -> list[tuple[Line, list[Line]]]:
    """Lines of one frame, each with its pieces, top to bottom. A piece found twice is dropped; a line across a
    larger thing with other text (a caption over a book cover) is not."""
    kept = []
    for x in lines:
        over = next(
            (y for y in lines if y is not x and _inside(x.box, y.box) and letters(x.text) in letters(y.text)), None
        )
        if over is None:
            kept.append(x)
        elif dropped is not None:
            dropped.append((x, over))
    lines = kept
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
    """Whether `now`, on pixels that changed, is still the caption `before`: the same letters, or whole words added at
    an end. Anything else replaced it ("run" -> "running")."""
    x, y = letters(before), letters(now)
    if x.translate(_CONFUSED) == y.translate(_CONFUSED):
        return True
    if extends(before, now):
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
    if extends(a, b) or extends(b, a):
        return False
    return abs(len(x) - len(y)) <= STATE_EXTRA and SequenceMatcher(None, x, y, autojunk=False).ratio() >= STATE_ALIKE


@dataclass
class _Whole:
    """A caption of several words, and the reads of a part of it on the same box since."""

    line: Line
    last_k: int  # the last frame that read it, whole or in part
    partial: list[tuple[int, int, str]] = field(default_factory=list)  # (frame, line, "rewrite" | "drop")
    confirmed: int = 0  # how many of `partial` a later read of the whole has confirmed
    pieced: set[tuple[str, ...]] = field(default_factory=set)  # parts with their missing words read inside


def _same_drawing(a: Line, b: Line) -> bool:
    """Whether two reads cover the same text on screen, to the stillness test's tolerance."""
    x, y = a.ink or a.box, b.ink or b.box
    return all(
        abs((x[i] + x[i + 2] - y[i] - y[i + 2]) / 2) * GRID[i] <= CENTRE_SPAN + 1e-6
        and abs((x[i + 2] - x[i]) - (y[i + 2] - y[i])) * GRID[i] <= SIZE_SPAN + 1e-6
        for i in (0, 1)
    )


def reconcile(
    frames: Sequence[tuple[float, Sequence[Line]]], trace: list | None = None
) -> list[tuple[float, list[Line]]]:
    """A read of a part of a caption on the whole caption's box, following it with no gap, is the caption when the
    caption is read again after it or the missing words are read on their own inside it. Otherwise it is what it says:
    the next caption."""
    out = [(t, list(lines)) for t, lines in frames]
    open_: list[_Whole] = []
    closed: list[_Whole] = []
    for k, (_, lines) in enumerate(out):
        for w in list(open_):
            if w.last_k < k - 1:  # parts are only those that follow the whole with no gap
                open_.remove(w)
                closed.append(w)
        for n, x in sorted(enumerate(lines), key=lambda p: -(p[1].box[2] - p[1].box[0])):
            w = next(
                (w for w in open_ if _iou(x.box, w.line.box) >= 0.6 and not other_colour(x.colour, w.line.colour)), None
            )
            if w and letters(x.text) == letters(w.line.text):
                w.last_k, w.confirmed = k, len(w.partial)
                w.pieced.clear()
                continue
            if w and extends(x.text, w.line.text) and _same_drawing(x, w.line):
                w.last_k = k
                w.partial.append((k, n, "rewrite"))
                continue
            piece, part = next(
                ((w, p) for w in open_ if _inside(x.box, w.line.box) and (p := _missing(w, x, lines))), (None, "")
            )
            if piece:
                piece.pieced.add(tuple(_words(part)))
                piece.partial.append((k, n, "drop"))
                continue
            if w:  # other text in its place
                open_.remove(w)
                closed.append(w)
            if len(_words(x.text)) > 1:
                open_.append(_Whole(x, k))
    drop: set[tuple[int, int]] = set()
    for w in [*closed, *open_]:
        for i, (k, n, what) in enumerate(w.partial):
            t, lines = out[k]
            if not (i < w.confirmed or what == "drop" or tuple(_words(lines[n].text)) in w.pieced):
                continue
            note(trace, "merged", reason="part of the whole caption", t=round(t, 4), box=list(lines[n].box),
                 run=lines[n].run, text=lines[n].text, score=lines[n].score, into=w.line.text)  # fmt: skip
            if what == "drop":
                drop.add((k, n))
            else:
                lines[n] = replace(lines[n], text=w.line.text)
    return [(t, [x for n, x in enumerate(lines) if (k, n) not in drop]) for k, (t, lines) in enumerate(out)]


def _missing(whole: _Whole, piece: Line, lines: Sequence[Line]) -> str | None:
    """The part of the caption, read in this frame on the whole's box, that lacks exactly the words `piece` reads."""
    full = _words(whole.line.text)
    for other in lines:
        part = _words(other.text)
        if other is piece or _iou(other.box, whole.line.box) < 0.6 or not extends(other.text, whole.line.text):
            continue
        # only the side this read lacks: "why-" of "wait why" lacks "wait", another "why" is not it
        missing = full[: -len(part)] if full[-len(part) :] == part else full[len(part) :]
        if _words(piece.text) == missing:
            return other.text
    return None


def track(
    frames: Sequence[tuple[float, Sequence[Line]]], aspect: float = ASPECT, trace: list | None = None
) -> list[_Track]:
    """Lines of every frame (time, lines), in time order, linked into tracks."""
    done: list[_Track] = []
    active: list[_Track] = []
    for t, lines in frames:
        still = []
        for tr in active:
            (still if t - tr.seen[-1].t <= MAX_GAP_SEC + 1e-6 else done).append(tr)
        active = still
        taken: set[int] = set()
        dropped: list[tuple[Line, Line]] = []
        found = rows(lines, aspect, dropped)
        for x, over in dropped:
            winner = {"text": over.text, "box": list(over.box), "run": over.run}
            note(trace, "dropped", reason="piece of a line found twice", t=round(t, 4), box=list(x.box), run=x.run,
                 text=x.text, score=x.score, winner=winner)  # fmt: skip
        for row, pieces in found:
            now = _Seen(t, row.box, row.text, row.score, _union([x.ink or x.box for x in pieces]),
                        frozenset(x.run for x in pieces if x.run >= 0), len(pieces), pieces[0].colour)  # fmt: skip
            best = None
            for k, tr in enumerate(active):
                last = tr.seen[-1]
                if k in taken or last.t >= t:
                    continue
                new_pixels = bool(now.runs and last.runs and not now.runs & last.runs)
                if new_pixels and other_colour(now.colour, last.colour):
                    note(trace, "split", reason="other colour", t=round(t, 4), before=last.text,
                         text=now.text, colours=[last.colour, now.colour])  # fmt: skip
                    continue
                if _lost_first_words(last.text, now.text):
                    note(trace, "split", reason="first words lost", t=round(t, 4), before=last.text, text=now.text)
                    continue
                # other pixels: the same text only right away (a re-render), with the same words or more
                # after other text or another colour stood in its place it is shown again, even on the same pixels
                if t - last.t > BREAK_SEC and any(
                    o is not tr
                    and o.seen[-1].t > last.t
                    and same_place(now.box, o.seen[-1].box)
                    # a part of it read on its own is not other text
                    and (not same_text(now.text, o.seen[-1].text) or other_colour(now.colour, o.seen[-1].colour))
                    for o in active
                ):
                    note(trace, "split", reason="other text stood in its place", t=round(t, 4), text=now.text)
                    continue
                if new_pixels and not reads_on(last.text, now.text):
                    note(trace, "split", reason="other text on new pixels", t=round(t, 4), before=last.text,
                         text=now.text, runs=[sorted(last.runs), sorted(now.runs)])  # fmt: skip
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


def _measured(items: Sequence[_Seen], step: float) -> dict:
    """The numbers of the stillness test of one state, for the trace: px of GRID, with the frame of each extreme."""
    most = statistics.mode(x.pieces for x in items)
    used = [x for x in items if x.pieces == most]
    out: dict = {"frames": [round(items[0].t / step), round(items[-1].t / step)],
                 "t": [round(items[0].t, 4), round(items[-1].t, 4)], "runs": sorted({r for x in items for r in x.runs}),
                 "run_changes": [round(b.t / step) for a, b in pairwise(items) if a.runs != b.runs]}  # fmt: skip
    for axis, name in enumerate(("x", "y")):
        centres = [((x.ink[axis] + x.ink[axis + 2]) / 2 * GRID[axis], round(x.t / step)) for x in used]
        sizes = [((x.ink[axis + 2] - x.ink[axis]) * GRID[axis], round(x.t / step)) for x in used]
        middle = statistics.median(v for v, _ in sizes)
        worst = max(sizes, key=lambda v: abs(v[0] - middle))
        low, high = min(centres), max(centres)
        out[name] = {
            "centre_min": [round(low[0], 2), low[1]],
            "centre_max": [round(high[0], 2), high[1]],
            "centre_span": round(high[0] - low[0], 2),
            "size_median": round(middle, 2),
            "size_deviation": [round(abs(worst[0] - middle), 2), worst[1]],
        }
    return out


def still_parts(tr: _Track, step: float, need: int, trace: list | None = None) -> tuple[list[list[_Seen]], list[str]]:
    """(the stretches of a track to store, the texts of it seen moving). Each state of the text (a caption with a
    word more is another state) has to stand still on its own, for `need` frames in a row. A state that moves is
    dropped with every reading like it, and splits the track; a too brief one is just left out."""
    states: list[list[_Seen]] = []
    for x in tr.seen:
        # like what the state mostly reads, so that a chain of partial reads does not lead it elsewhere
        usual = Counter(s.text for s in states[-1]).most_common(1)[0][0] if states else ""
        last = states[-1][-1] if states else None
        changed = last is not None and other_colour(last.colour, x.colour)
        if last is not None and not changed and same_state(usual, x.text):
            states[-1].append(x)
        else:
            states.append([x])
    moving = [best_text([x.text for x in s]) for s in states if moves(s)]
    parts: list[list[_Seen]] = [[]]
    for s in states:
        text = best_text([x.text for x in s])
        alike = next((m for m in moving if _alike(text, m) and not _grown(text, m)), None)
        if moves(s):
            verdict = "rejected: moves"
        elif alike is not None:
            verdict = "rejected: reads like a moving text"
        else:
            verdict = "kept" if longest_stretch(s, step) >= need else "rejected: still too briefly"
        if trace is not None:
            note(trace, "state", text=text, verdict=verdict, like=alike, stretch=longest_stretch(s, step), need=need,
                 colour=s[-1].colour, limits={"centre_span": CENTRE_SPAN, "size_deviation": SIZE_SPAN},
                 **_measured(s, step))  # fmt: skip
        if moves(s) or alike is not None:
            parts.append([])
        elif verdict == "kept":
            # a state that stands still, but not where the one before it did, as one growing centred: still one block
            parts[-1].extend(s)
    return [p for p in parts if p], moving


def _grown(a: str, b: str) -> bool:
    return extends(a, b) or extends(b, a)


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


def _without_props(found: list[dict], moving: Sequence[str], trace: list | None = None) -> list[dict]:
    """A thing that was seen moving (a book cover) may also be held still for a moment: a text off the rows of the
    video's captions that reads like it is that thing, and is not stored."""

    def moved_as(text: str) -> str | None:
        return next((m for m in moving if _alike(text, m) and not _grown(text, m)), None)

    shown = [b for b in found if b["kind"] != "scene" and moved_as(b["text"]) is None]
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
    out = []
    for b in found:
        like = moved_as(b["text"])
        if abs((b["box"][1] + b["box"][3]) / 2 - line) <= ROWS * height or like is None:
            out.append(b)
        else:
            note(trace, "dropped", reason="prop: off the caption rows and reads like a moving text", t=b["start"],
                 text=b["text"], box=b["box"], like=like)  # fmt: skip
    return out


def _without_parts(found: list[dict], trace: list | None = None) -> list[dict]:
    """A part of a line read on its own for a while the whole line is shown (something passes over it) is not stored."""
    out = []
    for b in found:
        whole = next(
            (
                a
                for a in found
                if a is not b
                and a["start"] <= b["start"]
                and b["end"] <= a["end"]
                and _inside(tuple(b["box"]), tuple(a["box"]))
                and letters(b["text"]) in letters(a["text"])
            ),
            None,
        )
        if whole is None:
            out.append(b)
        else:
            note(trace, "dropped", reason="part of a whole line", t=b["start"], text=b["text"], box=b["box"],
                 winner={"text": whole["text"], "box": whole["box"], "t": whole["start"]})  # fmt: skip
    return out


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
    trace: list | None = None,
) -> list[dict]:
    """ocr.json `blocks`: every line of text that stands still for at least `min_frames` frames, with the time it is
    on screen (from the start of its first frame to the end of its last) and its box."""
    out: list[dict] = []
    moving: list[str] = []
    moving_runs: set[int] = set()  # pixels seen on text that only ever moved
    of_runs: list[set[int]] = []
    for tr in track(reconcile(frames, trace), aspect, trace):
        parts, moved = still_parts(tr, step, min_frames, trace)
        moving.extend(moved)
        if moved and not parts:
            moving_runs.update(r for x in tr.seen for r in x.runs)
        for seen in parts:
            times = [x.t for x in seen]
            start = times[0]
            end = min(duration, times[-1] + step) if duration else times[-1] + step
            voted = text = best_text([x.text for x in seen], max(2, round(REPEAT_SEC / step)))
            for x in seen:  # every state here stood still on its own: words it added are the caption's, however short
                if extends(text, x.text):
                    text = x.text
            note(trace, "text", t=round(start, 3), voted=voted, text=text, readings=dict(Counter(x.text for x in seen)))
            if not letters(text):
                note(trace, "dropped", reason="no letters", t=round(start, 3), text=text)
                continue
            tight = [x.ink for x in seen]
            median = [round(statistics.median(b[i] for b in tight), 4) for i in range(4)]
            script, lang = lang_of(text)
            of_runs.append({r for x in seen for r in x.runs})
            tints = [x.colour for x in seen if x.colour is not None]
            colour = [round(statistics.median(c[i] for c in tints), 1) for i in (0, 1)] if tints else None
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
                    **({"colour": colour} if colour else {}),
                    "frames": [
                        {"t": round(times[k], 3), "box": [round(v, 4) for v in tight[k]]}
                        for k in _keyframes(times, tight)
                    ],
                }
            )
    # a moment's quiet read of a piece of such a thing is that thing
    for b, runs in zip(out, of_runs, strict=True):
        if b["kind"] == "scene" and runs & moving_runs:
            note(trace, "dropped", reason="scene text on pixels seen moving", t=b["start"], text=b["text"],
                 box=b["box"], runs=sorted(runs))  # fmt: skip
    out = [b for b, runs in zip(out, of_runs, strict=True) if b["kind"] != "scene" or not runs & moving_runs]
    out = _without_props(_without_parts(sorted(out, key=lambda b: (b["start"], b["box"][1])), trace), moving, trace)
    for i, b in enumerate(out):
        note(trace, "kept", id=i, t=b["start"], end=b["end"], text=b["text"], box=b["box"], kind=b["kind"])
    return [{"id": i, **b} for i, b in enumerate(out)]
