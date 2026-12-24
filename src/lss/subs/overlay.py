"""Where a translation of burned-in text is drawn, and which pixels of the original it softens (docs/ocr.md).

One *draw* is one line of source text in one stretch of time in which its box does not change. Every draw is
centred on the centre of the detected box, sized for reading (not for the size of the box), drawn in white with a
black stroke. With `blur` the source rectangle under it is softened for exactly the same frames; with `plain` the
picture is left alone. The same records feed the ASS file, the ffmpeg graph and render.json.

Pure functions: no ffmpeg, no fonts. Text widths are estimates (lss.subs.ass.text_width); render.json keeps the
numbers so a check can compare them with what the final video shows.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

from lss.subs.ass import HEIGHT, WIDTH, Font, Layout, text_width
from lss.subs.lines import rules_for, split_text

MODES = ("plain", "blur")
SOURCE_PAD = 4  # px at 1080 wide around the source text for residual strokes
SAFE_X = 12  # px: the outlined text stays this far from the sides of the picture
GAP = 4  # px between outlined texts
MAX_WIDTH = 980
TARGET_PX = {"ja": 76, "en": 64}  # line heights at class size 1.0
SIZE_RANGE = {"ja": (52, 90), "en": (44, 76)}  # after the class's size scale
FLOOR_PX = {"ja": 44, "en": 38}  # smaller than this is not read on a phone: the translation is left out instead
STROKE_SHARE, STROKE_MIN, STROKE_MAX = 0.08, 4, 7
WIDTH_SAFETY = 1.04  # text_width is an estimate
SNAP_SEC = 0.00051  # OCR times are rounded to ms: a time this close to a frame boundary is that frame's
BLUR_SHARE, BLUR_MIN, BLUR_MAX = 0.16, 4, 16  # luma radius as a share of the rectangle's height
INSIDE_SLACK = 0.005  # normalized: how far a second read of a word may stick out of its line's box
INSIDE_AREA = 0.8  # and it covers less of that box than this, else it is another text in the same place
MAX_REGIONS = 60  # distinct blurred rectangles one video can carry before the graph is too big

Rect = tuple[float, float, float, float]
Region = tuple[int, int, int, int]  # x, y, w, h


@dataclass(frozen=True)
class Draw:
    id: str  # "ocr<line id>" (also the Name field of the ASS event)
    line: int | None
    state: float  # time the state of the text began (its first full view)
    key: str  # <id>@<first frame>: one per piece and box interval
    text: str
    rows: tuple[str, ...]
    source: tuple[float, float]  # raw OCR interval of the box, seconds
    start: float
    end: float  # seconds of the clip, [start, end)
    first: int
    stop: int  # frames, [first, stop)
    cs: tuple[int, int]  # ASS start and end in centiseconds
    box: Rect  # normalized, as the OCR stored it
    proj: Rect  # canvas px, unrounded
    anchor: tuple[int, int]
    px: int
    stroke: int
    bounds: Rect  # outlined text, canvas px (estimated)
    region: Region | None = None  # the source rectangle to soften (the first row's, see `regions`)
    blur: Mapping | None = None
    placement: str | None = None  # a subtitle completed with the speech (lss.subs.place): the id of its placement
    source_rows: tuple[Rect, ...] = ()  # normalized boxes of the printed rows (several: a caption of several rows)
    regions: tuple[Region, ...] = ()  # one rectangle to soften per printed row
    blurs: tuple[Mapping, ...] = ()
    person: str | None = None  # whose speech it is (a placement); `fill` is that person's colour
    fill: str | None = None
    shifted: bool = False  # moved right next to a translation that is on screen at the same time (never overlaps it)

    def record(self) -> dict:
        return {
            "id": self.id,
            "line": self.line,
            "state": round(self.state, 3),
            "key": self.key,
            "text": self.text,
            "rows": list(self.rows),
            "source_interval": [round(x, 3) for x in self.source],
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "first_frame": self.first,
            "stop_frame": self.stop,
            "ass_cs": list(self.cs),
            "box": [round(x, 4) for x in self.box],
            "projected": [round(x, 1) for x in self.proj],
            "anchor": list(self.anchor),
            "font_px": self.px,
            "stroke_px": self.stroke,
            "text_bounds": [round(x, 1) for x in self.bounds],
            "blur": dict(self.blur) if self.blur else None,
            **(
                {
                    "placement": self.placement,
                    "person": self.person,
                    "fill": self.fill,
                    "shifted": self.shifted,
                    "source_rows": [[round(x, 4) for x in r] for r in self.source_rows],
                    "blurs": [dict(b) for b in self.blurs],
                }
                if self.placement or len(self.source_rows) > 1
                else {}
            ),
        }


@dataclass
class Result:
    draws: list[Draw] = field(default_factory=list)
    skipped: list[dict] = field(default_factory=list)
    # runs placed per read, not at one fixed position; "clip": the whole clip was, for `fallback_reason`
    fixed_fallback: list[dict] | str = field(default_factory=list)
    fallback_reason: str | None = None

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.skipped:
            out[s["reason"]] = out.get(s["reason"], 0) + 1
        return out


# --- time -------------------------------------------------------------------------------------------------------------


def frame_at(t: float, fps: Fraction) -> int:
    """The first frame at or after `t`; a time within SNAP_SEC of a frame boundary is that frame (OCR times are
    frame times rounded to milliseconds)."""
    n = t * fps
    near = round(n)
    return int(near) if abs(float(n) - near) <= SNAP_SEC * float(fps) else math.ceil(n)


def frame_cs(frame: int, fps: Fraction) -> int:
    """ASS centiseconds of a frame's time, rounded down (integer arithmetic): at up to 60 fps that is after the
    previous frame and on or before this one."""
    return frame * 100 * fps.denominator // fps.numerator


def time_cs(t: float) -> int:
    return math.floor(t * 100 + 1e-6)


# --- geometry ---------------------------------------------------------------------------------------------------------


def project(box: Sequence[float], layout: Layout, src: tuple[int, int] | None = None) -> Rect:
    """Canvas pixels of a box given as fractions of the clip: the clip is scaled to cover 1080x1920 and cropped to
    the video area, centred."""
    left, top, right, bottom = box
    if src and src[0] > 0 and src[1] > 0:
        scale = max(WIDTH / src[0], HEIGHT / src[1])
        w, h = src[0] * scale, src[1] * scale
    else:
        w, h = WIDTH, HEIGHT
    x_off, y_off = (w - WIDTH) / 2, (h - layout.video_height) / 2
    return (
        left * w - x_off,
        layout.top + top * h - y_off,
        right * w - x_off,
        layout.top + bottom * h - y_off,
    )


def centre(proj: Sequence[float]) -> tuple[float, float]:
    """The middle of a projected box: where a translation of it is drawn, and where the blur-check markers go."""
    return (proj[0] + proj[2]) / 2, (proj[1] + proj[3]) / 2


def stroke_for(px: int) -> int:
    return max(STROKE_MIN, min(STROKE_MAX, round(STROKE_SHARE * px)))


def target_px(lang: str, scale: float | None) -> int:
    base = TARGET_PX.get(lang, 64)
    lo, hi = SIZE_RANGE.get(lang, (44, 76))
    return round(max(lo, min(hi, base * (scale or 1.0))))


def _overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    return min(a1, b1) > max(a0, b0)


def source_region(proj: Sequence[float], layout: Layout, neighbours: Sequence[Sequence[float]] = ()) -> Region | None:
    """The rectangle to soften: the box with SOURCE_PAD px, never nearer to another text than the middle of the
    gap between them, inside the visible picture, with even edges (4:2:0). None when nothing of it is visible."""
    left, top, right, bottom = proj
    x0, y0, x1, y1 = left - SOURCE_PAD, top - SOURCE_PAD, right + SOURCE_PAD, bottom + SOURCE_PAD
    for nl, nt, nr, nb in neighbours:
        if _overlap(nl, nr, left, right):  # above or below: only the free gap is divided
            if nb <= top:
                y0 = max(y0, min(top, (nb + top) / 2))
            elif nt >= bottom:
                y1 = min(y1, max(bottom, (bottom + nt) / 2))
        if _overlap(nt, nb, top, bottom):  # beside
            if nr <= left:
                x0 = max(x0, min(left, (nr + left) / 2))
            elif nl >= right:
                x1 = min(x1, max(right, (right + nl) / 2))
    floor_y, ceil_y = layout.top, HEIGHT - layout.bottom
    x0, x1 = max(0.0, x0), min(float(WIDTH), x1)
    y0, y1 = max(float(floor_y), y0), min(float(ceil_y), y1)
    ix0, iy0 = math.floor(x0) & ~1, math.floor(y0) & ~1
    ix1, iy1 = -(-math.ceil(x1) // 2) * 2, -(-math.ceil(y1) // 2) * 2
    ix0, ix1 = max(ix0, 0), min(ix1, WIDTH)
    iy0, iy1 = max(iy0, floor_y + floor_y % 2), min(iy1, ceil_y - ceil_y % 2)
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return None
    return ix0, iy0, ix1 - ix0, iy1 - iy0


def blur_radii(w: int, h: int) -> tuple[int, int]:
    """Luma and chroma radius of boxblur for a w x h region: 16 % of the height, 4 to 16, at most half the shorter
    side; the chroma planes have half the size."""
    luma = max(1, min(max(BLUR_MIN, min(BLUR_MAX, round(h * BLUR_SHARE))), min(w, h) // 2))
    chroma = max(0, min(luma // 2, min(w, h) // 4))
    return luma, chroma


def blur_record(region: Region, first: int, stop: int) -> dict:
    x, y, w, h = region
    luma, chroma = blur_radii(w, h)
    return {
        "region": [x, y, w, h],
        "luma_radius": luma,
        "chroma_radius": chroma,
        "passes": 2,
        "frames": [first, stop],
        "gate": f"gte(n,{first})*lt(n,{stop})",
    }


# --- text fit ---------------------------------------------------------------------------------------------------------


def _layouts(text: str, lang: str) -> list[list[str]]:
    rows = text.split("\n")
    if len(rows) > 1:
        return [rows]
    out = [rows]
    half = (len(text) + 1) // 2 + 1
    two = split_text(text, replace(rules_for(lang), max_chars=half))
    if len(two) == 1 and "\n" in two[0]:  # one text broken into two balanced rows
        out.append(two[0].split("\n")[:2])
    return out


def extent(rows: Sequence[str], px: int, font: Font) -> tuple[float, float]:
    """Outlined text size (width, height) in px."""
    stroke = stroke_for(px)
    width = max(text_width(r, px, font) for r in rows) * WIDTH_SAFETY
    return width + 2 * stroke, len(rows) * px + 2 * stroke


def _fit(
    text: str,
    lang: str,
    font: Font,
    floor: int,
    top_px: int,
    room_w: float,
    room_h: float,
    anchor: tuple[float, float] = (0, 0),
    avoid: Sequence[Rect] = (),
) -> tuple[list[str], int] | None:
    """The largest size (one row preferred, else two balanced rows) whose outlined text fits the room and, centred on
    `anchor`, overlaps none of the `avoid` rectangles."""
    options = _layouts(text, lang)
    for px in range(top_px, floor - 1, -1):
        for rows in options:
            w, h = extent(rows, px, font)
            if w <= room_w and h <= room_h and all(_clear(_around(anchor, w, h), r, 0) for r in avoid):
                return rows, px
    return None


def _around(anchor: tuple[float, float], w: float, h: float) -> Rect:
    cx, cy = anchor
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def _clear(a: Sequence[float], b: Sequence[float], gap: float = GAP) -> bool:
    return a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1]


def _fault(draws: Sequence[Draw], font: Font) -> str | None:
    """Why the emitted draws cannot be shown: an outline (at its emitted anchor, as render places it) leaves the frame,
    or two outlines cover each other on a frame. None when all are fine."""
    placed = [(d, _around(d.anchor, *extent(d.rows, d.px, font))) for d in draws]
    for k, (d, a) in enumerate(placed):
        if a[0] < 0 or a[1] < 0 or a[2] > WIDTH or a[3] > HEIGHT:
            return f"{d.key} leaves the frame"
        for e, b in placed[k + 1 :]:
            if d.first < e.stop and e.first < d.stop and not _clear(a, b, -1e-6):  # touching is fine
                return f"{d.key} and {e.key} overlap"
    return None


# --- the plan ---------------------------------------------------------------------------------------------------------


@dataclass
class _Cand:
    cue: Mapping
    id: str
    line: int | None
    interval: tuple[float, float]
    start: float
    end: float
    first: int
    stop: int
    box: Rect
    proj: Rect
    anchor: tuple[float, float]

    rows: tuple = ()  # normalized boxes of the printed rows
    seen: tuple = ()  # a run: one candidate per read with time inside the cue, for room comparisons
    parts: tuple = ()  # a run of several slices: one candidate per slice, kept for blur (never drawn as text)
    run: bool = False  # a rule-d overlay cue: one position for its whole time, rooms kept for the retries
    n: int = 0  # index of the cue

    def skip(self, reason: str) -> dict:
        found = {"id": self.id, "line": self.line, "start": round(self.start, 3), "end": round(self.end, 3),
                 "reason": reason}  # fmt: skip
        if self.cue.get("placement"):
            found["placement"] = self.cue["placement"]
        return found


def _person(cue: Mapping) -> str | None:
    runs = cue.get("runs")
    return (runs[0].get("person") if runs else None) or cue.get("person")


def _run(
    c: Mapping,
    ident: str,
    made: Sequence[_Cand],
    layout: Layout,
    src_size: tuple[int, int] | None,
    fps: Fraction | None,
    clip_sec: float | None,
    end_frame: int | None,
) -> _Cand | None:
    """One candidate for a whole overlay cue: the cue's full interval (clipped to the picture) at the duration-weighted
    mean box of its slices (lss.subs.anchor.mean_box, owner decision 7), so the text never moves while its translation
    stays the same. A slice with no time inside the cue is not counted."""
    from lss.subs.anchor import mean_box

    seen = [x for x in made if x.end > x.start] or list(made)
    if not seen:
        return None
    s, e = float(c["start"]), float(c["end"])
    if clip_sec is not None:
        e = min(e, clip_sec)
    if fps is not None:
        first, stop = frame_at(s, fps), frame_at(e, fps)
        if end_frame is not None:
            stop = min(stop, end_frame)
    else:
        first, stop = time_cs(s), time_cs(e)
    if len(seen) == 1:
        box, rows = seen[0].box, seen[0].rows
    else:
        box = tuple(mean_box([(x.start, x.end, x.box) for x in seen]))
        k = len(seen[0].rows)
        if all(len(x.rows) == k for x in seen):
            rows = tuple(
                tuple(mean_box([(x.start, x.end, x.rows[i]) for x in seen])) for i in range(k)
            )  # fmt: skip
        else:
            rows = (box,)
    proj = project(box, layout, src_size)
    interval = (min(x.interval[0] for x in seen), max(x.interval[1] for x in seen))
    return _Cand(
        c, ident, c.get("id"), interval, s, e, first, stop, box, proj, centre(proj), rows, tuple(seen), (), True
    )


def _blur_parts(
    run: _Cand, mode: str, layout: Layout, src_size: tuple[int, int] | None, result: Result
) -> tuple[_Cand, ...]:
    """Blur mode keeps one record per original slice (its box, rows, frames); the text geometry is the run's."""
    if mode != "blur":
        return ()
    floor_y, ceil_y = layout.top, HEIGHT - layout.bottom
    out = []
    for x in run.parts:
        cx, cy = x.anchor
        if x.stop <= x.first:
            result.skipped.append(x.skip("no_time"))
        elif not (0 <= cx <= WIDTH and floor_y <= cy <= ceil_y):
            result.skipped.append(x.skip("cropped"))
        else:
            out.append(x)
    return tuple(out)


def _slices_of(x: _Cand) -> list[_Cand]:
    """What is drawn for a candidate: itself, or in blur mode each slice it was read in, cut to the frames that are left
    after the schedule ended or shortened the run."""
    if not x.parts:
        return [x]
    out = []
    for p in x.parts:
        first, stop = max(p.first, x.first), min(p.stop, x.stop)
        if stop > first:
            out.append(replace(p, first=first, stop=stop, start=max(p.start, x.start), end=min(p.end, x.end)))
    return out


def _together(x: _Cand, y: _Cand) -> bool:
    """Whether the two are on screen in a common frame, as emitted (in blur mode: slice by slice)."""
    return x is not y and any(a.first < b.stop and b.first < a.stop for a in _slices_of(x) for b in _slices_of(y))


def _reads(x: _Cand) -> tuple[_Cand, ...]:
    return tuple(_slices_of(x)) if x.parts else x.seen or (x,)


def _pairs(x: _Cand, y: _Cand) -> list[tuple[Rect, Rect]]:
    """Boxes of two texts that were read at the same time; their run boxes when no read of one coincides with one of
    the other."""
    got = [
        (a.proj, b.proj)
        for a in _reads(x)
        for b in _reads(y)
        if max(a.first, b.first, x.first, y.first) < min(a.stop, b.stop, x.stop, y.stop)
    ]
    return got or [(x.proj, y.proj)]


def _shown(start: float, end: float, x: _Cand, fps: Fraction | None, legacy: bool) -> bool:
    """Whether a text that stays, read from `start` to `end`, is on screen with `x`: on the frame grid of what is
    emitted (`legacy`: in seconds, as before the fixed position)."""
    if legacy:
        return start < x.end and end > x.start
    first, stop = (frame_at(start, fps), frame_at(end, fps)) if fps is not None else (time_cs(start), time_cs(end))
    return max(first, x.first) < min(stop, x.stop)


def _reads_of(c: Mapping) -> list[tuple[float, float, Sequence[float], Sequence[Sequence[float]]]]:
    """(start, end, box, row boxes) of the reads inside the cue's time."""
    out = []
    for item in c.get("boxes") or []:
        s, e = max(float(item[0]), float(c["start"])), min(float(item[1]), float(c["end"]))
        if e > s:
            out.append((s, e, item[2], item[3] if len(item) > 3 else (item[2],)))
    return out


def _part_of(box: Sequence[float], start: float, end: float, c: Mapping) -> bool:
    """Whether a read is a piece of a line of cue `c`: shown only while `c` is, its box inside one of `c`'s row boxes
    and clearly smaller (two texts read in the same place stay two texts)."""
    if start < float(c["start"]) - SNAP_SEC or end > float(c["end"]) + SNAP_SEC:
        return False
    return any(
        a < end and b > start
        and row[0] - INSIDE_SLACK <= box[0] and row[1] - INSIDE_SLACK <= box[1]
        and box[2] <= row[2] + INSIDE_SLACK and box[3] <= row[3] + INSIDE_SLACK
        and (box[2] - box[0]) * (box[3] - box[1]) < INSIDE_AREA * (row[2] - row[0]) * (row[3] - row[1])
        for a, b, _, rows in _reads_of(c)
        for row in rows
    )  # fmt: skip


def _one_line(cues: Sequence[Mapping]) -> list[Mapping]:
    """A read whose box lies inside another's at the same time (the OCR saw one word of a printed line again) is that
    line, not a second text competing for its place. A cue made only of such reads keeps its index but no boxes and
    names the line in `inside`; such pieces are no longer texts to stay clear of (`beside`)."""
    printed = [n for n, c in enumerate(cues) if not c.get("placement")]
    inside: dict[int, int] = {}
    for n in printed:
        reads = _reads_of(cues[n])
        for m in printed:
            if m != n and reads and all(_part_of(box, s, e, cues[m]) for s, e, box, _ in reads):
                inside[n] = m
                break
    pieces = [(cues[n].get("id"), tuple(box)) for n in inside for _, _, box, _ in _reads_of(cues[n])]
    out = []
    for n, c in enumerate(cues):
        if n in inside:
            m = inside[n]
            parent = f"ocr{cues[m]['id']}" if cues[m].get("id") is not None else f"ocr-n{m}"
            out.append({**c, "boxes": [], "inside": parent})
            continue
        beside = [
            b for b in c.get("beside") or []
            if (b[3], tuple(b[2])) not in pieces
            and (c.get("placement") or not _part_of(b[2], max(b[0], c["start"]), min(b[1], c["end"]), c))
        ]  # fmt: skip
        out.append({**c, "beside": beside} if c.get("beside") else c)
    return out


def _uncovered(wanted: Mapping[int, list], got: Mapping[int, list]) -> set[int]:
    """The cues with a frame in `wanted` that `got` does not draw."""
    out = set()
    for n, spans in wanted.items():
        for first, stop in spans:
            for a, b in sorted(got.get(n, [])):
                if a <= first:
                    first = max(first, b)
            if first < stop:
                out.add(n)
                break
    return out


def plan(
    cues: Sequence[Mapping],
    *,
    lang: str,
    layout: Layout,
    font: Font,
    size_scale: float | None = None,
    fps: Fraction | None = None,
    clip_sec: float | None = None,
    mode: str = "plain",
    src_size: tuple[int, int] | None = None,
) -> Result:
    """Draws for the overlay cues of a clip. A cue has `boxes` [(start, end, box)] (lss.subs.burned.overlay_texts),
    its text and time, and `beside` [(start, end, box, id)]: the other texts of the picture.

    `fps` None (the preliminary ASS): times in centiseconds, no frame grid, no blur. `clip_sec`: nothing is drawn
    after the picture's last frame (a narration hold shows the frozen picture without our overlay).

    Reads that are pieces of another cue's line are not drawn (`_one_line`; skipped as `same_line`).

    A run is drawn at one fixed position. A run that cannot be is placed per read, following each box, and listed in
    `fixed_fallback`: no frame of a text that per-read placement draws is ever lost.

    The result is checked last (`_fault`): if it fails, or frames are still lost, the whole clip is placed per read and
    `fixed_fallback` is "clip"."""
    args = {"lang": lang, "layout": layout, "font": font, "size_scale": size_scale, "fps": fps,
            "clip_sec": clip_sec, "mode": mode, "src_size": src_size}  # fmt: skip
    cues = _one_line(cues)
    per_read, wanted, _ = _plan(cues, **args, follow=frozenset(range(len(cues))), legacy=True)
    follow: set[int] = set()
    why: dict[int, str] = {}
    while True:
        result, got, no_fit = _plan(cues, **args, follow=frozenset(follow), legacy=False)
        lost = _uncovered(wanted, got)
        runs = {n for n in lost | no_fit if not cues[n].get("placement")} - follow
        why.update({n: "no_fit" if n in no_fit else "lost" for n in lost | runs})
        if not runs:
            break
        follow |= runs
    reason = "a text of per-read placement is missing" if lost else _fault(result.draws, font)
    if reason:  # the whole clip is placed per read
        per_read.fixed_fallback, per_read.fallback_reason = "clip", reason
        return per_read
    result.fixed_fallback = [
        {"id": f"ocr{c['id']}" if c.get("id") is not None else f"ocr-n{n}", "line": c.get("id"),
         "start": round(float(c["start"]), 3), "end": round(float(c["end"]), 3), "reason": why[n]}
        for n, c in ((n, cues[n]) for n in sorted(follow))
    ]  # fmt: skip
    return result


def _plan(
    cues: Sequence[Mapping],
    *,
    lang: str,
    layout: Layout,
    font: Font,
    size_scale: float | None,
    fps: Fraction | None,
    clip_sec: float | None,
    mode: str,
    src_size: tuple[int, int] | None,
    follow: frozenset[int],
    legacy: bool,
) -> tuple[Result, dict[int, list[tuple[int, int]]], set[int]]:
    """One placement: the cues in `follow` per read, the other runs at one fixed position. Also returns the frames drawn
    per cue and the cues with a text left out as `no_fit`."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    result = Result()
    covered: dict[int, list[tuple[int, int]]] = {}
    no_fit: set[int] = set()
    cands: list[_Cand] = []
    floor_y, ceil_y = layout.top, HEIGHT - layout.bottom
    end_frame = frame_at(clip_sec, fps) if fps is not None and clip_sec is not None else None
    for n, c in enumerate(cues):
        ident = f"ocr{c['id']}" if c.get("id") is not None else f"ocr-n{n}"
        if c.get("inside"):
            result.skipped.append(
                {"id": ident, "line": c.get("id"), "start": round(float(c["start"]), 3),
                 "end": round(float(c["end"]), 3), "reason": "same_line", "inside": c["inside"]}
            )  # fmt: skip
            continue
        made: list[_Cand] = []
        for item in c.get("boxes") or []:
            a, b, box = item[:3]
            rows = tuple(tuple(r) for r in item[3]) if len(item) > 3 else (tuple(box),)
            s, e = max(float(a), float(c["start"])), min(float(b), float(c["end"]))
            if clip_sec is not None:
                e = min(e, clip_sec)
            if fps is not None:
                first, stop = frame_at(s, fps), frame_at(e, fps)
                if end_frame is not None:
                    stop = min(stop, end_frame)
            else:
                first, stop = time_cs(s), time_cs(e)
            proj = project(box, layout, src_size)
            cx, cy = centre(proj)
            made.append(
                _Cand(c, ident, c.get("id"), (float(a), float(b)), s, e, first, stop, tuple(box), proj, (cx, cy), rows)
            )
        for x in made:
            x.n = n
        if c.get("placement") or n in follow:
            slices = made
        else:
            run = _run(c, ident, made, layout, src_size, fps, clip_sec, end_frame)
            slices = [run] if run else []
            if run:
                run.n = n
                run.parts = tuple(x for x in made if x.end > x.start)
                if mode == "blur" and not run.parts:  # no read inside the cue: nothing to soften or draw on
                    result.skipped.append(run.skip("no_time"))
                    continue
        for cand in slices:
            cx, cy = cand.anchor
            if cand.stop <= cand.first:
                result.skipped.append(cand.skip("no_time"))
            elif not (0 <= cx <= WIDTH and floor_y <= cy <= ceil_y):
                result.skipped.append(cand.skip("cropped"))
            else:
                if cand.run:
                    cand.anchor = (round(cx), round(cy))  # one rounding: the emitted anchor is the one measured
                    had = bool(cand.parts)
                    cand.parts = _blur_parts(cand, mode, layout, src_size, result)
                    if had and mode == "blur" and not cand.parts:
                        continue  # every slice cropped or without a frame: they are reported, nothing is drawn
                cands.append(cand)

    # A restored sentence may extend past its voice for readability, but that tail
    # ends at the next translated caption, including independent OCR translations.
    for x in cands:
        if not x.cue.get("locked") or not x.cue.get("voice_interval"):
            continue
        later = [y.start for y in cands if y.cue is not x.cue and y.start > x.start]
        if later and min(later) >= float(x.cue["voice_interval"][1]):
            end = min(x.end, min(later))
            x.end = end
            x.stop = min(x.stop, frame_at(end, fps) if fps is not None else time_cs(end))

    target = target_px(lang, size_scale)
    floor = min(FLOOR_PX.get(lang, 38), target)
    sizes: dict[int, tuple[list[str], int]] = {}
    rooms: dict[int, tuple[float, float]] = {}
    kept: dict[int, list[Rect]] = {}  # texts that stay while a run is shown: its fixed outline must not cover them
    for i, x in enumerate(cands):
        cx, cy = x.anchor
        room_w = min(MAX_WIDTH, 2 * min(cx - SAFE_X, WIDTH - SAFE_X - cx))
        room_h = 2 * min(cy - floor_y, ceil_y - cy)
        drawn_ids = set()
        for y in cands:
            if x.cue.get("placement") and y.cue.get("placement"):
                continue  # two speech texts: the later one is moved beside the earlier one below
            if y.id != x.id and _together(x, y):  # another translated line: the middle between the two centres
                drawn_ids.add(y.line)
                for a, b in _pairs(x, y):
                    if _overlap(a[0], a[2], b[0], b[2]):
                        room_h = min(room_h, abs(y.anchor[1] - cy) - GAP)
                    elif _overlap(a[1], a[3], b[1], b[3]):
                        room_w = min(room_w, abs(y.anchor[0] - cx) - GAP)
        kept[i] = []
        for bs, be, nb, nb_id in x.cue.get("beside") or []:  # texts that stay: their edge, not their middle
            shown = any(_shown(bs, be, a, fps, legacy) for a in _slices_of(x))
            if not shown or (nb_id is not None and nb_id in drawn_ids):
                continue
            nl, nt, nr, nbm = project(nb, layout, src_size)
            if x.run:
                kept[i].append((nl, nt, nr, nbm))
            near = [
                a.proj
                for a in _reads(x)
                if _shown(bs, be, replace(a, start=max(a.start, x.start), end=min(a.end, x.end),
                                          first=max(a.first, x.first), stop=min(a.stop, x.stop)), fps, legacy)
            ]  # fmt: skip
            for left, top, right, bottom in near or [x.proj]:
                if _overlap(left, right, nl, nr):
                    room_h = min(room_h, 2 * (nt - cy if nt >= bottom else cy - nbm) - GAP)
                elif _overlap(top, bottom, nt, nbm):
                    room_w = min(room_w, 2 * (nl - cx if nl >= right else cx - nr) - GAP)
        got = _fit(str(x.cue["text"]), lang, font, floor, target, room_w, room_h, x.anchor, kept[i])
        if got is None:
            result.skipped.append(x.skip("no_fit"))
            no_fit.add(x.n)
        else:
            sizes[i] = got
            rooms[i] = (room_w, room_h)

    def footprint(i: int) -> Rect:
        rows, px = sizes[i]
        return _around(cands[i].anchor, *extent(rows, px, font))

    def make_way(i: int, j: int) -> bool:
        """The earlier run wraps or shrinks so that the later one, at its first size if possible, is not dropped."""
        last = sizes[j]
        others = [
            k for k in sizes
            if k != i and _together(cands[i], cands[k]) and (k == j or _clear(footprint(i), footprint(k)))
        ]  # fmt: skip
        for size in (first_sizes[j], last):
            sizes[j] = size
            grown = [(a - GAP, b - GAP, c + GAP, d + GAP) for a, b, c, d in map(footprint, others)]
            got = _fit(
                str(cands[i].cue["text"]), lang, font, floor, sizes[i][1], *rooms[i],
                cands[i].anchor, [*kept[i], *grown],
            )  # fmt: skip
            if got is not None:
                sizes[i] = got
                return True
        return False

    def wrap_later(j: int) -> bool:
        """The later text wraps (or shrinks) against the outlines of the earlier ones before it is dropped."""
        grown = [
            (a - GAP, b - GAP, c + GAP, d + GAP)
            for a, b, c, d in (footprint(k) for k in sizes if k < j and _together(cands[k], cands[j]))
        ]
        got = _fit(
            str(cands[j].cue["text"]), lang, font, floor, first_sizes[j][1], *rooms[j],
            cands[j].anchor, [*kept[j], *grown],
        )  # fmt: skip
        if got is not None:
            sizes[j] = got
        return got is not None

    # Speech that really overlaps a translation still on screen goes directly above or below it, the earlier one staying
    # centred on its anchor (owner decisions 4 and 14): measured with the real drawn size, never left or right.
    shifted: set[int] = set()
    for j in sorted(sizes, key=lambda k: (cands[k].first, k)):
        if j not in sizes or not cands[j].cue.get("placement"):
            continue
        for i in sorted(sizes, key=lambda k: (cands[k].first, k)):
            if i == j or (cands[i].first, i) > (cands[j].first, j) or not _together(cands[i], cands[j]):
                continue
            fi, fj = footprint(i), footprint(j)
            if _clear(fi, fj, 0):
                continue
            if cands[i].cue.get("locked") and cands[j].cue.get("locked"):
                vi = cands[i].cue.get("voice_interval", (cands[i].start, cands[i].end))
                vj = cands[j].cue.get("voice_interval", (cands[j].start, cands[j].end))
                overlap_ms = round(max(0.0, min(vi[1], vj[1]) - max(vi[0], vj[0])) * 1000)
                if overlap_ms <= 2000:
                    cands[i].end = min(cands[i].end, cands[j].start)
                    cands[i].stop = min(cands[i].stop, cands[j].first)
                    if cands[i].stop <= cands[i].first:
                        del sizes[i]
                    continue
                h = fj[3] - fj[1]
                original = cands[j].anchor
                blockers = [
                    k
                    for k in sizes
                    if k != j and (cands[k].first, k) < (cands[j].first, j) and _together(cands[k], cands[j])
                ]
                for cy in (fi[3] + GAP + h / 2, fi[1] - GAP - h / 2):
                    cands[j].anchor = (cands[i].anchor[0], cy)
                    bounds = footprint(j)
                    if (
                        bounds[1] >= floor_y
                        and bounds[3] <= ceil_y
                        and (legacy or (bounds[0] >= SAFE_X and bounds[2] <= WIDTH - SAFE_X))
                        and all(_clear(bounds, footprint(k), 0) for k in blockers)
                    ):
                        shifted.add(j)
                        break
                else:
                    cands[j].anchor = original
                    for k in blockers:
                        if not _clear(footprint(j), footprint(k), 0):
                            cands[k].end = min(cands[k].end, cands[j].start)
                            cands[k].stop = min(cands[k].stop, cands[j].first)
                            if cands[k].stop <= cands[k].first:
                                del sizes[k]
                break
            h = fj[3] - fj[1]
            below, above = ceil_y - (fi[3] + GAP), (fi[1] - GAP) - floor_y  # room under and over the earlier text
            side = "below" if below >= h or below >= above else "above"
            room = below if side == "below" else above
            if h > room:  # smaller, so that it fits there
                got = _fit(str(cands[j].cue["text"]), lang, font, floor, sizes[j][1], MAX_WIDTH, max(room, 1))
                if got is None:
                    continue
                sizes[j] = got
                h = extent(got[0], got[1], font)[1]
            cy = fi[3] + GAP + h / 2 if side == "below" else fi[1] - GAP - h / 2
            cands[j].anchor = (cands[j].anchor[0], cy)
            shifted.add(j)

    # Texts on screen together must not touch (diagonal neighbours): the later one gets smaller, else it is left out.
    first_sizes = dict(sizes)
    for _ in range(200):
        pair = next(
            (
                (i, j)
                for i in sizes
                for j in sizes
                if i < j and _together(cands[i], cands[j]) and not _clear(footprint(i), footprint(j))
            ),
            None,
        )
        if pair is None:
            break
        j = pair[1]
        rows, px = sizes[j]
        cy = cands[j].anchor[1]
        room_w, room_h = rooms[j] if cands[j].run else (MAX_WIDTH, 2 * min(cy - floor_y, ceil_y - cy))
        smaller = _fit(str(cands[j].cue["text"]), lang, font, floor, px - 1, room_w, room_h, cands[j].anchor, kept[j])
        if smaller is None:
            if cands[pair[0]].run and make_way(*pair):
                continue
            if not legacy and wrap_later(j):
                continue
            del sizes[j]
            result.skipped.append(cands[j].skip("no_fit"))
            no_fit.add(cands[j].n)
        else:
            sizes[j] = smaller

    known: set[Region] = set()
    leaves = [p for y in cands for p in (y.parts or (y,))]  # blur: the slices as they were read
    for i in sorted(sizes):
        run = cands[i]
        rows, px = sizes[i]
        for x in _slices_of(run):
            regions: list[Region] = []
            regions_ok = False
            if mode == "blur" and fps is not None:
                near = [y.proj for y in leaves if y.id != x.id and _together(x, y)]
                near += [
                    project(nb, layout, src_size)
                    for bs, be, nb, nb_id in x.cue.get("beside") or []
                    if _shown(bs, be, x, fps, legacy)
                ]
                projected = [project(r, layout, src_size) for r in x.rows]
                for k, row in enumerate(projected):  # each printed row apart, never the gap between rows
                    got = source_region(row, layout, [*near, *(r for n, r in enumerate(projected) if n != k)])
                    if got is None:
                        result.skipped.append(x.skip("cropped"))
                        break
                    if got not in regions:
                        regions.append(got)
                else:
                    if len(known | set(regions)) > MAX_REGIONS:  # a text takes all its rectangles or none
                        result.skipped.append(x.skip("too_many_regions"))
                        continue
                    known.update(regions)
                    regions_ok = True
                if not regions_ok:
                    continue
            blurs = tuple(blur_record(r, x.first, x.stop) for r in regions)
            region, blur = (regions[0], blurs[0]) if regions else (None, None)
            cs = (frame_cs(x.first, fps), frame_cs(x.stop, fps)) if fps is not None else (x.first, x.stop)
            if cs[1] <= cs[0]:
                result.skipped.append(x.skip("no_time"))
                continue
            covered.setdefault(run.n, []).append((x.first, x.stop))
            result.draws.append(
                Draw(
                    id=x.id,
                    line=x.line,
                    state=float(x.cue.get("state", x.cue["start"])),
                    key=f"{x.id}@{x.first}",
                    text="\n".join(rows),
                    rows=tuple(rows),
                    source=x.interval,
                    start=x.start,
                    end=x.end,
                    first=x.first,
                    stop=x.stop,
                    cs=cs,
                    box=x.box,
                    proj=x.proj,
                    anchor=(round(run.anchor[0]), round(run.anchor[1])),
                    px=px,
                    stroke=stroke_for(px),
                    bounds=footprint(i),
                    region=region,
                    blur=blur,
                    placement=x.cue.get("placement"),
                    source_rows=x.rows,
                    regions=tuple(regions),
                    blurs=blurs,
                    person=_person(x.cue),
                    shifted=i in shifted,
                )
            )
    result.draws.sort(key=lambda d: (d.first, d.anchor[1], d.id))
    return result, covered, no_fit


# --- ffmpeg -----------------------------------------------------------------------------------------------------------


def regions_of(draws: Sequence[Draw]) -> list[tuple[Region, list[tuple[int, int]]]]:
    """[((x, y, w, h), [(first, stop), ...])]: equal rectangles share one crop and one gate, touching ranges are
    one range."""
    by_region: dict[Region, list[tuple[int, int]]] = {}
    for d in draws:
        for region in d.regions or ((d.region,) if d.region is not None else ()):
            by_region.setdefault(region, []).append((d.first, d.stop))
    out = []
    for region, spans in by_region.items():
        merged: list[tuple[int, int]] = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        out.append((region, merged))
    return sorted(out, key=lambda r: (r[1][0][0], r[0]))


def gate(spans: Sequence[tuple[int, int]]) -> str:
    """ffmpeg `enable` expression of half-open frame ranges. Numbers only: no text of a video gets in."""
    return "+".join(f"gte(n,{int(a)})*lt(n,{int(b)})" for a, b in spans)


def blur_graph(src: str, dst: str, rects: Sequence[tuple[Region, Sequence[tuple[int, int]]]]) -> list[str]:
    """Graph parts from [src] to [dst] that soften each rectangle in its frames. Every crop is taken from the clean
    canvas, so a pixel that two rectangles share is blurred once. Labels come from counters."""
    if not rects:
        return []
    count = len(rects)
    parts = [f"[{src}]split={count + 1}[base0]" + "".join(f"[roi{i}]" for i in range(count))]
    for i, ((x, y, w, h), spans) in enumerate(rects):
        x, y, w, h = int(x), int(y), int(w), int(h)
        luma, chroma = blur_radii(w, h)
        on = gate(spans)
        out = f"[base{i + 1}]" if i + 1 < count else f"[{dst}]"
        parts.append(f"[roi{i}]crop={w}:{h}:{x}:{y},boxblur={luma}:2:{chroma}:2:enable='{on}'[soft{i}]")
        parts.append(f"[base{i}][soft{i}]overlay=x={x}:y={y}:enable='{on}':eof_action=pass:repeatlast=0{out}")
    return parts


# --- blur of every stored line ----------------------------------------------------------------------------------------

REUSE_EDGE, REUSE_AREA = 16, 1.25  # a rectangle may be reused for a later line if it grows at most this much


@dataclass
class BlurPlan:
    """What blur mode softens: every line the OCR stored, for its whole time, whether or not anything is drawn on it.
    No exceptions: handles, addresses, watermarks, cut-off text and text in the output language are softened too."""

    fps: Fraction
    size: tuple[int, int]
    clip_sec: float
    regions: list[tuple[Region, list[tuple[int, int]]]] = field(default_factory=list)
    lines: list[dict] = field(default_factory=list)  # one per stored line and box interval
    groups: list[dict] = field(default_factory=list)  # one per caption of several rows and slice
    skipped: list[dict] = field(default_factory=list)  # nothing of it visible, or no frame
    stored: int = 0

    def record(self) -> dict:
        return {
            "fps": [self.fps.numerator, self.fps.denominator],
            "source_size": list(self.size),
            "clip_sec": round(self.clip_sec, 3),
            "stored_lines": self.stored,
            "blurred_lines": len({x["id"] for x in self.lines}),
            "exceptions": [],
            "lines": self.lines,
            "skipped": self.skipped,
            "regions": [
                {**blur_record(r, spans[0][0], spans[-1][1]), "gate": gate(spans), "spans": [list(s) for s in spans]}
                for r, spans in self.regions
            ],
        }

    def markers(self) -> list[dict]:
        """Crosses at the anchors, for the check videos: cyan = one line, magenta = the centre of a joined caption."""
        return [
            {"x": a["anchor"][0], "y": a["anchor"][1], "first": a["first"], "stop": a["stop"], "colour": c}
            for items, c in ((self.lines, "00FFFF"), (self.groups, "FF00FF"))
            for a in items
        ]

    def anchor_record(self) -> dict:
        keep = ("kind", "ids", "first", "stop", "anchor")
        lines = [
            {"kind": "line", "ids": [x["id"]], **{k: x[k] for k in ("first", "stop", "anchor")}} for x in self.lines
        ]
        return {
            "fps": [self.fps.numerator, self.fps.denominator],
            "canvas": [WIDTH, HEIGHT],
            "anchors": [*lines, *({k: g[k] for k in keep} for g in self.groups)],
        }


def _frames(a: float, b: float, fps: Fraction, end: int) -> tuple[int, int]:
    return frame_at(a, fps), min(frame_at(b, fps), end)


def _reuse(items: list[tuple[Region, list[tuple[int, int]]]]) -> list[tuple[Region, list[tuple[int, int]]]]:
    """Fewer rectangles when there are too many: a later line takes an earlier, non-concurrent rectangle that grows
    little (at most REUSE_EDGE px per edge and a quarter of the area)."""
    out: list[tuple[Region, list[tuple[int, int]]]] = []
    for (x, y, w, h), spans in sorted(items, key=lambda r: r[1][0][0]):
        for k, ((ox, oy, ow, oh), ospans) in enumerate(out):
            ux, uy = min(x, ox), min(y, oy)
            uw, uh = max(x + w, ox + ow) - ux, max(y + h, oy + oh) - uy
            grow = max(ox - ux, oy - uy, ux + uw - ox - ow, uy + uh - oy - oh)
            if (
                not any(_overlap(a, b, c, d) for a, b in spans for c, d in ospans)
                and grow <= REUSE_EDGE
                and uw * uh <= REUSE_AREA * max(w * h, ow * oh)
            ):
                out[k] = ((ux, uy, uw, uh), sorted([*ospans, *spans]))
                break
        else:
            out.append(((x, y, w, h), list(spans)))
    return out


def plan_blur(ocr: Mapping, cues: Mapping | None, media, layout: Layout) -> BlurPlan:
    """Rectangles to soften for every line in ocr.json `blocks`, and the anchors of the lines and captions.

    `media`: duration, fps, width, height of the clip (lss.render.ffmpeg.Media). Anchors are the centres of the
    unpadded projected boxes, the same ones `plan` draws a translation on."""
    from lss.subs.burned import active_boxes, box_slices

    fps, size = media.fps, (media.width, media.height)
    end = frame_at(media.duration, fps)
    result = BlurPlan(fps, size, float(media.duration))
    by_region: dict[Region, list[tuple[int, int]]] = {}
    for block in ocr.get("blocks") or []:
        result.stored += 1
        for a, b, box in active_boxes(block):
            first, stop = _frames(a, min(b, media.duration), fps, end)
            proj = project(box, layout, size)
            item = {"id": block["id"], "first": first, "stop": stop}
            region = source_region(proj, layout)
            if stop <= first:
                result.skipped.append({**item, "reason": "no_time"})
            elif region is None:
                result.skipped.append({**item, "reason": "cropped"})
            else:
                cx, cy = centre(proj)
                by_region.setdefault(region, []).append((first, stop))
                result.lines.append(
                    {
                        **item,
                        "box": [round(x, 4) for x in box],
                        "anchor": [round(cx), round(cy)],
                        "region": list(region),
                    }
                )
    items = []
    for region, spans in by_region.items():
        merged: list[tuple[int, int]] = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        items.append((region, merged))
    if len(items) > MAX_REGIONS:
        items = _reuse(items)
    result.regions = sorted(items, key=lambda r: (r[1][0][0], r[0]))
    for entry in (cues or {}).get("burned_in") or []:
        if not entry.get("rows") or not entry.get("box"):
            continue
        for a, b, box, _ in box_slices(entry):
            first, stop = _frames(a, min(b, media.duration), fps, end)
            if stop > first:
                cx, cy = centre(project(box, layout, size))
                ids = [r.get("id") for r in entry["rows"]]
                result.groups.append(
                    {"kind": "group", "ids": ids, "first": first, "stop": stop, "anchor": [round(cx), round(cy)]}
                )
    return result
