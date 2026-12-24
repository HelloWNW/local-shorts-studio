"""Where and when the translation of each restored sentence goes (docs/restore.md, rules a-d):

a. the printed subtitle is shorter than the sentence (fewer words or less time, e.g. word-by-word captions): for the
   voice time of the sentence, centred on the mean of the anchors of its related printed lines;
b. the printed subtitle says all of the sentence and lasts at least 75% of it: on that subtitle, for its time;
c. no printed subtitle: for the voice time, on the mean of the same voice's last 3 and next 3 anchors (anyone's when
   the voice has none);
d. printed text without a sentence (a note like *finger*, narration, a title): on its own anchor and time, but only
   when it is shown longer than `unpaired_min_sec` (default 3.0 s); otherwise it is blurred and not translated.

Pure functions on `lss.subs.restore` results and `lss.subs.burned` entries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from lss.subs.burned import box_slices
from lss.subs.place import is_filler
from lss.subs.restore import Claim, Row, Sentence, Tok, View, align, printed_tokens

MIN_DURATION_SHARE = 0.75  # b: the printed subtitle lasts this share of the voice time
DONORS = 3  # c: anchors on each side
UNPAIRED_MIN_SEC = 3.0  # d: shown longer than this (strictly) to be translated
POINT_W, POINT_H = 0.25, 0.02  # half size of the box a point anchor (a, c) is drawn around
MIN_ON_SCREEN = 1.0  # s: a translation stays at least this long (owner decision 3)
EST_CHAR_W, EST_LINE_H = 0.045, 0.07  # of the frame: estimated size of a drawn character and of one text row
DEFAULT_SPEECH_Y = 0.72  # of the frame height: today's speaker subtitle height, for a clip with no printed text at all


def centre(box: Sequence[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def point_box(u: float, v: float) -> list[float]:
    """A box centred exactly on (u, v), as small as needed to stay inside the frame."""
    w, h = min(POINT_W, u, 1 - u), min(POINT_H, v, 1 - v)
    return [u - w, v - h, u + w, v + h]


@dataclass
class Placed:
    sentence: Sentence
    case: str  # a | b | c
    start: float
    end: float
    anchor: tuple[float, float] | None  # None: no anchor anywhere in the clip (the safe bottom position)
    anchor_source: str
    boxes: list[list] = field(default_factory=list)  # [[start, end, box, [row boxes]]], the way the render draws
    members: list = field(default_factory=list)  # OCR line ids
    groups: list = field(default_factory=list)  # keys of the printed texts
    donors: list[int] = field(default_factory=list)  # sentence ids whose anchors were averaged (c)
    claims: list[Claim] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    shifted: bool = False  # sits next to an earlier translation (not an anchor for rule c)

    @property
    def id(self) -> str:
        return f"s{self.sentence.id}"


def _slots(row: Row, lang: str | None) -> list[Tok]:
    words = [w for w in row.text.split() if not is_filler(w, lang)] if " " in row.text.strip() else [row.text]
    keys = printed_tokens(" ".join(words))
    return [Tok(k) for k in keys]


def _boxes_in(view: View, a: float, b: float) -> list[list]:
    out = []
    for x, y, box, rows in box_slices(view.entry):
        s, e = max(x, a), min(y, b)
        if e > s:
            out.append([s, e, box, rows])
    return out or [[a, b, view.box, view.rows]]


def mean_box(boxes: Sequence[Sequence]) -> list[float]:
    """The average position of a moving box: each stretch's box weighted by its time (owner decision 7)."""
    total = sum(max(1e-6, b - a) for a, b, *_ in boxes)
    return [sum(max(1e-6, b - a) * x[0][k] for a, b, *x in boxes) / total for k in range(4)]


def whole_caption(row: Row, sentence: Sentence, claims: Sequence[Claim]) -> list[Claim]:
    """Claims (strong ones) whose printed text carries every word of the restored sentence, in order."""
    slots = _slots(row, sentence.lang)
    if not slots:
        return []
    out = []
    for c in claims:
        if c.weak:
            continue
        toks = printed_tokens(c.text)
        al = align(toks, slots, None)
        if len(al.covered) == len(slots):
            out.append(c)
    return out


def _mean(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)


def line_anchors(claims: Sequence[Claim]) -> tuple[list[tuple[float, float]], list]:
    """The anchor of each distinct printed line behind a sentence (every row of a caption counts once)."""
    seen: dict = {}
    for c in claims:
        for i, box in zip(c.view.ids, c.view.rows, strict=True):
            seen.setdefault(i, centre(box))
    return list(seen.values()), list(seen)


def place_sentences(
    sentences: Sequence[Sentence],
    claims: Mapping[int, Sequence[Claim]],
    rows: Mapping[int, Row],
    clip_sec: float,
    default_y: float = DEFAULT_SPEECH_Y,
) -> list[Placed]:
    """One `Placed` per sentence: case, window and anchor. a and b first, then c from their anchors."""
    out: dict[int, Placed] = {}
    for s in sentences:
        cl = list(claims.get(s.id) or [])
        v0, v1 = max(0.0, s.start), min(clip_sec, s.end) if clip_sec else s.end
        if not cl:
            continue
        whole = [
            c
            for c in whole_caption(rows[s.id], s, cl)
            if (min(c.end, clip_sec or c.end) - max(c.start, 0.0)) >= MIN_DURATION_SHARE * (v1 - v0) - 1e-9
        ]
        stats = {
            "voice_sec": round(v1 - v0, 3),
            "claims": [
                {"ids": c.view.ids, "start": round(c.start, 3), "end": round(c.end, 3), "weak": c.weak,
                 "shared": c.shared, "coverage": round(c.alignment.coverage, 3) if c.alignment else None}
                for c in cl
            ],
        }  # fmt: skip
        if whole:
            c = max(
                whole,
                key=lambda c: (
                    min(c.end, v1) - max(c.start, v0),
                    -abs((c.end - c.start) - (v1 - v0)),
                    -next((i for i in c.view.ids if isinstance(i, int)), 0),
                ),
            )
            a, b = max(0.0, c.start), min(c.end, clip_sec) if clip_sec else c.end
            moving = _boxes_in(c.view, a, b)
            box = mean_box(moving) if len(moving) > 1 else moving[0][2]
            rows_ = [box] if len(moving) > 1 else moving[0][3]
            end = min(max(v1, b), clip_sec) if clip_sec else max(v1, b)  # until the printed text is gone (13)
            out[s.id] = Placed(
                s, "b", v0, end, centre(box), "printed_caption", [[v0, end, box, rows_]],
                list(c.view.ids), [c.view.key], [], [c], stats,
            )  # fmt: skip
        else:
            points, ids = line_anchors(cl)
            u, v = _mean(points)
            last = max(c.end for c in cl)
            end = min(max(v1, last), clip_sec) if clip_sec else max(v1, last)  # until the printed text is gone (13)
            out[s.id] = Placed(
                s, "a", v0, end, (u, v), "mean_of_lines", [[v0, end, point_box(u, v), [point_box(u, v)]]],
                ids, [c.view.key for c in cl], [], cl, stats,
            )  # fmt: skip
    out_ab = settle(list(out.values()), clip_sec)
    mark_shifted(out_ab)
    fixed = {p.sentence.id: p for p in out_ab}
    for s in sentences:
        if s.id in out:
            continue
        v0, v1 = max(0.0, s.start), min(clip_sec, s.end) if clip_sec else s.end
        anchor, donors = donor_anchor(s, fixed, sentences)
        if anchor:
            u, v = anchor
            boxes = [[v0, v1, point_box(u, v), [point_box(u, v)]]]
            out[s.id] = Placed(
                s, "c", v0, v1, anchor, "donors", boxes, [], [], donors, [], {"voice_sec": round(v1 - v0, 3)}
            )
        else:  # no printed text anywhere to borrow from: the named default height (owner decision 6)
            u, v = 0.5, default_y
            boxes = [[v0, v1, point_box(u, v), [point_box(u, v)]]]
            out[s.id] = Placed(
                s, "c", v0, v1, (u, v), "default_height", boxes, [], [], [], [], {"voice_sec": round(v1 - v0, 3)}
            )
    done = settle([out[s.id] for s in sentences if s.id in out], clip_sec)
    mark_shifted(done)
    return done


def settle(placed: list[Placed], clip_sec: float) -> list[Placed]:
    """Build requested windows; only the renderer can decide whether a collision cuts one short."""
    order = sorted(placed, key=lambda p: (p.start, p.sentence.id))
    for index, p in enumerate(order):
        voice_end = min(p.sentence.end, clip_sec) if clip_sec else p.sentence.end
        print_end = max((c.end for c in p.claims), default=voice_end)
        end = max(voice_end, print_end, p.start + MIN_ON_SCREEN)
        if clip_sec:
            end = min(end, clip_sec)
        # Extensions never survive the next translation start, even at a distant anchor.
        if index + 1 < len(order):
            end = min(end, max(voice_end, order[index + 1].start))
        p.end = max(p.start, end)
        p.stats.update(voice_end=voice_end, print_end=print_end, requested_end=p.end)
        p.boxes = [[p.start, p.end, b[2], b[3]] for b in p.boxes[:1]]
    return sorted(order, key=lambda p: p.sentence.id)


def est_size(text: str) -> tuple[float, float]:
    """Estimated drawn size (fraction of the frame) of a translation; the render measures the real one."""
    return min(0.9, EST_CHAR_W * max(1, len(text))), EST_LINE_H


def mark_shifted(placed: Sequence[Placed], texts: Mapping[int, str] | None = None) -> None:
    """Flag the placements that will end up beside an earlier one: on screen together, and their estimated
    rectangles overlap. They are not anchors (rule c never averages them)."""
    order = sorted(placed, key=lambda p: (p.start, p.sentence.id))
    for p in order:
        p.shifted = False
    for j, q in enumerate(order):
        if not q.anchor:
            continue
        for p in order[:j]:
            overlap = min(p.sentence.end, q.sentence.end) - max(p.sentence.start, q.sentence.start)
            if not p.anchor or p.end <= q.start or round(overlap * 1000) <= 2000:
                continue
            (pw, ph), (qw, qh) = (est_size((texts or {}).get(x.sentence.id) or x.sentence.text) for x in (p, q))
            if abs(p.anchor[0] - q.anchor[0]) < (pw + qw) / 2 and abs(p.anchor[1] - q.anchor[1]) < (ph + qh) / 2:
                q.shifted = True
                break


def donor_anchor(
    s: Sentence, fixed: Mapping[int, Placed], sentences: Sequence[Sentence]
) -> tuple[tuple[float, float] | None, list[int]]:
    """The mean of the anchors of the three nearest earlier and three nearest later sentences of the same voice that
    have one (a/b only: a borrowed anchor is never borrowed again). No voice, or none of that voice: anyone's."""
    order = sorted(sentences, key=lambda t: (t.start, t.id))

    def pick(same: bool) -> list[Placed]:
        pool = [
            fixed[t.id]
            for t in order
            if t.id in fixed
            and t.id != s.id
            and fixed[t.id].anchor
            and not fixed[t.id].shifted
            and not any(c.case14 for c in fixed[t.id].claims)
            and (not same or t.voice == s.voice)
        ]
        before = [p for p in pool if (p.sentence.start, p.sentence.id) < (s.start, s.id)][-DONORS:]
        after = [p for p in pool if (p.sentence.start, p.sentence.id) > (s.start, s.id)][:DONORS]
        got = before + after
        seen: dict = {}
        for p in got:  # a caption shared by two sentences is one donor: the nearer sentence keeps it
            k = tuple(p.groups) or (p.id,)
            if k not in seen or abs(p.sentence.start - s.start) < abs(seen[k].sentence.start - s.start):
                seen[k] = p
        return [p for p in got if seen[tuple(p.groups) or (p.id,)] is p]

    got = pick(True) if s.voice else []
    if not got:
        got = pick(False)
    if not got:
        return None, []
    u, v = _mean([p.anchor for p in got if p.anchor])
    return (u, v), [p.sentence.id for p in got]


# --- d: printed text without a sentence -----------------------------------------------------------------------------


def shown_sec(start: float, end: float) -> float:
    """How long one printed message is on screen without a break, in whole milliseconds."""
    return (round(end * 1000) - round(start * 1000)) / 1000.0


def worth_translating(start: float, end: float, min_sec: float = UNPAIRED_MIN_SEC) -> bool:
    """Rule d: only text shown MORE than `min_sec` (strictly) is translated; a shorter one is only blurred."""
    return round(end * 1000) - round(start * 1000) > round(min_sec * 1000)
