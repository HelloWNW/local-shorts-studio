"""When things are on screen: one caption layer at a time, and no long quiet stretch (owner 2026-12-15).

At any moment the screen shows at most one of: the narration text (our voice), the translated dialogue, or one of the
script's own captions (inner voice, emphasis, reaction). Narration wins, then dialogue; a caption of the script that
collides moves to the nearest free moment (at most SHIFT_SEC away) or is left out. Where captions go on screen is the
render's business; this module only decides when.
"""

from __future__ import annotations

from collections.abc import Sequence

Span = tuple[float, float]

MIN_SHOWN_SEC = 0.8  # a caption shorter than this can't be read
SHIFT_SEC = 1.5  # how far a caption may move to find a free moment
MAX_QUIET_SEC = 3.0  # longest stretch without our voice or any caption
MAX_VOICE_GAP_SEC = 4.0  # our voice speaks at least this often (script v3/v4), see voice_silences
KEY_HOLD_SEC = 6.0  # speech that matters up to this long holds our voice back (voice_deadline)
PRE_PUNCH_PAUSE_SEC = 1.5  # a deliberate pause right before the punchline may add this much (script v4)


def merge_spans(spans: Sequence[Span], pad: float = 0.0) -> list[Span]:
    out: list[Span] = []
    for s, e in sorted((s - pad, e + pad) for s, e in spans if e > s):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def free_windows(busy: Sequence[Span], start: float, end: float) -> list[Span]:
    """The parts of [start, end] that no span of `busy` covers."""
    out, t = [], start
    for s, e in merge_spans(busy):
        if s > t:
            out.append((t, min(s, end)))
        t = max(t, e)
        if t >= end:
            break
    if t < end:
        out.append((t, end))
    return [(a, b) for a, b in out if b > a]


def _spans(items: Sequence[dict]) -> list[Span]:
    return [(float(c["start"]), float(c["end"])) for c in items]


def one_layer(
    captions: Sequence[dict], dialogue: Sequence[dict], clip: float | None = None, warnings: list[str] | None = None
) -> tuple[list[dict], list[dict]]:
    """(captions, dialogue) with at most one layer on screen at a time. `clip`: end of the video (default: the end of
    the last item). Dialogue under our voice keeps its free part if it is long enough to read."""
    clip = clip if clip is not None else max((float(c["end"]) for c in [*captions, *dialogue]), default=0.0)
    narration = [c for c in captions if c.get("kind") == "narration"]
    voice = merge_spans(_spans(narration))
    said, hidden = [], 0
    for cue in sorted(dialogue, key=lambda c: c["start"]):
        free = free_windows(voice, float(cue["start"]), float(cue["end"]))
        a, b = max(free, key=lambda w: w[1] - w[0], default=(0.0, 0.0))
        if b - a < MIN_SHOWN_SEC:
            hidden += 1
            continue
        moved = (a, b) != (float(cue["start"]), float(cue["end"]))
        said.append({**cue, "start": round(a, 3), "end": round(b, 3)} if moved else cue)
    busy = voice + _spans(said)
    placed, dropped = [], 0
    for c in sorted((c for c in captions if c.get("kind") != "narration"), key=lambda c: c["start"]):
        want, length = float(c["start"]), float(c["end"]) - float(c["start"])
        best = None
        for a, b in free_windows(busy, 0.0, clip):
            shown = min(length, b - a)
            if shown < min(length, MIN_SHOWN_SEC):
                continue
            at = min(max(want, a), b - shown)
            if abs(at - want) <= SHIFT_SEC and (best is None or abs(at - want) < abs(best[0] - want)):
                best = (at, shown)
        if best is None:
            dropped += 1
            continue
        at, shown = best
        placed.append({**c, "start": round(at, 3), "end": round(at + shown, 3)})
        busy.append((at, at + shown))
    if warnings is not None:
        if hidden:
            warnings.append(f"{hidden} dialogue subtitle(s) hidden under our voice")
        if dropped:
            warnings.append(f"{dropped} caption(s) left out: no free moment next to their time")
    return sorted([*narration, *placed], key=lambda c: c["start"]), said


def quiet_stretches(
    spans: Sequence[Span], clip: float, punch_at: float | None = None, limit: float = MAX_QUIET_SEC
) -> list[Span]:
    """Stretches longer than `limit` in [0, clip] that no span covers. The one that ends at the punchline
    (`punch_at`, within 0.5 s) may be PRE_PUNCH_PAUSE_SEC longer: a deliberate pause."""
    out = []
    pause = limit + PRE_PUNCH_PAUSE_SEC
    for a, b in free_windows(spans, 0.0, clip):
        if b - a > (pause if punch_at is not None and abs(b - punch_at) <= 0.5 else limit):
            out.append((round(a, 2), round(b, 2)))
    return out


def voice_deadline(end: float, keys: Sequence[Span], limit: float = MAX_VOICE_GAP_SEC) -> float:
    """When our voice must speak again after a line that ends at `end` (script v4): `limit` later, unless that moment
    falls inside speech that matters (`keys`: merged stretches of key dialogue) of at most KEY_HOLD_SEC; we don't cut
    into such a stretch, so the deadline moves to its end. A longer one is talked over now and then."""
    t = end + limit
    for s, e in merge_spans(keys):
        if s <= t < e and e - s <= KEY_HOLD_SEC:
            return e
    return t


def voice_silences(
    voice: Sequence[Span],
    keys: Sequence[Span],
    clip: float,
    punch_at: float | None = None,
    limit: float = MAX_VOICE_GAP_SEC,
) -> list[Span]:
    """Where our voice is silent for too long (script v4: the owner counted 9-12 s between voice lines in v3, though
    each stretch passed the v3 check because any key dialogue counted as cover). `voice`: when our lines are spoken.
    After each line the voice must speak again by `voice_deadline`; the stretch that ends at the punchline (`punch_at`,
    within 0.5 s) may be PRE_PUNCH_PAUSE_SEC longer. The end of the clip counts like a next line."""
    spoken = merge_spans(voice)
    if not spoken:
        return [(0.0, round(clip, 2))] if clip > limit else []
    out = [(0.0, round(spoken[0][0], 2))] if spoken[0][0] > limit else []
    for (_, end), nxt in zip(spoken, [*(s for s, _ in spoken[1:]), clip], strict=True):
        if nxt <= end:
            continue
        due = voice_deadline(end, keys, limit)
        if punch_at is not None and abs(nxt - punch_at) <= 0.5:
            due += PRE_PUNCH_PAUSE_SEC
        if nxt > due + 1e-6:
            out.append((round(end, 2), round(nxt, 2)))
    return out
