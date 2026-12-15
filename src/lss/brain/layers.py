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
MAX_VOICE_GAP_SEC = 4.0  # longest stretch without our voice or dialogue that matters (script v3)
PAUSE_BEFORE_PUNCH_SEC = 4.5  # a deliberate pause right before the punchline may be this long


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
    (`punch_at`, within 0.5 s) may last up to PAUSE_BEFORE_PUNCH_SEC (or `limit`, if longer): a deliberate pause."""
    out = []
    pause = max(limit, PAUSE_BEFORE_PUNCH_SEC)
    for a, b in free_windows(spans, 0.0, clip):
        if b - a > (pause if punch_at is not None and abs(b - punch_at) <= 0.5 else limit):
            out.append((round(a, 2), round(b, 2)))
    return out
