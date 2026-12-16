"""One schedule of every text on screen, made after TTS (review of build 4ec8934, 2026-12-16).

The script stage places its captions before the voice is recorded, the subs stage places the translation of the text
in the picture without knowing the voice, and the render used to lay them on top of each other. Here they are placed
together, with the recorded voice times, one text layer at a time:

1. the narration captions (they follow our voice; nothing moves them, they only end with the video),
2. what is said and the translation of the text in the picture, in time order: each from when it is said (or fully
   on screen), as long as it takes to read, in the free time next to the voice; a spoken line may stay up to LAG_SEC
   after the speech, a translation never longer than its original is on screen,
3. the script's own captions (inner voice, emphasis, reaction) in what is still free, moved at most SHIFT_SEC.

Text the viewer needs to follow the video (the creator's text in the picture, speech marked `key`) that finds no
free time takes the time of a narration caption instead (not of the opening line): our voice is still heard, its
text is hidden for that moment (report `narration_hidden`).

Readability is a rule, not a hope: at most `max_chars` per line (the line rules split a text), the comfortable
reading speed for speech and translations (FAST_CPS at most, and only when nothing else fits, with a note), at
least `min_sec` on screen, nothing after the end of the video, no empty text and no speaker label twice in a row.
What is left out is listed in the report; speech marked `key` (it carries the story) that is left out is a warning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from lss.subs.lines import LineRules, clean_text, reading_sec, rules_for, split_text, text_size

Span = tuple[float, float]

LAG_SEC = 1.0  # a spoken line's text may stay up this long after the speech
SHIFT_SEC = 1.5  # how far a caption of the script may move to find a free moment
FAST_CPS = {"ja": 12.0, "en": 22.0}  # faster than this can't be read at all
MIN_NARRATION_SEC = 0.25  # a narration chunk follows the voice; shorter than this at the end of the video: gone
SAME_TEXT_SEC = 2.0  # the same text again within this time is a duplicate
LABEL_GAP_SEC = 0.3  # a piece of the same speaker this soon after the last one needs no new label


def _span(c: Mapping) -> Span:
    return float(c["start"]), float(c["end"])


def _merge(spans: Sequence[Span]) -> list[Span]:
    out: list[Span] = []
    for s, e in sorted(x for x in spans if x[1] > x[0]):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _free(busy: Sequence[Span], start: float, end: float) -> list[Span]:
    """The parts of [start, end] that no span of `busy` covers."""
    out, t = [], start
    for s, e in _merge(busy):
        if s > t:
            out.append((t, min(s, end)))
        t = max(t, e)
        if t >= end:
            break
    if t < end:
        out.append((t, end))
    return [(a, b) for a, b in out if b > a]


def _fast(lang: str, rules: LineRules) -> float:
    return FAST_CPS.get(lang, rules.chars_per_sec * 1.5)


def need_sec(text: str, rules: LineRules) -> float:
    """How long a text must stay up: its reading time, and so long that each piece the line rules make of it (its
    time in proportion to its length) is up for `min_sec`."""
    pieces = split_text(text, rules) or [text]
    shortest = min(len(p) for p in pieces) or 1
    return max(reading_sec(text, rules), rules.min_sec * sum(map(len, pieces)) / shortest)


def _place(
    text: str, want: Span, limit: float, busy: Sequence[Span], rules: LineRules, fast: float
) -> tuple[float, float, bool] | None:
    """(start, end, hurried) for a text wanted at `want` that may stay up until `limit`: the first free stretch long
    enough to read it, as close to its start as possible; else the longest one in which it can still be read fast."""
    need = need_sec(text, rules)
    windows = [(a, b) for a, b in _free(busy, want[0], limit) if b - a >= rules.min_sec - 1e-6]
    for a, b in windows:
        if b - a >= need - 1e-6:
            return a, min(b, max(want[1], a + need)), False
    usable = [(a, b) for a, b in windows if text_size(text) / (b - a) <= fast]
    if usable:
        a, b = max(usable, key=lambda w: w[1] - w[0])
        return a, b, True
    return None


def schedule(
    narration: Sequence[Mapping],
    speech: Sequence[Mapping],
    captions: Sequence[Mapping],
    lang: str,
    end: float,
) -> tuple[list[dict], list[dict], dict]:
    """(dialogue pieces, caption pieces with the narration, report); every piece has at most two lines of
    `max_chars`.

    `narration`: the narration captions, in step with the recorded voice. `speech`: what is said (script dialogue or
    subtitles: {start, end, text, speaker?, key?}) and the translations of the text in the picture (whole texts with
    `source: "overlay"` and `limit`: until when the original is there, lss.subs.burned.overlay_texts).
    `captions`: the script's other captions. `end`: the end of the video, hold included."""
    rules = rules_for(lang)
    fast = _fast(lang, rules)
    report: dict = {"left_out": [], "fast": [], "warnings": []}

    def leave(c: Mapping, kind: str, why: str) -> None:
        report["left_out"].append(
            {"kind": kind, "start": round(float(c["start"]), 2), "text": clean_text(str(c["text"])), "why": why}
        )

    voice: list[dict] = []
    for c in narration:
        a, b = _span(c)
        if clean_text(str(c.get("text") or "")) and a < end - MIN_NARRATION_SEC:
            voice.append({**c, "start": round(a, 3), "end": round(min(b, end), 3)})
    # The opening line (the hook) and narration without a line number always keep their text on screen.
    opening = min((c["line"] for c in voice if c.get("line") is not None), default=None)
    kept = [c for c in voice if c.get("line") is None or c["line"] == opening]
    report["narration_hidden"] = []

    said: list[dict] = []
    for c in sorted(speech, key=lambda c: (float(c["start"]), float(c["end"]))):
        text = clean_text(str(c.get("text") or ""))
        kind = "overlay" if c.get("source") == "overlay" else "dialogue"
        if not text:
            continue
        if any(x["text"] == text and float(c["start"]) - x["end"] < SAME_TEXT_SEC for x in said):
            leave(c, kind, "duplicate")
            continue
        a, b = _span(c)
        limit = min(end, float(c.get("limit") or b) if kind == "overlay" else b + LAG_SEC)
        taken = [_span(x) for x in said]
        got = _place(text, (a, b), limit, [*map(_span, voice), *taken], rules, fast) if a < end else None
        if got is None and a < end and (kind == "overlay" or c.get("key")):
            # Text the viewer needs to follow the video (the creator's text, speech that carries the story) takes
            # the time of a narration caption, not of the opening line; our voice is still heard.
            got = _place(text, (a, b), limit, [*map(_span, kept), *taken], rules, fast)
            if got is not None:
                s0, e0 = got[0], got[1]
                hidden = [x for x in voice if min(x["end"], e0) - max(x["start"], s0) > 0.05]
                voice = [x for x in voice if not any(x is h for h in hidden)]
                report["narration_hidden"] += [{"start": round(x["start"], 2), "text": x["text"]} for x in hidden]
        if got is None:
            leave(c, kind, "no time to read it" if a < end else "after the end of the video")
            if c.get("key"):
                report["warnings"].append(f"key dialogue not shown at {a:.1f} s (no time to read it): {text}")
            continue
        s, e, hurried = got
        if hurried:
            report["fast"].append({"kind": kind, "start": round(s, 2), "cps": round(text_size(text) / (e - s), 1)})
        said.append({**c, "text": text, "start": round(s, 3), "end": round(e, 3)})
    busy = _merge([*map(_span, voice), *map(_span, said)])

    placed: list[dict] = []
    for c in sorted(captions, key=lambda c: float(c["start"])):
        text = clean_text(str(c.get("text") or ""))
        if not text:
            continue
        need = need_sec(text, rules)
        want, length = float(c["start"]), max(float(c["end"]) - float(c["start"]), need)
        best = None
        for a, b in _free(busy, 0.0, end):
            if b - a < need - 1e-6:
                continue
            shown = min(length, b - a)
            at = min(max(want, a), b - shown)
            if abs(at - want) <= SHIFT_SEC and (best is None or abs(at - want) < abs(best[0] - want)):
                best = (at, shown)
        if best is None:
            leave(c, str(c.get("kind") or "caption"), "no free moment next to its time")
            continue
        at, shown = best
        placed.append({**c, "text": text, "start": round(at, 3), "end": round(at + shown, 3)})
        busy = _merge([*busy, (at, at + shown)])

    n_dialogue = sum(x["kind"] == "dialogue" for x in report["left_out"])
    if n_dialogue:
        report["warnings"].append(f"{n_dialogue} dialogue subtitle(s) not shown: no free time to read them")
    if report["fast"]:
        report["warnings"].append(f"{len(report['fast'])} subtitle(s) shown faster than a comfortable reading speed")
    return split(said, rules), sorted([*voice, *split(placed, rules)], key=lambda c: c["start"]), report


def split(items: Sequence[Mapping], rules: LineRules) -> list[dict]:
    """Each text laid out by the line rules (a long text becomes several in a row, each piece's time in proportion
    to its length). A speaker's label is shown on the first piece and not again for the same speaker right after
    (`continued`)."""
    out: list[dict] = []
    last: tuple[str, float] = ("", -1.0)
    for c in sorted(items, key=lambda c: c["start"]):
        start, end = _span(c)
        pieces = split_text(str(c["text"]), rules)
        size, done = sum(map(len, pieces)), 0
        speaker = str(c.get("speaker") or "")
        for p in pieces:
            a, b = (start + (end - start) * k / size for k in (done, done + len(p)))
            done += len(p)
            piece = {k: v for k, v in c.items() if k not in ("limit", "key")}
            piece.update(start=round(a, 3), end=round(b, 3), text=p)
            if speaker and last[0] == speaker and a - last[1] <= LABEL_GAP_SEC:
                piece["continued"] = True
            if speaker:
                last = (speaker, b)
            out.append(piece)
    return out


def problems(pieces: Sequence[Mapping], lang: str, end: float) -> list[str]:
    """What breaks the readability rules in texts as shown (split pieces): no text, a line over `max_chars`, after
    the end of the video, up too briefly to see, or speech / a translation faster than FAST_CPS."""
    rules = rules_for(lang)
    fast = _fast(lang, rules)
    out = []
    for c in pieces:
        a, b = _span(c)
        text = str(c.get("text") or "")
        kind = "overlay" if c.get("source") == "overlay" else str(c.get("kind") or "dialogue")
        if not clean_text(text):
            out.append(f"{kind} at {a:.2f} s has no text")
            continue
        if b > end + 1e-3:
            out.append(f"{kind} at {a:.2f} s ends after the video ({b:.2f} > {end:.2f} s)")
        if any(len(x) > rules.max_chars for x in text.split("\n")):
            out.append(f"{kind} at {a:.2f} s has a line over {rules.max_chars} characters")
        if kind != "narration":
            if b - a < rules.min_sec - 0.05:
                out.append(f"{kind} at {a:.2f} s is up for {b - a:.2f} s only")
            elif kind in ("dialogue", "overlay") and text_size(text) / (b - a) > fast + 1e-6:
                out.append(f"{kind} at {a:.2f} s reads at {text_size(text) / (b - a):.1f} chars/s")
    return out
