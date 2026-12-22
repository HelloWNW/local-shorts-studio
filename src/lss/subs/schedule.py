"""One schedule of every text on screen, made after TTS (review of build 4ec8934, 2026-12-16).

The script stage places its captions before the voice is recorded, the subs stage places the translation of the text
in the picture without knowing the voice, and the render used to lay them on top of each other. Here they are placed
together, with the recorded voice times. Boxed replacements stay on their own source track. In once mode the single
top caption follows the voice even while a subtitle is at the bottom. Otherwise, one free caption at a time:

1. the narration captions (they follow our voice; nothing moves them, they only end with the video),
2. what is said and the translation of the text in the picture, in time order: each from when it is said (or fully
   on screen), as long as it takes to read, in the free time next to the voice; a spoken line starts at most LAG_SEC
   after its speech and may stay up until the next one, a translation never longer than its original is on screen,
3. the script's own captions (inner voice, emphasis, reaction) in what is still free, moved at most SHIFT_SEC.

What is said is never dropped for reading time (review of build f4f2fb5). A spoken line with no room is, in this
order: merged with a neighbouring line of the same speaker, replaced by its shorter translation (`short`), shown
fast, given the time of a narration caption (not the opening line, and at last that too), shown however fast it
then is, and finally joined to the line before. The creator's text in the picture may take a narration caption's
time too, but not the opening line's. Our voice is still heard, its caption is hidden for that moment (report
`narration_hidden`); what was merged or shortened is reported (`merged`, `shortened`).

Readability is a rule, not a hope: at most `max_chars` per line (the line rules split a text), the comfortable
reading speed for speech and translations (FAST_CPS at most, and only when nothing else fits, with a note), at
least `min_sec` on screen, nothing after the end of the video, no empty text and no speaker label twice in a row.
What is left out is listed in the report. A line repeated with the same source text may be left out; one whose
source differs (a build-up with a changed last word) never is.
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
MERGE_GAP_SEC = 1.5  # lines of one speaker this close together may become one cue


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
    text: str, want: Span, limit: float, busy: Sequence[Span], rules: LineRules, fast: float, latest: float = 1e9
) -> tuple[float, float, bool] | None:
    """(start, end, hurried) for a text wanted at `want` that may stay up until `limit`: the first free stretch long
    enough to read it, as close to its start as possible; else the longest one in which it can still be read fast
    (`fast` 0: never). It starts no later than `latest`."""
    need = need_sec(text, rules)
    windows = [(a, b) for a, b in _free(busy, want[0], limit) if b - a >= rules.min_sec - 1e-6 and a <= latest + 1e-6]
    for a, b in windows:
        if b - a >= need - 1e-6:
            return a, min(b, max(want[1], a + need)), False
    usable = [(a, b) for a, b in windows if text_size(text) / (b - a) <= fast]
    if usable:
        a, b = max(usable, key=lambda w: w[1] - w[0])
        return a, b, True
    return None


def _key(text: object) -> str:
    """Text without case, spaces and punctuation: what makes two lines the same."""
    return "".join(c for c in clean_text(str(text or "")).casefold() if c.isalnum())


def _who(c: Mapping) -> tuple:
    """Who says a text, and its kind: the checked person (lss.brain.speakers), else the voice and label of older
    scripts."""
    if c.get("runs"):
        return ("runs", tuple((r.get("person"), r.get("text")) for r in c["runs"]), c.get("source"))
    if c.get("person"):
        return ("person", c["person"], c.get("source"))
    return ("voice", c.get("speaker") or "", c.get("voice"), c.get("source"))


def _repeat(c: Mapping, said: Sequence[Mapping]) -> bool:
    """The same text again right after, from the same speaker, said or written the same way: nothing new to read.
    Lines whose source differs are kept even if their translations came out alike."""
    return any(
        x["text"] == c["text"]
        and _who(x) == _who(c)
        and float(c["start"]) - x["end"] < SAME_TEXT_SEC
        and _key(x.get("source_text")) == _key(c.get("source_text"))
        for x in said
    )


def _join(a: Mapping, b: Mapping, rules: LineRules) -> dict:
    """Two spoken lines as one cue, from the first's start to the second's end (`speech_end`: the second's)."""

    def both(field: str) -> str:
        return rules.joiner.join(clean_text(str(x.get(field) or x["text"])) for x in (a, b))

    out = {**a, "text": both("text"), "end": float(b["end"]), "key": bool(a.get("key") or b.get("key")),
           "speech_end": b.get("speech_end", float(b["end"]))}  # fmt: skip
    out["source_text"] = rules.joiner.join(str(x.get("source_text") or "") for x in (a, b)).strip()
    if a.get("short") or b.get("short"):
        out["short"] = both("short")
    out["parts"] = [*(a.get("parts") or [a["text"]]), *(b.get("parts") or [b["text"]])]
    # A forced join of two people: each part keeps its own, so that each keeps its colour.
    runs = [*_runs(a), *_runs(b)]
    out.pop("runs", None)
    if len({r.get("person") for r in runs}) > 1:
        out.pop("person", None)
        out["runs"] = runs
    return out


def _runs(c: Mapping) -> list[dict]:
    if c.get("runs"):
        return [dict(r) for r in c["runs"]]
    short = {"short": clean_text(str(c["short"]))} if c.get("short") else {}
    return [{"person": c.get("person"), "text": clean_text(str(c["text"]))} | short]


def _shorter(c: Mapping, text: str) -> dict:
    """`c` with its shorter translation."""
    out = {**c, "text": text, "full": c["text"]}
    if c.get("runs"):
        out["runs"] = [{**r, "text": r.get("short") or r["text"]} for r in c["runs"]]
    return out


def _neighbours(a: Mapping, b: Mapping) -> bool:
    same = not (a.get("runs") or b.get("runs")) and _who(a) == _who(b)
    return same and float(b["start"]) - float(a.get("speech_end", a["end"])) <= MERGE_GAP_SEC


def _place_speech(speech, voice, kept, rules, fast, end, report, leave) -> tuple[list[dict], list[dict]]:
    """(spoken lines and translations placed in time order, the narration captions still shown)."""
    todo = []
    for c in sorted(speech, key=lambda c: (float(c["start"]), float(c["end"]))):
        if text := clean_text(str(c.get("text") or "")):
            todo.append({**c, "text": text, "speech_end": float(c["end"])})
    said: list[dict] = []
    voice = list(voice)

    def next_speech(after: int) -> float:
        return next((float(x["start"]) for x in todo[after:] if x.get("source") != "overlay"), end)

    def fit(c, others, busy_voice, speed, upto) -> tuple[float, float, bool] | None:
        # A line that takes a narration caption's time stays only as long as it takes to read it, not for all of
        # its speech: as few of our captions as possible give way.
        a = float(c["start"])
        b = float(c["end"]) if len(busy_voice) == len(voice) else a
        limit = min(end, max(c["speech_end"] + LAG_SEC, upto))
        busy = [*map(_span, busy_voice), *map(_span, others)]
        return _place(c["text"], (a, b), limit, busy, rules, speed, c["speech_end"] + LAG_SEC)

    def put(c, got, others) -> None:
        nonlocal voice
        s, e, hurried = got
        hidden = [x for x in voice if min(x["end"], e) - max(x["start"], s) > 0.05]
        voice = [x for x in voice if not any(x is h for h in hidden)]
        report["narration_hidden"] += [{"start": round(x["start"], 2), "text": x["text"]} for x in hidden]
        if hurried:
            kind = "overlay" if c.get("source") == "overlay" else "dialogue"
            report["fast"].append({"kind": kind, "start": round(s, 2), "cps": round(text_size(c["text"]) / (e - s), 1)})
        said[:] = [*others, {**c, "start": round(s, 3), "end": round(e, 3)}]

    def ladder(c, i: int, used: int) -> int | None:
        """Place a spoken line that already holds `used` following lines; how many it holds then, None if it can't."""
        upto = next_speech(i + used + 1)
        short = clean_text(str(c.get("short") or ""))
        short = _shorter(c, short) if short and text_size(short) < text_size(c["text"]) else None
        prev = said[-1] if said and said[-1].get("source") != "overlay" else None
        nxt = todo[i + used + 1] if i + used + 1 < len(todo) else None
        nxt = nxt if nxt and nxt.get("source") != "overlay" else None
        # 1. as it is, or with its neighbour, or shorter: at a comfortable speed, next to our captions.
        if got := fit(c, said, voice, 0.0, upto):
            put(c, got, said)
            return used
        if prev and _neighbours(prev, c):
            both = _join(prev, c, rules)
            if got := fit(both, said[:-1], voice, 0.0, upto):
                put(both, got, said[:-1])
                return used
        if nxt and _neighbours(c, nxt):
            both = _join(c, nxt, rules)
            if got := fit(both, said, voice, 0.0, next_speech(i + used + 2)):
                put(both, got, said)
                return used + 1
        if short and (got := fit(short, said, voice, 0.0, upto)):
            put(short, got, said)
            return used
        # 2. shown fast; 3. our captions give way, the opening line last.
        texts = [x for x in (c, short) if x]
        for busy_voice, speed in ((voice, fast), ([x for x in voice if x in kept], fast), ([], fast)):
            for x in texts:
                if got := fit(x, said, busy_voice, speed, upto):
                    put(x, got, said)
                    return used
        # 4. earlier texts stay only as long as it takes to read them, and this one is shown however fast it is.
        squeezed = [{**x, "end": round(min(x["end"], x["start"] + need_sec(x["text"], rules)), 3)} for x in said]
        last = short or c
        if got := fit(last, squeezed, [], 1e9, upto):
            put(last, got, squeezed)
            return used
        return None

    def spoken(c, i: int) -> int:
        """Place a spoken line; returns how many of the following lines went into it."""
        used = 0
        while True:
            if (done := ladder(c, i, used)) is not None:
                return done
            nxt = todo[i + used + 1] if i + used + 1 < len(todo) else None
            if not nxt or nxt.get("source") == "overlay":
                break
            c, used = _join(c, nxt, rules), used + 1  # no free moment at all: it goes with the next line
        before = next((k for k in reversed(range(len(said))) if said[k].get("source") != "overlay"), None)
        if before is not None:  # ... or, at the end of the video, with the line before
            prev = said[before]
            both = _join(prev, c, rules)
            both["end"] = max(prev["end"], min(end, float(c["end"])))
            hurried = text_size(both["text"]) / (both["end"] - prev["start"]) > fast
            put(both, (prev["start"], both["end"], hurried), [x for x in said if x is not prev])
            return used
        # A lone line in the last fraction of a second still belongs on screen. Report the speed rather
        # than silently losing the punchline or revealing it before it was said.
        put(c, (float(c["start"]), end, True), said)
        return used

    i = 0
    while i < len(todo):
        c = todo[i]
        kind = "overlay" if c.get("source") == "overlay" else "dialogue"
        a = float(c["start"])
        if _repeat(c, said):
            leave(c, kind, "duplicate")
        elif a >= end:
            leave(c, kind, "after the end of the video")
        elif kind == "dialogue":
            i += spoken(c, i)
        else:
            limit = min(end, float(c.get("limit") or c["end"]))
            busy = [*map(_span, voice), *map(_span, said)]
            got = _place(c["text"], _span(c), limit, busy, rules, fast)
            # The creator's text takes the time of a narration caption, not of the opening line.
            got = got or _place(c["text"], _span(c), limit, [*map(_span, kept), *map(_span, said)], rules, fast)
            if got:
                put(c, got, said)
            else:
                leave(c, kind, "no time to read it")
        i += 1

    for c in said:
        if c.get("parts"):
            report["merged"].append({"start": round(c["start"], 2), "text": c["text"], "parts": c["parts"]})
        if c.get("full"):
            report["shortened"].append({"start": round(c["start"], 2), "from": c["full"], "to": c["text"]})
    return said, voice


def schedule(
    narration: Sequence[Mapping],
    speech: Sequence[Mapping],
    captions: Sequence[Mapping],
    lang: str,
    end: float,
    *,
    once: bool = False,
) -> tuple[list[dict], list[dict], dict]:
    """(dialogue pieces, caption pieces with the narration, report); every piece has at most two lines of
    `max_chars`.

    `narration`: the narration captions, in step with the recorded voice. `speech`: what is said (script dialogue or
    subtitles: {start, end, text, speaker?, key?}) and the translations of the text in the picture (whole texts with
    `source: "overlay"` and `limit`: until when the original is there, lss.subs.burned.overlay_texts). A spoken
    line may bring `short`, a shorter translation for when the full one has no room, and `source_text`.
    `captions`: the script's other captions. `end`: the end of the video, hold included."""
    rules = rules_for(lang)
    fast = _fast(lang, rules)
    report: dict = {
        "left_out": [], "fast": [], "merged": [], "shortened": [], "narration_hidden": [], "warnings": []
    }  # fmt: skip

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

    # A replacement belongs to a physical box. Waiting for the narrator would miss the source or reveal
    # the next state too soon. It competes only with another replacement at the same place and time.
    dialogue, replacements = [], []
    for c in speech:
        if not c.get("boxes"):
            dialogue.append(c)
            continue
        if c.get("locked") or c.get("fixed"):  # `fixed` is still laid out by the line rules (split)
            a, b = max(0.0, float(c["start"])), min(end, float(c["end"]))
            if b > a:
                replacements.append({**c, "start": a, "end": b})
                if text_size(c["text"]) / (b - a) > fast:
                    report["fast"].append(
                        {"kind": "overlay", "start": a, "cps": round(text_size(c["text"]) / (b - a), 1)}
                    )
            else:
                leave(c, "overlay", "no picture time")
            continue
        limit = min(end, float(c["limit"]))
        got = _place(c["text"], _span(c), limit, [], rules, fast)
        if not got:
            leave(c, "overlay", "no time to read it")
            continue
        a, b, hurried = got
        if hurried:
            report["fast"].append({"kind": "overlay", "start": a, "cps": round(text_size(c["text"]) / (b - a), 1)})
        replacements.append({**c, "start": a, "end": b})
    said, remaining = _place_speech(dialogue, [] if once else voice, kept, rules, fast, end, report, leave)
    if once:
        captions = ()
    else:
        voice = remaining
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

    n_dialogue = sum(x["kind"] == "dialogue" and x["why"] != "duplicate" for x in report["left_out"])
    if n_dialogue:
        report["warnings"].append(f"{n_dialogue} dialogue subtitle(s) not shown: no free time to read them")
    if report["fast"]:
        report["warnings"].append(f"{len(report['fast'])} subtitle(s) shown faster than a comfortable reading speed")
    return (
        split([*said, *replacements], rules),
        sorted([*voice, *split(placed, rules)], key=lambda c: c["start"]),
        report,
    )


def split(items: Sequence[Mapping], rules: LineRules) -> list[dict]:
    """Each text laid out by the line rules (a long text becomes several in a row, each piece's time in proportion
    to its length). A speaker's label is shown on the first piece and not again for the same speaker right after
    (`continued`)."""
    out: list[dict] = []
    last: tuple[str, float] = ("", -1.0)
    for c in sorted(items, key=lambda c: c["start"]):
        start, end = _span(c)
        if c.get("locked"):
            out.append(dict(c))
            continue
        pieces = split_text(str(c["text"]), rules)
        size, done = sum(map(len, pieces)), 0
        speaker = str(c.get("speaker") or "")
        owners = [r.get("person") for r in c.get("runs") or [] for x in r["text"] if not x.isspace()]
        seen = 0
        for p in pieces:
            a, b = (start + (end - start) * k / size for k in (done, done + len(p)))
            done += len(p)
            piece = {k: v for k, v in c.items() if k not in ("limit", "key", "short", "full", "parts", "speech_end")}
            piece.update(start=round(a, 3), end=round(b, 3), text=p)
            if owners:
                count = sum(not x.isspace() for x in p)
                _share(piece, p, owners[seen : seen + count])
                seen += count
            if speaker and last[0] == speaker and a - last[1] <= LABEL_GAP_SEC:
                piece["continued"] = True
            if speaker:
                last = (speaker, b)
            out.append(piece)
    return out


def _share(piece: dict, text: str, owners: Sequence[str | None]) -> None:
    """Give a piece of a cue two people share its own person, or runs when both are still in it."""
    piece.pop("runs", None)
    runs: list[dict] = []
    left = iter(owners)
    for c in text:
        who = runs[-1]["person"] if c.isspace() and runs else next(left, None)
        if runs and runs[-1]["person"] == who:
            runs[-1]["text"] += c
        else:
            runs.append({"person": who, "text": c})
    if len(runs) == 1:
        piece["person"] = runs[0]["person"]
    elif runs:
        piece["runs"] = [{**r, "text": r["text"].strip()} for r in runs]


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
