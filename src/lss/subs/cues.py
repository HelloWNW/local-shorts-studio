"""Source text in clip time (translation units) and target-language cues timed from it."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field

from lss.subs.lines import LineRules, clean_text, is_spoken, split_text, unwrap

MAX_UNIT_SEC = 12.0  # a longer sentence is translated in pieces, cut at ASR cue boundaries
MIN_OVERLAP_SEC = 0.3  # a cue without word times must overlap the clip by this much


@dataclass(frozen=True)
class Unit:
    """One sentence (or ASR cue) inside the clip. `words` are in clip time; empty when ASR gave none."""

    start: float
    end: float
    text: str
    lang: str | None = None
    words: list[dict] = field(default_factory=list)
    voice: str | None = None  # which voice says it (lss.asr.voices)
    kind: str = "speech"  # speech | matched_speech (speech completed with a printed subtitle) | caption
    context: str | None = None  # the whole sentence when this unit is one display piece of it

    def time_at(self, fraction: float) -> float:
        """Time when `fraction` of the source text has been spoken. Follows word times, so pauses are kept."""
        if not self.words:
            return self.start + (self.end - self.start) * fraction
        done, total = [0], 0
        for w in self.words:
            total += max(1, len(w["word"].strip()))
            done.append(total)
        x = min(max(fraction, 0.0), 1.0) * total
        k = min(bisect_right(done, x) - 1, len(self.words) - 1)
        w = self.words[k]
        return w["start"] + (w["end"] - w["start"]) * (x - done[k]) / (done[k + 1] - done[k])

    def text_between(self, start: float, end: float) -> str:
        if not self.words:
            return self.text
        return "".join(w["word"] for w in self.words if start <= (w["start"] + w["end"]) / 2 < end).strip()


def _r(x: float) -> float:
    return round(x, 3)


def units_in_clip(transcript: dict, clip_start: float, clip_end: float) -> list[Unit]:
    """Sentences inside [clip_start, clip_end), shifted so the clip starts at 0. Falls back to the cues when the
    transcript has no word times. Words are kept when their midpoint is in the clip, so a cut never shows text
    that is not heard."""
    if transcript.get("speechless"):
        return []
    default_lang = transcript.get("language")
    words = transcript.get("words") or []
    sentences = transcript.get("sentences") or []
    cues = transcript.get("cues") or transcript.get("segments") or []
    units: list[Unit] = []
    if words and sentences and all(s.get("words") for s in sentences):
        cuts = {c["words"][0] for c in cues if c.get("words")}
        for s in sentences:
            i, j = s["words"]
            bounds = [i, j]
            if words[j - 1]["end"] - words[i]["start"] > MAX_UNIT_SEC:
                bounds = [i, *sorted(c for c in cuts if i < c < j), j]
            for a, b in zip(bounds, bounds[1:], strict=False):
                inside = [
                    {
                        "word": w["word"],
                        "start": max(0.0, w["start"] - clip_start),
                        "end": min(clip_end, w["end"]) - clip_start,
                    }
                    for w in words[a:b]
                    if clip_start <= (w["start"] + w["end"]) / 2 < clip_end
                ]
                text = clean_text("".join(w["word"] for w in inside))
                if is_spoken(text):
                    lang = s.get("language") or default_lang
                    units.append(Unit(inside[0]["start"], inside[-1]["end"], text, lang, inside, s.get("voice")))
        return units
    for c in cues:
        start, end = max(c["start"], clip_start), min(c["end"], clip_end)
        text = clean_text(c["text"])
        if is_spoken(text) and end - start >= min(MIN_OVERLAP_SEC, c["end"] - c["start"]):
            units.append(Unit(start - clip_start, end - clip_start, text, default_lang, voice=c.get("voice")))
    return units


def build_cues(units: Sequence[Unit], texts: Sequence[str], rules: LineRules, clip_sec: float) -> list[dict]:
    """Target-language cues: split every text by the line rules and time the pieces along the source words."""
    out: list[dict] = []
    for unit, text in zip(units, texts, strict=True):
        pieces = split_text(text, rules)
        total = sum(len(p) for p in pieces)
        done = 0
        for p in pieces:
            start, end = unit.time_at(done / total), unit.time_at((done + len(p)) / total)
            done += len(p)
            if end - start > rules.max_sec and "\n" in p:  # slow speech: show the lines one after the other
                a, b = p.split("\n", 1)
                mid = start + (end - start) * len(a) / len(a + b)
                spans = [(start, mid, a), (mid, end, b)]
            else:
                spans = [(start, end, p)]
            for s, e, t in spans:
                voice = {"voice": unit.voice} if unit.voice else {}
                out.append(
                    {"start": s, "end": e, "text": t, "source_text": unit.text_between(s, e) or unit.text} | voice
                )
    return fit_times(out, rules, clip_sec)


def fit_times(cues: Sequence[dict], rules: LineRules, clip_sec: float) -> list[dict]:
    """No overlaps, at least min_sec on screen (use the free time around the cue, then merge, then borrow from a
    neighbour), at most max_sec."""
    cues = [dict(c) for c in sorted(cues, key=lambda c: c["start"])]
    for c in cues:
        c["start"], c["end"] = max(0.0, c["start"]), min(clip_sec, c["end"])
    for a, b in zip(cues, cues[1:], strict=False):
        a["end"] = min(a["end"], b["start"])
    i = 0
    while i < len(cues):
        c = cues[i]
        prev_end = cues[i - 1]["end"] if i else 0.0
        next_start = cues[i + 1]["start"] if i + 1 < len(cues) else clip_sec
        if c["end"] - c["start"] < rules.min_sec:
            c["end"] = max(c["end"], min(next_start, c["start"] + rules.min_sec))
        if c["end"] - c["start"] < rules.min_sec:
            c["start"] = min(c["start"], max(prev_end, c["end"] - rules.min_sec))
        if c["end"] - c["start"] < rules.min_sec - 1e-6:
            at = _merge(cues, i, rules)
            if at is not None:
                i = at
                continue
            _borrow(cues, i, rules)
        i += 1
    for c in cues:
        c["end"] = min(c["end"], c["start"] + rules.max_sec)
        c["start"], c["end"] = _r(c["start"]), _r(c["end"])
    return [c for c in cues if c["end"] > c["start"]]


def _merge(cues: list[dict], i: int, rules: LineRules) -> int | None:
    """Merge cue i with the neighbour that gives the shorter cue, if the text still fits one cue."""
    options = []
    for a in (i - 1, i):
        if a < 0 or a + 1 >= len(cues):
            continue
        x, y = cues[a], cues[a + 1]
        if x.get("voice") != y.get("voice"):
            continue
        left, right = unwrap(x["text"], rules), unwrap(y["text"], rules)
        pieces = split_text(left + rules.joiner + right, rules)
        if len(pieces) == 1 and y["end"] - x["start"] <= rules.max_sec:
            options.append((y["end"] - x["start"], a, pieces[0]))
    if not options:
        return None
    _, a, text = min(options)
    x, y = cues[a], cues[a + 1]
    sources = [x["source_text"]] + ([y["source_text"]] if y["source_text"] != x["source_text"] else [])
    cues[a : a + 2] = [{**x, "end": y["end"], "text": text, "source_text": " ".join(sources)}]
    return a


def _borrow(cues: list[dict], i: int, rules: LineRules) -> None:
    c = cues[i]
    for n in (i + 1, i - 1):
        need = rules.min_sec - (c["end"] - c["start"])
        if need <= 0 or not 0 <= n < len(cues):
            continue
        other = cues[n]
        take = min(need, max(0.0, other["end"] - other["start"] - rules.min_sec))
        if n > i:
            other["start"] += take
            c["end"] = other["start"] if take else c["end"]
        else:
            other["end"] -= take
            c["start"] = other["end"] if take else c["start"]
