"""Platform subtitle tracks from the #21 ingest bundle: which to use, and quality checks before replacing ASR.

Policy (docs/decisions/subtitle-approach.md): an uploaded (manual) track in the spoken language is used as the
source text when every check passes. Automatic tracks are a last resort when ASR fails on every device.
Auto-translated tracks are never used. Manual tracks in other languages are kept as references for #8.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from lss.asr.core import detect_script

ALIASES = {"iw": "he", "in": "id", "jw": "jv", "ji": "yi", "fil": "tl", "mo": "ro"}
EXPECTED_SCRIPT = {
    "ja": {"Jpan", "Hani"}, "zh": {"Hani"}, "yue": {"Hani"}, "ko": {"Hang"}, "ru": {"Cyrl"}, "uk": {"Cyrl"},
    "be": {"Cyrl"}, "bg": {"Cyrl"}, "mk": {"Cyrl"}, "kk": {"Cyrl"}, "ar": {"Arab"}, "fa": {"Arab"},
    "ur": {"Arab"}, "ps": {"Arab"}, "hi": {"Deva"}, "mr": {"Deva"}, "ne": {"Deva"}, "he": {"Hebr"},
    "yi": {"Hebr"}, "th": {"Thai"}, "el": {"Grek"},
    "en": {"Latn"}, "es": {"Latn"}, "fr": {"Latn"}, "de": {"Latn"}, "it": {"Latn"}, "pt": {"Latn"},
    "tr": {"Latn"}, "pl": {"Latn"}, "nl": {"Latn"}, "id": {"Latn"}, "vi": {"Latn"}, "sv": {"Latn"},
}  # fmt: skip
WIDE = {"ja", "zh", "yue", "ko"}

MIN_COVERAGE = 0.6
MAX_UNCOVERED_SEC = 20.0
MAX_ONSET_OFFSET_SEC = 2.0
MAX_CPS_WIDE, MAX_CPS = 25.0, 30.0
MAX_CUE_SEC = 15.0
MAX_TAG_SHARE = 0.5
_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|[♪♫#*]")


def normalize_lang(code: str | None) -> str | None:
    if not code:
        return None
    base = re.split(r"[-_]", code.strip().lower())[0]
    return ALIASES.get(base, base)


def choose_tracks(tracks: Iterable[dict], spoken_lang: str | None) -> tuple[list[dict], list[dict], list[dict]]:
    """Split the bundle's saved tracks into (manual in the spoken language, auto originals in the spoken
    language, manual in other languages). Bundle order is kept: it already ranks the preferred languages first."""
    manual, auto, refs = [], [], []
    for t in tracks or []:
        if not t.get("file"):
            continue
        lang = normalize_lang(t.get("lang"))
        if t.get("kind") == "manual":
            (manual if lang == spoken_lang else refs).append(t)
        elif t.get("kind") == "auto" and lang == spoken_lang:
            if str(t.get("lang", "")).endswith("-orig") or t.get("source_language"):
                auto.append(t)
    return manual, auto, refs


def _overlap(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    out, i, j = [], 0, 0
    a, b = sorted(a), sorted(b)
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _subtract(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Parts of intervals a not covered by intervals b."""
    out = []
    b = sorted(b)
    for s, e in sorted(a):
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            out.append((cur, e))
    return out


def check_track(
    cues: Sequence[dict], *, track_lang: str | None, spoken_lang: str | None, speech: Sequence[tuple[float, float]]
) -> list[str]:
    """Reasons the track must not replace ASR; an empty list means it passes."""
    if not cues:
        return ["empty: no cues in the track"]
    reasons = []
    lang = normalize_lang(track_lang)
    if lang != spoken_lang:
        reasons.append(f"language: track is {lang}, speech is {spoken_lang}")
    text = " ".join(c["text"] for c in cues)
    want = EXPECTED_SCRIPT.get(spoken_lang or "")
    got = detect_script(_TAGS.sub(" ", text))
    if want and got not in want:
        reasons.append(f"script: text is {got}, expected {'/'.join(sorted(want))}")

    spans = [(float(c["start"]), float(c["end"])) for c in cues]
    speech_total = sum(e - s for s, e in speech)
    if speech_total > 0:
        covered = sum(e - s for s, e in _overlap(spans, speech))
        if covered / speech_total < MIN_COVERAGE:
            reasons.append(f"coverage: cues cover {covered / speech_total:.0%} of speech (< {MIN_COVERAGE:.0%})")
        gaps = []  # uncovered speech, joined across pauses under 1 s
        for s, e in _subtract(speech, spans):
            if gaps and s - gaps[-1][1] < 1.0:
                gaps[-1] = (gaps[-1][0], e)
            else:
                gaps.append((s, e))
        longest = max((e - s for s, e in gaps), default=0.0)
        if longest > MAX_UNCOVERED_SEC:
            reasons.append(f"gap: {longest:.0f} s of speech without a cue (> {MAX_UNCOVERED_SEC:.0f} s)")
        onset = min(s for s, _ in speech)
        first = min(s for s, _ in spans)
        if abs(first - onset) > MAX_ONSET_OFFSET_SEC:
            reasons.append(f"timing: first cue at {first:.1f} s, speech starts at {onset:.1f} s")

    tag_only = sum(1 for c in cues if not _TAGS.sub("", c["text"]).strip())
    if tag_only / len(cues) > MAX_TAG_SHARE:
        reasons.append(f"sanity: {tag_only}/{len(cues)} cues are only music/sound tags")
    chars = sum(len(re.sub(r"\s", "", _TAGS.sub("", c["text"]))) for c in cues)
    dur = sum(max(0.0, e - s) for s, e in spans)
    limit = MAX_CPS_WIDE if spoken_lang in WIDE else MAX_CPS
    if dur > 0 and chars / dur > limit:
        reasons.append(f"sanity: {chars / dur:.0f} characters per second (> {limit:.0f})")
    longest_cue = max(e - s for s, e in spans)
    if longest_cue > MAX_CUE_SEC:
        reasons.append(f"sanity: a cue is {longest_cue:.0f} s long (longer than {MAX_CUE_SEC:.0f} s)")
    return reasons
