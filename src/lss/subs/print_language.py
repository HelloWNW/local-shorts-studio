"""Whether the printed subtitles of a clip are in another language than its speech (a reel dubbed or captioned in
one language over speech in another). The decision is taken once per clip, before the printed text is paired with the
speech; in that case the print is translated and the speech is ignored (`lss.subs.stage`).

The evidence is grammar words of a few languages in the printed text. Script, confidence, failed matches, names and
numbers say nothing. Pure functions, no model.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence

from lss.asr.platform import normalize_lang
from lss.subs.burned import plan
from lss.subs.place import group_captions
from lss.subs.restore import Sentence, View, speech_eligible, views_of

SPEECH_SHARE = 0.85  # of the sentence time of the clip in one language
VOTE_SHARE = 0.80  # of all cast votes for one other language
MIN_READINGS = 3  # distinct readings that vote for it
MIN_MARKERS = 4  # distinct grammar words among them
TITLE_COVER = 0.60  # of the clip, for a title to speak alone
SUBSTRING = ("ja", "zh", "ko")  # no spaces between words: a marker is found inside a run of letters
SHARED_HAN = frozenset("的是了我在不有")  # Chinese markers that Japanese words are written with too (現在, 目的)

_LISTS = {
    "en": "the and you your with what how when are we this that have they would could she his than for from who "
    "where my might",
    "it": "che sono gli della delle anche questo questa come quando perché voglio siamo nella posso",
    "es": "los las estoy quiero cuando cómo tienes dónde porque también pero está esto",
    "fr": "je vous nous suis avec dans pour cette quand pourquoi est les pas mon votre",
    "de": "ich du wir und ist das nicht mit wie wenn auch haben für sind",
    "pt": "não você estou isso minha tenho uma muito também então onde com mais",
    "ja": "です ます した ない する から って いる った この",
    "zh": "的 是 了 我 你 这 们 在 不 有",
    "ko": "은 는 을 를 에서 하고 있어 입니다 어요 해요",
}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


_SEEN = Counter(m for words in _LISTS.values() for m in {*_norm(words).split()})
PROFILES = {
    lang: frozenset(m for m in _norm(words).split() if _SEEN[m] == 1)  # a marker of two languages says neither
    for lang, words in _LISTS.items()
}


def _tokens(text: str) -> tuple[str, ...]:
    """The runs of letters of a text."""
    return tuple(re.findall(r"[^\W\d_]+", _norm(text)))


def _hits(tokens: Sequence[str]) -> dict[str, set[str]]:
    """The markers found, by language; only languages with at least one."""
    words = set(tokens)
    out = {}
    for lang, markers in PROFILES.items():
        if lang in SUBSTRING:
            found = {m for m in markers if any(m in t for t in tokens)}
        else:
            found = markers & words
        if found:
            out[lang] = set(found)
    return out


def profile_of(text: str) -> str | None:
    """The one language whose markers the text has, else None."""
    hits = _hits(_tokens(text))
    return next(iter(hits)) if len(hits) == 1 else None


def row_langs(entries: Sequence[Mapping]) -> dict:
    """The language the OCR itself states per row id (`lss.subs.burned.plan` without a speech language)."""
    return {e.get("id"): normalize_lang(e.get("source_lang")) for e in entries if e.get("source_lang")}


def _vote(view: View, explicit: Mapping) -> tuple[str, set[str]] | None:
    """(language, markers) of a reading that has the markers of exactly one language and no row that says another."""
    hits = _hits(_tokens(view.text))
    if len(hits) != 1:
        return None
    lang, found = next(iter(hits.items()))
    if any(explicit.get(i) not in (None, lang) for i in view.ids):
        return None
    return lang, found


def _speech_language(sentences: Sequence[Sentence]) -> str | None:
    """The language of at least SPEECH_SHARE of the sentence time; time of unknown language counts against it."""
    seconds: Counter = Counter()
    for s in sentences:
        seconds[normalize_lang(s.lang)] += max(0.0, s.end - s.start)
    total = sum(seconds.values())
    known = [(sec, lang) for lang, sec in seconds.items() if lang]
    if not total or not known:
        return None
    sec, lang = max(known)
    return lang if sec >= SPEECH_SHARE * total - 1e-9 else None


def _overlaps(view: View, sentences: Sequence[Sentence]) -> bool:
    return any(min(view.end, s.end) > max(view.start, s.start) for s in sentences)


def _japanese_as_chinese(lang: str, speech: str, markers: set[str]) -> bool:
    """Han-only Japanese captions read as Chinese: shared characters alone are no evidence against Japanese speech."""
    return speech == "ja" and lang == "zh" and markers <= SHARED_HAN


def _by_subtitles(views: Sequence[View], spoken: Sequence[Sentence], speech: str, explicit: Mapping) -> dict | None:
    votes: Counter = Counter()
    markers: dict[str, set[str]] = {}
    counted: set[tuple[str, ...]] = set()
    for v in views:
        if not _overlaps(v, spoken):
            continue
        tokens = _tokens(v.text)
        if tokens in counted or not (found := _vote(v, explicit)):
            continue
        counted.add(tokens)
        votes[found[0]] += 1
        markers.setdefault(found[0], set()).update(found[1])
    if not votes:
        return None
    lang, n = votes.most_common(1)[0]
    if lang == speech or n < MIN_READINGS or len(markers[lang]) < MIN_MARKERS or n < VOTE_SHARE * votes.total() - 1e-9:
        return None
    if _japanese_as_chinese(lang, speech, markers[lang]):
        return None
    return {"lang": lang, "basis": "subtitles", "votes": dict(votes), "markers": len(markers[lang])}


def _by_title(
    views: Sequence[View], spoken: Sequence[Sentence], speech: str, explicit: Mapping, clip_sec: float
) -> dict | None:
    """A title that alone says the language. Titles are never pooled; two that disagree say nothing."""
    found: dict[str, int] = {}
    for v in views:
        if v.kind != "title" or min(v.end, clip_sec) - max(v.start, 0.0) < TITLE_COVER * clip_sec - 1e-9:
            continue
        got = _vote(v, explicit) if _overlaps(v, spoken) else None
        if got and got[0] != speech and len(got[1]) >= MIN_MARKERS and not _japanese_as_chinese(got[0], speech, got[1]):
            found[got[0]] = max(found.get(got[0], 0), len(got[1]))
    if len(found) != 1:
        return None
    lang, n = next(iter(found.items()))
    return {"lang": lang, "basis": "title", "votes": {lang: 1}, "markers": n}


def decide(transcript: Mapping, sentences: Sequence[Sentence], ocr: Mapping | None, clip_sec: float) -> dict | None:
    """`{lang, speech_lang, basis, votes, markers}` when the print of the clip is in another language than its speech,
    else None (no evidence, weak or mixed: everything stays as it is). `sentences` are those of the clip; `ocr` is
    read on its own, without the speech language, which would label every Latin row with it."""
    if not transcript.get("sentences") or not transcript.get("words") or not sentences:
        return None
    speech = _speech_language(sentences)
    if not speech:
        return None
    base = plan(ocr, "", None)
    for n, e in enumerate(base):
        if e.get("id") is None:
            e["id"] = f"x{n}"
    explicit = row_langs(base)
    views = views_of(group_captions(base))
    spoken = [s for s in sentences if normalize_lang(s.lang) == speech]
    subtitles = [v for v in views if speech_eligible(v.kind, v.text)]
    if subtitles:
        got = _by_subtitles(subtitles, spoken, speech, explicit)
    else:
        got = _by_title(views, spoken, speech, explicit, clip_sec)
    return {**got, "speech_lang": speech} if got else None
