"""Sentences (translation units) and cues (display units) from word timestamps.

Rules: docs/decisions/subtitle-approach.md, "Segmentation". Whisper's own segments are not used: they can be
15-20 s long. Words keep Whisper's spacing (a leading space in space-delimited scripts, none in CJK), so text is
the plain concatenation of word strings.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

FINAL_MARKS = set(".?!。？！…‽؟۔।॥")
CLAUSE_MARKS = set(",、，;；:：،؛")
WIDE_LANGS = {"ja", "zh", "yue", "ko"}  # full-width glyphs: shorter lines
NO_SPACE_LANGS = {"ja", "zh", "yue", "th", "lo", "my", "km"}
MAX_WORD_SEC = 1.5  # Whisper stretches the last word before a pause or a noise over all of it
MIN_LOGPROB = -1.5  # mean word log-probability of a sentence: 196 spoken ones in 16 languages >= -1.0, cat sounds -3.8
CLOSING = "\"'”’)]）」』"


def _text(words: Sequence[dict], i: int, j: int) -> str:
    return "".join(w["word"] for w in words[i:j]).strip()


def _ends_with(word: str, marks: set[str]) -> bool:
    s = word.strip().rstrip(CLOSING)
    return bool(s) and s[-1] in marks


def cap_words(words: Sequence[dict]) -> list[dict]:
    """Words no longer than MAX_WORD_SEC, so a cue ends when the speech ends."""
    return [{**w, "end": round(min(w["end"], w["start"] + MAX_WORD_SEC), 3)} for w in words]


def unlikely(words: Sequence[dict]) -> str | None:
    """Why a sentence is probably not speech (Whisper writes text for animal sounds, music and noise), or None."""
    if not any(c.isalnum() for w in words for c in w["word"]):
        return "no words"
    logprob = sum(math.log(max(w.get("probability", 1.0), 1e-4)) for w in words) / len(words)
    return f"confidence {math.exp(logprob):.2f}" if logprob < MIN_LOGPROB else None


def build_sentences(
    words: Sequence[dict],
    language: str | None,
    *,
    word_languages: Sequence[str | None] | None = None,
    pause_sec: float = 1.0,
    max_sentence_sec: float = 30.0,
) -> list[dict]:
    """Group words into sentences: end at sentence-final punctuation, a pause, a language change, or max length."""
    out: list[dict] = []
    if not words:
        return out
    langs = list(word_languages) if word_languages is not None else [language] * len(words)
    start = 0
    for i in range(len(words)):
        last = i == len(words) - 1
        cut = last or _ends_with(words[i]["word"], FINAL_MARKS)
        if not last:
            nxt = words[i + 1]
            cut = cut or nxt["start"] - words[i]["end"] >= pause_sec
            cut = cut or langs[i + 1] != langs[i]
            a, b = words[i].get("voice"), nxt.get("voice")
            cut = cut or bool(a and b and a != b)
            cut = cut or nxt["end"] - words[start]["start"] > max_sentence_sec
        if cut:
            voice = next((w["voice"] for w in words[start : i + 1] if w.get("voice")), None)
            out.append(
                {
                    **({"voice": voice} if voice else {}),
                    "id": len(out),
                    "start": words[start]["start"],
                    "end": words[i]["end"],
                    "text": _text(words, start, i + 1),
                    "language": langs[start],
                    "words": [start, i + 1],
                }
            )
            start = i + 1
    return out


def wrap_lines(text: str, max_line: int, *, cjk: bool = False, max_lines: int = 2) -> str:
    """Split into at most two lines, as balanced as possible; breaks at spaces (or anywhere in CJK,
    preferring after punctuation). Returns the text unchanged if it already fits one line."""
    text = text.strip()
    if len(text) <= max_line or max_lines < 2:
        return text
    if cjk and " " not in text:
        cands = list(range(1, len(text)))
        preferred = {i for i in cands if text[i - 1] in FINAL_MARKS | CLAUSE_MARKS}
    else:
        cands = [i for i, c in enumerate(text) if c == " "]
        preferred = set()
    if not cands:
        return text

    def score(i: int) -> tuple:
        a, b = text[:i].rstrip(), text[i:].lstrip()
        fits = len(a) <= max_line and len(b) <= max_line
        return (not fits, i not in preferred, abs(len(a) - len(b)))

    best = min(cands, key=score)
    return text[:best].rstrip() + "\n" + text[best:].lstrip()


def _line_len(lang: str | None) -> tuple[int, bool]:
    cjk = lang in WIDE_LANGS
    return (20 if cjk else 42), cjk


def _fits(text: str, lang: str | None, max_lines: int) -> bool:
    line, cjk = _line_len(lang)
    lines = wrap_lines(text, line, cjk=cjk, max_lines=max_lines).split("\n")
    return len(lines) <= max_lines and all(len(x) <= line for x in lines)


def build_cues(
    sentences: Sequence[dict],
    words: Sequence[dict],
    *,
    max_cue_sec: float = 7.0,
    min_cue_sec: float = 0.8,
    pause_sec: float = 0.4,
    gap_close_sec: float = 0.2,
    max_lines: int = 2,
) -> list[dict]:
    """Display cues. A sentence that does not fit one cue (time or two lines) is cut, preferably after clause
    punctuation or at a pause; never inside a word. Short cues merge with a neighbour when the result fits."""

    def fits_span(i: int, j: int, lang: str | None) -> bool:
        return words[j - 1]["end"] - words[i]["start"] <= max_cue_sec and _fits(_text(words, i, j), lang, max_lines)

    spans: list[tuple[int, int, tuple]] = []  # word ranges [i, j) + (language, voice)
    for s in sentences:
        i0, j0 = s["words"]
        key = (lang, _voice) = (s.get("language"), s.get("voice"))
        cur, k = i0, i0 + 1
        while k < j0:
            if fits_span(cur, k + 1, lang):
                k += 1
                continue
            brk = [
                m
                for m in range(cur, k - 1)
                if _ends_with(words[m]["word"], CLAUSE_MARKS) or words[m + 1]["start"] - words[m]["end"] >= pause_sec
            ]
            cur_end = brk[-1] + 1 if brk else k
            spans.append((cur, cur_end, key))
            cur, k = cur_end, cur_end + 1
        spans.append((cur, j0, key))

    merged = True
    while merged:  # merge a cue shorter than min_cue_sec into the closer neighbour when the result fits
        merged = False
        for n, (i, j, key) in enumerate(spans):
            lang = key[0]
            if words[j - 1]["end"] - words[i]["start"] >= min_cue_sec:
                continue
            options = []
            if n + 1 < len(spans) and spans[n + 1][2] == key and fits_span(i, spans[n + 1][1], lang):
                options.append((words[spans[n + 1][0]]["start"] - words[j - 1]["end"], n, n + 1))
            if n > 0 and spans[n - 1][2] == key and fits_span(spans[n - 1][0], j, lang):
                options.append((words[i]["start"] - words[spans[n - 1][1] - 1]["end"], n - 1, n))
            if options:
                _, a, b = min(options)
                spans[a : b + 1] = [(spans[a][0], spans[b][1], key)]
                merged = True
                break

    sent_of = {x: s["id"] for s in sentences for x in range(*s["words"])}
    cues = []
    for i, j, (lang, voice) in spans:
        line, cjk = _line_len(lang)
        cues.append(
            {
                **({"voice": voice} if voice else {}),
                "start": words[i]["start"],
                "end": words[j - 1]["end"],
                "text": wrap_lines(_text(words, i, j), line, cjk=cjk, max_lines=max_lines),
                "words": [i, j],
                "sentences": sorted({sent_of[x] for x in range(i, j) if x in sent_of}),
            }
        )
    for a, b in pairwise(cues):  # no overlaps; close small gaps
        if a["end"] > b["start"] or b["start"] - a["end"] < gap_close_sec:
            a["end"] = b["start"]
    return cues
