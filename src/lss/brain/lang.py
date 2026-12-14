"""Everything that depends on the output language. Adding a language = one entry in LANGUAGES."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from lss.asr.core import detect_script


@dataclass(frozen=True)
class Language:
    name: str  # as written in the (English) prompts
    script: str  # expected script, as returned by lss.asr.core.detect_script
    unit: Literal["chars", "words"]
    per_sec: float  # units/s of the default tts voice at its speed; override with narration.units_per_sec
    title_line: int  # max characters in one hook-title line
    caption: int  # max characters in one on-screen caption
    chunk: int  # max units in one narration-caption chunk
    style: str  # register for the narration voice


LANGUAGES: dict[str, Language] = {
    "ja": Language(
        "Japanese", "Jpan", "chars", 9.5, 13, 16, 8,
        "casual spoken Japanese of a popular Shorts narrator (short sentences, plain form or light です/ます). "
        "Write only Japanese kana and Japanese kanji: never simplified Chinese characters or English words "
        "(開封, not 开箱)",
    ),
    "en": Language(
        "English", "Latn", "words", 4.0, 24, 30, 4,
        "casual spoken English of a popular Shorts narrator (short punchy sentences, contractions)",
    ),
}  # fmt: skip

_PUNCT = set('。、．，.,!?！？…‥・:;：；「」『』()（）"“”*~〜ー—- 　')
_BREAK_AFTER = set("。、！？!?…，．")


def language(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        raise ValueError(f"unsupported target language {code!r} (supported: {', '.join(LANGUAGES)})") from None


def units(text: str, code: str) -> int:
    """Length in the language's unit: spoken characters (no punctuation or spaces) or words."""
    if language(code).unit == "words":
        return len(text.split())
    return sum(1 for ch in text if ch not in _PUNCT or ch == "ー")


def rate(code: str, overrides: Mapping[str, float] | None = None) -> float:
    return float((overrides or {}).get(code) or language(code).per_sec)


def budget(seconds: float, code: str, per_sec: float) -> int:
    """Units that fit in `seconds`."""
    return max(1, int(seconds * per_sec))


def wrong_language(texts: Sequence[str], code: str) -> bool:
    """True if the texts as a whole are not written in the language's script."""
    found = detect_script(" ".join(texts))
    want = language(code).script
    # Kanji-only text is valid Japanese; detect_script calls it Hani.
    return found is not None and found != want and not (want == "Jpan" and found == "Hani")


# In the Japanese character set, but in practice only there when the model slips into Chinese.
_CHINESE_IN_JIS = set("剩們麼啥")


def foreign_bits(texts: Sequence[str], code: str) -> list[str]:
    """Things a native reader would stumble over in Japanese: characters outside the Japanese character set (such as
    simplified Chinese) and English words. Capitalised names and abbreviations are left alone."""
    if code != "ja":
        return []
    joined = " ".join(texts)
    bad = [
        ch for ch in joined if "一" <= ch <= "鿿" and (ch in _CHINESE_IN_JIS or not ch.encode("shift_jis", "ignore"))
    ]
    return [*dict.fromkeys(bad), *dict.fromkeys(re.findall(r"(?<![A-Za-z])[a-z]{4,}(?![A-Za-z])", joined))]


def _phrases(text: str) -> list[str]:
    """Japanese-style phrase pieces: cut after punctuation and where hiragana turns into another script
    (which is where a new phrase usually starts)."""
    out, cur = [], ""
    for i, ch in enumerate(text):
        cur += ch
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if not nxt or nxt in _PUNCT:
            continue
        starts_phrase = "ぁ" <= ch <= "ゖ" and not ("ぁ" <= nxt <= "ゖ")
        if ch in _BREAK_AFTER or starts_phrase:
            out.append(cur)
            cur = ""
    return [*out, cur] if cur else out


def caption_chunks(text: str, code: str) -> list[str]:
    """Split narration text into short caption chunks, never inside a word or phrase."""
    lang = language(code)
    by_words = lang.unit == "words"
    pieces = text.split() if by_words else _phrases(text)
    chunks: list[str] = []
    cur = ""
    for p in pieces:
        joined = f"{cur} {p}".strip() if by_words else cur + p
        ends = bool(cur) and cur[-1] in (".!?," if by_words else _BREAK_AFTER)
        if cur and (ends or units(joined, code) > lang.chunk):
            chunks.append(cur)
            cur = p
        else:
            cur = joined
    if cur:
        chunks.append(cur)
    # A last word left on its own takes the word before it, unless that one ends a clause.
    if by_words and len(chunks) > 1 and " " not in chunks[-1]:
        head, _, tail = chunks[-2].rpartition(" ")
        if " " in head and tail[-1] not in ".!?,":
            chunks[-2:] = [head, f"{tail} {chunks[-1]}"]
    return [c for c in (re.sub(r"[。、,]+$", "", c.strip()) for c in chunks) if c]


def narration_captions(
    lines: Sequence[dict],
    code: str,
    *,
    durations: Sequence[float | None] | None = None,
    per_sec: float | None = None,
) -> list[dict]:
    """On-screen chunks of the narration text, spread over each line by length.

    `durations` are the measured voice durations (narration.json) per line; without them the speech rate decides.
    Call it again after TTS or after `shorten` to bring the captions back in sync.
    """
    per_sec = per_sec or rate(code)
    out = []
    for n, line in enumerate(lines):
        chunks = caption_chunks(line["text"], code)
        sizes = [max(1, units(c, code)) for c in chunks]
        measured = durations[n] if durations is not None and n < len(durations) else None
        room = line["end"] - line["start"]
        length = measured if measured is not None else min(room, sum(sizes) / per_sec)
        t = line["start"]
        for chunk, size in zip(chunks, sizes, strict=True):
            end = t + length * size / sum(sizes)
            out.append(
                {"start": round(t, 3), "end": round(end, 3), "text": chunk, "kind": "narration", "speaker": None,
                 "line": n}
            )  # fmt: skip
            t = end
    return out
