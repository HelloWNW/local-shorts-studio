"""Everything that depends on the output language. Adding a language = one entry in LANGUAGES."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from lss.asr.core import detect_script
from lss.subs.lines import CLAUSE, FINAL, clean_text, rules_for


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
    hook: int  # max units of the opening line: a twist or a question, said in the first 2 s
    hook_example: str
    generic: tuple[str, ...]  # praise that says nothing; the script names the specific detail instead
    proof: tuple[str, ...]  # words that sell a detail as proof of an opinion ("the badge proves it")
    story_example: str  # a script that keeps its joke from the hook to the payoff (another video), for the prompt


LANGUAGES: dict[str, Language] = {
    "ja": Language(
        "Japanese", "Jpan", "chars", 7.6, 11, 16, 8,
        "casual spoken Japanese of a popular Shorts narrator (short sentences, plain form or light です/ます). "
        "Write only Japanese kana and Japanese kanji: never simplified Chinese characters or English words "
        "(開封, not 开箱)",
        12, "BMWよりツインゴ!?",
        ("最高", "別格", "可愛い", "かわいい", "カワイイ", "すごい", "凄い", "スゴい", "素晴らしい", "綺麗", "きれい",
         "素敵", "かっこいい", "カッコいい", "カッコイイ", "格好いい", "格好良い", "美しい", "見事", "圧巻"),
        ("証拠", "証明", "何よりの証"),
        "0.0 クリスマスに一番欲しいものは？ / 2.6 BMWに、ルノーのツインゴ。 / 5.2 そして最後に、大きく「君」。 / "
        "7.8 なんだ、意外とロマンチック… / 10.9 って、ツインゴの映像始まったぞ。 / "
        "14.0 しかもエンブレムまでじっくり。 / 17.0 君、完全に車に負けてる。",
    ),
    "en": Language(
        "English", "Latn", "words", 3.2, 24, 30, 4,
        "casual spoken English of a popular Shorts narrator (short punchy sentences, contractions)",
        6, "Wait, the Twingo wins?",
        ("amazing", "awesome", "so cute", "adorable", "the best", "incredible", "beautiful", "stunning", "so cool",
         "gorgeous", "legendary", "iconic"),
        ("proof", "proves", "evidence"),
        "0.0 What's top of the Christmas list? / 2.6 A BMW, a Renault Twingo... / 5.2 and, in big letters, you. / "
        "7.8 Aw, romantic after all... / 10.9 Wait, why is the Twingo video starting? / 14.0 Now a close-up of the "
        "badge. / 17.0 You just lost to a car.",
    ),
}  # fmt: skip

_PUNCT = set('。、．，.,!?！？…‥・:;：；「」『』()（）"“”*~〜ー—- 　')
_PAIRS = ("「」", "『』", "“”", '""', "＂＂")  # quotation marks; not ' because of apostrophes
MIN_CHUNK = {"chars": 4, "words": 2}  # units; a shorter caption flashes by before it can be read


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


def _found(words: Sequence[str], text: str, code: str) -> list[str]:
    low = text.casefold()
    if language(code).unit == "words":
        return [w for w in words if re.search(rf"(?<!\w){re.escape(w.casefold())}(?!\w)", low)]
    return [w for w in words if w.casefold() in low]


def generic_words(text: str, code: str) -> list[str]:
    """The generic praise words in `text` (case ignored)."""
    return _found(language(code).generic, text, code)


def proof_words(text: str, code: str) -> list[str]:
    """Words in `text` that sell a detail as proof ("the 16V badge is the proof"): a joke never needs one."""
    return _found(language(code).proof, text, code)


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


def plain(text: object) -> str:
    """Text as it may be shown and spoken: one line without markdown, emoji, wrapping or unpaired quotation marks.

    Models write *emphasis* and emoji even when told not to; the captions would show the asterisks, the fonts have no
    emoji, and the voice would try to read both.
    """
    s = clean_text(str(text or ""))
    s = re.sub(r"^\s*(?:#{1,6}|[-+>•])\s+", "", s)
    s = re.sub(r"(?<!\d)[*＊]+|[*＊]+(?!\d)|`+|~~+", "", s)  # 2*3 is arithmetic
    s = re.sub(r"(?<!\w)_+(?=\w)|(?<=[^\W_])_+(?!\w)|__+", "", s)  # snake_case stays
    for left, right in _PAIRS:
        lone = s.count(left) % 2 if left == right else s.count(left) != s.count(right)
        if lone:
            s = s.replace(left, "").replace(right, "")
    s = s.strip()
    for left, right in _PAIRS:
        if len(s) > 1 and s[0] == left and s[-1] == right and not {left, right} & set(s[1:-1]):
            s = s[1:-1].strip()
    return re.sub(r"\s+", " ", s)


def caption_chunks(text: str, code: str) -> list[str]:
    """Split narration text into short caption chunks at the best places the language's line rules know.

    A break costs what `LineRules.penalty` says (low after punctuation and particles, very high inside a word), and
    so do a chunk that is too long or too short to read; the split with the lowest total wins.
    """
    lang, penalty = language(code), rules_for(code).penalty
    text = re.sub(r"\s+", " ", text).strip()
    shortest, n = MIN_CHUNK[lang.unit], len(text)
    best: list[tuple[float, int]] = [(0.0, 0)]
    for j in range(1, n + 1):
        options = []
        for i in range(max(0, j - 80), j):
            chunk = text[i:j].strip()
            size = units(chunk, code)
            cost = 1.0 + 3.0 * max(0, size - lang.chunk) + 3.0 * max(0, shortest - size)
            cost += 0.5 * (max(0, lang.chunk - size) / lang.chunk) ** 2  # even lengths when all else is equal
            # A sentence or clause that ends inside a chunk reads better with a break after it.
            for k, c in enumerate(chunk[:-1]):
                if lang.unit == "chars" or chunk[k + 1] == " ":
                    cost += 4.0 if c in FINAL and chunk[k + 1] not in FINAL else 2.0 if c in CLAUSE else 0.0
            options.append((best[i][0] + (penalty(text, i) if i else 0.0) + cost, -i))
        cost, i = min(options)  # on a tie the later break, so the longer chunk comes first
        best.append((cost, -i))
    chunks, j = [], n
    while j > 0:
        i = best[j][1]
        chunks.insert(0, text[i:j].strip())
        j = i
    return [c for c in (re.sub(r"[。、,]+$", "", c) for c in chunks) if c]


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
