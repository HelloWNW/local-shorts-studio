"""What a native reader of the output language would stumble over (issue #50): Chinese or English inside Japanese,
hard kanji for a young audience, and English words that were only transliterated into katakana.

Pure functions without LLM calls: the localization check (lss.subs.localize) and the script's rewrite step use them
to tell the model exactly which words to fix.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

# In the Japanese character set, but in practice only there when the model slips into Chinese.
CHINESE_IN_JIS = set("剩們麼啥嘛呀沒个")
# Chinese words written only with characters Japanese also uses ("只剩" in a hook, issue #50). Never Japanese words.
CHINESE_WORDS = (
    "只剩", "只有", "只是", "还是", "還是", "就是", "没有", "沒有", "可以", "这个", "那个", "那個", "我们", "我們",
    "他们", "他們", "什么", "什麼", "怎么", "怎麼", "已经", "已經", "但是", "因为", "因為", "一起", "真的", "觉得",
    "覺得", "太好了",
)  # fmt: skip
HARD_RUN = 4  # kanji in a row: a compound a young viewer reads slowly ("想定外展開")


def _kanji(ch: str) -> bool:
    return "一" <= ch <= "鿿" or "㐀" <= ch <= "䶿"


def _jis_level(ch: str) -> int:
    """1 or 2 for the JIS X 0208 kanji levels, 0 for a character outside the Japanese character set."""
    raw = ch.encode("shift_jis", "ignore")
    if not raw:
        return 0
    return 1 if raw < b"\x98\x73" else 2


def foreign_bits(texts: Sequence[str], code: str) -> list[str]:
    """Things a native reader would stumble over in Japanese: characters outside the Japanese character set (such as
    simplified Chinese), Chinese words and English words. Capitalised names and abbreviations are left alone."""
    if code != "ja":
        return []
    joined = " ".join(texts)
    bad = [ch for ch in joined if _kanji(ch) and (ch in CHINESE_IN_JIS or not _jis_level(ch))]
    words = [w for w in CHINESE_WORDS if w in joined]
    return [*dict.fromkeys(bad), *words, *dict.fromkeys(re.findall(r"(?<![A-Za-z])[a-z]{4,}(?![A-Za-z])", joined))]


def hard_bits(texts: Sequence[str], code: str) -> list[str]:
    """Words a teen reads slowly (issue #50: simple language for teens and 20s): rare kanji (JIS level 2) and long
    kanji compounds. Advice only: a rewrite is asked for, a text that keeps them is still used."""
    if code != "ja":
        return []
    joined = " ".join(texts)
    rare = [ch for ch in joined if _kanji(ch) and _jis_level(ch) == 2 and ch not in CHINESE_IN_JIS]
    runs = re.findall(rf"[一-鿿々]{{{HARD_RUN},}}", joined)
    return [*dict.fromkeys(rare), *dict.fromkeys(runs)]


# ---------- katakana transliteration ----------

_ROWS = {
    "": "アイウエオァィゥェォヲャュョッー",
    "k": "カキクケコ", "g": "ガギグゲゴ", "s": "サシスセソ", "z": "ザジズゼゾ", "t": "タチツテト",
    "d": "ダヂヅデド", "n": "ナニヌネノン", "h": "ハヒヘホ", "f": "フ", "b": "バビブベボヴ", "p": "パピプペポ",
    "m": "マミムメモ", "y": "ヤユヨ", "r": "ラリルレロ", "w": "ワ",
}  # fmt: skip
_CONSONANT = {ch: c for c, row in _ROWS.items() for ch in row}
_KATAKANA_WORD = re.compile(r"[ァ-ヴー]{3,}")
_ENGLISH = [("ph", "f"), ("th", "s"), ("sh", "s"), ("ch", "t"), ("gh", ""), ("ck", "k"), ("qu", "k"), ("x", "ks")]
_SAME = str.maketrans({"c": "k", "q": "k", "l": "r", "v": "b", "j": "z", "w": "", "y": "", "'": ""})


def _kana_skeleton(word: str) -> str:
    """The consonants of a katakana word, as Latin letters: ダブルペット -> dbrpt."""
    return "".join(_CONSONANT.get(ch, "") for ch in word).replace("w", "").replace("y", "")


def _latin_skeleton(word: str) -> str:
    """The consonants of an English word, spelled the way katakana would hear them: double -> dbr, pet -> pt."""
    w = word.lower()
    for a, b in _ENGLISH:
        w = w.replace(a, b)
    w = re.sub(r"[aeiou]", "", w).translate(_SAME)
    return re.sub(r"(.)\1+", r"\1", w)


def katakana_suspects(source: str, text: str, code: str) -> list[str]:
    """Katakana words in a Japanese `text` that only spell out English words of `source` ("double pet" ->
    ダブルペット), one or two words in a row. Capitalised words are taken for names and brands. Many loanwords are
    natural Japanese (ケーキ, カメラ): the localization check decides, these are only what it is asked to look at."""
    if code != "ja":
        return []

    def starts_sentence(i: int) -> bool:  # a capital there is no sign of a name
        before = source[:i].rstrip(" \"'“(")
        return not before or before[-1] in ".!?…"

    found = re.finditer(r"[A-Za-z']+", source)
    words = [m[0] for m in found if not m[0][0].isupper() or starts_sentence(m.start())]
    if not words:
        return []
    shapes = {_latin_skeleton(w) for w in words}
    shapes |= {_latin_skeleton(a) + _latin_skeleton(b) for a, b in zip(words, words[1:], strict=False)}
    shapes = {s for s in shapes if len(s) >= 2}
    out = [kana for kana in _KATAKANA_WORD.findall(text) if _kana_skeleton(kana) in shapes]
    return list(dict.fromkeys(out))
