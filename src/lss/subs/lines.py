"""Per-language line rules: where a subtitle may break, how long a line is, how long a cue stays on screen.

`split_text` turns one translated unit into cues of at most `max_lines` lines. It minimises a cost: every possible
break has a penalty (low after punctuation and particles, very high inside a word or where kinsoku forbids it), short
lines cost a little, and each extra cue costs more than an extra line. Adding a language = one `RULES` entry plus, if
it does not use spaces, a penalty function.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

FORBIDDEN = 1000.0  # only used when nothing else fits (one word longer than a line)

FINAL = set(".!?…。！？♪")
CLAUSE = set(",;:、，；：）)」』”】")
# Kinsoku: characters that may not start / end a line.
NO_LINE_START = set(
    "、。，．,.・：；:;？！?!゛゜ヽヾゝゞ々ー～〜）)］]｝}〕〉》」』】”’…‥％%ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ"
)
NO_LINE_END = set("（(［[｛{〔〈《「『【“‘￥$#＃")

_JA_STRONG = ("から", "まで", "ので", "けど", "たら", "なら", "って", "より", "のに", "ながら", "は", "が", "を", "に")
_JA_WEAK = ("で", "と", "も", "へ", "て", "ね", "よ", "の", "か", "な", "た", "だ")

# Kanji + okurigana + kanji is usually one word (落ち着く, 使い方, 飼い主, 当たり前), so a break there is a last resort.
# に, て, で and ね are left out: they are particles far more often (家に帰る).
_JA_OKURIGANA = re.compile(r"[一-鿿々](?:[いきしちみりぎじびえけせめれげべ]|[たわかがまさ]り)$")
# These start a phrase even when hiragana comes before them (見てよ|この落ち着き).
_JA_STARTERS = ("この", "その", "あの", "どの", "これ", "それ", "あれ", "どれ", "こんな", "そんな", "あんな", "どんな")

_EN_BEFORE = set(
    "oh and but or so because that which who when where while if then than to of in on at for with from by as".split()
)
_EN_OBJECTS = set("it me him them us".split())  # usually belong to the verb before them
_EN_NOT_AFTER = set(
    "a an the my your his her its our their this these those to of in on at for with from by and or but is are "
    "i he she we they".split()
)


def _kind(c: str) -> str:
    if "ぁ" <= c <= "ゟ":
        return "hira"
    if "゠" <= c <= "ヿ" or "ｦ" <= c <= "ﾟ":
        return "kata"
    if "一" <= c <= "鿿" or "㐀" <= c <= "䶿" or c == "々":
        return "kanji"
    if c.isalnum():
        return "latin"  # any other letter or digit: never broken inside a run
    return "other"


def ja_penalty(text: str, i: int) -> float:
    a, b = text[i - 1], text[i]
    if a.isspace() or b.isspace():
        return 1.0
    if b in NO_LINE_START or a in NO_LINE_END:
        return FORBIDDEN
    if a in FINAL:
        return 0.0
    if a in CLAUSE:
        start = max((text.rfind(c, 0, i - 1) for c in (FINAL | CLAUSE | {" "})), default=-1) + 1
        return 12.0 if i - 1 - start <= 2 else 0.5  # "で、" belongs to what follows
    if b in NO_LINE_END:
        return 2.0
    ka, kb = _kind(a), _kind(b)
    if ka == kb == "latin" or (ka == "latin" and a.isdigit()) or (a in "'’" or b in "'’"):
        return FORBIDDEN if ka == kb == "latin" else 30.0
    if ka == "hira":
        strong, weak = text[:i].endswith(_JA_STRONG), text[:i].endswith(_JA_WEAK)
        if kb == "kanji" and _JA_OKURIGANA.search(text[:i]):
            return 25.0
        if kb != "hira":
            return 2.0 if strong else 3.0 if weak else 9.0
        if weak and text.startswith(_JA_STARTERS, i):
            return 4.0
        if a in "をは":
            return 3.0 if a == "を" else 10.0
        return 14.0 if text[:i].endswith(("から", "けど", "ので", "たら", "って")) else 30.0
    if ka == kb:
        return 60.0 if ka == "kata" else 40.0
    if kb == "hira":
        return 40.0 if ka == "kanji" else 20.0
    return 8.0


def space_penalty(text: str, i: int) -> float:
    if text[i - 1] != " ":
        return FORBIDDEN
    before = text[:i].split()
    after = text[i:].split()
    if not before or not after:
        return FORBIDDEN
    prev, nxt = before[-1], after[0]
    tail = prev.rstrip("\"'”’")
    if tail and tail[-1] in FINAL:
        return 0.0
    if tail and tail[-1] in CLAUSE:
        return 0.5
    if prev.lower() in _EN_NOT_AFTER:
        return 12.0
    if nxt.lower().rstrip(".,!?") in _EN_OBJECTS:
        return 8.0
    return 2.0 if nxt.lower() in _EN_BEFORE else 4.0


@dataclass(frozen=True)
class LineRules:
    max_chars: int
    penalty: Callable[[str, int], float]
    joiner: str  # between two units merged into one cue
    chars_per_sec: float  # comfortable reading speed; used as a length hint for the translator
    max_lines: int = 2
    min_sec: float = 0.8
    max_sec: float = 6.0


RULES: dict[str, LineRules] = {
    "ja": LineRules(max_chars=16, penalty=ja_penalty, joiner=" ", chars_per_sec=8.0),
    "en": LineRules(max_chars=32, penalty=space_penalty, joiner=" ", chars_per_sec=17.0),
}


def rules_for(lang: str) -> LineRules:
    try:
        return RULES[lang]
    except KeyError:
        raise ValueError(f"no subtitle line rules for {lang!r} (have: {', '.join(sorted(RULES))})") from None


def _drawable(c: str) -> bool:
    """False for pictographs the subtitle fonts have no glyph for (✨ ☠); the symbols of the Japanese character set
    (★ ♪ ♥ →) are all in Noto Sans CJK JP."""
    if unicodedata.category(c) not in ("So", "Sk", "Cs", "Co", "Cn") or c == "™" or "㈀" <= c <= "㏿":
        return True
    return bool(c.encode("shift_jisx0213", "ignore"))


def clean_text(text: str) -> str:
    """One line, single spaces, no control characters and no emoji (the subtitle fonts have no glyphs for them)."""
    text = "".join(c for c in unicodedata.normalize("NFC", text).replace("❤", "♥") if _drawable(c))
    text = re.sub(r"[\U0001F000-\U0001FAFF\U000E0020-\U000E007F\u20E3︎️​-‏⁠﻿]", "", text)
    text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in text)
    return re.sub(r"\s+", " ", text).strip()


def has_words(text: str) -> bool:
    """False for "...", "♪" and other text with nothing to read or say."""
    return any(c.isalnum() for c in text)


FILLERS = set("uh uhh um umm uhm er erm hm hmm mm mmm mhm えー えーと えっと うーん んー".split())


def text_size(text: str) -> int:
    """Characters a reader reads: no spaces or line breaks."""
    return sum(not c.isspace() for c in clean_text(text))


def reading_sec(text: str, rules: LineRules) -> float:
    """Shortest time a text must stay up to be read at the comfortable speed (and at least `min_sec`)."""
    return max(rules.min_sec, text_size(text) / rules.chars_per_sec)


def is_spoken(text: str) -> bool:
    """False for text that says nothing: only punctuation, sound notes like [music] or *purring*, or only fillers."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）|\*[^*]*\*|♪[^♪]*♪", " ", clean_text(text))
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)*[ー]*", text.casefold())
    return any(w not in FILLERS for w in words)


def split_text(text: str, rules: LineRules) -> list[str]:
    """Cues for one text: each has at most max_lines lines (joined by \\n) of at most max_chars characters."""
    text = clean_text(text)
    n = len(text)
    if not n:
        return []
    # best[i][k] = (cost, previous i, previous k): text[:i] is laid out and the last cue has k lines.
    inf = (float("inf"), 0, 0)
    best = [[inf] * (rules.max_lines + 1) for _ in range(n + 1)]
    best[0][0] = (0.0, 0, 0)
    for j in range(1, n + 1):
        brk = 0.0 if j == n else rules.penalty(text, j)
        for i in range(max(0, j - rules.max_chars - 2), j):  # -2: spaces at both ends are stripped
            size = len(text[i:j].strip())
            if not 0 < size <= rules.max_chars:
                continue
            fill = 3.0 * ((rules.max_chars - size) / rules.max_chars) ** 2
            # A sentence end inside a line: better to start the next sentence on its own line.
            fill += 3.0 * sum(c in FINAL and text[m + 1 : j].strip() != "" for m, c in enumerate(text[i:j], start=i))
            for k, (cost, _, _) in enumerate(best[i]):
                if cost == float("inf"):
                    continue
                here = cost + fill + brk
                if 0 < k < rules.max_lines:  # second line of the same cue
                    best[j][k + 1] = min(best[j][k + 1], (here + 0.5, i, k))
                # A new cue: the break before it counts twice, so cues end at the best boundaries.
                again = rules.penalty(text, i) if i else 0.0
                if k == 1:  # the previous cue stays a single line: avoid leaving just a word or two there
                    alone = len(text[best[i][1][1] : i].strip())
                    again += 6.0 * ((rules.max_chars - alone) / rules.max_chars) ** 2
                best[j][1] = min(best[j][1], (here + 4.0 + again, i, k))
    k = min(range(1, rules.max_lines + 1), key=lambda x: best[n][x][0])
    cues: list[list[str]] = []
    j, line_of_cue, current = n, k, []
    while j > 0:
        _, i, prev_k = best[j][line_of_cue]
        current.insert(0, text[i:j].strip())
        if line_of_cue == 1:
            cues.insert(0, current)
            current = []
        j, line_of_cue = i, prev_k
    return ["\n".join(c) for c in cues]


def unwrap(text: str, rules: LineRules) -> str:
    """Undo the line breaks of one cue (no space between two halves of a Japanese phrase)."""
    if rules.penalty is not space_penalty:
        return text.replace("\n", "")
    return text.replace("\n", " ")
