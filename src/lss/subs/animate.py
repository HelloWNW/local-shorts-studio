"""Text animation with libass override tags (docs/classes.md, "Effects"): how captions and the title come in, keywords
that bounce, word-by-word karaoke. Times in the tags are ms from the start of each event.

Used by lss.subs.ass only when a class turns an effect on; with the defaults the ASS is the same as before effects.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence

KEYWORD_SCALE = 1.12  # colour_scale: keywords settle this much bigger
KARAOKE_SHARE = 0.9  # the highlight reaches the last word at this share of the caption's time
# kanji (+ okurigana), katakana, a few hiragana, a Latin word or number, anything else alone
_CJK_UNIT = re.compile(r"[一-鿿々〆ヵヶ]+[ぁ-ゖ]{0,3}|[゠-ヿー]+|[ぁ-ゖ]{1,4}|[A-Za-z0-9]+|.", re.S)
_PUNCT = re.compile(r"^[\s\W_]+$")


def _scale(x: float) -> str:
    return f"\\fscx{x:g}\\fscy{x:g}"


def line_scale(effect: str, k: float = 1.0) -> str:
    """The scale tags of a caption under `effect`, at `k` times its size: the pop and the bounce animate it."""
    s = 100 * k
    if effect == "pop":
        return f"{_scale(round(s * 0.8))}\\t(0,100,{_scale(round(s * 1.08))})\\t(100,180,{_scale(round(s))})"
    if effect == "bounce":
        squash = f"\\fscx{round(s * 1.06)}\\fscy{round(s * 0.92)}"
        return f"{_scale(round(s))}\\t(140,210,{squash})\\t(210,290,{_scale(round(s))})"
    return _scale(round(s)) if k != 1 else ""


def keyword_scale() -> str:
    """A keyword bounces in: 90 % -> 105 % -> 100 % of its (bigger) size."""
    s = 100 * KEYWORD_SCALE
    return f"{_scale(round(s * 0.9))}\\t(0,120,{_scale(round(s * 1.05))})\\t(120,220,{_scale(round(s))})"


def entry(effect: str, x: int, y: int) -> str:
    """Position and entry tags of a caption (replaces its \\pos)."""
    if effect == "bounce":
        return f"\\move({x},{y + 50},{x},{y},0,140){line_scale(effect)}"
    if effect == "slide":
        return f"\\move({x},{y + 70},{x},{y},0,220)\\fad(220,0)"
    return f"\\pos({x},{y}){line_scale(effect) if effect == 'pop' else ''}"


def title_entry(effect: str, x: int, y: float, n: int) -> str:
    """Position and entry tags of title line `n` (0 or 1); the second line follows the first."""
    d = 120 * n
    if effect == "slide":
        return f"\\move({x},{y - 120:.0f},{x},{y:.0f},{d},{d + 300})\\fad({d + 250},0)"
    if effect == "pop":
        return f"\\pos({x},{y:.0f}){_scale(40)}\\t({d},{d + 150},{_scale(110)})\\t({d + 150},{d + 250},{_scale(100)})"
    return f"\\pos({x},{y:.0f})"


def units(text: str) -> list[str]:
    """Pieces that light up one after another: words, or for text without spaces short runs of one script.
    Punctuation joins the piece before it."""
    found = re.findall(r"\S+\s*|\s+", text) if " " in text.strip() else _CJK_UNIT.findall(text)
    out: list[str] = []
    for u in found:
        if out and _PUNCT.match(u):
            out[-1] += u
        else:
            out.append(u)
    return out


def keyword_spans(text: str, words: Sequence[str]) -> list[tuple[int, int]]:
    """Where `words` occur (Latin words as whole words, any case), longest first, without overlaps."""
    found = [rf"\b{re.escape(w)}\b" if w.isascii() else re.escape(w) for w in sorted(words, key=len, reverse=True) if w]
    if not found:
        return []
    return [m.span() for m in re.finditer("|".join(found), text, flags=re.I) if m.end() > m.start()]


def styled(
    text: str,
    words: Sequence[str],
    colour: str,
    *,
    escape: Callable[[str], str],
    effect: str = "none",
    scale_keywords: bool = False,
    karaoke: tuple[float, str, str] | None = None,
    tints: Mapping[int, str] | None = None,
) -> str:
    """ASS text of a caption: keywords in `colour` (and bouncing bigger with `scale_keywords`); with `karaoke` =
    (seconds, highlight colour, plain colour) the words light up one by one (\\k). After a keyword the caption's own
    colour and scale animation come back. `tints` {position: override tags} changes the colour from a position on
    (another speaker) without restarting the karaoke. `escape` turns plain text into safe ASS text."""
    spans = keyword_spans(text, words)
    bounds = {0, len(text)} | {x for s in spans for x in s}
    starts: dict[int, int] = {}
    if karaoke:
        pieces = units(text)
        weights = [max(1, len(p.strip())) for p in pieces]
        total_cs = max(len(pieces), round(karaoke[0] * KARAOKE_SHARE * 100))
        pos, done, used = 0, 0, 0
        for p, w in zip(pieces, weights, strict=True):
            done += w
            cs = max(1, round(total_cs * done / sum(weights)) - used)
            starts[pos] = cs
            used += cs
            pos += len(p)
        bounds |= set(starts)
    bounds |= set(tints or ())
    reset_colour = f"\\1c{karaoke[1]}" if karaoke else "\\c"
    reset_scale = (line_scale(effect) or _scale(100)) if scale_keywords else ""
    out, in_kw = [], False
    cuts = sorted(bounds)
    for a, b in zip(cuts, cuts[1:], strict=False):
        kw = any(s <= a < e for s, e in spans)
        tags = f"\\k{starts[a]}" if a in starts else ""
        if kw and not in_kw:
            tags += f"\\1c{colour}" + (keyword_scale() if scale_keywords else "")
        elif in_kw and not kw:
            tags += reset_colour + reset_scale
        in_kw = kw
        tags += (tints or {}).get(a, "")
        out.append((f"{{{tags}}}" if tags else "") + escape(text[a:b]))
    return "".join(out)


def karaoke_head(highlight: str, plain: str) -> str:
    """Event tags for karaoke: \\k shows SecondaryColour until a word's turn, PrimaryColour from then on."""
    return f"\\1c{highlight}\\2c{plain}"
