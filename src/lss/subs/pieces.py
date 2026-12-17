"""Display pieces of a restored sentence (owner decision): the restored sentence is cut at the same
places as the old ASR cues (`lss.asr.segment.build_cues`: clause punctuation or a pause >= 0.4 s, at most 2 lines and
7 s, pieces shorter than 0.8 s merged), using the word times of the heard words. Each piece is then paired, translated
(with the whole sentence as context) and placed by rules a-d on its own."""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher

from lss.asr.segment import NO_SPACE_LANGS, build_cues, cap_words
from lss.subs.cues import clean_text
from lss.subs.restore import Row, Sentence, key


def _tokens(text: str, lang: str | None) -> list[str]:
    """The restored text as display tokens: words (with their leading space) or characters for an unspaced script."""
    if lang in NO_SPACE_LANGS:
        return [c for c in text if not c.isspace()]
    return [(" " if n else "") + w for n, w in enumerate(text.split())]


def _times(tokens: list[str], s: Sentence) -> list[tuple[float, float]]:
    """(start, end) of each restored token: the heard word it matches, else spread between its matched neighbours."""
    heard = cap_words(s.words)
    hk = [key(w["word"]) for w in heard]
    rk = [key(t) for t in tokens]
    got: list[tuple[float, float] | None] = [None] * len(tokens)
    for a, b, n in SequenceMatcher(None, rk, hk, autojunk=False).get_matching_blocks():
        for d in range(n):
            if rk[a + d]:
                got[a + d] = (heard[b + d]["start"], heard[b + d]["end"])
    out: list[tuple[float, float]] = []
    n = len(tokens)
    i = 0
    while i < n:
        if got[i] is not None:
            out.append(got[i])  # type: ignore[arg-type]
            i += 1
            continue
        j = i
        while j < n and got[j] is None:
            j += 1
        lo = out[-1][1] if out else s.start
        hi = got[j][0] if j < n and got[j] else s.end  # type: ignore[index]
        hi = max(hi, lo)
        step = (hi - lo) / (j - i)
        out += [(lo + step * k, lo + step * (k + 1)) for k in range(j - i)]
        i = j
    return out


def cut(s: Sentence, text: str) -> list[dict]:
    """Cue dicts {start, end, text, words:[heard word indexes]} of one restored sentence: one piece when it fits."""
    if not s.words:
        return []
    tokens = _tokens(text, s.lang)
    if not tokens:
        return []
    times = _times(tokens, s)
    words = [{"word": t, "start": a, "end": b} for t, (a, b) in zip(tokens, times, strict=True)]
    cues = build_cues([{"id": 0, "words": [0, len(words)], "language": s.lang, "voice": s.voice}], words)
    heard = cap_words(s.words)
    starts = [c["start"] for c in cues]
    owner = [0] * len(heard)
    for n, w in enumerate(heard):
        mid = (w["start"] + w["end"]) / 2
        owner[n] = max((k for k, a in enumerate(starts) if a <= mid + 1e-9), default=0)
    out = []
    for k, c in enumerate(cues):
        text_k = "".join(w["word"] for w in words[c["words"][0] : c["words"][1]]).strip()
        out.append(
            {"start": c["start"], "end": c["end"], "text": text_k, "heard": [n for n, o in enumerate(owner) if o == k]}
        )
    return out


def cut_all(sents: list[Sentence], rows: dict[int, Row]) -> tuple[list[Sentence], dict[int, Row]]:
    """(pieces, rows of the pieces): a sentence that fits one cue stays as it is. Piece ids are new and sequential;
    `parent` names the sentence a piece comes from."""
    pieces: list[Sentence] = []
    prows: dict[int, Row] = {}
    for s in sents:
        row = rows[s.id]
        got = cut(s, row.text)
        got = [c for c in got if c["heard"]]
        if len(got) <= 1:
            n = len(pieces)
            pieces.append(replace(s, id=n, parent=s.id))
            prows[n] = replace(row, id=n)
            continue
        for c in got:
            n = len(pieces)
            ws = [s.words[i] for i in c["heard"]]
            pieces.append(
                Sentence(
                    n,
                    ws[0]["start"],
                    ws[-1]["end"],
                    clean_text("".join(w["word"] for w in ws)),
                    s.lang,
                    s.voice,
                    ws,
                    s.id,
                )
            )
            prows[n] = Row(n, c["text"], pieces[-1].text, [], row.status, row.reason)
    return pieces, prows
