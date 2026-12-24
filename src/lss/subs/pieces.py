"""Cut restored sentences by source speech timing, while retaining print ownership."""

from __future__ import annotations

from difflib import SequenceMatcher

from lss.asr.segment import NO_SPACE_LANGS, build_cues, cap_words
from lss.subs.cues import clean_text
from lss.subs.restore import Claim, Row, Sentence, key, spoken_tokens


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


def _printed_cut(s: Sentence, text: str, claims: list[Claim]) -> list[dict]:
    """Partition heard words monotonically by support and print time, then divide restored tokens once."""
    tokens = _tokens(text, s.lang)
    if not tokens:
        return []
    times = _times(tokens, s)
    spoken = spoken_tokens(s)
    words = s.words
    virtual = bool(s.words and s.lang in NO_SPACE_LANGS and len(spoken) > len(s.words))
    if virtual:
        # Character-level caption cuts can fall inside one ASR word. Interpolate its internal clock,
        # while retaining each original heard word in only one resulting piece.
        per_word: dict[int, list] = {}
        for token in spoken:
            per_word.setdefault(token.word, []).append(token)
        virtual_words = []
        for word_index, group in per_word.items():
            original = s.words[word_index]
            step = (original["end"] - original["start"]) / len(group)
            virtual_words.extend(
                {
                    "word": t.key,
                    "start": original["start"] + i * step,
                    "end": original["start"] + (i + 1) * step,
                    "original": word_index,
                }
                for i, t in enumerate(group)
            )
        words = virtual_words
        proxy = Sentence(s.id, s.start, s.end, s.text, s.lang, s.voice, words)
        times = _times(tokens, proxy)
    if not words:
        # Without a word clock, estimate token times over the parent; use print edges for internal cuts.
        step = max(0.0, s.end - s.start) / len(tokens)
        times = [(s.start + i * step, s.start + (i + 1) * step) for i in range(len(tokens))]
        words = [{"word": t, "start": a, "end": b} for t, (a, b) in zip(tokens, times, strict=True)]
    n, k = len(words), len(claims)
    support = []
    for c in claims:
        support.append(
            {j if virtual else spoken[j].word for j in c.alignment.covered if spoken[j].word >= 0}
            if c.alignment
            else set()
        )
    # Every word belongs to exactly one successive block. Strong matches outrank timing;
    # temporal overlap and centre distance break ties such as a repeated printed prefix.
    scores = []
    for i, c in enumerate(claims):
        row = []
        for w, word in enumerate(words):
            a, b = word["start"], word["end"]
            overlap = max(0.0, min(b, c.end) - max(a, c.start))
            mid = (a + b) / 2
            distance = max(c.start - mid, mid - c.end, 0.0)
            row.append((1000 if w in support[i] else 0) + 10 * overlap / max(b - a, 1e-6) - distance)
        scores.append(row)
    prefix = [[0.0] for _ in claims]
    for i in range(k):
        for score in scores[i]:
            prefix[i].append(prefix[i][-1] + score)
    # Prefer nonempty spans when there are enough words; deterministic ties use the earlier cut.
    dp = {(0, 0): (0.0, [])}
    for i in range(k):
        for (blocks, start), (score, boundaries) in list(dp.items()):
            if blocks != i:
                continue
            minimum = start + (1 if n >= k else 0)
            for end in range(minimum, n + 1):
                if n - end < (k - i - 1 if n >= k else 0):
                    continue
                value = score + prefix[i][end] - prefix[i][start]
                old = dp.get((i + 1, end))
                if old is None or value > old[0] + 1e-9:
                    dp[i + 1, end] = (value, boundaries + [end])
    edges = [0, *dp[k, n][1]]
    # Midpoint boundaries map corrections and insertions back to the same ordered word spans.
    cuts = [s.start]
    for pos in edges[1:-1]:
        if pos <= 0:
            cuts.append(s.start)
        elif pos >= n:
            cuts.append(s.end)
        else:
            cuts.append((words[pos - 1]["end"] + words[pos]["start"]) / 2)
    cuts.append(s.end)
    token_edges = [0]
    for boundary in cuts[1:-1]:
        token_edges.append(max(token_edges[-1], sum((a + b) / 2 < boundary for a, b in times)))
    token_edges.append(len(tokens))
    out = []
    for i in range(k):
        lo, hi = edges[i : i + 2]
        t0, t1 = token_edges[i : i + 2]
        part = "".join(tokens[t0:t1]).strip()
        if not part:
            # Empty spans remain represented so owned print cannot leak into rule d.
            part = ""
        if virtual and lo < hi:
            start, end = words[lo]["start"], words[hi - 1]["end"]
        elif s.words and lo < hi:
            start, end = s.words[lo]["start"], s.words[hi - 1]["end"]
        elif t0 < t1:
            start, end = times[t0][0], times[t1 - 1][1]
        else:
            start = end = cuts[i]
        if virtual:
            heard = [
                j
                for j, w in enumerate(s.words)
                if (cuts[i] <= (w["start"] + w["end"]) / 2 < cuts[i + 1])
                or (i == k - 1 and (w["start"] + w["end"]) / 2 == cuts[i + 1])
            ]
            span = (heard[0], heard[-1] + 1) if heard else (0, 0)
        else:
            heard, span = (list(range(lo, hi)) if s.words else []), (lo, hi)
        out.append(
            {
                "start": start,
                "end": end,
                "text": part,
                "heard": heard,
                "span": span,
                "estimated": not bool(s.words),
                "claims": [claims[i]],
            }
        )
    return out


def cut_all(
    sents: list[Sentence], rows: dict[int, Row], claims: dict[int, list[Claim]] | None = None
) -> tuple[list[Sentence], dict[int, Row], dict[int, list[Claim]]]:
    """Cut each restored parent from source punctuation/pause rules.

    Printed claims are ownership metadata only; they must not determine source
    boundaries.  Their links are assigned by time after the source cut.
    """
    pieces: list[Sentence] = []
    prows: dict[int, Row] = {}
    assigned: dict[int, list[Claim]] = {}
    for s in sents:
        row = rows[s.id]
        owned = sorted((claims or {}).get(s.id, []), key=lambda c: (c.start, c.view.box[1], c.view.box[0]))
        # Source splitting is independent of printed claims.  In particular, a
        # sentence with several printed captions but no source pause remains a
        # single source piece.
        got = cut(s, row.text)
        if not got:
            got = [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": row.text,
                    "heard": list(range(len(s.words))),
                    "span": (0, len(s.words)),
                }
            ]
        for ordinal, c in enumerate(got):
            n = len(pieces)
            ws = [s.words[i] for i in c["heard"]]
            span = c.get("span") or ((c["heard"][0], c["heard"][-1] + 1) if c["heard"] else (0, 0))
            heard = clean_text("".join(w["word"] for w in ws)) if ws else s.text if len(got) == 1 else ""
            pieces.append(
                Sentence(
                    n, c["start"], c["end"], heard, s.lang, s.voice, ws, s.id, ordinal, span, c.get("estimated", False)
                )
            )
            prows[n] = Row(n, c["text"], heard, list(row.fixes), row.status, row.reason)
            lo, hi = c["start"], c["end"]
            assigned[n] = [claim for claim in owned if min(claim.end, hi) > max(claim.start, lo)]
        # Keep every claim linked to its parent even when rounding or a
        # boundary-touching interval leaves no strict overlap.  Attach such a
        # claim to the nearest source piece by interval distance.
        linked = {id(claim) for group in assigned.values() for claim in group}
        for claim in owned:
            if id(claim) in linked or not pieces:
                continue
            candidates = pieces[-len(got) :]
            target = min(
                candidates,
                key=lambda p: max(p.start - claim.end, claim.start - p.end, 0.0),
            )
            assigned[target.id].append(claim)
    return pieces, prows, assigned
