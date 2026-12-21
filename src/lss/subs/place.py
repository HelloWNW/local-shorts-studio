"""Two things done on the text of the picture before anything is translated (docs/ocr.md, docs/classes.md):

1. `group_captions`: printed rows that are one caption (a title of two rows) become one entry, so they are translated
   once. The boxes of the rows stay apart for the blur; the translation is centred on their union.
2. `attach_speech`: a printed subtitle that says what the speech says is completed with what the subtitle left out
   (words heard in the same moment, fillers ignored). The result is one *matched speech* message: it is translated
   once and drawn in the place of the printed subtitle, in the colour of the person who says it.

Pure functions on the entries of `lss.subs.burned.plan` and the units of `lss.subs.cues`. No model, no media.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from lss.subs.cues import Unit
from lss.subs.lines import clean_text, is_spoken

# --- grouping rows --------------------------------------------------------------------------------------------------

GROUP_KINDS = ("title", "subtitle")
MAX_TIME_SPREAD = 0.12  # s: rows of one caption start and end together
MIN_COMMON = 0.9  # of the longest row's time
MIN_X_OVERLAP = 0.6  # of the narrower row's width
MAX_CENTRE_X, MAX_LEFT_X = 0.08, 0.04  # of the frame
MAX_HEIGHT_RATIO = 1.8
GAP_BELOW, GAP_ABOVE = -0.45, 0.60  # vertical gap between rows: of the shorter (overlap) and the taller (space) row
TAIL_MIN = 0.001  # s


def _union(boxes: Sequence[Sequence[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _height(e: Mapping) -> float:
    return (e["box"][3] - e["box"][1]) / max(1, int(e.get("lines") or 1))


def _joined(a: Mapping, b: Mapping) -> bool:
    """Whether row `b` (below `a`) can be the next row of the caption of `a`."""
    if a["kind"] != b["kind"] or a["kind"] not in GROUP_KINDS:
        return False
    if a.get("source_lang") and b.get("source_lang") and a["source_lang"] != b["source_lang"]:
        return False
    if abs(a["start"] - b["start"]) > MAX_TIME_SPREAD + 1e-6 or abs(a["end"] - b["end"]) > MAX_TIME_SPREAD + 1e-6:
        return False
    common = min(a["end"], b["end"]) - max(a["start"], b["start"])
    if common < MIN_COMMON * max(a["end"] - a["start"], b["end"] - b["start"]) - 1e-6:
        return False
    ha, hb = _height(a), _height(b)
    if min(ha, hb) <= 0 or max(ha, hb) / min(ha, hb) > MAX_HEIGHT_RATIO:
        return False
    wa, wb = a["box"][2] - a["box"][0], b["box"][2] - b["box"][0]
    shared = min(a["box"][2], b["box"][2]) - max(a["box"][0], b["box"][0])
    if shared < MIN_X_OVERLAP * min(wa, wb):
        return False
    centre = abs((a["box"][0] + a["box"][2]) / 2 - (b["box"][0] + b["box"][2]) / 2)
    if centre > MAX_CENTRE_X and abs(a["box"][0] - b["box"][0]) > MAX_LEFT_X:
        return False
    gap = b["box"][1] - a["box"][3]
    return GAP_BELOW * min(ha, hb) <= gap <= GAP_ABOVE * max(ha, hb)


def _between(a: Mapping, b: Mapping, others: Sequence[Mapping]) -> bool:
    """Whether another text of the picture sits between the rows `a` and `b` (a row is never skipped)."""
    top, bottom = (a["box"][1] + a["box"][3]) / 2, (b["box"][1] + b["box"][3]) / 2
    left, right = min(a["box"][0], b["box"][0]), max(a["box"][2], b["box"][2])
    for o in others:
        if o is a or o is b or o["end"] <= max(a["start"], b["start"]) or o["start"] >= min(a["end"], b["end"]):
            continue
        mid = (o["box"][1] + o["box"][3]) / 2
        if top < mid < bottom and min(o["box"][2], right) > max(o["box"][0], left):
            return True
    return False


def _slices(members: Sequence[Mapping], start: float, end: float) -> list[tuple[float, float, list[list[float]]]]:
    """(start, end, [box of each row]) of the stretches of [start, end) in which no row's box changes."""
    from lss.subs.burned import active_boxes

    tracks = [active_boxes(m) for m in members]
    cuts = sorted({start, end, *(t for track in tracks for a, b, _ in track for t in (a, b) if start < t < end)})
    out = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        mid = (a + b) / 2
        boxes = []
        for track in tracks:
            hit = (
                next((box for x, y, box in track if x <= mid < y), None)
                or min(track, key=lambda t: abs((t[0] + t[1]) / 2 - mid))[2]
            )
            boxes.append([float(v) for v in hit])
        out.append((a, b, boxes))
    return out


def join_rows(rows: Sequence[str]) -> str:
    """Rows of one caption as one text: spaces between words, none between characters of an unspaced script."""
    text = ""
    for row in map(str.strip, rows):
        if not row:
            continue
        glue = " " if text and _spaced(text[-1]) and _spaced(row[0]) else ""
        text += glue + row
    return text


def _merge(members: list[dict]) -> list[dict]:
    """One entry for the rows of a caption, plus an unchanged `keep` entry for the stretch a row is there alone."""
    members = sorted(members, key=lambda m: (m["box"][1], m["box"][0], m.get("id") or 0))
    start, end = max(m["start"] for m in members), min(m["end"] for m in members)
    parts = _slices(members, start, end)
    group = {
        **members[0],
        "start": start,
        "end": end,
        "source_text": join_rows([m["source_text"] for m in members]),
        "lines": sum(int(m.get("lines") or 1) for m in members),
        "box": _union([m["box"] for m in members]),
        "frames": [{"t": a, "box": _union(boxes)} for a, _, boxes in parts],
        "rows": [{"id": m.get("id"), "box": m["box"], "source_text": m["source_text"]} for m in members],
        "provenance": [p for m in members for p in m.get("provenance", [])],
        "slices": [{"start": a, "end": b, "boxes": boxes} for a, b, boxes in parts],
    }
    group.pop("states", None)
    out = [group]
    for m in members:
        for a, b in ((m["start"], start), (end, m["end"])):
            if b - a > TAIL_MIN:
                tail = {**m, "start": a, "end": b, "action": "keep", "reason": "group_tail", "text": None}
                tail["frames"] = [f for f in m.get("frames", []) if a <= f["t"] < b]
                out.append(tail)
    return out


def group_captions(entries: Sequence[dict]) -> list[dict]:
    """`entries` with the rows of one caption joined: rows of the same kind that are on screen at the same time, on
    top of each other, about as wide and as tall, and neighbours (no other text between them). Every row must fit
    every other, so a chain of look-alikes does not grow. Texts that change over time (states) are not joined."""
    todo = [
        e
        for e in entries
        if e.get("action") == "translate" and not e.get("states") and e.get("box") and e["kind"] in GROUP_KINDS
    ]
    todo.sort(key=lambda e: (e["box"][1], e["box"][0], e.get("id") or 0))
    used: set[int] = set()
    groups: list[list[dict]] = []
    for i, e in enumerate(todo):
        if id(e) in used:
            continue
        chain = [e]
        for nxt in todo[i + 1 :]:
            if id(nxt) in used or not _joined(chain[-1], nxt) or _between(chain[-1], nxt, entries):
                continue
            if all(_joined(m, nxt) or m is chain[-1] for m in chain):
                chain.append(nxt)
        if len(chain) > 1:
            used.update(id(m) for m in chain)
            groups.append(chain)
    if not groups:
        return list(entries)
    first = {id(min(g, key=lambda m: (m["box"][1], m["box"][0], m.get("id") or 0))): g for g in groups}
    inside = {id(m) for g in groups for m in g}
    out: list[dict] = []
    for e in entries:
        if id(e) in first:
            out.extend(_merge(first[id(e)]))
        elif id(e) not in inside:
            out.append(e)
    return out


# --- speech completion ----------------------------------------------------------------------------------------------

MIN_COVERAGE, MIN_SIMILARITY = 0.8, 0.8
STRICT = 0.9  # a title (or scene text) must be said almost word for word
MIN_LATIN, MIN_CJK = 4, 2  # letters that must agree
SIMILAR_WORD = 0.75  # two spellings of one word (OCR slips, a joined word)
MIN_PROBABILITY = 0.6
PAUSE_SEC = 0.45  # a longer silence ends a turn
MIN_WHOLE_CUE = 0.8  # share of a cue without word times that the subtitle must cover
UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")

# Whole words that say nothing, by language of the turn. Stretched forms (ummm, んーー) count too.
FILLERS = {
    "en": ["ah", "oh", "eh", "uh", "um", "er", "erm", "hmm"],
    "ja": ["んー", "ん", "うーん", "えー", "えっと", "えと", "あー", "あのー", "あの", "うー"],
    "ko": ["어", "어어", "음", "아", "에", "으음"],
    "zh": ["呃", "额", "嗯", "啊", "哦", "唔"],
    "es": ["eh", "em", "mmm", "ah", "uh"],
    "fr": ["euh", "heu", "hum", "ah", "oh"],
    "de": ["äh", "ähm", "hm", "ah", "oh"],
    "pt": ["ah", "hum", "hã", "éé"],
}


def _key(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _plain(text: str) -> str:
    return re.sub(r"[ー〜~]+", "", _key(text))


def is_filler(word: str, lang: str | None) -> bool:
    """Whether a whole word is a hesitation in `lang` (unknown language: never). Stretched forms count (ummm)."""
    forms = FILLERS.get((lang or "").split("-")[0].lower())
    key = _key(word)
    if not forms or not key:
        return False
    stretched = _plain(word) or key
    for form in forms:
        base = _plain(form) or _key(form)
        if key == _key(form) or stretched == base:
            return True
        if base.isascii() and re.fullmatch("".join(f"{re.escape(c)}+" for c in base), stretched):
            return True
    return False


def _spaced(text: str) -> bool:
    return not UNSPACED.search(text)


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio() if a or b else 1.0


def _join(parts: Sequence[str], spaced: bool) -> str:
    text = (" " if spaced else "").join(parts)
    text = re.sub(r"\s+([,.!?;:、。！？])", r"\1", text)
    return re.sub(r"[\s,;:、]+$", "", re.sub(r"^[\s,.;:、。]+", "", text))


def complete_speech(printed: str, words: Sequence[Mapping], lang: str | None, *, strict: bool = False) -> dict | None:
    """The printed subtitle `printed` completed with the heard `words` ({word, start, end, probability?}) of the same
    moment, or None when the speech does not say it (then the subtitle stays as it is and the speech goes to the
    bottom). `{text, added, ignored, coverage, similarity}`: `added` are the words of the speech the subtitle left
    out, `ignored` the hesitations that were not taken.

    The two are aligned word by word (character by character for unspaced scripts). Only what the speech has and
    the subtitle lacks is added; what the subtitle has and the speech lacks stays; where they say something else (a
    name, a number, a negation) nothing is guessed: None."""
    spaced = _spaced(printed)
    b_tokens = printed.split() if spaced else [c for c in printed if not c.isspace()]
    heard = []
    for w in words:
        text = str(w["word"]).strip()
        if _key(text):
            heard.append((text, is_filler(text, lang), w.get("probability")))
    if not b_tokens or not heard:
        return None
    ignored = [t for t, fill, _ in heard if fill]
    if spaced:
        a_units = [(t, _key(t), p) for t, fill, p in heard if not fill]
    else:  # per character; a hesitation was removed whole
        a_units = [(c, _key(c), p) for t, fill, p in heard if not fill for c in t if _key(c)]
    if not a_units:
        return None
    b_keys = [_key(t) for t in b_tokens]
    matcher = SequenceMatcher(None, b_keys, [k for _, k, _ in a_units], autojunk=False)
    parts: list[str] = []
    added: list[str] = []
    equal = anchors = 0
    first = last = None
    for tag, b0, b1, a0, a1 in matcher.get_opcodes():
        if tag == "equal":
            parts += b_tokens[b0:b1]
            if spaced and a_units[a1 - 1][0] != b_tokens[b1 - 1] and re.search(r"[,.!?;:]$", a_units[a1 - 1][0]):
                parts[-1] = a_units[a1 - 1][0]  # the speech's own punctuation after the last word they share
            equal += sum(len(k) for k in b_keys[b0:b1])
            anchors += b1 - b0
        elif tag == "delete":
            parts += b_tokens[b0:b1]  # the subtitle has it, the speech lacks it: it stays
            continue
        elif tag == "insert":
            if any(p is not None and p < MIN_PROBABILITY for _, _, p in a_units[a0:a1]):
                return None  # a doubtful word is never made part of a subtitle
            parts += [t for t, _, _ in a_units[a0:a1]]
            added += [t for t, _, _ in a_units[a0:a1]]
            continue
        else:  # replace
            left, right = "".join(b_keys[b0:b1]), "".join(k for _, k, _ in a_units[a0:a1])
            ratio = _similar(left, right)
            if ratio < SIMILAR_WORD:
                return None  # they say something else: a name, a number, a negation. Nothing is guessed.
            parts += [t for t, _, _ in a_units[a0:a1]]
            equal += round(len(left) * ratio)
            anchors += 1
        first = a0 if first is None else first
        last = a1
    total = sum(len(k) for k in b_keys)
    if not total or not equal or first is None:
        return None
    coverage = equal / total
    span = "".join(k for _, k, _ in a_units[first:last])
    similarity = _similar("".join(b_keys), span) if span else 0.0
    if coverage < (STRICT if strict else MIN_COVERAGE) - 1e-9:
        return None
    if not (similarity >= (STRICT if strict else MIN_SIMILARITY) or (not strict and anchors >= 2)):
        return None
    cjk = len(UNSPACED.findall(printed))
    if (cjk and equal < MIN_CJK) or (not cjk and equal < MIN_LATIN and total >= MIN_LATIN):
        return None
    text = _join(["".join(parts)] if not spaced else parts, spaced)
    if not _key(text):
        return None
    return {
        "text": text,
        "added": added,
        "ignored": ignored,
        "coverage": round(coverage, 3),
        "similarity": round(similarity, 3),
    }


Word = tuple[int, int, dict]  # unit index, word index, the word


def _window(units: Sequence[Unit], start: float, end: float, taken: set[tuple[int, int]]) -> list[Word]:
    """The words that belong to the moment [start, end): those whose middle is in it, or that lie half in it."""
    out = []
    for ui, u in enumerate(units):
        for wi, w in enumerate(u.words):
            if (ui, wi) in taken:
                continue
            a, b = float(w["start"]), float(w["end"])
            if start - 1e-6 <= (a + b) / 2 < end + 1e-6 or min(b, end) - max(a, start) >= 0.5 * max(1e-6, b - a):
                out.append((ui, wi, w))
    return out


def _turn(units: Sequence[Unit], window: list[Word]) -> list[Word]:
    """The words of one voice and one stretch of speech: not across a speaker change or a long pause."""
    runs: list[list[Word]] = [[window[0]]]
    for item in window[1:]:
        prev = runs[-1][-1]
        gap = float(item[2]["start"]) - float(prev[2]["end"])
        if units[item[0]].voice != units[prev[0]].voice or gap > PAUSE_SEC:
            runs.append([item])
        else:
            runs[-1].append(item)
    return max(runs, key=lambda r: sum(len(_key(str(w["word"]))) for _, _, w in r))


def attach_speech(entries: Sequence[dict], units: Sequence[Unit]) -> tuple[list[dict], list[Unit]]:
    """(entries, the speech left over). A printed text that the speech says (`reason: speech`, from
    `lss.subs.burned.match_speech`) gets a `speech` record when the words can be completed (`complete_speech`): the
    entry is then one message to translate (`action: translate`) and the words it consumes leave the units.
    Otherwise it stays as it was (kept; the speech goes to the bottom) and `speech_note` says why."""
    taken: set[tuple[int, int]] = set()
    whole: set[int] = set()
    out = [dict(e) for e in entries]
    matched = [e for e in out if e.get("reason") == "speech" and e.get("action") == "keep"]
    for e in sorted(matched, key=lambda e: e["start"]):
        printed, strict = str(e["source_text"]), e["kind"] != "subtitle"
        window = _window(units, e["start"], e["end"], taken)
        got, words, lang, voice, heard = None, [], None, None, ""
        if window:
            words = _turn(units, window)
            lang, voice = units[words[0][0]].lang, units[words[0][0]].voice
            got = complete_speech(printed, [w for _, _, w in words], lang, strict=strict)
            heard = " ".join(str(w["word"]).strip() for _, _, w in words)
        else:  # no word times: one whole cue that the subtitle covers
            for ui, u in enumerate(units):
                shared = min(u.end, e["end"]) - max(u.start, e["start"])
                if not u.words and ui not in whole and shared > 0 and shared >= MIN_WHOLE_CUE * (u.end - u.start):
                    word = {"word": u.text, "start": u.start, "end": u.end}
                    got = complete_speech(printed, [word], u.lang, strict=strict)
                    words, lang, voice, heard = [(ui, -1, word)], u.lang, u.voice, u.text
                    break
        if not got:
            e["speech_note"] = "not_aligned"
            continue
        first, last = min(float(w["start"]) for _, _, w in words), max(float(w["end"]) for _, _, w in words)
        if strict:  # a title or a sign is almost always something else than what is said: the time must agree too
            union = max(last, e["end"]) - min(first, e["start"])
            if union <= 0 or (min(last, e["end"]) - max(first, e["start"])) / union < 0.8:
                e["speech_note"] = "title_time"
                continue
        taken |= {(ui, wi) for ui, wi, _ in words if wi >= 0}
        whole |= {ui for ui, wi, _ in words if wi < 0}
        e["action"] = "translate"
        e.pop("speech_note", None)
        e["speech"] = {
            "text": got["text"],
            "lang": lang,
            "voice": voice,
            "printed": printed,
            "heard": heard,
            "added": got["added"],
            "ignored": got["ignored"],
            "coverage": got["coverage"],
            "similarity": got["similarity"],
            "start": round(max(e["start"], first), 3),
            "end": round(min(e["end"], last), 3),
        }
    return out, _residual(units, taken, whole)


def _residual(units: Sequence[Unit], taken: set[tuple[int, int]], whole: set[int]) -> list[Unit]:
    """The speech that no printed text consumed: its words in runs, each run a unit again."""
    out: list[Unit] = []
    for ui, u in enumerate(units):
        if ui in whole:
            continue
        if not any((ui, wi) in taken for wi in range(len(u.words))):
            out.append(u)
            continue
        runs: list[list[dict]] = [[]]
        for wi, w in enumerate(u.words):
            if (ui, wi) in taken:
                runs.append([])
            else:
                runs[-1].append(w)
        for run in filter(None, runs):
            text = clean_text("".join(str(w["word"]) for w in run))
            if is_spoken(text):
                out.append(Unit(run[0]["start"], run[-1]["end"], text, u.lang, run, u.voice))
    return out
