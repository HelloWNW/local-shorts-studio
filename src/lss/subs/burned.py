"""OCR text stays in its own place. Match the source speech before translation, then track the box of each
remaining translation. Other captions keep clear of both translated and untranslated text.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from lss.asr.core import detect_script
from lss.asr.platform import normalize_lang
from lss.ocr.track import other_colour
from lss.subs.ass import Layout, TimedZone, Zone
from lss.subs.cues import Unit
from lss.subs.lines import rules_for, split_text
from lss.subs.restore import speech_eligible

REGION_ZONES: dict[str, Zone] = {"top": (0.08, 0.36), "middle": (0.38, 0.62), "bottom": (0.64, 0.88)}
# Without a box there is only an estimated centre (seen up to 0.12 too high), so the zone reaches further down.
BLOCK_ABOVE, BLOCK_BELOW = 0.055, 0.12
SAME_TEXT = 0.8  # similarity of a subtitle and a burned-in caption that say the same
MIN_SHARED = 4  # letters: a caption shown word by word is recognised from a part this long
OVERLAY = ("subtitle", "title", "scene")  # includes signs and labels
EDGE = 0.02  # of the frame: scene text this close to the edge is cut off (lss.ocr.track)
CORNER_X, CORNER_Y = 0.4, 0.2  # of the frame: scene text wholly inside such a corner is a watermark
MARK = re.compile(r"@\w|www\.|\.(com|net|tv|jp)\b", re.IGNORECASE)
# Scripts a reader of the output language reads: burned-in text in them stays visible (our copy of it is dropped).
READS = {"ja": {"Jpan", "Hani", "Hira", "Kana"}, "en": {"Latn"}}
LATIN_LANGS = {"en", "es", "fr", "de", "it", "pt", "nl", "tr", "pl", "sv", "id", "vi", "da", "no", "fi", "cs", "ro"}

# A read this short or this brief is more often a false read (a logo, a texture, a cut-off word) than text a viewer
# needs (pilot 2026-12-16): it stays in the picture, untranslated, and our texts keep clear of it.

ZONE_PAD_Y = 0.012  # of the frame: room above and below a text box (outline, shadow)
SAME_BOX = 0.001  # of the frame: boxes closer than this are the same
MOVE = 0.03  # of the frame: a box edge that moves further than this starts a new zone
RUN_EPS = 0.0005  # s: float noise only; OCR times have 3 decimals, and a 1 ms gap is a gap
UNSPACED_TEXT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def _run_text(text: object) -> str:
    """A stable spelling used while comparing adjacent OCR observations."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", str(text or "")).casefold())


def _run_compact(text: object) -> str:
    return "".join(c for c in _edge_core(text) if c.isalnum())


def _run_numbers(text: object) -> tuple[str, ...]:
    """Numbers are protected from the fuzzy OCR policy (3 must not become 8)."""
    return tuple(re.findall(r"\d+(?:[.,]\d+)*", _run_text(text)))


def _edge_core(text: object) -> str:
    """Remove only obvious OCR edge debris; ordinary edge numbers remain meaningful."""
    raw = str(text or "")
    chars = list(_run_text(text))
    # NFKC turns circled OCR clutter such as ① into the ASCII digit 1, so
    # detect the marker before normalisation.
    marked = any(unicodedata.category(char) == "No" for char in raw)
    clutter = set(" \t\r\n-–—|:;,.!?()[]{}<>\"'")
    while chars and (chars[0] in clutter or unicodedata.category(chars[0]) == "No"):
        chars.pop(0)
    while chars and (chars[-1] in clutter or unicodedata.category(chars[-1]) == "No"):
        chars.pop()
    # A circled marker may NFKC-normalise to a digit.  Only remove that digit
    # when the original edge was the corresponding marker; ordinary numeric
    # changes remain part of the reading.
    if marked:
        while chars and chars[0].isdigit() and any(unicodedata.category(c) == "No" for c in raw[:1]):
            chars.pop(0)
        while chars and chars[-1].isdigit() and any(unicodedata.category(c) == "No" for c in raw[-1:]):
            chars.pop()
    return "".join(chars)


def _edge_clutter(a: object, b: object) -> bool:
    """Allow a complete canonical reading inside repeated edge decoration."""
    left, right = _run_text(a), _run_text(b)
    if left == right:
        return True
    canonical, decorated = (left, right) if len(left) < len(right) else (right, left)
    if canonical not in decorated:
        return False
    prefix = decorated[: decorated.index(canonical)]
    suffix = decorated[decorated.index(canonical) + len(canonical) :]
    # Bracketed/circled edge marks are noise; alphabetic additions are a new
    # reading. A bare edge digit is a meaningful replacement (``title 1`` ->
    # ``title 2``), except when a non-ASCII marker makes it part of a repeated
    # decorated reading such as ``①title2``.
    edge = prefix + suffix
    marked = any(unicodedata.category(c) == "No" for c in decorated)
    return all(not c.isalpha() for c in edge) and (marked or not any(c.isdigit() for c in edge))


def _polarity(text: object) -> frozenset[str]:
    """Small, conservative set of polarity markers protected during replay."""
    value = _run_text(text)
    found: set[str] = set()
    if re.search(
        r"(?:not|never|without|cannot|can't|won't|don't|doesn't|didn't|isn't|aren't|wasn't|weren't|no)", value
    ):
        found.add("en-negative")
    if re.search(r"(?:ない|ません|ぬ|ず|ん|なかった|じゃない|ではない)", value):
        found.add("ja-negative")
    if re.search(r"(?:안|못|않|없|아니|마세요|지마)", value):
        found.add("ko-negative")
    if re.search(r"(?:不|没|無|没有|别)", value):
        found.add("zh-negative")
    return frozenset(found)


def _meaning_change(a: object, b: object) -> bool:
    """Do not treat a polarity-bearing reading as OCR damage."""
    left, right = _polarity(a), _polarity(b)
    return bool(left != right and (left or right))


def _near_syllable(a: str, b: str) -> bool:
    """Two Hangul syllables that differ in one of initial, vowel and final: what a damaged read looks like."""
    x, y = unicodedata.normalize("NFD", a), unicodedata.normalize("NFD", b)
    if not all("\uac00" <= c <= "\ud7a3" for c in (a, b)):
        return False
    return sum(p == q for p, q in zip(x.ljust(3), y.ljust(3), strict=True)) >= 2


def _bridged_fragment(fragment: object, canonical: object) -> bool:
    """A short OCR fragment may join only when it is visibly part of the run it bridges."""
    if _meaning_change(fragment, canonical):
        return False
    small, whole = _run_compact(fragment), _run_compact(canonical)
    if (
        not UNSPACED_TEXT.search(str(fragment))
        or not UNSPACED_TEXT.search(str(canonical))
        or len(small) < max(2, math.ceil(len(whole) / 2))
        or small == whole
    ):
        return False
    if _run_numbers(fragment) != _run_numbers(canonical):
        return False
    match = SequenceMatcher(None, whole, small, autojunk=False)
    if match.find_longest_match().size * 2 <= len(whole) or len(small) > len(whole) + 1:
        return False  # half a reading in common is a shared word, not the same text
    # Where nothing was lost, other letters are a rival reading unless each is a near miss of the one it replaces.
    return all(
        j2 - j1 < i2 - i1 or (j2 - j1 == i2 - i1 and all(map(_near_syllable, whole[i1:i2], small[j1:j2])))
        for tag, i1, i2, j1, j2 in match.get_opcodes()
        if tag == "replace"
    )


def _same_track(a: Mapping, b: Mapping) -> bool:
    """Whether two OCR rows can be adjacent observations of one printed run."""
    if a.get("kind") != b.get("kind"):
        return False
    if a.get("script") and b.get("script") and a.get("script") != b.get("script"):
        return False
    if int(a.get("lines") or 1) != int(b.get("lines") or 1):
        return False
    if other_colour(a.get("colour"), b.get("colour")):  # the same words by another speaker
        return False
    if a.get("source_lang") and b.get("source_lang") and a["source_lang"] != b["source_lang"]:
        return False
    # OCR variants can change the detected left/right edge when a glyph is
    # missed. Require strong overlap and a stable vertical track; a separate
    # text/number policy below still decides whether they are one run.
    ab, bb = a.get("box") or (), b.get("box") or ()
    if len(ab) != 4 or len(bb) != 4:
        return False
    ax, at, ar, abottom = map(float, ab)
    bx, bt, br, bbottom = map(float, bb)
    aw, bw = ar - ax, br - bx
    ah, bh = abottom - at, bbottom - bt
    x_overlap = min(ar, br) - max(ax, bx)
    y_overlap = min(abottom, bbottom) - max(at, bt)
    line_height = min(float(a.get("line_height") or ah), float(b.get("line_height") or bh))
    return (
        min(aw, bw) > 0
        and min(ah, bh) > 0
        and y_overlap >= 0.8 * min(ah, bh)
        and abs(ax - bx) <= max(0.5 * line_height, 0.01)
        and x_overlap >= 0.5 * min(aw, bw)
        and abs((at + abottom) / 2 - (bt + bbottom) / 2) <= max(MOVE, line_height)
    )


def _selected_reading(members: Sequence[Mapping]) -> str | None:
    """The complete reading shown longest in a run (confidence, then length, break ties). Bridged fragments and
    decorated spellings of another reading of the run do not compete."""
    full = [m for m in members if not m["bridged"]]
    keys = {_run_text(m["text"]) for m in full}
    shown: dict[str, list] = {}
    for m in full:
        key = _run_text(m["text"])
        if any(other != key and other in key and _edge_clutter(other, key) for other in keys):
            continue
        score = shown.setdefault(key, [0.0, 0.0, len(_run_compact(m["text"])), m["text"]])
        score[0] += m["sec"]
        score[1] = max(score[1], m["confidence"])
    if not shown:
        return None
    return max(shown.values(), key=lambda s: (round(s[0], 3), s[1], s[2]))[3]


def _member(block: Mapping, bridged: bool) -> dict:
    return {
        "text": str(block.get("text") or ""),
        "sec": float(block["end"]) - float(block["start"]),
        "confidence": float(block.get("confidence") or 0.0),
        "bridged": bridged,
    }


def _provenance(block: Mapping) -> dict:
    return {
        **({"member": block["member"]} if "member" in block else {}),
        "id": block.get("id"),
        "start": float(block["start"]),
        "end": float(block["end"]),
        "text": str(block.get("text") or ""),
        "box": [float(x) for x in block["box"]],
        "frames": [
            {"t": float(frame["t"]), "box": [float(x) for x in frame["box"]]} for frame in block.get("frames") or []
        ],
    }


def reconcile_runs(blocks: Sequence[Mapping]) -> list[dict]:
    """Reconcile frame-rounded OCR observations into conservative visible runs.

    A canonical read may absorb close OCR spellings and edge clutter.  A
    short read that is a strict fragment of the canonical text is absorbed
    only when it is bridged by the same run on both sides.  This deliberately
    does not use generic fuzzy matching across time: a real word/number
    change, a box move, a gap, or a different kind remains a new run.
    """
    indexed = [(n, dict(b)) for n, b in enumerate(blocks)]
    ordered = sorted(indexed, key=lambda nb: (float(nb[1]["start"]), float(nb[1]["end"]), nb[0]))
    out: list[dict] = []
    rejected: list[dict] = []

    def variant(block: Mapping, run: Mapping, text: str) -> bool:
        """The same visible text, or edge clutter around it that was read at least twice on this track."""
        a, b = _run_text(block.get("text")), _run_text(text)
        if a == b:
            return True
        if not _edge_clutter(a, b):
            return False
        decorated = max(a, b, key=len)
        return sum(_run_text(x.get("text")) == decorated and _same_track(run, x) for _, x in ordered) >= 2

    for index, (order, block) in enumerate(ordered):
        spatial = [
            run
            for run in out
            if _same_track(run, block)
            and float(block["start"]) <= float(run["end"]) + RUN_EPS
            and float(block["end"]) >= float(run["start"]) - RUN_EPS
        ]
        candidate = spatial[-1] if len(spatial) == 1 else None
        if len(spatial) > 1:
            rejected.append({"id": block.get("id"), "start": float(block["start"]), "reason": "ambiguous_track"})
        canonical = candidate.get("_canonical_text") if candidate else None
        joins = bool(candidate and any(variant(block, candidate, text) for text in candidate["_variants"]))
        bridged = False
        if not joins and candidate and canonical:
            # Look through a short chain of partial reads for the next stable
            # anchor.  The chain is accepted only if every intervening read is
            # a fragment of the same canonical text and the anchor is a close
            # variant; an unrelated run has no such bridge.
            bridge_sec = 0.0
            for anchor in range(index + 1, len(ordered)):
                _, following = ordered[anchor]
                if (
                    not _same_track(candidate, following)
                    or float(following["start"]) > float(ordered[anchor - 1][1]["end"]) + RUN_EPS
                ):
                    break
                previous = ordered[anchor - 1][1]
                bridge_sec += max(0.0, float(previous["end"]) - float(previous["start"]))
                if any(variant(following, candidate, text) for text in candidate["_variants"]):
                    bridged = True
                    joins = bridge_sec <= 1.0 and all(
                        _bridged_fragment(ordered[n][1].get("text"), canonical) for n in range(index, anchor)
                    )
                    break
                if not _bridged_fragment(following.get("text"), canonical):
                    break
        if not joins:
            if candidate:
                rejected.append({"id": block.get("id"), "start": float(block["start"]), "reason": "reading_boundary"})
            candidate = None
        if candidate is None:
            item = dict(block)
            item["provenance"] = [_provenance(block)]
            item["_canonical_text"] = str(block.get("text") or "")
            item["_variants"] = [str(block.get("text") or "")]
            item["_members"] = [_member(block, False)]
            item["_run_order"] = order
            out.append(item)
            continue
        run = candidate
        run["start"] = min(float(run["start"]), float(block["start"]))
        run["end"] = max(float(run["end"]), float(block["end"]))
        run["frames"] = [*(run.get("frames") or []), *(block.get("frames") or [])]
        run["provenance"].append(_provenance(block))
        run["_variants"].append(str(block.get("text") or ""))
        run["_members"].append(_member(block, bridged))
        if len(_run_compact(block.get("text"))) > len(_run_compact(run.get("_canonical_text"))) and not _edge_clutter(
            block.get("text"), run.get("_canonical_text")
        ):
            run["_canonical_text"] = str(block.get("text") or "")
            run["text"] = block.get("text")
    # Keep the detector's record order.  It is part of the JSON contract and
    # also keeps unrelated overlays in their original layer order.
    out.sort(key=lambda item: item["_run_order"])
    for item in out:
        canonical = item.pop("_canonical_text", item.get("text"))
        item["text"] = _selected_reading(item.pop("_members")) or canonical
        item.pop("_variants", None)
        item.pop("_run_order", None)
        item["rejected_boundaries"] = list(rejected)
    return out


def _letters(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def same_text(subtitle: str, caption: str) -> bool:
    """Whether a burned-in caption says what the subtitle says: all of it, or a part (captions shown word by word)."""
    a, b = _letters(subtitle), _letters(caption)
    if not a or not b:
        return False
    match = SequenceMatcher(None, a, b, autojunk=False)
    if match.ratio() >= SAME_TEXT:
        return True
    # One ASR sentence often spans several very short OCR blocks. Require most of the *caption*, so a
    # single word in common with a longer on-screen joke cannot erase the joke.
    shared = match.find_longest_match()
    if shared.size >= max(MIN_SHARED, SAME_TEXT * len(b)):
        return True
    # Conversely a scrolling subtitle can span several sentences, only part of which ASR recognised.
    # A long matching phrase at opposite ends is strong evidence even across a sentence boundary.
    return shared.size >= 9 and (
        (shared.a == 0 and shared.b + shared.size == len(b)) or (shared.b == 0 and shared.a + shared.size == len(a))
    )


def match_speech(entries: Sequence[dict], speech: Sequence[Unit]) -> list[dict]:
    """Keep the speaker cue. Suppress only the OCR versions that repeat overlapping source speech.
    Split a changing block only when needed, preserving the first full-view time of every remaining state."""
    out = []
    for entry in entries:
        if entry.get("reason") == "cut_off_or_mark":  # a creator's mark or a cut-off word is never speech
            out.append(entry)
            continue
        parts, matched = [], False
        for a, b, src, text in versions(entry):
            heard = [u.text for u in speech if u.start < b and u.end > a]
            part = {**entry, "start": a, "end": b, "source_text": src, "text": text}
            part.pop("states", None)
            if same_text(" ".join(heard), src) or any(same_text(line, src) for line in heard):
                matched = True
                part.update(action="keep", reason="speech", text=None)
            parts.append(part)
        if matched:
            for part in parts:
                part["frames"] = [f for f in entry.get("frames", []) if part["start"] <= f["t"] < part["end"]]
            out.extend(parts)
        else:
            out.append(entry)
    return out


def speech_matches(entries: Sequence[dict] | None) -> list[dict]:
    out = []
    for e in entries or []:
        if e.get("claimed_states"):
            for a, b, src, _ in versions(e):
                if round(a, 3) in e["claimed_states"]:
                    out.append(
                        {
                            "id": e.get("id"),
                            "start": a,
                            "end": b,
                            "source_text": src,
                            "members": [r.get("id") for r in e.get("rows") or []] or [e.get("id")],
                        }
                    )
        elif e.get("reason") == "speech":
            out.append({k: e.get(k) for k in ("id", "start", "end", "source_text")})
    return out


# --- what to do with each text ---------------------------------------------------------------------------------------


def source_lang(block: Mapping, speech_lang: str | None) -> str | None:
    """The language of a text: its script's language, or for Latin text the language of the speech if that is
    written in Latin letters too (else unknown: the translator works it out)."""
    if block.get("lang"):
        return str(block["lang"])
    if block.get("script") == "Latn" and speech_lang in LATIN_LANGS:
        return speech_lang
    return None


def readable(text: str, lang: str) -> bool:
    return detect_script(text) in READS.get(lang, set())


def plan(ocr: Mapping | None, lang: str, speech_lang: str | None = None) -> list[dict]:
    """Classify source text before speech matching. Already readable and unreliable OCR stays untouched."""
    out = []
    # Keep each detector row independent until speech claims have been frozen.
    # Reconciling here can join two OCR states that belong to different spoken
    # sentences and changes the geometry used by matching.
    for b in (ocr or {}).get("blocks") or []:
        if b.get("kind") not in OVERLAY or not _letters(str(b.get("text") or "")):
            continue
        box = [float(x) for x in b["box"]]
        keep = readable(b["text"], lang)
        false_read = False  # one rule only: the OCR minimum of still frames
        leave = b["kind"] == "scene" and _leave_alone(str(b["text"]), box)
        states = [{"t": float(x["t"]), "source_text": str(x["text"])} for x in b.get("states") or []]
        out.append(
            {
                "id": b.get("id"),
                "start": float(b["start"]),
                "end": float(b["end"]),
                "kind": b["kind"],
                "source_text": b["text"],
                "source_lang": source_lang(b, speech_lang),
                "script": b.get("script"),
                "text": None,
                "action": "keep" if keep or false_read or leave else "translate",
                **(
                    {"reason": "false_read" if false_read else "cut_off_or_mark"}
                    if not keep and (false_read or leave)
                    else {}
                ),
                **({"states": states} if states else {}),
                "lines": int(b.get("lines") or 1),
                "line_height": float(b.get("line_height") or (box[3] - box[1]) / int(b.get("lines") or 1)),
                "box": box,
                **({"colour": b["colour"]} if b.get("colour") else {}),
                "frames": [{"t": float(f["t"]), "box": [float(x) for x in f["box"]]} for f in b.get("frames") or []],
                "provenance": b.get("provenance") or [_provenance(b)],
            }
        )
    return _drop_parts(out)


def _leave_alone(text: str, box: Sequence[float]) -> bool:
    """Scene text a box must not cover: cut off by the frame (part of a word), or a creator's mark (a handle, a web
    address, small text in a corner of the frame), which is the credit of the video."""
    left, top, right, bottom = box
    cut = left < EDGE or top < EDGE or right > 1 - EDGE or bottom > 1 - EDGE
    corner = (right < CORNER_X or left > 1 - CORNER_X) and (bottom < CORNER_Y or top > 1 - CORNER_Y)
    return cut or corner or bool(MARK.search(text))


def versions(entry: Mapping) -> list[tuple[float, float, str, str | None]]:
    """(start, end, source text, translation) of what an overlay text says over time: one per state of a text that
    grows line by line (each from its first full view), else one for its whole time."""
    states = entry.get("states") or []
    if not states:
        return [(float(entry["start"]), float(entry["end"]), str(entry["source_text"]), entry.get("text"))]
    ends = [float(x["t"]) for x in states[1:]] + [float(entry["end"])]
    return [(float(x["t"]), end, str(x["source_text"]), x.get("text")) for x, end in zip(states, ends, strict=True)]


def readable_starts(entry: Mapping, lang: str) -> set[float]:
    """Start times of the states already in the output language: they are never translated. Print that is translated
    instead of the speech (`print_mode`) has a known language, which counts, not its script."""
    if entry.get("print_mode") and entry.get("source_lang"):
        same = normalize_lang(entry["source_lang"]) == normalize_lang(lang)
        return {round(a, 3) for a, _, _, _ in versions(entry)} if same else set()
    return {round(a, 3) for a, _, src, _ in versions(entry) if readable(src, lang)}


def state_runs(entries: Sequence[Mapping], skip: Mapping[int, set], clip_end: float | None = None) -> list[dict]:
    """The one rule of what one printed reading is and how long it is shown (live, the slot check and the stage).

    Every state of every text to translate, without those starting at a time in `skip[index of its entry]`, clipped to
    the clip, is joined by `reconcile_runs`. `members` of a run are its (entry index, state index) pairs."""
    rows = []
    for i, e in enumerate(entries):
        if e.get("action") != "translate":
            continue
        for n, (a, b, source, _) in enumerate(versions(e)):
            start, end = max(0.0, a), b if clip_end is None else min(b, clip_end)
            if round(a, 3) in skip.get(i, ()) or end <= start:
                continue
            rows.append(
                {
                    **{k: e.get(k) for k in ("id", "kind", "lines", "line_height", "script", "source_lang", "colour")},
                    "box": e.get("box") or [0.0, 0.0, 1.0, 1.0],  # states of one text share its place
                    "confidence": e.get("confidence"),
                    "start": start,
                    "end": end,
                    "text": source,
                    "member": (i, n),
                }
            )
    runs = reconcile_runs(rows)
    for run in runs:
        run["members"] = [p["member"] for p in run["provenance"]]
    return runs


def eligible(run: Mapping, min_sec: float) -> bool:
    """Shown longer (strictly) than `min_sec`, to the millisecond."""
    return round((float(run["end"]) - float(run["start"])) * 1000) > round(float(min_sec) * 1000)


def run_min_sec(entry: Mapping, run: Mapping, min_sec: float) -> float:
    """How long a run of `entry` must be shown longer than to be translated. Where the print replaces the speech
    (`print_mode`), subtitles and titles are translated however short; notes and scene text keep `min_sec`."""
    kind = str(run.get("kind"))
    if entry.get("print_mode") and (kind == "title" or speech_eligible(kind, str(run.get("text") or ""))):
        return 0.0
    return min_sec


def live(entry: Mapping) -> list[bool]:
    """For each of `versions(entry)`: whether it is translated. Printed text without a spoken sentence (rule d) is
    translated only when its reading is shown longer than the entry's `min_sec` (strictly); shorter text is only
    blurred."""
    vs = versions(entry)
    gate = entry.get("min_sec")
    claimed = set(entry.get("claimed_states") or []) | set(entry.get("readable_states") or [])
    if gate is None:
        return [round(a, 3) not in claimed for a, _, _, _ in vs]
    runs = state_runs([{**entry, "action": "translate"}], {0: claimed}, entry.get("clip_end"))
    on = {n for run in runs if eligible(run, run_min_sec(entry, run, gate)) for _, n in run["members"]}
    return [n in on for n in range(len(vs))]


def _drop_parts(entries: list[dict]) -> list[dict]:
    """A text the OCR also read on its own while it is a part of a larger text to translate (a list item tracked
    apart for a moment) is not translated twice: it is kept."""
    for e in entries:
        if e["action"] != "translate":
            continue
        own = _letters(e["source_text"])
        for other in entries:
            if other is e or other["action"] != "translate" or len(_letters(other["source_text"])) <= len(own):
                continue
            if not _cross(e["box"], other["box"]):
                continue  # the same words on another line are their own text
            if any(a < e["end"] and b > e["start"] and own in _letters(src) for a, b, src, _ in versions(other)):
                e["action"], e["reason"] = "keep", "part_of_other"
                break
    return entries


def _cross(a: Sequence[float], b: Sequence[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def units(entries: Sequence[Mapping]) -> list[Unit]:
    """What to translate of the overlay texts to translate, in their order: each state (else the text), with its
    first full-view time. A caption is one unit (the rows of a title are one text); a printed subtitle completed with
    the speech (`speech`, lss.subs.place) is one `matched_speech` unit in the voice of its speaker."""
    out = []
    for e in entries:
        if e["action"] != "translate":
            continue
        if sp := e.get("speech"):
            out.append(
                Unit(sp["start"], sp["end"], sp["text"], sp.get("lang"), voice=sp.get("voice"), kind="matched_speech")
            )
            continue
        out += [
            Unit(a, b, src, e.get("source_lang"), kind="caption")
            for (a, b, src, _), ok in zip(versions(e), live(e), strict=True)
            if ok
        ]
    return out


def needs_translation(ocr: Mapping | None, lang: str, min_sec: float = 3.0, speech: bool = False) -> bool:
    """Whether the overlay text needs the text model: a text to translate that is shown longer than `min_sec`
    (rule d: a shorter one is only blurred), or, when there is speech (`speech`), any printed subtitle, which may
    show a sentence that is restored (lss.subs.restore)."""
    if speech and any(e["action"] == "translate" and e["kind"] == "subtitle" for e in plan(ocr, lang)):
        return True
    from lss.subs.place import group_captions

    # Planned as the stage plans it: every state is read on its own, readable states are left out.
    entries = group_captions(plan(ocr, ""))
    skip = {i: readable_starts(e, lang) for i, e in enumerate(entries)}
    return any(eligible(run, min_sec) for run in state_runs(entries, skip))


def usable(source: str, text: str, lang: str) -> bool:
    """Whether a translation is worth a caption: real words, not the original again, in the output language's
    script (a licence plate "translated" into the same letters is not)."""
    letters = _letters(text)
    return bool(letters) and letters != _letters(source) and (lang not in READS or readable(text, lang))


def translated(entries: Sequence[dict], texts: Sequence[str], lang: str | None = None) -> list[dict]:
    """`entries` with the translations of those to translate (`texts`: one per item of `units`, in order). A
    translation that is not usable (see `usable`) gives no caption; a text without any is kept as it is."""
    out, it = [], iter(texts)
    for e in entries:
        e = dict(e)
        if e["action"] == "translate" and e.get("speech"):
            text = next(it)
            if _letters(text):
                e["text"] = text
            else:  # nothing usable came back: the printed subtitle stays and the speech goes to the bottom
                e["action"], e["reason"] = "keep", "speech"
                e.pop("speech", None)
        elif e["action"] == "translate":
            got = [(src, next(it) if on else None) for (_, _, src, _), on in zip(versions(e), live(e), strict=True)]
            ok = [text if text is not None and usable(src, text, lang or "") else None for src, text in got]
            if e.get("states"):
                e["states"] = [{**x, "text": t} for x, t in zip(e["states"], ok, strict=True)]
            if ok[-1] is not None:
                e["text"] = ok[-1]
            elif any(ok):
                e["text"] = next(t for t in reversed(ok) if t)
            else:
                e["action"], e["reason"] = "keep", "no_usable_translation"
                e.pop("states", None) if not e.get("states") else None
        out.append(e)
    return out


# --- where -----------------------------------------------------------------------------------------------------------


def _union(boxes: Sequence[Sequence[float]]) -> list[float]:
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _grows(box: Sequence[float], by: Sequence[float]) -> bool:
    """Whether adding the box `by` moves an edge of `box` outward by more than MOVE."""
    grown = _union([box, by])
    return any(abs(a - b) > MOVE for a, b in zip(grown, box, strict=True))


def _pieces(entry: Mapping) -> list[tuple[float, float, list[float]]]:
    """(start, end, box) of the stretches in which the text's box stays put. A new piece starts where the box grows
    or moves by more than MOVE (a caption shown word by word, a moving title),
    halfway between samples. A box that shrinks for a frame (the detector cut off part of the text)
    does not shrink the piece."""
    frames = sorted(entry.get("frames") or [], key=lambda f: f["t"])
    if not frames:
        frames = [{"t": (entry["start"] + entry["end"]) / 2, "box": entry["box"]}]
    groups: list[list[dict]] = []
    for f in frames:
        if groups and not _grows(_union([g["box"] for g in groups[-1]]), f["box"]):
            groups[-1].append(f)
        else:
            groups.append([f])
    out = []
    for i, g in enumerate(groups):
        start = entry["start"] if i == 0 else (groups[i - 1][-1]["t"] + g[0]["t"]) / 2
        end = entry["end"] if i == len(groups) - 1 else (g[-1]["t"] + groups[i + 1][0]["t"]) / 2
        out.append((start, end, _union([f["box"] for f in g])))
    return out


def active_boxes(entry: Mapping) -> list[tuple[float, float, list[float]]]:
    """(start, end, box) of the stretches in which the line's own box stays the same: each stored box holds from its
    time until the next stored one (the OCR writes a frame on both sides of a change). Equal neighbours are one.
    Nothing is grown or merged: the centre of a translation follows the line, not the union of its states."""
    frames = sorted(entry.get("frames") or [], key=lambda f: f["t"])
    if not frames:
        return [(float(entry["start"]), float(entry["end"]), [float(x) for x in entry["box"]])]
    out: list[tuple[float, float, list[float]]] = []
    for i, f in enumerate(frames):
        a = float(entry["start"]) if i == 0 else float(f["t"])
        b = float(entry["end"]) if i == len(frames) - 1 else float(frames[i + 1]["t"])
        box = [float(x) for x in f["box"]]
        if out and all(abs(p - q) <= SAME_BOX for p, q in zip(out[-1][2], box, strict=True)):
            out[-1] = (out[-1][0], b, out[-1][2])
        else:
            out.append((a, b, box))
    return out


def box_slices(entry: Mapping) -> list[tuple[float, float, list[float], list[list[float]]]]:
    """(start, end, box, [box of each printed row]) of the stretches in which the text's boxes stay the same. A text of
    one row has one row box; a caption of several rows (lss.subs.place) has the union as its box."""
    if entry.get("slices"):
        return [
            (float(x["start"]), float(x["end"]), _union(x["boxes"]), [list(map(float, b)) for b in x["boxes"]])
            for x in entry["slices"]
        ]
    return [(a, b, box, [box]) for a, b, box in active_boxes(entry)]


def _beside(entries: Sequence[Mapping] | None, skip: set, start: float, end: float) -> list[tuple]:
    """The other texts of the picture in [start, end): (start, end, box, id). Each row of a caption counts apart."""
    out = []
    for e in entries or []:
        if e.get("id") in skip:
            continue
        for x, y, _, rows in box_slices(e):
            if x < end and y > start:
                out += [(x, y, box, e.get("id")) for box in rows]
    return out


def own_ids(entry: Mapping) -> set:
    return {entry.get("id"), *(r.get("id") for r in entry.get("rows") or [])}


def overlay_texts(entries: Sequence[Mapping] | None, lang: str, duration: float) -> list[dict]:
    """Our translations of the overlay text, whole ({start, end, limit, text, source_text, source: "overlay", boxes}):
    drawn over the original, from the moment it (or the state of a text that grows line by line) is fully on screen,
    for as long as it is there. A translation that can't be read in that time is left out. Subtitles completed with
    the speech are not here: they are speech (`placements`)."""
    rules, out = rules_for(lang), []
    for e in entries or []:
        if e.get("action") != "translate" or not e.get("box") or e.get("speech"):
            continue
        for (a, b, src, text), on in zip(versions(e), live(e), strict=True):
            start, end = max(0.0, a), min(b, duration)
            if (
                not on
                or not text
                or not usable(src, str(text), lang)
                or (e.get("min_sec") is None and end - start < rules.min_sec - 1e-6)
            ):
                continue
            # Print that replaces the speech: up exactly while the original is, however short that is.
            fixed = bool(e.get("print_mode")) and not run_min_sec(e, {"kind": e.get("kind"), "text": src}, 1.0)
            out.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "limit": round(end, 3),
                    "text": str(text),
                    "source_text": src,
                    "source": "overlay",
                    "id": e.get("id"),
                    "state": round(a, 3),
                    "boxes": [(x, y, box, rows) if e.get("rows") else (x, y, box) for x, y, box, rows in box_slices(e)],
                }
                | ({"fixed": True} if fixed else {})
            )
    for c in out:  # the other texts of the picture at the same time: a box keeps its margin off them
        own = next((own_ids(e) for e in entries or [] if e.get("id") == c["id"]), {c["id"]})
        if beside := _beside(entries, own, c["start"], c["end"]):
            c["beside"] = beside
    return out


def _average_track(e: Mapping) -> list[tuple]:
    """The boxes a translation is drawn on: where the text is, or for a text that moves the average position (one box
    for the whole time, owner decision 7)."""
    slices = box_slices(e)
    if len(slices) > 1:
        total = sum(max(1e-6, b - a) for a, b, _, _ in slices)
        box = [round(sum(max(1e-6, b - a) * x[0][k] for a, b, *x in slices) / total, 6) for k in range(4)]
        a, b = slices[0][0], slices[-1][1]
        return [(a, b, box, [box]) if e.get("rows") else (a, b, box)]
    return [(x, y, box, rows) if e.get("rows") else (x, y, box) for x, y, box, rows in slices]


def placements(entries: Sequence[Mapping] | None) -> list[dict]:
    """The printed subtitles completed with the speech, as records for cues.json: where each is (boxes over time, with
    the box of each row), what it says and why. The cues of the speech carry its `id` (`placement`); the render draws
    them there, and at the bottom when they cannot be drawn."""
    out = []
    for e in entries or []:
        sp = e.get("speech")
        if e.get("action") != "translate" or not sp or not e.get("text"):
            continue
        out.append(
            {
                "id": f"p{e.get('id')}@{round(float(sp['start']) * 1000)}",
                "kind": "matched_speech",
                "line": e.get("id"),
                "members": [r.get("id") for r in e.get("rows") or []] or [e.get("id")],
                "start": sp["start"],
                "end": sp["end"],
                "source_interval": [round(float(e["start"]), 3), round(float(e["end"]), 3)],
                "source_text": sp["text"],
                "printed": sp["printed"],
                "heard": sp["heard"],
                "added": sp["added"],
                "ignored": sp["ignored"],
                "coverage": sp["coverage"],
                "similarity": sp["similarity"],
                "voice": sp.get("voice"),
                "text": e["text"],
                "boxes": [[a, b, box, rows] for a, b, box, rows in box_slices(e)],
                "beside": [list(x) for x in _beside(entries, own_ids(e), sp["start"], sp["end"])],
            }
        )
    return out


def on_screen(entries: Sequence[Mapping] | None, lang: str, duration: float) -> list[dict]:
    """`overlay_texts` laid out by the line rules: a long text becomes several captions in a row."""
    rules, out = rules_for(lang), []
    for c in overlay_texts(entries, lang, duration):
        pieces = split_text(c["text"], rules)
        size, done = sum(map(len, pieces)), 0
        for p in pieces:
            x, y = (c["start"] + (c["end"] - c["start"]) * k / size for k in (done, done + len(p)))
            out.append({**{k: v for k, v in c.items() if k != "limit"}, "start": round(x, 3), "end": round(y, 3),
                        "text": p})  # fmt: skip
            done += len(p)
    return out


def _info(scene: Mapping | None) -> Mapping:
    info = (scene or {}).get("burned_in_text") or {}
    return info if info.get("present") else {}


def zones(entries: Sequence[Mapping] | None, scene: Mapping | None, layout: Layout) -> list[TimedZone]:
    """Canvas y ranges with burned-in overlay text, and when: each text for exactly its time, following its box.
    Without OCR (`entries` None): the vision model's estimate from scene.json, for the whole clip."""
    if entries is None:
        return burned_in_zones(scene, layout)
    return [
        (round(start, 3), round(end, 3), (layout.y(max(0.0, top - pad)), layout.y(min(1.0, bottom + pad))))
        for e in entries
        for start, end, (_, top, _, bottom) in _pieces(e)
        for pad in [ZONE_PAD_Y]
    ]


def burned_in_zones(scene: Mapping | None, layout: Layout) -> list[TimedZone]:
    """The rough zones of scene.json `burned_in_text` (jobs without ocr.json): one per estimated block height, else
    the region where text was seen most; for the whole clip, since sampled frames say little about the time."""
    info = _info(scene)
    found: list[Zone] = [
        (float(b["y"]) - BLOCK_ABOVE, float(b["y"]) + BLOCK_BELOW)
        for b in sorted(info.get("blocks") or [], key=lambda b: b.get("y") or 0.0)
        if b.get("y") is not None
    ]
    if not found and info.get("region") in REGION_ZONES:
        found = [REGION_ZONES[info["region"]]]
    return [(0.0, math.inf, (layout.y(a), layout.y(b))) for a, b in found]


def subject_zones(scene: Mapping | None, layout: Layout) -> list[TimedZone]:
    """Canvas y ranges of the main subject (scene.json `subjects`, one box per sampled frame), each for the time
    from halfway to the frame before to halfway to the frame after."""
    found = sorted(
        (float(s["t"]), float(s["top"]), float(s["bottom"]))
        for s in (scene or {}).get("subjects") or []
        if isinstance(s, Mapping) and s.get("t") is not None and s.get("top") is not None
    )
    out: list[TimedZone] = []
    for i, (t, top, bottom) in enumerate(found):
        start = 0.0 if i == 0 else (found[i - 1][0] + t) / 2
        end = math.inf if i == len(found) - 1 else (t + found[i + 1][0]) / 2
        out.append((start, end, (layout.y(top), layout.y(bottom))))
    return out
