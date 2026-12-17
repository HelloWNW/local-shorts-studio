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
from lss.subs.ass import Layout, TimedZone, Zone
from lss.subs.cues import Unit
from lss.subs.lines import rules_for, split_text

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
                "frames": [{"t": float(f["t"]), "box": [float(x) for x in f["box"]]} for f in b.get("frames") or []],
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


def live(entry: Mapping) -> list[bool]:
    """For each of `versions(entry)`: whether it is translated. Printed text without a spoken sentence (rule d) is
    translated only when it is shown longer than the entry's `min_sec` (strictly); shorter text is only blurred."""
    vs = versions(entry)
    gate = entry.get("min_sec")
    claimed = set(entry.get("claimed_states") or []) | set(entry.get("readable_states") or [])
    clip_end = entry.get("clip_end")
    return [
        round(a, 3) not in claimed
        and (
            gate is None
            or round((min(b, clip_end) if clip_end is not None else b) * 1000) - round(max(0.0, a) * 1000)
            > round(float(gate) * 1000)
        )
        for a, b, _, _ in vs
    ]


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
    return any(
        e["action"] == "translate"
        and ((speech and e["kind"] == "subtitle") or round((e["end"] - e["start"]) * 1000) > round(min_sec * 1000))
        for e in plan(ocr, lang)
    )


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
