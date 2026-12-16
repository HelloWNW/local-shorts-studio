"""Text that is already in the picture: what to do with it, where it is, and which subtitles repeat it.

The ocr stage (lss.ocr, ocr/ocr.json) finds every text with its box in each sampled frame and its exact time. Overlay
text an editor put on the video (subtitles, titles) stays visible: our texts keep clear of it for exactly the time it
is there, following its box (`zones`). When the viewer of the output language cannot read it, our translation is shown
as a dialogue caption for the same time, in a free place (`plan` -> `translated` -> `on_screen`). Text that is part
of the scene (signs, labels) is left alone.

Jobs from before the ocr stage only have the vision model's rough region (scene.json `burned_in_text`): their texts
keep clear of that region for the whole clip.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher

from lss.asr.core import detect_script
from lss.subs.ass import Layout, TimedZone, Zone
from lss.subs.cues import Unit
from lss.subs.lines import reading_sec, rules_for, split_text

REGION_ZONES: dict[str, Zone] = {"top": (0.08, 0.36), "middle": (0.38, 0.62), "bottom": (0.64, 0.88)}
# Without a box there is only an estimated centre (seen up to 0.12 too high), so the zone reaches further down.
BLOCK_ABOVE, BLOCK_BELOW = 0.055, 0.12
SAME_TEXT = 0.8  # similarity of a subtitle and a burned-in caption that say the same
MIN_SHARED = 4  # letters: a caption shown word by word is recognised from a part this long
MIN_SHARE = 0.25  # of the subtitle
NEAR_SEC = 0.5
OVERLAY = ("subtitle", "title")  # ocr.json kinds an editor put on the video
# Scripts a reader of the output language reads: burned-in text in them stays visible (our copy of it is dropped).
READS = {"ja": {"Jpan", "Hani", "Hira", "Kana"}, "en": {"Latn"}}
LATIN_LANGS = {"en", "es", "fr", "de", "it", "pt", "nl", "tr", "pl", "sv", "id", "vi", "da", "no", "fi", "cs", "ro"}

# A read this short or this brief is more often a false read (a logo, a texture, a cut-off word) than text a viewer
# needs (pilot 2026-12-16): it stays in the picture, untranslated, and our texts keep clear of it.
MIN_LETTERS, MIN_TEXT_SEC = 2, 0.6
READ_MARGIN_SEC = 0.5  # a translation stays up this much longer than its reading time, within the source's time
OVERLAY_MIN_SEC = 1.5  # and at least this long (the eye has to find it), if the source is there that long

ZONE_PAD_Y = 0.012  # of the frame: room above and below a text box (outline, shadow)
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
    shared = match.find_longest_match().size
    return shared >= max(MIN_SHARED, MIN_SHARE * len(a)) and shared >= SAME_TEXT * min(len(a), len(b))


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
    """The overlay texts of ocr.json, each with `action`: "translate" (our translation into `lang` is shown as a
    caption; `text` is filled in by `translated`) or "keep" (the viewer reads it). Both stay in the picture. Text that
    is part of the scene is not listed."""
    out = []
    for b in (ocr or {}).get("blocks") or []:
        if b.get("kind") not in OVERLAY or not _letters(str(b.get("text") or "")):
            continue
        box = [float(x) for x in b["box"]]
        keep = readable(b["text"], lang)
        false_read = len(_letters(b["text"])) < MIN_LETTERS or float(b["end"]) - float(b["start"]) < MIN_TEXT_SEC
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
                "action": "keep" if keep or false_read else "translate",
                **({"reason": "false_read"} if false_read and not keep else {}),
                **({"states": states} if states else {}),
                "lines": int(b.get("lines") or 1),
                "line_height": float(b.get("line_height") or (box[3] - box[1]) / int(b.get("lines") or 1)),
                "box": box,
                "frames": [{"t": float(f["t"]), "box": [float(x) for x in f["box"]]} for f in b.get("frames") or []],
            }
        )
    return _drop_parts(out)


def versions(entry: Mapping) -> list[tuple[float, float, str, str | None]]:
    """(start, end, source text, translation) of what an overlay text says over time: one per state of a text that
    grows line by line (each from its first full view), else one for its whole time."""
    states = entry.get("states") or []
    if not states:
        return [(float(entry["start"]), float(entry["end"]), str(entry["source_text"]), entry.get("text"))]
    ends = [float(x["t"]) for x in states[1:]] + [float(entry["end"])]
    return [(float(x["t"]), end, str(x["source_text"]), x.get("text")) for x, end in zip(states, ends, strict=True)]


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
            if any(a < e["end"] and b > e["start"] and own in _letters(src) for a, b, src, _ in versions(other)):
                e["action"], e["reason"] = "keep", "part_of_other"
                break
    return entries


def units(entries: Sequence[Mapping]) -> list[Unit]:
    """What to translate of the overlay texts to translate, in their order: each state (else the text), with its
    first full-view time."""
    return [
        Unit(a, b, src, e.get("source_lang"))
        for e in entries
        if e["action"] == "translate"
        for a, b, src, _ in versions(e)
    ]


def needs_translation(ocr: Mapping | None, lang: str) -> bool:
    return any(e["action"] == "translate" for e in plan(ocr, lang))


def usable(source: str, text: str, lang: str) -> bool:
    """Whether a translation is worth a caption: real words, not the original again, in the output language's
    script (a licence plate "translated" into the same letters is not)."""
    letters = _letters(text)
    return len(letters) >= MIN_LETTERS and letters != _letters(source) and (lang not in READS or readable(text, lang))


def translated(entries: Sequence[dict], texts: Sequence[str], lang: str | None = None) -> list[dict]:
    """`entries` with the translations of those to translate (`texts`: one per item of `units`, in order). A
    translation that is not usable (see `usable`) gives no caption; a text without any is kept as it is."""
    out, it = [], iter(texts)
    for e in entries:
        e = dict(e)
        if e["action"] == "translate":
            got = [(src, next(it)) for _, _, src, _ in versions(e)]
            ok = [text if usable(src, text, lang or "") else None for src, text in got]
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
    or moves by more than MOVE (a caption shown word by word, a moving title), from the frame before: the text may
    have changed at any moment since then. A box that shrinks for a frame (the detector cut off part of the text)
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
        start = entry["start"] if i == 0 else groups[i - 1][-1]["t"]
        end = entry["end"] if i == len(groups) - 1 else g[-1]["t"]
        out.append((start, end, _union([f["box"] for f in g])))
    return out


def overlay_texts(entries: Sequence[Mapping] | None, lang: str, duration: float) -> list[dict]:
    """Our translations of the overlay text, whole ({start, end, limit, text, source_text, source: "overlay"}): each
    from the moment its original (or the state of a text that grows line by line) is fully on screen, as long as it
    takes to read (READ_MARGIN_SEC more), never longer than the original is there (`limit`). A translation that
    can't be read in the original's time is left out."""
    rules, out = rules_for(lang), []
    for e in entries or []:
        if e.get("action") != "translate":
            continue
        for a, b, src, text in versions(e):
            start, end = max(0.0, a), min(b, duration)
            if not text or not usable(src, str(text), lang) or end - start < rules.min_sec - 1e-6:
                continue
            shown = min(end, start + max(OVERLAY_MIN_SEC, reading_sec(str(text), rules) + READ_MARGIN_SEC))
            box = e.get("box")
            out.append({"start": round(start, 3), "end": round(shown, 3), "limit": round(end, 3), "text": str(text),
                        "source_text": src, "source": "overlay",
                        **({"source_y": round((box[1] + box[3]) / 2, 4)} if box else {})})  # fmt: skip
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


# --- repeats ---------------------------------------------------------------------------------------------------------


def repeats(c: Mapping, entries: Sequence[Mapping]) -> bool:
    """Whether a subtitle says what an overlay text shown at that time says: in the source language, or as our
    translation of it (shown as its own caption)."""
    lo, hi = c["start"] - NEAR_SEC, c["end"] + NEAR_SEC
    said = [s for s in (str(c.get("text") or ""), str(c.get("source_text") or "")) if s]
    for e in entries:
        if e["start"] <= hi and e["end"] >= lo:
            shown = [x for x in (e.get("source_text"), e.get("text")) if x]
            if any(same_text(s, x) for s in said for x in shown):
                return True
    return False


def split_repeated(cues: Sequence[Mapping], entries: Sequence[Mapping] | None) -> tuple[list[dict], list[dict]]:
    """(subtitles to show, subtitles the picture already shows: as it is, or as our caption of it)."""
    show: list[dict] = []
    hide: list[dict] = []
    for c in cues:
        (hide if entries and repeats(c, entries) else show).append(dict(c))
    return show, hide
