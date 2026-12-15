"""Text that is already in the picture: what to do with it, where it is, and which subtitles repeat it.

The ocr stage (lss.ocr, ocr/ocr.json) finds every text with its box in each sampled frame and its exact time. Overlay
text an editor put on the video (subtitles, titles) that the viewer of the output language cannot read is replaced:
the render hides it under a blurred box that follows it, and draws our translation in the same place for the same
time (`plan` -> `covers`, `replacements`). Text the viewer reads stays, and our texts keep clear of it (`zones`).
Text that is part of the scene (signs, labels) is left alone.

Jobs from before the ocr stage only have the vision model's rough region (scene.json `burned_in_text`): their texts
keep clear of that region and nothing is covered.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from lss.asr.core import detect_script
from lss.subs.ass import Layout, TimedZone, Zone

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

MAX_COVER = 0.25  # of the frame height: a block taller than this is not covered (it would blur the subject)
COVER_PAD_X, COVER_PAD_Y = 0.02, 0.012  # of the frame: room around the text box (outline, shadow)
MOVE = 0.03  # of the frame: a box edge that moves further than this starts a new cover piece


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
    """The overlay texts of ocr.json, each with `action`: "replace" (hidden and drawn again in `lang`; `text` is
    filled in by the translation) or "keep" (the viewer reads it). Text that is part of the scene is not listed."""
    out = []
    for b in (ocr or {}).get("blocks") or []:
        if b.get("kind") not in OVERLAY or not _letters(str(b.get("text") or "")):
            continue
        box = [float(x) for x in b["box"]]
        keep = readable(b["text"], lang) or box[3] - box[1] > MAX_COVER
        out.append(
            {
                "id": b.get("id"),
                "start": float(b["start"]),
                "end": float(b["end"]),
                "kind": b["kind"],
                "source_text": b["text"],
                "source_lang": source_lang(b, speech_lang),
                "text": None,
                "action": "keep" if keep else "replace",
                "lines": int(b.get("lines") or 1),
                "line_height": float(b.get("line_height") or (box[3] - box[1]) / int(b.get("lines") or 1)),
                "box": box,
                "frames": [{"t": float(f["t"]), "box": [float(x) for x in f["box"]]} for f in b.get("frames") or []],
            }
        )
    return out


def needs_translation(ocr: Mapping | None, lang: str) -> bool:
    return any(e["action"] == "replace" for e in plan(ocr, lang))


def translated(entries: Sequence[dict], texts: Sequence[str]) -> list[dict]:
    """`entries` with the translations of those to replace, in order; one whose translation has the same letters
    as the original is kept as it is."""
    out, it = [], iter(texts)
    for e in entries:
        e = dict(e)
        if e["action"] == "replace":
            text = next(it)
            if _letters(text) and _letters(text) != _letters(e["source_text"]):
                e["text"] = text
            else:
                e["action"] = "keep"
        out.append(e)
    return out


# --- where -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cover:
    """A blurred, darkened box over burned-in text that our text replaces. Times in clip seconds (`end` may be
    inf: to the end), edges as fractions (0-1) of the clip frame."""

    start: float
    end: float
    left: float
    top: float
    right: float
    bottom: float

    def zone(self, layout: Layout) -> TimedZone:
        """Its canvas y range, for caption placement."""
        return self.start, self.end, (layout.y(self.top), layout.y(self.bottom))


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
    does not shrink the cover."""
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


def covers(entries: Sequence[Mapping] | None) -> list[Cover]:
    """The blurred boxes over the texts that are replaced, following each text's box."""
    out = []
    for e in entries or []:
        if e.get("action") != "replace" or not e.get("text"):
            continue
        for start, end, (left, top, right, bottom) in _pieces(e):
            edges = (
                max(0.0, left - COVER_PAD_X),
                max(0.0, top - COVER_PAD_Y),
                min(1.0, right + COVER_PAD_X),
                min(1.0, bottom + COVER_PAD_Y),
            )
            out.append(Cover(round(start, 3), round(end, 3), *(round(x, 4) for x in edges)))
    return out


def replacements(entries: Sequence[Mapping] | None) -> list[dict]:
    """Our translations of the replaced texts: {start, end, text, box, line_height} for lss.subs.ass `replaced`."""
    return [
        {
            "start": e["start"],
            "end": e["end"],
            "text": e["text"],
            "box": list(e["box"]),
            "line_height": e.get("line_height") or (e["box"][3] - e["box"][1]) / max(1, e.get("lines", 1)),
        }
        for e in entries or []
        if e.get("action") == "replace" and e.get("text")
    ]


def _info(scene: Mapping | None) -> Mapping:
    info = (scene or {}).get("burned_in_text") or {}
    return info if info.get("present") else {}


def zones(entries: Sequence[Mapping] | None, scene: Mapping | None, layout: Layout) -> list[TimedZone]:
    """Canvas y ranges with burned-in text that stays visible, and when. Without OCR (`entries` None): the vision
    model's estimate from scene.json, for the whole clip."""
    if entries is None:
        return burned_in_zones(scene, layout)
    return [
        (e["start"], e["end"], (layout.y(e["box"][1] - COVER_PAD_Y), layout.y(e["box"][3] + COVER_PAD_Y)))
        for e in entries
        if e.get("action") != "replace" or not e.get("text")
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
    translation of it."""
    lo, hi = c["start"] - NEAR_SEC, c["end"] + NEAR_SEC
    said = [s for s in (str(c.get("text") or ""), str(c.get("source_text") or "")) if s]
    for e in entries:
        if e["start"] <= hi and e["end"] >= lo:
            shown = [x for x in (e.get("source_text"), e.get("text")) if x]
            if any(same_text(s, x) for s in said for x in shown):
                return True
    return False


def split_repeated(cues: Sequence[Mapping], entries: Sequence[Mapping] | None) -> tuple[list[dict], list[dict]]:
    """(subtitles to show, subtitles the picture already shows: as it is, or as our replacement of it)."""
    show: list[dict] = []
    hide: list[dict] = []
    for c in cues:
        (hide if entries and repeats(c, entries) else show).append(dict(c))
    return show, hide
