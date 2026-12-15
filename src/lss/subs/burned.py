"""Text that is already in the picture (scene.json `burned_in_text`): where it is, and which subtitles repeat it."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from lss.asr.core import detect_script
from lss.subs.ass import Layout, TimedZone, Zone

REGION_ZONES: dict[str, Zone] = {"top": (0.08, 0.36), "middle": (0.38, 0.62), "bottom": (0.64, 0.88)}
BOX_ABOVE, BOX_BELOW = 0.015, 0.03  # room around a located block; the boxes are up to 0.03 too high
# Without a box there is only an estimated centre (seen up to 0.12 too high), so the zone reaches further down.
BLOCK_ABOVE, BLOCK_BELOW = 0.055, 0.12
SAME_TEXT = 0.8  # similarity of a subtitle and a burned-in caption that say the same
MIN_SHARED = 4  # letters: a caption shown word by word is recognised from a part this long
MIN_SHARE = 0.25  # of the subtitle
NEAR_SEC = 0.5


def _info(scene: Mapping | None) -> Mapping:
    info = (scene or {}).get("burned_in_text") or {}
    return info if info.get("present") else {}


def _shown(seen_at: Sequence[float], frame_times: Sequence[float]) -> tuple[float, float]:
    """Longest time a block can have been on screen: up to the neighbouring frames that do not show it."""
    if not seen_at or not frame_times:
        return 0.0, math.inf
    first, last = min(seen_at), max(seen_at)
    return max((t for t in frame_times if t < first), default=0.0), min(
        (t for t in frame_times if t > last), default=math.inf
    )


def burned_in_zones(scene: Mapping | None, layout: Layout) -> list[TimedZone]:
    """Canvas y ranges with burned-in text and when they are in use. Blocks at the same height are one caption track:
    its place stays taken from the first to the last of them, because captions between sampled frames are not seen."""
    info = _info(scene)
    frames = [float(f["t"]) for f in (scene or {}).get("frames") or [] if f.get("t") is not None]
    tracks: list[list] = []  # [start, end, top, bottom, reached top, reached bottom]
    for b in sorted(info.get("blocks") or [], key=lambda b: b.get("y") or 0.0):
        if b.get("top") is not None and b.get("bottom") is not None:
            top, bottom = float(b["top"]), float(b["bottom"])
            zone = (top - BOX_ABOVE, bottom + BOX_BELOW)
        elif b.get("y") is not None:
            top = bottom = float(b["y"])
            zone = (top - BLOCK_ABOVE, bottom + BLOCK_BELOW)
        else:
            continue
        start, end = _shown(b.get("seen_at") or [], frames)
        last = tracks[-1] if tracks else None
        if last and (top + bottom) / 2 <= last[3]:
            last[:] = [min(last[0], start), max(last[1], end), min(last[2], top), max(last[3], bottom),
                       min(last[4], zone[0]), max(last[5], zone[1])]  # fmt: skip
        else:
            tracks.append([start, end, top, bottom, *zone])
    if not tracks and info.get("region") in REGION_ZONES:
        tracks = [[0.0, math.inf, 0.0, 0.0, *REGION_ZONES[info["region"]]]]
    return [(t[0], t[1], (layout.y(t[4]), layout.y(t[5]))) for t in tracks]


MAX_COVER = 0.2  # of the frame height: a block taller than this is not covered (it would blur the subject)
# Of the frame: how far the box reaches past the located text. The located boxes tend to sit too low (see BOX_ABOVE),
# and a sliver of text above the blur reads worse than a slightly taller box.
COVER_PAD_X, COVER_ABOVE, COVER_BELOW = 0.025, 0.035, 0.02
FULL_WIDTH = (0.04, 0.96)  # older scene.json files have no left and right: cover the text line's usual width
# Scripts a reader of the output language reads: burned-in text in them stays visible (our copy of it is dropped).
READS = {"ja": {"Jpan", "Hani", "Hira", "Kana"}, "en": {"Latn"}}


@dataclass(frozen=True)
class Cover:
    """A blurred, darkened box over burned-in text that our captions replace. Times in clip seconds (`end` may be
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


def cover_boxes(scene: Mapping | None, lang: str) -> list[Cover]:
    """Where burned-in text is hidden (script v3: a flat black band was conspicuous, and English text stayed visible
    under our Japanese dialogue). One box per located block, for the time it is on screen, matched to the text:
    only exactly located blocks (an estimated region is far too tall), no block taller than MAX_COVER, and only text
    the viewer of `lang` would not read (text in that language stays; `split_repeated` drops our copy of it)."""
    info = _info(scene)
    frames = [float(f["t"]) for f in (scene or {}).get("frames") or [] if f.get("t") is not None]
    out = []
    for b in info.get("blocks") or []:
        if b.get("top") is None or b.get("bottom") is None:
            continue
        top, bottom = float(b["top"]) - COVER_ABOVE, float(b["bottom"]) + COVER_BELOW
        if bottom - top > MAX_COVER or detect_script(str(b.get("text") or "")) in READS.get(lang, set()):
            continue
        left, right = (float(b["left"]), float(b["right"])) if b.get("left") is not None else FULL_WIDTH
        start, end = _shown(b.get("seen_at") or [], frames)
        edges = (max(0.0, left - COVER_PAD_X), max(0.0, top), min(1.0, right + COVER_PAD_X), min(1.0, bottom))
        out.append(Cover(start, end, *(round(x, 3) for x in edges)))
    return out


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


def split_repeated(cues: Sequence[Mapping], scene: Mapping | None) -> tuple[list[dict], list[dict]]:
    """(subtitles to show, subtitles the picture already shows in the same language).

    Frames are sampled, so most captions are never seen. When at least two subtitles could be compared with a frame and
    every one of them was there, the video has captions for its speech and all subtitles are repeats.
    """
    blocks = [b for b in _info(scene).get("blocks") or [] if b.get("text")]
    frames = [float(f["t"]) for f in (scene or {}).get("frames") or [] if f.get("t") is not None]

    def repeated(c: Mapping) -> bool:
        lo, hi = c["start"] - NEAR_SEC, c["end"] + NEAR_SEC
        return any(
            (not b.get("seen_at") or any(lo <= t <= hi for t in b["seen_at"])) and same_text(c["text"], b["text"])
            for b in blocks
        )

    found = [repeated(c) for c in cues]
    compared = [hit for c, hit in zip(cues, found, strict=True) if any(c["start"] <= t <= c["end"] for t in frames)]
    if len(compared) >= 2 and all(compared):
        found = [True] * len(cues)
    show: list[dict] = []
    hide: list[dict] = []
    for c, hit in zip(cues, found, strict=True):
        (hide if hit else show).append(dict(c))
    return show, hide
