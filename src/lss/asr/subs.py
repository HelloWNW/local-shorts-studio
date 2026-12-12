"""WebVTT output, and SRT/WebVTT parsing for platform subtitle tracks (from the #21 ingest bundle)."""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Mapping

_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})"
_TIMING = re.compile(rf"^\s*{_TS}\s*-->\s*{_TS}")
_TAG = re.compile(r"<[^>]*>")


def _sec(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def format_vtt_timestamp(sec: float) -> str:
    ms = max(0, round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def to_vtt(cues: Iterable[Mapping]) -> str:
    blocks = []
    for c in cues:
        text = str(c["text"]).strip()
        if not text:
            continue
        start = float(c["start"])
        end = max(float(c["end"]), start + 0.001)
        blocks.append(f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n{text}\n")
    return "WEBVTT\n\n" + "\n".join(blocks) if blocks else "WEBVTT\n"


def parse_subtitles(text: str) -> list[dict]:
    """SRT or WebVTT text -> [{start, end, text}]. Tags, entities, cue ids and settings are dropped.

    Rolling captions (YouTube automatic tracks repeat the previous cue's line before the new one) are
    de-duplicated: leading lines equal to the previous cue's lines are removed, and cues left empty are dropped.
    """
    text = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n", text)
    out: list[dict] = []
    prev_lines: list[str] = []
    for block in blocks:
        lines = block.split("\n")
        k = next((i for i, line in enumerate(lines) if _TIMING.match(line)), None)
        if k is None:
            continue
        g = _TIMING.match(lines[k]).groups()
        start, end = _sec(*g[:4]), _sec(*g[4:])
        body = [html.unescape(_TAG.sub("", x)).strip() for x in lines[k + 1 :]]
        body = [x for x in body if x]
        raw = list(body)
        while body and body[0] in prev_lines:
            body.pop(0)
        prev_lines = raw
        if body and end > start:
            out.append({"start": round(start, 3), "end": round(end, 3), "text": "\n".join(body)})
    return out
