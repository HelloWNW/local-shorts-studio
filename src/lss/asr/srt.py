"""SubRip (SRT) output."""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def format_timestamp(sec: float) -> str:
    ms = max(0, round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments: Iterable[Mapping]) -> str:
    """Segments with start/end seconds and text -> SRT. Empty cues are dropped, cues renumbered."""
    blocks = []
    for seg in segments:
        text = str(seg["text"]).strip()
        if not text:
            continue
        start = float(seg["start"])
        end = max(float(seg["end"]), start + 0.001)
        blocks.append(f"{len(blocks) + 1}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{text}\n")
    return "\n".join(blocks)
