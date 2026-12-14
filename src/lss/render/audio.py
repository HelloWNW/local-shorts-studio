"""Audio plan for the final mix: when each narration line plays, how the original is ducked, which effects are used.

Pure functions; nothing here runs ffmpeg.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MAX_STRETCH = 0.10
MAX_HOLD_SEC = 3.0
LINE_GAP_SEC = 0.05
DUCK_GAIN = 0.25  # -12 dB
ATTACK_SEC, RELEASE_SEC = 0.15, 0.35
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,31}$")


def fit_tempo(duration: float, slot: float, max_stretch: float = MAX_STRETCH) -> float | None:
    """atempo factor that makes `duration` fit `slot`: 1.0 when it fits already, None when the needed speed-up is
    more than max_stretch (the line has to be shortened instead)."""
    if duration <= 0 or slot <= 0:
        return None
    if duration <= slot:
        return 1.0
    factor = duration / slot
    return factor if factor <= 1 + max_stretch + 1e-9 else None


@dataclass(frozen=True)
class Voice:
    """One narration line on the final timeline."""

    i: int
    wav: str
    start: float
    end: float
    tempo: float


def schedule_voice(lines: Sequence[dict], clip_sec: float, hold_sec: float) -> tuple[list[Voice], float, list[str]]:
    """Place the lines without overlap. A line that runs into the next one is sped up by at most 10%, then pushes the
    next one back. A line that runs past the end extends the hold on the last frame (3 s at most) and is cut there.
    Returns (voices, hold_sec, warnings)."""
    warnings: list[str] = []
    out: list[Voice] = []
    hold = min(max(hold_sec, 0.0), MAX_HOLD_SEC)
    limit = clip_sec + MAX_HOLD_SEC
    lines = sorted(lines, key=lambda x: x["start"])
    cursor = 0.0
    for n, x in enumerate(lines):
        start = max(float(x["start"]), cursor)
        if start > float(x["start"]) + 0.01:
            warnings.append(f"narration line {x['i']} starts {start - float(x['start']):.2f} s late (previous line)")
        stop = float(lines[n + 1]["start"]) - LINE_GAP_SEC if n + 1 < len(lines) else limit
        duration = float(x["duration"])
        if start >= limit or duration <= 0:
            warnings.append(f"narration line {x['i']} dropped (no time left or empty audio)")
            continue
        tempo = fit_tempo(duration, stop - start)
        if tempo is None:
            tempo = 1 + MAX_STRETCH
        end = start + duration / tempo
        if end > limit + 0.01:
            warnings.append(f"narration line {x['i']} is cut at the end of the video")
            end = limit
        out.append(Voice(int(x["i"]), str(x["wav"]), start, end, tempo))
        cursor = end + LINE_GAP_SEC
    if out and out[-1].end > clip_sec + hold:
        hold = min(MAX_HOLD_SEC, out[-1].end - clip_sec + 0.1)
    return out, hold, warnings


def duck_gain(db: float | None) -> float:
    """Volume factor of `db`, rounded so that -12 is exactly DUCK_GAIN. None: the default."""
    return DUCK_GAIN if db is None else round(10 ** (db / 20), 2)


def duck_expression(windows: Sequence[tuple[float, float]], gain: float = DUCK_GAIN) -> str | None:
    """`volume` expression (eval=frame): `gain` inside the windows with linear ramps around them, 1 elsewhere."""
    merged: list[list[float]] = []
    for a, b in sorted(windows):
        if merged and a - merged[-1][1] < ATTACK_SEC + RELEASE_SEC:  # no pumping between close lines
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        return None
    # Merged windows never overlap, ramps included, so their depths add up to at most 1.
    ramps = [
        f"clip(min((t-{a - ATTACK_SEC:.3f})/{ATTACK_SEC},({b + RELEASE_SEC:.3f}-t)/{RELEASE_SEC}),0,1)"
        for a, b in merged
    ]
    return f"1-{1 - gain:.3f}*({'+'.join(ramps)})"


@dataclass(frozen=True)
class Effect:
    tag: str
    time: float
    path: Path


def load_sfx(root: str | Path) -> dict[str, list[Path]]:
    """tag -> wav files under <root>/<tag>/. Only files listed in <root>/LICENSES.csv are loaded (README §7.9)."""
    root = Path(root)
    table = root / "LICENSES.csv"
    if not table.is_file():
        return {}
    out: dict[str, list[Path]] = {}
    with table.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rel = Path(row.get("file") or "")
            if len(rel.parts) == 2 and TAG_RE.match(rel.parts[0]) and row.get("license") and (root / rel).is_file():
                out.setdefault(rel.parts[0], []).append(root / rel)
    return {k: sorted(v) for k, v in out.items()}


def pick_sfx(
    wanted: Sequence[dict],
    library: dict[str, list[Path]],
    total_sec: float,
    *,
    max_count: int = 5,
    min_gap: float = 3.0,
) -> tuple[list[Effect], list[str]]:
    """Known tags only, at most max_count, at least min_gap seconds apart, inside the video."""
    out: list[Effect] = []
    warnings: list[str] = []
    for x in sorted(wanted, key=lambda x: float(x["time_sec"])):
        tag, at = str(x["tag"]), float(x["time_sec"])
        files = library.get(tag)
        if not files:
            warnings.append(f"sound effect {tag!r} is not in the library")
        elif not 0 <= at < total_sec or len(out) >= max_count or (out and at - out[-1].time < min_gap):
            warnings.append(f"sound effect {tag!r} at {at:.1f} s skipped (limit, spacing or outside the video)")
        else:
            out.append(Effect(tag, at, files[len(out) % len(files)]))
    return out, warnings
