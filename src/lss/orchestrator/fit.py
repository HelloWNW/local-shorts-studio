"""TTS fit loop (README §7.8): make every narration line fit its slot.

Too long -> ask the LLM for a shorter line and synthesize again (max 2 rounds) -> time-stretch by at most 10 %
-> otherwise drop the line with a warning.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

MAX_ROUNDS = 2
MAX_STRETCH = 1.10
TOLERANCE_SEC = 0.05  # a few frames of overlap are not audible and not worth a new synthesis

Shorten = Callable[[str, float, str], str]  # (text, max_sec, lang) -> shorter text
Synthesize = Callable[[str, str, Path], float]  # (text, lang, wav) -> duration
Stretch = Callable[[Path, float], float]  # (wav, speed-up factor) -> new duration, in place


def fit_lines(
    job_dir: Path, record: dict, *, shorten: Shorten, synthesize: Synthesize, stretch: Stretch
) -> tuple[dict, list[str]]:
    """Returns the updated `narration.json` content and the warnings. Wavs are rewritten in place."""
    lang = record["lang"]
    kept, warnings = [], []
    for line in record["lines"]:
        line = dict(line)
        slot = line["end"] - line["start"]
        wav = job_dir / line["wav"]
        rounds = 0
        while line["duration"] > slot + TOLERANCE_SEC and rounds < MAX_ROUNDS:
            rounds += 1
            text = shorten(line["text"], slot, lang).strip()
            if not text or text == line["text"]:
                break  # the model has nothing shorter to offer
            line["text"], line["duration"] = text, round(synthesize(text, lang, wav), 3)
        factor = line["duration"] / slot if slot > 0 else float("inf")
        if line["duration"] > slot + TOLERANCE_SEC:
            if factor > MAX_STRETCH:
                wav.unlink(missing_ok=True)
                warnings.append(
                    f"narration line {line['i']} dropped: {line['duration']:.1f} s of speech for a {slot:.1f} s slot"
                )
                continue
            line["duration"], line["stretch"] = round(stretch(wav, factor), 3), round(factor, 3)
        if rounds:
            line["shortened"] = rounds
        kept.append(line)
    return {**record, "lines": kept}, warnings


def retime_captions(script: dict, record: dict, narration_captions: Callable[..., list[dict]]) -> dict:
    """Bring the on-screen narration text back in step with the recorded voice: new texts, measured durations,
    and no caption for a line that was dropped. Other caption kinds keep their times."""
    spoken = {x["i"]: x for x in record["lines"]}
    lines = [{**x, "text": spoken[i]["text"]} if i in spoken else x for i, x in enumerate(script.get("lines") or [])]
    durations = [spoken[i]["duration"] if i in spoken else None for i in range(len(lines))]
    timed = narration_captions(lines, record["lang"], durations=durations)
    other = [c for c in script.get("captions") or [] if c.get("kind") != "narration"]
    captions = other + [c for c in timed if c.get("line") in spoken]
    return {**script, "lines": lines, "captions": sorted(captions, key=lambda c: c["start"])}
