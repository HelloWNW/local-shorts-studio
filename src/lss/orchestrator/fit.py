"""TTS fit loop (README §7.8): make every narration line fit its slot.

Too long -> ask the LLM for a shorter line and synthesize again, at most 2 rounds. What is then at most 10 % too long
is left to the render stage, which speeds the voice up by that much; a longer line is dropped with a warning.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

MAX_ROUNDS = 2
MAX_STRETCH = 1.10  # what lss.render.audio applies at most
TOLERANCE_SEC = 0.05  # a few frames of overlap are not audible and not worth a new synthesis

Shorten = Callable[[str, float, str, float], str]  # (text, max_sec, lang, measured_sec) -> shorter text
Synthesize = Callable[[str, str, Path], float]  # (text, lang, wav) -> duration


def too_long(line: dict) -> bool:
    return line["duration"] > line["end"] - line["start"] + TOLERANCE_SEC


def fit_lines(job_dir: Path, record: dict, *, shorten: Shorten, synthesize: Synthesize) -> tuple[dict, list[str]]:
    """Returns the updated `narration.json` content and the warnings. Wavs are rewritten in place."""
    lang = record["lang"]
    kept, warnings = [], []
    for line in record["lines"]:
        line = dict(line)
        slot = line["end"] - line["start"]
        wav = job_dir / line["wav"]
        rounds = 0
        while too_long(line) and rounds < MAX_ROUNDS:
            rounds += 1
            text = shorten(line["text"], slot, lang, line["duration"]).strip()
            if not text or text == line["text"]:
                break  # the model has nothing shorter to offer
            line["text"], line["duration"] = text, round(synthesize(text, lang, wav), 3)
        if line["duration"] > max(slot * MAX_STRETCH, slot + TOLERANCE_SEC):
            wav.unlink(missing_ok=True)
            warnings.append(
                f"narration line {line['i']} dropped: {line['duration']:.1f} s of speech for a {slot:.1f} s slot"
            )
            continue
        if rounds:
            line["shortened"] = rounds
        kept.append(line)
    return {**record, "lines": kept}, warnings


def retime_captions(
    script: dict,
    record: dict,
    narration_captions: Callable[..., list[dict]],
    one_layer: Callable[..., tuple[list[dict], list[dict]]] | None = None,
) -> dict:
    """Bring the on-screen narration text back in step with the recorded voice: new texts, measured durations,
    and no caption for a line that was dropped. Other caption kinds keep their times, unless `one_layer` (see
    lss.brain.layers) has to move them off the new narration times. The hold of the last frame shrinks to what the
    remaining lines need, so that a dropped closing remark leaves no silent freeze."""
    spoken = {x["i"]: x for x in record["lines"]}
    lines = [{**x, "text": spoken[i]["text"]} if i in spoken else x for i, x in enumerate(script.get("lines") or [])]
    # A line that is slightly too long is sped up to its slot by the render stage.
    durations = [
        min(spoken[i]["duration"], x["end"] - x["start"]) if i in spoken else None for i, x in enumerate(lines)
    ]
    timed = narration_captions(lines, record["lang"], durations=durations)
    other = [c for c in script.get("captions") or [] if c.get("kind") != "narration"]
    captions = other + [c for c in timed if c.get("line") in spoken]
    dialogue = script.get("dialogue") or []
    if one_layer is not None:
        captions, dialogue = one_layer(captions, dialogue, script.get("clip_sec"))
    hold = float(script.get("end_hold_sec") or 0.0)
    if hold > 0:
        clip_end = max(x["end"] for x in lines) - hold
        voice_end = max((x["start"] + d for x, d in zip(lines, durations, strict=True) if d is not None), default=0.0)
        hold = round(min(hold, max(0.0, voice_end - clip_end)), 3)
    return {
        **script,
        "lines": lines,
        "captions": sorted(captions, key=lambda c: c["start"]),
        **({"dialogue": dialogue} if "dialogue" in script else {}),
        "end_hold_sec": hold,
    }
