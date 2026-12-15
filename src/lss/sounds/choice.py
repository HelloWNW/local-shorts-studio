"""Which sound categories a job may use, and which clip plays: the language model picks a category, never a clip;
the render picks a clip at random, seeded by the job and the event, so rendering again gives the same sound."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

from lss.classes.model import job_edit, job_sounds
from lss.sounds.builtin import BUILTIN


def job_categories(job_dir: str | Path, kind: str) -> dict[str, str]:
    """category -> description, for the prompt. From the job's class copy; a job without one (older, or a stage run by
    hand) gets the built-in categories its edit selects (sfx: all of them; bgm: none unless selected)."""
    sounds = job_sounds(job_dir)
    if sounds is not None:
        return {k: str(v.get("description") or "") for k, v in (sounds.get(kind) or {}).items() if v.get("clips")}
    edit = job_edit(job_dir)
    chosen = edit.sound.sfx if kind == "sfx" else edit.music.bgm
    if kind == "bgm" and not chosen:
        return {}
    return {c.id: c.description for c in BUILTIN if c.kind == kind and (chosen is None or c.id in chosen)}


def pick(options: Sequence, job_id: str, kind: str, index: int):
    """One of `options`, the same one every time for this job, kind and event index. None when there are none."""
    if not options:
        return None
    return random.Random(f"{job_id}:{kind}:{index}").choice(list(options))
