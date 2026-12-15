"""The sound categories that ship with the images (sounds/ in the repo), and the names the old classes used."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DIR_ENV = "LSS_BUILTIN_SOUNDS_DIR"
KINDS = ("sfx", "bgm")


@dataclass(frozen=True)
class BuiltinCategory:
    kind: str
    id: str
    name: str
    description: str  # the language model reads it to choose


BUILTIN = (
    BuiltinCategory(
        "sfx", "surprise", "Surprise", "A sudden shock or stop: something unexpected happens, or the twist is revealed."
    ),
    BuiltinCategory(
        "sfx", "funny", "Funny", "A silly or clumsy moment: a fall, a fail, a goofy face, the punchline of a joke."
    ),
    BuiltinCategory(
        "sfx", "focus", "Focus", "Attention on a detail: a clever move, a good idea, the moment something is noticed."
    ),
    BuiltinCategory("sfx", "pop", "Pop", "Something appears or pops up: an object, a face, a quick cute action."),
    BuiltinCategory(
        "sfx", "transition", "Transition", "Fast movement or a change: something flies, jumps, rushes past or swaps."
    ),
    BuiltinCategory("bgm", "upbeat", "Upbeat", "Bright and bouncy, for playful, funny or cheerful videos."),
    BuiltinCategory("bgm", "calm", "Calm", "Soft and relaxed, for cute, cosy or heart-warming videos."),
    BuiltinCategory(
        "bgm", "suspense", "Suspense", "A quiet, tense pulse, for videos that build up to a surprise or a fail."
    ),
)

# The effect names of classes written before there were categories: tag -> (category, clip).
LEGACY_TAGS = {
    "pop": ("pop", "pop"),
    "whoosh": ("transition", "whoosh"),
    "ding": ("focus", "ding"),
    "boing": ("funny", "boing"),
    "record-scratch": ("surprise", "record-scratch"),
    "laugh-short": ("funny", "laugh-short"),
}


def builtin_dir() -> Path:
    """The folder with LICENSES.csv, sfx/ and bgm/: in the images /app/sounds, in a checkout <repo>/sounds."""
    found = os.environ.get(DIR_ENV)
    return Path(found) if found else Path(__file__).resolve().parents[3] / "sounds"


def legacy_selection(tags: list[str]) -> dict[str, list[str]]:
    """Old `sfx_tags` as a selection by category."""
    out: dict[str, list[str]] = {}
    for tag in tags:
        if tag in LEGACY_TAGS:
            category, clip = LEGACY_TAGS[tag]
            if clip not in out.setdefault(category, []):
                out[category].append(clip)
    return out
