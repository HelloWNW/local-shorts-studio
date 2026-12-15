"""Classes: what kind of video belongs together, and how such a video is edited (docs/classes.md).

A class is one JSON file. `cats` is built in and holds today's defaults; a field that a class leaves out has the value
of `cats`. The classify stage picks the class of a video and saves the class it used in the job folder; the later
stages read their settings from that copy (`job_edit`), so a class that changes meanwhile never mixes two looks.
"""

from lss.classes.model import (
    SFX_TAGS,
    Edit,
    Fit,
    Frame,
    Music,
    Prompts,
    Sound,
    SubtitleLook,
    VideoClass,
    job_edit,
    job_sounds,
    style_note,
)
from lss.classes.store import ClassError, ClassStore

__all__ = [
    "SFX_TAGS",
    "ClassError",
    "ClassStore",
    "Edit",
    "Fit",
    "Frame",
    "Music",
    "Prompts",
    "Sound",
    "SubtitleLook",
    "VideoClass",
    "job_edit",
    "job_sounds",
    "style_note",
]
