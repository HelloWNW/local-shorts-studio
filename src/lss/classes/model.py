"""The class file: its fields, their limits, and the fallback to `cats`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from lss.config import TtsVoice

BUILTIN = "cats"
ID_PATTERN = r"^[a-z][a-z0-9-]{1,31}$"
SFX_TAGS = ("pop", "whoosh", "ding", "boing", "record-scratch", "laugh-short")  # the folders in sfx/
SNAPSHOT = "classify/class_snapshot.json"
EFFECTIVE = "effective"  # key of the snapshot: the class's edit with every fallback filled in

Status = Literal["active", "draft", "disabled", "proposed"]  # proposed: written by the model, not used until set
JOB_ID = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
MAX_PROPOSED_FROM = 20
FontName = Literal["Noto Sans CJK JP", "Noto Serif CJK JP"]  # each has a Latin sister that other languages get
Colour = Annotated[str, StringConstraints(pattern=r"^#[0-9A-Fa-f]{6}$")]
Item = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Prompt = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]
# The same limits as a voice in config.yaml, and lengths on top: these texts come from outside.
MAX_VOICE_TEXT = 2000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fit(_Strict):
    """Which videos belong here. The vision model reads this."""

    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    include: list[Item] = Field(default_factory=list, max_length=10)
    exclude: list[Item] = Field(default_factory=list, max_length=10)


class ClassVoice(TtsVoice):
    voice_caption: str = Field(min_length=1, max_length=MAX_VOICE_TEXT)
    style_caption: str | None = Field(default=None, max_length=MAX_VOICE_TEXT)
    tag: str | None = Field(default=None, max_length=200)


class Voices(_Strict):
    ja: ClassVoice | None = None
    en: ClassVoice | None = None


class SubtitleLook(_Strict):
    """Changes to the style file. A colour that is null keeps what the style file says."""

    font: FontName | None = None
    primary: Colour | None = None  # dialogue, narration, second title line
    outline: Colour | None = None  # outline, or the box behind a text that has one
    accent: Colour | None = None  # first title line, reactions, key words of the narration
    size_scale: float | None = Field(default=None, ge=0.6, le=1.4)  # not the title and the source credit


class Sound(_Strict):
    sfx_tags: list[Literal[SFX_TAGS]] | None = Field(default=None, min_length=1, max_length=len(SFX_TAGS))
    sfx_max: int | None = Field(default=None, ge=0, le=5)
    sfx_volume: float | None = Field(default=None, ge=0, le=2)
    duck_db: float | None = Field(default=None, ge=-40, le=0)  # the original sound while our voice speaks


class Prompts(_Strict):
    """Plain text added to our own prompts; it never replaces them. An empty text adds nothing."""

    persona: Prompt | None = None
    highlight: Prompt | None = None
    script: Prompt | None = None
    metadata: Prompt | None = None


class Edit(_Strict):
    voice: Voices = Voices()
    subtitles: SubtitleLook = SubtitleLook()
    sound: Sound = Sound()
    prompts: Prompts = Prompts()

    def over(self, base: Edit) -> Edit:
        """This edit, with every missing field taken from `base`. A voice is one field: its parts belong together."""
        merged = {
            part: getattr(base, part).model_dump(exclude_none=True) | getattr(self, part).model_dump(exclude_none=True)
            for part in Edit.model_fields
        }
        return Edit.model_validate(merged)


class VideoClass(_Strict):
    id: str = Field(pattern=ID_PATTERN)
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    status: Status = "draft"
    version: int = Field(default=1, ge=1)
    fit: Fit
    edit: Edit = Edit()
    created_by: Literal["builtin", "mcp", "auto"] = "mcp"
    proposed_from: list[Annotated[str, StringConstraints(pattern=JOB_ID)]] = Field(
        default_factory=list, max_length=MAX_PROPOSED_FROM
    )  # held jobs the automatic proposal was made for (newest last)
    created_at: float = 0.0
    updated_at: float = 0.0


def style_note(*texts: str | None) -> str:
    """A class's prompt texts as a block at the end of a system prompt; empty when there are none."""
    found = "\n".join(t for t in texts if t)
    if not found:
        return ""
    return (
        "\n\nStyle of this series. It sets tone and taste only; every rule above and the requested JSON format "
        f"stay as they are:\n{found}"
    )


def job_edit(job_dir: str | Path) -> Edit:
    """The edit setup of a job. A job without a class copy (older, or a single stage run by hand) has only nulls,
    which every stage reads as its own default. ValueError if the copy is broken."""
    try:
        data = json.loads((Path(job_dir) / SNAPSHOT).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return Edit()
    if not isinstance(data, dict) or EFFECTIVE not in data:
        raise ValueError(f"{SNAPSHOT} has no '{EFFECTIVE}'")
    return Edit.model_validate(data[EFFECTIVE])
