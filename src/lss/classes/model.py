"""The class file: its fields, their limits, and the fallback to `cats`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from lss.config import TtsVoice
from lss.sounds.builtin import legacy_selection

BUILTIN = "cats"
ID_PATTERN = r"^[a-z][a-z0-9-]{1,31}$"
# The effect names of classes written before sound categories; still read, see lss.sounds.builtin.LEGACY_TAGS.
SFX_TAGS = ("pop", "whoosh", "ding", "boing", "record-scratch", "laugh-short")
SNAPSHOT = "classify/class_snapshot.json"
EFFECTIVE = "effective"  # key of the snapshot: the class's edit with every fallback filled in
SOUNDS = "sounds"  # key of the snapshot: the clips its sound selections stood for at that moment

Status = Literal["active", "draft", "disabled", "proposed"]  # proposed: written by the model, not used until set
JOB_ID = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
MAX_PROPOSED_FROM = 20
BurnedInMode = Literal["plain", "blur"]  # translation over burned-in text: picture left alone, or source text softened
FontName = Literal["Noto Sans CJK JP", "Noto Serif CJK JP"]  # each has a Latin sister that other languages get
COLOUR_PATTERN = r"^#[0-9A-Fa-f]{6}$"
ColourLimits = {"pattern": COLOUR_PATTERN}
Colour = Annotated[str, StringConstraints(pattern=COLOUR_PATTERN)]
Slug = Annotated[str, StringConstraints(pattern=ID_PATTERN)]
# A class's choice of sounds: category -> clip ids, or "all" (also clips added later). See docs/sounds.md.
Selection = Annotated[dict[Slug, Literal["all"] | Annotated[list[Slug], Field(max_length=30)]], Field(max_length=40)]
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
    burned_in_mode: BurnedInMode | None = None  # null: inherit (a job may override), then plain


class Sound(_Strict):
    """Sound effects. `sfx` null: every clip of every sfx category; a category left out is not used."""

    sfx: Selection | None = None
    sfx_max: int | None = Field(default=None, ge=0, le=5)
    sfx_volume: float | None = Field(default=None, ge=0, le=2)
    duck_db: float | None = Field(default=None, ge=-40, le=0)  # the original sound while our voice speaks

    @model_validator(mode="before")
    @classmethod
    def _old_tags(cls, data: object) -> object:
        """`sfx_tags` (before categories) still works: it becomes the categories and clips of those names."""
        if not isinstance(data, dict) or "sfx_tags" not in data:
            return data
        data = dict(data)
        tags = data.pop("sfx_tags")
        if tags is not None:
            if not isinstance(tags, list) or not tags or any(t not in SFX_TAGS for t in tags):
                raise ValueError(f"sfx_tags must be a non-empty list of: {', '.join(SFX_TAGS)}")
            data["sfx"] = legacy_selection(tags)
        return data


class Music(_Strict):
    """Background music. `bgm` empty: no music. The language model picks one category for the whole video."""

    bgm: Selection | None = None
    volume: float | None = Field(default=None, ge=0, le=1)  # default 0.25
    duck_db: float | None = Field(default=None, ge=-40, le=0)  # under our voice; default -10
    fade_sec: float | None = Field(default=None, ge=0, le=3)  # in and out; default 1


FrameLayout = Literal["bands", "full_bleed"]


class Frame(_Strict):
    """The canvas around the video: the layout (bands with the title above the video, or the video over the whole
    canvas without one), background colour of the bands, rounded corners of the video area."""

    layout: FrameLayout | None = None  # default bands

    background: Colour | None = None  # default #000000
    corner_radius_pct: float | None = Field(default=None, ge=0, le=50)  # % of the video area's shorter side


# At each cut of the clip and where the hook ends; freeze: the picture stops briefly on reactions and the hook end.
CutFx = Literal["none", "flash", "zoom", "whip", "freeze"]
TextFx = Literal["none", "pop", "bounce", "karaoke", "slide"]  # how captions come in
KeywordFx = Literal["colour", "colour_scale"]
TitleFx = Literal["static", "slide", "pop"]
PunchAt = Literal["emphasis", "keywords", "sfx"]


class PunchIn(_Strict):
    """A short zoom into the picture (about 0.25 s in, 0.4 s out) at the moments `at` names."""

    on: bool | None = None  # default off
    scale: float | None = Field(default=None, ge=1.0, le=1.2)  # default 1.1
    at: PunchAt | None = None  # default emphasis


class Effects(_Strict):
    """Cuts and text animation (docs/classes.md, "Effects"). A missing field keeps today's look."""

    cut: CutFx | None = None  # default none
    punch_in: PunchIn | None = None
    text: TextFx | None = None  # default none: emphasis captions pop, the rest just appear
    keywords: KeywordFx | None = None  # default colour
    title: TitleFx | None = None  # default static
    shake: bool | None = None  # a tiny shake on `surprise` sound effects; default off


class Prompts(_Strict):
    """Optional writing mode and plain text added to the prompts. An empty text adds nothing."""

    writer: Literal["default", "room"] | None = None
    focus: Prompt | None = None  # what the channel is about: its tone and point of view
    persona: Prompt | None = None
    highlight: Prompt | None = None
    script: Prompt | None = None
    metadata: Prompt | None = None


Voiceover = Literal["full", "once"]


class Edit(_Strict):
    voiceover: Voiceover | None = None
    voice: Voices = Voices()
    subtitles: SubtitleLook = SubtitleLook()
    sound: Sound = Sound()
    music: Music = Music()
    frame: Frame = Frame()
    effects: Effects = Effects()
    prompts: Prompts = Prompts()

    def over(self, base: Edit) -> Edit:
        """This edit, with every missing field taken from `base`. A voice is one field: its parts belong together."""
        merged = {
            part: getattr(base, part).model_dump(exclude_none=True) | getattr(self, part).model_dump(exclude_none=True)
            for part in Edit.model_fields
            if part != "voiceover"
        }
        return Edit(voiceover=self.voiceover or base.voiceover, **merged)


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


def job_sounds(job_dir: str | Path) -> dict | None:
    """The clips the class of a job had when it was chosen ({"sfx": {...}, "bgm": {...}}, see
    lss.sounds.library.SoundLibrary.resolve); None for a job without them (older, or run by hand)."""
    try:
        data = json.loads((Path(job_dir) / SNAPSHOT).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    found = data.get(SOUNDS) if isinstance(data, dict) else None
    return found if isinstance(found, dict) else None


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
