"""The job request (README §6.3), shared by the HTTP API and `lss run`."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from lss.classes.model import ID_PATTERN, BurnedInMode, Voiceover

TARGET_LANGS = ("ja", "en")  # prototype; every language-specific rule is keyed by target_lang
TargetLang = Literal["ja", "en"]
MAX_URL = 2048


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ClipDuration(_Strict):
    min: float = Field(default=20, ge=3, le=180)
    max: float = Field(default=60, ge=5, le=180)

    @model_validator(mode="after")
    def _order(self) -> ClipDuration:
        if self.max < self.min:
            raise ValueError("clip_duration_sec.max must be >= min")
        return self


class Captions(_Strict):
    enabled: bool = True
    style: Literal["standard", "emphasis"] = "standard"
    position: Literal["auto", "top", "bottom"] = "auto"
    burned_in_mode: BurnedInMode | None = Field(
        default=None, description="translation over burned-in text: plain or blur; null: the class decides, else blur"
    )


class Narration(_Strict):
    enabled: bool = True
    voice: str | None = Field(default=None, max_length=500)  # None: the default voice of target_lang
    voiceover: Literal["auto", "none", "minimal", "full"] = "auto"  # auto: the script stage decides from the clip
    scene_description: bool = True


class Sfx(_Strict):
    enabled: bool = True
    max: int | None = Field(default=None, ge=0, le=5, description="default: what the class of the video says")


class JobRequest(_Strict):
    """`url` is None only for `lss run <job_dir>` on a bundle without a recorded source URL."""

    url: str | None = None
    mode: Literal["auto", "highlight", "whole"] = "auto"
    clip_count: int = Field(default=1, ge=1, le=1, description="clips per job; only 1 for now")
    clip_duration_sec: ClipDuration = ClipDuration()
    focus: str | None = Field(default=None, max_length=500, description="free-text hint, e.g. 'punchline'")
    source_lang: str = Field(default="auto", pattern=r"^(auto|[a-z]{2,3})$")
    target_lang: TargetLang = "ja"
    class_id: str | None = Field(
        default=None, pattern=ID_PATTERN, description="use this class; null: find the one that fits"
    )
    captions: Captions = Captions()
    voiceover: Voiceover | None = Field(
        default=None, description="override the class: regular script or one hook/payoff"
    )
    narration: Narration = Narration()
    sfx: Sfx = Sfx()
    qa_enabled: StrictBool = True
    subtitles_only: StrictBool = False
    translation_thinking: StrictBool = False
    priority: Literal["fast", "batch"] = "fast"

    @field_validator("url")
    @classmethod
    def _http_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        parts = urlsplit(v)
        if len(v) > MAX_URL or parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("url must be an http(s) URL")
        return v


class SubmitRequest(JobRequest):
    """`POST /jobs`: the URL is required. `rights_confirmed` (README §12) may be left out on this internal API;
    an explicit false is refused. The MCP gateway will require it."""

    url: str
    rights_confirmed: Literal[True] | None = None
