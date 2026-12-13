"""config.yaml schema: GPUs, per-task GPU priority lists, models, translation backend."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lss.gpus import DetectedGpu

TASKS = ("text_llm", "vlm", "asr", "reframe")
CPU_TASKS = ("asr", "reframe")  # tasks whose placement list may contain "cpu"
MAX_SLOTS = 3
STRATA_SLOT = "llm-a"  # the slot compose/strata-text.yaml replaces


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GpuEntry(_Strict):
    uuid: str = Field(pattern=r"^GPU-[0-9a-fA-F-]{36}$")
    slot: str = Field(pattern=r"^llm-[a-z]$")


class Placement(_Strict):
    """Per-task GPU priority lists: first entry is tried first. Only `asr` and `reframe` may fall back to `cpu`."""

    text_llm: list[str] = Field(min_length=1)
    vlm: list[str] = Field(min_length=1)
    asr: list[str] = Field(min_length=1)
    reframe: list[str] = Field(default_factory=list)  # empty: same list as asr (they may share a GPU)

    @model_validator(mode="after")
    def _reframe_follows_asr(self) -> Placement:
        if not self.reframe:
            self.reframe = list(self.asr)
        return self


class ModelFile(_Strict):
    file: str
    mmproj: str | None = None


class Models(_Strict):
    text_llm: ModelFile
    vlm: ModelFile | None = None
    asr: str = "large-v3-turbo"  # GPU model (docs/decisions/subtitle-approach.md)
    asr_cpu: str = "small"  # model when ASR falls back to CPU; turbo is 2-5x slower than real time there
    combined: bool = False  # one multimodal model serves both text_llm and vlm

    @model_validator(mode="after")
    def _check_vision(self) -> Models:
        if self.combined:
            if not self.text_llm.mmproj:
                raise ValueError("models.combined needs models.text_llm.mmproj (a vision projector)")
        else:
            if self.vlm is None:
                raise ValueError("models.vlm is required unless models.combined is true")
            if not self.vlm.mmproj:
                raise ValueError("models.vlm.mmproj is required")
        return self


class Translate(_Strict):
    backend: Literal["deepl", "local_llm"] = "local_llm"  # deepl needs DEEPL_API_KEY and internet access
    glossary_file: str | None = None  # local_llm: YAML/JSON, `term: translation` or `term: {ja: ..., en: ...}`


class Limits(_Strict):
    """Source limits checked in fetch preflight (README §7.2, §9 disk guard)."""

    max_source_duration_sec: int = Field(default=3600, ge=1)
    max_filesize_mb: int = Field(default=1500, ge=1)
    disk_reserve_mb: int = Field(default=2048, ge=0)


class AsrSettings(_Strict):
    """asr service policy (docs/decisions/subtitle-approach.md)."""

    platform_subtitles: Literal["prefer_manual", "never"] = "prefer_manual"
    hi_ur_default: Literal["hi", "ur"] | None = "ur"  # Hindi/Urdu tie-breaker when no title/track hint exists


class ReframeSettings(_Strict):
    """reframe service (README §7.6)."""

    yolo: bool = False  # person fallback when no face is visible; ultralytics + weights are AGPL-3.0, so opt-in


class BrokerSettings(_Strict):
    """GPU broker (docs/gpu-broker.md): how much VRAM it hands out, and what it may call to unload a model."""

    reserve_mb: int = Field(default=512, ge=0)  # VRAM kept back on every GPU
    gpu_reserve_mb: dict[str, int] = Field(default_factory=dict)  # per GPU, e.g. more on the one driving a display
    any_order: list[str] = Field(default_factory=list)  # GPUs tried for gpu "any"; empty = config order
    unload_hosts: list[str] = Field(default_factory=lambda: ["llm-a", "llm-b", "llm-c", "tts"])
    unknown_threshold_mb: int = Field(default=700, ge=0)  # unleased VRAM above this is flagged


class SlotSettings(_Strict):
    """Which server runs the text slot (docs/strata-text.md). `strata` needs compose/strata-text.yaml."""

    text_backend: Literal["llamacpp", "strata"] = "llamacpp"
    strata_model: str = "qwen4-35b-a3b-compact"  # the one model the Strata server offers, by its own name


class InputSettings(_Strict):
    cookies_file: str | None = None  # Netscape cookies file for sites that need login (README §7.1)


class FetchComments(_Strict):
    """Comment tree kept in the ingest bundle: `top` top-level comments, replies `depth` levels deep."""

    top: int = Field(default=20, ge=0)  # 0 = no comments
    depth: int = Field(default=2, ge=0)  # 0 = top-level only, 1 = plus direct replies, ...
    max_replies: int | None = Field(default=10, ge=0)  # per comment; None = no cap


class FetchSettings(_Strict):
    comments: FetchComments = FetchComments()
    subtitle_langs: list[str] = Field(default_factory=lambda: ["ja", "en"])  # besides the source language


class Narration(_Strict):
    """Commentary script (README §7.8). `auto` decides the amount of voice-over from what carries the story."""

    voiceover: Literal["auto", "none", "minimal", "full"] = "auto"
    # Speaking rate per target language, overriding lss.brain.lang: characters/s (ja) or words/s (en).
    units_per_sec: dict[str, Annotated[float, Field(gt=0)]] = Field(default_factory=dict)


class Config(_Strict):
    gpus: dict[str, GpuEntry] = Field(min_length=1)
    placement: Placement
    models: Models
    translate: Translate = Translate()
    max_concurrent_jobs: int = Field(default=1, ge=1)
    limits: Limits = Limits()
    input: InputSettings = InputSettings()
    fetch: FetchSettings = FetchSettings()
    asr: AsrSettings = AsrSettings()
    reframe: ReframeSettings = ReframeSettings()
    narration: Narration = Narration()
    slots: SlotSettings = SlotSettings()
    broker: BrokerSettings = BrokerSettings()

    @model_validator(mode="after")
    def _check_refs(self) -> Config:
        uuids = [g.uuid.lower() for g in self.gpus.values()]
        if len(set(uuids)) != len(uuids):
            raise ValueError("duplicate GPU uuid in gpus")
        slots = [g.slot for g in self.gpus.values()]
        if len(set(slots)) != len(slots):
            raise ValueError("duplicate slot in gpus")
        for task in TASKS:
            for name in getattr(self.placement, task):
                if name == "cpu":
                    if task not in CPU_TASKS:
                        allowed = " and ".join(f"placement.{t}" for t in CPU_TASKS)
                        raise ValueError(f"'cpu' is only allowed in {allowed}, not placement.{task}")
                elif name not in self.gpus:
                    raise ValueError(f"unknown GPU '{name}' in placement.{task}")
        for name in [*self.broker.gpu_reserve_mb, *self.broker.any_order]:
            if name not in self.gpus:
                raise ValueError(f"unknown GPU '{name}' in broker")
        if self.slots.text_backend == "strata":
            self._check_strata()
        return self

    def _check_strata(self) -> None:
        """The Strata server replaces llm-a and holds one text-only model, so it can't take turns with vision."""
        if self.models.combined:
            raise ValueError("slots.text_backend: strata serves text only; set models.combined to false")
        if self.gpus[self.placement.text_llm[0]].slot != STRATA_SLOT:
            raise ValueError(f"slots.text_backend: strata runs on {STRATA_SLOT}; its GPU must lead placement.text_llm")
        if all(self.gpus[g].slot == STRATA_SLOT for g in self.placement.vlm):
            raise ValueError(f"slots.text_backend: strata needs a GPU other than {STRATA_SLOT}'s in placement.vlm")

    @property
    def profile(self) -> Literal["single", "multi"]:
        return "single" if len(self.gpus) == 1 else "multi"


def load_config(path: str | Path) -> Config:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return Config.model_validate(data)


def _rotate(items: list[str], k: int) -> list[str]:
    k = min(k, len(items) - 1) if items else 0
    return items[k:] + items[:k]


def default_config_for(gpus: list[DetectedGpu]) -> dict:
    """Starting config for the detected GPUs (first MAX_SLOTS).

    The largest-VRAM GPU leads text_llm, the next one leads vlm, the next one leads asr
    and reframe (both small enough to share a card).
    With one GPU every task uses it and stages run in sequence.
    """
    if not gpus:
        raise ValueError("at least one GPU is required")
    gpus = gpus[:MAX_SLOTS]
    names = {g.uuid: f"gpu{i}" for i, g in enumerate(gpus)}
    by_mem = [names[g.uuid] for g in sorted(gpus, key=lambda g: -g.memory_mb)]
    return {
        "gpus": {names[g.uuid]: {"uuid": g.uuid, "slot": f"llm-{chr(ord('a') + i)}"} for i, g in enumerate(gpus)},
        "placement": {
            "text_llm": by_mem,
            "vlm": _rotate(by_mem, 1),
            "asr": _rotate(by_mem, 2) + ["cpu"],
            "reframe": _rotate(by_mem, 2) + ["cpu"],
        },
        "models": {
            # Pick these from your bench/llm results (see bench/README.md).
            "text_llm": {"file": "text-llm/model.gguf"},
            "vlm": {"file": "vlm/model.gguf", "mmproj": "vlm/mmproj.gguf"},
            "asr": "large-v3-turbo",
            "asr_cpu": "small",
        },
        "translate": {"backend": "local_llm"},
        "max_concurrent_jobs": 1,
    }
