"""config.yaml schema: GPUs, per-task GPU priority lists, models, translation backend."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from lss.gpus import DetectedGpu

TASKS = ("text_llm", "vlm", "asr", "reframe", "tts", "render")
CPU_TASKS = ("asr", "reframe", "tts")  # tasks whose placement list may contain "cpu"
TTS_BASE_CHECKPOINT = "Aratako/Irodori-TTS-v5-Small"  # fp32; what tts runs on CPU
# fp32 is the fastest and needs the least CPU (int8 dequantizes layer by layer: 2-4x slower on 2 CPUs), at about twice
# the VRAM. "Aratako/Irodori-TTS-v5-Small-Quantized/int8-weight-only" is the choice for a card with less than 8 GB free.
DEFAULT_TTS_CHECKPOINT = TTS_BASE_CHECKPOINT
MAX_SLOTS = 3
STRATA_SLOT = "llm-a"  # the slot compose/strata-text.yaml replaces


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GpuEntry(_Strict):
    uuid: str = Field(pattern=r"^GPU-[0-9a-fA-F-]{36}$")
    slot: str = Field(pattern=r"^llm-[a-z]$")


class Placement(_Strict):
    """Per-task GPU priority lists, first entry tried first. Only `asr`, `reframe` and `tts` may fall back to `cpu`."""

    text_llm: list[str] = Field(min_length=1)
    vlm: list[str] = Field(min_length=1)
    asr: list[str] = Field(min_length=1)
    reframe: list[str] = Field(default_factory=list)  # empty: same list as asr (they may share a GPU)

    tts: list[str] = Field(default_factory=list)  # empty: same list as asr
    render: list[str] = Field(default_factory=list)  # NVENC; empty: same list as vlm

    @model_validator(mode="after")
    def _follow_asr(self) -> Placement:
        if not self.reframe:
            self.reframe = list(self.asr)
        self.tts = self.tts or list(self.asr)
        self.render = self.render or list(self.vlm)
        return self


class ModelFile(_Strict):
    file: str
    mmproj: str | None = None


class Models(_Strict):
    text_llm: ModelFile
    vlm: ModelFile | None = None
    asr: str = "large-v3-turbo"  # GPU model (docs/decisions/subtitle-approach.md)
    asr_cpu: str = "small"  # model when ASR falls back to CPU; turbo is 2-5x slower than real time there
    tts: str = DEFAULT_TTS_CHECKPOINT  # Hugging Face repo[/subfolder]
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
    # Printed text with no spoken sentence (a note, narration, a title) is translated only if it is shown longer than
    # this many seconds; a shorter one is only blurred (docs/restore.md, rule d).
    unpaired_min_sec: float = Field(default=3.0, ge=0, allow_inf_nan=False)
    # A spoken sentence with no printed subtitle anywhere in the clip is drawn centred at this height (fraction of the
    # frame height): today's speaker subtitle height.
    speech_default_y: float = Field(default=0.72, gt=0, lt=1, allow_inf_nan=False)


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


class RenderSettings(_Strict):
    """render service (README §7.10): NVENC on a gpu-broker lease."""

    allow_cpu_fallback: bool = False  # true: encode with libx264 when no GPU lease is available or NVENC fails
    concurrency: int = Field(default=2, ge=1, le=4)  # renders at once; they share the container's CPU limit
    vram_mb: int = Field(default=700, ge=1)  # lease size; NVDEC + NVENC peaked at 571 MB for 1080x1920
    gpu_wait_sec: float = Field(default=600.0, ge=0)  # how long to queue for the lease


class BrokerSettings(_Strict):
    """GPU broker (docs/gpu-broker.md): how much VRAM it hands out, and what it may call to unload a model."""

    reserve_mb: int = Field(default=512, ge=0)  # VRAM kept back on every GPU
    gpu_reserve_mb: dict[str, int] = Field(default_factory=dict)  # per GPU, e.g. more on the one driving a display
    any_order: list[str] = Field(default_factory=list)  # GPUs tried for gpu "any"; empty = config order
    unload_hosts: list[str] = Field(default_factory=lambda: ["llm-a", "llm-b", "llm-c", "tts", "asr"])
    unknown_threshold_mb: int = Field(default=700, ge=0)  # unleased VRAM above this is flagged


class SlotSettings(_Strict):
    """Which server runs the text slot (docs/strata-text.md). `strata` needs compose/strata-text.yaml."""

    text_backend: Literal["llamacpp", "strata"] = "llamacpp"
    strata_model: str = "qwen4-35b-a3b-compact"  # the one model the Strata server offers, by its own name


class TtsVoice(_Strict):
    """A voice described in words, or one of the built-in reference voices.

    `reference` names a clip that ships with the service: audio this project synthesized itself, never a recording
    of a person. With it every line is spoken in the same voice (a caption alone gives a different one per text),
    and `voice_caption` is only a description: the model takes a caption or a reference, not both.
    """

    voice_caption: str = Field(min_length=1)  # who speaks
    style_caption: str | None = None  # how it is spoken
    tag: str | None = None  # delivery tag put before every line, e.g. "[calm, measured narration]"
    reference: Literal["bubbly", "cute"] | None = None  # built-in voice clip (lss/tts/voices/<name>.wav)
    seed: int = Field(default=20251213, ge=0)  # fixed: the same voice and audio on every run
    speed: float = Field(default=1.0, ge=0.5, le=2.0)  # speaking rate: the audio is time-stretched, pitch kept


# The owner's choice: a young woman with a cute, girlish voice, speaking 1.4 times as fast as the model does. One
# built-in reference clip keeps her voice the same from line to line, in every language.
NARRATOR_SPEED = 1.4


def _default_voices() -> dict[str, TtsVoice]:
    shared = {"tag": "[cute, playful, fast-paced]", "reference": "cute", "speed": NARRATOR_SPEED}
    return {
        "ja": TtsVoice(
            voice_caption="若い女の子らしい、可愛くて高めの声。ノリがよくて元気いっぱい。",
            style_caption="ショート動画の実況のように、明るくツッコミを入れながら早口で話す。",
            **shared,
        ),
        "en": TtsVoice(
            voice_caption=(
                "A young woman with a cute, girlish, high-pitched voice, lively and playful, a native English speaker."
            ),
            style_caption="Playful short-video commentary, quick and teasing, with clear pronunciation.",
            **shared,
        ),
    }


class TtsSettings(_Strict):
    """Narration voice-over (README §7.8). `voices` entries are added to, or replace, the built-in ja and en."""

    url: str = "http://tts:8093"  # env LSS_TTS_URL overrides
    voices: dict[str, TtsVoice] = Field(default_factory=_default_voices)
    min_free_vram_mb: int = Field(default=7500, ge=0)  # skip a GPU with less free VRAM (int8: 6000)
    idle_unload_sec: int = Field(default=0, ge=0)  # free the VRAM after this idle time; 0 = keep loaded (load: minutes)

    @model_validator(mode="after")
    def _merge_voices(self) -> TtsSettings:
        self.voices = _default_voices() | self.voices
        return self


class InputSettings(_Strict):
    cookies_file: str | None = None  # Netscape cookies file for sites that need login (README §7.1)


class FetchComments(_Strict):
    """Comment tree kept in the ingest bundle: `top` top-level comments, replies `depth` levels deep."""

    top: int = Field(default=50, ge=0)  # 0 = no comments (script v4: was 20)
    depth: int = Field(default=2, ge=0)  # 0 = top-level only, 1 = plus direct replies, ...
    max_replies: int | None = Field(default=3, ge=0)  # per comment; None = no cap (script v4: was 10)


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
    allow_cpu_fallback: bool = False  # ASR, reframe and TTS wait for a GPU instead of running on the CPU
    limits: Limits = Limits()
    input: InputSettings = InputSettings()
    fetch: FetchSettings = FetchSettings()
    asr: AsrSettings = AsrSettings()
    reframe: ReframeSettings = ReframeSettings()
    render: RenderSettings = RenderSettings()
    narration: Narration = Narration()
    slots: SlotSettings = SlotSettings()
    broker: BrokerSettings = BrokerSettings()
    tts: TtsSettings = Field(default_factory=TtsSettings)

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
            "tts": _rotate(by_mem, 2) + ["cpu"],
            "render": _rotate(by_mem, 1),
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
