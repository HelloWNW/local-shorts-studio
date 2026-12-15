"""subs stage: <job>/asr/transcript.json + highlight/segments.json -> <job>/subs/{cues.json, subs.srt, subs.ass}."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from lss.asr.srt import to_srt
from lss.classes.model import job_edit
from lss.config import Config
from lss.subs.ass import Layout, build_ass
from lss.subs.burned import burned_in_zones, split_repeated
from lss.subs.cues import build_cues, units_in_clip
from lss.subs.lines import rules_for
from lss.subs.situation import Situation, situation_from
from lss.subs.translate import (
    Chat,
    DeeplTranslator,
    LocalLlmTranslator,
    TranslateError,
    Translator,
    env_chat,
    load_glossary,
)


class SubsError(RuntimeError):
    retryable = False


def read_json(path: Path, *, required: bool = False) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if required:
            raise SubsError(f"missing input: {path.parent.name}/{path.name}") from None
        return None
    except (OSError, ValueError) as e:
        raise SubsError(f"unreadable {path.parent.name}/{path.name}: {e}") from e
    if not isinstance(data, dict):
        raise SubsError(f"{path.parent.name}/{path.name} is not a JSON object")
    return data


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def clip_range(job_dir: Path, transcript: dict) -> tuple[float, float]:
    """Source-time range of the clip: the chosen highlight, or everything when there is no highlight stage output."""
    segments = (read_json(job_dir / "highlight" / "segments.json") or {}).get("segments") or []
    if segments:
        return float(segments[0]["start"]), float(segments[0]["end"])
    ends = [c["end"] for c in transcript.get("cues") or transcript.get("segments") or []]
    return 0.0, float(transcript.get("duration_sec") or max(ends, default=0.0))


def job_situation(job_dir: Path) -> Situation:
    """What the translation needs to know about the video (issue #50): the scene stage's brief and frames, the title
    and the most liked comments. Without scene/scene.json (the scene stage failed) only the post."""
    from lss.brain.job import top_comments  # the brain package loads the LLM stages: only when needed

    meta = read_json(job_dir / "src" / "meta.json") or {}
    comments = [c["text"] for c in top_comments(job_dir, limit=5)]
    return situation_from(read_json(job_dir / "scene" / "scene.json"), meta, comments)


def make_translator(
    cfg: Config | None,
    target: str,
    *,
    chat: Chat | None,
    topic: str | None,
    situation: Situation | None = None,
) -> Translator:
    settings = cfg.translate if cfg else None
    if settings and settings.backend == "deepl":
        return DeeplTranslator(os.environ.get("DEEPL_API_KEY", ""))
    if chat is None:
        found = env_chat()
        if found is None:
            raise TranslateError("no text LLM: pass `chat` or set LSS_LLM_TEXT_URL")
        chat = found[0]
    glossary = load_glossary(settings.glossary_file if settings else None, target)
    return LocalLlmTranslator(chat, glossary, topic, situation)


def run_subs(
    job_dir: str | Path,
    lang: str,
    *,
    cfg: Config | None = None,
    chat: Chat | None = None,
    translator: Translator | None = None,
    style: str = "standard",
    position: str = "auto",
) -> dict:
    """Write <job>/subs/ and return the content of cues.json.

    `chat` is a text-LLM call with the signature of `lss.slots.manager.Lease.chat`; without it `LSS_LLM_TEXT_URL` is
    used. The LLM is only contacted when something has to be translated. subs.ass uses scene/scene.json when it already
    exists; render places the subtitles again with the final scene, because the two stages run in parallel.
    """
    t0 = time.monotonic()
    job_dir = Path(job_dir)
    rules = rules_for(lang)
    transcript = read_json(job_dir / "asr" / "transcript.json", required=True)
    start, end = clip_range(job_dir, transcript)
    units = units_in_clip(transcript, start, end)
    foreign = [i for i, u in enumerate(units) if u.lang != lang]
    texts, backend = [u.text for u in units], "none"
    translate_sec = 0.0
    if foreign:
        situation = job_situation(job_dir)
        translator = translator or make_translator(cfg, lang, chat=chat, topic=situation.title, situation=situation)
        t1 = time.monotonic()
        done = translator.translate([units[i] for i in foreign], lang, rules)
        translate_sec = time.monotonic() - t1
        backend = translator.name
        for i, text in zip(foreign, done, strict=True):
            texts[i] = text
    cues = build_cues(units, texts, rules, end - start)
    layout = Layout()
    scene = read_json(job_dir / "scene" / "scene.json")
    zones = burned_in_zones(scene, layout)
    shown, _ = split_repeated(cues, scene)
    try:
        look = job_edit(job_dir).subtitles
    except ValueError as e:
        raise SubsError(f"unusable class of the job: {e}") from e
    ass = build_ass(shown, lang, end - start, style=style, position=position, layout=layout, zones=zones, look=look)
    result = {
        "lang": lang,
        "source_lang": transcript.get("language"),
        "cues": cues,
        "backend": backend,
        # The localization check (lss.subs.translate): what it changed, so a reader can see literal translations go.
        "checked": getattr(translator, "checked", []) if foreign else [],
        # True: `text` is the shared localization with the situation; the script reuses it for the dialogue as it is.
        "localized": isinstance(translator, LocalLlmTranslator) if foreign else True,
        "style": style,
        "position": position,
        "timings": {"translate_sec": round(translate_sec, 3), "total_sec": round(time.monotonic() - t0, 3)},
    }
    out = job_dir / "subs"
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "subs.srt", to_srt(cues))
    write_atomic(out / "subs.ass", ass)
    write_atomic(out / "cues.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def make_subs(job_dir: str | Path, slots, *, lang: str, cfg: Config | None = None, **options) -> dict:
    """`run_subs` with a `lss.slots.manager.SlotManager`. The text model is only loaded when needed."""

    def chat(messages: list[dict], **kwargs):
        return slots.acquire("text_llm").chat(messages, **kwargs)

    return run_subs(job_dir, lang, cfg=cfg, chat=chat, **options)
