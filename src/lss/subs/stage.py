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
from lss.subs.burned import on_screen, plan, split_repeated, translated, zones
from lss.subs.cues import Unit, build_cues, units_in_clip
from lss.subs.lines import LineRules, rules_for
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


def translate_lines(
    translator: Translator, speech: list[Unit], on_screen: list[Unit], lang: str, rules: LineRules
) -> tuple[list[str], list[str]]:
    """(speech, text in the picture) translated in one call, in clip-time order, so each line is localized with its
    neighbours whichever kind they are. The one place the subs stage translates: the localized path of issue #50
    (LocalLlmTranslator with the situation, or DeepL when configured)."""
    lines = sorted([*((u, 0, i) for i, u in enumerate(speech)), *((u, 1, i) for i, u in enumerate(on_screen))],
                   key=lambda x: (x[0].start, x[1]))  # fmt: skip
    if not lines:
        return [], []
    done = translator.translate([u for u, _, _ in lines], lang, rules)
    out: tuple[list[str], list[str]] = ([""] * len(speech), [""] * len(on_screen))
    for (_, kind, i), text in zip(lines, done, strict=True):
        out[kind][i] = text
    return out


def _drop_shown(units: list[Unit], burned: list[dict]) -> tuple[list[Unit], list[dict]]:
    """(units to subtitle, those the overlay text already says at that time)."""
    keep, dropped = [], []
    for u in units:
        if burned and split_repeated([{"start": u.start, "end": u.end, "text": u.text}], burned)[1]:
            dropped.append({"start": round(u.start, 3), "end": round(u.end, 3), "text": u.text})
        else:
            keep.append(u)
    return keep, dropped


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
    used. The LLM is only contacted when something has to be translated: speech, or overlay text in the picture
    (ocr/ocr.json) that the viewer of `lang` cannot read, shown as a caption while it is on screen. subs.ass uses
    scene/scene.json when it already exists; render places the subtitles again with the final scene.
    """
    t0 = time.monotonic()
    job_dir = Path(job_dir)
    rules = rules_for(lang)
    transcript = read_json(job_dir / "asr" / "transcript.json", required=True)
    start, end = clip_range(job_dir, transcript)
    units = units_in_clip(transcript, start, end)
    ocr = read_json(job_dir / "ocr" / "ocr.json")
    burned = plan(ocr, lang, transcript.get("language")) if ocr is not None else None
    # Speech the video already shows as text is shown once: as that text, or as our caption of it.
    units, repeated = _drop_shown(units, burned or [])
    foreign = [i for i, u in enumerate(units) if u.lang != lang]
    to_translate = [e for e in burned or [] if e["action"] == "translate"]
    texts, backend = [u.text for u in units], "none"
    translate_sec = 0.0
    if foreign or to_translate:
        situation = job_situation(job_dir)
        translator = translator or make_translator(cfg, lang, chat=chat, topic=situation.title, situation=situation)
        t1 = time.monotonic()
        seen = [Unit(e["start"], e["end"], e["source_text"], e["source_lang"]) for e in to_translate]
        said, read = translate_lines(translator, [units[i] for i in foreign], seen, lang, rules)
        for i, text in zip(foreign, said, strict=True):
            texts[i] = text
        if to_translate:
            burned = translated(burned or [], read)
        translate_sec = time.monotonic() - t1
        backend = translator.name
    cues = build_cues(units, texts, rules, end - start)
    layout = Layout()
    scene = read_json(job_dir / "scene" / "scene.json")
    shown, _ = split_repeated(cues, burned)
    try:
        look = job_edit(job_dir).subtitles
    except ValueError as e:
        raise SubsError(f"unusable class of the job: {e}") from e
    shown = sorted([*shown, *on_screen(burned, lang, end - start)], key=lambda c: c["start"])
    ass = build_ass(
        shown,
        lang,
        end - start,
        style=style,
        position=position,
        layout=layout,
        zones=zones(burned, scene, layout),
        look=look,
    )
    result = {
        "lang": lang,
        "source_lang": transcript.get("language"),
        "cues": cues,
        "burned_in": burned,  # overlay text in the picture (ocr stage); None: no ocr.json
        "repeated": repeated,  # speech left out because the picture shows it as text
        "backend": backend,
        # The localization check (lss.subs.translate): what it changed, so a reader can see literal translations go.
        "checked": getattr(translator, "checked", []) if foreign or to_translate else [],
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
