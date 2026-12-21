"""How each stage is carried out: HTTP calls to the stage services, in-process calls to `lss.brain` / `lss.subs`.

This is the only module that knows the other packages' APIs. The libraries are imported when a stage runs, so the
queue, the HTTP API and the tests work without them.
"""

from __future__ import annotations

import contextlib
import io
import os
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lss import jobscope
from lss.classes import ClassStore, job_edit
from lss.classes.model import BUILTIN, SNAPSHOT
from lss.commentary import commentary_off
from lss.config import Config, Narration, RenderSettings, TtsSettings
from lss.orchestrator.errors import INTERNAL, RETRYABLE_GPU, Cancelled, StageError
from lss.orchestrator.fit import fit_lines, retime_captions, too_long
from lss.orchestrator.held import RECORD, forced
from lss.orchestrator.http import call_json
from lss.orchestrator.request import JobRequest
from lss.orchestrator.result import read_json
from lss.orchestrator.runner import STAGES, JobContext, write_json
from lss.slots.client import SlotError

# fit records shortened lines with the tts model (and asks the text LLM, which stays resident).
TASK_OF = {"asr": "asr", "classify": "vlm", "highlight": "text_llm", "reframe": "reframe", "scene": "vlm",
           "locate": "vlm", "subs": "text_llm", "script": "text_llm", "tts": "tts", "fit": "tts"}  # fmt: skip
DEFAULT_GPU = {"text_llm": "gpu1", "vlm": "gpu2", "asr": "gpu3", "reframe": "gpu3", "tts": "gpu3"}  # 3-GPU layout
SHORT_SEC = 60.0  # a source this short is never cut, unless the request says mode "highlight"
SERVICES = {"fetch": 8090, "asr": 8091, "reframe": 8092, "tts": 8093, "render": 8094}
# Stages whose service can stop a job's work: POST <path>/<job_id>/cancel.
CANCEL_PATHS = {"asr": ("asr", "/transcribe"), "reframe": ("reframe", "/reframe"), "render": ("render", "/render")}


def service_urls(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """http://<service>:<port> on lss-internal; LSS_<SERVICE>_URL overrides one (e.g. an SSH tunnel)."""
    env = os.environ if env is None else env
    return {
        name: (env.get(f"LSS_{name.upper()}_URL") or f"http://{name}:{port}").rstrip("/")
        for name, port in SERVICES.items()
    }


def sound_categories() -> dict[str, list[tuple[str, str]]] | None:
    """(id, description) of the sound categories that have clips, from the sound library; None without it."""
    try:
        from lss.sounds.library import SoundLibrary  # type: ignore[import-not-found]

        library = SoundLibrary()
        return {
            kind: [(c["id"], c["description"]) for c in library.categories(kind) if c.get("clips")]
            for kind in ("sfx", "bgm")
        }
    except Exception:  # noqa: BLE001  not installed or unreadable: the built-in categories
        return None


class _Stoppable:
    """The tts client of one job: a job that was given up on records no further line."""

    def __init__(self, client: Any, ctx: JobContext):
        self._client, self._ctx = client, ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def speech(self, *args: Any, **kwargs: Any) -> Any:
        if self._ctx.stop.is_set():
            raise Cancelled
        return self._client.speech(*args, **kwargs)


@dataclass
class Libraries:
    """The in-process stages, replaceable in tests. Defaults import the real packages on first use."""

    open_slots: Callable[..., Any] | None = None
    classify: Callable[..., dict] | None = None
    highlight: Callable[..., dict] | None = None
    highlight_request: Callable[..., Any] | None = None
    scene: Callable[..., dict] | None = None
    locate: Callable[..., dict] | None = None
    ocr: Callable[..., dict] | None = None
    qa: Callable[..., dict] | None = None
    script: Callable[..., dict] | None = None
    shorten: Callable[..., str] | None = None
    captions: Callable[..., list[dict]] | None = None
    layers: Callable[..., Any] | None = None
    subs: Callable[..., dict] | None = None
    tts_client: Callable[..., Any] | None = None
    tts_settings: Callable[..., Any] | None = None
    narrate: Callable[..., dict] | None = None
    propose: Callable[..., dict] | None = None
    recheck: Callable[..., list[str]] | None = None

    _SOURCES = {
        "open_slots": ("lss.brain", "open_slots"),
        "classify": ("lss.brain", "classify_video"),
        "highlight": ("lss.brain", "select_highlight"),
        "highlight_request": ("lss.brain", "HighlightRequest"),
        "scene": ("lss.brain", "describe_scene"),
        "locate": ("lss.brain", "locate_subjects"),
        "ocr": ("lss.ocr", "run_ocr"),
        "qa": ("lss.qa.stage", "run_qa"),
        "script": ("lss.brain", "write_script"),
        "shorten": ("lss.brain", "shorten"),
        "captions": ("lss.brain", "narration_captions"),
        "layers": ("lss.brain", "one_layer"),
        "subs": ("lss.subs", "run_subs"),
        "tts_client": ("lss.tts", "TtsClient"),
        "tts_settings": ("lss.config", "TtsSettings"),
        "narrate": ("lss.tts", "narrate"),
        "propose": ("lss.brain", "propose_class"),
        "recheck": ("lss.brain", "recheck_script"),
    }

    def use(self, name: str) -> Callable[..., Any]:
        fn = getattr(self, name)
        if fn is None:
            import importlib

            module, attr = self._SOURCES[name]
            try:
                fn = getattr(importlib.import_module(module), attr)
            except (ImportError, AttributeError) as e:
                raise StageError("not_installed", INTERNAL, f"{module}.{attr} is not available: {e}") from e
            setattr(self, name, fn)
        return fn


def _is_retryable(e: BaseException | None) -> bool:
    """The libraries mark their errors with `retryable`; an error caused by an LLM slot is a slot problem."""
    while e is not None:
        if isinstance(e, SlotError) or getattr(e, "retryable", False):
            return True
        e = e.__cause__
    return False


class PipelineStages:
    def __init__(
        self,
        cfg: Config | None = None,
        *,
        urls: Mapping[str, str] | None = None,
        libs: Libraries | None = None,
        call: Callable[..., dict] = call_json,
        classes: ClassStore | None = None,
    ):
        self.cfg = cfg
        self.classes = classes or ClassStore(voices=cfg.tts.voices if cfg else None)
        self.urls = dict(urls or service_urls())
        self.libs = libs or Libraries()
        self.call = call
        self._slots: Any = None
        self.brokered = False  # GPU leases are in use: the broker unloads an idle model when its room is needed
        self.separate: frozenset[str] = frozenset()
        self.render_slots = cfg.render.concurrency if cfg else RenderSettings().concurrency

    @property
    def slots(self) -> Any:
        if self._slots is None:
            self._slots = self.libs.use("open_slots")(self.cfg)
        return self._slots

    # ---------- runner interface ----------
    def run(self, name: str, ctx: JobContext) -> dict:
        try:
            return getattr(self, f"_{name}")(ctx)
        except StageError:
            raise
        except Exception as e:
            if _is_retryable(e):
                raise StageError(f"{name}_failed", RETRYABLE_GPU, str(e)) from e
            raise

    def lane(self, name: str, ctx: JobContext | None = None) -> tuple[str, str]:
        """Where a stage runs and which model it needs there: the first GPU of the task's placement list.
        With a `ctx`, a stage that turns out to need no model for this job does not queue for one."""
        task = TASK_OF.get(name)
        if ctx and not self._needs_model(name, ctx):
            return "local", "local"
        if not task:
            queue = "net" if name == "fetch" else name
            return queue, queue
        order = getattr(self.cfg.placement, task) if self.cfg else (DEFAULT_GPU[task],)
        return order[0], task

    def _needs_model(self, name: str, ctx: JobContext) -> bool:
        if name in ("tts", "fit") and commentary_off(ctx.request, read_json(ctx.dir / "narration" / "script.json")):
            return False
        if name == "classify":
            return ctx.request.class_id is None
        if name == "highlight":
            t = read_json(ctx.dir / "asr" / "transcript.json")
            duration = t.get("duration_sec")
            limit = max(SHORT_SEC, ctx.request.clip_duration_sec.max) if ctx.request.mode == "auto" else None
            short = limit is not None and duration is not None and duration <= limit
            return not (ctx.request.mode == "whole" or t.get("speechless") or short)
        if name == "subs":
            t = read_json(ctx.dir / "asr" / "transcript.json")
            langs = {t.get("language"), *(r.get("language") for r in t.get("language_runs") or [])}
            silent = not t or t.get("speechless")
            if not ctx.request.captions.enabled:
                return False
            # Sentence-based ASR has a restoration modality even when OCR is
            # absent, unreadable, or too short to translate.  Cue-only legacy
            # transcripts intentionally stay on the old path.
            if not silent and t.get("sentences"):
                return True
            if not silent and langs != {ctx.request.target_lang}:
                return True
            from lss.subs.burned import needs_translation  # overlay text in another language: translated too

            cfg = getattr(self, "cfg", None)
            min_sec = cfg.translate.unpaired_min_sec if cfg else 3.0
            return needs_translation(
                read_json(ctx.dir / "ocr" / "ocr.json"), ctx.request.target_lang, min_sec, speech=not silent
            )
        if name == "fit":
            return any(map(too_long, read_json(ctx.dir / "narration" / "narration.json").get("lines") or []))
        return True

    def admission(self, req: JobRequest) -> str | None:
        """Reason not to accept a job now (README §5.1): vision is needed and no vision slot answers."""
        if req.class_id and not req.narration.scene_description:
            return None
        if any(self.slots.client(s).health() for s in self.slots.candidates("vlm")):
            return None
        return "vision_gpu_unavailable"

    # ---------- services ----------
    def _post(self, service: str, path: str, body: dict, stage: str) -> dict:
        # A little less than the runner's limit, so a slow service is reported as one and can be retried.
        try:
            return self.call("POST", self.urls[service] + path, body, timeout=jobscope.call_sec(STAGES[stage].timeout))
        except StageError as e:
            if e.code == "timeout":  # the work must be gone before a second attempt
                self._cancel_service(stage, body["job_id"])
            raise

    def _cancel_service(self, stage: str, job_id: str) -> None:
        if stage not in CANCEL_PATHS:
            return
        service, path = CANCEL_PATHS[stage]
        with contextlib.suppress(StageError):  # not there: nothing runs; it also stops when the call hangs up
            self.call("POST", f"{self.urls[service]}{path}/{job_id}/cancel", {}, timeout=20)

    def abort(self, name: str, ctx: JobContext) -> None:
        """The runner gave up on this stage (cancel, time limit): stop its work."""
        ctx.stop.set()
        self._cancel_service(name, ctx.job_id)

    def _fetch(self, ctx: JobContext) -> dict:
        if not ctx.request.url:
            raise StageError("no_source", "non_retryable_input", "no URL and no video in src/")
        try:
            out = self._post("fetch", "/fetch", {"url": ctx.request.url, "job_id": ctx.job_id}, "fetch")
        except StageError as e:
            # The bundle is there already: an earlier attempt finished after we stopped waiting for it.
            if e.code == "job_exists" and (ctx.dir / "src" / "meta.json").is_file():
                return {}
            raise
        return {"warnings": (out.get("manifest") or {}).get("warnings") or []}

    def _asr(self, ctx: JobContext) -> dict:
        self._make_room("asr")
        # A lease with the broker frees a kept model when its room is needed; without one nobody would.
        body: dict[str, Any] = {"job_id": ctx.job_id} | ({"keep_loaded": True} if self.brokered else {})
        if ctx.request.source_lang != "auto":
            body["language"] = ctx.request.source_lang
        return self._post("asr", "/transcribe", body, "asr")

    def _reframe(self, ctx: JobContext) -> dict:
        self._make_room("reframe")
        segment = read_json(ctx.dir / "highlight" / "segments.json")["segments"][0]
        body = {"job_id": ctx.job_id, "start": segment["start"], "end": segment["end"]}
        return self._post("reframe", "/reframe", body, "reframe")

    def _render(self, ctx: JobContext) -> dict:
        out = self._post("render", "/render", {"job_id": ctx.job_id}, "render")
        if not (ctx.dir / "out" / "final.mp4").is_file():
            raise StageError("no_output", INTERNAL, "render reported success but out/final.mp4 is missing")
        return out

    def _qa(self, ctx: JobContext) -> dict:
        """The last check (CPU, in this process). A fault of a text goes back to the stage that wrote it."""
        report = self.libs.use("qa")(ctx.dir)
        if report["retrying"]:
            return {"rewind": report["retrying"]}
        if report["result"] == "failed":  # the job's files stay, so the video can be watched
            raise StageError("qa_failed", INTERNAL, report["message"])
        return {}

    def _make_room(self, task: str) -> None:
        """Unload the LLM from the GPU this task prefers (README §5.5), so both fit on a shared card."""
        order = getattr(self.cfg.placement, task, None) if self.cfg else None
        if not order or order[0] == "cpu" or order[0] in self.separate:
            return
        slot = self.cfg.gpus[order[0]].slot
        try:
            client = self.slots.client(slot)
            for model in client.loaded():
                client.unload(model)
                client.wait_unloaded(model)
        except (SlotError, KeyError):
            pass  # no such slot running: nothing to free. If VRAM is short the service falls back or reports it.

    # ---------- after a job ----------
    def propose_class(self, job_dir: Path) -> dict:
        """The body of a new class for a held job (not a stage: lss.orchestrator.propose calls it)."""
        out = self.libs.use("propose")(job_dir, self.slots, self.classes.get(BUILTIN), sounds=sound_categories())
        return out["body"]

    # ---------- libraries ----------
    def _classify(self, ctx: JobContext) -> dict:
        """The class, and a copy of it for the stages after this one."""
        if ctx.request.class_id:
            found = forced(self.classes, ctx.request.class_id)
            write_json(ctx.dir / RECORD, found)
            cls = self.classes.get(ctx.request.class_id)
        else:
            classes = self.classes.candidates()
            found = self.libs.use("classify")(ctx.dir, self.slots, classes)
            cls = next((c for c in classes if c.id == found["class_id"]), None)
        if cls:
            write_json(ctx.dir / SNAPSHOT, self.classes.snapshot(cls))
        return found

    def _highlight(self, ctx: JobContext) -> dict:
        r = ctx.request
        duration = read_json(ctx.dir / "asr" / "transcript.json").get("duration_sec")
        short = r.mode == "auto" and duration is not None and duration <= SHORT_SEC
        req = self.libs.use("highlight_request")(
            mode="whole" if short else r.mode,
            clip_count=r.clip_count,
            min_sec=r.clip_duration_sec.min,
            max_sec=r.clip_duration_sec.max,
            focus=r.focus or "",
            lang=r.target_lang,
        )
        return self.libs.use("highlight")(ctx.dir, self.slots, req)

    def _scene(self, ctx: JobContext) -> dict:
        return self.libs.use("scene")(ctx.dir, self.slots, locate=False)

    def _locate(self, ctx: JobContext) -> dict:
        return self.libs.use("locate")(ctx.dir, self.slots)

    def _ocr(self, ctx: JobContext) -> dict:
        """Text in the picture (CPU, in this process): ocr/ocr.json."""
        try:
            out = self.libs.use("ocr")(ctx.dir)
        except Exception as e:  # noqa: BLE001  the video is still made, keeping clear of the vision model's rough text
            (ctx.dir / "ocr" / "ocr.json").unlink(missing_ok=True)
            return {"warnings": [f"text in the picture not read, so not translated and only roughly avoided: {e}"]}
        found = [b for b in out.get("blocks") or [] if b.get("kind") != "scene"]
        return {"blocks": len(found), "timings": out.get("timings") or {}}

    def _subs(self, ctx: JobContext) -> dict:
        captions, lang = ctx.request.captions, ctx.request.target_lang
        if not captions.enabled:
            write_json(
                ctx.dir / "subs" / "cues.json", {"lang": lang, "source_lang": None, "cues": [], "backend": "none"}
            )
            return {}

        def chat(messages: list[dict], **kwargs: Any) -> Any:
            lease = self.slots.acquire("text_llm")  # loads the model only if it is needed
            if ctx.request.translation_thinking and "gemma" not in lease.model.casefold():
                raise SlotError("translation thinking requires a Gemma text model")
            return lease.chat(messages, **kwargs)

        return self.libs.use("subs")(
            ctx.dir,
            lang,
            cfg=self.cfg,
            chat=chat,
            style=captions.style,
            position=captions.position,
            translation_thinking=ctx.request.translation_thinking,
        )

    def _script(self, ctx: JobContext) -> dict:
        r = ctx.request
        level = r.narration.voiceover if r.narration.enabled else "none"
        out = self.libs.use("script")(
            ctx.dir,
            self.slots,
            r.target_lang,
            settings=self._pace(ctx),
            voiceover=None if level == "auto" else level,  # None: whatever config.yaml says
            focus=r.focus or "",
            max_sfx=r.sfx.max if r.sfx.enabled else 0,  # None: what the class says
            voiceover_mode=r.voiceover,  # None: what the class says
        )
        if not r.captions.enabled and (out.get("dialogue") or (out.get("unplaced") or {}).get("dialogue")):
            # The script holds a second version of the subtitles, which render would show.
            path = ctx.dir / "narration" / "script.json"
            script = read_json(path)
            unplaced = script.get("unplaced")
            script |= {"unplaced": {**unplaced, "dialogue": []}} if unplaced else {}
            write_json(path, {**script, "dialogue": [], "people": []})
        return out

    def _pace(self, ctx: JobContext) -> Any:
        """The narration settings with the speaking rate of the class's voice: known rates are for the default one."""
        settings, lang = getattr(self.cfg, "narration", None), ctx.request.target_lang
        usual = (self.cfg.tts if self.cfg else TtsSettings()).voices.get(lang)
        voice = getattr(job_edit(ctx.dir).voice, lang, None)
        if not voice or not usual or voice.speed == usual.speed:
            return settings
        from lss.brain.lang import rate

        settings = settings or Narration()
        per_sec = rate(lang, settings.units_per_sec) * voice.speed / usual.speed
        return settings.model_copy(update={"units_per_sec": {**settings.units_per_sec, lang: per_sec}})

    def _voice(self, ctx: JobContext) -> tuple[Any, Any]:
        """(tts client, tts settings with the voice of the class, described by the request if it does that)."""
        settings = getattr(self.cfg, "tts", None) or self.libs.use("tts_settings")()
        lang, caption = ctx.request.target_lang, ctx.request.narration.voice
        if chosen := getattr(job_edit(ctx.dir).voice, lang, None):
            settings = settings.model_copy(update={"voices": {**settings.voices, lang: chosen}})
        if caption and lang in settings.voices:
            voice = settings.voices[lang].model_copy(update={"voice_caption": caption})
            settings = settings.model_copy(update={"voices": {**settings.voices, lang: voice}})
        client = self.libs.use("tts_client")(self.urls["tts"], api_key=os.environ.get("LSS_TTS_API_KEY") or None)
        return client, settings

    def _tts(self, ctx: JobContext) -> dict:
        if commentary_off(ctx.request, read_json(ctx.dir / "narration" / "script.json")):
            self._empty_narration(ctx)
            return {}
        client, settings = self._voice(ctx)
        if read_json(ctx.dir / "narration" / "script.json").get("lines"):
            self._make_room("tts")
        return self.libs.use("narrate")(ctx.dir, _Stoppable(client, ctx), settings, lang=ctx.request.target_lang)

    def _fit(self, ctx: JobContext) -> dict:
        path = ctx.dir / "narration" / "narration.json"
        if commentary_off(ctx.request, read_json(ctx.dir / "narration" / "script.json")):
            self._empty_narration(ctx)
            return {}
        record = read_json(path)
        if not record.get("lines"):
            return {}
        client, settings = self._voice(ctx)
        client = _Stoppable(client, ctx)
        prompts = job_edit(ctx.dir).prompts
        persona = {"persona": prompts.persona} if prompts.persona else {}

        def synthesize(text: str, lang: str, wav: Path) -> float:
            self._make_room("tts")
            data, _ = client.speech(text, settings.voices[lang])
            wav.write_bytes(data)
            with wave.open(io.BytesIO(data)) as w:
                return w.getnframes() / w.getframerate()

        def shorten(text: str, max_sec: float, lang: str, measured: float) -> str:
            self._free_tts()
            return self.libs.use("shorten")(self.slots, text, max_sec, lang, measured_sec=measured, **persona)

        fitted, warnings = fit_lines(
            ctx.dir,
            record,
            shorten=shorten,
            synthesize=synthesize,
            script=read_json(ctx.dir / "narration" / "script.json"),
        )
        write_json(path, fitted)
        script_path = ctx.dir / "narration" / "script.json"
        retimed = retime_captions(read_json(script_path), fitted, self.libs.use("captions"), self.libs.use("layers"))
        write_json(script_path, retimed)
        self._free_tts()  # for the next job's LLM stages, and the checks below
        warnings += self.libs.use("recheck")(ctx.dir, self.slots, [x["i"] for x in fitted["lines"]])
        return {"warnings": warnings}

    def _empty_narration(self, ctx: JobContext) -> None:
        write_json(
            ctx.dir / "narration" / "narration.json",
            {
                "lang": ctx.request.target_lang,
                "voice": None,
                "lines": [],
                "engine": None,
                "device": None,
                "timings": {"total_sec": 0.0, "line_sec": [], "audio_sec": 0.0},
            },
        )

    def _free_tts(self) -> None:
        """When tts and the text LLM prefer the same GPU, the tts model has to leave before the LLM loads."""
        placement = self.cfg.placement if self.cfg else None
        order = getattr(placement, "tts", None)
        if order and order[0] == placement.text_llm[0]:
            with contextlib.suppress(StageError):  # it unloads by itself when idle
                self.call("POST", self.urls["tts"] + "/unload", {}, timeout=60)
