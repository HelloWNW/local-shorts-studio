"""How each stage is carried out: HTTP calls to the stage services, in-process calls to `lss.brain` / `lss.subs`.

This is the only module that knows the other packages' APIs. The libraries are imported when a stage runs, so the
queue, the HTTP API and the tests work without them.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lss.config import Config
from lss.orchestrator.errors import INTERNAL, RETRYABLE_GPU, StageError
from lss.orchestrator.fit import fit_lines, retime_captions
from lss.orchestrator.http import call_json
from lss.orchestrator.request import JobRequest
from lss.orchestrator.result import read_json
from lss.orchestrator.runner import STAGES, JobContext, write_json
from lss.slots.client import SlotError

SERVICES = {"fetch": 8090, "asr": 8091, "reframe": 8092, "tts": 8093, "render": 8094}


def service_urls(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """http://<service>:<port> on lss-internal; LSS_<SERVICE>_URL overrides one (e.g. an SSH tunnel)."""
    env = os.environ if env is None else env
    return {
        name: (env.get(f"LSS_{name.upper()}_URL") or f"http://{name}:{port}").rstrip("/")
        for name, port in SERVICES.items()
    }


@dataclass
class Libraries:
    """The in-process stages, replaceable in tests. Defaults import the real packages on first use."""

    open_slots: Callable[..., Any] | None = None
    highlight: Callable[..., dict] | None = None
    highlight_request: Callable[..., Any] | None = None
    scene: Callable[..., dict] | None = None
    script: Callable[..., dict] | None = None
    shorten: Callable[..., str] | None = None
    captions: Callable[..., list[dict]] | None = None
    subs: Callable[..., dict] | None = None
    tts_job: Callable[..., dict] | None = None
    tts_line: Callable[..., float] | None = None
    stretch: Callable[..., float] | None = None

    _SOURCES = {
        "open_slots": ("lss.brain", "open_slots"),
        "highlight": ("lss.brain", "select_highlight"),
        "highlight_request": ("lss.brain", "HighlightRequest"),
        "scene": ("lss.brain", "describe_scene"),
        "script": ("lss.brain", "write_script"),
        "shorten": ("lss.brain", "shorten"),
        "captions": ("lss.brain", "narration_captions"),
        "subs": ("lss.subs", "make_subs"),
        "tts_job": ("lss.tts", "synthesize_job"),
        "tts_line": ("lss.tts", "synthesize_line"),
        "stretch": ("lss.render", "stretch"),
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


class PipelineStages:
    def __init__(
        self,
        cfg: Config | None = None,
        *,
        urls: Mapping[str, str] | None = None,
        libs: Libraries | None = None,
        call: Callable[..., dict] = call_json,
    ):
        self.cfg = cfg
        self.urls = dict(urls or service_urls())
        self.libs = libs or Libraries()
        self.call = call
        self._slots: Any = None

    @property
    def slots(self) -> Any:
        if self._slots is None:
            self._slots = self.libs.use("open_slots")(self.cfg)
        return self._slots

    # ---------- runner interface ----------
    def run(self, name: str, ctx: JobContext) -> dict:
        try:
            return getattr(self, f"_{name}")(ctx)
        except SlotError as e:
            raise StageError("llm_slot", RETRYABLE_GPU, str(e)) from e
        except Exception as e:
            if hasattr(e, "retryable"):  # the libraries' own errors (BrainError, ...)
                raise StageError(f"{name}_failed", RETRYABLE_GPU if e.retryable else INTERNAL, str(e)) from e
            raise

    def parallel(self, names: tuple[str, ...]) -> bool:
        """Scene and subs may overlap only on two different, healthy slots; on one GPU they would swap models."""
        try:
            used = {self.slots.slot_for(task) for task in ("text_llm", "vlm")}
            return len(used) == 2 and all(self.slots.client(s).health() for s in used)
        except (SlotError, StageError):
            return False

    def admission(self, req: JobRequest) -> str | None:
        """Reason not to accept a job now (README §5.1): vision is needed and no vision slot answers."""
        if not req.narration.scene_description:
            return None
        if any(self.slots.client(s).health() for s in self.slots.candidates("vlm")):
            return None
        return "vision_gpu_unavailable"

    # ---------- services ----------
    def _post(self, service: str, path: str, body: dict, stage: str) -> dict:
        # A little less than the runner's limit, so a slow service is reported as one and can be retried.
        return self.call("POST", self.urls[service] + path, body, timeout=STAGES[stage].timeout - 5)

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
        body = {"job_id": ctx.job_id}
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

    def _make_room(self, task: str) -> None:
        """Unload the LLM from the GPU this task prefers (README §5.5), so both fit on a shared card."""
        order = getattr(self.cfg.placement, task, None) if self.cfg else None
        if not order or order[0] == "cpu":
            return
        slot = self.cfg.gpus[order[0]].slot
        try:
            client = self.slots.client(slot)
            for model in client.loaded():
                client.unload(model)
                client.wait_unloaded(model)
        except (SlotError, KeyError):
            pass  # no such slot running: nothing to free. If VRAM is short the service falls back or reports it.

    # ---------- libraries ----------
    def _highlight(self, ctx: JobContext) -> dict:
        r = ctx.request
        req = self.libs.use("highlight_request")(
            mode=r.mode,
            clip_count=r.clip_count,
            min_sec=r.clip_duration_sec.min,
            max_sec=r.clip_duration_sec.max,
            focus=r.focus or "",
            lang=r.target_lang,
        )
        return self.libs.use("highlight")(ctx.dir, self.slots, req)

    def _scene(self, ctx: JobContext) -> dict:
        return self.libs.use("scene")(ctx.dir, self.slots)

    def _subs(self, ctx: JobContext) -> dict:
        return self.libs.use("subs")(ctx.dir, self.slots, lang=ctx.request.target_lang)

    def _script(self, ctx: JobContext) -> dict:
        return self.libs.use("script")(ctx.dir, self.slots, lang=ctx.request.target_lang)

    def _tts(self, ctx: JobContext) -> dict:
        self._make_room("tts")
        return self.libs.use("tts_job")(ctx.dir, cfg=self.cfg, base_url=self.urls["tts"])

    def _fit(self, ctx: JobContext) -> dict:
        path = ctx.dir / "narration" / "narration.json"
        record = read_json(path)
        if not record.get("lines"):
            return {}

        def synthesize(text: str, lang: str, wav: Path) -> float:
            return self.libs.use("tts_line")(text, lang, wav, cfg=self.cfg, base_url=self.urls["tts"])

        fitted, warnings = fit_lines(
            ctx.dir,
            record,
            shorten=lambda text, max_sec, lang: self.libs.use("shorten")(self.slots, text, max_sec, lang),
            synthesize=synthesize,
            stretch=lambda wav, factor: self.libs.use("stretch")(wav, factor),
        )
        write_json(path, fitted)
        script_path = ctx.dir / "narration" / "script.json"
        write_json(script_path, retime_captions(read_json(script_path), fitted, self.libs.use("captions")))
        return {"warnings": warnings}
