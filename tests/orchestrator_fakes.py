"""Fake stages, stage services and libraries for the orchestrator tests (no models, no GPU, no network)."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from pathlib import Path

from lss.orchestrator.http import make_server
from lss.orchestrator.runner import JobContext, JobRunner, RetryPolicy, write_json
from lss.orchestrator.store import JobStore


class FakeStages:
    """Scripted outcomes: `plan[stage]` is a list of exceptions/callables/dicts used up one per call."""

    def __init__(self, parallel: bool = False):
        self.calls: list[str] = []
        self.plan: dict[str, list] = defaultdict(list)
        self.is_parallel = parallel
        self.lanes: dict[str, tuple[str, str]] = {}
        self.reason: str | None = None
        self.render_slots = 1

    def run(self, name: str, ctx: JobContext) -> dict:
        self.calls.append(name)
        step = self.plan[name].pop(0) if self.plan[name] else {}
        if callable(step) and not isinstance(step, type):
            step = step(ctx)
        if isinstance(step, BaseException):
            raise step
        return step or {}

    def lane(self, name: str, ctx=None) -> tuple[str, str]:
        if self.lanes:
            return self.lanes.get(name, ("main", name))
        if self.is_parallel and name in ("scene", "subs"):
            return name, name
        return "main", name

    def admission(self, req) -> str | None:
        return self.reason


def make_runner(tmp_path: Path, stages=None, **policy) -> JobRunner:
    store = JobStore(tmp_path / "jobs.sqlite3")
    options = {"backoff_sec": 0.01, "busy_poll_sec": 0.01, **policy}
    return JobRunner(store, stages or FakeStages(), tmp_path, policy=RetryPolicy(**options), cancel_poll_sec=0.01)


def run_job(runner: JobRunner, job_id: str = "j1", **request) -> dict:
    runner.store.create(job_id, {"url": "https://example.com/v", **request})
    return runner.run(runner.store.claim_next())


def svc_error(code: str, cls: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": f"{code} happened"}}


class FakeServices:
    """fetch, asr, reframe and render as one HTTP server that writes what the real ones write."""

    def __init__(self, jobs_dir: Path, *, speechless: bool = False):
        self.jobs_dir, self.speechless = jobs_dir, speechless
        self.requests: list[tuple[str, dict]] = []
        self.fail: dict[str, list[tuple[int, dict]]] = defaultdict(list)
        self._server = make_server("fake", self._route, "127.0.0.1", 0)
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.02,), daemon=True)

    @property
    def urls(self) -> dict[str, str]:
        url = f"http://127.0.0.1:{self._server.server_address[1]}"
        return dict.fromkeys(("fetch", "asr", "reframe", "tts", "render"), url)

    def __enter__(self) -> FakeServices:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _route(self, method: str, path: str, body) -> tuple[int, dict]:
        self.requests.append((path, body))
        if self.fail[path]:
            return self.fail[path].pop(0)
        job = self.jobs_dir / body["job_id"]
        return 200, getattr(self, path.strip("/"))(job)

    def fetch(self, job: Path) -> dict:
        (job / "src").mkdir(parents=True)
        (job / "src" / "video.mp4").write_bytes(b"video")
        meta = {"webpage_url": "https://example.com/v", "uploader": "someone", "title": "Original title"}
        write_json(job / "src" / "meta.json", meta)
        return {"job_id": job.name, "manifest": {"warnings": ["no comments"]}}

    def transcribe(self, job: Path) -> dict:
        write_json(job / "asr" / "transcript.json", {"language": "en", "speechless": self.speechless})
        return {"device": "cpu", "model": "small", "warnings": []}

    def reframe(self, job: Path) -> dict:
        (job / "reframe").mkdir()
        (job / "reframe" / "clip.mp4").write_bytes(b"clip")
        return {"device": "gpu0", "warnings": []}

    def render(self, job: Path) -> dict:
        (job / "out").mkdir(exist_ok=True)
        (job / "out" / "final.mp4").write_bytes(b"final")
        write_json(job / "out" / "render.json", {"duration_sec": 12.5})
        return {"warnings": []}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
