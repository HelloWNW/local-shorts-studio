"""orchestrator service: the job queue and its HTTP API on lss-internal, port 8095 (README §4, §6).

    POST /jobs              {"url", "target_lang": "ja"|"en", ...}   the job request (README §6.3)
        202 {"job_id", "status": "queued"}        200 {"status": "busy", "reason", "retry_after_sec"}
    GET  /jobs/<id>         {"job_id", "status", "stage", "progress", "message", "eta_sec", "warnings", "error"}
    GET  /jobs/<id>/timings {"job_id", "status", "timings": finished stages, "live": stages that wait or run now}
    GET  /jobs/<id>/result  result.json; 409 while the job is not finished
    POST /jobs/<id>/cancel  {"job_id", "status"}
    POST /jobs/<id>/rerun   {"class_id"?, "voiceover"?, "captions"?: {"burned_in_mode": plain|blur|null}}
                            run a finished job again from the choice of the class on
    GET  /held              jobs that wait because no class fits their video
    GET  /classes           all classes; POST adds one (docs/classes.md)
    GET  /classes/<id>      one class with `samples` (job ids); PATCH changes it (JSON merge patch)
    GET  /classes/<id>/sample.jpg[?job=]   one 9:16 frame of a job of that class (lss.orchestrator.propose)
    GET  /options           what a request may contain
    POST /tts/preview       {"lang", "voice", "text"?} -> audio/wav, ahead of queued tts work (lss.orchestrator.preview)
    GET  /sounds, /render/options; POST/PATCH/DELETE /sounds/...   sound library, see lss.sounds.routes
    GET  /reviews, /system, /library/...; POST /jobs/<id>/review; GET /jobs/<id>/media/<file>   see lss.review.routes
    GET  /health            {"status": "ok", "queued", "active"}

    python -m lss.orchestrator.service [--port 8095] [--jobs-dir /data/jobs] [--config /config/config.yaml]

Queued jobs are in flight together (scheduler.py).
The state is in SQLite on the jobs volume, so a restart
resumes an interrupted job after its last finished stage.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import re
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import get_args

from pydantic import ValidationError

from lss.classes import ClassError, ClassStore
from lss.classes.model import BurnedInMode
from lss.config import load_config
from lss.gpu.client import URL_ENV, BrokerClient
from lss.orchestrator import store as st
from lss.orchestrator.errors import BAD_INPUT, StageError
from lss.orchestrator.held import UNCHANGED, NotPossible, decision, held_jobs, recheck, rerun
from lss.orchestrator.http import FileReply, error, make_server
from lss.orchestrator.leases import VRAM_MB, BrokerLeases
from lss.orchestrator.preview import TtsPreview, broker_turn
from lss.orchestrator.propose import Proposals
from lss.orchestrator.request import TARGET_LANGS, JobRequest, SubmitRequest
from lss.orchestrator.runner import STAGES, JobRunner, log, progress_of, remove_outputs
from lss.orchestrator.scheduler import Scheduler
from lss.orchestrator.store import JobStore
from lss.qa.report import summary as qa_summary
from lss.review.library import Library
from lss.review.routes import ReviewRoutes
from lss.review.service import Reviews
from lss.review.system import SystemStatus
from lss.sounds.routes import SoundRoutes

DB_NAME = ".orchestrator.sqlite3"
MAX_QUEUE = 20
JOB_PATH = re.compile(r"^/jobs/([A-Za-z0-9][A-Za-z0-9_-]{0,63})(?:/(result|cancel|timings))?$")
RERUN_PATH = re.compile(r"^/jobs/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/rerun$")
CLASS_PATH = re.compile(r"^/classes/([a-z][a-z0-9-]{1,31})$")


def explain(e: ValidationError) -> str:
    parts = [f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg']}" for x in e.errors()[:5]]
    return "; ".join(parts)


@contextlib.contextmanager
def one_job_at_a_time(jobs_dir: Path) -> Iterator[None]:
    """Shared by the service and `lss run`, so both can use one jobs folder without running two jobs at once."""
    with open(jobs_dir / ".runner.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield  # closing the file releases the lock


class Orchestrator:
    def __init__(
        self,
        store: JobStore,
        runner: JobRunner,
        *,
        max_queue: int = MAX_QUEUE,
        idle_sec: float = 2.0,
        library_dir: str | Path | None = None,
        system: SystemStatus | None = None,
        preview: TtsPreview | None = None,
    ):
        self.store, self.runner = store, runner
        self.classes: ClassStore = getattr(runner.stages, "classes", None) or ClassStore()
        self.max_queue, self.idle_sec = max_queue, idle_sec
        self.scheduler = Scheduler(runner, max_in_flight=max_queue)
        self.reviews = Reviews(store, runner.jobs_dir, Library(library_dir), log=log)
        self.preview = preview
        self.review_routes = ReviewRoutes(self.reviews, system or SystemStatus(store, runner.jobs_dir))
        propose = self._propose if callable(getattr(runner.stages, "propose_class", None)) else None
        self.proposals = Proposals(store, runner.jobs_dir, self.classes, propose, log=log)
        self.sound_routes = SoundRoutes(self.classes.sounds, self.classes, log=log)
        self._wake, self._stop = threading.Event(), threading.Event()
        self._thread: threading.Thread | None = None

    # ---------- queue ----------
    def start(self) -> None:
        for job_id in self.store.recover():
            log("recovered", job_id=job_id)
        threading.Thread(target=self._recover_reviews, name="review-recovery", daemon=True).start()
        self._thread = threading.Thread(target=self._loop, name="queue", daemon=True)
        self._thread.start()

    def _recover_reviews(self) -> None:
        try:
            self.reviews.recover()
        except Exception as e:  # noqa: BLE001  it runs again at the next start
            log("review_recovery_error", error=f"{type(e).__name__}: {e}")

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(10)

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            busy = False
            try:
                self.recheck_held()
                with one_job_at_a_time(self.runner.jobs_dir):
                    job = self.store.claim_next()
                    if job:
                        busy = True
                        self.scheduler.drain(self.store.claim_next, first=job, stop=self._stop)
            except Exception as e:  # noqa: BLE001  the queue must survive a bad job or a full disk
                log("queue_error", error=f"{type(e).__name__}: {e}")
                busy = False
            if not busy:
                busy = self._propose_one()
            if not busy:
                self._wake.wait(self.idle_sec)

    def _propose_one(self) -> bool:
        """Low priority: a class proposal for one held job, only when no job waits."""
        if self.store.count(st.QUEUED) or self._stop.is_set():
            return False
        try:
            return self.proposals.step()
        except Exception as e:  # noqa: BLE001
            log("propose_error", error=f"{type(e).__name__}: {e}")
            return False

    def _propose(self, job_dir: Path) -> dict:
        """The text model writes the class, with the lease of its GPU (no stage holds one between batches)."""
        lane, model = self.runner.stages.lane("script")
        self.runner.leases.hold(lane, model, timeout=STAGES["script"].timeout, waiting=lambda: None)
        try:
            return self.runner.stages.propose_class(job_dir)
        finally:
            self.runner.leases.release(lane)

    # ---------- API ----------
    def route(self, method: str, path: str, body: object) -> tuple[int, dict | FileReply]:
        if (answer := self.review_routes.route(method, path, body)) is not None:
            return answer
        if (answer := self.sound_routes.route(method, path, body)) is not None:
            return answer
        if (method, path) == ("GET", "/health"):
            return 200, {
                "status": "ok" if self._thread and self._thread.is_alive() else "degraded",
                "queued": self.store.count(st.QUEUED, *st.PARKED),
                "active": self.store.count(*st.ACTIVE),
            }
        if (answer := self.proposals.route(method, path)) is not None:
            return answer
        if (answer := self.class_routes(method, path, body)) is not None:
            return answer
        if self.preview and (answer := self.preview.route(method, path, body)) is not None:
            return answer
        if (method, path) == ("GET", "/options"):
            return 200, self.options()
        if (method, path) == ("POST", "/jobs"):
            return self.submit(body)
        m = JOB_PATH.match(path)
        action = m.group(2) if m else None
        if not m or method != ("POST" if action == "cancel" else "GET"):
            return 404, error("not_found", BAD_INPUT, "unknown path")
        job = self.store.get(m.group(1))
        if job is None:
            return 404, error("job_not_found", BAD_INPUT, f"no job {m.group(1)}")
        return {None: self.status, "result": self.result, "cancel": self.cancel, "timings": self.timings}[action](job)

    # ---------- classes ----------
    def class_routes(self, method: str, path: str, body: object) -> tuple[int, dict] | None:
        """Everything about classes and held jobs; None if the path is something else."""
        one, again = CLASS_PATH.match(path), RERUN_PATH.match(path)
        try:
            if (method, path) == ("GET", "/classes"):
                return 200, {"classes": [c.model_dump(exclude_none=True) for c in self.classes.all().values()]}
            if (method, path) == ("POST", "/classes"):
                return self._class_changed(201, self.classes.create(body).id)
            if one and method == "GET":
                return 200, self._class_view(one.group(1))
            if one and method == "PATCH":
                return self._class_changed(200, self.classes.patch(one.group(1), body).id)
            if (method, path) == ("GET", "/held"):
                return 200, {"held": held_jobs(self.store, self.runner.jobs_dir)}
            if again and method == "POST":
                return self.rerun(again.group(1), body)
        except ValidationError as e:
            return 400, error("bad_request", BAD_INPUT, explain(e))
        except ClassError as e:
            status = {"not_found": 404, "invalid": 400}.get(e.code, 409)
            return status, error(f"class_{e.code}", BAD_INPUT, str(e))
        return None

    def _class_changed(self, status: int, class_id: str) -> tuple[int, dict]:
        """The answer to a change; `rechecking` = held jobs that now get another chance."""
        queued = self.recheck_held()
        return status, {**self._class_view(class_id), "rechecking": queued}

    def _class_view(self, class_id: str) -> dict:
        """The class with its fallbacks, and the jobs whose frame the editor can show (sample.jpg?job=)."""
        return {**self.classes.snapshot(self.classes.get(class_id)), "samples": self.proposals.samples(class_id)}

    def recheck_held(self) -> list[str]:
        queued = recheck(self.store, self.runner.jobs_dir, self.classes)
        if queued:
            log("recheck", job_ids=queued)
            self._wake.set()
        return queued

    def rerun(self, job_id: str, body: object) -> tuple[int, dict]:
        if not isinstance(body, dict) or set(body) - {"class_id", "voiceover", "captions"}:
            return 400, error("bad_request", BAD_INPUT, "the body may only have class_id, voiceover and captions")
        captions = body.get("captions", UNCHANGED)
        if captions is not UNCHANGED and (
            not isinstance(captions, dict)
            or set(captions) - {"burned_in_mode"}
            or captions.get("burned_in_mode") not in (None, *get_args(BurnedInMode))
        ):
            return 400, error("bad_request", BAD_INPUT, "captions may only have burned_in_mode: plain, blur or null")
        voiceover = body.get("voiceover", UNCHANGED)
        if voiceover not in (UNCHANGED, "full", "once"):
            return 400, error("bad_request", BAD_INPUT, "voiceover must be full or once")
        class_id = body.get("class_id", UNCHANGED)
        if class_id not in (None, UNCHANGED) and (problem := self._unusable(class_id)):
            return 400, error("unknown_class", BAD_INPUT, problem)
        try:
            job = rerun(self.store, self.runner.jobs_dir, job_id, class_id, voiceover=voiceover, captions=captions)
        except KeyError:
            return 404, error("job_not_found", BAD_INPUT, f"no job {job_id}")
        except NotPossible as e:
            return 409, error("not_possible", BAD_INPUT, str(e))
        log("rerun", job_id=job_id, class_id=job["request"].get("class_id"))
        self._wake.set()
        return 202, {"job_id": job_id, "status": job["status"]}

    def _unusable(self, class_id: object) -> str | None:
        usable = [c.id for c in self.classes.candidates()]
        return None if class_id in usable else f"class_id must be one of: {', '.join(usable) or '(no class is in use)'}"

    def submit(self, body: object) -> tuple[int, dict]:
        try:
            req = SubmitRequest.model_validate(body)
        except ValidationError as e:
            return 400, error("bad_request", BAD_INPUT, explain(e))
        if req.class_id and (problem := self._unusable(req.class_id)):
            return 400, error("unknown_class", BAD_INPUT, problem)
        if self.store.count(st.QUEUED, *st.ACTIVE, *st.PARKED) >= self.max_queue:
            return 200, {"status": "busy", "reason": "queue_full", "retry_after_sec": 300}
        try:
            reason = self.runner.stages.admission(req)
        except StageError as e:
            return 500, error(e.code, e.error_class, str(e))
        if reason:
            return 200, {"status": "busy", "reason": reason, "retry_after_sec": 300}
        job_id = uuid.uuid4().hex[:16]
        request = req.model_dump(exclude={"rights_confirmed"})
        self.store.create(job_id, request)
        log("submitted", job_id=job_id, rights_confirmed=req.rights_confirmed, target_lang=req.target_lang)
        self._wake.set()
        return 202, {"job_id": job_id, "status": st.QUEUED}

    def status(self, job: dict) -> tuple[int, dict]:
        averages = self.store.stage_averages()
        progress, eta = progress_of(job, averages, self.store.clock())
        message = job["message"]
        if job["status"] == st.QUEUED:
            ahead = self.store.ahead_of(job)
            message = f"Waiting in the queue ({ahead} ahead)" if ahead else "Starting soon"
            eta = eta and eta * (ahead + 1)
        out = {k: job[k] for k in ("job_id", "status", "stage", "class_id")}
        if job["status"] == st.OUT_OF_CLASS:
            found = decision(self.runner.jobs_dir / job["job_id"])
            out |= {k: found.get(k) for k in ("reason", "expected_class")}
        if found := qa_summary(self.runner.jobs_dir / job["job_id"]):
            out["qa"] = found
        return 200, {
            **out,
            "progress": progress,
            "message": message,
            "eta_sec": eta,
            "warnings": job["warnings"],
            "error": job["error"],
        }

    def timings(self, job: dict) -> tuple[int, dict]:
        return 200, {k: job[k] for k in ("job_id", "status", "timings", "live")}

    def result(self, job: dict) -> tuple[int, dict]:
        if job["status"] != st.SUCCEEDED:
            return 409, error("not_ready", BAD_INPUT, f"job is {job['status']}")
        return 200, self.reviews.result(job)

    def cancel(self, job: dict) -> tuple[int, dict]:
        row = self.store.request_cancel(job["job_id"])
        if row["status"] == st.CANCELLED:
            remove_outputs(self.runner.jobs_dir / job["job_id"])
            return 200, {"job_id": job["job_id"], "status": st.CANCELLED}
        stopping = row["status"] in st.ACTIVE
        return 200, {"job_id": job["job_id"], "status": "cancelling" if stopping else row["status"]}

    def options(self) -> dict:
        schema = JobRequest.model_json_schema()
        return {
            "target_langs": list(TARGET_LANGS),
            "limits": {"clip_count": 1, "max_queue": self.max_queue},
            "request_schema": schema,
        }


def build(jobs_dir: str | Path, config: str | Path | None) -> tuple[JobStore, JobRunner]:
    """Store and runner with the real stages; also used by `lss run`."""
    from lss.orchestrator.stages import PipelineStages

    jobs_dir = Path(jobs_dir).resolve()
    jobs_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config) if config else None
    store = JobStore(jobs_dir / DB_NAME)
    stages = PipelineStages(cfg)
    leases = broker_leases(stages)
    stages.brokered = leases is not None
    return store, JobRunner(store, stages, jobs_dir, leases=leases)


def broker_leases(stages) -> BrokerLeases | None:
    """GPU leases when LSS_GPU_BROKER_URL is set."""
    url = os.environ.get(URL_ENV)
    if not url:
        return None

    def loaded(service: str) -> bool:
        try:
            return bool(stages.call("GET", stages.urls[service] + "/health", None, timeout=15).get("loaded"))
        except StageError:
            return False

    return BrokerLeases(BrokerClient(url), slots=lambda: stages.slots, urls=stages.urls, loaded=loaded)


def tts_preview(jobs_dir: Path, stages) -> TtsPreview:
    """The class editor's voice preview, with a GPU lease at the highest priority when there is a broker."""

    def speak(text: str, voice) -> bytes:
        api_key = os.environ.get("LSS_TTS_API_KEY") or None
        client = stages.libs.use("tts_client")(stages.urls["tts"], api_key=api_key, timeout=600)
        return client.speech(text, voice, preview=True)[0]

    turn, url, gpu = None, os.environ.get(URL_ENV), stages.lane("tts")[0]
    if url and gpu != "cpu":
        client, tts = BrokerClient(url), stages.urls["tts"].rstrip("/")

        def loaded() -> bool:
            try:
                return bool(stages.call("GET", tts + "/health", None, timeout=15).get("loaded"))
            except StageError:
                return False

        def turn():
            return broker_turn(client, gpu, unload_url=f"{tts}/unload", vram_mb=VRAM_MB["tts"], loaded=loaded)

    return TtsPreview(jobs_dir / ".tts-preview", speak, turn=turn, log=log)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lss.orchestrator.service", description="lss orchestrator service")
    p.add_argument("--host", default=os.environ.get("LSS_ORCHESTRATOR_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("LSS_ORCHESTRATOR_PORT", "8095")))
    p.add_argument("--jobs-dir", default=os.environ.get("LSS_JOBS_DIR", "/data/jobs"))
    p.add_argument("--config", default=os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    args = p.parse_args(argv)
    config = args.config if args.config and Path(args.config).is_file() else None
    store, runner = build(args.jobs_dir, config)
    system = SystemStatus(
        store, runner.jobs_dir, cfg=load_config(config) if config else None, broker_url=os.environ.get(URL_ENV, "")
    )
    preview = tts_preview(runner.jobs_dir, runner.stages)
    orch = Orchestrator(store, runner, library_dir=os.environ.get("LSS_LIBRARY_DIR"), system=system, preview=preview)
    orch.start()
    server = make_server("orchestrator", orch.route, args.host, args.port, raw=orch.sound_routes.upload_target)
    log("listening", port=args.port, config=config is not None)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        orch.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
