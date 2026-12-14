"""Stage runner: one stage with retries, back-off, cancel and checkpoints, and how a job ends (README §5.4).

Which stage of which job runs when is decided by `scheduler.py`."""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from lss.orchestrator import store as st
from lss.orchestrator.errors import (
    BUSY,
    INTERNAL,
    RETRYABLE,
    RETRYABLE_GPU,
    Cancelled,
    StageError,
)
from lss.orchestrator.leases import NoLeases
from lss.orchestrator.request import JobRequest
from lss.orchestrator.result import build_result
from lss.orchestrator.scheduler import Scheduler
from lss.orchestrator.store import JobStore


@dataclass(frozen=True)
class StageSpec:
    timeout: float  # seconds for one attempt
    typical: float  # seconds, for progress and ETA until real timings exist
    says: str  # status message while it runs
    gpu: bool = False


STAGES: dict[str, StageSpec] = {
    "fetch": StageSpec(900, 20, "Downloading the video"),
    "asr": StageSpec(1800, 20, "Transcribing the speech", gpu=True),
    "highlight": StageSpec(1200, 30, "Choosing the best part", gpu=True),
    "reframe": StageSpec(1800, 40, "Cutting and reframing to 9:16", gpu=True),
    "scene": StageSpec(900, 30, "Describing the scene", gpu=True),
    "subs": StageSpec(1200, 20, "Writing the subtitles", gpu=True),
    "script": StageSpec(1800, 90, "Writing the narration", gpu=True),
    "tts": StageSpec(1200, 30, "Recording the narration", gpu=True),
    "fit": StageSpec(1200, 10, "Fitting the narration to the clip", gpu=True),
    "render": StageSpec(1800, 40, "Rendering the video"),
}
# The plan and the order stages are listed in; what really runs side by side follows scheduler.NEEDS and the lanes.
# The chain ends at out/final.mp4. Delivery (YouTube upload) is added here later as one more stage after render.
PLAN: tuple[tuple[str, ...], ...] = (
    ("fetch",), ("asr",), ("highlight",), ("reframe",), ("scene", "subs"),
    ("script",), ("tts",), ("fit",), ("render",),
)  # fmt: skip


def plan_for(req: JobRequest) -> list[tuple[str, ...]]:
    # Captions and voice are switched off inside their stages: render needs cues.json, and the script also carries the
    # title and the on-screen comments.
    skip = set() if req.narration.scene_description else {"scene"}
    groups = (tuple(s for s in g if s not in skip) for g in PLAN)
    return [g for g in groups if g]


@dataclass
class JobContext:
    job_id: str
    dir: Path
    request: JobRequest
    pending: list[threading.Thread] = field(default_factory=list)  # calls given up on, maybe still writing


class Stages(Protocol):
    def run(self, name: str, ctx: JobContext) -> dict: ...
    def lane(self, name: str) -> tuple[str, str]: ...  # (GPU or queue it runs on, model it needs there)


@dataclass(frozen=True)
class RetryPolicy:
    attempts: int = 3
    backoff_sec: float = 5.0
    busy_poll_sec: float = 5.0
    defer_sec: float = 600.0
    max_deferrals: int = 6


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), file=sys.stderr, flush=True)


class JobRunner:
    def __init__(
        self,
        store: JobStore,
        stages: Stages,
        jobs_dir: str | Path,
        *,
        policy: RetryPolicy = RetryPolicy(),  # noqa: B008  frozen
        sleep: Callable[[float], None] | None = None,
        cancel_poll_sec: float = 0.5,
        leases=None,
    ):
        self.store, self.stages, self.policy = store, stages, policy
        self.jobs_dir = Path(jobs_dir)
        self.cancel_poll_sec = cancel_poll_sec
        self._sleep = sleep
        self.leases = leases or NoLeases()

    # ---------- one job ----------
    def run(self, job: dict) -> dict:
        """Run a claimed job to a final or parked state and return its row."""
        Scheduler(self).drain(first=job)
        return self.store.require(job["job_id"])

    def context(self, job: dict) -> JobContext:
        ctx = JobContext(job["job_id"], self.jobs_dir / job["job_id"], JobRequest.model_validate(job["request"]))
        ctx.dir.mkdir(parents=True, exist_ok=True)
        return ctx

    def started(self, ctx: JobContext, running: set[str]) -> None:
        names = sorted(running, key=list(STAGES).index)
        self._set(
            ctx,
            status=st.RUNNING,
            stage="+".join(names),
            message=" / ".join(STAGES[n].says for n in names),
            stage_started_at=self.store.clock(),
        )

    def run_stage(self, ctx: JobContext, name: str, lane: str, model: str) -> None:
        """One stage of one job, with the GPU lease of its lane."""
        self._check_cancel(ctx)

        def waiting() -> None:
            self._check_cancel(ctx)
            self._set(ctx, status=st.WAITING_GPU, message=f"Waiting for a free GPU ({name})")

        self.leases.hold(lane, model, timeout=STAGES[name].timeout, waiting=waiting)
        if self.store.require(ctx.job_id)["status"] == st.WAITING_GPU:
            self._set(ctx, status=st.RUNNING, message=STAGES[name].says)
        self._stage(ctx, name)

    def finish(self, ctx: JobContext, error: BaseException | None) -> None:
        try:
            if error is None:
                self._check_cancel(ctx)
                row = {**self.store.require(ctx.job_id), "request": ctx.request.model_dump()}  # with every default
                write_json(ctx.dir / "result.json", build_result(ctx.dir, row))
                self._set(
                    ctx, status=st.SUCCEEDED, stage=None, message="Done", error=None, finished_at=self.store.clock()
                )
            elif isinstance(error, StageError):
                self._stop(ctx, error)
            else:
                raise error
        except Cancelled:
            self._set(ctx, status=st.CANCELLED, stage=None, message="Cancelled", finished_at=self.store.clock())
            self._clean_up(ctx)
        except Exception as e:  # noqa: BLE001
            err = StageError("internal", INTERNAL, f"{type(e).__name__}: {e}")
            err.stage = None
            self._stop(ctx, err)
        row = self.store.require(ctx.job_id)
        log("job", job_id=ctx.job_id, status=row["status"], error=row["error"])

    # ---------- one stage ----------
    def _stage(self, ctx: JobContext, name: str) -> None:
        spec, policy = STAGES[name], self.policy
        start = time.monotonic()
        attempt, busy_since = 1, None
        while True:
            self._check_cancel(ctx)
            try:
                out = self._call(ctx, name, spec.timeout)
                break
            except StageError as e:
                log(
                    "stage_error",
                    job_id=ctx.job_id,
                    stage=name,
                    attempt=attempt,
                    **{"class": e.error_class},
                    code=e.code,
                )
                if e.error_class == BUSY:
                    # Somebody else's request is running there; that is a wait, not a failed attempt.
                    busy_since = busy_since or time.monotonic()
                    if time.monotonic() - busy_since > spec.timeout:
                        raise self._tag(StageError(e.code, RETRYABLE_GPU, str(e)), name) from e
                    delay = policy.busy_poll_sec
                elif e.error_class in RETRYABLE and attempt < policy.attempts:
                    delay = policy.backoff_sec * 2 ** (attempt - 1)
                    attempt += 1
                else:
                    raise self._tag(e, name) from e
                if spec.gpu:
                    self._set(ctx, status=st.WAITING_GPU, message=f"Waiting for a free GPU ({name})")
                self._wait(ctx, delay)
                if spec.gpu:
                    self._set(ctx, status=st.RUNNING, message=spec.says)
        # start/end (wall clock) make the timeline of a batch of videos.
        timing = {"seconds": round(time.monotonic() - start, 2), "attempts": attempt}
        timing |= {"start": round(self.store.clock() - timing["seconds"], 2), "end": round(self.store.clock(), 2)}
        timing["lane"] = self.stages.lane(name)[0]
        timing |= {k: out[k] for k in ("device", "model", "backend", "engine") if out.get(k)}
        self.store.finish_stage(ctx.job_id, name, timing, [str(w) for w in out.get("warnings") or []])
        self._write_job(ctx)
        log("stage", job_id=ctx.job_id, stage=name, **timing)

    @staticmethod
    def _tag(e: StageError, name: str) -> StageError:
        e.stage = name
        return e

    def _call(self, ctx: JobContext, name: str, timeout: float) -> dict:
        """Run the stage on a thread so that cancel and the timeout work whatever the stage is doing."""
        box: dict = {}

        def work() -> None:
            try:
                box["out"] = self.stages.run(name, ctx) or {}
            except BaseException as e:  # noqa: BLE001  handed to the caller below
                box["err"] = e

        t = threading.Thread(target=work, name=f"{ctx.job_id}-{name}", daemon=True)
        t.start()
        deadline = time.monotonic() + timeout
        while True:
            t.join(self.cancel_poll_sec)
            if not t.is_alive():
                break
            if self._cancelled(ctx):
                ctx.pending.append(t)
                raise Cancelled
            if time.monotonic() > deadline:
                # The call may still be writing its folder, so a second attempt could collide with it: fail.
                ctx.pending.append(t)
                raise StageError("stage_timeout", INTERNAL, f"{name} did not finish within {timeout:g} s")
        err = box.get("err")
        if err is None:
            return box["out"]
        if isinstance(err, StageError | Cancelled):
            raise err
        raise StageError("stage_failed", INTERNAL, f"{name}: {type(err).__name__}: {err}") from err

    # ---------- endings ----------
    def _stop(self, ctx: JobContext, e: StageError) -> None:
        row = self.store.require(ctx.job_id)
        common = {"stage": e.stage, "error": e.to_dict()}
        now = self.store.clock()
        if e.error_class == RETRYABLE_GPU and row["deferrals"] < self.policy.max_deferrals:
            self._set(
                ctx,
                status=st.DEFERRED,
                next_run_at=now + self.policy.defer_sec,
                deferrals=row["deferrals"] + 1,
                message=f"No GPU could run {e.stage}; trying again later",
                **common,
            )
        else:
            self._set(ctx, status=st.FAILED, message=f"{e.stage} failed: {e}"[:500], finished_at=now, **common)

    def _clean_up(self, ctx: JobContext) -> None:
        """Remove a cancelled job's files, after any call that is still writing them has returned."""

        def work() -> None:
            for t in ctx.pending:
                t.join()
            remove_outputs(ctx.dir)

        if ctx.pending:
            threading.Thread(target=work, name=f"{ctx.job_id}-cleanup", daemon=True).start()
        else:
            work()

    # ---------- helpers ----------
    def _cancelled(self, ctx: JobContext) -> bool:
        return bool(self.store.require(ctx.job_id)["cancel_requested"])

    def _check_cancel(self, ctx: JobContext) -> None:
        if self._cancelled(ctx):
            raise Cancelled

    def _wait(self, ctx: JobContext, seconds: float) -> None:
        if self._sleep:
            self._sleep(seconds)
            return
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self._check_cancel(ctx)
            time.sleep(min(left, self.cancel_poll_sec))

    def _set(self, ctx: JobContext, **fields) -> None:
        self.store.update(ctx.job_id, **fields)
        self._write_job(ctx)

    def _write_job(self, ctx: JobContext) -> None:
        with self.store._lock:  # two stages may finish together; keep the file in step with the row
            row = self.store.require(ctx.job_id)
            keep = ("job_id", "status", "stage", "message", "request", "done", "timings", "warnings", "error",
                    "created_at", "updated_at", "finished_at")  # fmt: skip
            write_json(ctx.dir / "job.json", {k: row[k] for k in keep})


def remove_outputs(job_dir: Path) -> None:
    """Everything but job.json, so the record of a cancelled job stays."""
    if not job_dir.is_dir():
        return
    for p in job_dir.iterdir():
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.name != "job.json":
            p.unlink(missing_ok=True)


def progress_of(job: dict, averages: dict[str, float], now: float) -> tuple[float, float | None]:
    """(progress 0..1, eta in seconds or None), weighting each stage by how long it usually takes."""
    if job["status"] == st.SUCCEEDED:
        return 1.0, 0.0
    cost = [
        (s, averages.get(s, STAGES[s].typical))
        for group in plan_for(JobRequest.model_validate(job["request"]))
        for s in group
    ]
    total = sum(c for _, c in cost) or 1.0
    spent = sum(c for s, c in cost if s in job["done"])
    if job["status"] == st.RUNNING and job["stage"] and job["stage_started_at"]:
        current = sum(c for s, c in cost if s in job["stage"].split("+") and s not in job["done"])
        spent += min(now - job["stage_started_at"], current * 0.95)  # never claim an unfinished stage is done
    eta = None if job["status"] in (*st.FINAL, *st.PARKED) else round(max(total - spent, 1.0), 0)
    return round(min(spent / total, 0.99), 3), eta
