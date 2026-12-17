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

from lss import jobscope
from lss.orchestrator import store as st
from lss.orchestrator.errors import (
    BUSY,
    INTERNAL,
    RETRYABLE,
    RETRYABLE_GPU,
    Cancelled,
    OutOfClass,
    StageError,
)
from lss.orchestrator.leases import NoLeases
from lss.orchestrator.request import JobRequest
from lss.orchestrator.result import build_result, fingerprint, read_json
from lss.orchestrator.scheduler import Scheduler, downstream
from lss.orchestrator.share import copy_stage
from lss.orchestrator.store import JobStore


@dataclass(frozen=True)
class StageSpec:
    timeout: float  # seconds for one attempt
    typical: float  # seconds, for progress and ETA until real timings exist
    says: str  # status message while it runs
    gpu: bool = False


STAGES: dict[str, StageSpec] = {
    "fetch": StageSpec(900, 20, "Downloading the video"),
    "asr": StageSpec(jobscope.STAGE_SEC["asr"], 20, "Transcribing the speech", gpu=True),
    "classify": StageSpec(900, 10, "Finding the class of the video", gpu=True),
    "highlight": StageSpec(1200, 30, "Choosing the best part", gpu=True),
    "reframe": StageSpec(jobscope.STAGE_SEC["reframe"], 40, "Cutting and reframing to 9:16", gpu=True),
    "scene": StageSpec(900, 30, "Describing the scene", gpu=True),
    "ocr": StageSpec(900, 15, "Reading the text in the picture"),
    "locate": StageSpec(900, 15, "Locating the subject", gpu=True),
    "subs": StageSpec(1200, 20, "Writing the subtitles", gpu=True),
    "script": StageSpec(1800, 90, "Writing the narration", gpu=True),
    "tts": StageSpec(1200, 30, "Recording the narration", gpu=True),
    "fit": StageSpec(1200, 10, "Fitting the narration to the clip", gpu=True),
    "render": StageSpec(jobscope.STAGE_SEC["render"], 40, "Rendering the video"),
    "qa": StageSpec(600, 10, "Checking the finished video"),
}
# The plan and the order stages are listed in; what really runs side by side follows scheduler.NEEDS and the lanes.
# The chain ends at out/final.mp4. Delivery (YouTube upload) is added here later as one more stage after render.
PLAN: tuple[tuple[str, ...], ...] = (
    ("fetch",), ("asr",), ("classify",), ("highlight",), ("reframe",), ("scene", "ocr"), ("subs", "locate"),
    ("script",), ("tts",), ("fit",), ("render",), ("qa",),
)  # fmt: skip


def plan_for(req: JobRequest) -> list[tuple[str, ...]]:
    # Captions and voice are switched off inside their stages: render needs cues.json, and the script also carries the
    # title and the on-screen comments.
    skip = set() if req.narration.scene_description else {"scene", "locate"}
    if not req.captions.enabled:
        skip.add("ocr")  # without captions there is no text to translate or to keep clear of
    if not req.qa_enabled:
        skip.add("qa")
    groups = (tuple(s for s in g if s not in skip) for g in PLAN)
    return [g for g in groups if g]


@dataclass
class JobContext:
    job_id: str
    dir: Path
    request: JobRequest
    pending: list[threading.Thread] = field(default_factory=list)  # calls given up on, maybe still writing
    stop: threading.Event = field(default_factory=threading.Event)  # given up on: a stage still running starts no more


class Stages(Protocol):
    render_slots: int  # renders at once
    separate: frozenset[str]  # set by the runner: GPUs where no model has to make room for another

    def run(self, name: str, ctx: JobContext) -> dict: ...
    # (GPU or queue it runs on, model it needs there). With a ctx whose inputs exist: for that job.
    def lane(self, name: str, ctx: JobContext | None = None) -> tuple[str, str]: ...
    # Stop the work of a stage whose call was given up on (cancel, time limit). May be called more than once.
    def abort(self, name: str, ctx: JobContext) -> None: ...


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
        self.abort_again_sec = 5.0
        self._sleep = sleep
        self.leases = leases or NoLeases()

    # ---------- lanes ----------
    def separate_gpus(self) -> frozenset[str]:
        """GPUs that hold all the models placed on them at once, so that their stages need not take turns."""
        models: dict[str, set[str]] = {}
        for name, spec in STAGES.items():
            if spec.gpu:
                gpu, model = self.stages.lane(name)
                models.setdefault(gpu, set()).add(model)
        found = frozenset(gpu for gpu, used in models.items() if self.leases.fits(gpu, used))
        self.stages.separate = found
        return found

    def capacity(self, lane: str) -> int:
        """Stages that may run at once on a lane."""
        return self.stages.render_slots if lane == "render" else 1

    # ---------- one job ----------
    def run(self, job: dict) -> dict:
        """Run a claimed job to a final or parked state and return its row."""
        Scheduler(self).drain(first=job)
        return self.store.require(job["job_id"])

    def context(self, job: dict) -> JobContext:
        ctx = JobContext(job["job_id"], self.jobs_dir / job["job_id"], JobRequest.model_validate(job["request"]))
        ctx.dir.mkdir(parents=True, exist_ok=True)
        return ctx

    def blocked(self, ctx: JobContext) -> OutOfClass | None:
        """A job that was interrupted between "no class fits" and its end must not go on without a class."""
        if "classify" not in self.store.require(ctx.job_id)["done"]:
            return None
        found = read_json(ctx.dir / "classify" / "classify.json")
        return OutOfClass() if "class_id" in found and found["class_id"] is None else None

    def started(self, ctx: JobContext, running: set[str]) -> None:
        names = sorted(running, key=list(STAGES).index)
        self._set(
            ctx,
            status=st.RUNNING,
            stage="+".join(names),
            message=" / ".join(STAGES[n].says for n in names),
            stage_started_at=self.store.clock(),
        )

    def queued(self, ctx: JobContext, name: str) -> float:
        """The stage has everything it needs; from now on it waits for its turn. Returns the time."""
        now = round(self.store.clock(), 2)
        self.store.set_live(ctx.job_id, name, queued_at=now)
        self._write_job(ctx)
        return now

    def copy_shared(self, ctx: JobContext, name: str, donor: str, queued_at: float) -> bool:
        """Take the stage's output from another job on the same source. False: it is gone, run the stage."""
        self._check_cancel(ctx)
        start = self.store.clock()
        try:
            copy_stage(name, self.jobs_dir / donor, ctx.dir)
        except (OSError, ValueError) as e:
            log("share_failed", job_id=ctx.job_id, stage=name, donor=donor, error=f"{type(e).__name__}: {e}")
            return False
        seconds = round(self.store.clock() - start, 2)
        timing = {"seconds": seconds, "attempts": 1, "shared_from": donor, "lane": "local"}
        self._finish_stage(ctx, name, timing, queued_at=queued_at, waited=0.0, gpu_wait=0.0, warnings=[])
        return True

    def run_stage(self, ctx: JobContext, name: str, lane: str, model: str, *, queued_at: float | None = None) -> None:
        """One stage of one job, with the GPU lease of its lane."""
        self._check_cancel(ctx)
        asked = time.monotonic()

        def waiting() -> None:
            self._check_cancel(ctx)
            self._set(ctx, status=st.WAITING_GPU, message=f"Waiting for a free GPU ({name})")

        self.leases.hold(lane, model, timeout=STAGES[name].timeout, waiting=waiting)
        if self.store.require(ctx.job_id)["status"] == st.WAITING_GPU:
            self._set(ctx, status=st.RUNNING, message=STAGES[name].says)
        self._stage(ctx, name, lane.split("/")[0], queued_at=queued_at, lease_wait=time.monotonic() - asked)

    def finish(self, ctx: JobContext, error: BaseException | None) -> None:
        self.store.update(ctx.job_id, live={})
        try:
            if error is None:
                self._check_cancel(ctx)
                row = {**self.store.require(ctx.job_id), "request": ctx.request.model_dump()}  # with every default
                write_json(ctx.dir / "result.json", build_result(ctx.dir, row))
                video = fingerprint(ctx.dir / "out" / "final.mp4")
                now = self.store.clock()
                self._set(
                    ctx,
                    status=st.SUCCEEDED,
                    stage=None,
                    message="Done",
                    error=None,
                    finished_at=now,
                    review=st.PENDING,
                    review_reason=None,
                    reviewed_at=None,
                    delivered_at=None,
                    review_error=None,
                    **video,
                    history=[*row["history"], {"status": st.PENDING, "at": round(now, 2)}],
                )
            elif isinstance(error, OutOfClass):
                self._check_cancel(ctx)
                self._hold(ctx)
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
    def _stage(self, ctx: JobContext, name: str, lane: str, *, queued_at: float | None, lease_wait: float) -> None:
        spec, policy = STAGES[name], self.policy
        start = time.monotonic()
        attempt, busy_since, waited = 1, None, 0.0
        self.store.set_live(ctx.job_id, name, start=round(self.store.clock(), 2), lane=lane)
        self._write_job(ctx)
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
                pause = time.monotonic()
                self._wait(ctx, delay)
                waited += time.monotonic() - pause
                if spec.gpu:
                    self._set(ctx, status=st.RUNNING, message=spec.says)
        timing = {"seconds": round(time.monotonic() - start, 2), "attempts": attempt, "lane": lane}
        timing |= {k: out[k] for k in ("device", "model", "backend", "engine", "gpu") if out.get(k)}
        if name == "classify":
            self.store.update(ctx.job_id, class_id=out.get("class_id"))
        if back := out.get("rewind"):  # the quality check: a text stage and what follows it run again
            self._rewind(ctx, name, timing, back)
            return
        # render takes its own lease
        inside = (out.get("timings") or {}).get("gpu_wait_sec")
        inside = inside if isinstance(inside, int | float) else 0.0
        self._finish_stage(
            ctx,
            name,
            timing,
            queued_at=queued_at,
            waited=waited + inside,
            gpu_wait=lease_wait + inside,
            warnings=[str(w) for w in out.get("warnings") or []],
        )
        if name == "classify" and "class_id" in out and out["class_id"] is None:
            raise OutOfClass

    def _rewind(self, ctx: JobContext, name: str, timing: dict, back: str) -> None:
        with self.store._lock:  # nobody sees the job as done in between
            self.store.finish_stage(ctx.job_id, name, timing, [])
            self.store.rewind(ctx.job_id, [back, *downstream(back)])
        self._write_job(ctx)
        log("rewind", job_id=ctx.job_id, stage=name, back_to=back)

    def _finish_stage(
        self,
        ctx: JobContext,
        name: str,
        timing: dict,
        *,
        queued_at: float | None,
        waited: float,
        gpu_wait: float,
        warnings: list[str],
    ) -> None:
        """Record the stage. `start`/`end` (wall clock) make the timeline of a batch; between `queued_at` and `end` it
        was either waiting (its turn, a GPU lease, a busy service, a retry) or working."""
        end = self.store.clock()
        start = end - timing["seconds"]
        queued_at = min(start, queued_at if queued_at is not None else start)
        timing |= {
            "queued_at": round(queued_at, 2),
            "start": round(start, 2),
            "end": round(end, 2),
            "wait_sec": round(start - queued_at + waited, 2),
            "work_sec": round(max(0.0, timing["seconds"] - waited), 2),
            "gpu_wait_sec": round(gpu_wait, 2),
        }
        self.store.finish_stage(ctx.job_id, name, timing, warnings)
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
                self._give_up(ctx, name, t)
                raise Cancelled
            if time.monotonic() > deadline:
                # The call may still be writing its folder, so a second attempt could collide with it: fail.
                self._give_up(ctx, name, t)
                raise StageError("stage_timeout", INTERNAL, f"{name} did not finish within {timeout:g} s")
        err = box.get("err")
        if err is None:
            return box["out"]
        if isinstance(err, StageError | Cancelled):
            raise err
        raise StageError("stage_failed", INTERNAL, f"{name}: {type(err).__name__}: {err}") from err

    def _give_up(self, ctx: JobContext, name: str, call: threading.Thread) -> None:
        """Leave a running stage call behind and tell the services to stop what it started."""
        ctx.pending.append(call)
        abort = getattr(self.stages, "abort", None)
        if abort is None:
            return

        def work() -> None:
            while call.is_alive():  # again: the request may not have reached the service the first time
                try:
                    abort(name, ctx)
                except Exception as e:  # noqa: BLE001  the service also stops when the call hangs up
                    log("abort_failed", job_id=ctx.job_id, stage=name, error=f"{type(e).__name__}: {e}")
                call.join(self.abort_again_sec)

        threading.Thread(target=work, name=f"{ctx.job_id}-abort", daemon=True).start()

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

    def _hold(self, ctx: JobContext) -> None:
        found = read_json(ctx.dir / "classify" / "classify.json")
        expected = (found.get("expected_class") or {}).get("name")
        message = "No class fits this video" + (f"; it needs the class {expected!r}" if expected else "")
        message += f". {found['reason']}" if found.get("reason") else ""
        now = self.store.clock()
        self._set(ctx, status=st.OUT_OF_CLASS, stage=None, message=message[:500], error=None, finished_at=now)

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
            keep = ("job_id", "status", "stage", "message", "request", "done", "timings", "live", "warnings", "error",
                    "created_at", "updated_at", "finished_at", "class_id", "review", "review_reason",
                    "reviewed_at", "delivered_at")  # fmt: skip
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
