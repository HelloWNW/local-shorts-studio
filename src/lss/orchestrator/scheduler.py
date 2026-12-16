"""Stage scheduler: several jobs in flight, their stages side by side on different GPUs (docs/pipeline).

Every stage belongs to a lane and needs a model. On a GPU with room for all its models, each model has a lane of its
own ("gpu3/asr", "gpu3/tts"): nothing is ever swapped, and a lane simply serves the oldest job first, so that videos
are finished one by one. On a GPU whose models do not fit together the GPU is one lane. It takes the stages that need
the model it already has, and waits a little for one that is about to become ready, so that a queue of videos runs
"all ASR, then all scripts, ..." instead of reloading models. "net", "local" and "render" are lanes without a model.

Jobs on the same source share the stages that do not depend on the language (share.py).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lss.orchestrator import store as st
from lss.orchestrator.errors import INTERNAL, Cancelled, OutOfClass, StageError
from lss.orchestrator.share import Shared, share_key

if TYPE_CHECKING:
    from lss.orchestrator.runner import JobContext, JobRunner

# What a stage reads. Stages that the request switches off are left out of these lists.
NEEDS: dict[str, tuple[str, ...]] = {
    "fetch": (),
    "asr": ("fetch",),
    "classify": ("asr",),
    "highlight": ("classify",),
    "reframe": ("highlight",),
    "scene": ("reframe",),
    "ocr": ("reframe",),  # text in the picture, on the CPU
    "subs": ("highlight", "scene", "ocr"),  # the situation the vision model saw (#50); the burned-in text to translate
    "locate": ("scene",),  # only for placing the subtitles: the script does not wait for it
    "script": ("reframe", "scene", "subs"),
    "tts": ("script",),
    "fit": ("tts",),
    "render": ("reframe", "fit", "locate"),
    "qa": ("render",),
}
ORDER = tuple(NEEDS)


def downstream(stage: str) -> list[str]:
    """Every stage that reads what `stage` wrote, directly or not."""
    found = {stage}
    for name in ORDER:  # listed after what they need
        if found & set(NEEDS[name]):
            found.add(name)
    return [s for s in ORDER if s in found and s != stage]


MAX_HOLD_SEC = 60.0  # longest a lane stays idle for a stage that would not need a model swap
TICK_SEC = 0.05


@dataclass
class _Job:
    ctx: JobContext
    stages: tuple[str, ...]  # what this job's plan contains
    number: int  # queue position: older jobs first
    running: set[str] = field(default_factory=set)
    error: BaseException | None = None
    queued_at: dict[str, float] = field(default_factory=dict)  # stages that became ready
    lanes: dict[str, tuple[str, str]] = field(default_factory=dict)  # their lanes; before that, a lane is a guess
    keys: dict[str, tuple | None] = field(default_factory=dict)  # their share keys


@dataclass
class _Lane:
    capacity: int = 1
    model: str | None = None
    running: int = 0
    holding_since: float | None = None

    @property
    def free(self) -> bool:
        return self.running < self.capacity


class Scheduler:
    def __init__(self, runner: JobRunner, *, max_hold_sec: float = MAX_HOLD_SEC, max_in_flight: int = 20):
        self.runner, self.store = runner, runner.store
        self.max_hold_sec, self.max_in_flight = max_hold_sec, max_in_flight
        self.jobs: dict[str, _Job] = {}
        self.lanes: dict[str, _Lane] = {}
        self.separate: frozenset[str] = frozenset()  # GPUs on which every model has its own lane
        self.shared = Shared()
        self._changed = threading.Condition()
        self._count = 0

    # ---------- loop ----------
    def drain(
        self,
        claim: Callable[[], dict | None] = lambda: None,
        *,
        first: dict | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Run until no job is in flight. `claim` is asked for new jobs all the way, so later ones join the batch."""
        self.separate = self.runner.separate_gpus()
        if first:
            self._add(first)
        try:
            while not (stop and stop.is_set()):
                while len(self.jobs) < self.max_in_flight and (row := claim()):
                    self._add(row)
                with self._changed:
                    self._settle()
                    if not self.jobs:
                        return
                    self._dispatch()
                    self._changed.wait(TICK_SEC)
        finally:
            for name in list(self.lanes):
                if not self.lanes[name].running:
                    self._release(name)

    def _add(self, row: dict) -> None:
        from lss.orchestrator.runner import plan_for

        try:
            ctx = self.runner.context(row)
        except Exception as e:  # noqa: BLE001  an unreadable request must not stop the queue
            self.store.update(row["job_id"], status=st.FAILED, message=f"bad request: {e}"[:500])
            return
        self.store.update(ctx.job_id, live={})
        self._count += 1
        stages = tuple(s for group in plan_for(ctx.request) for s in group)
        self.jobs[ctx.job_id] = _Job(ctx, stages, self._count, error=self.runner.blocked(ctx))

    # ---------- what can run ----------
    def _done(self, job: _Job) -> set[str]:
        return set(self.store.require(job.ctx.job_id)["done"])

    def _pending(self) -> list[tuple[_Job, str, set[str]]]:
        """(job, stage, unmet needs) for every stage that has not started."""
        out = []
        for job in self.jobs.values():
            if job.error or self.store.require(job.ctx.job_id)["cancel_requested"]:
                continue
            if "qa" in job.running:  # it may be sending stages back: they start once `_stopped` has forgotten them
                continue
            done = self._done(job)
            for stage in job.stages:
                if stage in done or stage in job.running:
                    continue
                out.append((job, stage, {n for n in NEEDS[stage] if n in job.stages and n not in done}))
        return out

    def _ready(self, job: _Job, stage: str) -> None:
        """First time all inputs of the stage exist: now its lane and share key are known."""
        if stage not in job.queued_at:
            job.lanes[stage] = self._lane_of(stage, job.ctx)
            job.keys[stage] = share_key(stage, job.ctx.dir, job.ctx.request)
            job.queued_at[stage] = self.runner.queued(job.ctx, stage)

    def _lane_of(self, stage: str, ctx: JobContext | None = None) -> tuple[str, str]:
        gpu, model = self.runner.stages.lane(stage, ctx)
        return (f"{gpu}/{model}" if gpu in self.separate else gpu), model

    def _dispatch(self) -> None:
        pending = self._pending()
        guess = {s: self._lane_of(s) for s in {s for _, s, _ in pending}}
        at: dict[tuple[str, str], tuple[str, str]] = {}
        ready: dict[str, list[tuple[_Job, str, str]]] = {}
        for job, stage, unmet in pending:
            if not unmet:
                self._ready(job, stage)
            name, model = at[job.ctx.job_id, stage] = job.lanes.get(stage, guess[stage])
            if name not in self.lanes:
                self.lanes[name] = _Lane(self.runner.capacity(name))
            if not unmet and not self._reuse(job, stage):
                ready.setdefault(name, []).append((job, stage, model))
        queues = {n: ready.get(n, []) for n, lane in self.lanes.items() if lane.free}
        # Lanes that can go on with their model start first: whether anything is running decides who may wait.
        for name, queue in sorted(queues.items(), key=lambda q: not any(x[2] == self.lanes[q[0]].model for x in q[1])):
            lane = self.lanes[name]
            same = [x for x in queue if x[2] == lane.model]
            if not same and lane.running:
                continue
            if not same and "/" not in name and self._worth_waiting(name, lane, pending, at):
                continue
            if not queue:
                self._release(name)
                continue
            if not same:  # the model that is needed earliest in the pipeline
                model = min(queue, key=lambda x: (ORDER.index(x[1]), x[0].number))[2]
                same = [x for x in queue if x[2] == model]
            for job, stage, model in sorted(same, key=self._turn):
                key = job.keys[stage]
                if not lane.free:
                    break
                if key and self.shared.in_progress(key):
                    continue  # started a moment ago in this loop
                self._start(name, lane, model, job, stage)

    def _turn(self, item: tuple[_Job, str, str]) -> tuple:
        """Oldest job first. Locating text has time until the voice is ready; until then it lets other work go first."""
        job, stage, _ = item
        return stage == "locate" and "fit" not in self._done(job), job.number, ORDER.index(stage)

    def _reuse(self, job: _Job, stage: str) -> bool:
        """True if the stage needs no turn on its lane: another job on the same source did it, or is doing it."""
        key = job.keys[stage]
        if not key:
            return False
        if self.shared.in_progress(key):
            return True
        donor = self.shared.donor(key)
        if donor is None or donor == job.ctx.job_id:
            return False
        job.running.add(stage)
        self.runner.started(job.ctx, job.running)
        threading.Thread(target=self._copy, args=(job, stage, key, donor), daemon=True).start()
        return True

    def _worth_waiting(self, name: str, lane: _Lane, pending: list, at: dict) -> bool:
        """Is a stage for the loaded model on its way through other lanes? Then do not swap models yet."""
        if not any(other.running for other in self.lanes.values()):
            return False  # nothing moves: waiting cannot bring anything
        unmet_of = {(job.ctx.job_id, stage): unmet for job, stage, unmet in pending}

        def coming(job: _Job, stage: str) -> bool:
            return all(
                need in job.running or (at.get((job.ctx.job_id, need), (name,))[0] != name and coming(job, need))
                for need in unmet_of[job.ctx.job_id, stage]
            )

        expected = any(
            at[job.ctx.job_id, stage] == (name, lane.model) and unmet and coming(job, stage)
            for job, stage, unmet in pending
        )
        if not expected:
            return False
        lane.holding_since = lane.holding_since or time.monotonic()
        return time.monotonic() - lane.holding_since < self.max_hold_sec

    def _release(self, name: str) -> None:
        lane = self.lanes[name]
        if lane.model is not None:
            lane.model, lane.holding_since = None, None
            self.runner.leases.release(name)

    # ---------- running ----------
    def _start(self, name: str, lane: _Lane, model: str, job: _Job, stage: str) -> None:
        if lane.model != model:
            self._release(name)
        lane.model, lane.holding_since = model, None
        lane.running += 1
        if job.keys[stage]:
            self.shared.begin(job.keys[stage], job.ctx.job_id)
        job.running.add(stage)
        self.runner.started(job.ctx, job.running)
        threading.Thread(target=self._work, args=(name, lane, model, job, stage), daemon=True).start()

    def _work(self, name: str, lane: _Lane, model: str, job: _Job, stage: str) -> None:
        error = self._guard(
            stage, lambda: self.runner.run_stage(job.ctx, stage, name, model, queued_at=job.queued_at[stage])
        )
        with self._changed:
            lane.running -= 1
            if job.keys[stage]:
                self.shared.end(job.keys[stage], job.ctx.job_id, ok=error is None)
            self._stopped(job, stage, error)

    def _copy(self, job: _Job, stage: str, key: tuple, donor: str) -> None:
        copied = []
        error = self._guard(
            stage, lambda: copied.append(self.runner.copy_shared(job.ctx, stage, donor, job.queued_at[stage]))
        )
        with self._changed:
            if copied != [True] and self.shared.donor(key) == donor:
                self.shared.forget(key)  # the next round runs the stage
            self._stopped(job, stage, error)

    @staticmethod
    def _guard(stage: str, work: Callable[[], None]) -> BaseException | None:
        try:
            work()
            return None
        except (Cancelled, OutOfClass, StageError) as e:
            error = e
        except Exception as e:  # noqa: BLE001  a bug in one job must not stop the queue
            error = StageError("internal", INTERNAL, f"{type(e).__name__}: {e}")
        if isinstance(error, StageError):
            error.stage = error.stage or stage
        return error

    def _stopped(self, job: _Job, stage: str, error: BaseException | None) -> None:
        job.running.discard(stage)
        if stage == "qa" and not error:  # it may have sent stages back: they queue again
            done = self._done(job)
            for again in [s for s in job.queued_at if s not in done]:
                del job.queued_at[again], job.lanes[again], job.keys[again]
        if error and (job.error is None or isinstance(error, Cancelled)):
            job.error = error
        if job.running and not job.error:
            self.runner.started(job.ctx, job.running)
        self._changed.notify_all()

    def _settle(self) -> None:
        """Deliver or close every job that has nothing left to do."""
        for job_id, job in list(self.jobs.items()):
            if job.running:
                continue
            if self.store.require(job_id)["cancel_requested"]:
                job.error = Cancelled()
            if job.error is None and set(job.stages) - self._done(job):
                continue
            self.runner.finish(job.ctx, job.error)
            del self.jobs[job_id]
