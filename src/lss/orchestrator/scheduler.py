"""Stage scheduler: several jobs in flight, one stage at a time per GPU, batched by model (docs/pipeline).

Every stage belongs to a lane (a GPU, or "net" / "render") and needs a model. A free lane takes the next ready
stage of any job: first one that needs the model it already has, and it waits a little for one that is about to
become ready, so that a queue of videos runs "all ASR, then all scripts, ..." instead of reloading models.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lss.orchestrator import store as st
from lss.orchestrator.errors import INTERNAL, Cancelled, StageError

if TYPE_CHECKING:
    from lss.orchestrator.runner import JobContext, JobRunner

# What a stage reads. Stages that the request switches off are left out of these lists.
NEEDS: dict[str, tuple[str, ...]] = {
    "fetch": (),
    "asr": ("fetch",),
    "highlight": ("asr",),
    "reframe": ("highlight",),
    "scene": ("reframe",),
    "subs": ("highlight",),
    "script": ("reframe", "scene", "subs"),
    "tts": ("script",),
    "fit": ("tts",),
    "render": ("reframe", "fit"),
}
ORDER = tuple(NEEDS)
MAX_HOLD_SEC = 60.0  # longest a lane stays idle for a stage that would not need a model swap
TICK_SEC = 0.05


@dataclass
class _Job:
    ctx: JobContext
    stages: tuple[str, ...]  # what this job's plan contains
    number: int  # queue position: older jobs first
    running: set[str] = field(default_factory=set)
    error: BaseException | None = None


@dataclass
class _Lane:
    model: str | None = None
    busy: bool = False
    holding_since: float | None = None


class Scheduler:
    def __init__(self, runner: JobRunner, *, max_hold_sec: float = MAX_HOLD_SEC, max_in_flight: int = 20):
        self.runner, self.store = runner, runner.store
        self.max_hold_sec, self.max_in_flight = max_hold_sec, max_in_flight
        self.jobs: dict[str, _Job] = {}
        self.lanes: dict[str, _Lane] = {}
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
                if not self.lanes[name].busy:
                    self._release(name)

    def _add(self, row: dict) -> None:
        from lss.orchestrator.runner import plan_for

        try:
            ctx = self.runner.context(row)
        except Exception as e:  # noqa: BLE001  an unreadable request must not stop the queue
            self.store.update(row["job_id"], status=st.FAILED, message=f"bad request: {e}"[:500])
            return
        self._count += 1
        stages = tuple(s for group in plan_for(ctx.request) for s in group)
        self.jobs[ctx.job_id] = _Job(ctx, stages, self._count)

    # ---------- what can run ----------
    def _done(self, job: _Job) -> set[str]:
        return set(self.store.require(job.ctx.job_id)["done"])

    def _pending(self) -> list[tuple[_Job, str, set[str]]]:
        """(job, stage, unmet needs) for every stage that has not started."""
        out = []
        for job in self.jobs.values():
            if job.error or self.store.require(job.ctx.job_id)["cancel_requested"]:
                continue
            done = self._done(job)
            for stage in job.stages:
                if stage in done or stage in job.running:
                    continue
                out.append((job, stage, {n for n in NEEDS[stage] if n in job.stages and n not in done}))
        return out

    def _dispatch(self) -> None:
        pending = self._pending()
        at = {(j.ctx.job_id, s): self.runner.stages.lane(s) for j, s, _ in pending}
        ready: dict[str, list[tuple[int, int, str, _Job, str]]] = {}
        for job, stage, unmet in pending:
            lane, model = at[job.ctx.job_id, stage]
            self.lanes.setdefault(lane, _Lane())
            if not unmet:
                ready.setdefault(lane, []).append((ORDER.index(stage), job.number, model, job, stage))
        queues = {n: sorted(ready.get(n, []), key=lambda x: x[:2]) for n, lane in self.lanes.items() if not lane.busy}
        # Lanes that can go on with their model start first: whether anything is running decides who may wait.
        for name, queue in sorted(queues.items(), key=lambda q: not any(x[2] == self.lanes[q[0]].model for x in q[1])):
            lane = self.lanes[name]
            same = [x for x in queue if x[2] == lane.model]
            if not same and self._worth_waiting(name, lane, pending, at):
                continue
            if not queue:
                self._release(name)
                continue
            _, _, model, job, stage = (same or queue)[0]
            self._start(name, lane, model, job, stage)

    def _worth_waiting(self, name: str, lane: _Lane, pending: list, at: dict) -> bool:
        """Is a stage for the loaded model on its way through other lanes? Then do not swap models yet."""
        if not any(other.busy for other in self.lanes.values()):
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
        lane.model, lane.busy, lane.holding_since = model, True, None
        job.running.add(stage)
        self.runner.started(job.ctx, job.running)
        threading.Thread(target=self._work, args=(name, lane, model, job, stage), daemon=True).start()

    def _work(self, name: str, lane: _Lane, model: str, job: _Job, stage: str) -> None:
        error: BaseException | None = None
        try:
            self.runner.run_stage(job.ctx, stage, name, model)
        except (Cancelled, StageError) as e:
            error = e
        except Exception as e:  # noqa: BLE001  a bug in one job must not stop the queue
            error = StageError("internal", INTERNAL, f"{type(e).__name__}: {e}")
        if isinstance(error, StageError):
            error.stage = error.stage or stage
        with self._changed:
            job.running.discard(stage)
            if error and (job.error is None or isinstance(error, Cancelled)):
                job.error = error
            lane.busy = False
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
