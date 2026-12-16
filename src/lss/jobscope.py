"""Stopping a job's work, and the time limits around it (stdlib only).

A service runs each request inside a `Scope`. Child processes started through `run` (or registered with
`tracking`) get their own process group, so that cancelling the scope kills them with everything they started:
SIGTERM, then SIGKILL after `GRACE_SEC`. A scope is cancelled by `Jobs.cancel` (the service's cancel route) or
because the caller hung up, and its deadline caps every child's own timeout.

The limits nest, all derived from the orchestrator's stage limit: work in the service (ffmpeg, workers)
< HTTP call < stage.
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar

# Stage limits of the stages whose services run child processes (the orchestrator's STAGES uses these).
STAGE_SEC = {"asr": 1800.0, "reframe": 1800.0, "render": 1800.0}
MARGIN_SEC = 30.0  # time for the inner layer to report its own failure before the outer one gives up
GRACE_SEC = 3.0  # between SIGTERM and SIGKILL


def call_sec(stage_sec: float) -> float:
    """How long the orchestrator waits for a service's answer."""
    return stage_sec - min(MARGIN_SEC, stage_sec / 10)


def work_sec(stage: str) -> float:
    """How long a service may work on one request, child processes included."""
    return call_sec(STAGE_SEC[stage]) - MARGIN_SEC


class Cancelled(BaseException):
    """The job's work was stopped. Not an Exception: no fallback (next device, CPU encode) may swallow it."""


class Scope:
    """One request's child processes, cancel flag and deadline."""

    def __init__(self, deadline_sec: float | None = None, *, grace: float = GRACE_SEC):
        self.deadline_sec, self.grace = deadline_sec, grace
        self._deadline = None if deadline_sec is None else time.monotonic() + deadline_sec
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen] = set()
        self._cancelled = threading.Event()
        self.done = threading.Event()  # set when the request's work is over

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise Cancelled

    def clamp(self, timeout: float) -> float:
        """`timeout`, or what is left until the deadline if that is less."""
        return timeout if self._deadline is None else min(timeout, max(0.0, self._deadline - time.monotonic()))

    def cancel(self) -> None:
        with self._lock:
            if self.cancelled:
                return
            self._cancelled.set()
            procs = list(self._procs)
        for p in procs:
            self._stop(p)

    def _stop(self, proc: subprocess.Popen) -> None:
        _signal(proc, signal.SIGTERM)
        timer = threading.Timer(self.grace, _signal, (proc, signal.SIGKILL))
        timer.daemon = True
        timer.start()

    @contextlib.contextmanager
    def tracking(self, proc: subprocess.Popen) -> Iterator[None]:
        """Kill `proc` (started with start_new_session=True) if the scope is cancelled inside the block."""
        with self._lock:
            self._procs.add(proc)
            late = self.cancelled
        if late:
            self._stop(proc)
        try:
            yield
        finally:
            with self._lock:
                self._procs.discard(proc)


_NONE = Scope()  # outside a service: nothing cancels it and it has no deadline
_current: ContextVar[Scope] = ContextVar("lss_scope", default=_NONE)


def current() -> Scope:
    return _current.get()


def _signal(proc: subprocess.Popen, sig: signal.Signals) -> None:
    """To the whole group. `proc` leads it, so its pid names it also after `proc` itself has exited."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, sig)


def kill(proc: subprocess.Popen) -> None:
    _signal(proc, signal.SIGKILL)


def run(cmd: list[str], *, timeout: float, **popen) -> subprocess.CompletedProcess:
    """`subprocess.run(cmd, capture_output=True, timeout=...)` that the current scope can stop."""
    scope = current()
    scope.check()
    limit = scope.clamp(timeout)
    if limit <= 0:
        raise subprocess.TimeoutExpired(cmd, scope.deadline_sec or timeout)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, **popen) as p:
        try:
            with scope.tracking(p):
                out, err = p.communicate(timeout=limit)
        except BaseException:
            kill(p)  # also on Ctrl-C: the child is in its own group and did not get it
            scope.check()
            raise
        if scope.cancelled:
            kill(p)  # whatever of the group ignored SIGTERM
            raise Cancelled
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


class Jobs:
    """The requests a service is working on, by job id."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scopes: dict[str, Scope] = {}

    @contextlib.contextmanager
    def run(
        self, job_id: str, stage: str, caller: socket.socket | None = None, *, on_exit: Callable[[], None] | None = None
    ) -> Iterator[Scope]:
        """Work on one request: cancellable by id, stopped when `caller` hangs up, limited to `work_sec(stage)`.

        `on_exit` frees the service's slot: it runs before `cancel` returns, so the next request is accepted.
        """
        scope = Scope(work_sec(stage))
        with self._lock:
            self._scopes[job_id] = scope
        token = _current.set(scope)
        try:
            with _watching(caller, scope):
                yield scope
        finally:
            _current.reset(token)
            with self._lock:
                if self._scopes.get(job_id) is scope:
                    del self._scopes[job_id]
            if on_exit:
                on_exit()
            scope.done.set()

    def cancel(self, job_id: str, *, wait: float = 10.0) -> bool:
        """Stop the job's work and wait until the service is free again. False: it was not working on it."""
        with self._lock:
            scope = self._scopes.get(job_id)
        if scope is None:
            return False
        scope.cancel()
        scope.done.wait(wait)
        return True


@contextlib.contextmanager
def _watching(caller: socket.socket | None, scope: Scope) -> Iterator[None]:
    """Cancel the scope if the client closes its connection while the request is being worked on."""
    if caller is None:
        yield
        return
    stop = threading.Event()

    def watch() -> None:
        while not stop.is_set():
            try:
                if not select.select([caller], [], [], 0.5)[0]:
                    continue
                gone = not caller.recv(1, socket.MSG_PEEK)
            except (OSError, ValueError):
                gone = True
            if gone and not stop.is_set():
                scope.cancel()
            return  # more data instead: not a hang-up, and nothing more to learn

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
