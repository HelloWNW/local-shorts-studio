"""Run ASR on the first device that works: one worker process per candidate, in placement order."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from lss import jobscope
from lss.asr.core import DEFAULT_MIN_SPEECH_RATIO
from lss.asr.devices import Candidate

WORKER_TIMEOUT_SEC = 6 * 3600


class WorkerError(RuntimeError):
    """One device failed (load error, OOM, crash); the runner moves to the next candidate."""


class AsrError(RuntimeError):
    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


@dataclass
class AsrResult:
    input: str
    model: str
    device: str  # config GPU name or "cpu"
    device_uuid: str | None
    compute_type: str | None  # None when speechless (no model was loaded)
    duration_sec: float
    speech_ratio: float
    speechless: bool
    language: str | None
    language_confidence: float | None
    language_forced: bool
    segments: list[dict]
    warnings: list[str]
    timings: dict[str, float]
    attempts: list[dict] = field(default_factory=list)
    # Fields added for the asr service (docs/decisions/subtitle-approach.md, "Output formats").
    language_windows: list[dict] = field(default_factory=list)
    language_runs: list[dict] = field(default_factory=list)
    source: str = "asr"  # asr | platform_manual | platform_auto
    platform_track: str | None = None
    words: list[dict] | None = field(default_factory=list)  # None for platform tracks (cue timing only)
    sentences: list[dict] = field(default_factory=list)
    cues: list[dict] = field(default_factory=list)
    voices: list[dict] = field(default_factory=list)  # [{id, seconds}] (lss.asr.voices)
    diarizer: str | None = None  # which speaker backend found them

    def to_dict(self) -> dict:
        return asdict(self)


Spawn = Callable[[Candidate, dict, dict], dict]


def spawn_worker(cand: Candidate, request: dict, env: dict) -> dict:
    """Run `python -m lss.asr.worker` in a child process pinned to the candidate device."""
    with tempfile.TemporaryDirectory(prefix="lss-asr-") as tmp:
        req_path, res_path = Path(tmp) / "request.json", Path(tmp) / "result.json"
        req_path.write_text(json.dumps(request), encoding="utf-8")
        try:
            proc = jobscope.run(
                [sys.executable, "-m", "lss.asr.worker", str(req_path), str(res_path)],
                env=env,
                text=True,
                timeout=WORKER_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired as e:
            raise WorkerError(f"worker timed out after {e.timeout:.0f} s") from e
        if proc.returncode != 0 or not res_path.exists():
            lines = (proc.stderr or "").strip().splitlines()
            raise WorkerError(f"worker exited {proc.returncode}: {lines[-1] if lines else 'no output'}")
        return json.loads(res_path.read_text(encoding="utf-8"))


class ResidentWorker:
    """`Spawn` with a worker that stays alive, so that its model is loaded once. One request at a time.

    Another device, a crash, a timeout or a failed request ends the process; the next request starts a new one.
    """

    def __init__(self, command: tuple[str, ...] | None = None, *, timeout: float = WORKER_TIMEOUT_SEC):
        self.command = command or (sys.executable, "-m", "lss.asr.worker", "--serve")
        self.timeout = timeout
        self.device: str | None = None  # where a model is loaded
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._cand: Candidate | None = None

    def __call__(self, cand: Candidate, request: dict, env: dict) -> dict:
        with self._lock:
            scope = jobscope.current()
            scope.check()
            if scope.clamp(self.timeout) <= 0:
                raise WorkerError("no time left for this device")
            if self._proc is None or self._proc.poll() is not None or self._cand != cand:
                self._stop()
                self._proc = subprocess.Popen(
                    self.command,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    start_new_session=True,
                )
                self._cand = cand
            try:
                with scope.tracking(self._proc):
                    out = self._ask(self._proc, request)
                scope.check()
            except BaseException:
                self._stop()
                scope.check()  # a killed worker is a cancel, not a device failure
                raise
            if out.get("compute_type"):  # None: no speech, so no model was needed
                self.device = cand.name
            return out

    def _ask(self, proc: subprocess.Popen, request: dict) -> dict:
        late = threading.Event()
        limit = jobscope.current().clamp(self.timeout)

        def give_up() -> None:
            late.set()
            jobscope.kill(proc)  # ends the readline below

        timer = threading.Timer(limit, give_up)
        timer.start()
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
        except OSError:
            line = ""
        finally:
            timer.cancel()
        if late.is_set():
            raise WorkerError(f"worker timed out after {limit:g} s")
        if not line.endswith("\n"):
            raise WorkerError(f"worker exited {proc.wait()} (see the log)")
        out = json.loads(line)
        if "error" in out:
            raise WorkerError(out["error"])
        return out

    def _stop(self) -> None:
        proc, self._proc, self._cand, self.device = self._proc, None, None, None
        if proc is None:
            return
        jobscope.kill(proc)  # it holds no state worth saving
        proc.wait()
        proc.stdout.close()
        with contextlib.suppress(OSError):  # an unsent request in the buffer
            proc.stdin.close()

    def stop(self) -> bool:
        """Free the model, after a running request. True if one was loaded."""
        with self._lock:
            loaded = self.device is not None
            self._stop()
            return loaded


def run_asr(
    input_path: str | Path,
    candidates: list[Candidate],
    *,
    model: str,
    language: str | None = None,
    min_speech_ratio: float = DEFAULT_MIN_SPEECH_RATIO,
    cpu_model: str | None = None,
    hints: dict | None = None,
    twin_default: str | None = None,
    platform_tracks: list[dict] | None = None,
    work_dir: str | Path | None = None,
    spawn: Spawn = spawn_worker,
    env: Mapping[str, str] | None = None,
) -> AsrResult:
    base_env = dict(os.environ if env is None else env)
    # Make the worker importable even when lss is not installed into the interpreter's site-packages.
    src = str(Path(__file__).resolve().parents[2])
    base_env["PYTHONPATH"] = os.pathsep.join(p for p in (src, base_env.get("PYTHONPATH")) if p)
    attempts: list[dict] = []
    t_all = time.monotonic()
    for cand in candidates:
        used_model = cpu_model if cand.kind == "cpu" and cpu_model else model  # CPU gets a smaller model
        request = {
            "input": str(input_path),
            "model": used_model,
            "device": cand.kind,
            "compute_types": list(cand.compute_types),
            "language": language,
            "min_speech_ratio": min_speech_ratio,
            "hints": hints,
            "twin_default": twin_default,
            "platform_tracks": platform_tracks,
        }
        t = time.monotonic()
        try:
            payload = spawn(cand, request, cand.child_env(base_env))
        except WorkerError as e:
            attempts.append({"device": cand.name, "ok": False, "error": str(e), "seconds": _since(t)})
            continue
        attempts.append({"device": cand.name, "ok": True, "error": None, "seconds": _since(t)})
        timings = dict(payload.pop("timings", {}))
        timings["total_sec"] = _since(t_all)
        return AsrResult(
            input=str(input_path),
            model=used_model,
            device=cand.name,
            device_uuid=cand.uuid,
            timings=timings,
            attempts=attempts,
            **payload,
        )
    last = attempts[-1]["error"] if attempts else "no candidate devices"
    raise AsrError(f"ASR failed on every device ({', '.join(a['device'] for a in attempts)}): {last}", attempts)


def _since(t: float) -> float:
    return round(time.monotonic() - t, 3)
