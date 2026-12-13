"""Run reframe on the first device that works: one worker process per candidate, in placement order."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from lss.reframe.devices import Candidate
from lss.reframe.engine import InputError
from lss.reframe.vendor import vendor_env
from lss.reframe.worker import EXIT_INPUT

WORKER_TIMEOUT_SEC = 2 * 3600


class WorkerError(RuntimeError):
    """One device failed (no CUDA, OOM, crash); the runner moves to the next candidate."""


class ReframeError(RuntimeError):
    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


Spawn = Callable[[dict, dict], dict]


def spawn_worker(request: dict, env: dict) -> dict:
    """Run `python -m lss.reframe.worker` in a child process; `env` pins it to one device."""
    req_path, res_path = Path(request["work_dir"]) / "request.json", Path(request["work_dir"]) / "result.json"
    req_path.write_text(json.dumps(request), encoding="utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "lss.reframe.worker", str(req_path), str(res_path)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=WORKER_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired as e:
        raise WorkerError(f"worker timed out after {WORKER_TIMEOUT_SEC} s") from e
    last = ((proc.stderr or "").strip().splitlines() or ["no output"])[-1]
    if proc.returncode == EXIT_INPUT:
        raise InputError(last)
    if proc.returncode != 0 or not res_path.exists():
        raise WorkerError(f"worker exited {proc.returncode}: {last}")
    # The engine reports its own fallbacks (decoder, scene detection) on stdout; keep them with the result.
    notes = [line.strip() for line in (proc.stdout or "").splitlines() if "⚠️" in line]
    return {**json.loads(res_path.read_text(encoding="utf-8")), "warnings": notes}


def run_reframe(
    input_path: str | Path,
    output_path: str | Path,
    candidates: list[Candidate],
    *,
    start: float | None = None,
    end: float | None = None,
    yolo: bool = False,
    work_root: str | Path | None = None,
    spawn: Spawn = spawn_worker,
    env: Mapping[str, str] | None = None,
) -> dict:
    """Write `output_path` (only when complete) and return the record for reframe.json.

    Intermediates go to a temporary folder in `work_root` (default: the system temp dir), removed afterwards.
    """
    output = Path(output_path)
    base_env = vendor_env(os.environ if env is None else env, yolo=yolo)
    # Make the worker importable even when lss is not installed into the interpreter's site-packages.
    src = str(Path(__file__).resolve().parents[2])
    base_env["PYTHONPATH"] = os.pathsep.join(p for p in (src, base_env.get("PYTHONPATH")) if p)
    base_env["PYTHONIOENCODING"] = "utf-8"  # the engine prints emoji
    attempts: list[dict] = []
    t_all = time.monotonic()
    for cand in candidates:
        t = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=".work-", dir=work_root) as work:
            tmp_out = Path(work) / "clip.mp4"
            request = {
                "input": str(Path(input_path).resolve()),
                "output": str(tmp_out),
                "work_dir": work,
                "start": start,
                "end": end,
                "device": cand.kind,
            }
            try:
                payload = spawn(request, {**cand.child_env(base_env), "TMPDIR": work})
            except WorkerError as e:
                attempts.append({"device": cand.name, "ok": False, "error": str(e), "seconds": _since(t)})
                continue
            _publish(tmp_out, output)
        attempts.append({"device": cand.name, "ok": True, "error": None, "seconds": _since(t)})
        timings = {**payload.pop("timings", {}), "total_sec": _since(t_all)}
        return {
            "device": cand.name,
            "device_uuid": cand.uuid,
            **payload,
            "timings": timings,
            "attempts": attempts,
        }
    last = attempts[-1]["error"] if attempts else "no candidate devices"
    names = ", ".join(a["device"] for a in attempts)
    raise ReframeError(f"reframe failed on every device ({names}): {last}", attempts)


def _publish(tmp: Path, output: Path) -> None:
    """Move the finished clip into place atomically, also when the work folder is on another filesystem."""
    import shutil

    part = output.with_name(f".{output.name}.part")
    shutil.move(tmp, part)
    part.replace(output)


def _since(t: float) -> float:
    return round(time.monotonic() - t, 3)
