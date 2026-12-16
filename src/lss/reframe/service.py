"""reframe service: a small HTTP API on lss-internal (issue #7). Stdlib only (the workers need the `reframe` extra).

    POST /reframe  {"job_id": "...", "start": 12.5, "end": 42.0}
                   start/end in seconds, optional (default: the whole video); optional "device" (cpu or a GPU name)
        200 the content of reframe.json; files written to <jobs_dir>/<job_id>/reframe/{clip.mp4, reframe.json}
        4xx/5xx {"error": {"code", "class", "message"}}
    POST /reframe/<job_id>/cancel  200 {"job_id", "cancelled": bool}  (answers once the worker is gone)
    GET  /health   200 {"status": "ok"|"degraded", "busy", "devices", "cuda_devices", "models", ...}

    python -m lss.reframe.service [--port 8092] [--jobs-dir /data/jobs] [--config /config/config.yaml]
    python -m lss.reframe.service download     YOLO weights (AGPL-3.0) into $YOLO_MODEL_PATH; only for reframe.yolo

Input is the ingest bundle's <job>/src/video.*. Devices follow placement.reframe, then CPU; each attempt runs in a
worker process pinned to one GPU by UUID.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lss import jobscope
from lss.config import Config, load_config
from lss.reframe import runner
from lss.reframe.devices import candidates_for
from lss.reframe.engine import InputError
from lss.reframe.vendor import vendor_dir

SCHEMA_VERSION = 1
JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
DEVICE_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CANCEL_RE = re.compile(r"^/reframe/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/cancel$")
MAX_BODY = 16 * 1024
# Official Ultralytics release asset, pinned by tag.
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"


class BadRequest(ValueError):
    def __init__(self, message: str, code: str = "bad_request", status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


def _error(code: str, cls: str, message: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": message}}


def _seconds(body: dict, key: str) -> float | None:
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
        raise BadRequest(f"{key} must be a number of seconds >= 0")
    return float(v)


class ReframeService:
    def __init__(
        self, jobs_dir: str | Path, cfg: Config | None = None, *, run: Callable[..., dict] = runner.run_reframe
    ):
        self.jobs_dir = Path(jobs_dir).resolve()
        self.cfg = cfg
        self.run = run
        self.yolo = cfg.reframe.yolo if cfg else False
        self._lock = threading.Lock()  # one job at a time
        self._cuda_devices: int | None = None
        self._jobs = jobscope.Jobs()

    def parse(self, body) -> dict:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        unknown = set(body) - {"job_id", "start", "end", "device"}
        if unknown:
            raise BadRequest(f"unknown field(s): {', '.join(sorted(unknown))}")
        job_id = body.get("job_id")
        if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
            raise BadRequest("job_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
        start, end = _seconds(body, "start"), _seconds(body, "end")
        if end is not None and end <= (start or 0):
            raise BadRequest("end must be after start")
        device = body.get("device")
        if device is not None and (not isinstance(device, str) or not DEVICE_RE.match(device)):
            raise BadRequest("device must be cpu or a GPU name from config")
        job_dir = (self.jobs_dir / job_id).resolve()
        if job_dir.parent != self.jobs_dir:
            raise BadRequest("job_id escapes the jobs directory")
        videos = [m.resolve() for m in sorted((job_dir / "src").glob("video.*")) if m.is_file()]
        media = next((m for m in videos if job_dir in m.parents), None)
        if media is None:
            raise BadRequest(f"no video in {job_id}/src/", "input_not_found", 404)
        return {"job_id": job_id, "job_dir": job_dir, "media": media, "start": start, "end": end, "device": device}

    def cancel(self, job_id: str) -> tuple[int, dict]:
        return 200, {"job_id": job_id, "cancelled": self._jobs.cancel(job_id)}

    def reframe(self, body, caller: socket.socket | None = None) -> tuple[int, dict]:
        try:
            req = self.parse(body)
            candidates = candidates_for(self.cfg, req["device"])
        except BadRequest as e:
            return e.status, _error(e.code, "non_retryable_input", str(e))
        except ValueError as e:
            return 422, _error("bad_device", "non_retryable_input", str(e))
        if not self._lock.acquire(blocking=False):
            return 503, _error("busy", "busy", "another reframe is running; retry later")
        try:
            with self._jobs.run(req["job_id"], "reframe", caller, on_exit=self._lock.release):
                return 200, self._run(req, candidates)
        except jobscope.Cancelled:
            return 409, _error("cancelled", "non_retryable_internal", f"reframe of {req['job_id']} was cancelled")
        except InputError as e:
            return 422, _error("bad_input", "non_retryable_input", str(e))
        except runner.ReframeError as e:
            return 503, {**_error("reframe_failed", "retryable_device", str(e)), "attempts": e.attempts}
        except Exception as e:  # noqa: BLE001  one bad job must not kill the service
            return 500, _error("internal", "non_retryable_internal", f"{type(e).__name__}: {e}")

    def _run(self, req: dict, candidates: list) -> dict:
        out_dir = req["job_dir"] / "reframe"
        out_dir.mkdir(exist_ok=True)
        for stale in out_dir.glob(".work-*"):  # left by a killed container; the lock means nobody uses them
            shutil.rmtree(stale, ignore_errors=True)
        record = self.run(
            req["media"],
            out_dir / "clip.mp4",
            candidates,
            start=req["start"],
            end=req["end"],
            yolo=self.yolo,
            work_root=out_dir,  # intermediates can be large: keep them on the data volume, not in the /tmp tmpfs
        )
        rel = f"{req['job_id']}/reframe"
        record = {
            "schema": SCHEMA_VERSION,
            "job_id": req["job_id"],
            "input": str(req["media"].relative_to(self.jobs_dir)),
            "files": {"clip": f"{rel}/clip.mp4", "record": f"{rel}/reframe.json"},
            **record,
        }
        write_json(out_dir / "reframe.json", record)
        return record

    def health(self) -> dict:
        info: dict = {"busy": self._lock.locked(), "jobs_dir_ok": self.jobs_dir.is_dir()}
        info["devices"] = [c.name for c in candidates_for(self.cfg)]
        if self._cuda_devices is None:
            self._cuda_devices = cuda_device_count()
        info["cuda_devices"] = self._cuda_devices
        # MediaPipe's face model and the TransNetV2 weights ship inside their Python packages.
        models = {
            "mediapipe_face": _installed("mediapipe"),
            "transnetv2": _installed("transnetv2_pytorch"),
        }
        if self.yolo:
            models["yolo"] = _installed("ultralytics") and Path(os.environ.get("YOLO_MODEL_PATH") or "").is_file()
        info["models"] = models
        info["yolo_enabled"] = self.yolo
        info["engine_present"] = (vendor_dir() / "reframe_v2.py").is_file()
        ok = info["jobs_dir_ok"] and info["engine_present"] and shutil.which("ffmpeg") and all(models.values())
        info["status"] = "ok" if ok else "degraded"
        return info


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def cuda_device_count() -> int:
    """GPUs torch can see, asked in a child process so this long-lived one never holds a CUDA context."""
    if not _installed("torch"):
        return 0
    code = "import torch; print(torch.cuda.device_count())"
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        return int(out.stdout.split()[-1])
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        return 0


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def make_handler(service: ReframeService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "lss-reframe"

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            with contextlib.suppress(ConnectionError):  # a caller that hung up
                self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, service.health())
            else:
                self._send(404, _error("not_found", "non_retryable_input", "unknown path"))

        def do_POST(self) -> None:  # noqa: N802
            if m := CANCEL_RE.match(self.path):
                self._send(*service.cancel(m.group(1)))
                return
            if self.path != "/reframe":
                self._send(404, _error("not_found", "non_retryable_input", "unknown path"))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._send(413, _error("body_too_large", "non_retryable_input", f"body must be <= {MAX_BODY} bytes"))
                return
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                self._send(400, _error("bad_json", "non_retryable_input", "body is not valid JSON"))
                return
            self._send(*service.reframe(body, self.connection))

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"reframe: {self.address_string()} {fmt % args}\n")

    return Handler


def _load_cfg(path: str | None) -> Config | None:
    p = Path(path or os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    if p.is_file():
        return load_config(p)
    if path:
        raise SystemExit(f"config not found: {p}")
    return None


def download() -> int:
    """Explicit download of the optional YOLO weights (run where the network is allowed; the service is offline)."""
    import urllib.request

    target = Path(os.environ.get("YOLO_MODEL_PATH") or "models/reframe/yolov8n.pt")
    print("yolov8n.pt is licensed AGPL-3.0 (Ultralytics). MediaPipe and TransNetV2 models need no download.")
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        urllib.request.urlretrieve(YOLO_URL, tmp)  # noqa: S310  fixed https URL
        tmp.replace(target)
    print(f"{target}: {target.stat().st_size} bytes")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download"]:
        return download()
    ap = argparse.ArgumentParser(prog="lss.reframe.service")
    ap.add_argument("--host", default=os.environ.get("LSS_REFRAME_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("LSS_REFRAME_PORT", "8092")))
    ap.add_argument("--jobs-dir", default=os.environ.get("LSS_JOBS_DIR", "/data/jobs"))
    ap.add_argument(
        "--config", default=None, help="config.yaml (default: $LSS_CONFIG or /config/config.yaml if present)"
    )
    args = ap.parse_args(argv)
    service = ReframeService(args.jobs_dir, _load_cfg(args.config))
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    devices = ", ".join(c.name for c in candidates_for(service.cfg))
    print(f"reframe service on :{args.port}, jobs {args.jobs_dir}, devices {devices}", file=sys.stderr, flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
