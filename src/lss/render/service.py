"""render service: a small HTTP API on lss-internal (README §7.10). Stdlib + ffmpeg, CPU only.

POST /render  {"job_id": "..."}
POST /render/<job_id>/cancel  200 {"job_id", "cancelled": bool}  (answers once ffmpeg is gone)
    200 {"job_id", "video": "out/final.mp4", "thumb", "duration_sec", "loudness", "warnings", "timings", ...}
    4xx/5xx {"error": {"code", "class", "message"}}
GET  /health  200 {"status": "ok"|"degraded", "busy", "ffmpeg", "fonts", "sfx", "bgm"}  (categories with clips)

python -m lss.render.service [--port 8094] [--jobs-dir /data/jobs]
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import socket
import subprocess
import sys
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lss import jobscope
from lss.config import load_config
from lss.render.encoder import settings_from
from lss.render.stage import RenderError, run_render, user_sounds_dir
from lss.sounds.library import SoundLibrary
from lss.subs.ass import FONTS

JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
CANCEL_RE = re.compile(r"^/render/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/cancel$")
MAX_BODY = 16 * 1024
STATUS = {
    "input_not_found": (404, "non_retryable_input"),
    "bad_input": (422, "non_retryable_input"),
    "ffmpeg_failed": (500, "non_retryable_internal"),
    "gpu_unavailable": (503, "retryable_device"),
}


def _error(code: str, cls: str, message: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": message}}


def _ffmpeg_ok() -> bool:
    """ffmpeg is there and has the filters the render needs (many builds lack libass)."""
    try:
        p = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return all(re.search(rf"^\s*\S+ {name}\s", p.stdout, flags=re.M) for name in ("ass", "loudnorm", "amix"))


def _fonts_ok() -> dict[str, bool]:
    out = {}
    for lang, font in FONTS.items():
        try:
            p = subprocess.run(["fc-list", font.family, "family"], capture_output=True, text=True, timeout=10)
            out[lang] = bool(p.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            out[lang] = False
    return out


class RenderService:
    def __init__(self, jobs_dir: str | Path, *, render: Callable[[Path], dict] = run_render, concurrency: int = 1):
        self.jobs_dir = Path(jobs_dir).resolve()
        self._render = render
        self.concurrency = concurrency
        self._slots = threading.BoundedSemaphore(concurrency)
        self._lock = threading.Lock()
        self._running: set[str] = set()
        self._jobs = jobscope.Jobs()
        self._static: dict | None = None  # ffmpeg and fonts do not change while the container runs

    def health(self) -> dict:
        if self._static is None:
            self._static = {"ffmpeg": _ffmpeg_ok(), "fonts": _fonts_ok(), **_sound_categories()}
        s = self._static
        ok = s["ffmpeg"] and all(s["fonts"].values()) and self.jobs_dir.is_dir()
        return {
            "status": "ok" if ok else "degraded",
            "busy": len(self._running) >= self.concurrency,
            "running": len(self._running),
            **s,
        }

    def cancel(self, job_id: str) -> tuple[int, dict]:
        return 200, {"job_id": job_id, "cancelled": self._jobs.cancel(job_id)}

    def render(self, body, caller: socket.socket | None = None) -> tuple[int, dict]:
        if not isinstance(body, dict) or set(body) != {"job_id"}:
            return 400, _error("bad_request", "non_retryable_input", 'body must be {"job_id": "..."}')
        job_id = body["job_id"]
        if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
            return 400, _error("bad_request", "non_retryable_input", f"job_id must match {JOB_ID_RE.pattern}")
        job_dir = (self.jobs_dir / job_id).resolve()
        if job_dir.parent != self.jobs_dir or not job_dir.is_dir():
            return 404, _error("input_not_found", "non_retryable_input", f"no job {job_id}")
        with self._lock:
            if job_id in self._running or not self._slots.acquire(blocking=False):
                return 503, _error("busy", "busy", f"{len(self._running)} render(s) running; retry later")
            self._running.add(job_id)

        def free() -> None:
            with self._lock:
                self._running.discard(job_id)
                self._slots.release()

        try:
            with self._jobs.run(job_id, "render", caller, on_exit=free):
                return 200, {"job_id": job_id, **self._render(job_dir)}
        except jobscope.Cancelled:
            return 409, _error("cancelled", "non_retryable_internal", f"render of {job_id} was cancelled")
        except RenderError as e:
            status, cls = STATUS[e.code]
            return status, _error(e.code, cls, str(e))
        except Exception as e:  # noqa: BLE001  one bad job must not kill the service
            return 500, _error("internal", "non_retryable_internal", f"{type(e).__name__}: {e}")


def make_handler(service: RenderService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "lss-render"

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
            if self.path != "/render":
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
            self._send(*service.render(body, self.connection))

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"render: {self.address_string()} {fmt % args}\n")

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lss.render.service")
    ap.add_argument("--host", default=os.environ.get("LSS_RENDER_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("LSS_RENDER_PORT", "8094")))
    ap.add_argument("--jobs-dir", default=os.environ.get("LSS_JOBS_DIR", "/data/jobs"))
    args = ap.parse_args(argv)
    path = Path(os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    cfg = load_config(path) if path.is_file() else None
    service = RenderService(
        args.jobs_dir, render=functools.partial(run_render, cfg=cfg), concurrency=settings_from(cfg).concurrency
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(f"render service on :{args.port}, {service.health()}", file=sys.stderr, flush=True)
    srv.serve_forever()
    return 0


def _sound_categories() -> dict[str, list[str]]:
    lib = SoundLibrary(user_sounds_dir())
    return {kind: sorted(c["id"] for c in lib.categories(kind) if c["clips"]) for kind in ("sfx", "bgm")}


if __name__ == "__main__":
    raise SystemExit(main())
