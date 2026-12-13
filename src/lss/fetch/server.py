"""fetch service: a small HTTP API on lss-internal (issue #21). Stdlib only.

    POST /fetch   {"url": "...", "comments": {"top": 20, "depth": 2, "max_replies": 10, "pool_factor": 5},
                   "subtitle_langs": ["ja", "en"], "job_id": "optional"}
        200 {"job_id": ..., "manifest": {...}}        bundle written to <jobs_dir>/<job_id>/src/
        4xx/5xx {"error": {"code", "class", "message"}}
    GET  /health  200 {"status": "ok", "yt_dlp": "<version>", "busy": false}

Run: python -m lss.fetch.server [--port 8090] [--jobs-dir /data/jobs] [--config /config/config.yaml]
Only the supported platforms' extractors are enabled, so the service cannot be used to reach other URLs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from lss.fetch.bundle import SUPPORTED_EXTRACTORS, CommentOptions, fetch_bundle
from lss.fetch.errors import FetchError
from lss.fetch.fetcher import YdlFactory
from lss.fetch.settings import FetchDefaults, defaults_from_config

JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
LANG_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{1,8})*$")
MAX_BODY = 64 * 1024
MAX_URL = 2048
STATUS_BY_CLASS = {
    "non_retryable_input": 422,
    "retryable_network": 502,
    "busy": 503,
    "non_retryable_internal": 500,
}


class BadRequest(ValueError):
    pass


def _error(code: str, cls: str, message: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": message}}


def _nonneg_int(v, name: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise BadRequest(f"{name} must be a non-negative integer")
    return v


MAX_POOL_FACTOR = 50


def _pool_factor(v) -> int:
    n = _nonneg_int(v, "comments.pool_factor")
    if not 1 <= n <= MAX_POOL_FACTOR:
        raise BadRequest(f"comments.pool_factor must be 1..{MAX_POOL_FACTOR}")
    return n


def parse_request(body: dict, defaults: FetchDefaults) -> tuple[str, CommentOptions, list[str], str | None]:
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    unknown = set(body) - {"url", "comments", "subtitle_langs", "job_id"}
    if unknown:
        raise BadRequest(f"unknown field(s): {', '.join(sorted(unknown))}")
    url = body.get("url")
    if not isinstance(url, str) or len(url) > MAX_URL or urlsplit(url).scheme not in ("http", "https"):
        raise BadRequest("url must be an http(s) URL")
    c = body.get("comments") or {}
    if not isinstance(c, dict) or set(c) - {"top", "depth", "max_replies", "pool_factor"}:
        raise BadRequest("comments must be an object with top, depth, max_replies and/or pool_factor")
    d = defaults.comments
    max_replies = c.get("max_replies", d.max_replies)
    comments = CommentOptions(
        top=_nonneg_int(c.get("top", d.top), "comments.top"),
        depth=_nonneg_int(c.get("depth", d.depth), "comments.depth"),
        max_replies=None if max_replies is None else _nonneg_int(max_replies, "comments.max_replies"),
        pool_factor=_pool_factor(c.get("pool_factor", d.pool_factor)),
        max_pool=d.max_pool,  # server-side cap; not settable per request
    )
    langs = body.get("subtitle_langs", list(defaults.subtitle_langs))
    if (
        not isinstance(langs, list)
        or len(langs) > 10
        or not all(isinstance(x, str) and LANG_RE.match(x) for x in langs)
    ):
        raise BadRequest("subtitle_langs must be a list of up to 10 language codes")
    job_id = body.get("job_id")
    if job_id is not None and (not isinstance(job_id, str) or not JOB_ID_RE.match(job_id)):
        raise BadRequest("job_id must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
    return url, comments, langs, job_id


class FetchService:
    def __init__(
        self,
        jobs_dir: str | Path,
        defaults: FetchDefaults | None = None,
        *,
        max_concurrent: int = 1,
        ydl_factory: YdlFactory | None = None,
        allowed_extractors: list[str] | None = SUPPORTED_EXTRACTORS,
    ):
        self.jobs_dir = Path(jobs_dir)
        self.defaults = defaults or FetchDefaults()
        self.ydl_factory = ydl_factory
        self.allowed = allowed_extractors
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._running = 0
        self._lock = threading.Lock()

    def health(self) -> dict:
        try:
            from yt_dlp.version import __version__ as ytv
        except ImportError:
            ytv = None
        with self._lock:
            busy = self._running > 0
        return {"status": "ok" if ytv else "degraded", "yt_dlp": ytv, "busy": busy}

    def fetch(self, body) -> tuple[int, dict]:
        try:
            url, comments, langs, job_id = parse_request(body, self.defaults)
        except (BadRequest, ValueError) as e:
            return 400, _error("bad_request", "non_retryable_input", str(e))
        job_id = job_id or uuid.uuid4().hex
        job_dir = self.jobs_dir / job_id
        if (job_dir / "src").exists():
            return 409, _error("job_exists", "non_retryable_input", f"job {job_id} already has a src/ folder")
        if not self._slots.acquire(blocking=False):
            return 503, _error("busy", "busy", "another fetch is running; retry later")
        with self._lock:
            self._running += 1
        try:
            bundle = fetch_bundle(
                url,
                job_dir,
                comments=comments,
                subtitle_langs=langs,
                limits=self.defaults.limits,
                cookies_file=self.defaults.cookies_file,
                ydl_factory=self.ydl_factory,
                allowed_extractors=self.allowed,
            )
        except FetchError as e:
            return STATUS_BY_CLASS.get(e.error_class, 500), _error(e.code, e.error_class, e.message)
        finally:
            with self._lock:
                self._running -= 1
            self._slots.release()
        return 200, {"job_id": job_id, "manifest": bundle.manifest()}


def make_handler(service: FetchService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "lss-fetch"

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            if self.path == "/health":
                self._send(200, service.health())
            else:
                self._send(404, _error("not_found", "non_retryable_input", "unknown path"))

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/fetch":
                self._send(404, _error("not_found", "non_retryable_input", "unknown path"))
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY:
                self._send(413, _error("bad_request", "non_retryable_input", f"body must be 0..{MAX_BODY} bytes"))
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send(400, _error("bad_request", "non_retryable_input", "body is not valid JSON"))
                return
            start = time.monotonic()
            status, payload = service.fetch(body)
            self._log(status, payload, time.monotonic() - start, body)
            self._send(status, payload)

        def _log(self, status: int, payload: dict, secs: float, body) -> None:
            url = body.get("url") if isinstance(body, dict) else None
            host = urlsplit(url).hostname if isinstance(url, str) else None
            rec = {"event": "fetch", "status": status, "seconds": round(secs, 1), "host": host}
            rec.update({"job_id": payload.get("job_id")} if status == 200 else {"error": payload["error"]["code"]})
            print(json.dumps(rec), file=sys.stderr, flush=True)

        def log_message(self, format: str, *args) -> None:  # quiet default access log
            pass

    return Handler


def serve(service: FetchService, host: str, port: int) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(service))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lss.fetch.server", description="lss fetch service")
    p.add_argument("--host", default=os.environ.get("LSS_FETCH_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("LSS_FETCH_PORT", "8090")))
    p.add_argument("--jobs-dir", default=os.environ.get("LSS_JOBS_DIR", "/data/jobs"))
    p.add_argument("--config", default=os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    p.add_argument("--max-concurrent", type=int, default=int(os.environ.get("LSS_FETCH_CONCURRENCY", "1")))
    args = p.parse_args(argv)

    cfg = None
    if args.config and Path(args.config).is_file():
        from lss.config import load_config

        cfg = load_config(args.config)
    defaults = defaults_from_config(cfg)
    if defaults.cookies_file and not Path(defaults.cookies_file).is_file():
        # A copied .env.example names a cookies file that may not exist; run without it instead of failing every job.
        warn = {"event": "warning", "message": "cookies file not found; fetching without cookies"}
        print(json.dumps(warn), file=sys.stderr, flush=True)
        defaults = replace(defaults, cookies_file=None)
    service = FetchService(args.jobs_dir, defaults, max_concurrent=args.max_concurrent)
    httpd = serve(service, args.host, args.port)
    print(json.dumps({"event": "listening", "port": args.port, "config": cfg is not None}), file=sys.stderr, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
