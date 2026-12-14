"""JSON over HTTP, both directions: the client for the stage services and a small server base (stdlib only)."""

from __future__ import annotations

import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lss.orchestrator.errors import BAD_INPUT, INTERNAL, RETRYABLE_NETWORK, StageError

MAX_BODY = 64 * 1024
CHUNK = 256 * 1024
STALLED_SEC = 60  # a viewer who reads nothing for this long is disconnected; players ask again with a Range
RANGE = re.compile(r"^bytes=(\d{0,18})-(\d{0,18})$")


@dataclass(frozen=True)
class FileReply:
    """A route's payload when the answer is a file. The server handles Range and HEAD."""

    path: Path
    content_type: str


# (method, path, body) -> (status, payload)
Route = Callable[[str, str, object], tuple[int, dict | FileReply]]


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """(first, last) for one byte range; None = send all of it (no range, or a form we may ignore).

    ValueError when the range is outside the file (416).
    """
    m = RANGE.match((header or "").strip())
    if not m or m.group(0) == "bytes=-":
        return None
    first, last = m.groups()
    if not first:  # the last n bytes
        start, end = max(0, size - int(last)), size - 1
    else:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
        if last and int(last) < start:
            return None
    if start >= size:
        raise ValueError("range outside the file")
    return start, end


def error(code: str, cls: str, message: str) -> dict:
    return {"error": {"code": code, "class": cls, "message": message}}


def call_json(method: str, url: str, body: dict | None = None, *, timeout: float = 30.0) -> dict:
    """One JSON request. Service errors come back as StageError with the service's own code and class."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise _service_error(e) from e
    except TimeoutError as e:
        raise StageError("timeout", RETRYABLE_NETWORK, f"no answer within {timeout:g} s") from e
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        if isinstance(getattr(e, "reason", None), TimeoutError):
            raise StageError("timeout", RETRYABLE_NETWORK, f"no answer within {timeout:g} s") from e
        raise StageError("unreachable", RETRYABLE_NETWORK, f"service not reachable: {e}") from e
    try:
        out = json.loads(raw or b"{}")
    except ValueError as e:
        raise StageError("bad_response", INTERNAL, "service answered with something that is not JSON") from e
    return out if isinstance(out, dict) else {"value": out}


def _service_error(e: urllib.error.HTTPError) -> StageError:
    try:
        err = json.loads(e.read())["error"]
        return StageError(str(err["code"]), str(err["class"]), str(err["message"]))
    except (ValueError, KeyError, TypeError, OSError):
        cls = RETRYABLE_NETWORK if e.code in (502, 503, 504) else INTERNAL
        return StageError(f"http_{e.code}", cls, f"service answered HTTP {e.code}")


def make_server(name: str, route: Route, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = f"lss-{name}"

        def _send(self, status: int, payload: dict | FileReply) -> None:
            if isinstance(payload, FileReply):
                self._send_file(payload)
                return
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _send_file(self, file: FileReply) -> None:
            try:
                f = file.path.open("rb")
            except OSError:
                self._send(404, error("file_not_found", BAD_INPUT, "the file is not there"))
                return
            with f:
                size = os.fstat(f.fileno()).st_size
                try:
                    part = byte_range(self.headers.get("Range"), size)
                except ValueError:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start, end = part or (0, size - 1)
                self.send_response(206 if part else 200)
                if part:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.send_header("Content-Type", file.content_type)
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if self.command == "HEAD":
                    return
                self.connection.settimeout(STALLED_SEC)
                f.seek(start)
                left = end - start + 1
                try:
                    while left and (data := f.read(min(CHUNK, left))):
                        self.wfile.write(data)
                        left -= len(data)
                except OSError:  # the viewer went away or stalled
                    self.close_connection = True

        def _route(self, method: str, body: object) -> None:
            try:
                status, payload = route(method, self.path, body)
            except Exception as e:  # noqa: BLE001  one bad request must not kill the service
                status, payload = 500, error("internal", INTERNAL, f"{type(e).__name__}: {e}")
            self._send(status, payload)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            self._route("GET", None)

        def do_HEAD(self) -> None:  # noqa: N802
            self._route("GET", None)

        def do_POST(self) -> None:  # noqa: N802
            self._with_body("POST")

        def do_PATCH(self) -> None:  # noqa: N802
            self._with_body("PATCH")

        def _with_body(self, method: str) -> None:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                self._send(413, error("body_too_large", BAD_INPUT, f"body must be 0..{MAX_BODY} bytes"))
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send(400, error("bad_json", BAD_INPUT, "body is not valid JSON"))
                return
            self._route(method, body)

        def log_message(self, fmt: str, *args) -> None:
            if "/health" not in self.path:
                sys.stderr.write(f"{name}: {fmt % args}\n")

    return ThreadingHTTPServer((host, port), Handler)
