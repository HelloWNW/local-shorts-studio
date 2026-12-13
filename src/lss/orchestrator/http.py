"""JSON over HTTP, both directions: the client for the stage services and a small server base (stdlib only)."""

from __future__ import annotations

import http.client
import json
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lss.orchestrator.errors import BAD_INPUT, INTERNAL, RETRYABLE_NETWORK, StageError

MAX_BODY = 64 * 1024
# (method, path, body) -> (status, payload)
Route = Callable[[str, str, object], tuple[int, dict]]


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

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _route(self, method: str, body: object) -> None:
            try:
                status, payload = route(method, self.path, body)
            except Exception as e:  # noqa: BLE001  one bad request must not kill the service
                status, payload = 500, error("internal", INTERNAL, f"{type(e).__name__}: {e}")
            self._send(status, payload)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            self._route("GET", None)

        def do_POST(self) -> None:  # noqa: N802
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
            self._route("POST", body)

        def log_message(self, fmt: str, *args) -> None:
            if "/health" not in self.path:
                sys.stderr.write(f"{name}: {fmt % args}\n")

    return ThreadingHTTPServer((host, port), Handler)
