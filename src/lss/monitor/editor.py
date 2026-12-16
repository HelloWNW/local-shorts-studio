"""The class editor's way to the orchestrator: `/monitor/api/editor/<path>` -> `http://orchestrator:8095/<path>`.

Only the routes below pass; anything else is 404 here and never reaches the orchestrator. The caller has already
signed in (Cloudflare Access JWT, checked by the server for every request). A write (POST, PATCH, DELETE) also needs:

- `Origin` equal to the page's own origin (LSS_MONITOR_ORIGIN, else the Host the request came to), and no
  `Sec-Fetch-Site` other than same-origin: another site cannot make the browser send it;
- the header `X-LSS-Editor: 1`, which a plain HTML form or image cannot add, and which makes the browser ask first
  (a preflight this server never allows) for a script on another site;
- `Content-Type: application/json` (a clip upload: `application/octet-stream`) and a `Content-Length` within the
  cap: 64 KB for JSON, 2 MB for an effect clip, 25 MB for a music clip. Uploads are streamed in 64 KB pieces, never
  held in memory (the container has 128 MB).

Every write is logged as one JSON line: who (the Access email), method, path (ids only), the names of the fields sent
(never their values), and the answer's status.
"""

from __future__ import annotations

import http.client
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urlsplit

DEFAULT_URL = "http://orchestrator:8095"
JSON_MAX = 64 * 1024
UPLOAD_MAX = {"sfx": 2 * 1024 * 1024, "bgm": 25 * 1024 * 1024}
CHUNK = 64 * 1024
PREVIEW_TIMEOUT = 620.0  # a preview may wait for the line in progress and a model load
UPLOAD_TIMEOUT = 180.0
DEFAULT_TIMEOUT = 30.0
EDITOR_HEADER = "X-LSS-Editor"
PASS_HEADERS = ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges", "Retry-After")
MAX_NAME = 60
JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

SLUG = r"[a-z][a-z0-9-]{1,31}"
KIND = r"(sfx|bgm)"


@dataclass(frozen=True)
class Route:
    method: str
    pattern: re.Pattern
    body: str  # "none", "json", "upload"
    query: tuple[str, ...] = ()
    preview: bool = False


ROUTES = (
    Route("GET", re.compile(r"^classes$"), "none"),
    Route("POST", re.compile(r"^classes$"), "json"),
    Route("GET", re.compile(rf"^classes/{SLUG}$"), "none"),
    Route("PATCH", re.compile(rf"^classes/{SLUG}$"), "json"),
    Route("GET", re.compile(rf"^classes/{SLUG}/sample\.jpg$"), "none", ("job",)),
    Route("GET", re.compile(r"^sounds$"), "none", ("kind",)),
    Route("POST", re.compile(rf"^sounds/{KIND}/categories$"), "json"),
    Route("PATCH", re.compile(rf"^sounds/{KIND}/categories/{SLUG}$"), "json"),
    Route("DELETE", re.compile(rf"^sounds/{KIND}/categories/{SLUG}$"), "none"),
    Route("POST", re.compile(rf"^sounds/{KIND}/{SLUG}/clips$"), "upload", ("name",)),
    Route("DELETE", re.compile(rf"^sounds/{KIND}/{SLUG}/clips/{SLUG}$"), "none"),
    Route("GET", re.compile(rf"^sounds/{KIND}/{SLUG}/clips/{SLUG}\.wav$"), "none"),
    Route("GET", re.compile(r"^render/options$"), "none"),
    Route("POST", re.compile(r"^tts/preview$"), "json", preview=True),
)


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def find_route(method: str, path: str) -> tuple[Route, re.Match] | None:
    for route in ROUTES:
        if route.method == method and (m := route.pattern.match(path)):
            return route, m
    return None


def clean_query(route: Route, query: str) -> str:
    """Only the parameters the route takes, checked, encoded again."""
    asked = parse_qs(query, keep_blank_values=True)
    if set(asked) - set(route.query):
        raise Refused(400, f"unknown query parameter(s); allowed: {', '.join(route.query) or 'none'}")
    out = {}
    for key, values in asked.items():
        if len(values) != 1:
            raise Refused(400, f"{key} once only")
        value = values[0].strip()
        if key == "kind" and value not in UPLOAD_MAX:
            raise Refused(400, "kind must be sfx or bgm")
        if key == "name" and not 1 <= len(value) <= MAX_NAME:
            raise Refused(400, f"name must be 1..{MAX_NAME} characters")
        if key == "job" and not JOB_ID.match(value):
            raise Refused(400, "bad job id")
        out[key] = value
    if "name" in route.query and "name" not in out:
        raise Refused(400, "name= is required")
    return f"?{urlencode(out)}" if out else ""


def own_origins(headers, configured: str | None, *, allow_http: bool) -> set[str]:
    if configured:
        return {configured.rstrip("/")}
    host = (headers.get("Host") or "").strip()
    if not host or any(c in host for c in "/@ \\"):
        return set()
    return {f"https://{host}"} | ({f"http://{host}"} if allow_http else set())


def check_write(headers, route: Route, configured_origin: str | None, *, allow_http: bool) -> None:
    """Raise Refused unless this write really comes from the editor page."""
    origin = (headers.get("Origin") or "").rstrip("/")
    if not origin or origin not in own_origins(headers, configured_origin, allow_http=allow_http):
        raise Refused(403, "this page's own origin only")
    if (headers.get("Sec-Fetch-Site") or "same-origin") != "same-origin":
        raise Refused(403, "this page's own origin only")
    if headers.get(EDITOR_HEADER) != "1":
        raise Refused(403, f"missing {EDITOR_HEADER} header")
    if route.body == "none":
        return
    want = "application/octet-stream" if route.body == "upload" else "application/json"
    if (headers.get("Content-Type") or "").split(";")[0].strip().lower() != want:
        raise Refused(415, f"Content-Type must be {want}")


def body_length(headers, cap: int) -> int:
    if headers.get("Transfer-Encoding"):
        raise Refused(411, "send a Content-Length")
    try:
        length = int(headers.get("Content-Length") or "")
    except ValueError:
        raise Refused(411, "send a Content-Length") from None
    if length < 0:
        raise Refused(400, "bad Content-Length")
    if length > cap:
        raise Refused(413, f"body larger than {cap // 1024} KB")
    return length


def field_names(body: object, prefix: str = "", depth: int = 0) -> list[str]:
    """Dotted names of the leaves of a JSON body, never the values."""
    if not isinstance(body, dict) or depth >= 4 or not body:
        return [prefix] if prefix else []
    out: list[str] = []
    for key, value in body.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        out.extend(field_names(value, name[:80], depth + 1))
    return out[:40]


def _stderr(line: dict) -> None:
    print(json.dumps(line, ensure_ascii=False), file=sys.stderr, flush=True)


class EditorProxy:
    def __init__(
        self,
        url: str = DEFAULT_URL,
        *,
        origin: str | None = None,
        allow_http: bool = False,
        log: Callable[[dict], None] = _stderr,
    ):
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("the orchestrator URL must be http://host:port")
        self.host, self.port = parts.hostname, parts.port or 80
        self.origin = origin or None
        self.allow_http = allow_http
        self.log = log

    def handle(self, handler, method: str, path: str, query: str, who: str) -> None:
        """Answer one request under /monitor/api/editor/ through `handler` (the monitor's request handler, which
        has `send_refusal(status, message)` and `send_security_headers()`)."""
        found = find_route(method, path)
        if not found:
            return handler.send_refusal(404, "not found")
        route, m = found
        write = method != "GET"
        note: dict = {"event": "editor_write", "who": who, "method": method, "path": path}
        try:
            target_query = clean_query(route, query)
            if write:
                check_write(handler.headers, route, self.origin, allow_http=self.allow_http)
            self._forward(handler, route, m, method, path + target_query, note)
        except Refused as e:
            if write:
                self.log({**note, "status": e.status, "refused": str(e)})
            handler.close_connection = True  # an unread body must not be taken for the next request
            return handler.send_refusal(e.status, str(e))

    def _forward(self, handler, route: Route, m: re.Match, method: str, path: str, note: dict) -> None:
        headers = {"Accept": "*/*"}
        body: bytes | None = None
        length = 0
        if route.body == "json":
            length = body_length(handler.headers, JSON_MAX)
            body = handler.rfile.read(length)
            try:
                parsed = json.loads(body or b"null")
            except ValueError:
                raise Refused(400, "body is not valid JSON") from None
            if not isinstance(parsed, dict):
                raise Refused(400, "body must be a JSON object")
            note["fields"] = field_names(parsed)
            headers["Content-Type"] = "application/json"
        elif route.body == "upload":
            length = body_length(handler.headers, UPLOAD_MAX[m.group(1)])
            if length == 0:
                raise Refused(400, "empty upload")
            headers["Content-Type"] = "application/octet-stream"
            note["bytes"] = length
        elif method == "GET" and (rng := handler.headers.get("Range")):
            headers["Range"] = rng[:100]
        if method != "GET":
            headers["Content-Length"] = str(length)
        timeout = PREVIEW_TIMEOUT if route.preview else UPLOAD_TIMEOUT if route.body == "upload" else DEFAULT_TIMEOUT
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            try:
                conn.putrequest(method, "/" + path, skip_accept_encoding=True)
                for key, value in headers.items():
                    conn.putheader(key, value)
                conn.endheaders()
                if body:
                    conn.send(body)
                elif route.body == "upload":
                    self._stream_up(handler, conn, length)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as e:
                raise Refused(502, "the orchestrator did not answer") from e
            if method != "GET":  # logged before the answer goes back, so the line exists once the page has it
                self.log({**note, "status": resp.status})
            self._stream_down(handler, resp)
        finally:
            conn.close()

    @staticmethod
    def _stream_up(handler, conn: http.client.HTTPConnection, length: int) -> None:
        left = length
        while left:
            try:
                piece = handler.rfile.read(min(CHUNK, left))
            except OSError:
                piece = b""
            if not piece:
                raise Refused(400, "the upload stopped early")
            conn.send(piece)
            left -= len(piece)

    @staticmethod
    def _stream_down(handler, resp: http.client.HTTPResponse) -> None:
        handler.send_response(resp.status)
        for key in PASS_HEADERS:
            if (value := resp.getheader(key)) is not None:
                handler.send_header(key, value)
        handler.send_security_headers()
        handler.end_headers()
        if handler.command == "HEAD":
            return
        try:
            while piece := resp.read(CHUNK):
                handler.wfile.write(piece)
        except OSError:  # the viewer went away
            handler.close_connection = True
