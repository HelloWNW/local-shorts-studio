"""Signed links to finished videos: `/m/<job_id>/<file>?exp=<unix>&sig=<hex>`.

A browser's <video> and <img> cannot send a bearer token, so these paths are the only ones outside Cloudflare Access.
The signature is the permission: HMAC-SHA256 over `job_id|file|exp` with MCP_MEDIA_KEY. Links live one hour, name one
file of one job, and only final.mp4 and thumb.jpg exist here. The bytes are streamed from the orchestrator.
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import re
import sys
import time
from collections.abc import Callable, Iterator
from urllib.parse import parse_qs, urlsplit

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.types import Receive, Scope, Send

PREFIX = "/m/"
TTL_SEC = 3600
MIN_KEY_BYTES = 32
CHUNK = 256 * 1024
PATH = re.compile(r"/m/([A-Za-z0-9][A-Za-z0-9_-]{0,63})/(final\.mp4|thumb\.jpg)")
LIBRARY = re.compile(r"/library/[a-z0-9-]{1,32}/[A-Za-z0-9_-]{1,80}/(final\.mp4|thumb\.jpg)")
FORWARDED = ("content-type", "content-length", "content-range", "accept-ranges")


class MediaLinks:
    def __init__(self, public_host: str, key: str, *, ttl: int = TTL_SEC, clock: Callable[[], float] = time.time):
        if len(key.encode()) < MIN_KEY_BYTES:
            raise ValueError(f"MCP_MEDIA_KEY must be at least {MIN_KEY_BYTES} bytes")
        if not public_host:
            raise ValueError("MCP_MEDIA_KEY needs LSS_MCP_PUBLIC_HOST")
        self.host, self._key, self.ttl, self.clock = public_host, key.encode(), ttl, clock

    def _sign(self, job_id: str, name: str, exp: int) -> str:
        return hmac.new(self._key, f"{job_id}|{name}|{exp}".encode(), hashlib.sha256).hexdigest()

    def urls(self, job_id: str, *, thumbnail: bool = True) -> dict:
        exp = int(self.clock()) + self.ttl

        def url(name: str) -> str:
            return f"https://{self.host}{PREFIX}{job_id}/{name}?exp={exp}&sig={self._sign(job_id, name, exp)}"

        return {
            "video_url": url("final.mp4"),
            "thumbnail_url": url("thumb.jpg") if thumbnail else None,
            "media_expires_at": exp,
        }

    def remaining(self, job_id: str, name: str, query: str) -> int | None:
        """Seconds a link is still good for; None if it is not valid."""
        q = parse_qs(query, keep_blank_values=True)
        exp, sig = q.get("exp", []), q.get("sig", [])
        if len(exp) != 1 or len(sig) != 1 or not re.fullmatch(r"[0-9]{1,12}", exp[0]):
            return None
        good = hmac.compare_digest(sig[0].encode(), self._sign(job_id, name, int(exp[0])).encode())
        left = int(exp[0]) - int(self.clock())
        return left if good and left > 0 else None


class MediaApp:
    """ASGI app for `/m/...`."""

    def __init__(self, links: MediaLinks, orchestrator_url: str, *, timeout: float = 30.0):
        self.links, self.timeout = links, timeout
        self.upstream = urlsplit(orchestrator_url)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = await self._respond(Request(scope))
        await response(scope, receive, send)

    async def _respond(self, request: Request) -> Response:
        if request.method not in ("GET", "HEAD"):
            return _refuse(405, "method not allowed")
        m = PATH.fullmatch(request.scope["path"])
        left = self.links.remaining(m.group(1), m.group(2), request.url.query) if m else None
        if left is None:
            return _refuse(403, "the link is not valid or has expired")
        path = f"/jobs/{m.group(1)}/media/{m.group(2)}"
        try:
            conn, answer = await run_in_threadpool(self._open, request.method, path, request.headers.get("range"))
        except (OSError, http.client.HTTPException) as e:
            print(f"mcp-gateway: media: {type(e).__name__}", file=sys.stderr)
            return _refuse(502, "the video service is not answering")
        if answer.status not in (200, 206, 416):
            conn.close()
            return _refuse(404 if answer.status == 404 else 502, "the file is not available")
        headers = {k: v for k in FORWARDED if (v := answer.getheader(k))}
        headers |= {"cache-control": f"private, max-age={left}", "x-content-type-options": "nosniff",
                    "referrer-policy": "no-referrer"}  # fmt: skip
        if request.method == "HEAD" or answer.status == 416:
            conn.close()
            return Response(status_code=answer.status, headers=headers)
        return StreamingResponse(_chunks(conn, answer), status_code=answer.status, headers=headers)

    def _open(
        self, method: str, path: str, range_: str | None
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        conn, answer = self._ask(method, path, range_)
        if answer.status != 404:
            return conn, answer
        conn.close()
        # An approved video has moved to the library; the link to it stays the same. HEAD answers have no body.
        probe, answer = self._ask("GET", path, None)
        try:
            moved = json.loads(answer.read(4096)).get("library") if answer.status == 404 else None
        except (ValueError, AttributeError):
            moved = None
        finally:
            probe.close()
        return (
            self._ask(method, moved, range_) if isinstance(moved, str) and LIBRARY.fullmatch(moved) else (conn, answer)
        )

    def _ask(self, method: str, path: str, range_: str | None):
        conn = http.client.HTTPConnection(self.upstream.hostname, self.upstream.port or 80, timeout=self.timeout)
        try:
            conn.request(method, path, headers={"Range": range_} if range_ else {})
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise


def _chunks(conn: http.client.HTTPConnection, answer: http.client.HTTPResponse) -> Iterator[bytes]:
    try:
        while data := answer.read(CHUNK):
            yield data
    finally:
        answer.close()
        conn.close()


def _refuse(status: int, message: str) -> Response:
    return JSONResponse({"error": message}, status_code=status, headers={"cache-control": "no-store"})
