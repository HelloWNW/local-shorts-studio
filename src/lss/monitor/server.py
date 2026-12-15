"""monitor service: the pipeline monitor page on port 8097, under /monitor/ (docs/monitor.md).

Read-only, except the class editor, whose writes go to the orchestrator through lss.monitor.editor.

    GET /monitor/                 the page
    GET /monitor/editor           the class editor page
    *   /monitor/api/editor/...   the class editor's calls, passed to the orchestrator (lss.monitor.editor)
    GET /monitor/api/state        queue, stages, GPUs, server
    GET /monitor/thumbs/<id>.jpg  one frame of a job's source video
    GET /monitor/icons/<id>.svg   our own drawing, or the file of that name in the override folder
    GET /monitor/login?token=     local mode only: exchange the one-time token for a cookie
    GET /health                   the only path without sign-in

Sign-in: the Cloudflare Access JWT (LSS_MONITOR_AUTH=access, default; same application as session-login) or a
one-time token for use on the machine itself (LSS_MONITOR_AUTH=token).

    python -m lss.monitor.server
"""

from __future__ import annotations

import json
import os
import re
import sys
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from lss.config import load_config
from lss.monitor import system
from lss.monitor.collector import Collector, Thumbnails
from lss.monitor.editor import EditorProxy
from lss.monitor.jobs import Jobs
from lss.sessions.access import AccessError, AccessVerifier, OneTimeTokens

PORT = 8097
BASE = "/monitor"
STATIC = Path(__file__).with_name("static")
FILES = {
    "": "index.html",
    "monitor.css": "monitor.css",
    "monitor.js": "monitor.js",
    "editor": "editor.html",
    "editor.css": "editor.css",
    "editor.js": "editor.js",
}
EDITOR_API = "api/editor/"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".webp": "image/webp",
}
ICON = re.compile(r"^icons/([a-z0-9-]{1,32})\.svg$")
THUMB = re.compile(r"^thumbs/([A-Za-z0-9][A-Za-z0-9_-]{0,63})\.jpg$")
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "media-src 'self' blob:; "  # the editor plays clips and the voice preview (fetched, then a blob: URL)
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
ICON_CSP = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'"  # an SVG opened by itself
SESSION_COOKIE = "lss_monitor"
SESSION_SEC = 12 * 3600


class Auth:
    def __init__(self, *, verifier: AccessVerifier | None = None, tokens: OneTimeTokens | None = None):
        if bool(verifier) == bool(tokens):
            raise ValueError("exactly one of an Access verifier and a token store")
        self.verifier, self.tokens = verifier, tokens

    def allowed(self, headers) -> bool:
        return self.identity(headers) is not None

    def identity(self, headers) -> str | None:
        """Who is signed in: the Access email, "local" with a one-time token sign-in, None if nobody."""
        jar = cookies.SimpleCookie()
        try:
            jar.load(headers.get("Cookie") or "")
        except cookies.CookieError:
            pass
        if self.tokens:
            ok = SESSION_COOKIE in jar and self.tokens.valid(jar[SESSION_COOKIE].value)
            return "local" if ok else None
        token = headers.get("Cf-Access-Jwt-Assertion")
        if not token and "CF_Authorization" in jar:
            token = jar["CF_Authorization"].value
        try:
            claims = self.verifier.verify(token)
        except AccessError:
            return None
        return str(claims.get("email") or claims.get("common_name") or "unknown")[:120]


def icon_file(name: str, override: Path | None) -> Path | None:
    """The owner's own file for this icon if there is one, else the drawing in the package."""
    if override:
        for ext in (".svg", ".png", ".webp", ".jpg"):
            if (path := override / f"{name}{ext}").is_file():
                return path
    path = STATIC / "icons" / f"{name}.svg"
    return path if path.is_file() else None


def make_server(
    collector: Collector,
    auth: Auth,
    override: Path | None,
    host: str,
    port: int,
    editor: EditorProxy | None = None,
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        server_version = "lss-monitor"
        sys_version = ""
        timeout = 30

        def log_message(self, fmt, *args):  # every viewer polls; only refusals are worth a line
            pass

        def _send(self, status: int, body: bytes, ctype: str, *, csp: str = CSP, cache: str = "no-store",
                  headers: tuple = ()) -> None:  # fmt: skip
            self.send_response(status)
            for key, value in (("Content-Type", ctype), ("Content-Length", str(len(body))), *headers):
                self.send_header(key, value)
            self.send_security_headers(csp=csp, cache=cache)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_security_headers(self, *, csp: str = CSP, cache: str = "no-store") -> None:
            for key, value in (
                ("Content-Security-Policy", csp),
                ("X-Content-Type-Options", "nosniff"),
                ("Referrer-Policy", "no-referrer"),
                ("Cache-Control", cache),
            ):
                self.send_header(key, value)

        def send_refusal(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        def _json(self, status: int, obj: dict) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _file(self, path: Path | None, **kw) -> None:
            try:
                data = path.read_bytes() if path else None
            except OSError:
                data = None
            if data is None:
                return self._json(404, {"error": "not found"})
            self._send(200, data, TYPES.get(path.suffix, "application/octet-stream"), **kw)

        def _redirect(self, to: str, headers: tuple = ()) -> None:
            self._send(303, b"", "text/plain", headers=(("Location", to), *headers))

        def _signed_in(self) -> str | None:
            who = auth.identity(self.headers)
            if who is None:
                sys.stderr.write("monitor: refused a request without a valid sign-in\n")
                self._json(401 if auth.tokens else 403, {"error": "sign in first"})
            return who

        def _write(self) -> None:
            """POST, PATCH, DELETE: the class editor's only; everything else stays read-only."""
            url = urlsplit(self.path)
            path = url.path[len(BASE) + 1 :] if url.path.startswith(f"{BASE}/") else None
            if editor is None or path is None or not path.startswith(EDITOR_API):
                self.close_connection = True
                return self._json(405 if path is not None else 404, {"error": "read-only"})
            if (who := self._signed_in()) is None:
                self.close_connection = True
                return
            editor.handle(self, self.command, path[len(EDITOR_API) :], url.query, who)

        do_POST = do_PATCH = do_DELETE = _write

        def do_GET(self) -> None:  # noqa: N802
            url = urlsplit(self.path)
            if url.path == "/health":
                return self._json(200, {"status": "ok"})
            if url.path == BASE:
                return self._redirect(f"{BASE}/")
            if not url.path.startswith(f"{BASE}/"):
                return self._json(404, {"error": "not found"})
            path = url.path[len(BASE) + 1 :]
            if path == "login" and auth.tokens:
                sid = auth.tokens.redeem((parse_qs(url.query).get("token") or [""])[0])
                if not sid:
                    return self._json(403, {"error": "wrong or used token"})
                cookie = f"{SESSION_COOKIE}={sid}; Path={BASE}; HttpOnly; SameSite=Strict; Max-Age={SESSION_SEC}"
                return self._redirect(f"{BASE}/", (("Set-Cookie", cookie),))
            if (who := self._signed_in()) is None:
                return
            if path.startswith(EDITOR_API) and editor is not None:
                return editor.handle(self, "GET", path[len(EDITOR_API) :], url.query, who)
            if path == "api/state":
                return self._json(200, collector.state())
            if path in FILES:
                return self._file(STATIC / FILES[path], cache="no-cache")
            if m := ICON.match(path):
                return self._file(icon_file(m.group(1), override), csp=ICON_CSP, cache="private, max-age=3600")
            if m := THUMB.match(path):
                return self._file(collector.thumbs.path(m.group(1)), cache="private, max-age=3600")
            return self._json(404, {"error": "not found"})

        do_HEAD = do_GET

    return ThreadingHTTPServer((host, port), Handler)


def build_auth(env: dict[str, str]) -> Auth:
    mode = env.get("LSS_MONITOR_AUTH") or "access"
    if mode == "token":
        tokens = OneTimeTokens(env.get("LSS_MONITOR_TOKEN_FILE") or "/tmp/monitor-token", SESSION_SEC)
        tokens.issue()
        return Auth(tokens=tokens)
    if mode != "access":
        raise ValueError("LSS_MONITOR_AUTH must be 'access' or 'token'")
    return Auth(
        verifier=AccessVerifier(
            env.get("ACCESS_TEAM_DOMAIN", ""),
            env.get("ACCESS_AUD", ""),
            allowed_emails=env.get("ACCESS_ALLOWED_EMAILS", "").split(","),
            proxy=env.get("LSS_EGRESS_PROXY") or None,
        )
    )


def nicknames(text: str) -> dict[str, str]:
    """`gpu1=front slot,gpu3=back` -> {"gpu1": "front slot", "gpu3": "back"}."""
    pairs = (item.split("=", 1) for item in text.split(",") if "=" in item)
    return {k.strip(): v.strip()[:40] for k, v in pairs}


def main() -> None:
    env = dict(os.environ)
    jobs_dir = Path(env.get("LSS_JOBS_DIR") or "/data/jobs")
    path = env.get("LSS_CONFIG") or "/config/config.yaml"
    cfg = load_config(path) if Path(path).is_file() else None
    collector = Collector(
        Jobs(jobs_dir, system.stage_lanes(cfg)),
        system.Host(jobs_dir, int(env.get("LSS_MONITOR_DISK_FLOOR_GB") or 50)),
        Thumbnails(jobs_dir, env.get("LSS_MONITOR_CACHE") or "/tmp/thumbs"),
        cfg=cfg,
        broker_url=env.get("LSS_GPU_BROKER_URL", ""),
        nicknames=nicknames(env.get("LSS_MONITOR_GPU_NICKNAMES", "")),
    )
    override = env.get("LSS_MONITOR_ICONS_OVERRIDE") or "/icons-override"
    port = int(env.get("LSS_MONITOR_PORT") or PORT)
    auth = build_auth(env)
    editor = EditorProxy(
        env.get("LSS_ORCHESTRATOR_URL") or "http://orchestrator:8095",
        origin=env.get("LSS_MONITOR_ORIGIN") or None,
        allow_http=bool(auth.tokens),  # plain http only on the machine itself
    )
    server = make_server(collector, auth, Path(override), "0.0.0.0", port, editor)
    print(f"monitor: listening on {port}, auth: {env.get('LSS_MONITOR_AUTH') or 'access'}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
