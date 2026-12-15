"""session-login controller: page, API, noVNC WebSocket bridge, idle wipe. Runs as `python3 -m lss.sessions.web`.

Every route except /healthz needs auth: the Cloudflare Access JWT (LSS_LOGIN_AUTH=access, default) or a
one-time-token session (LSS_LOGIN_AUTH=token, local dev). POSTs and the WebSocket also need a same-origin
`Origin`. Cookie values never leave this process except sealed into the store.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web
from aiohttp.abc import AbstractAccessLogger

from lss.sessions import crypto, redact, store, usage
from lss.sessions.access import AccessError, AccessVerifier, OneTimeTokens
from lss.sessions.browser import BrowserConfig, LocalBrowser, wipe_profiles
from lss.sessions.cookies import MAX_COOKIES_TXT_BYTES, CookieError, extract_platform_cookies, parse_netscape
from lss.sessions.platforms import PLATFORMS

log = logging.getLogger("lss.session-login")
STATIC_DIR = Path(__file__).with_name("static")
SESSION_COOKIE = "lss_login"
CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'{hashes}; "
    "connect-src 'self'; frame-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'self'; "
    "object-src 'none'"
)
_INLINE_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.S | re.I)


def inline_script_hashes(html_file: Path) -> list[str]:
    """CSP hashes for the inline scripts of noVNC's vnc.html, so no 'unsafe-inline' is needed."""
    try:
        text = html_file.read_text(encoding="utf-8")
    except OSError:
        return []
    return [
        "'sha256-" + base64.b64encode(hashlib.sha256(m.group(1).encode("utf-8")).digest()).decode() + "'"
        for m in _INLINE_SCRIPT.finditer(text)
    ]


def build_csp(novnc_dir: Path) -> str:
    hashes = inline_script_hashes(novnc_dir / "vnc.html")
    return CSP.format(hashes="".join(" " + h for h in hashes))


@dataclass
class Settings:
    auth: str = "access"
    team_domain: str = ""
    aud: str = ""
    allowed_emails: tuple[str, ...] = ()
    public_host: str = ""  # e.g. login.example.com, accepted as Origin in addition to Host
    idle_seconds: float = 600
    max_seconds: float = 1800
    store_dir: Path = Path(store.DEFAULT_STORE)
    status_dir: Path = Path(store.DEFAULT_STATUS)
    usage_dir: Path = Path(usage.DEFAULT_USAGE)  # consumers' last use (read-only here)
    requests_dir: Path = Path(usage.DEFAULT_REQUESTS)  # "check now" requests for the checker
    run_dir: Path = Path("/run/lss")
    proxy: str = "http://egress-proxy:3128"
    novnc_dir: Path = Path("/usr/share/novnc")
    vnc_host: str = "127.0.0.1"
    vnc_port: int = 5901
    host: str = "0.0.0.0"
    port: int = 8080
    env: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = dict(os.environ if env is None else env)
        auth = env.get("LSS_LOGIN_AUTH", "access").strip().lower()
        if auth not in ("access", "token"):
            raise ValueError("LSS_LOGIN_AUTH must be 'access' or 'token'")
        return cls(
            auth=auth,
            team_domain=env.get("ACCESS_TEAM_DOMAIN", ""),
            aud=env.get("ACCESS_AUD", ""),
            allowed_emails=tuple(e for e in env.get("ACCESS_ALLOWED_EMAILS", "").split(",") if e.strip()),
            public_host=env.get("LSS_LOGIN_PUBLIC_HOST", ""),
            idle_seconds=float(env.get("LSS_LOGIN_IDLE_SECONDS", 600)),
            max_seconds=float(env.get("LSS_LOGIN_MAX_SECONDS", 1800)),
            store_dir=store.store_root(env),
            status_dir=store.status_root(env),
            usage_dir=usage.usage_root(env),
            requests_dir=usage.requests_root(env),
            run_dir=Path(env.get("LSS_RUN_DIR", "/run/lss")),
            proxy=env.get("LSS_EGRESS_PROXY", "http://egress-proxy:3128"),
            novnc_dir=Path(env.get("LSS_NOVNC_DIR", "/usr/share/novnc")),
            port=int(env.get("LSS_LOGIN_PORT", 8080)),
            env=env,
        )


class Controller:
    def __init__(
        self,
        settings: Settings,
        browser,
        verifier: AccessVerifier | None,
        tokens: OneTimeTokens | None,
        redactor: redact.Redactor,
        clock: Callable[[], float] = time.time,
    ):
        self.s = settings
        self.browser = browser
        self.verifier = verifier
        self.tokens = tokens
        self.redactor = redactor
        self.clock = clock
        self.last_activity = clock()
        self.sockets: set[web.WebSocketResponse] = set()
        self.store = store.SessionStore(settings.store_dir)

    def touch(self) -> None:
        self.last_activity = self.clock()

    def limits(self) -> dict:
        if not self.browser.running:
            return {"running": False}
        now = self.clock()
        started = self.browser.started_at or now
        return {
            "running": True,
            "idle_left": max(0, int(self.s.idle_seconds - (now - self.last_activity))),
            "max_left": max(0, int(self.s.max_seconds - (now - started))),
        }

    async def stop_browser(self, why: str) -> None:
        for ws in list(self.sockets):
            with contextlib.suppress(Exception):
                await ws.close()
        self.sockets.clear()
        if self.browser.running or getattr(self.browser, "profile", None):
            log.info("stopping browser and wiping profile (%s)", why)
        await self.browser.stop()

    async def enforce_limits(self) -> None:
        if not self.browser.running:
            return
        lim = self.limits()
        if lim["idle_left"] <= 0:
            await self.stop_browser("idle timeout")
        elif lim["max_left"] <= 0:
            await self.stop_browser("maximum session age")


CTL = web.AppKey("ctl", Controller)
CSP_KEY = web.AppKey("csp", str)


def _json(data: dict, status: int = 200) -> web.Response:
    return web.json_response(data, status=status, headers={"Cache-Control": "no-store"})


def _origin_ok(request: web.Request, s: Settings) -> bool:
    origin = request.headers.get("Origin")
    if not origin:
        return False
    netloc = urlsplit(origin).netloc.lower()
    allowed = {request.host.lower()}
    if s.public_host:
        allowed.add(s.public_host.lower())
    return netloc in allowed


def _secure(request: web.Request) -> bool:
    return request.secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https"


def _ctl(request: web.Request) -> Controller:
    return request.app[CTL]


@web.middleware
async def guard(request: web.Request, handler):
    ctl = _ctl(request)
    s = ctl.s
    if request.path == "/healthz":
        return await handler(request)
    if request.method not in ("GET", "HEAD") or request.path.endswith("/websockify"):
        if not _origin_ok(request, s):
            return _json({"error": "bad_origin"}, 403)
    if s.auth == "token":
        if request.path == "/login":
            return await handler(request)
        if not ctl.tokens.valid(request.cookies.get(SESSION_COOKIE)):
            return web.Response(status=401, text="Not signed in. Open the one-time login URL.\n")
    else:
        token = request.headers.get("Cf-Access-Jwt-Assertion") or request.cookies.get("CF_Authorization")
        try:
            await asyncio.get_running_loop().run_in_executor(None, ctl.verifier.verify, token)
        except AccessError:
            return web.Response(status=403, text="Forbidden.\n")
    resp = await handler(request)
    if not isinstance(resp, web.WebSocketResponse):
        resp.headers.setdefault("Content-Security-Policy", request.app[CSP_KEY])
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "no-referrer")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        resp.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        resp.headers.setdefault("Cache-Control", "no-store")
    return resp


async def healthz(request: web.Request) -> web.Response:
    return web.Response(text="ok\n")


async def login(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    sid = ctl.tokens.redeem(request.query.get("token"))
    if not sid:
        return web.Response(status=403, text="Invalid or used token.\n")
    resp = web.HTTPFound("/")
    resp.set_cookie(
        SESSION_COOKIE,
        sid,
        max_age=int(ctl.s.max_seconds),
        httponly=True,
        samesite="Strict",
        secure=_secure(request),
        path="/",
    )
    raise resp


async def index(request: web.Request) -> web.FileResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


def _platform(request: web.Request) -> str:
    name = request.match_info["platform"]
    if name not in PLATFORMS:
        raise web.HTTPNotFound(text="unknown platform\n")
    return name


async def status(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    rows = store.combined_status(ctl.s.store_dir, ctl.s.status_dir, usage_dir=ctl.s.usage_dir)
    for row in rows:  # times and states only; never a cookie name or value
        pending = usage.pending_check(ctl.s.requests_dir, row["platform"])
        row["check_requested_at"] = pending.get("requested_at") if pending else None
    return _json({"browser": ctl.limits(), "platforms": rows})


async def check_now(request: web.Request) -> web.Response:
    """Ask the checker (`lss sessions check --watch`) to probe one platform now. It holds the private key;
    this process does not. At most one request a minute per platform."""
    ctl = _ctl(request)
    name = _platform(request)
    ctl.touch()
    if not ctl.store.exists(name):
        return _json({"error": "session_missing", "message": "save a session first"}, 409)
    last = store.read_status(ctl.s.status_dir, name) or {}
    checked = store.parse_iso(last.get("checked_at"))
    now = ctl.clock()
    if checked is not None and 0 <= now - checked < usage.MIN_CHECK_INTERVAL:
        return _json({"error": "too_soon", "retry_after": int(usage.MIN_CHECK_INTERVAL - (now - checked)) + 1}, 429)
    try:
        accepted, wait = usage.request_check(ctl.s.requests_dir, name, now=now)
    except OSError as e:
        log.error("check request failed (%s)", type(e).__name__)
        return _json({"error": "checker_unavailable"}, 503)
    if not accepted:
        return _json({"error": "too_soon", "retry_after": int(wait) + 1}, 429)
    store.audit(ctl.s.store_dir, name, "check_requested", True)
    return _json({"requested": name}, 202)


async def activity(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    ctl.touch()
    return _json({"browser": ctl.limits()})


async def browser_start(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    ctl.touch()
    try:
        await ctl.browser.start()
    except Exception as e:  # noqa: BLE001
        log.error("browser failed to start (%s)", type(e).__name__)
        await ctl.stop_browser("start failed")
        return _json({"error": "browser_start_failed"}, 500)
    return _json({"browser": ctl.limits()})


async def browser_stop(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    await ctl.stop_browser("stopped by user")
    return _json({"browser": ctl.limits()})


async def open_platform(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    name = _platform(request)
    ctl.touch()
    if not ctl.browser.running:
        return _json({"error": "browser_not_running"}, 409)
    await ctl.browser.open_url(PLATFORMS[name].login_url)
    return _json({"opened": name})


def _seal_and_write(ctl: Controller, name: str, cookies, source: str) -> web.Response:
    for c in cookies:
        ctl.redactor.add(c.value)
    pub = crypto.public_key_for(name, ctl.s.env)
    if not pub:
        store.audit(ctl.s.store_dir, name, source, False)
        return _json({"error": "no_public_key", "message": "SESSION_PUBLIC_KEY is not set"}, 500)
    saved = ctl.store.write(name, cookies, pub, source=source)
    store.audit(ctl.s.store_dir, name, source, True)
    log.info("%s session saved (%s, %d cookies)", name, source, saved.cookie_count)
    return _json({"saved": True, "platform": name, "cookies": saved.cookie_count, "saved_at": saved.saved_at})


async def save(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    name = _platform(request)
    ctl.touch()
    if not ctl.browser.running:
        return _json({"error": "browser_not_running"}, 409)
    raw = await ctl.browser.get_cookies()
    for c in raw:
        ctl.redactor.add(str(c.get("value", "")))
    try:
        cookies = extract_platform_cookies(raw, name)
    except CookieError as e:
        store.audit(ctl.s.store_dir, name, "browser", False)
        return _json({"error": e.code, "message": str(e), "missing": e.missing}, 422)
    return _seal_and_write(ctl, name, cookies, "browser")


async def upload(request: web.Request) -> web.Response:
    ctl = _ctl(request)
    name = _platform(request)
    ctl.touch()
    body = await request.read()
    if len(body) > MAX_COOKIES_TXT_BYTES:
        return _json({"error": "too_large"}, 413)
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        store.audit(ctl.s.store_dir, name, "upload", False)
        return _json({"error": "bad_format", "message": "cookies.txt must be UTF-8 text"}, 400)
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) == 7:
            ctl.redactor.add(parts[6])
    try:
        parsed = parse_netscape(text, name)
    except CookieError as e:
        store.audit(ctl.s.store_dir, name, "upload", False)
        return _json({"error": e.code, "message": str(e), "missing": e.missing}, 422)
    resp = _seal_and_write(ctl, name, parsed.cookies, "upload")
    return resp


async def websockify(request: web.Request) -> web.StreamResponse:
    ctl = _ctl(request)
    if not ctl.browser.running:
        return _json({"error": "browser_not_running"}, 409)
    try:
        reader, writer = await asyncio.open_connection(ctl.s.vnc_host, ctl.s.vnc_port)
    except OSError:
        return _json({"error": "vnc_unavailable"}, 503)
    ws = web.WebSocketResponse(protocols=("binary",), max_msg_size=8 * 1024 * 1024, heartbeat=30)
    await ws.prepare(request)
    ctl.sockets.add(ws)
    ctl.touch()

    async def to_vnc() -> None:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                writer.write(msg.data)
                await writer.drain()
            elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                break

    async def to_ws() -> None:
        while data := await reader.read(65536):
            await ws.send_bytes(data)

    tasks = [asyncio.create_task(to_vnc()), asyncio.create_task(to_ws())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for t in tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            writer.close()
        ctl.sockets.discard(ws)
        await ws.close()
    return ws


class _AccessLogger(AbstractAccessLogger):
    """Method, path without query (the one-time token is in the query), status."""

    def log(self, request, response, time):  # noqa: A002
        self.logger.info("%s %s %s", request.method, request.path, response.status)


def create_app(
    settings: Settings,
    browser=None,
    verifier: AccessVerifier | None = None,
    tokens: OneTimeTokens | None = None,
    redactor: redact.Redactor | None = None,
    clock: Callable[[], float] = time.time,
    tick_seconds: float = 2.0,
) -> web.Application:
    if settings.auth == "access" and verifier is None:
        verifier = AccessVerifier(
            settings.team_domain, settings.aud, allowed_emails=settings.allowed_emails, proxy=settings.proxy
        )
    if settings.auth == "token" and tokens is None:
        tokens = OneTimeTokens(settings.run_dir / "login-token", session_ttl=settings.max_seconds)
        tokens.issue()
    if browser is None:
        browser = LocalBrowser(
            BrowserConfig(proxy=settings.proxy, profile_root=settings.run_dir / "browser", vnc_port=settings.vnc_port)
        )
    ctl = Controller(settings, browser, verifier, tokens, redactor or redact.Redactor(), clock)
    app = web.Application(middlewares=[guard], client_max_size=MAX_COOKIES_TXT_BYTES + 4096)
    app[CTL] = ctl
    app[CSP_KEY] = build_csp(settings.novnc_dir)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/login", login)
    app.router.add_get("/", index)
    app.router.add_get("/websockify", websockify)
    app.router.add_get("/novnc/websockify", websockify)  # noVNC resolves `path` relative to vnc.html
    app.router.add_get("/api/status", status)
    app.router.add_post("/api/activity", activity)
    app.router.add_post("/api/browser/start", browser_start)
    app.router.add_post("/api/browser/stop", browser_stop)
    app.router.add_post("/api/open/{platform}", open_platform)
    app.router.add_post("/api/save/{platform}", save)
    app.router.add_post("/api/upload/{platform}", upload)
    app.router.add_post("/api/check/{platform}", check_now)
    app.router.add_static("/static", STATIC_DIR)
    if settings.novnc_dir.is_dir():
        app.router.add_static("/novnc", settings.novnc_dir, follow_symlinks=True)

    async def ticker(app: web.Application):
        async def loop() -> None:
            while True:
                await asyncio.sleep(tick_seconds)
                with contextlib.suppress(Exception):
                    await ctl.enforce_limits()

        task = asyncio.create_task(loop())
        yield
        task.cancel()
        await ctl.stop_browser("shutdown")

    app.cleanup_ctx.append(ticker)
    return app


def main() -> None:
    redactor = redact.install()
    settings = Settings.from_env()
    if not any(crypto.public_key_for(p, settings.env) for p in PLATFORMS):
        log.warning("no SESSION_PUBLIC_KEY: saving sessions will fail until it is set")
    wipe_profiles(settings.run_dir / "browser")
    (settings.run_dir / "home").mkdir(parents=True, exist_ok=True)
    app = create_app(settings, redactor=redactor)
    log.info("session-login listening on :%d (auth=%s)", settings.port, settings.auth)
    web.run_app(
        app, host=settings.host, port=settings.port, access_log_class=_AccessLogger, print=None, handle_signals=True
    )


if __name__ == "__main__":
    main()
