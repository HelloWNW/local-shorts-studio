"""Controller API with a fake browser and a fake VNC server. Synthetic cookies only."""

import asyncio
import json
import logging
import time

import pytest

pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402

from lss.sessions import crypto, store, usage  # noqa: E402
from lss.sessions.access import AccessVerifier, OneTimeTokens  # noqa: E402
from lss.sessions.web import CTL, Settings, _AccessLogger, create_app  # noqa: E402
from sessions_fixtures import NETSCAPE_X, OTHER_SECRET, TT_SESSION, X_AUTH, X_CT0, browser_jar, cdp  # noqa: E402
from sessions_jwt import AUD, TEAM, Signer  # noqa: E402

SECRETS = (X_AUTH, X_CT0, TT_SESSION, OTHER_SECRET)


class FakeBrowser:
    def __init__(self, jar=None):
        self.jar = jar if jar is not None else browser_jar()
        self.running = False
        self.started_at = None
        self.opened = []
        self.stops = 0

    async def start(self):
        self.running, self.started_at = True, time.time()

    async def stop(self):
        self.running, self.started_at = False, None
        self.stops += 1

    async def open_url(self, url):
        self.opened.append(url)

    async def get_cookies(self):
        return list(self.jar)


def settings(tmp_path, **kw):
    _, pub = crypto.generate_keypair()
    base = dict(
        auth="token",
        store_dir=tmp_path / "store",
        status_dir=tmp_path / "status",
        usage_dir=tmp_path / "usage",
        requests_dir=tmp_path / "requests",
        run_dir=tmp_path / "run",
        novnc_dir=tmp_path / "no-novnc",
        env={"SESSION_PUBLIC_KEY": pub},
    )
    base.update(kw)
    return Settings(**base)


def run(coro):
    return asyncio.run(coro)


async def _client(app):
    server = TestServer(app)
    await server.start_server(access_log_class=_AccessLogger)
    c = TestClient(server)
    await c.start_server()
    return c


def origin(c):
    return {"Origin": f"http://{c.server.host}:{c.server.port}"}


async def login(c, tokens):
    tok = tokens.path.read_text().strip()
    r = await c.get(f"/login?token={tok}", allow_redirects=False)
    assert r.status == 302
    return tok


def no_secrets(text: str):
    for s in SECRETS:
        assert s not in text


def test_token_mode_auth_and_save(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    s = settings(tmp_path)
    tokens = OneTimeTokens(s.run_dir / "login-token", session_ttl=60)
    tokens.issue()
    fb = FakeBrowser()

    async def go():
        c = await _client(create_app(s, browser=fb, tokens=tokens))
        try:
            assert (await c.get("/healthz")).status == 200
            assert (await c.get("/")).status == 401
            assert (await c.get("/api/status")).status == 401
            assert (await c.get("/static/app.js")).status == 401
            assert (await c.get("/login?token=nope", allow_redirects=False)).status == 403
            used = await login(c, tokens)
            assert (await c.get(f"/login?token={used}", allow_redirects=False)).status == 403  # one-time
            r = await c.get("/")
            assert r.status == 200 and "Save" in await r.text()
            assert "frame-ancestors 'self'" in r.headers["Content-Security-Policy"]
            # POST needs a same-origin Origin header
            assert (await c.post("/api/browser/start")).status == 403
            assert (await c.post("/api/browser/start", headers={"Origin": "https://evil.example"})).status == 403
            assert (await c.post("/api/save/x", headers=origin(c))).status == 409  # browser not running
            assert (await c.post("/api/browser/start", headers=origin(c))).status == 200
            assert (await c.post("/api/open/x", headers=origin(c))).status == 200
            assert fb.opened == ["https://x.com/i/flow/login"]
            assert (await c.post("/api/save/myspace", headers=origin(c))).status == 404
            r = await c.post("/api/save/x", headers=origin(c))
            body = await r.text()
            assert r.status == 200, body
            no_secrets(body)
            assert json.loads(body)["cookies"] == 3
            r = await c.post("/api/save/tiktok", headers=origin(c))
            assert r.status == 200
            fb.jar = [cdp("ct0", X_CT0, ".x.com")]
            r = await c.post("/api/save/x", headers=origin(c))
            body = await r.text()
            assert r.status == 422 and json.loads(body)["missing"] == ["auth_token"]
            no_secrets(body)
            r = await c.get("/api/status")
            rows = {p["platform"]: p for p in (await r.json())["platforms"]}
            assert rows["x"]["state"] == "saved" and rows["tiktok"]["state"] == "saved"
            no_secrets(await r.text())
            assert (await c.post("/api/browser/stop", headers=origin(c))).status == 200
            assert fb.stops >= 1 and not fb.running
        finally:
            await c.close()

    run(go())
    files = sorted(p.relative_to(s.store_dir).as_posix() for p in s.store_dir.rglob("*") if p.is_file())
    assert files == ["audit.log", "tiktok/meta.json", "tiktok/session.enc", "x/meta.json", "x/session.enc"]
    for p in s.store_dir.rglob("*"):
        if p.is_file():
            no_secrets(p.read_text(errors="replace"))
    audit = [json.loads(line) for line in (s.store_dir / "audit.log").read_text().splitlines()]
    assert [(a["platform"], a["ok"]) for a in audit] == [("x", True), ("tiktok", True), ("x", False)]
    no_secrets(caplog.text)
    assert "token=" not in caplog.text


def test_upload(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    s = settings(tmp_path)
    tokens = OneTimeTokens(s.run_dir / "login-token", session_ttl=60)
    tokens.issue()

    async def go():
        c = await _client(create_app(s, browser=FakeBrowser(), tokens=tokens))
        try:
            await login(c, tokens)
            h = {**origin(c), "Content-Type": "text/plain"}
            r = await c.post("/api/upload/x", data=NETSCAPE_X.encode(), headers=h)
            assert r.status == 200, await r.text()
            assert (await r.json())["cookies"] == 3
            r = await c.post("/api/upload/tiktok", data=NETSCAPE_X.encode(), headers=h)
            assert r.status == 422 and (await r.json())["error"] == "no_platform_cookies"
            no_secrets(await r.text())
            r = await c.post("/api/upload/x", data=b"\xff\xfe", headers=h)
            assert r.status == 400
            r = await c.post("/api/upload/x", data=b"#" * (300 * 1024), headers=h)
            assert r.status == 413
            assert (await c.post("/api/upload/x", data=NETSCAPE_X.encode())).status == 403  # no Origin
        finally:
            await c.close()

    run(go())
    assert (s.store_dir / "x" / "session.enc").is_file()
    no_secrets(caplog.text)


def test_access_mode_requires_valid_jwt(tmp_path):
    signer = Signer()
    s = settings(tmp_path, auth="access")
    verifier = AccessVerifier(TEAM, AUD, fetch_jwks=lambda: {"keys": [signer.jwk()]})

    async def go():
        c = await _client(create_app(s, browser=FakeBrowser(), verifier=verifier))
        try:
            assert (await c.get("/healthz")).status == 200
            assert (await c.get("/")).status == 403
            assert (await c.get("/login?token=x")).status == 403  # no token login in access mode
            bad = Signer().token(time.time())
            assert (await c.get("/", headers={"Cf-Access-Jwt-Assertion": bad})).status == 403
            good = signer.token(time.time())
            assert (await c.get("/", headers={"Cf-Access-Jwt-Assertion": good})).status == 200
            c.session.cookie_jar.update_cookies({"CF_Authorization": good})
            assert (await c.get("/api/status")).status == 200
            assert (await c.post("/api/browser/start", headers=origin(c))).status == 200
        finally:
            await c.close()

    run(go())


def test_websocket_bridge_auth_origin_and_data(tmp_path):
    async def go():
        async def echo(reader, writer):
            while data := await reader.read(1024):
                writer.write(b"vnc:" + data)
                await writer.drain()
            writer.close()

        vnc = await asyncio.start_server(echo, "127.0.0.1", 0)
        port = vnc.sockets[0].getsockname()[1]
        s = settings(tmp_path, vnc_port=port)
        tokens = OneTimeTokens(s.run_dir / "login-token", session_ttl=60)
        tokens.issue()
        fb = FakeBrowser()
        c = await _client(create_app(s, browser=fb, tokens=tokens))
        try:
            # unauthenticated
            r = await c.get("/websockify", headers=origin(c))
            assert r.status == 401
            await login(c, tokens)
            # cross-site WebSocket hijacking
            r = await c.get("/websockify", headers={"Origin": "https://evil.example"})
            assert r.status == 403
            # browser not running
            r = await c.get("/websockify", headers=origin(c))
            assert r.status == 409
            await fb.start()
            ws = await c.ws_connect("/websockify", headers=origin(c), protocols=("binary",))
            await ws.send_bytes(b"hello")
            msg = await ws.receive(timeout=5)
            assert msg.data == b"vnc:hello"
            r = await c.get("/novnc/websockify", headers={"Origin": "https://evil.example"})
            assert r.status == 403  # the alias is guarded the same way
            ws2 = await c.ws_connect("/novnc/websockify", headers=origin(c), protocols=("binary",))
            await ws2.send_bytes(b"again")
            assert (await ws2.receive(timeout=5)).data == b"vnc:again"
            await ws2.close()
            await c.post("/api/browser/stop", headers=origin(c))
            msg = await ws.receive(timeout=5)
            assert ws.closed or msg.type.name in ("CLOSE", "CLOSED", "CLOSING")
        finally:
            await c.close()
            vnc.close()

    run(go())


def test_idle_and_max_age_stop_the_browser(tmp_path):
    t = [1000.0]
    s = settings(tmp_path, idle_seconds=10, max_seconds=30)
    tokens = OneTimeTokens(s.run_dir / "login-token", session_ttl=60)
    fb = FakeBrowser()
    app = create_app(s, browser=fb, tokens=tokens, clock=lambda: t[0])
    ctl = app[CTL]

    async def go():
        await fb.start()
        fb.started_at = t[0]
        ctl.touch()
        t[0] += 5
        await ctl.enforce_limits()
        assert fb.running
        assert ctl.limits()["idle_left"] == 5
        t[0] += 6
        await ctl.enforce_limits()
        assert not fb.running  # idle
        await fb.start()
        fb.started_at = t[0]
        for _ in range(4):  # keep touching: max age still applies
            t[0] += 8
            ctl.touch()
            await ctl.enforce_limits()
        assert not fb.running

    run(go())


def test_settings_from_env():
    s = Settings.from_env({"LSS_LOGIN_AUTH": "token", "LSS_LOGIN_IDLE_SECONDS": "60"})
    assert s.auth == "token" and s.idle_seconds == 60
    with pytest.raises(ValueError):
        Settings.from_env({"LSS_LOGIN_AUTH": "none"})
    with pytest.raises(ValueError):  # access mode without config refuses to start
        create_app(Settings.from_env({}), browser=FakeBrowser())


def test_csp_hashes_novnc_inline_scripts(tmp_path):
    import base64
    import hashlib

    from lss.sessions.web import build_csp

    body = "\n  import UI from './app/ui.js';\n"
    (tmp_path / "vnc.html").write_text(f'<script src="a.js"></script><script type="module">{body}</script>')
    csp = build_csp(tmp_path)
    digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
    assert f"script-src 'self' 'sha256-{digest}';" in csp
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert "script-src 'self';" in build_csp(tmp_path / "missing")


def test_status_panel_and_check_now(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    s = settings(tmp_path)
    tokens = OneTimeTokens(s.run_dir / "login-token", session_ttl=60)
    tokens.issue()
    now = [time.time()]

    async def go():
        app = create_app(s, browser=FakeBrowser(), tokens=tokens, clock=lambda: now[0])
        c = await _client(app)
        try:
            await login(c, tokens)
            # No session yet: nothing to check. Works while the browser is stopped.
            r = await c.post("/api/check/instagram", headers=origin(c))
            assert r.status == 409 and (await r.json())["error"] == "session_missing"
            assert (await c.post("/api/check/instagram")).status == 403  # no Origin
            assert (await c.post("/api/check/myspace", headers=origin(c))).status == 404
            _, pub = crypto.generate_keypair()
            from lss.sessions.cookies import extract_platform_cookies

            ig = extract_platform_cookies(browser_jar(), "instagram")
            store.SessionStore(s.store_dir).write("instagram", ig, pub, source="browser", now=now[0] - 300)
            usage.record_use(s.usage_dir, "instagram", "expired", "login required", consumer="fetch", now=now[0] - 5)
            r = await c.post("/api/check/instagram", headers=origin(c))
            assert r.status == 202 and usage.pending_check(s.requests_dir, "instagram")
            r = await c.post("/api/check/instagram", headers=origin(c))
            assert r.status == 429 and (await r.json())["retry_after"] > 0
            r = await c.get("/api/status")
            rows = {p["platform"]: p for p in (await r.json())["platforms"]}
            ig_row = rows["instagram"]
            assert ig_row["state"] == "expired" and ig_row["last_result"] == "expired"
            assert ig_row["last_used"] and ig_row["saved_at"] and ig_row["check_requested_at"]
            assert "fetch" in ig_row["reason"]
            # The checker answered: a fresh check that says ok wins over the older rejected use.
            usage.take_requests(s.requests_dir)
            store.write_status(s.status_dir, "instagram", "ok", None, now=now[0])
            r = await c.post("/api/check/instagram", headers=origin(c))
            assert r.status == 429  # checked less than a minute ago
            rows = {p["platform"]: p for p in (await (await c.get("/api/status")).json())["platforms"]}
            assert rows["instagram"]["state"] == "ok" and rows["instagram"]["check_requested_at"] is None
            no_secrets(await (await c.get("/api/status")).text())
        finally:
            await c.close()

    run(go())
    audit = [json.loads(line) for line in (s.store_dir / "audit.log").read_text().splitlines()]
    assert ("instagram", "check_requested") in [(a["platform"], a["action"]) for a in audit]
    no_secrets(caplog.text)
