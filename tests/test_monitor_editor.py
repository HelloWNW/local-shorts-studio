"""The class editor's proxy in the monitor: sign-in, CSRF checks, body caps, streamed uploads, the write log."""

from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lss.monitor import editor as ed
from lss.monitor.collector import Collector, Thumbnails
from lss.monitor.editor import EditorProxy, field_names
from lss.monitor.jobs import Jobs
from lss.monitor.server import Auth, make_server
from lss.sessions.access import AccessVerifier
from sessions_jwt import AUD, TEAM, Signer

NOW = 1_800_000_000
HOST = "login.example.com"
ORIGIN = f"https://{HOST}"
WAV = bytes(range(256)) * 40


class FakeOrchestrator:
    """Records what reaches it; answers JSON, or a clip with Range."""

    def __init__(self):
        self.seen: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                digest, size = hashlib.sha256(), 0
                while size < length:
                    piece = self.rfile.read(min(65536, length - size))
                    digest.update(piece)
                    size += len(piece)
                outer.seen.append({
                    "method": self.command, "path": self.path, "size": size, "sha": digest.hexdigest(),
                    "headers": dict(self.headers.items()),
                })  # fmt: skip
                if self.path.endswith(".wav"):
                    data, status, start = WAV, 200, 0
                    if rng := self.headers.get("Range"):
                        start = int(rng.split("=")[1].split("-")[0])
                        data, status = WAV[start:], 206
                    self.send_response(status)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(data)))
                    if status == 206:
                        self.send_header("Content-Range", f"bytes {start}-{len(WAV) - 1}/{len(WAV)}")
                    self.send_header("Set-Cookie", "leak=1")  # never passed on
                    self.end_headers()
                    self.wfile.write(data)
                    return
                body = json.dumps({"ok": True, "path": self.path}).encode()
                self.send_response(201 if self.command == "POST" else 200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_PATCH = do_DELETE = _answer

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"


class NoHost:
    def read(self):
        return {}


@pytest.fixture
def world(tmp_path):
    orch = FakeOrchestrator()
    signer = Signer()
    verifier = AccessVerifier(
        TEAM, AUD, fetch_jwks=lambda: {"keys": [signer.jwk()]}, allowed_emails=["owner@example.com"],
        clock=lambda: NOW,
    )  # fmt: skip
    logs: list[dict] = []
    proxy = EditorProxy(orch.url, log=logs.append)
    (tmp_path / "jobs").mkdir()
    collector = Collector(
        Jobs(tmp_path / "jobs", []), NoHost(), Thumbnails(tmp_path / "jobs", tmp_path / "cache"), smi=lambda: ""
    )
    server = make_server(collector, Auth(verifier=verifier), None, "127.0.0.1", 0, proxy)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    class World:
        port = server.server_address[1]
        jwt = signer.token(NOW)

        def call(self, method, path, body=None, headers=None, jwt=True):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            h = {"Host": HOST}
            if jwt:
                h["Cf-Access-Jwt-Assertion"] = jwt if isinstance(jwt, str) else self.jwt
            h.update(headers or {})
            conn.request(method, path, body, h)
            r = conn.getresponse()
            out = r.status, dict(r.headers.items()), r.read()
            conn.close()
            return out

        def write(self, method, path, body=b"{}", ctype="application/json", headers=None, **more):
            h = {"Origin": ORIGIN, "X-LSS-Editor": "1", "Content-Type": ctype, **(headers or {})}
            return self.call(method, path, body, {k: v for k, v in h.items() if v is not None}, **more)

    w = World()
    w.orch, w.logs, w.signer, w.proxy = orch, logs, signer, proxy
    yield w
    server.shutdown()
    server.server_close()
    orch.server.shutdown()
    orch.server.server_close()


API = "/monitor/api/editor"


def test_sign_in_is_checked_on_every_request_including_writes(world):
    wrong = world.signer.token(NOW, email="someone@example.com")
    for jwt in (False, "a.b.c", wrong):
        assert world.call("GET", f"{API}/classes", jwt=jwt)[0] == 403
        assert world.write("PATCH", f"{API}/classes/cats", jwt=jwt)[0] == 403
        assert world.write("POST", f"{API}/tts/preview", jwt=jwt)[0] == 403
    assert world.orch.seen == []
    assert world.call("GET", f"{API}/classes")[0] == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": None},
        {"Origin": "https://evil.example"},
        {"Origin": f"http://{HOST}"},  # plain http only on the machine itself
        {"Sec-Fetch-Site": "cross-site"},
        {"X-LSS-Editor": None},
        {"X-LSS-Editor": "0"},
        {"Content-Type": "text/plain"},
        {"Content-Type": "application/x-www-form-urlencoded"},
    ],
)
def test_writes_from_anywhere_but_the_page_are_refused(world, headers):
    status, _, _ = world.write("PATCH", f"{API}/classes/cats", b'{"name": "x"}', headers=headers)
    assert status in (403, 415)
    assert world.orch.seen == []
    assert world.logs[-1]["status"] == status and "refused" in world.logs[-1]


def test_a_write_passes_and_is_logged_with_field_names_only(world):
    body = json.dumps({"edit": {"subtitles": {"primary": "#FF00AA"}, "voice": {"ja": {"speed": 1.3}}}}).encode()
    status, headers, answer = world.write("PATCH", f"{API}/classes/cats", body)
    assert status == 200 and json.loads(answer)["path"] == "/classes/cats"
    seen = world.orch.seen[-1]
    assert (seen["method"], seen["size"]) == ("PATCH", len(body))
    assert "Cf-Access-Jwt-Assertion" not in seen["headers"] and "Origin" not in seen["headers"]
    line = world.logs[-1]
    assert line["who"] == "owner@example.com" and line["status"] == 200 and line["path"] == "classes/cats"
    assert line["fields"] == ["edit.subtitles.primary", "edit.voice.ja.speed"]
    assert "#FF00AA" not in json.dumps(world.logs)
    assert "media-src 'self' blob:" in headers["Content-Security-Policy"]


def test_the_write_is_logged_before_the_answer_reaches_the_page(world):
    """The line was written after the answer had been streamed, so a reader could miss it (a flaky test)."""
    fast = world.logs.append
    world.proxy.log = lambda line: (time.sleep(0.2), fast(line))
    assert world.write("PATCH", f"{API}/classes/cats", b'{"name": "x"}')[0] == 200
    assert world.logs and world.logs[-1]["fields"] == ["name"]


def test_the_preview_text_is_not_logged(world):
    body = json.dumps({"lang": "ja", "voice": {"voice_caption": "v"}, "text": "a private line"}).encode()
    assert world.write("POST", f"{API}/tts/preview", body)[0] == 201
    assert "a private line" not in json.dumps(world.logs)


def test_only_known_routes_and_parameters_reach_the_orchestrator(world):
    for method, path in [
        ("GET", f"{API}/jobs"),
        ("GET", f"{API}/classes/Cats"),
        ("POST", f"{API}/jobs"),
        ("DELETE", f"{API}/classes/cats"),
        ("GET", f"{API}/sounds/sfx/../../jobs"),
        ("GET", f"{API}/sounds?kind=sfx&x=1"),
        ("GET", f"{API}/sounds?kind=video"),
        ("GET", f"{API}/classes/cats/sample.jpg?job=../x"),
    ]:
        assert world.write(method, path)[0] in (400, 404), path
    assert world.orch.seen == []
    assert world.write("POST", "/monitor/api/state")[0] == 405  # the rest stays read-only
    assert world.call("GET", f"{API}/sounds?kind=bgm")[0] == 200
    assert world.call("GET", f"{API}/classes/cats/sample.jpg?job=abc123")[0] == 200
    assert [s["path"] for s in world.orch.seen] == ["/sounds?kind=bgm", "/classes/cats/sample.jpg?job=abc123"]


def test_body_caps(world, monkeypatch):
    big = b'{"a": "' + b"x" * (64 * 1024) + b'"}'
    assert world.write("PATCH", f"{API}/classes/cats", big)[0] == 413
    assert world.write("POST", f"{API}/classes", b"[1]")[0] == 400
    assert world.write("POST", f"{API}/classes", b"{nope")[0] == 400
    monkeypatch.setitem(ed.UPLOAD_MAX, "sfx", 1000)
    clip = b"\0" * 1001
    path = f"{API}/sounds/sfx/surprise/clips?name=Boom"
    assert world.write("POST", path, clip, "application/octet-stream")[0] == 413
    assert world.write("POST", path, clip, "application/json")[0] == 415
    assert world.write("POST", f"{API}/sounds/sfx/surprise/clips", b"\0", "application/octet-stream")[0] == 400
    assert world.orch.seen == []


def test_an_upload_is_streamed_through_whole(world, monkeypatch):
    pieces = []
    real_send = http.client.HTTPConnection.send

    orch_port = world.orch.server.server_address[1]

    def send(self, data):
        if self.port == orch_port:
            pieces.append(len(data))
        return real_send(self, data)

    monkeypatch.setattr(http.client.HTTPConnection, "send", send)
    clip = bytes(range(256)) * 4096 * 3  # 3 MB: too large for an effect clip, fine for music
    path = f"{API}/sounds/bgm/calm/clips?name=Rain%20loop"
    status, _, _ = world.write("POST", path, clip, "application/octet-stream")
    assert status == 201
    seen = world.orch.seen[-1]
    assert seen["path"] == "/sounds/bgm/calm/clips?name=Rain+loop"
    assert seen["size"] == len(clip) and seen["sha"] == hashlib.sha256(clip).hexdigest()
    assert seen["headers"]["Content-Type"] == "application/octet-stream"
    assert world.logs[-1]["bytes"] == len(clip)
    assert max(pieces) <= ed.CHUNK  # the proxy never sends the whole clip at once
    # refused from the headers alone: the body is never read
    conn = http.client.HTTPConnection("127.0.0.1", world.port, timeout=10)
    conn.putrequest("POST", f"{API}/sounds/sfx/pop/clips?name=x", skip_host=True)
    for k, v in {"Host": HOST, "Cf-Access-Jwt-Assertion": world.jwt, "Origin": ORIGIN, "X-LSS-Editor": "1",
                 "Content-Type": "application/octet-stream", "Content-Length": str(len(clip))}.items():  # fmt: skip
        conn.putheader(k, v)
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()


def test_clips_play_with_range_and_only_safe_headers_come_back(world):
    status, headers, data = world.call("GET", f"{API}/sounds/sfx/pop/clips/pop.wav", headers={"Range": "bytes=100-"})
    assert status == 206 and data == WAV[100:] and headers["Content-Range"].startswith("bytes 100-")
    assert "Set-Cookie" not in headers and headers["X-Content-Type-Options"] == "nosniff"
    assert world.logs == []  # reads are not logged


def test_orchestrator_down_is_a_502(world):
    world.orch.server.shutdown()
    world.orch.server.server_close()
    assert world.write("PATCH", f"{API}/classes/cats", b'{"name": "x"}')[0] == 502


def test_field_names():
    assert field_names({"a": {"b": 1, "c": {"d": [1]}}, "e": None}) == ["a.b", "a.c.d", "e"]
    assert field_names({}) == []


def test_the_editor_page_is_served(world):
    status, _, body = world.call("GET", "/monitor/editor")
    assert status == 200 and b"editor.js" in body
    for name in ("editor.js", "editor.css"):
        assert world.call("GET", f"/monitor/{name}")[0] == 200
