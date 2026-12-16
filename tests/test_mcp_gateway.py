"""MCP gateway: authentication with locally signed Access JWTs, and the tools against a fake orchestrator."""

import threading
import time

import pytest
from starlette.testclient import TestClient

from lss.mcp_gateway.auth import Authenticator, ConfigError
from lss.mcp_gateway.server import orchestrator_client
from lss.mcp_gateway.service import build_app, main, parse_origins
from lss.orchestrator.http import make_server
from lss.sessions.access import AccessVerifier
from mcp_fake_orchestrator import JOB_ID, FakeOrchestrator
from sessions_jwt import AUD, EMAIL, TEAM, Signer

TOKEN = "t" * 40
PUBLIC = "mcp.example.com"
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest.fixture(scope="module")
def signer():
    return Signer()


@pytest.fixture
def auth(signer):
    verifier = AccessVerifier(TEAM, AUD, fetch_jwks=lambda: {"keys": [signer.jwk()]}, allowed_emails=[EMAIL])
    return Authenticator(verifier)


@pytest.fixture
def fake():
    return FakeOrchestrator()


@pytest.fixture
def client(auth, fake):
    server = make_server("fake", fake.route, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    app = build_app(auth, orchestrator_client(f"http://127.0.0.1:{server.server_address[1]}"), PUBLIC)
    with TestClient(app, base_url=f"https://{PUBLIC}") as c:
        yield c
    server.shutdown()
    server.server_close()


def rpc(client, method, params=None, *, token=None, headers=None):
    sent = {**HEADERS, **(headers or {})}
    if token:
        sent["Cf-Access-Jwt-Assertion"] = token
    return client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}, headers=sent)


def call_tool(client, signer, name, args=None):
    r = rpc(client, "tools/call", {"name": name, "arguments": args or {}}, token=signer.token(time.time()))
    assert r.status_code == 200, r.text
    return r.json()["result"]


# ---------- authentication ----------
def test_accepts_a_valid_access_token(client, signer):
    r = rpc(client, "tools/list", token=signer.token(time.time()))
    assert r.status_code == 200
    names = {t["name"] for t in r.json()["result"]["tools"]}
    assert names == {
        "submit_job", "get_status", "get_result", "cancel_job", "list_options",
        "list_classes", "get_class", "add_class", "update_class",
        "list_reviews", "approve_video", "reject_video", "ack_delivery", "list_held", "rerun_job", "get_system_status",
    }  # fmt: skip
    destructive = {t["name"] for t in r.json()["result"]["tools"] if t["annotations"].get("destructiveHint")}
    assert destructive == {"cancel_job", "approve_video"}


@pytest.mark.parametrize(
    "claims",
    [
        {"aud": ["another-app"]},
        {"iss": "https://other.cloudflareaccess.com"},
        {"exp": 1},
        {"email": "someone@example.com"},
    ],
    ids=["audience", "issuer", "expired", "email"],
)
def test_rejects_wrong_claims(client, signer, fake, claims):
    r = rpc(client, "tools/list", token=signer.token(time.time(), **claims))
    assert r.status_code == 401 and r.json() == {"error": "unauthorized"}
    assert not fake.calls


def test_rejects_missing_forged_and_unsigned_tokens(client, signer):
    assert rpc(client, "tools/list").status_code == 401
    forged = Signer(kid=signer.kid).token(time.time())  # same key id, another key
    assert rpc(client, "tools/list", token=forged).status_code == 401
    head, body, _ = signer.token(time.time()).split(".")
    assert rpc(client, "tools/list", token=f"{head}.{body}.").status_code == 401
    assert client.get("/mcp").status_code == 401
    assert client.get("/anything").status_code == 401


def test_bearer_header_is_ignored_unless_configured(client):
    assert rpc(client, "tools/list", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 401


def test_bearer_fallback():
    app = build_app(Authenticator(bearer_token=TOKEN), lambda *a: {}, None)
    with TestClient(app, base_url="http://localhost:8096") as c:
        assert rpc(c, "tools/list", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200
        assert rpc(c, "tools/list", headers={"Authorization": f"Bearer {TOKEN}x"}).status_code == 401
        assert rpc(c, "tools/list").status_code == 401


def test_health_needs_no_token_and_says_nothing_else(client):
    r = client.get("/health")
    assert (r.status_code, r.json()) == (200, {"status": "ok"})


def test_foreign_host_and_origin_are_refused(client, signer):
    token = signer.token(time.time())
    assert rpc(client, "tools/list", token=token, headers={"Host": "evil.example"}).status_code == 421
    assert rpc(client, "tools/list", token=token, headers={"Origin": "https://evil.example"}).status_code == 403
    assert rpc(client, "tools/list", token=token, headers={"Origin": "https://claude.ai"}).status_code == 200


def test_extra_origins_are_allowed(auth, signer):
    app = build_app(auth, lambda *a: {}, PUBLIC, parse_origins(" https://agent.example , "))
    with TestClient(app, base_url=f"https://{PUBLIC}") as c:
        token = signer.token(time.time())
        assert rpc(c, "tools/list", token=token, headers={"Origin": "https://agent.example"}).status_code == 200
        assert rpc(c, "tools/list", token=token, headers={"Origin": "https://evil.example"}).status_code == 403


@pytest.mark.parametrize("bad", ["http://agent.example", "https://*.example", "https://agent.example/path"])
def test_bad_extra_origins_are_refused(bad):
    with pytest.raises(ValueError):
        parse_origins(bad)


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"MCP_BEARER_TOKEN": "short"},
        {"ACCESS_TEAM_DOMAIN": TEAM, "MCP_ACCESS_AUD": AUD},  # no email allowlist
        {"MCP_ACCESS_AUD": AUD, "MCP_ALLOWED_EMAILS": EMAIL, "MCP_BEARER_TOKEN": TOKEN},  # half-set Access
    ],
)
def test_refuses_to_start_without_complete_authentication(env):
    with pytest.raises(ConfigError):
        Authenticator.from_env(env)


def test_main_exits_without_authentication(monkeypatch):
    for k in ("ACCESS_TEAM_DOMAIN", "MCP_ACCESS_AUD", "MCP_BEARER_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    assert main([]) == 2


def test_from_env_modes():
    env = {"ACCESS_TEAM_DOMAIN": TEAM, "MCP_ACCESS_AUD": AUD, "MCP_ALLOWED_EMAILS": EMAIL}
    assert Authenticator.from_env(env).modes == ["access"]
    assert Authenticator.from_env({"MCP_BEARER_TOKEN": TOKEN}).modes == ["bearer"]


# ---------- tools ----------
def test_submit_job_sends_the_request(client, signer, fake):
    args = {"url": "https://video.example/1", "rights_confirmed": True, "target_lang": "en", "sfx": {"max": 2}}
    args["voiceover"] = "once"
    out = call_tool(client, signer, "submit_job", args)
    assert out["structuredContent"] == {"job_id": JOB_ID, "status": "queued"}
    method, path, body = fake.calls[-1]
    assert (method, path) == ("POST", "/jobs")
    assert body["rights_confirmed"] is True and body["target_lang"] == "en" and body["sfx"] == {"max": 2}
    assert body["voiceover"] == "once"
    assert "captions" not in body and "focus" not in body


def test_submit_job_requires_confirmed_rights(client, signer, fake):
    out = call_tool(client, signer, "submit_job", {"url": "https://video.example/1", "rights_confirmed": False})
    assert out["isError"] and "rights_confirmed" in out["content"][0]["text"]
    assert not fake.calls


def test_status_result_cancel_options(client, signer, fake):
    assert call_tool(client, signer, "get_status", {"job_id": JOB_ID})["structuredContent"]["stage"] == "asr"
    result = call_tool(client, signer, "get_result", {"job_id": JOB_ID})["structuredContent"]
    assert result["clips"][0]["file"] == "out/final.mp4" and "YouTube upload is a mock" in result["notes"]
    assert call_tool(client, signer, "cancel_job", {"job_id": JOB_ID})["structuredContent"]["status"] == "cancelled"
    assert fake.calls[-1][:2] == ("POST", f"/jobs/{JOB_ID}/cancel")
    options = call_tool(client, signer, "list_options")["structuredContent"]
    assert options["target_langs"] == ["ja", "en"] and "sfx_tags" not in options
    assert options["sounds"] == {
        "sfx": [{"id": "pop", "name": "Pop", "description": "appears", "builtin": True, "clips": ["pop"]}], "bgm": []
    }  # fmt: skip
    assert options["edit_options"]["effects"]["cut"] == ["none", "flash"]


def test_status_of_a_failed_quality_check_links_the_video(client, signer, fake):
    fake.error = {"code": "qa_failed", "message": "quality check failed"}
    out = call_tool(client, signer, "get_status", {"job_id": JOB_ID})["structuredContent"]
    assert out["status"] == "failed" and "video_url" in out


def test_orchestrator_errors_reach_the_model(client, signer, fake):
    fake.done = False
    out = call_tool(client, signer, "get_result", {"job_id": JOB_ID})
    assert out["isError"] and "not_ready: job is running" in out["content"][0]["text"]


@pytest.mark.parametrize("job_id", ["../options", "a/b", "", "x" * 65])
def test_job_id_cannot_reach_other_paths(client, signer, fake, job_id):
    assert call_tool(client, signer, "get_status", {"job_id": job_id})["isError"]
    assert not fake.calls


def test_unreachable_orchestrator_does_not_leak_addresses(signer, auth):
    app = build_app(auth, orchestrator_client("http://127.0.0.1:1"), PUBLIC)
    with TestClient(app, base_url=f"https://{PUBLIC}") as c:
        out = call_tool(c, signer, "list_options")
    assert out["isError"]
    text = out["content"][0]["text"]
    assert "not answering" in text and "127.0.0.1" not in text
