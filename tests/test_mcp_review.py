"""Gateway: class and review tools, and the signed media links streamed from a real orchestrator route."""

import json
import threading

import pytest
from starlette.testclient import TestClient

from lss.mcp_gateway.auth import Authenticator
from lss.mcp_gateway.media import MediaApp, MediaLinks
from lss.mcp_gateway.server import orchestrator_client
from lss.mcp_gateway.service import build_app, from_env, page_links
from lss.orchestrator.http import FileReply, make_server

TOKEN, KEY, HOST = "t" * 40, "k" * 32, "mcp.example.com"
VIDEO = bytes(range(200)) * 5
AUTH = {"Authorization": f"Bearer {TOKEN}", "Accept": "application/json, text/event-stream"}


class Upstream:
    def __init__(self, tmp_path):
        self.calls, self.answers = [], {}
        self.file = tmp_path / "v.mp4"
        self.file.write_bytes(VIDEO)
        self.moved = False

    def route(self, method, path, body):
        self.calls.append((method, path, body))
        if path == "/jobs/j1/media/final.mp4":
            if not self.moved:
                return 200, FileReply(self.file, "video/mp4")
            return 404, {"error": {}, "library": "/library/cats/2026-12-15_j1/final.mp4"}
        if path == "/library/cats/2026-12-15_j1/final.mp4":
            return 200, FileReply(self.file, "video/mp4")
        return self.answers.get((method, path.partition("?")[0]), (404, {"error": {}}))


@pytest.fixture
def up(tmp_path):
    return Upstream(tmp_path)


@pytest.fixture
def now():
    return [1_800_000_000]


@pytest.fixture
def client(up, now):
    server = make_server("fake", up.route, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    media = MediaApp(MediaLinks(HOST, KEY, clock=lambda: now[0]), url)
    pages = {"monitor": "https://m.example/monitor/"}
    app = build_app(Authenticator(bearer_token=TOKEN), orchestrator_client(url), HOST, media=media, pages=pages)
    with TestClient(app, base_url=f"https://{HOST}") as c:
        c.links = media.links
        yield c
    server.shutdown()
    server.server_close()


def tool(client, name, /, **args):
    params = {"name": name, "arguments": args}
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}, headers=AUTH)
    return r.json()["result"]


def ok(client, name, /, **args):
    out = tool(client, name, **args)
    assert not out.get("isError"), out
    return out["structuredContent"]


# ---------- signed links ----------
def test_signed_link_streams_with_range_and_needs_no_token(client, now):
    url = client.links.urls("j1")["video_url"]
    assert url.startswith(f"https://{HOST}/m/j1/final.mp4?exp={now[0] + 3600}&sig=")
    now[0] += 600
    r = client.get(url)
    assert r.status_code == 200 and r.content == VIDEO and r.headers["cache-control"] == "private, max-age=3000"
    r = client.get(url, headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.content == VIDEO[10:20]
    assert r.headers["content-range"] == f"bytes 10-19/{len(VIDEO)}" and r.headers["content-type"] == "video/mp4"
    assert client.get(url, headers={"Range": "bytes=99999-"}).status_code == 416
    r = client.head(url)
    assert r.status_code == 200 and r.headers["content-length"] == str(len(VIDEO)) and r.content == b""


def test_the_link_survives_the_move_to_the_library(client, up):
    up.moved = True
    url = client.links.urls("j1")["video_url"]
    assert client.get(url, headers={"Range": "bytes=0-4"}).content == VIDEO[:5]
    assert client.head(url).status_code == 200


def test_bad_links_are_refused_before_the_orchestrator_is_asked(client, up, now):
    url = client.links.urls("j1")["video_url"]
    path, _, query = url.partition("?")
    exp = now[0] + 3600
    other = MediaLinks(HOST, "x" * 32, clock=lambda: now[0]).urls("j1")["video_url"]
    for bad in (
        path, url[:-1], url[:-1] + "é", other, url.replace("/j1/", "/j2/"), url.replace("final.mp4", "thumb.jpg"),
        url.replace(str(exp), str(exp + 1)), f"{url}&exp={exp + 9}", url.replace("final.mp4", "metadata.json"),
        f"https://{HOST}/m/j1/..%2fresult?{query}", f"https://{HOST}/m/?{query}",
    ):  # fmt: skip
        assert client.get(bad).status_code == 403, bad
    assert client.post(url).status_code == 405
    now[0] = exp
    assert client.get(url).status_code == 403  # expired
    assert up.calls == []


def test_other_paths_still_need_a_token(client):
    assert client.get("/jobs/j1/media/final.mp4").status_code == 401
    assert client.get("/m").status_code == 401
    assert client.post("/mcp", json={}).status_code == 401


def test_missing_file_and_dead_orchestrator(client):
    r = client.get(client.links.urls("j2")["thumbnail_url"])
    assert r.status_code == 404 and r.json() == {"error": "the file is not available"}
    media = MediaApp(MediaLinks(HOST, KEY), "http://127.0.0.1:1")
    with TestClient(build_app(Authenticator(bearer_token=TOKEN), lambda *a: {}, HOST, media=media)) as c:
        r = c.get(media.links.urls("j1")["video_url"])
        assert r.status_code == 502 and "127.0.0.1" not in r.text


def test_configuration():
    for host, key in ((HOST, "short"), ("", KEY)):
        with pytest.raises(ValueError):
            MediaLinks(host, key)
    with pytest.raises(ValueError):
        page_links({"MCP_MONITOR_URL": "javascript:alert(1)"})
    env = {"MCP_BEARER_TOKEN": TOKEN, "LSS_MCP_PUBLIC_HOST": HOST}
    assert from_env(env).media is None and from_env(env | {"MCP_MEDIA_KEY": KEY}).media is not None
    # without a key the path is like any other: closed
    with TestClient(from_env(env)) as c:
        assert c.get("/m/j1/final.mp4").status_code == 401


# ---------- tools ----------
def test_results_and_reviews_carry_links(client, up):
    up.answers["GET", "/jobs/j1/result"] = 200, {"class_id": "cats", "clips": [{"thumbnail": "thumb.jpg"}]}
    out = ok(client, "get_result", job_id="j1")
    assert client.get(out["video_url"]).status_code == 200 and "/thumb.jpg?" in out["thumbnail_url"]
    video = {"job_id": "j1", "title": "T", "has_thumbnail": False}
    up.answers["GET", "/reviews"] = 200, {"classes": [{"class_id": "cats", "count": 1, "videos": [video]}]}
    out = ok(client, "list_reviews", class_id="cats", limit=5, cursor="1.5~j1")["classes"][0]["videos"][0]
    assert "/m/j1/final.mp4?" in out["video_url"] and out["thumbnail_url"] is None and "has_thumbnail" not in out
    assert up.calls[-1][1] == "/reviews?status=pending&limit=5&class_id=cats&cursor=1.5~j1"
    assert tool(client, "list_reviews", limit=51)["isError"]
    ok(client, "list_reviews", status="approving")
    assert up.calls[-1][1].startswith("/reviews?status=approving")


def test_approve_and_reject(client, up):
    up.answers["POST", "/jobs/j1/review"] = 200, {"job_id": "j1", "review": "approving"}
    out = ok(client, "approve_video", job_id="j1")
    assert out["review"] == "approving" and "mock" in out["upload"]
    assert up.calls[-1][2] == {"decision": "approve"}
    ok(client, "reject_video", job_id="j1", reason="dull")
    assert up.calls[-1][2] == {"decision": "reject", "reason": "dull"}
    count = len(up.calls)
    assert tool(client, "reject_video", job_id="j1")["isError"]
    assert tool(client, "reject_video", job_id="j1", reason="  ")["isError"]
    assert tool(client, "approve_video", job_id="../x")["isError"]
    assert len(up.calls) == count


def test_ack_delivery(client, up):
    up.answers["POST", "/jobs/j1/delivery"] = 200, {"delivered": True}
    assert ok(client, "ack_delivery", job_id="j1", sha256="a" * 64) == {"delivered": True}
    assert up.calls[-1][2] == {"sha256": "a" * 64}
    assert tool(client, "ack_delivery", job_id="j1", sha256="a")["isError"]


def test_class_tools(client, up):
    for key in (("GET", "/classes"), ("GET", "/classes/dogs"), ("POST", "/classes"), ("PATCH", "/classes/dogs")):
        up.answers[key] = 200, {"id": "dogs"}
    ok(client, "list_classes")
    ok(client, "get_class", class_id="dogs")
    ok(client, "add_class", class_id="dogs", name="Dogs", description="dogs")
    fit = {"description": "dogs", "include": [], "exclude": []}
    assert up.calls[-1] == ("POST", "/classes", {"id": "dogs", "name": "Dogs", "status": "draft", "fit": fit})
    ok(client, "update_class", class_id="dogs", status="active", include=["puppies"])
    assert up.calls[-1] == ("PATCH", "/classes/dogs", {"status": "active", "fit": {"include": ["puppies"]}})
    assert tool(client, "update_class", class_id="dogs")["isError"]
    assert tool(client, "get_class", class_id="../jobs")["isError"]


def test_held_rerun_and_system(client, up):
    up.answers["GET", "/held"] = 200, {"held": []}
    up.answers["POST", "/jobs/j1/rerun"] = 202, {"job_id": "j1", "status": "queued"}
    up.answers["GET", "/system"] = 200, {"stale": False}
    assert ok(client, "list_held") == {"held": []}
    ok(client, "rerun_job", job_id="j1")
    assert up.calls[-1][2] == {}
    ok(client, "rerun_job", job_id="j1", class_id="dogs")
    assert up.calls[-1][2] == {"class_id": "dogs"}
    assert ok(client, "get_system_status")["links"] == {"monitor": "https://m.example/monitor/"}
    assert json.dumps(up.calls).count(KEY) == 0
