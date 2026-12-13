import json
import shutil
import threading
import urllib.error
import urllib.request
from collections import namedtuple

import pytest

from lss.cli import main
from lss.fetch.server import FetchService, serve
from lss.fetch.settings import FetchDefaults
from test_fetch_bundle import YT_COMMENTS, Scenario, yt_info

Usage = namedtuple("Usage", "total used free")
URL = "https://www.youtube.com/watch?v=vid1"


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 10**12))


def service(tmp_path, sc, **kw):
    return FetchService(tmp_path / "jobs", FetchDefaults(), ydl_factory=sc.factory, **kw)


# --- request handling ----------------------------------------------------------------------


def test_fetch_ok_with_overrides(tmp_path):
    sc = Scenario(yt_info(), comments=YT_COMMENTS)
    status, out = service(tmp_path, sc).fetch({"url": URL, "comments": {"top": 1, "depth": 0}, "job_id": "j1"})
    assert status == 200
    assert out["job_id"] == "j1"
    m = out["manifest"]
    assert m["src_dir"].endswith("jobs/j1/src") and m["video"] == "video.mp4"
    tree = json.loads((tmp_path / "jobs" / "j1" / "src" / "comments.json").read_text())
    assert len(tree) == 1 and tree[0]["replies"] == []


def test_generated_job_id(tmp_path):
    status, out = service(tmp_path, Scenario(yt_info(), comments=[])).fetch({"url": URL})
    assert status == 200 and len(out["job_id"]) == 32
    assert (tmp_path / "jobs" / out["job_id"] / "src" / "meta.json").exists()


@pytest.mark.parametrize(
    "body",
    [
        [],
        {},
        {"url": "file:///etc/passwd"},
        {"url": URL, "extra": 1},
        {"url": URL, "comments": {"top": -1}},
        {"url": URL, "comments": {"top": True}},
        {"url": URL, "comments": {"width": 3}},
        {"url": URL, "job_id": "../../etc"},
        {"url": URL, "subtitle_langs": ["ja; rm -rf"]},
        {"url": "https://x/" + "a" * 3000},
    ],
)
def test_bad_requests(tmp_path, body):
    status, out = service(tmp_path, Scenario(yt_info())).fetch(body)
    assert status == 400 and out["error"]["code"] == "bad_request"


@pytest.mark.parametrize(
    "exc,status,code",
    [
        (Exception("ERROR: Private video. Sign in"), 422, "needs_login"),
        (Exception("ERROR: Unable to download webpage: timed out"), 502, "network"),
        (Exception("odd failure"), 500, "internal"),
    ],
)
def test_error_status_codes(tmp_path, exc, status, code):
    st, out = service(tmp_path, Scenario(yt_info(), video_exc=exc)).fetch({"url": URL, "job_id": "e"})
    assert (st, out["error"]["code"]) == (status, code)
    assert not (tmp_path / "jobs" / "e" / "src").exists()


def test_existing_job_conflicts(tmp_path):
    (tmp_path / "jobs" / "dup" / "src").mkdir(parents=True)
    st, out = service(tmp_path, Scenario(yt_info())).fetch({"url": URL, "job_id": "dup"})
    assert st == 409


def test_busy_when_limit_reached(tmp_path):
    svc = service(tmp_path, Scenario(yt_info()))
    assert svc._slots.acquire(blocking=False)  # another fetch holds the only slot
    st, out = svc.fetch({"url": URL})
    assert st == 503 and out["error"]["class"] == "busy"


# --- over HTTP ------------------------------------------------------------------------------


@pytest.fixture
def http_server(tmp_path):
    sc = Scenario(yt_info(), comments=YT_COMMENTS)
    httpd = serve(service(tmp_path, sc), "127.0.0.1", 0)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def call(url, body=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_health_and_fetch(http_server):
    st, h = call(http_server + "/health")
    assert st == 200 and h["status"] in ("ok", "degraded") and h["busy"] is False
    st, out = call(http_server + "/fetch", {"url": URL, "comments": {"top": 2, "depth": 1}})
    assert st == 200 and out["manifest"]["comments"] == "comments.json"


def test_http_errors(http_server):
    assert call(http_server + "/nope")[0] == 404
    assert call(http_server + "/fetch", b"{not json")[0] == 400


# --- CLI flags ------------------------------------------------------------------------------


@pytest.fixture
def cli_scenario(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("COOKIES_FILE", raising=False)
    sc = Scenario(yt_info(), comments=YT_COMMENTS)
    monkeypatch.setattr("lss.fetch.fetcher._default_factory", lambda: sc.factory)
    return sc


def test_cli_comment_flags(cli_scenario, tmp_path, capsys):
    rc = main(["fetch", URL, "--out", str(tmp_path / "j"), "--comments-top", "1", "--comments-depth", "0"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["job_id"] == "j"
    tree = json.loads((tmp_path / "j" / "src" / "comments.json").read_text())
    assert len(tree) == 1 and tree[0]["replies"] == []
    extras = next(p for p in cli_scenario.calls if p.get("getcomments"))
    assert extras["extractor_args"]["youtube"]["max_comments"][1] == "1"


def test_cli_defaults_from_config_yaml(cli_scenario, tmp_path, capsys):
    (tmp_path / "config.yaml").write_text(
        "gpus: {gpu0: {uuid: GPU-00000000-0000-0000-0000-000000000000, slot: llm-a}}\n"
        "placement: {text_llm: [gpu0], vlm: [gpu0], asr: [gpu0, cpu]}\n"
        "models: {text_llm: {file: t.gguf}, vlm: {file: v.gguf, mmproj: m.gguf}}\n"
        "fetch: {comments: {top: 0, depth: 0}, subtitle_langs: [de]}\n"
    )
    assert main(["fetch", URL, "--out", str(tmp_path / "j")]) == 0
    meta = json.loads((tmp_path / "j" / "src" / "meta.json").read_text())
    assert meta["missing"]["comments"].startswith("not requested")
    assert not any(p.get("getcomments") for p in cli_scenario.calls)


def test_cli_rejects_negative(cli_scenario, capsys):
    assert main(["fetch", URL, "--comments-top", "-1"]) == 2


def test_server_main_ignores_missing_cookies_file(tmp_path, monkeypatch, capsys):
    import lss.fetch.server as srv

    seen = {}

    class FakeHttpd:
        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    def fake_serve(service, host, port):
        seen["cookies"] = service.defaults.cookies_file
        return FakeHttpd()

    monkeypatch.setattr(srv, "serve", fake_serve)
    monkeypatch.setenv("COOKIES_FILE", str(tmp_path / "missing.txt"))
    assert srv.main(["--jobs-dir", str(tmp_path), "--config", str(tmp_path / "none.yaml"), "--port", "0"]) == 0
    assert seen["cookies"] is None
    assert "cookies file not found" in capsys.readouterr().err


def test_parse_request_pool_factor():
    from lss.fetch.comments import CommentOptions
    from lss.fetch.server import BadRequest, parse_request

    d = FetchDefaults(comments=CommentOptions(max_pool=40))
    _, c, _, _ = parse_request({"url": "https://youtu.be/x", "comments": {"top": 10, "pool_factor": 8}}, d)
    assert (c.pool_factor, c.max_pool, c.pool) == (8, 40, 40)  # server cap applies
    for bad in (0, 51, True, "5"):
        with pytest.raises(BadRequest):
            parse_request({"url": "https://youtu.be/x", "comments": {"pool_factor": bad}}, d)
    with pytest.raises(BadRequest):
        parse_request({"url": "https://youtu.be/x", "comments": {"max_pool": 9999}}, d)
