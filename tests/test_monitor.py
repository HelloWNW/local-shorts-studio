import json
import threading
import urllib.error
import urllib.request

import pytest

from lss.config import load_config
from lss.monitor import system
from lss.monitor.collector import Collector, Thumbnails
from lss.monitor.jobs import Jobs, source_from_url
from lss.monitor.server import Auth, build_auth, make_server, nicknames
from lss.sessions.access import AccessVerifier, OneTimeTokens
from sessions_jwt import AUD, TEAM, Signer

U1, U2 = "GPU-00000000-0000-0000-0000-000000000001", "GPU-00000000-0000-0000-0000-000000000002"
SMI = (
    f"{U2}, NVIDIA GeForce GTX 1080 Ti, 80, 5000, 11264, 60, 200.4, 250.00, 3, 3, 1\n"
    f"{U1}, NVIDIA GeForce RTX 3060, [N/A], 100, 12288, 40, [N/A], 170.00, 3, 1, 16\n"
)
LANES = {"fetch": "net", "asr": "gpu2", "scene": "gpu1", "render": "render"}


def job(root, job_id, **row):
    d = root / job_id
    (d / "src").mkdir(parents=True, exist_ok=True)
    base = {
        "status": "queued",
        "request": {"url": "https://www.instagram.com/reel/ABC123/?secret=1", "target_lang": "ja"},
        "done": [],
        "timings": {},
        "created_at": 100.0,
        "updated_at": 100.0,
    }
    (d / "job.json").write_text(json.dumps(base | row), encoding="utf-8")
    return d


def stage(j, name):
    return next(s for s in j["stages"] if s["name"] == name)


def test_source_before_the_download_has_no_query():
    assert source_from_url("https://www.instagram.com/reel/ABC123/?secret=1") == {
        "platform": "instagram", "host": "www.instagram.com", "id": "ABC123", "account": None, "upload_date": None,
    }  # fmt: skip
    assert source_from_url("https://www.youtube.com/watch?v=xyz&t=1")["id"] == "xyz"
    assert source_from_url("https://notinstagram.com/a")["platform"] == "link"


def test_queued_job_and_meta_after_download(tmp_path):
    d = job(tmp_path, "a1")
    [j] = Jobs(tmp_path, LANES).snapshot(130)
    assert j["status"] == "queued" and j["source"]["account"] is None
    assert stage(j, "fetch")["state"] == "pending"
    assert "secret" not in json.dumps(j)
    meta = {"platform": "youtube_shorts", "id": "vid1", "uploader": "Someone", "upload_date": "2026-01-02"}
    (d / "src" / "meta.json").write_text(json.dumps(meta))
    [j] = Jobs(tmp_path, LANES).snapshot(130)
    assert j["source"]["platform"] == "youtube" and j["source"]["account"] == "Someone"


def test_old_job_json_running_stage_and_waiting(tmp_path):
    timings = {"fetch": {"seconds": 5, "start": 101, "end": 106, "lane": "net"}}
    job(tmp_path, "a1", status="running", stage="asr", done=["fetch"], timings=timings, updated_at=108.0)
    jobs = Jobs(tmp_path, LANES)
    [j] = jobs.snapshot(120)
    asr = stage(j, "asr")
    assert (asr["state"], asr["queued_at"], asr["start"], asr["lane"]) == ("running", 106, 108, "gpu2")
    # a later write must not move the start of the stage that is still running
    job(tmp_path, "a1", status="running", stage="asr", done=["fetch"], timings=timings, updated_at=119.0)
    [j] = jobs.snapshot(121)
    assert stage(j, "asr")["start"] == 108
    assert j["eta_sec"] > 0 and j["status"] == "running"
    job(tmp_path, "a1", status="waiting_gpu", stage="asr", done=["fetch"], timings=timings)
    [j] = jobs.snapshot(122)
    assert j["status"] == "running" and stage(j, "asr")["state"] == "waiting"


def test_new_job_json_live_and_shared(tmp_path):
    timings = {"fetch": {"seconds": 1, "queued_at": 100, "start": 100, "end": 101, "lane": "local",
                         "shared_from": "b", "wait_sec": 0.0, "work_sec": 1.0}}  # fmt: skip
    live = {"asr": {"queued_at": 101, "start": 103, "lane": "gpu3"}}
    job(tmp_path, "a1", status="running", stage="asr", done=["fetch"], timings=timings, live=live)
    [j] = Jobs(tmp_path, LANES).snapshot(110)
    assert stage(j, "fetch")["lane"] == "shared" and stage(j, "fetch")["work_sec"] == 1.0
    assert (stage(j, "asr")["state"], stage(j, "asr")["lane"], stage(j, "asr")["start"]) == ("running", "gpu3", 103)


def test_failed_job_scene_off_and_bad_folders(tmp_path):
    request = {"url": "https://x.com/a/status/9", "target_lang": "en", "narration": {"scene_description": False}}
    job(tmp_path, "a1", status="failed", request=request, finished_at=110.0,
        error={"stage": "fetch", "message": "login needed"})  # fmt: skip
    (tmp_path / ".runner.lock").write_text("")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "job.json").write_text("{not json")
    [j] = Jobs(tmp_path, LANES).snapshot(120)
    assert j["status"] == "failed" and j["error"] == {"stage": "fetch", "message": "login needed"}
    assert not {"scene", "locate"} & {s["name"] for s in j["stages"]}
    assert stage(j, "fetch")["state"] == "failed"


def test_only_recent_finished_jobs_are_sent_but_numbers_stay(tmp_path):
    for i in range(1, 5):
        job(tmp_path, f"j{i}", status="succeeded", created_at=float(i), finished_at=float(i))
    assert [j["number"] for j in Jobs(tmp_path, LANES, recent=2).snapshot(10)] == [3, 4]


CONFIG = f"""
gpus:
  gpu1: {{uuid: {U1}, slot: llm-a}}
  gpu2: {{uuid: {U2}, slot: llm-b}}
placement: {{text_llm: [gpu1], vlm: [gpu2], asr: [gpu1]}}
models:
  text_llm: {{file: a.gguf}}
  vlm: {{file: vlm/Qwen3VL-8B-x.gguf, mmproj: vlm/m.gguf}}
  asr: large-v3-turbo
slots: {{text_backend: strata, strata_model: gemma-4-26b-a4b}}
"""


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    return load_config(path)


def test_smi_maps_uuids_to_names_and_never_passes_them_on(cfg):
    gpus = system.parse_smi(SMI, cfg, {"gpu2": "back"})
    assert [g["id"] for g in gpus] == ["gpu1", "gpu2"]
    assert gpus[0]["name"] == "RTX 3060" and gpus[0]["util_pct"] is None
    assert gpus[1]["nickname"] == "back" and gpus[1]["pcie"] == {"gen_max": 3, "gen_current": 3, "width_current": 1}
    assert U1 not in json.dumps(gpus)


def test_leases_become_models(cfg):
    gpus = system.parse_smi(SMI, cfg, {})
    lease = {"state": "active", "busy": True}
    status = {"gpus": {
        "gpu1": {"leases": [lease | {"owner": "llm-a", "purpose": "gemma-4-26b-a4b"}]},
        "gpu2": {"leases": [lease | {"owner": "llm-b", "purpose": "vlm resident"},
                            lease | {"owner": "render", "purpose": "nvenc"},
                            {"state": "queued", "owner": "asr"}]},
    }}  # fmt: skip
    system.add_residents(gpus, status, cfg)
    assert gpus[0]["residents"][0]["icon"] == "gemma" and gpus[0]["residents"][0]["engine"] == "PolyStrata"
    assert [r["label"] for r in gpus[1]["residents"]] == ["Qwen3-VL 8B", "NVENC"]
    assert [x["id"] for x in system.lanes(cfg, ["gpu1", "gpu2"])] == ["net", "gpu1", "gpu2", "render"]


def test_host_readings(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "stat").write_text("cpu 100 0 0 900 0 0 0 0\n")
    (proc / "meminfo").write_text("MemTotal: 2048000 kB\nMemAvailable: 1024000 kB\n")
    host = system.Host(tmp_path, 50, proc=proc, sleep=lambda _: None)
    host.cpu_pct()
    (proc / "stat").write_text("cpu 190 0 0 910 0 0 0 0\n")
    out = host.read()
    assert out["cpu_pct"] == 90 and out["mem_total_mb"] == 2000 and out["mem_used_mb"] == 1000
    assert out["disk_free_gb"] is not None


class FakeHost:
    cpu = 10

    def read(self):
        return {"cpu_pct": self.cpu}


def make_collector(tmp_path, **kw):
    calls = []
    thumbs = Thumbnails(tmp_path, tmp_path / "cache", make=lambda video, out: out.write_bytes(b"jpg"))

    def smi():
        calls.append(1)
        return SMI

    c = Collector(Jobs(tmp_path, LANES), FakeHost(), thumbs, smi=smi, **kw)
    return c, calls


def test_one_reading_for_all_viewers_and_slower_when_busy(tmp_path):
    now = [1000.0]
    c, calls = make_collector(tmp_path, clock=lambda: now[0])
    assert c.state()["refresh_sec"] == 5
    now[0] += 3
    assert c.state()["now"] == 1003 and len(calls) == 1
    now[0] += 2
    c.host.cpu = 95
    assert c.state()["refresh_sec"] == 12 and len(calls) == 2
    now[0] += 8
    c.state()
    assert len(calls) == 2


def test_broker_down_and_thumbnail_made_in_the_background(tmp_path):
    def broker(url):
        raise OSError("down")

    c, _ = make_collector(tmp_path, broker=broker, broker_url="http://gpu-broker:8098", clock=lambda: 1000.0)
    d = job(tmp_path, "a1")
    (d / "src" / "video.mp4").write_bytes(b"x")
    state = c.state()
    assert state["errors"] == ["GPU broker unreachable (OSError)"] and state["jobs"][0]["thumb"] is None
    c.thumbs.wait()
    c._state = None
    assert c.state()["jobs"][0]["thumb"] == "thumbs/a1.jpg"
    assert c.thumbs.path("../a1") is None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def get(port, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=5) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start(auth, override=None):
        c, _ = make_collector(tmp_path / "jobs")
        (tmp_path / "jobs").mkdir(exist_ok=True)
        server = make_server(c, auth, override, "127.0.0.1", 0)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server.server_address[1]

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def test_access_mode(serve, tmp_path):
    signer = Signer()
    verifier = AccessVerifier(TEAM, AUD, fetch_jwks=lambda: {"keys": [signer.jwk()]}, clock=lambda: 1_800_000_000)
    override = tmp_path / "override"
    override.mkdir()
    (override / "gemma.png").write_bytes(b"PNGDATA")
    port = serve(Auth(verifier=verifier), override)
    assert get(port, "/health")[0] == 200
    for path in ("/monitor/", "/monitor/api/state", "/monitor/icons/x.svg", "/monitor/thumbs/a.jpg"):
        assert get(port, path)[0] == 403, path
    assert get(port, "/monitor/api/state", {"Cf-Access-Jwt-Assertion": "a.b.c"})[0] == 403
    ok = {"Cf-Access-Jwt-Assertion": signer.token(1_800_000_000)}
    status, headers, body = get(port, "/monitor/api/state", ok)
    assert status == 200 and json.loads(body)["lanes"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    cookie = {"Cookie": f"CF_Authorization={signer.token(1_800_000_000)}"}
    assert b"monitor.js" in get(port, "/monitor/", cookie)[2]
    status, headers, body = get(port, "/monitor/icons/gemma.svg", ok)
    assert (status, body, headers["Content-Type"]) == (200, b"PNGDATA", "image/png")
    assert get(port, "/monitor/icons/x.svg", ok)[2].startswith(b"<svg")
    for path in ("/monitor/icons/../server.py", "/monitor/server.py", "/monitor/thumbs/..%2Fx.jpg", "/other"):
        assert get(port, path, ok)[0] == 404, path
    assert get(port, "/monitor")[0] == 303


def test_token_mode(serve, tmp_path):
    tokens = OneTimeTokens(tmp_path / "token", 60)
    token = tokens.issue()
    port = serve(Auth(tokens=tokens))
    assert get(port, "/monitor/api/state")[0] == 401
    assert get(port, "/monitor/login?token=wrong")[0] == 403
    status, headers, _ = get(port, f"/monitor/login?token={token}")
    assert status == 303 and "HttpOnly" in headers["Set-Cookie"]
    cookie = headers["Set-Cookie"].split(";")[0]
    assert get(port, "/monitor/api/state", {"Cookie": cookie})[0] == 200
    assert get(port, f"/monitor/login?token={token}")[0] == 403  # used up


def test_settings(tmp_path):
    with pytest.raises(ValueError):
        build_auth({"LSS_MONITOR_AUTH": "access"})
    with pytest.raises(ValueError):
        build_auth({"LSS_MONITOR_AUTH": "none"})
    assert build_auth({"LSS_MONITOR_AUTH": "token", "LSS_MONITOR_TOKEN_FILE": str(tmp_path / "t")}).tokens
    assert nicknames("gpu1=front, gpu3=back slot,junk") == {"gpu1": "front", "gpu3": "back slot"}
