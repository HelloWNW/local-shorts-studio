import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from lss.cli import main
from lss.orchestrator import cli
from lss.orchestrator.errors import StageError
from lss.orchestrator.http import make_server
from lss.orchestrator.service import Orchestrator
from orchestrator_fakes import make_runner, read

URL = "https://example.com/v"


def call(base, path, body=None):
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def wait_for(base, job_id, *statuses):
    for _ in range(500):
        job = call(base, f"/jobs/{job_id}")[1]
        if job["status"] in statuses:
            return job
        time.sleep(0.01)
    raise AssertionError(f"still {job['status']}")


@pytest.fixture
def api(tmp_path):
    runner = make_runner(tmp_path)
    orch = Orchestrator(runner.store, runner, max_queue=3, idle_sec=0.02)
    server = make_server("orchestrator", orch.route, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    orch.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", runner
    orch.stop()
    server.shutdown()
    server.server_close()


def test_submit_poll_result(api, tmp_path):
    base, runner = api
    status, out = call(base, "/jobs", {"url": URL, "target_lang": "en"})
    assert status == 202 and out["status"] == "queued"
    job = wait_for(base, out["job_id"], "succeeded", "failed")
    assert job["status"] == "succeeded" and job["progress"] == 1.0 and job["error"] is None
    status, result = call(base, f"/jobs/{out['job_id']}/result")
    assert status == 200 and result["clips"][0]["subtitles_lang"] == "en"
    assert "timings" not in job  # the MCP gateway hands this answer to a model: keep it short
    status, times = call(base, f"/jobs/{out['job_id']}/timings")
    assert status == 200 and times["live"] == {} and times["timings"]["render"]["work_sec"] >= 0
    assert call(base, "/health") == (200, {"status": "ok", "queued": 0, "active": 0})


@pytest.mark.parametrize(
    "body,field",
    [
        ({}, "url"),
        ({"url": "file:///etc/passwd"}, "url"),
        ({"url": URL, "target_lang": "fr"}, "target_lang"),
        ({"url": URL, "rights_confirmed": False}, "rights_confirmed"),
        ({"url": URL, "clip_count": 2}, "clip_count"),
        ({"url": URL, "surprise": 1}, "surprise"),
        ([], "body"),
        (b"{not json", "JSON"),
    ],
)
def test_bad_requests_name_the_field(api, body, field):
    status, out = call(api[0], "/jobs", body)
    assert status == 400 and field in out["error"]["message"]


def test_unknown_paths_and_jobs(api):
    base, _ = api
    for path in ("/", "/jobs", "/jobs/nope", "/jobs/../x", "/jobs/nope/result"):
        assert call(base, path)[0] == 404
    assert call(base, "/jobs/nope/cancel", {})[0] == 404


def test_one_job_at_a_time_and_cancel(api, monkeypatch):
    base, runner = api
    release = threading.Event()
    runner.stages.plan["fetch"] = [lambda ctx: release.wait(5) and None]
    claim, claimed = runner.store.claim_next, []

    def claim_one():  # else it depends on timing whether the second job is taken along
        if not claimed and (job := claim()):
            claimed.append(job)
            return job

    monkeypatch.setattr(runner.store, "claim_next", claim_one)
    first = call(base, "/jobs", {"url": URL})[1]["job_id"]
    wait_for(base, first, "running")
    monkeypatch.setattr(
        runner.store, "claim_next", lambda: None
    )  # else it depends on timing whether the next one is taken
    second = call(base, "/jobs", {"url": URL})[1]["job_id"]
    waiting = call(base, f"/jobs/{second}")[1]
    assert waiting["status"] == "queued" and "1 ahead" in waiting["message"]
    assert call(base, f"/jobs/{second}/result")[0] == 409
    assert call(base, f"/jobs/{second}/cancel", {})[1]["status"] == "cancelled"
    assert call(base, f"/jobs/{first}/cancel", {})[1]["status"] == "cancelling"
    wait_for(base, first, "cancelled")
    release.set()
    assert call(base, f"/jobs/{first}/cancel", {})[1]["status"] == "cancelled"


def test_busy_answers(api):
    base, runner = api
    runner.stages.reason = "vision_gpu_unavailable"
    status, out = call(base, "/jobs", {"url": URL})
    assert status == 200 and out["status"] == "busy" and out["reason"] == "vision_gpu_unavailable"
    runner.stages.reason = None
    release = threading.Event()
    runner.stages.plan["fetch"] = [lambda ctx: release.wait(5) and None]
    for _ in range(3):
        assert call(base, "/jobs", {"url": URL})[0] == 202
    assert call(base, "/jobs", {"url": URL})[1]["reason"] == "queue_full"
    release.set()


def test_options_describe_the_request(api):
    out = call(api[0], "/options")[1]
    assert out["target_langs"] == ["ja", "en"]
    assert "narration" in out["request_schema"]["properties"]


# --- lss run --------------------------------------------------------------------------------


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    runner = make_runner(tmp_path, attempts=1)
    monkeypatch.setattr(cli, "build", lambda jobs_dir, config: (runner.store, runner))
    return runner


@pytest.fixture
def bundle(tmp_path):
    src = tmp_path / "reel" / "src"
    src.mkdir(parents=True)
    (src / "video.mp4").write_bytes(b"v")
    (src / "meta.json").write_text(json.dumps({"url": URL}))
    return src.parent


def test_run_url(local, tmp_path, capsys):
    assert main(["run", URL, "--lang", "en", "--jobs-dir", str(tmp_path)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["video"].endswith(f"{out['job_id']}/out/final.mp4") and "render" in out["timings"]


def test_run_job_folder_starts_after_fetch_and_can_be_repeated(local, bundle):
    for _ in range(2):
        local.stages.calls.clear()
        assert main(["run", str(bundle)]) == 0
        assert local.stages.calls[0] == "asr"
    assert read(bundle / "job.json")["request"]["url"] == URL


def test_run_from_a_later_stage(local, bundle):
    assert main(["run", str(bundle), "--from", "render"]) == 0
    assert local.stages.calls == ["render", "qa"]
    assert main(["run", URL, "--from", "render"]) == 2


def test_run_failure_and_no_free_gpu(local, bundle, capsys):
    local.stages.plan["asr"] = [StageError("x", "non_retryable_internal", "broken")]
    assert main(["run", str(bundle)]) == 1
    assert "asr failed: broken" in capsys.readouterr().err
    local.stages.plan["asr"] = [StageError("oom", "retryable_gpu", "no memory")]
    assert main(["run", str(bundle)]) == 75
    assert local.store.claim_next() is None  # the service must not pick it up later
