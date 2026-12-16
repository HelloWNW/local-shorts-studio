"""Cancel stops the encoder: the services kill their child processes, free themselves, and the limits nest."""

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from lss import jobscope
from lss.asr import runner as asr_runner
from lss.asr.devices import Candidate
from lss.asr.service import AsrService
from lss.asr.service import make_handler as asr_handler
from lss.orchestrator import runner as rn
from lss.orchestrator import store as st
from lss.orchestrator.errors import Cancelled, StageError
from lss.orchestrator.stages import PipelineStages, _Stoppable
from lss.reframe.service import ReframeService
from lss.reframe.service import make_handler as reframe_handler
from lss.render import ffmpeg as ff
from lss.render.service import RenderService
from lss.render.service import make_handler as render_handler
from orchestrator_fakes import make_runner, run_job

# A stand-in for a long encode: a child that starts a child of its own, both writing down their pids.
ENCODER = """
import os, signal, subprocess, sys, time
if sys.argv[2] == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
inner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(sys.argv[1] + ".tmp", "w") as f:
    f.write(f"{os.getpid()} {inner.pid}")
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
time.sleep(60)
"""


def encoder(pids, mode="polite"):
    return [sys.executable, "-c", ENCODER, str(pids), mode]


def until(found, sec=10.0):
    end = time.monotonic() + sec
    while not found():
        assert time.monotonic() < end, "did not happen in time"
        time.sleep(0.02)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def assert_all_dead(pids):
    until(lambda: not any(alive(int(p)) for p in pids.read_text().split()), 5)


@contextlib.contextmanager
def serving(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def post(port, path, body):
    data = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def in_thread(fn, *args):
    box = []
    thread = threading.Thread(target=lambda: box.append(fn(*args)), daemon=True)
    thread.start()
    return thread, box


@pytest.mark.parametrize("mode", ["polite", "stubborn"])
def test_cancel_kills_the_whole_process_group(tmp_path, mode):
    scope = jobscope.Scope(grace=0.3)
    token = jobscope._current.set(scope)
    try:
        pids = tmp_path / "pids"
        threading.Thread(target=lambda: (until(pids.exists), scope.cancel()), daemon=True).start()
        with pytest.raises(jobscope.Cancelled):
            jobscope.run(encoder(pids, mode), timeout=60)
        assert_all_dead(pids)
        with pytest.raises(jobscope.Cancelled):  # nothing more starts
            jobscope.run(["true"], timeout=60)
    finally:
        jobscope._current.reset(token)


def test_a_deadline_caps_every_child_and_kills_its_group(tmp_path):
    pids = tmp_path / "pids"
    token = jobscope._current.set(jobscope.Scope(1.0))
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            jobscope.run(encoder(pids), timeout=60)
        assert_all_dead(pids)
    finally:
        jobscope._current.reset(token)


def render_service(tmp_path, pids):
    """A real RenderService whose render of j1 runs a long "ffmpeg"."""
    for job in ("j1", "j2"):
        (tmp_path / job).mkdir()

    def render(job_dir):
        if job_dir.name == "j1":
            ff._run(encoder(pids), cwd=None, timeout=60)
        return {"video": "out/final.mp4"}

    return RenderService(tmp_path, render=render)


def test_render_cancel_stops_ffmpeg_and_frees_the_service(tmp_path):
    pids = tmp_path / "pids"
    with serving(render_handler(render_service(tmp_path, pids))) as port:
        call, answer = in_thread(post, port, "/render", {"job_id": "j1"})
        until(pids.exists)
        assert post(port, "/render", {"job_id": "j2"})[0] == 503
        start = time.monotonic()
        assert post(port, "/render/j1/cancel", {}) == (200, {"job_id": "j1", "cancelled": True})
        assert post(port, "/render", {"job_id": "j2"})[0] == 200  # free as soon as cancel answered
        assert time.monotonic() - start < 8
        call.join(5)
        assert answer[0][0] == 409 and answer[0][1]["error"]["code"] == "cancelled"
        assert_all_dead(pids)
        assert post(port, "/render/j1/cancel", {})[1]["cancelled"] is False


def test_render_stops_when_the_caller_hangs_up(tmp_path):
    pids = tmp_path / "pids"
    service = render_service(tmp_path, pids)
    with serving(render_handler(service)) as port:
        body = b'{"job_id": "j1"}'
        client = socket.create_connection(("127.0.0.1", port))
        client.sendall(b"POST /render HTTP/1.0\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))
        until(pids.exists)
        client.close()
        assert_all_dead(pids)
        until(lambda: not service.health()["running"])
        assert post(port, "/render", {"job_id": "j2"})[0] == 200


def test_reframe_cancel_stops_the_worker_and_tries_no_other_device(tmp_path, monkeypatch):
    (tmp_path / "j1" / "src").mkdir(parents=True)
    (tmp_path / "j1" / "src" / "video.mp4").write_bytes(b"x")
    pids, tried = tmp_path / "pids", []

    def run(media, out, candidates, **kw):
        for device in ("gpu", "cpu"):  # as run_reframe does: the next device after a failure, not after a cancel
            tried.append(device)
            with contextlib.suppress(Exception):
                jobscope.run(encoder(pids), timeout=60)
        return {}

    monkeypatch.setattr("lss.reframe.service.candidates_for", lambda *a: [])
    with serving(reframe_handler(ReframeService(tmp_path, run=run))) as port:
        call, answer = in_thread(post, port, "/reframe", {"job_id": "j1"})
        until(pids.exists)
        assert post(port, "/reframe/j1/cancel", {})[1]["cancelled"] is True
        call.join(5)
        assert answer[0][0] == 409 and tried == ["gpu"]
        assert_all_dead(pids)


def test_asr_cancel_kills_the_resident_worker(tmp_path, monkeypatch):
    (tmp_path / "j1" / "src").mkdir(parents=True)
    (tmp_path / "j1" / "src" / "video.mp4").write_bytes(b"x")
    pids = tmp_path / "pids"
    cpu = Candidate("cpu", "cpu", None, ("int8",))
    monkeypatch.setattr("lss.asr.service.candidates_for", lambda *a: [cpu, cpu])
    service = AsrService(tmp_path, None)
    worker = service.worker = asr_runner.ResidentWorker(tuple(encoder(pids)))
    with serving(asr_handler(service)) as port:
        call, answer = in_thread(post, port, "/transcribe", {"job_id": "j1", "keep_loaded": True})
        until(pids.exists)
        assert post(port, "/transcribe/j1/cancel", {})[1]["cancelled"] is True
        call.join(5)
        assert answer[0][0] == 409
        assert_all_dead(pids)
        assert worker._proc is None and service._busy is False


@pytest.mark.parametrize("stage", sorted(jobscope.STAGE_SEC))
def test_limits_nest(stage):
    limit = rn.STAGES[stage].timeout
    assert limit == jobscope.STAGE_SEC[stage]
    assert 0 < jobscope.work_sec(stage) < jobscope.call_sec(limit) < limit


class RecordingStages(PipelineStages):
    """Only the HTTP side of PipelineStages."""

    def __init__(self, fail=None):
        self.sent, self.fail = [], fail
        self.urls = dict.fromkeys(("asr", "reframe", "tts", "render"), "http://svc")

    def call(self, method, url, body, *, timeout):
        self.sent.append((url.removeprefix("http://svc"), timeout))
        if self.fail and not url.endswith("/cancel"):
            raise StageError(self.fail, "retryable_network", "x")
        return {}


def test_a_call_that_times_out_cancels_the_work_before_any_retry():
    stages = RecordingStages(fail="timeout")
    with pytest.raises(StageError):
        stages._post("render", "/render", {"job_id": "j1"}, "render")
    assert [p for p, _ in stages.sent] == ["/render", "/render/j1/cancel"]
    assert stages.sent[0][1] == jobscope.call_sec(1800)

    stages = RecordingStages(fail="unreachable")
    with pytest.raises(StageError):
        stages._post("render", "/render", {"job_id": "j1"}, "render")
    assert len(stages.sent) == 1


def abortable(runner):
    aborted, release = [], threading.Event()

    def abort(name, ctx):
        aborted.append((name, ctx.job_id))
        release.set()

    runner.stages.abort = abort
    return aborted, release


def test_a_cancelled_job_tells_the_service_to_stop(tmp_path):
    runner = make_runner(tmp_path)
    aborted, release = abortable(runner)

    def slow(ctx):
        runner.store.request_cancel(ctx.job_id)
        release.wait(10)

    runner.stages.plan["render"] = [slow]
    assert run_job(runner)["status"] == st.CANCELLED
    assert release.wait(5) and aborted[0] == ("render", "j1")


def test_a_stage_over_its_limit_is_told_to_stop(tmp_path, monkeypatch):
    monkeypatch.setitem(rn.STAGES, "render", rn.StageSpec(0.05, 1, "render"))
    runner = make_runner(tmp_path)
    aborted, release = abortable(runner)
    runner.stages.plan["render"] = [lambda ctx: release.wait(10) and {}]
    assert run_job(runner)["error"]["code"] == "stage_timeout"
    assert release.wait(5) and aborted[0] == ("render", "j1")


def test_a_given_up_job_records_no_more_lines():
    class Client:
        url = "x"

        def speech(self, text):
            return text

    ctx = type("Ctx", (), {"stop": threading.Event()})()
    client = _Stoppable(Client(), ctx)
    assert (client.speech("a"), client.url) == ("a", "x")
    ctx.stop.set()
    with pytest.raises(Cancelled):
        client.speech("b")
