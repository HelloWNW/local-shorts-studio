import threading
import time

import pytest

from lss.orchestrator import runner as rn
from lss.orchestrator import store as st
from lss.orchestrator.errors import StageError
from lss.orchestrator.request import JobRequest
from lss.orchestrator.runner import plan_for, progress_of
from orchestrator_fakes import FakeStages, make_runner, read, run_job

ALL = [
    "fetch",
    "asr",
    "classify",
    "highlight",
    "reframe",
    "scene",
    "ocr",
    "subs",
    "locate",
    "script",
    "tts",
    "fit",
    "render",
    "qa",
]


def test_success_runs_every_stage_in_order(tmp_path):
    runner = make_runner(tmp_path)
    runner.stages.plan["asr"] = [{"device": "cpu", "model": "small", "warnings": ["low confidence"]}]
    job = run_job(runner)
    assert runner.stages.calls == ALL
    assert (job["status"], job["stage"], job["done"]) == (st.SUCCEEDED, None, ALL)
    assert job["timings"]["asr"]["device"] == "cpu" and job["timings"]["asr"]["attempts"] == 1
    saved = read(tmp_path / "j1" / "job.json")
    assert saved["status"] == "succeeded" and saved["warnings"] == ["low confidence"]
    assert read(tmp_path / "j1" / "result.json")["warnings"] == ["low confidence"]


def test_scene_can_be_switched_off(tmp_path):
    runner = make_runner(tmp_path)
    assert run_job(runner, narration={"scene_description": False})["status"] == st.SUCCEEDED
    assert set(ALL) - set(runner.stages.calls) == {"scene", "locate"}


@pytest.mark.parametrize("value", [None, "yes", 1, 0])
def test_per_job_flags_are_strict_booleans(value):
    if value is None:
        req = JobRequest()
        assert req.qa_enabled is True and req.subtitles_only is False
    else:
        with pytest.raises(ValueError):
            JobRequest(qa_enabled=value, subtitles_only=value)


def test_qa_can_be_disabled_without_changing_other_stages():
    stages = [stage for group in plan_for(JobRequest(qa_enabled=False)) for stage in group]
    assert "qa" not in stages and stages == [stage for stage in ALL if stage != "qa"]


def test_disabled_qa_is_not_run_or_recorded(tmp_path):
    runner = make_runner(tmp_path)
    job = run_job(runner, qa_enabled=False)
    assert job["status"] == st.SUCCEEDED
    assert "qa" not in runner.stages.calls and "qa" not in job["done"]


def test_old_stored_request_keeps_qa_and_render_defaults():
    req = JobRequest.model_validate({"url": "https://example.com/v"})
    assert req.qa_enabled is True and req.subtitles_only is False
    dumped = req.model_dump()
    assert dumped["qa_enabled"] is True and dumped["subtitles_only"] is False


@pytest.mark.parametrize("cls", ["retryable_network", "retryable_gpu", "retryable_device"])
def test_retry_then_success(tmp_path, cls):
    runner = make_runner(tmp_path)
    runner.stages.plan["reframe"] = [StageError("x", cls, "first"), StageError("x", cls, "second")]
    job = run_job(runner)
    assert job["status"] == st.SUCCEEDED and job["timings"]["reframe"]["attempts"] == 3


def test_busy_service_is_waited_for_without_using_up_attempts(tmp_path):
    runner = make_runner(tmp_path)
    runner.stages.plan["asr"] = [StageError("busy", "busy", "other job")] * 8
    job = run_job(runner)
    assert job["status"] == st.SUCCEEDED and job["timings"]["asr"]["attempts"] == 1


def test_service_busy_for_too_long_defers_the_job(tmp_path, monkeypatch):
    monkeypatch.setitem(rn.STAGES, "asr", rn.StageSpec(0.05, 1, "asr", gpu=True))
    runner = make_runner(tmp_path)
    runner.stages.plan["asr"] = [StageError("busy", "busy", "other job")] * 1000
    assert run_job(runner)["status"] == st.DEFERRED


@pytest.mark.parametrize("cls", ["non_retryable_input", "non_retryable_internal", "a-class-nobody-knows"])
def test_permanent_error_fails_at_once(tmp_path, cls):
    runner = make_runner(tmp_path)
    runner.stages.plan["fetch"] = [StageError("private", cls, "needs a login")]
    job = run_job(runner)
    assert job["status"] == st.FAILED and runner.stages.calls == ["fetch"]
    assert job["error"]["stage"] == "fetch" and job["error"]["code"] == "private"
    assert "needs a login" in job["message"]


def test_bug_in_a_stage_fails_the_job_only(tmp_path):
    runner = make_runner(tmp_path)
    runner.stages.plan["script"] = [ValueError("boom")]
    job = run_job(runner)
    assert job["status"] == st.FAILED and "ValueError: boom" in job["error"]["message"]


def test_gpu_failure_defers_then_resumes_at_the_failed_stage(tmp_path):
    runner = make_runner(tmp_path, defer_sec=0, attempts=2)
    runner.stages.plan["reframe"] = [StageError("oom", "retryable_gpu", "out of memory")] * 2
    job = run_job(runner)
    assert job["status"] == st.DEFERRED and job["deferrals"] == 1
    runner.stages.calls.clear()
    job = runner.run(runner.store.claim_next())
    assert job["status"] == st.SUCCEEDED and job["error"] is None
    assert runner.stages.calls == ALL[ALL.index("reframe") :]


def test_deferrals_are_limited(tmp_path):
    runner = make_runner(tmp_path, defer_sec=0, attempts=1, max_deferrals=1)
    runner.stages.plan["asr"] = [StageError("oom", "retryable_gpu", "out of memory")] * 2
    run_job(runner)
    assert runner.run(runner.store.claim_next())["status"] == st.FAILED


def test_stage_timeout_fails_the_job(tmp_path, monkeypatch):
    monkeypatch.setitem(rn.STAGES, "subs", rn.StageSpec(0.05, 1, "subs"))
    runner = make_runner(tmp_path)
    release = threading.Event()
    runner.stages.plan["subs"] = [lambda ctx: release.wait(5) and {}]
    job = run_job(runner)
    release.set()
    assert job["status"] == st.FAILED and job["error"]["code"] == "stage_timeout"


def test_cancel_while_a_stage_runs_returns_quickly_and_cleans_up_later(tmp_path):
    runner = make_runner(tmp_path)
    release = threading.Event()

    def slow(ctx):
        (ctx.dir / "asr").mkdir()
        runner.store.request_cancel(ctx.job_id)
        release.wait(5)
        (ctx.dir / "asr" / "late.txt").write_text("written after the cancel")

    runner.stages.plan["asr"] = [slow]
    job = run_job(runner)
    assert job["status"] == st.CANCELLED and runner.stages.calls == ["fetch", "asr"]
    assert (tmp_path / "j1" / "asr").exists()  # the abandoned call still owns the folder
    release.set()
    for _ in range(200):
        if not (tmp_path / "j1" / "asr").exists():
            break
        time.sleep(0.01)
    assert [p.name for p in (tmp_path / "j1").iterdir()] == ["job.json"]


def test_cancel_while_waiting_to_retry(tmp_path):
    runner = make_runner(tmp_path, backoff_sec=60)

    def fail(ctx):
        threading.Timer(0.05, runner.store.request_cancel, [ctx.job_id]).start()
        return StageError("x", "retryable_network", "down")

    runner.stages.plan["fetch"] = [fail]
    start = time.monotonic()
    assert run_job(runner)["status"] == st.CANCELLED
    assert time.monotonic() - start < 5


def test_locate_and_subs_overlap_when_allowed(tmp_path):
    # subs waits for scene (issue #50: the translation reads the situation), then runs next to locate.
    runner = make_runner(tmp_path, FakeStages(parallel=True))
    meet = threading.Barrier(2, timeout=5)  # breaks unless both run at the same time
    for name in ("locate", "subs"):
        runner.stages.plan[name] = [lambda ctx: meet.wait() and None]
    job = run_job(runner)
    assert job["status"] == st.SUCCEEDED and {"locate", "subs"} <= set(job["done"])


def test_parallel_failure_keeps_the_finished_half(tmp_path):
    runner = make_runner(tmp_path, FakeStages(parallel=True))
    runner.stages.plan["locate"] = [StageError("bad", "non_retryable_internal", "no frames")]
    job = run_job(runner)
    assert job["status"] == st.FAILED and job["error"]["stage"] == "locate" and "subs" in job["done"]


def test_restart_requeues_the_interrupted_job(tmp_path):
    runner = make_runner(tmp_path)
    runner.store.create("j1", {"url": "https://example.com/v"})
    runner.store.claim_next()
    runner.store.finish_stage("j1", "fetch", {"seconds": 1}, [])
    assert runner.store.claim_next() is None
    assert runner.store.recover() == ["j1"]
    assert runner.run(runner.store.claim_next())["status"] == st.SUCCEEDED
    assert runner.stages.calls == ALL[1:]


def test_queue_is_first_in_first_out(tmp_path):
    store = make_runner(tmp_path).store
    for job_id in ("a", "b", "c"):
        store.create(job_id, {})
    store.request_cancel("b")
    assert [store.claim_next()["job_id"] for _ in range(2)] == ["a", "c"]


def test_progress_and_eta(tmp_path):
    runner = make_runner(tmp_path)
    runner.store.create("j1", JobRequest(url="https://example.com/v").model_dump())
    averages = dict.fromkeys(ALL, 10.0)
    job = runner.store.require("j1")
    assert progress_of(job, averages, 0) == (0.0, 140.0)
    job = runner.store.update("j1", status="running", stage="asr", done=["fetch"], stage_started_at=100.0)
    assert progress_of(job, averages, 105.0) == (0.107, 125.0)
    # A stage that takes longer than usual never counts as finished.
    assert progress_of(job, averages, 500.0)[0] < 0.2
    assert progress_of({**job, "status": "succeeded"}, averages, 0) == (1.0, 0.0)
