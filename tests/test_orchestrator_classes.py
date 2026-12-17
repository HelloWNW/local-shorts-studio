"""Classes in the orchestrator: out_of_class, held jobs, the class routes, and what the stages get from a class."""

import sqlite3
import time

import pytest

from lss.brain.lang import rate
from lss.classes import ClassStore
from lss.classes.model import SNAPSHOT
from lss.orchestrator import store as st
from lss.orchestrator.errors import StageError
from lss.orchestrator.request import JobRequest
from lss.orchestrator.runner import JobContext, write_json
from lss.orchestrator.service import Orchestrator
from lss.orchestrator.stages import PipelineStages
from lss.orchestrator.store import JobStore
from orchestrator_fakes import FakeStages, make_runner, read, run_job
from test_orchestrator_stages import FakeLibs

DOGS = {"id": "dogs", "name": "Dogs", "fit": {"description": "Videos about dogs."}}
EXPECTED = {"id": "dogs", "name": "Dogs", "description": "Dog videos.", "reason_code": "no_matching_subject"}
REDONE = ["classify", "highlight", "reframe", "scene", "ocr", "subs", "locate", "script", "tts", "fit", "render", "qa"]


class ClassyStages(FakeStages):
    """The video is about a dog."""

    def __init__(self, classes):
        super().__init__()
        self.classes = classes

    def run(self, name, ctx):
        out = super().run(name, ctx)
        if name in ("fetch", "asr"):
            write_json(ctx.dir / {"fetch": "src/meta.json", "asr": "asr/transcript.json"}[name], {"title": "Lake day"})
        if name == "classify":
            now = {c.id: c.version for c in self.classes.candidates()}
            fits = ctx.request.class_id or ("dogs" if "dogs" in now else None)
            out = {"class_id": fits, "reason": "it is a dog", "classes_version": now, **out}
            out["expected_class"] = None if out["class_id"] else EXPECTED
            write_json(ctx.dir / "classify" / "classify.json", out)
        return out


@pytest.fixture
def orch(tmp_path):
    """Not started: the tests run the queue themselves."""
    runner = make_runner(tmp_path / "jobs", ClassyStages(ClassStore(tmp_path / "classes")))
    return Orchestrator(runner.store, runner)


@pytest.fixture(autouse=True)
def jobs_dir(tmp_path):
    (tmp_path / "jobs").mkdir()
    return tmp_path / "jobs"


def work(orch):
    """Run everything that is queued."""
    orch.scheduler.drain(orch.store.claim_next)


def test_no_class_ends_the_job_as_held_not_failed(orch, jobs_dir):
    row = run_job(orch.runner)
    assert (row["status"], row["error"], row["class_id"], row["review"]) == (st.OUT_OF_CLASS, None, None, None)
    assert orch.runner.stages.calls == ["fetch", "asr", "classify"] and row["finished_at"]
    assert "'Dogs'" in row["message"] and row["timings"]["classify"]["seconds"] >= 0
    assert (jobs_dir / "j1" / "src").is_dir() and read(jobs_dir / "j1" / "job.json")["status"] == "out_of_class"
    assert not (jobs_dir / "j1" / "result.json").exists()

    status = orch.route("GET", "/jobs/j1", None)[1]
    assert status["expected_class"] == EXPECTED and status["reason"] == "it is a dog" and status["eta_sec"] is None
    assert orch.route("GET", "/jobs/j1/result", None)[0] == 409
    (held,) = orch.route("GET", "/held", None)[1]["held"]
    assert (held["job_id"], held["title"], held["expected_class"]) == ("j1", "Lake day", EXPECTED)


def test_a_restart_right_after_the_decision_does_not_lose_it(orch):
    run_job(orch.runner)
    orch.store.update("j1", status=st.RUNNING)
    orch.store.recover()
    work(orch)
    assert orch.store.require("j1")["status"] == st.OUT_OF_CLASS
    assert "highlight" not in orch.runner.stages.calls


def test_adding_the_class_finishes_the_held_video(orch, jobs_dir):
    run_job(orch.runner)
    orch.runner.stages.calls.clear()
    status, out = orch.route("POST", "/classes", DOGS)
    assert status == 201 and out["status"] == "draft" and out["rechecking"] == ["j1"]
    work(orch)
    row = orch.store.require("j1")
    assert (row["status"], row["class_id"]) == (st.SUCCEEDED, "dogs")
    assert orch.runner.stages.calls == REDONE  # no second download or transcription
    result = orch.route("GET", "/jobs/j1/result", None)[1]
    assert result["class_id"] == "dogs" and result["hashtags"] == result["clips"][0]["hashtags"] == []


def test_a_class_that_does_not_help_rechecks_once(orch):
    run_job(orch.runner)
    birds = {**DOGS, "id": "birds", "name": "Birds"}
    assert orch.route("POST", "/classes", birds)[1]["rechecking"] == ["j1"]
    work(orch)
    assert orch.store.require("j1")["status"] == st.OUT_OF_CLASS
    assert orch.recheck_held() == []  # it has seen these classes
    assert orch.route("PATCH", "/classes/birds", {"status": "disabled"})[1]["rechecking"] == []
    assert orch.route("PATCH", "/classes/birds", {"status": "active"})[1]["rechecking"] == ["j1"]


def test_a_class_added_during_the_decision_is_not_missed(orch):
    stages = orch.runner.stages
    # The model has seen only cats; the class appears before the job is stored as held.
    stages.plan["classify"] = [
        lambda ctx: stages.classes.create(DOGS) and {"class_id": None, "classes_version": {"cats": 1}}
    ]
    assert run_job(orch.runner)["status"] == st.OUT_OF_CLASS
    orch.start()
    try:
        for _ in range(500):
            if orch.store.require("j1")["status"] == st.SUCCEEDED:
                break
            time.sleep(0.01)
    finally:
        orch.stop()
    assert orch.store.require("j1")["class_id"] == "dogs"


def test_rerun_with_another_class(orch, jobs_dir):
    run_job(orch.runner, class_id="cats")
    assert orch.store.require("j1")["class_id"] == "cats"
    orch.store.update("j1", review="rejected", review_reason="wrong voice", reviewed_at=5.0)
    (jobs_dir / "j1" / "out").mkdir()
    orch.route("POST", "/classes", DOGS)
    assert orch.route("POST", "/jobs/j1/rerun", {"class_id": "birds"})[0] == 400
    assert orch.route("POST", "/jobs/j1/rerun", {"surprise": 1})[0] == 400
    assert orch.route("POST", "/jobs/nope/rerun", {})[0] == 404
    assert orch.route("POST", "/jobs/j1/rerun", {"class_id": "dogs"}) == (202, {"job_id": "j1", "status": "queued"})
    row = orch.store.require("j1")
    assert (row["review"], row["review_reason"], row["reviewed_at"], row["class_id"]) == (None,) * 4
    assert row["done"] == ["fetch", "asr"] and row["request"]["class_id"] == "dogs"
    assert not (jobs_dir / "j1" / "out").exists() and not (jobs_dir / "j1" / "result.json").exists()
    assert orch.route("POST", "/jobs/j1/rerun", {})[0] == 409  # queued
    work(orch)
    assert orch.store.require("j1")["class_id"] == "dogs"
    orch.route("POST", "/jobs/j1/rerun", {"class_id": None})
    assert orch.store.require("j1")["request"]["class_id"] is None


def test_approved_and_cancelled_jobs_do_not_run_again(orch):
    run_job(orch.runner, class_id="cats")
    orch.store.update("j1", review="approved")
    assert orch.route("POST", "/jobs/j1/rerun", {})[0] == 409
    orch.store.update("j1", review=None, status=st.CANCELLED)
    assert orch.route("POST", "/jobs/j1/rerun", {})[0] == 409


def test_a_rerun_downloads_again_when_the_source_is_gone(orch, jobs_dir):
    import shutil

    run_job(orch.runner, class_id="cats")
    shutil.rmtree(jobs_dir / "j1" / "src")
    orch.route("POST", "/jobs/j1/rerun", {})
    assert orch.store.require("j1")["done"] == []


def test_a_held_job_can_be_discarded(orch, jobs_dir):
    run_job(orch.runner)
    assert orch.route("POST", "/jobs/j1/cancel", {})[1]["status"] == "cancelled"
    assert [p.name for p in (jobs_dir / "j1").iterdir()] == ["job.json"]
    assert orch.route("GET", "/held", None)[1] == {"held": []}


def test_class_routes(orch):
    (cats,) = orch.route("GET", "/classes", None)[1]["classes"]
    assert cats["id"] == "cats" and cats["version"] == 1
    assert orch.route("GET", "/classes/cats", None)[1]["effective"]["sound"]["sfx_max"] == 4
    assert orch.route("GET", "/classes/dogs", None)[0] == 404
    assert orch.route("PATCH", "/classes/dogs", {"name": "x"})[0] == 404
    assert orch.route("POST", "/classes", {**DOGS, "surprise": 1})[0] == 400
    assert orch.route("POST", "/classes", DOGS)[0] == 201
    assert orch.route("POST", "/classes", DOGS)[0] == 409
    assert orch.route("PATCH", "/classes/dogs", {"name": "Good dogs"})[1]["version"] == 2
    assert orch.route("DELETE", "/classes/dogs", None)[0] == 404


def test_a_submitted_class_must_exist(orch):
    status, out = orch.route("POST", "/jobs", {"url": "https://example.com/v", "class_id": "dogs"})
    assert status == 400 and "cats" in out["error"]["message"]
    assert orch.route("POST", "/jobs", {"url": "https://example.com/v", "class_id": "cats"})[0] == 202


def test_an_old_database_gets_the_new_columns(tmp_path):
    path = tmp_path / "old.sqlite3"
    JobStore(path).close()
    db = sqlite3.connect(path)
    for name in ("class_id", "review", "review_reason", "reviewed_at"):
        db.execute(f"ALTER TABLE jobs DROP COLUMN {name}")
    db.execute(
        "INSERT INTO jobs (job_id, status, request, created_at, updated_at) VALUES ('old', 'succeeded', '{}', 1, 1)"
    )
    db.commit()
    db.close()
    row = JobStore(path).require("old")
    assert row["status"] == "succeeded" and row["class_id"] is None and row["review"] is None


# ---------- the real stages ----------


@pytest.fixture
def pipe(tmp_path):
    classes = ClassStore(tmp_path / "classes")
    voice = {"voice_caption": "a calm old man", "speed": 0.7}
    classes.create({**DOGS, "edit": {"voice": {"en": voice}, "prompts": {"persona": "dry"}}})
    return PipelineStages(None, urls={"tts": "http://tts"}, libs=FakeLibs(), classes=classes)


def context(jobs_dir, **request):
    return JobContext("j1", jobs_dir / "j1", JobRequest(target_lang="en", **request))


def test_classify_keeps_a_copy_of_the_class_for_the_later_stages(pipe, jobs_dir):
    ctx = context(jobs_dir)
    assert pipe.run("classify", ctx)["class_id"] == "cats" and pipe.libs.seen.classes == ["cats", "dogs"]
    copy = read(ctx.dir / SNAPSHOT)
    assert copy["id"] == "cats" and copy["version"] == 1 and copy["effective"]["sound"]["sfx_max"] == 4
    assert pipe._pace(ctx) is None  # the usual voice: nothing to adjust


def test_a_forced_class_needs_no_model(pipe, jobs_dir):
    ctx = context(jobs_dir, class_id="dogs")
    assert pipe.lane("classify", ctx) == ("local", "local") and pipe.lane("classify", context(jobs_dir))[1] == "vlm"
    out = pipe.run("classify", ctx)
    assert (out["class_id"], out["reason"], out["classes_version"]) == ("dogs", "forced", {"dogs": 1})
    assert pipe.libs.seen.classes is None
    assert read(ctx.dir / "classify" / "classify.json")["class_id"] == "dogs"
    pipe.classes.patch("dogs", {"status": "disabled"})
    with pytest.raises(StageError, match="disabled"):
        pipe.run("classify", ctx)


def test_the_class_sets_the_voice_and_the_pace(pipe, jobs_dir):
    ctx = context(jobs_dir, class_id="dogs")
    pipe.run("classify", ctx)
    pipe.classes.patch("dogs", {"edit": {"voice": {"en": {"voice_caption": "somebody new"}}}})  # too late for this job
    assert pipe._voice(ctx)[1].voices["en"].voice_caption == "a calm old man"
    assert pipe._pace(ctx).units_per_sec["en"] == pytest.approx(rate("en") / 2)  # 0.7 instead of 1.4
    ctx.request.narration.voice = "asked for"
    assert pipe._voice(ctx)[1].voices["en"].voice_caption == "asked for"


def test_voiceover_option_on_submit_and_rerun(orch, jobs_dir):
    url = "https://example.com/v"
    assert orch.route("POST", "/jobs", {"url": url, "voiceover": "many"})[0] == 400
    run_job(orch.runner, class_id="cats")
    assert orch.route("POST", "/jobs/j1/rerun", {"voiceover": "many"})[0] == 400
    assert orch.route("POST", "/jobs/j1/rerun", {"voiceover": "once"})[0] == 202
    assert orch.store.require("j1")["request"]["voiceover"] == "once"
    code, res = orch.route("POST", "/jobs", {"url": url, "voiceover": "full"})
    assert code == 202 and orch.store.require(res["job_id"])["request"]["voiceover"] == "full"


def test_burned_in_mode_on_submit_and_rerun(orch, jobs_dir):
    url = "https://example.com/v"
    assert orch.route("POST", "/jobs", {"url": url, "captions": {"burned_in_mode": "sharp"}})[0] == 400
    run_job(orch.runner, class_id="cats")
    wrong = [
        {"burned_in_mode": "sharp"},
        {"burned_in_mode": True},
        {"style": "emphasis"},
        "blur",
        {"burned_in_mode": 1},
    ]
    for bad in ({"captions": c} for c in wrong):
        assert orch.route("POST", "/jobs/j1/rerun", bad)[0] == 400, bad
    before = orch.store.require("j1")["request"].get("captions") or {}
    assert orch.route("POST", "/jobs/j1/rerun", {"captions": {"burned_in_mode": "blur"}})[0] == 202
    assert orch.store.require("j1")["request"]["captions"] == {**before, "burned_in_mode": "blur"}
    orch.scheduler.drain(orch.store.claim_next)
    # Left out: the earlier choice stays. null: the class decides again. Other caption options stay either way.
    assert orch.route("POST", "/jobs/j1/rerun", {"voiceover": "once"})[0] == 202
    assert orch.store.require("j1")["request"]["captions"]["burned_in_mode"] == "blur"
    orch.scheduler.drain(orch.store.claim_next)
    assert orch.route("POST", "/jobs/j1/rerun", {"captions": {"burned_in_mode": None}})[0] == 202
    kept = orch.store.require("j1")["request"]["captions"]
    assert kept == {**before, "burned_in_mode": None}
    code, res = orch.route("POST", "/jobs", {"url": url, "captions": {"burned_in_mode": "blur"}})
    assert code == 202 and orch.store.require(res["job_id"])["request"]["captions"]["burned_in_mode"] == "blur"
