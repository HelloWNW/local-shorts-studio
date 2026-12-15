"""Proposed classes: the automatic proposal after out_of_class, sample frames, and what a proposal may not do."""

import json
import shutil
import subprocess

import pytest

from brain_fixtures import fake_slots, make_job
from lss.brain import BrainError, propose_class
from lss.classes import ClassStore
from lss.classes.store import NewClass
from lss.orchestrator import store as st
from lss.orchestrator.http import FileReply
from lss.orchestrator.propose import RETRY_SEC, TRIES, Proposals
from lss.orchestrator.service import Orchestrator
from orchestrator_fakes import make_runner, run_job
from test_orchestrator_classes import EXPECTED, ClassyStages

REPLY = {
    "name": "Dogs",
    "fit": {
        "description": "Videos whose main subject is a dog.",
        "include": ["dogs playing", "dogs with people"],
        "exclude": ["cat videos", "a dog seen only in passing"],
    },
    "voice": {
        "reference": "bubbly",
        "speed": 1.3,
        "ja": {"voice_caption": "元気な若い女性の声。", "style_caption": "明るく話す。", "tag": "[cheerful]"},
        "en": {"voice_caption": "A cheerful young woman.", "style_caption": "Bright.", "tag": "[cheerful]"},
    },
    "subtitles": {"font": "Noto Sans CJK JP", "primary": "#ffffff", "outline": "#101010", "accent": "#FF8800"},
    "frame": {"background": "#202020", "corner_radius_pct": 6},
    "sfx": ["funny", "pop", "funny"],
    "bgm": "upbeat",
    "effects": {
        "cut": "freeze",
        "punch_in": "keywords",
        "text": "pop",
        "keywords": "colour_scale",
        "title": "slide",
        "shake": "yes",
    },  # fmt: skip
    "prompts": {"persona": "A dog lover.", "highlight": "The jump.", "script": "Tease the dog.", "metadata": "Puns."},
}
BODY = {"id": "dogs", "name": "Dogs", "fit": {"description": "Videos whose main subject is a dog."}}


class ProposingStages(ClassyStages):
    """Like the pipeline: `propose_class` asks the (fake) text model."""

    def __init__(self, classes):
        super().__init__(classes)
        self.proposed: list[str] = []
        self.fail: list[BaseException] = []

    def propose_class(self, job_dir):
        self.proposed.append(job_dir.name)
        if self.fail:
            raise self.fail.pop(0)
        return BODY


@pytest.fixture
def orch(tmp_path):
    (tmp_path / "jobs").mkdir()
    runner = make_runner(tmp_path / "jobs", ProposingStages(ClassStore(tmp_path / "classes")))
    return Orchestrator(runner.store, runner)


def held(orch, *job_ids):
    for job_id in job_ids:
        assert run_job(orch.runner, job_id)["status"] == st.OUT_OF_CLASS


def work(orch):
    orch.scheduler.drain(orch.store.claim_next)


def jpg(path, size="320x180"):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=red:s={size}", "-frames:v", "1", str(path)]
    if shutil.which("ffmpeg"):
        subprocess.run(cmd, check=True)
    else:
        path.write_bytes(b"\xff\xd8 not really a jpeg")


# ---------- proposing ----------
def test_first_held_job_proposes_the_class_and_the_second_is_added(orch):
    stages, classes = orch.runner.stages, orch.classes
    held(orch, "j1")
    assert orch._propose_one() is True
    cls = classes.get("dogs")
    assert (cls.status, cls.created_by, cls.proposed_from, cls.version) == ("proposed", "auto", ["j1"], 1)
    assert stages.proposed == ["j1"] and orch._propose_one() is False  # nothing left

    held(orch, "j2")
    assert orch._propose_one() is True and orch._propose_one() is False
    cls = classes.get("dogs")
    assert cls.proposed_from == ["j1", "j2"] and cls.version == 1
    assert stages.proposed == ["j1"]  # no second call to the model


def test_a_proposal_is_not_used_and_triggers_no_rerun(orch):
    held(orch, "j1")
    orch._propose_one()
    assert [c.id for c in orch.classes.candidates()] == ["cats"]
    assert orch.recheck_held() == [] and orch.store.require("j1")["status"] == st.OUT_OF_CLASS
    status, out = orch.route("POST", "/jobs", {"url": "https://example.com/v", "class_id": "dogs"})
    assert status == 400 and out["error"]["code"] == "unknown_class"
    status, out = orch.route("POST", "/jobs/j1/rerun", {"class_id": "dogs"})
    assert status == 400 and out["error"]["code"] == "unknown_class"
    listed = {c["id"]: c["status"] for c in orch.route("GET", "/classes", None)[1]["classes"]}
    assert listed == {"cats": "active", "dogs": "proposed"}


def test_setting_a_proposal_to_draft_rechecks_the_held_jobs(orch):
    held(orch, "j1", "j2")
    while orch._propose_one():
        pass
    orch.runner.stages.calls.clear()
    status, out = orch.route("PATCH", "/classes/dogs", {"status": "draft"})
    assert status == 200 and out["status"] == "draft" and sorted(out["rechecking"]) == ["j1", "j2"]
    work(orch)
    for job_id in ("j1", "j2"):
        row = orch.store.require(job_id)
        assert (row["status"], row["class_id"]) == (st.SUCCEEDED, "dogs")
    cls = orch.classes.get("dogs")
    assert cls.created_by == "auto" and cls.proposed_from == ["j1", "j2"]  # kept: where it came from


def test_owner_classes_are_never_overwritten(orch):
    stages, classes = orch.runner.stages, orch.classes
    held(orch, "j1")
    classes.create({**BODY, "fit": {"description": "The owner's own words."}})  # the classify step missed it
    assert orch.proposals.handle("j1") == "exists" and orch._propose_one() is False
    assert classes.get("dogs").fit.description == "The owner's own words." and stages.proposed == []

    # A proposal that the owner edited but left as a proposal: the next held job adds only its id.
    (classes.dir / "dogs.json").unlink()
    orch.proposals._noted.clear()
    orch._propose_one()
    classes.patch("dogs", {"name": "Doggos", "edit": {"subtitles": {"accent": "#00FF00"}}})
    held(orch, "j2")
    assert orch.proposals.handle("j2") == "added"
    cls = classes.get("dogs")
    assert (cls.name, cls.edit.subtitles.accent, cls.version) == ("Doggos", "#00FF00", 2)
    assert cls.proposed_from == ["j1", "j2"]


def test_a_broken_class_file_is_left_alone(orch):
    held(orch, "j1")
    orch.classes.dir.mkdir(parents=True, exist_ok=True)
    (orch.classes.dir / "dogs.json").write_text("{ half written")
    assert orch.proposals.handle("j1") == "skipped" and orch._propose_one() is False
    assert (orch.classes.dir / "dogs.json").read_text() == "{ half written" and orch.runner.stages.proposed == []


def test_a_failed_proposal_only_logs_and_is_tried_a_few_times(orch):
    stages = orch.runner.stages
    stages.fail = [BrainError("slot down")] * (TRIES + 1)
    held(orch, "j1")
    assert orch._propose_one() is True and orch._propose_one() is False  # waits before the next try
    assert orch.store.require("j1")["status"] == st.OUT_OF_CLASS and "dogs" not in orch.classes.all()
    later = orch.store.clock()
    for _ in range(TRIES):
        later += RETRY_SEC * 2
        orch.store.clock = lambda t=later: t
        orch._propose_one()
    assert len(stages.proposed) == TRIES and orch._propose_one() is False


def test_proposals_wait_while_jobs_are_queued(orch):
    held(orch, "j1")
    orch.store.create("j9", {"url": "https://example.com/v"})
    assert orch._propose_one() is False and orch.runner.stages.proposed == []


def test_the_proposal_holds_the_text_model_lease(orch):
    events = []

    class Leases:
        def hold(self, lane, model, *, timeout, waiting):
            events.append(("hold", lane, model))

        def release(self, lane):
            events.append(("release", lane))

    held(orch, "j1")
    orch.runner.leases = Leases()
    orch._propose_one()
    assert events == [("hold", "main", "script"), ("release", "main")]


def test_without_a_proposer_nothing_happens(tmp_path):
    runner = make_runner(tmp_path, ClassyStages(ClassStore(tmp_path / "classes")))
    orch = Orchestrator(runner.store, runner)
    held(orch, "j1")
    assert orch._propose_one() is False and "dogs" not in orch.classes.all()


# ---------- samples ----------
def test_sample_frame_404_then_200(orch):
    held(orch, "j1", "j2")
    assert orch.route("GET", "/classes/dogs/sample.jpg", None)[0] == 404  # no frame yet
    assert orch.route("GET", "/classes/nope/sample.jpg", None)[0] == 404
    for job_id in ("j1", "j2"):
        for i in range(4):
            jpg(orch.runner.jobs_dir / job_id / "classify" / f"frame_{i}.jpg")
    orch._propose_one()
    orch._propose_one()
    assert orch.route("GET", "/classes/dogs", None)[1]["samples"] == ["j2", "j1"]  # newest first
    status, reply = orch.route("GET", "/classes/dogs/sample.jpg?job=j1", None)
    assert status == 200 and isinstance(reply, FileReply) and reply.content_type == "image/jpeg"
    assert reply.path.is_relative_to(orch.runner.jobs_dir / "j1")
    assert orch.route("GET", "/classes/dogs/sample.jpg?job=other", None)[0] == 404
    assert orch.route("GET", "/classes/dogs/sample.jpg?job=../j1", None)[0] == 400
    assert orch.route("GET", "/classes/dogs/sample.jpg", None)[1].path.parent.parent.name == "j2"
    assert orch.route("GET", "/classes/cats/sample.jpg", None)[0] == 404
    assert orch.route("GET", "/classes/cats", None)[1]["samples"] == []


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_the_sample_is_cropped_to_9_16(orch):
    held(orch, "j1")
    jpg(orch.runner.jobs_dir / "j1" / "classify" / "frame_0.jpg", "640x360")
    path = orch.route("GET", "/classes/dogs/sample.jpg", None)[1].path
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "json"]
    size = json.loads(subprocess.run([*cmd, str(path)], check=True, capture_output=True).stdout)["streams"][0]
    assert path.name == "sample.jpg" and (size["width"], size["height"]) == (202, 360)


def test_jobs_of_the_class_are_samples_too(orch):
    orch.classes.create(BODY)
    assert run_job(orch.runner, "j1")["status"] == st.SUCCEEDED
    assert orch.route("GET", "/classes/dogs", None)[1]["samples"] == []
    jpg(orch.runner.jobs_dir / "j1" / "classify" / "frame_0.jpg")
    assert orch.route("GET", "/classes/dogs", None)[1]["samples"] == ["j1"]
    assert Proposals(orch.store, orch.runner.jobs_dir, orch.classes, None).samples("dogs") == ["j1"]


# ---------- the text model's part ----------
@pytest.fixture
def job(tmp_path):
    found = {"class_id": None, "expected_class": EXPECTED, "reason": "it is a dog", "shows": "A dog jumps."}
    return make_job(tmp_path / "j1", {}, meta={"title": "Lake day"}, classify__classify=found)


def test_propose_class_writes_a_valid_class(job, tmp_path):
    cats = ClassStore(tmp_path / "classes").get("cats")
    with fake_slots(text=[REPLY]) as (slots, fake):
        out = propose_class(job, slots, cats)
    body = out["body"]
    NewClass.model_validate(body)
    new = ClassStore(tmp_path / "classes").propose(body, "j1")
    assert new.id == "dogs" and new.status == "proposed" and new.fit.include == ["dogs playing", "dogs with people"]
    ja = new.edit.voice.ja
    assert (ja.reference, ja.speed, ja.tag) == ("bubbly", 1.3, "[cheerful]")
    assert (new.edit.subtitles.primary, new.edit.subtitles.accent) == ("#FFFFFF", "#FF8800")
    assert new.edit.sound.sfx == {"funny": "all", "pop": "all"}
    assert new.edit.music.bgm == {"upbeat": "all"}
    assert (new.edit.frame.background, new.edit.frame.corner_radius_pct) == ("#202020", 6)
    assert new.edit.prompts.persona == "A dog lover."
    fx = new.edit.effects
    assert (fx.cut, fx.text, fx.keywords, fx.title, fx.shake) == ("freeze", "pop", "colour_scale", "slide", True)
    assert fx.punch_in.model_dump() == {"on": True, "scale": 1.1, "at": "keywords"}
    (prompt,) = fake.prompts()
    for part in ("Lake day", "A dog jumps.", "it is a dog", "id: dogs", "surprise:", "upbeat:", "bubbly", "karaoke"):
        assert part in prompt
    assert out["timings"]["llm"] and out["model"]


def test_bad_colours_get_a_repair_round(job, tmp_path):
    cats = ClassStore(tmp_path / "classes").get("cats")
    broken = {**REPLY, "subtitles": {**REPLY["subtitles"], "accent": "orange"}, "voice": {**REPLY["voice"], "speed": 9}}
    with fake_slots(text=[broken, REPLY]) as (slots, fake):
        body = propose_class(job, slots, cats)["body"]
    assert body["edit"]["subtitles"]["accent"] == "#FF8800"
    assert len(fake.calls("/v1/chat/completions")) == 2


def test_no_expected_class_no_call(tmp_path):
    folder = make_job(tmp_path / "j2", {}, classify__classify={"class_id": "cats"})
    with fake_slots(text=[]) as (slots, _), pytest.raises(BrainError):
        propose_class(folder, slots, ClassStore(tmp_path / "classes").get("cats"))


def test_store_limits_for_proposals(tmp_path):
    classes = ClassStore(tmp_path / "classes")
    for i in range(10):
        classes.propose({**BODY, "id": f"p{i:02d}"}, f"j{i}")
    with pytest.raises(Exception, match="proposed classes"):
        classes.propose({**BODY, "id": "p99"}, "j99")
    classes.create({**BODY, "id": "owner"})  # owner classes are counted apart
    assert classes.add_proposed_from("owner", "j1") is None and classes.add_proposed_from("p00", "j0") is None
