"""Several jobs in flight: batching by model, overlap across GPUs, delivery one by one (fake stages, no GPU)."""

from __future__ import annotations

import shutil
import threading
import time
from types import SimpleNamespace

import pytest

from lss.gpu.client import BrokerError
from lss.orchestrator import store as st
from lss.orchestrator.errors import StageError
from lss.orchestrator.leases import BrokerLeases
from lss.orchestrator.request import JobRequest
from lss.orchestrator.runner import write_json
from lss.orchestrator.scheduler import NEEDS, Scheduler
from lss.orchestrator.share import Shared, share_key, source_id
from lss.orchestrator.store import JobStore
from orchestrator_fakes import FakeStages, make_runner, read, run_job

LANES = {
    "fetch": ("net", "net"),
    "asr": ("gpu3", "asr"),
    "classify": ("gpu2", "vlm"),
    "highlight": ("gpu1", "text_llm"),
    "reframe": ("gpu3", "reframe"),
    "scene": ("gpu2", "vlm"),
    "locate": ("gpu2", "vlm"),
    "ocr": ("ocr", "ocr"),
    "subs": ("gpu1", "text_llm"),
    "script": ("gpu1", "text_llm"),
    "tts": ("gpu3", "tts"),
    "fit": ("gpu3", "tts"),
    "render": ("render", "render"),
    "qa": ("qa", "qa"),
}
STAGE_SEC = 0.1  # long enough that bookkeeping between stages does not matter


class Timeline(FakeStages):
    """Records (start, end, job, stage) of every call; each takes a moment so that overlap shows."""

    def __init__(self, lanes=LANES):
        super().__init__()
        self.lanes = lanes
        self.spans: list[tuple[float, float, str, str]] = []

    def run(self, name, ctx):
        start = time.monotonic()
        out = super().run(name, ctx)
        time.sleep(STAGE_SEC)
        self.spans.append((start, time.monotonic(), ctx.job_id, name))
        return out


def drain(tmp_path, stages, jobs=("a", "b", "c"), leases=None, url="https://example.com/{}", **request):
    runner = make_runner(tmp_path, stages)
    if leases:
        runner.leases = leases
    for job_id in jobs:
        runner.store.create(job_id, {"url": url.format(job_id), **request})
    Scheduler(runner).drain(runner.store.claim_next)
    return {j: runner.store.require(j) for j in jobs}


def on_lane(stages, lane):
    return [(job, stage) for _, _, job, stage in sorted(stages.spans) if stages.lanes[stage][0] == lane]


def test_three_jobs_are_batched_by_model_and_overlap_across_gpus(tmp_path):
    stages = Timeline()
    rows = drain(tmp_path, stages)
    assert {r["status"] for r in rows.values()} == {st.SUCCEEDED}

    # Batched: all of one model's work, then the next. No job-by-job reloading.
    gpu3 = [stage for _, stage in on_lane(stages, "gpu3")]
    assert gpu3[:3] == ["asr"] * 3 and gpu3.index("tts") > max(i for i, s in enumerate(gpu3) if s == "reframe")
    # gpu1 runs highlight, subs and script on one model, in any order: nothing is reloaded there.

    # One thing at a time on each GPU, several GPUs at once.
    spans = sorted(stages.spans)
    for lane in ("gpu1", "gpu2", "gpu3"):
        mine = [(a, b) for a, b, _, s in spans if LANES[s][0] == lane]
        assert all(first[1] <= second[0] for first, second in zip(mine, mine[1:], strict=False))
    overlaps = {
        frozenset((LANES[x[3]][0], LANES[y[3]][0]))
        for x in spans
        for y in spans
        if x[0] < y[1] and y[0] < x[1] and LANES[x[3]][0] != LANES[y[3]][0]
    }
    assert any({"gpu1", "gpu3"} <= pair or {"gpu1", "gpu2"} <= pair for pair in overlaps)

    # Each video has its own delivery time and a timeline.
    assert len({r["finished_at"] for r in rows.values()}) == 3
    assert all({"start", "end", "lane"} <= set(t) for r in rows.values() for t in r["timings"].values())
    assert all((tmp_path / j / "result.json").is_file() for j in rows)


def test_on_one_gpu_nothing_overlaps_and_models_are_still_batched(tmp_path):
    lanes = {s: ("gpu0", m) if lane.startswith("gpu") else (lane, m) for s, (lane, m) in LANES.items()}
    stages = Timeline(lanes)
    drain(tmp_path, stages)
    models = [lanes[stage][1] for _, stage in on_lane(stages, "gpu0")]
    swaps = sum(a != b for a, b in zip(models, models[1:], strict=False))
    assert swaps <= 8  # one job after the other would be about 6 per job


def test_one_failing_job_does_not_stop_the_others(tmp_path):
    stages = Timeline()
    stages.plan["asr"] = [StageError("bad", "non_retryable_input", "no audio")]
    rows = drain(tmp_path, stages)
    assert [r["status"] for r in rows.values()] == [st.FAILED, st.SUCCEEDED, st.SUCCEEDED]


def test_a_job_submitted_while_others_run_joins_them(tmp_path):
    stages = Timeline()
    runner = make_runner(tmp_path, stages)
    runner.store.create("a", {"url": "https://example.com/v"})
    late = threading.Timer(0.05, runner.store.create, ["b", {"url": "https://example.com/w"}])
    late.start()
    Scheduler(runner).drain(runner.store.claim_next)
    late.join()
    assert runner.store.require("b")["status"] == st.SUCCEEDED
    first_b = min(a for a, _, job, _ in stages.spans if job == "b")
    assert first_b < max(b for _, b, job, _ in stages.spans if job == "a")


class FakeBroker:
    capacity = 0  # 0: the models of a GPU do not fit together

    def __init__(self, residents=None, queued=0):
        self.log: list[tuple] = []
        self.residents = residents or {}
        self.queued, self.n = queued, 0

    def request(self, **body):
        self.n += 1
        lease = {"id": f"l{self.n}", "state": "queued" if self.queued else "active"}
        self.log.append(("request", body["gpu"], body["purpose"], bool(body.get("unload_url"))))
        return lease

    def get(self, lease_id):
        self.queued -= 1
        return {"id": lease_id, "state": "queued" if self.queued > 0 else "active"}

    def release(self, lease_id):
        self.log.append(("release", lease_id))

    def heartbeat(self, lease_id, **body):
        self.log.append(("busy", lease_id, body.get("busy")))

    def status(self):
        gpus = ("gpu1", "gpu2", "gpu3")
        return {"gpus": {g: {"leases": self.residents.get(g, []), "capacity_mb": self.capacity} for g in gpus}}


class NoRoomThenRoom(FakeBroker):
    def __init__(self, refusals):
        super().__init__()
        self.refusals, self.bodies = refusals, []

    def request(self, **body):
        if self.refusals:
            self.refusals -= 1
            raise RuntimeError("not enough free VRAM")
        self.bodies.append(body)
        return super().request(**body)


def test_tts_registers_as_resident_waits_for_room_and_is_only_marked_idle_afterwards():
    broker, waited = NoRoomThenRoom(2), []
    leases = broker_leases(broker, loaded=True)
    leases.hold("gpu3", "tts", timeout=5, waiting=lambda: waited.append(True))
    leases.release("gpu3")
    (body,) = broker.bodies
    assert body["owner"] == "tts" and body["ttl_sec"] == 0 and body["adopt"] is True
    assert body["unload_url"] == "http://tts:8093/unload" and len(waited) == 2
    assert [e[2] for e in broker.log if e[0] == "busy"] == [True, False]
    assert not [e for e in broker.log if e[0] == "release"]


class Slot:
    class cfg:
        gpus = {
            "gpu1": type("G", (), {"slot": "llm-a"}),
            "gpu2": type("G", (), {"slot": "llm-b"}),
        }

    strata = False

    def is_strata(self, slot):
        return self.strata and slot == "llm-a"

    def model_on(self, slot, task):
        return "gemma" if self.is_strata(slot) else task

    def client(self, slot):
        return type("C", (), {"loaded": lambda self: []})()


def broker_leases(broker, loaded=False):
    urls = {"tts": "http://tts:8093", "asr": "http://asr:8091"}
    return BrokerLeases(broker, slots=Slot, urls=urls, loaded=lambda service: loaded, poll=0.001)


def test_one_lease_per_batch_and_asr_and_tts_stay_residents(tmp_path):
    resident = {"id": "llm", "owner": "llm-a", "resident": True, "busy": False}
    broker = FakeBroker(residents={"gpu1": [resident]})
    drain(tmp_path, Timeline(), leases=broker_leases(broker))
    asked = [(gpu, what) for op, gpu, what, _ in (e for e in broker.log if e[0] == "request")]
    assert asked.count(("gpu3", "reframe")) == 1
    assert {e[2] for e in broker.log if e[0] == "request" and e[3]} == {"asr", "tts", "vlm"}
    assert ("gpu1", "text_llm") not in asked  # registered already: only marked busy, and unmarked after
    assert ("gpu2", "vlm") in asked
    marks = [e[2] for e in broker.log if e[0] == "busy" and e[1] == "llm"]
    assert marks and marks[0] is True and marks[-1] is False and len(marks) % 2 == 0
    assert sum(e[0] == "release" for e in broker.log) == sum(not e[3] for e in broker.log if e[0] == "request")


def test_waiting_for_a_lease_shows_in_the_job_and_times_out(tmp_path, monkeypatch):
    from lss.orchestrator import runner as rn

    monkeypatch.setitem(rn.STAGES, "reframe", rn.StageSpec(0.05, 1, "reframe", gpu=True))
    broker = FakeBroker(queued=10**6)
    rows = drain(tmp_path, Timeline(), jobs=("a",), leases=broker_leases(broker))
    assert rows["a"]["status"] == st.DEFERRED and rows["a"]["error"]["code"] == "no_gpu_lease"
    assert [e for e in broker.log if e[0] == "release"]  # the queued request does not stay behind


def test_another_workers_busy_mark_is_left_alone(tmp_path):
    held = {"id": "llm", "owner": "llm-a", "resident": True, "busy": True}
    broker = FakeBroker(residents={"gpu1": [held]})
    drain(tmp_path, Timeline(), jobs=("a",), leases=broker_leases(broker))
    assert not [e for e in broker.log if e[:2] == ("busy", "llm")]


@pytest.mark.parametrize("lane", ["cpu", "net"])
def test_no_lease_without_a_gpu_model(lane):
    broker = FakeBroker()
    broker_leases(broker).hold(lane, "asr" if lane == "cpu" else "net", timeout=1, waiting=lambda: None)
    assert broker.log == []


@pytest.mark.parametrize(
    ("strata", "url", "name"),
    [(False, "http://llm-a:8080/models/unload", "text_llm"), (True, "http://llm-a:8080/v1/unload", "gemma")],
)
def test_text_resident_registers_the_unload_call_of_its_server(monkeypatch, strata, url, name):
    monkeypatch.setattr(Slot, "strata", strata)
    sent = {}
    broker = FakeBroker()
    monkeypatch.setattr(broker, "request", lambda **body: sent.update(body) or {"id": "l1", "state": "active"})
    broker_leases(broker, []).hold("gpu1", "text_llm", timeout=1, waiting=lambda: None)
    assert (sent["unload_url"], sent["unload_body"], sent["owner"]) == (url, {"model": name}, "llm-a")


def test_a_refused_request_is_not_mistaken_for_a_full_gpu():
    class Refusing(FakeBroker):
        def request(self, **body):
            raise BrokerError("unload_url must be ...", 400)

    with pytest.raises(StageError, match="unload_url"):
        broker_leases(Refusing()).hold("gpu3", "asr", timeout=60, waiting=lambda: pytest.fail("waited"))


# ---------- one lane per model when they all fit on the GPU ----------
class Roomy(FakeBroker):
    capacity = 12000


def test_models_that_fit_together_run_side_by_side_and_the_oldest_job_goes_first(tmp_path):
    stages, broker = Timeline(), Roomy()
    rows = drain(tmp_path, stages, jobs=("a", "b", "c", "d"), leases=broker_leases(broker))
    assert {r["status"] for r in rows.values()} == {st.SUCCEEDED}
    # reframe of the first job does not wait for the ASR of the others
    starts = {(job, stage): a for a, _, job, stage in stages.spans}
    asr_done = max(b for _, b, _, stage in stages.spans if stage == "asr")
    assert starts["a", "reframe"] < asr_done
    assert {t["lane"] for t in rows["a"]["timings"].values()} == {"net", "ocr", "gpu1", "gpu2", "gpu3", "render", "qa"}
    for stage in ("script", "tts", "render"):
        assert [job for _, _, job, s in sorted(stages.spans) if s == stage] == ["a", "b", "c", "d"]
    # fit needs nothing but its turn on the tts lane: it must not wait for the other jobs' voices
    assert starts["a", "fit"] < starts["b", "tts"]
    # its lease is given back when nothing is ready, not held for the next one
    assert [e for e in broker.log if e[0] == "request" and e[2] == "reframe"]
    assert sum(e[0] == "release" for e in broker.log) == sum(e[0] == "request" and not e[3] for e in broker.log)


def test_models_that_do_not_fit_keep_taking_turns():
    leases = broker_leases(Roomy())
    assert leases.fits("gpu3", {"asr", "tts", "reframe"}) and not leases.fits("gpu3", {"tts", "vlm"})
    assert not leases.fits("no-such-gpu", {"asr"})


def test_renders_run_two_at_a_time_when_configured(tmp_path):
    stages = Timeline()
    stages.render_slots = 2
    meet = threading.Barrier(2, timeout=5)  # breaks unless two run at the same time
    stages.plan["render"] = [lambda ctx: meet.wait() and None] * 2
    rows = drain(tmp_path, stages, jobs=("a", "b"))
    assert {r["status"] for r in rows.values()} == {st.SUCCEEDED}


# ---------- jobs on the same source ----------
class Writing(Timeline):
    """Stages that leave files, like the real ones."""

    FILES = {"fetch": "src", "asr": "asr", "highlight": "highlight", "reframe": "reframe", "scene": "scene"}
    cut = {"start": 0.0, "end": 12.0}

    def run(self, name, ctx):
        out = super().run(name, ctx)
        if name in self.FILES:
            folder = ctx.dir / self.FILES[name]
            folder.mkdir()
            (folder / "media.bin").write_bytes(b"x")
            write_json(folder / "record.json", {"file": f"{ctx.job_id}/{name}"})
            if name == "highlight":
                write_json(folder / "segments.json", {"segments": [self.cut]})
            if name == "scene":
                write_json(folder / "scene.json", {"frames": [f"{ctx.job_id}/scene/frame_0.jpg"]})
        if name == "locate":  # adds to the record of the scene stage
            path = ctx.dir / "scene" / "scene.json"
            write_json(path, read(path) | {"located": True})
        return out


SHARED = {"fetch", "asr", "reframe", "scene", "locate"}
SAME = "https://example.com/reel/1?igsh={}"


def ran(stages, job):
    return {s for _, _, j, s in stages.spans if j == job}


def test_the_second_language_reuses_everything_that_does_not_depend_on_it(tmp_path):
    stages = Writing()
    rows = drain(tmp_path, stages, jobs=("a", "b"), url=SAME)
    assert {r["status"] for r in rows.values()} == {st.SUCCEEDED}
    assert SHARED <= ran(stages, "a") and not SHARED & ran(stages, "b")
    assert {"highlight", "subs", "script", "tts", "fit", "render"} <= ran(stages, "b")
    assert all(rows["b"]["timings"][s]["shared_from"] == "a" for s in SHARED)
    assert read(tmp_path / "b" / "reframe" / "record.json") == {"file": "b/reframe"}
    assert read(tmp_path / "a" / "reframe" / "record.json") == {"file": "a/reframe"}
    assert (tmp_path / "b" / "scene" / "media.bin").read_bytes() == b"x"
    assert read(tmp_path / "b" / "scene" / "scene.json") == {"frames": ["b/scene/frame_0.jpg"], "located": True}


def test_locating_text_lets_the_next_scene_go_first_and_the_script_does_not_wait(tmp_path):
    stages = Timeline()
    rows = drain(tmp_path, stages, jobs=("a", "b"), leases=broker_leases(Roomy()))
    assert {r["status"] for r in rows.values()} == {st.SUCCEEDED}
    spans = {(job, stage): (a, b) for a, b, job, stage in stages.spans}
    assert spans["a", "locate"][1] <= spans["a", "render"][0]
    assert NEEDS["script"] == ("reframe", "scene", "subs")
    turn = Scheduler._turn
    done = {"a": {"scene"}, "b": set()}
    fake = SimpleNamespace(_done=lambda job: done[job.name])
    a, b = SimpleNamespace(name="a", number=1), SimpleNamespace(name="b", number=2)
    queue = [(a, "locate", "vlm"), (b, "scene", "vlm")]
    assert min(queue, key=lambda x: turn(fake, x)) == queue[1]
    done["a"] = {"scene", "fit"}  # now the render waits for it
    assert min(queue, key=lambda x: turn(fake, x)) == queue[0]


def test_another_spoken_language_or_cut_is_not_shared(tmp_path):
    ctx = JobRequest(url="https://example.com/v")
    other = JobRequest(url="https://example.com/v", source_lang="tr")
    assert share_key("fetch", tmp_path, ctx) == share_key("fetch", tmp_path, other)
    assert share_key("asr", tmp_path, ctx) != share_key("asr", tmp_path, other)
    assert share_key("reframe", tmp_path, ctx) is None  # no cut yet
    write_json(tmp_path / "highlight" / "segments.json", {"segments": [{"start": 0, "end": 5}]})
    first = share_key("reframe", tmp_path, ctx)
    write_json(tmp_path / "highlight" / "segments.json", {"segments": [{"start": 1, "end": 5}]})
    assert first and share_key("reframe", tmp_path, ctx) != first
    assert share_key("script", tmp_path, ctx) is None and share_key("fetch", tmp_path, JobRequest()) is None


def test_source_id_keeps_what_names_the_video():
    assert source_id("https://Example.com/watch/?v=1&si=abc&utm_source=x#t=3") == "https://example.com/watch?v=1"
    assert source_id("https://example.com/watch?v=1") != source_id("https://example.com/watch?v=2")


def test_when_the_first_job_fails_the_second_does_the_work_itself(tmp_path):
    stages = Writing()
    stages.plan["asr"] = [StageError("bad", "non_retryable_input", "no audio")]
    rows = drain(tmp_path, stages, jobs=("a", "b"), url=SAME)
    assert [r["status"] for r in rows.values()] == [st.FAILED, st.SUCCEEDED]
    assert "asr" in ran(stages, "b") and "fetch" not in ran(stages, "b")


def test_a_vanished_result_is_made_again(tmp_path):
    stages = Writing()
    stages.plan["highlight"] = [lambda ctx: shutil.rmtree(ctx.dir / "src")]  # gone before b gets to copy it
    runner = make_runner(tmp_path, stages)
    scheduler = Scheduler(runner)
    runner.store.create("a", {"url": SAME.format(1)})
    scheduler.drain(runner.store.claim_next)
    runner.store.create("b", {"url": SAME.format(2)})
    scheduler.drain(runner.store.claim_next)
    assert runner.store.require("b")["status"] == st.SUCCEEDED
    assert "fetch" in ran(stages, "b") and "asr" not in ran(stages, "b")


def test_shared_results_expire():
    now = [0.0]
    shared = Shared(clock=lambda: now[0], max_age_sec=10)
    shared.begin(("fetch",), "a")
    assert shared.in_progress(("fetch",)) and shared.donor(("fetch",)) is None
    shared.end(("fetch",), "a", ok=True)
    assert shared.donor(("fetch",)) == "a"
    now[0] = 11
    assert shared.donor(("fetch",)) is None


# ---------- waiting and working ----------
def test_a_stage_records_when_it_was_ready_and_what_it_waited_for(tmp_path):
    stages = Timeline()
    rows = drain(tmp_path, stages, jobs=("a", "b"), leases=broker_leases(Roomy()))
    first, second = rows["a"]["timings"]["fetch"], rows["b"]["timings"]["fetch"]
    assert first["wait_sec"] < STAGE_SEC <= second["wait_sec"]
    assert second["queued_at"] + second["wait_sec"] == pytest.approx(second["start"], abs=0.03)
    assert second["work_sec"] == pytest.approx(second["seconds"], abs=0.02)
    assert rows["a"]["live"] == {}


def test_waits_inside_a_stage_count_as_waiting(tmp_path):
    runner = make_runner(tmp_path, busy_poll_sec=0.1)
    runner.stages.plan["asr"] = [StageError("busy", "busy", "other job")]
    runner.stages.plan["render"] = [{"timings": {"gpu_wait_sec": 0.0}, "gpu": "gpu2"}]
    timings = run_job(runner)["timings"]
    assert timings["asr"]["wait_sec"] >= 0.1 and timings["asr"]["work_sec"] < timings["asr"]["seconds"]
    assert timings["render"]["gpu"] == "gpu2"


def test_a_waiting_and_a_running_stage_are_visible_while_they_last(tmp_path):
    stages, seen = Timeline(), {}
    runner = make_runner(tmp_path, stages)
    stages.plan["asr"] = [lambda ctx: seen.update(runner.store.require(ctx.job_id)["live"]) or {}]
    runner.store.create("a", {"url": "https://example.com/v"})
    Scheduler(runner).drain(runner.store.claim_next)
    assert set(seen) == {"asr"} and seen["asr"]["queued_at"] <= seen["asr"]["start"] and seen["asr"]["lane"] == "gpu3"


def test_a_database_of_an_older_version_is_upgraded(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    store = JobStore(path)
    store.create("a", {})
    store._db.execute("ALTER TABLE jobs DROP COLUMN live")
    store.close()
    assert JobStore(path).require("a")["live"] == {}
