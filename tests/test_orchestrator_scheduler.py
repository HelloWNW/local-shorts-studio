"""Several jobs in flight: batching by model, overlap across GPUs, delivery one by one (fake stages, no GPU)."""

from __future__ import annotations

import threading
import time

import pytest

from lss.orchestrator import store as st
from lss.orchestrator.errors import StageError
from lss.orchestrator.leases import BrokerLeases
from lss.orchestrator.scheduler import Scheduler
from orchestrator_fakes import FakeStages, make_runner

LANES = {
    "fetch": ("net", "net"),
    "asr": ("gpu3", "asr"),
    "highlight": ("gpu1", "text_llm"),
    "reframe": ("gpu3", "reframe"),
    "scene": ("gpu2", "vlm"),
    "subs": ("gpu1", "text_llm"),
    "script": ("gpu1", "text_llm"),
    "tts": ("gpu3", "tts"),
    "fit": ("gpu3", "tts"),
    "render": ("render", "render"),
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


def drain(tmp_path, stages, jobs=("a", "b", "c"), leases=None):
    runner = make_runner(tmp_path, stages)
    if leases:
        runner.leases = leases
    for job_id in jobs:
        runner.store.create(job_id, {"url": "https://example.com/v"})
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
    late = threading.Timer(0.05, runner.store.create, ["b", {"url": "https://example.com/v"}])
    late.start()
    Scheduler(runner).drain(runner.store.claim_next)
    late.join()
    assert runner.store.require("b")["status"] == st.SUCCEEDED
    first_b = min(a for a, _, job, _ in stages.spans if job == "b")
    assert first_b < max(b for _, b, job, _ in stages.spans if job == "a")


class FakeBroker:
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
        return {"gpus": {g: {"leases": self.residents.get(g, [])} for g in ("gpu1", "gpu2", "gpu3")}}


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
    return BrokerLeases(broker, slots=Slot, tts_url="http://tts:8093", tts_loaded=lambda: loaded, poll=0.001)


def test_one_lease_per_batch_and_tts_stays_a_resident(tmp_path):
    resident = {"id": "llm", "owner": "llm-a", "resident": True, "busy": False}
    broker = FakeBroker(residents={"gpu1": [resident]})
    drain(tmp_path, Timeline(), leases=broker_leases(broker))
    asked = [(gpu, what) for op, gpu, what, _ in (e for e in broker.log if e[0] == "request")]
    assert asked.count(("gpu3", "tts")) == 1 and asked.count(("gpu3", "asr")) == 1
    assert ("gpu1", "text_llm") not in asked  # registered already: only marked busy, and unmarked after
    assert ("gpu2", "vlm") in asked
    marks = [e[2] for e in broker.log if e[0] == "busy" and e[1] == "llm"]
    assert marks and marks[0] is True and marks[-1] is False and len(marks) % 2 == 0
    assert sum(e[0] == "release" for e in broker.log) == sum(not e[3] for e in broker.log if e[0] == "request")


def test_waiting_for_a_lease_shows_in_the_job_and_times_out(tmp_path, monkeypatch):
    from lss.orchestrator import runner as rn

    monkeypatch.setitem(rn.STAGES, "asr", rn.StageSpec(0.05, 1, "asr", gpu=True))
    broker = FakeBroker(queued=10**6)
    rows = drain(tmp_path, Timeline(), jobs=("a",), leases=broker_leases(broker))
    assert rows["a"]["status"] == st.DEFERRED and rows["a"]["error"]["code"] == "no_gpu_lease"
    assert broker.log[-1][0] == "release"  # the queued request does not stay behind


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
