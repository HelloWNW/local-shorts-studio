"""POST /tts/preview on the orchestrator: validation, cache, one at a time, and its turn on the GPU broker."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from lss.config import Config
from lss.gpu.broker import Broker, Sample
from lss.orchestrator.errors import StageError
from lss.orchestrator.http import make_server
from lss.orchestrator.preview import PRIORITY, SAMPLES, TtsPreview, broker_turn
from lss.orchestrator.service import Orchestrator
from orchestrator_fakes import make_runner

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt "
VOICE = {"voice_caption": "a bright young voice", "reference": "cute", "speed": 1.4, "seed": 7}
SECRET_TEXT = "a line nobody should find in the log"


class Speaker:
    def __init__(self, gate: threading.Event | None = None):
        self.calls: list[tuple[str, str]] = []
        self.gate = gate

    def __call__(self, text, voice):
        self.calls.append((text, voice.voice_caption))
        if self.gate:
            self.gate.wait(5)
        return WAV


@pytest.fixture
def logs():
    return []


def make(tmp_path, logs, speaker=None, turn=None):
    speaker = speaker or Speaker()
    preview = TtsPreview(tmp_path / ".tts-preview", speaker, turn=turn, log=lambda e, **kw: logs.append((e, kw)))
    return preview, speaker


def post(preview, body):
    return preview.route("POST", "/tts/preview", body)


@pytest.mark.parametrize(
    "body",
    [
        {"lang": "de", "voice": VOICE},
        {"lang": "ja"},
        {"lang": "ja", "voice": VOICE, "text": "x" * 201},
        {"lang": "ja", "voice": {**VOICE, "ref_wav": "/etc/passwd"}},
        {"lang": "ja", "voice": VOICE, "extra": 1},
        {"lang": "ja", "voice": {**VOICE, "speed": 9}},
        [],
    ],
)
def test_bad_requests_are_refused(tmp_path, logs, body):
    preview, speaker = make(tmp_path, logs)
    status, payload = post(preview, body)
    assert status == 400 and payload["error"]["code"] == "bad_request"
    assert speaker.calls == []


def test_other_paths_and_methods(tmp_path, logs):
    preview, _ = make(tmp_path, logs)
    assert preview.route("POST", "/jobs", {}) is None
    assert preview.route("GET", "/tts/preview", None)[0] == 405


def test_the_sample_line_is_used_and_the_answer_is_cached_by_hash(tmp_path, logs):
    preview, speaker = make(tmp_path, logs)
    status, reply = post(preview, {"lang": "ja", "voice": VOICE})
    assert status == 200 and reply.content_type == "audio/wav" and reply.path.read_bytes() == WAV
    assert speaker.calls == [(SAMPLES["ja"], VOICE["voice_caption"])]
    assert post(preview, {"lang": "ja", "voice": VOICE})[1].path == reply.path
    assert len(speaker.calls) == 1  # from the cache
    post(preview, {"lang": "ja", "voice": {**VOICE, "speed": 1.2}})  # another voice: another file
    post(preview, {"lang": "en", "voice": VOICE})
    post(preview, {"lang": "ja", "voice": VOICE, "text": "another line"})
    assert len(speaker.calls) == 4
    assert len(list((tmp_path / ".tts-preview").glob("*.wav"))) == 4
    assert [kw["cached"] for e, kw in logs if e == "tts_preview"] == [False, True, False, False, False]


def test_the_text_is_never_logged(tmp_path, logs):
    preview, _ = make(tmp_path, logs)
    post(preview, {"lang": "en", "voice": VOICE, "text": SECRET_TEXT})
    post(preview, {"lang": "en", "voice": VOICE, "text": SECRET_TEXT})
    assert logs and SECRET_TEXT not in json.dumps(logs)


def test_one_preview_at_a_time_and_429_for_the_next(tmp_path, logs):
    gate = threading.Event()
    preview, speaker = make(tmp_path, logs, Speaker(gate))
    first = threading.Thread(target=post, args=(preview, {"lang": "ja", "voice": VOICE}))
    first.start()
    while not speaker.calls:
        time.sleep(0.005)
    status, payload = post(preview, {"lang": "en", "voice": VOICE})
    assert status == 429 and payload["retry_after_sec"] > 0
    gate.set()
    first.join(5)
    assert post(preview, {"lang": "en", "voice": VOICE})[0] == 200


def test_failures_are_answers_not_crashes(tmp_path, logs):
    class Down(RuntimeError):
        retryable = True

    def down(text, voice):
        raise Down("tts service unreachable")

    preview, _ = make(tmp_path, logs, down)
    assert post(preview, {"lang": "ja", "voice": VOICE})[0] == 503
    preview, _ = make(tmp_path, logs, lambda t, v: b"<html>")
    assert post(preview, {"lang": "ja", "voice": VOICE})[0] == 503  # not WAV: not cached either
    assert not list((tmp_path / ".tts-preview").glob("*.wav"))

    def no_room():
        raise StageError("no_gpu_lease", "retryable_gpu", "no room")

    preview, speaker = make(tmp_path, logs, turn=no_room)
    assert post(preview, {"lang": "ja", "voice": VOICE})[0] == 503 and speaker.calls == []
    assert SECRET_TEXT not in json.dumps(logs)


def test_the_route_answers_audio_over_http(tmp_path):
    runner = make_runner(tmp_path)
    preview, _ = make(tmp_path, [])
    orch = Orchestrator(runner.store, runner, max_queue=3, idle_sec=0.02, preview=preview)
    server = make_server("orchestrator", orch.route, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        req = urllib.request.Request(
            base + "/tts/preview", data=json.dumps({"lang": "en", "voice": VOICE}).encode(), method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            assert r.headers["Content-Type"] == "audio/wav" and r.read() == WAV
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(base + "/tts/preview", data=b"{}", method="POST"))
        assert e.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


# ---------- the GPU broker ----------
A = "GPU-00000000-0000-0000-0000-00000000000a"


class BrokerAsClient:
    """The real broker's bookkeeping behind the BrokerClient methods."""

    def __init__(self, broker: Broker):
        self.b, self.asked = broker, []

    def status(self):
        return self.b.status()

    def request(self, **body):
        self.asked.append(body)
        return self.b.request(body)

    def get(self, lease_id):
        return self.b.get(lease_id)

    def heartbeat(self, lease_id, **body):
        return self.b.heartbeat(lease_id, body)

    def release(self, lease_id):
        self.b.release(lease_id)


@pytest.fixture
def broker():
    base = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/config.example.yaml").read_text())
    cfg = Config.model_validate(
        {
            "models": base["models"],
            "gpus": {"gpu3": {"uuid": A, "slot": "llm-a"}},
            "placement": {"text_llm": ["gpu3"], "vlm": ["gpu3"], "asr": ["gpu3"], "tts": ["gpu3"]},
            "broker": {"reserve_mb": 1000, "unload_hosts": ["tts"]},
        }
    )
    b = Broker(cfg, smi=lambda: {A: Sample(12000, 0)}, unload=lambda url, body: "ok", sleep=lambda s: None)
    return BrokerAsClient(b)


def ask(client, vram, **more):
    body = {"gpu": "gpu3", "vram_mb": vram, "owner": "orchestrator", "purpose": "reframe", "wait": True, **more}
    return client.b.request({"ttl_sec": 600, **body})


def test_a_preview_without_a_loaded_model_jumps_the_gpu_queue(broker):
    running = ask(broker, 9000)  # a job's work in progress: never stopped
    waiting = ask(broker, 8000)  # the next job line, queued first
    assert waiting["state"] == "queued"
    inside, done = threading.Event(), threading.Event()

    def preview():
        turn = broker_turn(broker, "gpu3", unload_url="http://tts:8093/unload", vram_mb=7500, loaded=lambda: False,
                           poll=0.01)  # fmt: skip
        with turn:
            inside.set()
            done.wait(5)

    t = threading.Thread(target=preview)
    t.start()
    while not broker.asked:
        time.sleep(0.005)
    assert broker.asked[0]["priority"] == PRIORITY and broker.asked[0]["wait"] is True
    assert not inside.is_set()  # it waits for the running one
    queue = broker.b.status()["queue"]
    assert [q["purpose"] for q in queue] == ["tts", "reframe"]  # first in line
    broker.b.release(running["id"])
    assert inside.wait(5)
    assert broker.b.get(waiting["id"])["state"] == "queued"  # the job line comes after the preview
    tts = next(x for x in broker.b.status()["gpus"]["gpu3"]["leases"] if x.get("owner") == "tts")
    assert tts["busy"]
    done.set()
    t.join(5)
    tts = next(x for x in broker.b.status()["gpus"]["gpu3"]["leases"] if x.get("owner") == "tts")
    assert not tts["busy"]  # stays loaded as a resident, free to evict


def test_a_loaded_model_is_used_as_it_is_and_a_lanes_busy_mark_is_left_alone(broker):
    resident = ask(broker, 7500, owner="tts", purpose="tts", ttl_sec=0, unload_url="http://tts:8093/unload")
    broker.b.heartbeat(resident["id"], {"busy": True})  # a job's tts lane is using it
    with broker_turn(broker, "gpu3", unload_url="http://tts:8093/unload", vram_mb=7500, loaded=lambda: True):
        pass
    assert broker.asked == []
    assert broker.b.get(resident["id"])["busy"]  # the lane clears its own mark


def test_no_room_in_time_gives_back_the_queue_entry(broker):
    ask(broker, 9000)
    with pytest.raises(StageError) as e:
        with broker_turn(
            broker, "gpu3", unload_url="http://tts:8093/unload", vram_mb=7500, loaded=lambda: False,
            wait_sec=0.05, poll=0.01,
        ):  # fmt: skip
            pass
    assert e.value.code == "no_gpu_lease"
    assert broker.b.status()["queue"] == []


# ---------- end to end: editor request -> orchestrator -> broker over HTTP ----------
class FakeStages:
    """What service.tts_preview needs of the pipeline stages; the tts client waits on `gate` while it speaks."""

    def __init__(self, loaded: bool, gate: threading.Event, speaking: threading.Event):
        self.urls = {"tts": "http://tts:8093"}
        self.loaded, self.gate, self.speaking = loaded, gate, speaking
        outer = self

        class TtsClient:
            def __init__(self, url, api_key=None, timeout=None):
                pass

            def speech(self, text, voice, preview=False):
                assert preview is True
                outer.speaking.set()
                outer.gate.wait(10)
                return WAV, {}

        self.libs = type("Libs", (), {"use": staticmethod(lambda name: TtsClient)})()

    def lane(self, stage):
        return ["gpu3"]

    def call(self, method, url, body, timeout=None):
        assert url == "http://tts:8093/health"
        return {"loaded": self.loaded}


@pytest.fixture
def e2e(tmp_path, monkeypatch, broker):
    from lss.gpu.server import make_server as broker_server
    from lss.orchestrator.service import tts_preview

    unloaded: list[str] = []
    broker.b._unload = lambda url, body: unloaded.append(url) or "ok"
    gpu_server = broker_server(broker.b, "127.0.0.1", 0)
    threading.Thread(target=gpu_server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LSS_GPU_BROKER_URL", f"http://127.0.0.1:{gpu_server.server_address[1]}")
    servers = [gpu_server]

    def start(loaded: bool):
        gate, speaking = threading.Event(), threading.Event()
        runner = make_runner(tmp_path)
        preview = tts_preview(tmp_path, FakeStages(loaded, gate, speaking))
        orch = Orchestrator(runner.store, runner, max_queue=3, idle_sec=0.02, preview=preview)
        server = make_server("orchestrator", orch.route, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
        servers.append(server)
        answers: list[bytes] = []
        req = urllib.request.Request(
            f"http://127.0.0.1:{server.server_address[1]}/tts/preview",
            data=json.dumps({"lang": "ja", "voice": VOICE}).encode(),
            method="POST",
        )

        def send():
            with urllib.request.urlopen(req, timeout=20) as r:
                answers.append(r.read())

        t = threading.Thread(target=send)
        t.start()
        assert speaking.wait(10)
        return gate, t, answers

    yield start, unloaded
    for s in servers:
        s.shutdown()
        s.server_close()


def tts_lease(broker):
    found = [x for x in broker.b.status()["gpus"]["gpu3"]["leases"] if x.get("owner") == "tts"]
    assert len(found) == 1
    return found[0]


def test_e2e_a_new_preview_lease_is_busy_until_it_has_spoken(e2e, broker):
    start, unloaded = e2e
    gate, t, answers = start(loaded=False)
    tts = tts_lease(broker)
    assert tts["busy"] and tts["priority"] == PRIORITY
    other = ask(broker, 9000)  # needs the tts model's room
    broker.b.schedule()
    assert broker.b.get(other["id"])["state"] == "queued" and unloaded == []  # busy: never evicted mid-preview
    gate.set()
    t.join(10)
    assert answers == [WAV]
    assert not tts_lease(broker)["busy"]  # stays loaded, free to evict now
    broker.b.schedule()
    assert broker.b.get(other["id"])["state"] == "active" and unloaded == ["http://tts:8093/unload"]


def test_e2e_an_idle_resident_is_marked_busy_for_the_preview_and_cleared(e2e, broker):
    resident = ask(broker, 7500, owner="tts", purpose="tts", ttl_sec=0, unload_url="http://tts:8093/unload")
    start, unloaded = e2e
    gate, t, answers = start(loaded=True)
    assert broker.asked == [] and broker.b.get(resident["id"])["busy"]
    other = ask(broker, 9000)
    broker.b.schedule()
    assert broker.b.get(other["id"])["state"] == "queued" and unloaded == []
    gate.set()
    t.join(10)
    assert answers == [WAV] and not broker.b.get(resident["id"])["busy"]
    broker.b.schedule()
    assert broker.b.get(other["id"])["state"] == "active" and unloaded == ["http://tts:8093/unload"]
