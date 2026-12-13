import http.client
import json
import socket
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from lss.asr.devices import CPU, Candidate
from lss.tts.engine import Engine, EngineError
from lss.tts.service import BadRequest, TtsService, clean_request, make_handler

FAKE = Path(__file__).with_name("tts_fake_server.py")
GPU_A = Candidate("gpu0", "cuda", "GPU-00000000-0000-0000-0000-000000000000", ())
GPU_B = Candidate("gpu1", "cuda", "GPU-00000000-0000-0000-0000-000000000001", ())
SPEECH = "/v1/audio/speech"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def make_engine(monkeypatch):
    engines = []

    def make(plan, candidates=(GPU_A, GPU_B, CPU), **kw):
        monkeypatch.setenv("FAKE_TTS_PLAN", json.dumps({c.uuid or "cpu": plan.get(c.name, "ok") for c in candidates}))
        monkeypatch.setenv("LSS_TTS_API_KEY", "secret")
        kw = {"checkpoint": "org/model", "load_timeout": 20, "free_vram": lambda uuid: 11000} | kw
        e = Engine(list(candidates), command=(sys.executable, str(FAKE), "{port}"), port=free_port(), **kw)
        engines.append(e)
        return e

    yield make
    for e in engines:
        e.unload()


def test_loads_on_first_request_and_keeps_the_child(make_engine):
    e = make_engine({})
    assert e.device is None
    reply = e.request(SPEECH, b'{"a": 1}')
    proc = e._proc
    assert (reply.status, reply.device) == (200, "gpu0")
    got = json.loads(reply.body)
    assert got["path"] == SPEECH and got["body"] == {"a": 1}
    assert got["env"] == {
        "IRODORI_MODEL_DEVICE": "cuda",
        "IRODORI_MODEL_PRECISION": "fp32",
        "IRODORI_HF_CHECKPOINT": "org/model",
        "LSS_TTS_API_KEY": None,
    }
    e.request(SPEECH, b"{}")
    assert e._proc is proc


@pytest.mark.parametrize("failure", ["exit", "oom", "crash"])
def test_device_failure_moves_to_the_next_device(make_engine, failure):
    e = make_engine({"gpu0": failure})
    assert e.request(SPEECH, b"{}").device == "gpu1"
    assert [(a["device"], a["ok"]) for a in e.attempts if not a["ok"]] == [("gpu0", False)]
    assert e.request(SPEECH, b"{}").device == "gpu1"  # stays there


def test_ordinary_server_error_is_returned_not_retried(make_engine):
    e = make_engine({"gpu0": "bug"})
    reply = e.request(SPEECH, b"{}")
    assert (reply.status, reply.device) == (500, "gpu0")


def test_gpu_without_free_vram_is_never_started(make_engine):
    e = make_engine({}, min_free_vram_mb=7000, free_vram=lambda uuid: 1400 if uuid == GPU_A.uuid else 9000)
    assert e.request(SPEECH, b"{}").device == "gpu1"
    assert "only 1400 MiB" in e.attempts[0]["error"]


def test_cpu_is_used_without_a_vram_check(make_engine):
    e = make_engine({}, min_free_vram_mb=7000, free_vram=lambda uuid: 0)
    reply = e.request(SPEECH, b"{}")
    assert reply.device == "cpu"
    assert json.loads(reply.body)["env"]["IRODORI_MODEL_DEVICE"] == "cpu"


def test_all_devices_failing_raises_with_attempts_then_recovers_from_the_top(make_engine):
    e = make_engine({"gpu0": "exit", "gpu1": "oom", "cpu": "exit"})
    for _ in range(2):  # the second call tries every device again
        with pytest.raises(EngineError) as err:
            e.request(SPEECH, b"{}")
        assert [a["device"] for a in err.value.attempts if not a["ok"]] == ["gpu0", "gpu1", "cpu"]
        assert e.device is None


def test_unload_and_idle_unload(make_engine):
    e = make_engine({})
    assert e.unload() is False
    e.request(SPEECH, b"{}")
    proc = e._proc
    assert e.unload_if_idle(60) is False
    assert e.unload_if_idle(0) is True
    assert proc.poll() is not None and e.device is None
    assert e.request(SPEECH, b"{}").device == "gpu0"  # loads again
    assert e.unload() is True


def test_quantized_checkpoint_runs_in_bf16_on_gpu_and_fp32_base_model_on_cpu(make_engine):
    quantized = "org/Model-Quantized/int8-weight-only"
    env = json.loads(make_engine({}, checkpoint=quantized).request(SPEECH, b"{}").body)["env"]
    assert (env["IRODORI_MODEL_PRECISION"], env["IRODORI_HF_CHECKPOINT"]) == ("bf16", quantized)
    env = json.loads(make_engine({}, checkpoint=quantized, candidates=(CPU,)).request(SPEECH, b"{}").body)["env"]
    assert (env["IRODORI_MODEL_PRECISION"], env["IRODORI_HF_CHECKPOINT"]) == ("fp32", "Aratako/Irodori-TTS-v5-Small")


@pytest.mark.parametrize(
    "body",
    [
        None,
        {"input": " "},
        {"input": "a", "voice": "alice"},
        {"input": "a", "stream_format": "sse"},
        {"input": "a", "irodori": {"ref_wav": "/etc/passwd"}},
        {"input": "a", "irodori": {"continuation_wav": "x.wav"}},
        {"input": "a", "irodori": {"lora_adapter": "/models/x"}},
    ],
)
def test_reference_audio_and_unknown_fields_are_refused(body):
    with pytest.raises(BadRequest):
        clean_request(body)


def test_clean_request_forces_the_caption_voice():
    out = clean_request({"input": "hi", "irodori": {"voice_caption": "calm", "seed": 1}})
    assert out["voice"] == "none" and out["irodori"] == {"voice_caption": "calm", "seed": 1}


@pytest.fixture
def serve(make_engine, tmp_path):
    servers = []

    def start(plan, api_key=None):
        service = TtsService(make_engine(plan), api_key=api_key, hf_home=str(tmp_path))
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)

        def call(method, path, body=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=30)
            conn.request(method, path, body, headers or {})
            r = conn.getresponse()
            return r.status, r.headers, r.read()

        return call

    yield start
    for s in servers:
        s.shutdown()
        s.server_close()


def test_http_speech_reports_the_device(serve):
    call = serve({"gpu0": "exit"})
    status, headers, _ = call("POST", SPEECH, json.dumps({"input": "hi"}))
    assert status == 200
    assert headers["X-LSS-TTS-Device"] == "gpu1" and headers["X-Irodori-Seed"] == "7"
    health = json.loads(call("GET", "/health")[2])
    assert health["device"] == "gpu1" and health["loaded"] and health["devices"] == ["gpu0", "gpu1", "cpu"]
    assert health["status"] == "degraded"  # no model files in the fake HF_HOME
    assert "GPU-" not in json.dumps(health)
    assert json.loads(call("POST", "/unload")[2]) == {"unloaded": True}


def test_http_errors(serve):
    call = serve({"gpu0": "exit", "gpu1": "exit", "cpu": "exit"})
    assert call("POST", SPEECH, "{nope")[0] == 400
    assert call("POST", SPEECH, json.dumps({"input": "a", "voice": "bob"}))[0] == 400
    assert call("POST", "/v1/audio/voices", "{}")[0] == 404
    assert call("GET", "/nope")[0] == 404
    status, _, body = call("POST", SPEECH, json.dumps({"input": "hi"}))
    assert status == 503 and json.loads(body)["error"]["class"] == "retryable_device"


def test_bearer_token_guards_posts_but_not_health(serve):
    call = serve({}, api_key="k")
    body = json.dumps({"input": "hi"})
    assert call("POST", SPEECH, body)[0] == 401
    assert call("POST", "/unload", headers={"Authorization": "Bearer wrong"})[0] == 401
    assert call("POST", SPEECH, body, {"Authorization": "Bearer k"})[0] == 200
    assert call("GET", "/health")[0] == 200
