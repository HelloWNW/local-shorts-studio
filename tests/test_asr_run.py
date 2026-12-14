"""ASR engine, device fallback runner and `lss asr` CLI, with fake models and workers."""

import io
import json
import os
import sys
import wave

import pytest

from lss.asr import runner
from lss.asr.devices import CPU, Candidate
from lss.asr.engine import transcribe_audio
from lss.cli import main

SR = 16000
U1 = "GPU-00000000-0000-0000-0000-000000000001"


class FakeSeg:
    def __init__(self, start, end, text, words=()):
        self.start, self.end, self.text, self.words = start, end, text, list(words)


class FakeWord:
    def __init__(self, start, end, word, probability):
        self.start, self.end, self.word, self.probability = start, end, word, probability


class FakeModel:
    def __init__(self, probs=(("en", 0.9), ("es", 0.1))):
        self.probs = list(probs)
        self.detect_calls = []
        self.transcribe_calls = []

    def detect_language(self, audio):
        self.detect_calls.append(len(audio))
        return self.probs[0][0], self.probs[0][1], self.probs

    def transcribe(self, audio, **kw):
        self.transcribe_calls.append(kw)
        segs = [FakeSeg(0.5, 1.5, " Hello.", [FakeWord(0.5, 1.5, " Hello.", 0.9)]), FakeSeg(2.0, 3.0, " Bye.")]
        return iter(segs), None


def audio_of(seconds):
    return [0.0] * int(seconds * SR)


# --- engine -----------------------------------------------------------------


def test_engine_speechless_skips_model_load():
    loaded = []
    out = transcribe_audio(
        audio_of(20), load_model=lambda: loaded.append(1), vad=lambda a: [(1.0, 2.0)], min_speech_ratio=0.10
    )
    assert loaded == []
    assert out["speechless"] is True
    assert out["speech_ratio"] == pytest.approx(0.05)
    assert out["segments"] == [] and out["language"] is None
    assert out["duration_sec"] == pytest.approx(20)


def test_engine_detects_language_on_speech_only_windows():
    model = FakeModel()
    # 100 s of audio, 70 s of speech -> language ID on chunks of up to 10 s of speech-only audio, in time order:
    # 0-10, 10-20, 20-30, 30-40 | 60-70, 70-80, 80-90 (the silence 40-60 is never sent)
    out = transcribe_audio(
        audio_of(100), load_model=lambda: model, vad=lambda a: [(0, 40), (60, 90)], min_speech_ratio=0.10
    )
    assert model.detect_calls == [10 * SR] * 7
    assert out["language"] == "en" and out["language_confidence"] == pytest.approx(0.9)
    assert out["speechless"] is False and out["speech_ratio"] == pytest.approx(0.7)
    assert model.transcribe_calls[0]["language"] == "en"
    assert model.transcribe_calls[0]["word_timestamps"] is True
    assert out["segments"][0] == {
        "start": 0.5,
        "end": 1.5,
        "text": "Hello.",
        "words": [{"start": 0.5, "end": 1.5, "word": " Hello.", "probability": 0.9}],
    }
    assert out["segments"][1]["words"] == []
    assert set(out["timings"]) >= {"vad_sec", "load_sec", "language_sec", "transcribe_sec"}


def test_engine_forced_language_skips_detection():
    model = FakeModel()
    out = transcribe_audio(
        audio_of(10), load_model=lambda: model, vad=lambda a: [(0, 10)], language="ko", min_speech_ratio=0.10
    )
    assert model.detect_calls == []
    assert out["language"] == "ko" and out["language_confidence"] is None and out["language_forced"] is True


def test_engine_low_confidence_warns():
    model = FakeModel(probs=(("ko", 0.4), ("ja", 0.35)))
    out = transcribe_audio(audio_of(10), load_model=lambda: model, vad=lambda a: [(0, 10)], min_speech_ratio=0.10)
    assert any("low language confidence" in w for w in out["warnings"])


# --- runner: device fallback ------------------------------------------------

GPU = Candidate("gpu1", "cuda", U1, ("int8_float16", "int8"))


def payload(**kw):
    base = {
        "duration_sec": 10.0,
        "speech_ratio": 0.8,
        "speechless": False,
        "language": "en",
        "language_confidence": 0.95,
        "language_forced": False,
        "segments": [{"start": 0.0, "end": 1.0, "text": "hi", "words": []}],
        "warnings": [],
        "compute_type": "int8",
        "timings": {"load_sec": 1.0},
    }
    return base | kw


def test_runner_falls_back_to_next_device(tmp_path):
    seen = []

    def spawn(cand, request, env):
        seen.append((cand.name, env["CUDA_VISIBLE_DEVICES"], request["device"], request["compute_types"]))
        if cand.kind == "cuda":
            raise runner.WorkerError("CUDA out of memory")
        return payload()

    res = runner.run_asr("clip.wav", [GPU, CPU], model="tiny", work_dir=tmp_path, spawn=spawn, env={"X": "1"})
    assert seen == [("gpu1", U1, "cuda", ["int8_float16", "int8"]), ("cpu", "", "cpu", ["int8"])]
    assert res.device == "cpu" and res.device_uuid is None and res.compute_type == "int8"
    assert [a["device"] for a in res.attempts] == ["gpu1", "cpu"]
    assert res.attempts[0]["ok"] is False and "out of memory" in res.attempts[0]["error"]
    assert res.timings["total_sec"] >= 0
    d = res.to_dict()
    assert d["device"] == "cpu" and d["model"] == "tiny" and d["input"] == "clip.wav"


def test_runner_records_gpu_uuid(tmp_path):
    res = runner.run_asr("a.wav", [GPU, CPU], model="m", work_dir=tmp_path, spawn=lambda c, r, e: payload(), env={})
    assert res.device == "gpu1" and res.device_uuid == U1 and len(res.attempts) == 1


def test_runner_all_devices_fail(tmp_path):
    def spawn(cand, request, env):
        raise runner.WorkerError(f"boom on {cand.name}")

    with pytest.raises(runner.AsrError, match="boom on cpu") as ei:
        runner.run_asr("a.wav", [GPU, CPU], model="m", work_dir=tmp_path, spawn=spawn, env={})
    assert [a["device"] for a in ei.value.attempts] == ["gpu1", "cpu"]


# --- CLI --------------------------------------------------------------------


def fake_result(**kw):
    p = payload(**kw)
    return runner.AsrResult(
        input="x",
        model="tiny",
        device="cpu",
        device_uuid=None,
        compute_type=p.pop("compute_type"),
        attempts=[{"device": "cpu", "ok": True, "error": None, "seconds": 0.1}],
        **p,
    )


def test_cli_asr_writes_srt_and_json(tmp_path, monkeypatch, capsys):
    calls = {}

    def fake_run(input_path, candidates, **kw):
        calls.update(kw, candidates=[c.name for c in candidates])
        return fake_result()

    monkeypatch.setattr(runner, "run_asr", fake_run)
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    rc = main(["asr", str(clip), "--device", "cpu", "--model", "tiny", "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    assert calls["candidates"] == ["cpu"] and calls["model"] == "tiny"
    srt = (tmp_path / "out" / "clip.srt").read_text(encoding="utf-8")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    rec = json.loads((tmp_path / "out" / "clip.asr.json").read_text(encoding="utf-8"))
    assert rec["device"] == "cpu" and rec["language"] == "en"
    assert "en" in capsys.readouterr().out


def test_cli_asr_speechless(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        runner, "run_asr", lambda *a, **k: fake_result(speechless=True, speech_ratio=0.02, language=None, segments=[])
    )
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "quiet.wav"
    clip.write_bytes(b"")
    assert main(["asr", str(clip), "--device", "cpu"]) == 0
    assert "speechless" in capsys.readouterr().out
    assert json.loads((tmp_path / "quiet.asr.json").read_text())["speechless"] is True
    assert not (tmp_path / "quiet.srt").exists()


def test_cli_asr_gpu_device_without_config(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "a.wav"
    clip.write_bytes(b"")
    assert main(["asr", str(clip), "--device", "gpu0"]) == 2
    assert "needs a config" in capsys.readouterr().err


def test_cli_asr_missing_input(tmp_path, capsys):
    assert main(["asr", str(tmp_path / "nope.wav"), "--device", "cpu"]) == 2
    assert "not found" in capsys.readouterr().err


# --- real decode + VAD (needs the `asr` extra; no model download) ----------


def test_worker_flags_generated_silence_as_speechless(tmp_path):
    pytest.importorskip("faster_whisper")
    from lss.asr import worker

    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"\x00\x00" * SR * 3)
    out = worker.run_request(
        {"input": str(path), "model": "tiny", "device": "cpu", "compute_types": ["int8"], "min_speech_ratio": 0.1}
    )
    assert out["speechless"] is True and out["duration_sec"] == pytest.approx(3.0, abs=0.05)
    assert out["compute_type"] is None


# ---------- resident worker ----------
ECHO = """
import json, os, sys
for line in sys.stdin:
    req = json.loads(line)
    if req["input"] == "crash":
        sys.exit(9)
    if req["input"] == "hang":
        import time; time.sleep(60)
    out = {"error": "boom"} if req["input"] == "bad" else {"pid": os.getpid(), "compute_type": "int8"}
    print(json.dumps(out), flush=True)
"""


def resident(**options):
    return runner.ResidentWorker((sys.executable, "-c", ECHO), **options)


def test_resident_worker_serves_several_requests_until_it_is_stopped():
    worker = resident()
    ask = lambda cand=GPU, name="ok": worker(cand, {"input": name}, dict(os.environ))  # noqa: E731
    first = ask()["pid"]
    assert ask()["pid"] == first and worker.device == GPU.name
    assert ask(CPU)["pid"] != first  # another device is another process
    assert worker.stop() is True and worker.stop() is False and worker.device is None


@pytest.mark.parametrize(("name", "message"), [("bad", "boom"), ("crash", "exited 9"), ("hang", "timed out")])
def test_resident_worker_failure_ends_the_process_and_the_next_request_gets_a_new_one(name, message):
    worker = resident(timeout=0.5 if name == "hang" else 30)
    with pytest.raises(runner.WorkerError, match=message):
        worker(GPU, {"input": name}, dict(os.environ))
    worker.timeout = 30
    assert worker(GPU, {"input": "ok"}, dict(os.environ))["compute_type"] == "int8"
    worker.stop()


def test_worker_serve_answers_errors_and_keeps_the_model(monkeypatch):
    from lss.asr import worker

    caches = []

    def run_request(req, cache):
        caches.append(cache)
        if req["input"] == "bad":
            raise RuntimeError("no audio\nstream")
        return {"input": req["input"]}

    monkeypatch.setattr(worker, "run_request", run_request)
    out = io.StringIO()
    worker.serve(['{"input": "a"}\n', '{"input": "bad"}\n', '{"input": "b"}\n'], out)
    answers = [json.loads(x) for x in out.getvalue().splitlines()]
    assert answers == [{"input": "a"}, {"error": "RuntimeError: no audio stream"}, {"input": "b"}]
    assert caches[0] is caches[2]


def test_model_is_loaded_once_per_cache(monkeypatch):
    from types import SimpleNamespace

    from lss.asr.worker import _loader

    made = []
    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=lambda m, **k: made.append(m) or object())
    )
    cache, used = {}, {"compute_type": None}
    first = _loader("turbo", "cpu", ["int8"], {}, cache)()
    assert _loader("turbo", "cpu", ["int8"], used, cache)() is first and used["compute_type"] == "int8"
    assert _loader("small", "cpu", ["int8"], used, cache)() is not first
    assert made == ["turbo", "small"]
