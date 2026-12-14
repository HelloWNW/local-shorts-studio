"""asr service: request validation, bundle hints/tracks, outputs, fallback, HTTP layer, runner model choice."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from lss.asr import runner
from lss.asr.devices import CPU, Candidate
from lss.asr.service import AsrService, main, make_handler
from lss.config import Config

U1 = "GPU-00000000-0000-0000-0000-000000000001"
VTT_EN = "WEBVTT\n\n00:00:00.500 --> 00:00:04.000\nHello there.\n"
VTT_JA = "WEBVTT\n\n00:00:00.500 --> 00:00:04.000\nこんにちは。\n"


@pytest.fixture
def jobs(tmp_path):
    src = tmp_path / "jobs" / "job1" / "src"
    (src / "subtitles").mkdir(parents=True)
    (src / "video.mp4").write_bytes(b"x")
    for name, text in [("en.manual.vtt", VTT_EN), ("ja.manual.vtt", VTT_JA), ("en-orig.auto.vtt", VTT_EN),
                       ("ja.auto.vtt", VTT_JA)]:  # fmt: skip
        (src / "subtitles" / name).write_text(text, encoding="utf-8")
    meta = {
        "title": "اردو ویڈیو",
        "description": None,
        "subtitles": [
            {"lang": "en", "kind": "manual", "source_language": True, "file": "subtitles/en.manual.vtt"},
            {"lang": "ja", "kind": "manual", "source_language": False, "file": "subtitles/ja.manual.vtt"},
            {"lang": "de", "kind": "manual", "source_language": False, "file": None, "reason": "failed"},
            {"lang": "en-orig", "kind": "auto", "source_language": True, "file": "subtitles/en-orig.auto.vtt"},
            {"lang": "ja", "kind": "auto", "source_language": False, "file": "subtitles/ja.auto.vtt"},
        ],
    }
    (src / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return tmp_path / "jobs"


def result(**kw):
    words = [{"start": 0.5, "end": 1.0, "word": " Hello", "probability": 0.9},
             {"start": 1.0, "end": 1.5, "word": " there.", "probability": 0.9}]  # fmt: skip
    base = dict(
        input="x", model="small", device="cpu", device_uuid=None, compute_type="int8", duration_sec=5.0,
        speech_ratio=0.8, speechless=False, language="en", language_confidence=0.98, language_forced=False,
        segments=[], warnings=["w1"], timings={"total_sec": 1.0}, attempts=[{"device": "cpu", "ok": True}],
        words=words, sentences=[{"id": 0, "start": 0.5, "end": 1.5, "text": "Hello there.", "language": "en",
                                 "words": [0, 2]}],
        cues=[{"start": 0.5, "end": 1.5, "text": "Hello there.", "words": [0, 2], "sentences": [0]}],
    )  # fmt: skip
    return runner.AsrResult(**(base | kw))


class FakeRun:
    def __init__(self, res=None, error=None):
        self.res, self.error, self.calls = res or result(), error, []

    def __call__(self, media, candidates, **kw):
        self.calls.append({"media": media, "candidates": [c.name for c in candidates], **kw})
        if self.error:
            raise self.error
        return self.res


def svc(jobs, run=None, cfg=None):
    return AsrService(jobs, cfg, run_asr=run or FakeRun())


# --- validation -------------------------------------------------------------


@pytest.mark.parametrize(
    "body,status,code",
    [
        ([], 400, "bad_request"),
        ({}, 400, "bad_request"),
        ({"job_id": "job1", "path": "job1/src/video.mp4"}, 400, "bad_request"),
        ({"job_id": "../etc"}, 400, "bad_request"),
        ({"job_id": "job1", "extra": 1}, 400, "bad_request"),
        ({"path": "../outside.mp4"}, 400, "path_outside_jobs"),
        ({"path": "/etc/passwd"}, 400, "path_outside_jobs"),
        ({"path": "job1"}, 400, "bad_request"),
        ({"job_id": "nojob"}, 404, "input_not_found"),
        ({"path": "job1/src/missing.mp4"}, 404, "input_not_found"),
        ({"job_id": "job1", "language": "English"}, 400, "bad_request"),
        ({"job_id": "job1", "model": "../../x"}, 400, "bad_request"),
        ({"job_id": "job1", "device": "gpu 0"}, 400, "bad_request"),
    ],
)
def test_bad_requests(jobs, body, status, code):
    run = FakeRun()
    st, payload = svc(jobs, run).transcribe(body)
    assert (st, payload["error"]["code"]) == (status, code)
    assert payload["error"]["class"] == "non_retryable_input"
    assert run.calls == []


def test_unknown_gpu_device_is_422(jobs):
    st, payload = svc(jobs).transcribe({"job_id": "job1", "device": "gpu9"})
    assert st == 422 and payload["error"]["code"] == "bad_device"


# --- success path -----------------------------------------------------------


def test_transcribe_job_writes_outputs_and_passes_bundle_hints(jobs):
    run = FakeRun()
    st, out = svc(jobs, run).transcribe({"job_id": "job1"})
    assert st == 200, out
    call = run.calls[0]
    assert call["media"] == jobs.resolve() / "job1" / "src" / "video.mp4"
    assert call["candidates"] == ["cpu"]  # no config -> CPU only
    assert (call["model"], call["cpu_model"]) == ("large-v3-turbo", "small")
    assert call["hints"] == {"script": "Arab", "languages": ["en", "ja"]}
    assert call["twin_default"] == "ur"
    assert [t["file"] for t in call["platform_tracks"]] == ["subtitles/en.manual.vtt", "subtitles/ja.manual.vtt"]
    assert call["platform_tracks"][0]["cues"] == [{"start": 0.5, "end": 4.0, "text": "Hello there."}]

    assert out["files"] == {"srt": "job1/asr/source.srt", "vtt": "job1/asr/source.vtt",
                            "transcript": "job1/asr/transcript.json"}  # fmt: skip
    assert out["srt"].startswith("1\n00:00:00,500 --> 00:00:01,500\nHello there.")
    assert out["vtt"].startswith("WEBVTT")
    assert out["language"] == "en" and out["device"] == "cpu" and out["source"] == "asr"
    assert out["reference_tracks"] == [{"lang": "ja", "file": "subtitles/ja.manual.vtt"}]
    assert "words" not in out and "sentences" not in out

    tj = json.loads((jobs / "job1" / "asr" / "transcript.json").read_text(encoding="utf-8"))
    assert tj["schema"] == 1 and tj["job_id"] == "job1" and tj["input"] == "job1/src/video.mp4"
    assert tj["words"][1]["word"] == " there." and tj["sentences"][0]["words"] == [0, 2]
    assert tj["cues"][0]["sentences"] == [0]
    assert (jobs / "job1" / "asr" / "source.srt").read_text(encoding="utf-8") == out["srt"]
    assert not list((jobs / "job1" / "asr").glob("*.tmp"))


def test_transcribe_by_path_and_overrides(jobs):
    run = FakeRun()
    st, _ = svc(jobs, run).transcribe(
        {"path": "job1/src/video.mp4", "language": "ur", "model": "base", "device": "cpu"}
    )
    assert st == 200
    c = run.calls[0]
    assert (c["model"], c["cpu_model"], c["language"]) == ("base", "base", "ur")


def test_config_placement_models_and_policy_never(jobs):
    cfg = Config.model_validate(
        {
            "allow_cpu_fallback": True,
            "gpus": {"gpu0": {"uuid": U1, "slot": "llm-a"}},
            "placement": {"text_llm": ["gpu0"], "vlm": ["gpu0"], "asr": ["gpu0", "cpu"]},
            "models": {"text_llm": {"file": "t.gguf", "mmproj": "m.gguf"}, "combined": True, "asr_cpu": "base"},
            "asr": {"platform_subtitles": "never", "hi_ur_default": "hi"},
        }
    )
    run = FakeRun()
    st, _ = svc(jobs, run, cfg).transcribe({"job_id": "job1"})
    assert st == 200
    c = run.calls[0]
    assert c["candidates"] == ["gpu0", "cpu"] and c["cpu_model"] == "base" and c["model"] == "large-v3-turbo"
    assert c["platform_tracks"] is None and c["twin_default"] == "hi"


# --- failure paths ----------------------------------------------------------


def test_asr_failure_falls_back_to_original_auto_track(jobs):
    err = runner.AsrError("ASR failed on every device (cpu): boom", [{"device": "cpu", "ok": False}])
    st, out = svc(jobs, FakeRun(error=err)).transcribe({"job_id": "job1"})
    assert st == 200
    assert out["source"] == "platform_auto" and out["platform_track"] == "subtitles/en-orig.auto.vtt"
    assert out["language"] == "en" and any("automatic track" in w for w in out["warnings"])
    tj = json.loads((jobs / "job1" / "asr" / "transcript.json").read_text(encoding="utf-8"))
    assert tj["words"] is None and tj["sentences"][0]["text"] == "Hello there."


def test_asr_failure_without_original_auto_track_is_503(jobs):
    meta_p = jobs / "job1" / "src" / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["subtitles"] = [t for t in meta["subtitles"] if t["lang"] != "en-orig"]  # only the auto-translated ja left
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    err = runner.AsrError("ASR failed on every device (cpu): boom", [{"device": "cpu", "ok": False}])
    st, out = svc(jobs, FakeRun(error=err)).transcribe({"job_id": "job1"})
    assert st == 503 and out["error"]["code"] == "asr_failed" and out["attempts"][0]["device"] == "cpu"
    assert not (jobs / "job1" / "asr" / "transcript.json").exists()


def test_busy_and_internal_error(jobs):
    s = svc(jobs)
    s._busy = True
    st, out = s.transcribe({"job_id": "job1"})
    assert st == 503 and out["error"]["class"] == "busy"
    s._busy = False
    st, out = svc(jobs, FakeRun(error=RuntimeError("kaboom"))).transcribe({"job_id": "job1"})
    assert st == 500 and "kaboom" in out["error"]["message"]


def test_bad_meta_and_track_outside_src_are_warnings(jobs):
    src = jobs / "job1" / "src"
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    meta["subtitles"] = [{"lang": "en", "kind": "manual", "file": "../../secret.vtt"}]
    (src / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    run = FakeRun()
    st, out = svc(jobs, run).transcribe({"job_id": "job1"})
    assert st == 200 and run.calls[0]["platform_tracks"] == []
    assert any("outside src/" in w for w in out["warnings"])
    (src / "meta.json").write_text("{not json", encoding="utf-8")
    st, out = svc(jobs, FakeRun()).transcribe({"job_id": "job1"})
    assert st == 200 and any("meta.json unreadable" in w for w in out["warnings"])


# --- HTTP layer -------------------------------------------------------------


@pytest.fixture
def server(jobs):
    s = svc(jobs)
    # hermetic: no faster-whisper install or model cache needed (CI installs only the dev extra)
    s._runtime = lambda: {"faster_whisper": "1.2.1", "cuda_devices": 0}
    s._models_present = lambda: {"large-v3-turbo": False, "small": True}
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _req(url, data=None, method=None):
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_http_health(server):
    st, h = _req(server + "/health")
    assert st == 200
    assert h["devices"] == ["cpu"] and h["busy"] is False and h["jobs_dir_ok"] is True
    assert h["models"]["cpu"] == "small" and h["status"] == "ok"  # CPU-only: the GPU model is not needed


def test_http_transcribe_and_errors(server):
    st, out = _req(server + "/transcribe", json.dumps({"job_id": "job1"}).encode())
    assert st == 200 and out["language"] == "en"
    assert _req(server + "/transcribe", b"{nope")[0] == 400
    assert _req(server + "/transcribe", b"x" * 20000)[0] == 413
    assert _req(server + "/nope")[0] == 404
    assert _req(server + "/other", b"{}")[0] == 404


def test_main_download_usage(capsys):
    assert main(["download"]) == 2


# --- runner: per-device model and pass-through ------------------------------


def test_runner_uses_cpu_model_on_cpu_and_passes_hints():
    seen = []

    def spawn(cand, request, env):
        seen.append((cand.name, request["model"], request["hints"], request["platform_tracks"]))
        if cand.kind == "cuda":
            raise runner.WorkerError("oom")
        return {"duration_sec": 1.0, "speech_ratio": 0.9, "speechless": False, "language": "en",
                "language_confidence": 0.9, "language_forced": False, "segments": [], "warnings": [],
                "compute_type": "int8", "timings": {}, "words": [], "sentences": [], "cues": []}  # fmt: skip

    gpu = Candidate("gpu0", "cuda", U1, ("int8",))
    res = runner.run_asr(
        "x.wav", [gpu, CPU], model="large-v3-turbo", cpu_model="small", hints={"script": None}, spawn=spawn,
        platform_tracks=[{"file": "f", "lang": "en", "cues": []}],
    )  # fmt: skip
    assert [s[:2] for s in seen] == [("gpu0", "large-v3-turbo"), ("cpu", "small")]
    assert seen[1][2] == {"script": None} and seen[1][3][0]["file"] == "f"
    assert res.model == "small" and res.device == "cpu" and res.source == "asr"


def test_health_degraded_without_runtime_or_needed_model(jobs):
    s = svc(jobs)
    s._runtime = lambda: {"faster_whisper": None, "cuda_devices": 0, "import_error": "No module named 'faster_whisper'"}
    s._models_present = lambda: {"large-v3-turbo": True, "small": True}
    h = s.health()
    assert h["status"] == "degraded" and "import_error" in h
    s._runtime = lambda: {"faster_whisper": "1.2.1", "cuda_devices": 0}
    s._models_present = lambda: {"large-v3-turbo": True, "small": False}  # the CPU model is always needed
    assert s.health()["status"] == "degraded"


def test_health_needs_gpu_model_when_a_gpu_is_placed(jobs):
    cfg = Config.model_validate(
        {
            "gpus": {"gpu0": {"uuid": U1, "slot": "llm-a"}},
            "placement": {"text_llm": ["gpu0"], "vlm": ["gpu0"], "asr": ["gpu0", "cpu"]},
            "models": {"text_llm": {"file": "t.gguf", "mmproj": "m.gguf"}, "combined": True},
        }
    )
    s = svc(jobs, cfg=cfg)
    s._runtime = lambda: {"faster_whisper": "1.2.1", "cuda_devices": 1}
    s._models_present = lambda: {"large-v3-turbo": False, "small": True}
    assert s.health()["status"] == "degraded"
    s._models_present = lambda: {"large-v3-turbo": True, "small": True}
    assert s.health()["status"] == "ok"


# --- resident model ---------------------------------------------------------


class FakeWorker:
    device = None

    def stop(self):
        was, self.device = self.device, None
        return was is not None


def test_model_stays_loaded_only_when_asked_and_unload_frees_it(jobs):
    run = FakeRun()
    s = svc(jobs, run)
    s.worker = worker = FakeWorker()
    worker.device = "gpu0"
    assert s.transcribe({"job_id": "job1", "keep_loaded": True})[0] == 200
    assert run.calls[0]["spawn"] is worker and s.health()["loaded"] is True
    assert s.unload() == {"unloaded": True} and s.unload() == {"unloaded": False}
    worker.device = "gpu0"
    assert s.transcribe({"job_id": "job1"})[0] == 200 and s.health()["loaded"] is False
    assert s.transcribe({"job_id": "job1", "keep_loaded": "yes"})[0] == 400


def test_http_unload(server):
    req = urllib.request.Request(server + "/unload", data=b"{}", method="POST")
    with urllib.request.urlopen(req) as r:
        assert json.loads(r.read()) == {"unloaded": False}
