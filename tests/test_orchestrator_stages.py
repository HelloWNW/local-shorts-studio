"""PipelineStages against fake services over real HTTP, with fake in-process libraries."""

import wave
from types import SimpleNamespace

import pytest

from lss.config import Config
from lss.orchestrator import store as st
from lss.orchestrator.errors import StageError
from lss.orchestrator.request import JobRequest
from lss.orchestrator.runner import write_json
from lss.orchestrator.stages import Libraries, PipelineStages, service_urls
from lss.slots.client import SlotError
from orchestrator_fakes import FakeServices, make_runner, read, run_job, svc_error


class Client:
    def __init__(self, healthy=True, models=()):
        self.healthy, self.models = healthy, list(models)

    def health(self):
        return self.healthy

    def loaded(self):
        return list(self.models)

    def unload(self, model):
        self.models.remove(model)

    def wait_unloaded(self, model):
        assert model not in self.models


class Slots:
    def __init__(self, text="llm-a", vlm="llm-b", **clients):
        self.map = {"text_llm": text, "vlm": vlm}
        self.clients = {"llm-a": Client(), "llm-b": Client()} | {k.replace("_", "-"): v for k, v in clients.items()}

    def slot_for(self, task):
        return self.map[task]

    def candidates(self, task):
        return [self.map[task]]

    def client(self, slot):
        return self.clients[slot]


class FakeLibs(Libraries):
    """Writes what lss.brain, lss.subs, lss.tts and lss.render write."""

    def __init__(self, slots=None, *, speechless=False, line="A short comment"):
        slots = slots or Slots()
        self.seen = SimpleNamespace(highlight=None, shortened=[], stretched=[])

        def highlight(job, slots, req):
            self.seen.highlight = req
            seg = {"start": 1.0, "end": 13.5, "reason": "funny", "title": "T"}
            write_json(job / "highlight" / "segments.json", {"segments": [seg], "speechless": speechless})
            return {"model": "text-model"}

        def subs(job, slots, lang):
            (job / "subs").mkdir(exist_ok=True)
            text = "" if speechless else "1\n00:00:00,000 --> 00:00:01,000\nhi\n"
            (job / "subs" / "subs.srt").write_text(text)
            write_json(job / "subs" / "cues.json", {"lang": lang, "cues": []})
            return {"backend": "local_llm"}

        def script(job, slots, lang):
            lines = [{"start": 0.0, "end": 2.0, "text": line}]
            write_json(job / "narration" / "script.json", {"lang": lang, "lines": lines, "title": "Hook"})
            return {"model": "text-model"}

        def tts_job(job, cfg, base_url):
            s = read(job / "narration" / "script.json")
            lines = []
            for i, x in enumerate(s["lines"]):
                wav = f"narration/line_{i}.wav"
                lines.append({"i": i, **x, "wav": wav, "duration": tts_line(x["text"], "", job / wav)})
            write_json(job / "narration" / "narration.json", {"lang": s["lang"], "lines": lines})
            return {"engine": "irodori-tts-v5"}

        def tts_line(text, lang, wav, **kw):
            with wave.open(str(wav), "wb") as w:
                w.setparams((1, 2, 8000, 0, "NONE", ""))
                w.writeframes(b"\0\0" * 800 * len(text))
            return len(text) / 10

        def shorten(slots, text, max_sec, lang):
            self.seen.shortened.append((max_sec, lang))
            return text[: int(max_sec * 10)]

        super().__init__(
            open_slots=lambda cfg: slots,
            highlight=highlight,
            highlight_request=lambda **kw: kw,
            scene=lambda job, slots: {"model": "vision-model"},
            script=script,
            shorten=shorten,
            captions=lambda lines, lang, durations: [],
            subs=subs,
            tts_job=tts_job,
            tts_line=tts_line,
            stretch=lambda wav, f: self.seen.stretched.append(f) or 2.0,
        )


def pipeline(tmp_path, services, libs=None, cfg=None):
    return make_runner(tmp_path, PipelineStages(cfg, urls=services.urls, libs=libs or FakeLibs()))


def test_url_to_video(tmp_path):
    libs = FakeLibs(line="x" * 45)
    with FakeServices(tmp_path) as services:
        job = run_job(pipeline(tmp_path, services, libs), target_lang="en", focus="the jump", source_lang="es")
    assert job["status"] == st.SUCCEEDED, job["error"]
    assert services.requests == [
        ("/fetch", {"url": "https://example.com/v", "job_id": "j1"}),
        ("/transcribe", {"job_id": "j1", "language": "es"}),
        ("/reframe", {"job_id": "j1", "start": 1.0, "end": 13.5}),
        ("/render", {"job_id": "j1"}),
    ]
    assert libs.seen.highlight["focus"] == "the jump" and libs.seen.highlight["lang"] == "en"
    assert libs.seen.shortened == [(2.0, "en")]
    result = read(tmp_path / "j1" / "result.json")
    clip = result["clips"][0]
    assert clip["title"] == "Hook" and clip["duration_sec"] == 12.5 and clip["file"] == "out/final.mp4"
    assert clip["source_range"] == {"start": 1.0, "end": 13.5} and clip["source_lang"] == "en"
    assert clip["subtitles"].startswith("1\n") and clip["subtitles_lang"] == "en"
    assert clip["narration_script"] == "x" * 20
    assert clip["credits"] == ["Narration: Irodori-TTS (Aratako, MIT)", "Source: someone - https://example.com/v"]
    assert "no comments" in result["warnings"]
    assert job["timings"]["asr"]["model"] == "small"


def test_speechless_clip(tmp_path):
    with FakeServices(tmp_path, speechless=True) as services:
        job = run_job(pipeline(tmp_path, services, FakeLibs(speechless=True)))
    assert job["status"] == st.SUCCEEDED
    clip = read(tmp_path / "j1" / "result.json")["clips"][0]
    assert clip["speechless"] is True and clip["subtitles"] == "" and clip["narration_script"]


def test_service_errors_keep_their_class(tmp_path):
    with FakeServices(tmp_path) as services:
        services.fail["/transcribe"] = [
            (503, svc_error("busy", "busy")),
            (503, svc_error("asr_failed", "retryable_device")),
        ]
        job = run_job(pipeline(tmp_path, services))
        assert job["status"] == st.SUCCEEDED and job["timings"]["asr"]["attempts"] == 2
        services.fail["/fetch"] = [(422, svc_error("needs_login", "non_retryable_input"))]
        job = run_job(pipeline(tmp_path, services), "j2")
    assert job["status"] == st.FAILED and job["error"]["code"] == "needs_login"


def test_fetch_that_finished_after_we_gave_up_counts_as_done(tmp_path):
    with FakeServices(tmp_path) as services:
        services.fetch(tmp_path / "j1")
        services.fail["/fetch"] = [(409, svc_error("job_exists", "non_retryable_input"))]
        assert run_job(pipeline(tmp_path, services))["status"] == st.SUCCEEDED


def test_service_that_is_down_is_a_network_error(tmp_path):
    stages = PipelineStages(None, urls=dict.fromkeys(service_urls({}), "http://127.0.0.1:1"), libs=FakeLibs())
    job = run_job(make_runner(tmp_path, stages, attempts=2))
    assert job["status"] == st.FAILED and job["error"]["code"] == "unreachable"


def test_render_without_output_is_an_error(tmp_path):
    with FakeServices(tmp_path) as services:
        services.fail["/render"] = [(200, {})]
        job = run_job(pipeline(tmp_path, services))
    assert job["status"] == st.FAILED and job["error"]["code"] == "no_output"


@pytest.mark.parametrize("retryable,status", [(True, st.DEFERRED), (False, st.FAILED)])
def test_library_errors(tmp_path, retryable, status):
    class BrainError(RuntimeError):
        pass

    def broken(*args):
        e = BrainError("model gave up")
        e.retryable = retryable
        raise e

    libs = FakeLibs()
    libs.scene = broken
    with FakeServices(tmp_path) as services:
        assert run_job(pipeline(tmp_path, services, libs))["status"] == status


def test_missing_library_is_reported_by_name():
    libs = Libraries()
    libs._SOURCES = {"subs": ("lss.no_such_module", "make_subs")}
    with pytest.raises(StageError, match="lss.no_such_module.make_subs"):
        libs.use("subs")


def test_overlap_needs_two_healthy_slots():
    def allowed(slots):
        return PipelineStages(None, urls={}, libs=FakeLibs(slots)).parallel(("scene", "subs"))

    assert allowed(Slots())
    assert not allowed(Slots(vlm="llm-a"))  # one GPU: the two stages would swap models back and forth
    assert not allowed(Slots(llm_b=Client(healthy=False)))


def test_admission_needs_a_vision_slot_only_for_scene_description():
    stages = PipelineStages(None, urls={}, libs=FakeLibs(Slots(llm_b=Client(healthy=False))))
    assert stages.admission(JobRequest()) == "vision_gpu_unavailable"
    assert stages.admission(JobRequest(narration={"scene_description": False})) is None


def test_llm_is_unloaded_from_the_gpu_a_service_is_about_to_use(tmp_path):
    def gpu(i, slot):
        return {"uuid": f"GPU-00000000-0000-0000-0000-00000000000{i}", "slot": slot}

    cfg = Config.model_validate(
        {
            "gpus": {"gpu0": gpu(0, "llm-a"), "gpu1": gpu(1, "llm-b")},
            "placement": {"text_llm": ["gpu0"], "vlm": ["gpu1"], "asr": ["gpu1", "cpu"]},
            "models": {"text_llm": {"file": "t.gguf"}, "vlm": {"file": "v.gguf", "mmproj": "m.gguf"}},
        }
    )
    a, b = Client(models=["text"]), Client(models=["vision"])
    stages = PipelineStages(cfg, urls={}, libs=FakeLibs(Slots(llm_a=a, llm_b=b)))
    stages._make_room("asr")
    assert a.models == ["text"] and b.models == []


def test_unreachable_slot_does_not_block_the_services():
    class Broken(Slots):
        def client(self, slot):
            raise SlotError("down")

    assert PipelineStages(None, urls={}, libs=FakeLibs(Broken())).parallel(("scene", "subs")) is False


def test_service_urls_can_be_overridden():
    urls = service_urls({"LSS_TTS_URL": "http://127.0.0.1:18093/"})
    assert urls["tts"] == "http://127.0.0.1:18093" and urls["render"] == "http://render:8094"
