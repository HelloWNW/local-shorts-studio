"""PipelineStages against fake services over real HTTP, with fake in-process libraries."""

import io
import shutil
import subprocess
import wave
from types import SimpleNamespace

import pytest

from lss.config import Config
from lss.orchestrator import store as st
from lss.orchestrator.errors import StageError
from lss.orchestrator.request import JobRequest
from lss.orchestrator.runner import JobContext, write_json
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


class Settings(SimpleNamespace):
    def model_copy(self, update):
        return Settings(**{**vars(self), **update})


def wav_bytes(text):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        w.writeframes(b"\0\0" * 4800 * len(text))  # 10 characters per second
    return out.getvalue()


class FakeTts:
    voices = []

    def __init__(self, url, api_key=None):
        self.url = url

    def speech(self, text, voice):
        FakeTts.voices.append(voice)
        return wav_bytes(text), "cpu"


class FakeLibs(Libraries):
    """Writes what lss.brain, lss.subs and lss.tts write."""

    def __init__(self, slots=None, *, speechless=False, line="A short comment"):
        slots = slots or Slots()
        FakeTts.voices = []
        self.dialogue = []
        self.class_id = "cats"
        self.seen = SimpleNamespace(
            highlight=None, subs=None, translation_thinking=None, script=None, shortened=[], classes=None
        )

        def classify(job, slots, classes):
            self.seen.classes = [c.id for c in classes]
            found = {"class_id": self.class_id, "classes_version": {c.id: c.version for c in classes}}
            write_json(job / "classify" / "classify.json", found)
            return {"model": "vision-model", **found}

        def highlight(job, slots, req):
            self.seen.highlight = req
            seg = {"start": 1.0, "end": 13.5, "reason": "funny", "title": "T"}
            write_json(job / "highlight" / "segments.json", {"segments": [seg], "speechless": speechless})
            return {"model": "text-model"}

        def subs(job, lang, *, cfg, chat, style, position, translation_thinking=False):
            self.seen.subs = (style, position)
            self.seen.translation_thinking = translation_thinking
            cues = [] if speechless else [{"start": 0.0, "end": 1.0, "text": "hi"}]
            write_json(job / "subs" / "cues.json", {"lang": lang, "cues": cues})
            return {"backend": "local_llm"}

        def script(job, slots, lang, **options):
            self.seen.script = options
            lines = [] if options["voiceover"] == "none" else [{"start": 0.0, "end": 2.0, "text": line}]
            captions = [{"start": 3.0, "end": 4.0, "text": "*splash*", "kind": "emphasis", "speaker": None}]
            out = {"lang": lang, "lines": lines, "title": "Hook", "captions": captions, "dialogue": self.dialogue}
            write_json(job / "narration" / "script.json", out)
            return {"model": "text-model", **out}

        def narrate(job, client, settings, *, lang):
            lines = []
            for i, x in enumerate(read(job / "narration" / "script.json")["lines"]):
                data, _ = client.speech(x["text"], settings.voices[lang])
                wav = f"narration/line_{i}.wav"
                (job / wav).write_bytes(data)
                lines.append({"i": i, **x, "wav": wav, "duration": len(x["text"]) / 10})
            write_json(job / "narration" / "narration.json", {"lang": lang, "lines": lines})
            return {"engine": "irodori-tts-v5"}

        def shorten(slots, text, max_sec, lang, *, measured_sec):
            self.seen.shortened.append((max_sec, lang, measured_sec))
            return text[: int(max_sec * 10)]

        voices = {x: Settings(voice_caption=f"default {x}") for x in ("ja", "en")}
        super().__init__(
            open_slots=lambda cfg: slots,
            classify=classify,
            highlight=highlight,
            highlight_request=lambda **kw: kw,
            scene=lambda job, slots, locate: {"model": "vision-model"},
            locate=lambda job, slots: {},
            ocr=lambda job: {"blocks": [{"kind": "subtitle"}, {"kind": "scene"}], "timings": {"total_sec": 1.0}},
            script=script,
            shorten=shorten,
            captions=lambda lines, lang, durations: [],
            subs=subs,
            tts_client=FakeTts,
            tts_settings=lambda: Settings(voices=voices),
            narrate=narrate,
            qa=lambda job: {"result": "passed", "retrying": None},  # lss.qa has its own tests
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
    assert libs.seen.shortened == [(2.0, "en", 4.5)]
    result = read(tmp_path / "j1" / "result.json")
    clip = result["clips"][0]
    assert clip["title"] == "Hook" and clip["duration_sec"] == 12.5 and clip["file"] == "out/final.mp4"
    assert clip["source_range"] == {"start": 1.0, "end": 13.5} and clip["source_lang"] == "en"
    assert clip["subtitles"].startswith("1\n") and clip["subtitles_lang"] == "en"
    assert clip["narration_script"] == "x" * 20
    assert [c["text"] for c in clip["commentary"]] == ["*splash*"]
    assert libs.seen.script["focus"] == "the jump" and libs.seen.script["voiceover"] is None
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


def test_captions_and_voice_can_be_switched_off(tmp_path):
    libs = FakeLibs()
    libs.dialogue = [{"start": 0.0, "end": 1.0, "text": "hello", "speaker": "man"}]
    with FakeServices(tmp_path) as services:
        job = run_job(
            pipeline(tmp_path, services, libs), captions={"enabled": False}, narration={"enabled": False}
        )  # fmt: skip
    assert job["status"] == st.SUCCEEDED, job["error"]
    assert libs.seen.subs is None and read(tmp_path / "j1" / "subs" / "cues.json")["cues"] == []
    assert libs.seen.script["voiceover"] == "none" and not FakeTts.voices
    clip = read(tmp_path / "j1" / "result.json")["clips"][0]
    assert clip["title"] == "Hook" and clip["narration_script"] == "" and clip["subtitles"] == ""
    script = read(tmp_path / "j1" / "narration" / "script.json")
    assert script["dialogue"] == [] and script["people"] == []
    assert not any("Irodori" in c for c in clip["credits"])


def test_job_options_reach_the_libraries(tmp_path):
    libs = FakeLibs()
    with FakeServices(tmp_path) as services:
        run_job(
            pipeline(tmp_path, services, libs),
            captions={"style": "emphasis", "position": "top"},
            narration={"voice": "an excited young woman", "voiceover": "full"},
            sfx={"enabled": False},
        )
    assert (
        libs.seen.script["max_sfx"] == 0
        and libs.seen.subs == ("emphasis", "top")
        and libs.seen.script["voiceover"] == "full"
    )
    assert {v.voice_caption for v in FakeTts.voices} == {"an excited young woman"}
    assert libs.seen.script["voiceover_mode"] is None  # the class decides


def test_voiceover_once_reaches_the_script_stage(tmp_path):
    libs = FakeLibs()
    with FakeServices(tmp_path) as services:
        run_job(pipeline(tmp_path, services, libs), voiceover="once")
    assert libs.seen.script["voiceover_mode"] == "once"


def test_subtitles_in_the_result_are_the_ones_on_screen(tmp_path):
    libs = FakeLibs()
    libs.dialogue = [{"start": 0.0, "end": 1.0, "text": "punchier", "speaker": "man"}]
    with FakeServices(tmp_path) as services:
        run_job(pipeline(tmp_path, services, libs))
    assert libs.seen.script["max_sfx"] is None  # the class decides
    subtitles = read(tmp_path / "j1" / "result.json")["clips"][0]["subtitles"]
    assert "punchier" in subtitles and "hi" not in subtitles.split()


@pytest.mark.parametrize(
    "duration,mode,expected",
    [(45, "auto", "whole"), (61, "auto", "auto"), (45, "highlight", "highlight"), (None, "auto", "auto")],
)
def test_short_source_is_not_cut(tmp_path, duration, mode, expected):
    libs = FakeLibs()
    job = tmp_path / "j1"
    write_json(job / "asr" / "transcript.json", {"duration_sec": duration})
    request = JobRequest(mode=mode, clip_duration_sec={"min": 10, "max": 30})
    PipelineStages(None, urls={}, libs=libs).run("highlight", JobContext("j1", job, request))
    assert libs.seen.highlight["mode"] == expected


def test_error_caused_by_a_slot_is_retryable(tmp_path):
    def broken(*args, **kw):
        try:
            raise SlotError("llm-a restarting")
        except SlotError as e:
            raise RuntimeError("translation failed") from e

    libs = FakeLibs()
    libs.subs = broken
    with FakeServices(tmp_path) as services:
        assert run_job(pipeline(tmp_path, services, libs))["status"] == st.DEFERRED


@pytest.mark.parametrize("retryable,status", [(True, st.DEFERRED), (False, st.FAILED)])
def test_library_errors(tmp_path, retryable, status):
    class BrainError(RuntimeError):
        pass

    def broken(*args, **kw):
        e = BrainError("model gave up")
        e.retryable = retryable
        raise e

    libs = FakeLibs()
    libs.scene = broken
    with FakeServices(tmp_path) as services:
        assert run_job(pipeline(tmp_path, services, libs))["status"] == status


def test_missing_library_is_reported_by_name():
    libs = Libraries()
    libs._SOURCES = {"subs": ("lss.no_such_module", "run_subs")}
    with pytest.raises(StageError, match="lss.no_such_module.run_subs"):
        libs.use("subs")


def test_stages_are_put_on_the_gpu_their_task_prefers():
    def lanes(cfg=None):
        stages = PipelineStages(cfg, urls={}, libs=FakeLibs())
        return {s: stages.lane(s) for s in ("fetch", "asr", "highlight", "scene", "tts", "fit", "render")}

    three = lanes()
    assert three["highlight"] == ("gpu1", "text_llm") and three["scene"] == ("gpu2", "vlm")
    assert three["asr"] == ("gpu3", "asr") and three["tts"] == three["fit"] == ("gpu3", "tts")
    assert three["fetch"] == ("net", "net") and three["render"] == ("render", "render")
    one = Config.model_validate(
        {
            "gpus": {"gpu0": {"uuid": "GPU-00000000-0000-0000-0000-000000000000", "slot": "llm-a"}},
            "placement": {"text_llm": ["gpu0"], "vlm": ["gpu0"], "asr": ["gpu0"], "reframe": ["gpu0"], "tts": ["gpu0"]},
            "models": {"text_llm": {"file": "t.gguf"}, "vlm": {"file": "v.gguf", "mmproj": "m.gguf"}},
        }
    )
    used = lanes(one)
    assert {used[s][0] for s in ("asr", "highlight", "scene", "tts")} == {"gpu0"}  # one GPU: one stage at a time


def test_a_stage_that_needs_no_model_does_not_queue_for_one(tmp_path):
    stages = PipelineStages(None, urls={}, libs=FakeLibs())
    ctx = JobContext("j1", tmp_path, JobRequest(target_lang="en"))

    def needs_model(name, transcript=None, lines=None):
        if transcript is not None:
            write_json(tmp_path / "asr" / "transcript.json", transcript)
        if lines is not None:
            write_json(tmp_path / "narration" / "narration.json", {"lines": lines})
        return stages.lane(name, ctx) != ("local", "local")

    speech = {"language": "en", "duration_sec": 18.0}
    assert not needs_model("highlight", speech) and needs_model("highlight", {**speech, "duration_sec": 400.0})
    assert not needs_model("highlight", {**speech, "duration_sec": 400.0, "speechless": True})
    assert not needs_model("subs", speech) and needs_model("subs", {**speech, "language": "tr"})
    assert needs_model("subs", {**speech, "language_runs": [{"language": "en"}, {"language": "tr"}]})
    assert not needs_model("subs", {**speech, "language": None, "speechless": True})
    assert not needs_model("fit", lines=[{"start": 0, "end": 3, "duration": 2.5}])
    assert needs_model("fit", lines=[{"start": 0, "end": 3, "duration": 3.5}])
    assert needs_model("tts") and needs_model("scene") and needs_model("locate")
    # Burned-in text the viewer cannot read is translated too, also when nothing is said in another language.
    block = {
        "kind": "subtitle",
        "text": "hello there",
        "script": "Latn",
        "start": 0,
        "end": 1,
        "box": [0.2, 0.7, 0.8, 0.75],
    }
    write_json(tmp_path / "ocr" / "ocr.json", {"blocks": [block]})
    assert not needs_model("subs", speech)
    ctx.request = JobRequest(target_lang="ja")
    assert needs_model("subs", {**speech, "language": "ja"})
    write_json(tmp_path / "ocr" / "ocr.json", {"blocks": [{**block, "text": "こんにちは", "script": "Jpan"}]})
    assert not needs_model("subs", {**speech, "language": "ja"})


def test_ocr_stage_reports_what_it_found_and_never_fails_the_job(tmp_path):
    libs = FakeLibs()
    stages = PipelineStages(None, urls={}, libs=libs)
    ctx = JobContext("j1", tmp_path, JobRequest(target_lang="ja"))
    assert stages.run("ocr", ctx) == {"blocks": 1, "timings": {"total_sec": 1.0}}
    assert stages.lane("ocr", ctx) == ("ocr", "ocr")  # a lane of its own: CPU, one at a time

    def broken(job):
        write_json(job / "ocr" / "ocr.json", {"blocks": "half written"})
        raise RuntimeError("model file missing")

    libs.ocr = broken
    out = stages.run("ocr", ctx)
    assert "not translated" in out["warnings"][0] and not (tmp_path / "ocr" / "ocr.json").exists()


def test_admission_needs_a_vision_slot_unless_neither_class_nor_scene_do():
    stages = PipelineStages(None, urls={}, libs=FakeLibs(Slots(llm_b=Client(healthy=False))))
    assert stages.admission(JobRequest()) == "vision_gpu_unavailable"
    assert stages.admission(JobRequest(narration={"scene_description": False})) == "vision_gpu_unavailable"
    assert stages.admission(JobRequest(class_id="cats", narration={"scene_description": False})) is None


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
    stages.separate = frozenset({"gpu1"})  # asr fits next to the vision model
    stages._make_room("asr")
    assert b.models == ["vision"]
    stages.separate = frozenset()
    stages._make_room("asr")
    assert a.models == ["text"] and b.models == []


def test_service_urls_can_be_overridden():
    urls = service_urls({"LSS_TTS_URL": "http://127.0.0.1:18093/"})
    assert urls["tts"] == "http://127.0.0.1:18093" and urls["render"] == "http://render:8094"


def test_reframe_stage_against_the_real_service(tmp_path):
    """Our request and the service's answer fit together (only the video work itself is faked)."""
    import threading
    from http.server import ThreadingHTTPServer

    from lss.reframe.service import ReframeService, make_handler

    seen = {}

    def run(media, clip, candidates, **options):
        seen.update(options)
        clip.write_bytes(b"clip")
        return {"device": "cpu", "warnings": ["no face found"]}

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ReframeService(tmp_path, run=run)))
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    job = tmp_path / "j1"
    (job / "src").mkdir(parents=True)
    (job / "src" / "video.mp4").write_bytes(b"v")
    write_json(job / "highlight" / "segments.json", {"segments": [{"start": 0.0, "end": 12.4}]})
    try:
        urls = {"reframe": f"http://127.0.0.1:{server.server_address[1]}"}
        out = PipelineStages(None, urls=urls, libs=FakeLibs()).run("reframe", JobContext("j1", job, JobRequest()))
    finally:
        server.shutdown()
        server.server_close()
    assert (seen["start"], seen["end"]) == (0.0, 12.4) and (job / "reframe" / "clip.mp4").is_file()
    assert out["device"] == "cpu" and out["warnings"] == ["no face found"]


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
def test_llm_stages_against_the_real_brain_package(tmp_path):
    """highlight, scene and script, with only the model replies scripted."""
    from brain_fixtures import fake_slots, make_job, transcript

    job = make_job(tmp_path / "j1", transcript([], duration=12.0))
    (job / "reframe").mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=270x480:rate=5:duration=12",
         str(job / "reframe" / "clip.mp4")],
        check=True,
    )  # fmt: skip
    seen = {
        "situation": "a cat at home",
        "setting": "a room",
        "people": "a cat",
        "action": "it falls",
        "objects": [],
        "overlay_text": [],
    }
    seen["frames"] = [f"frame {i}" for i in range(5)]
    plan = {"content_type": "situation", "joke": "j", "joke_comments": [], "key_detail": "", "angle": "a",
            "setup": "s", "twist": "t", "punchline": "p", "callback": "c", "characters": []}  # fmt: skip
    written = {
        "hook_title_1": "One jump",
        "hook_title_2": "Nobody saw it",
        "lines": [{"slot": i, "text": f"Line {i}.", "kind": "comment"} for i in (1, 2, 3)],
        "captions": [{"start": 1, "end": 2, "text": "uh oh", "kind": "reaction", "speaker": ""}],
        "sfx": [{"time_sec": 3, "category": "funny"}],
        "keywords": ["jump"],
        "title": "One jump",
        "description": "A cat.",
        "hashtags": ["cats"],
    }
    request = JobRequest(target_lang="en", focus="the fall")
    ctx = JobContext("j1", job, request)

    # The short lines leave quiet stretches: one repair round that changes nothing, then the joke and fact checks.
    story = {"setup": 1, "misdirection": 2, "payoff": 3, "payoff_tells_joke": True, "payoff_keeps_detail": True,
             "against": [], "angle_line": 3, "restates": [], "too_early": [], "title_spoils": False,
             "title_frames_joke": True, "problem": ""}  # fmt: skip
    with fake_slots(text=[plan, written, written, story, {"flagged": []}], vision=[seen]) as (slots, _):
        pipe = PipelineStages(None, urls={})
        pipe._slots = slots  # the scripted LLM instead of the compose slots
        assert pipe.run("highlight", ctx)["mode"] == "whole"  # 12 s source: used whole
        pipe.run("scene", ctx)
        pipe.run("script", ctx)

    script = read(job / "narration" / "script.json")
    assert script["voiceover"] == "full" and script["hook_title"] == ["One jump", "Nobody saw it"]
    assert [x["text"] for x in script["lines"]] == ["Line 1.", "Line 2.", "Line 3."]
    assert script["sfx"] == [{"time_sec": 3.0, "category": "funny"}]
