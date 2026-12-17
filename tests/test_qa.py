"""The automatic quality check (lss.qa): its findings, the retry counting, and the way back through the pipeline."""

import json
import shutil
import subprocess
import threading
import time
from functools import partial

import pytest

from lss.orchestrator import runner as rn
from lss.orchestrator import store as st
from lss.orchestrator.runner import write_json
from lss.orchestrator.scheduler import downstream
from lss.orchestrator.stages import PipelineStages
from lss.qa import feedback
from lss.qa.content import check_overlay, check_schedule, check_shown, check_story, check_translation
from lss.qa.finding import finding
from lss.qa.media import check_media
from lss.qa.report import summary
from lss.qa.stage import MAX_RETRIES, run_qa
from lss.subs.cues import Unit
from lss.subs.lines import rules_for
from lss.subs.translate import LocalLlmTranslator
from orchestrator_fakes import FakeServices, make_runner, read, run_job
from test_orchestrator_stages import FakeLibs


def no_media(video, render):
    return []


def job(tmp_path, *, checks=None, render=None, cues=None):
    write_json(tmp_path / "narration" / "script.json", {"lang": "ja", "checks": checks or {}})
    write_json(tmp_path / "out" / "render.json", {"lang": "ja", "duration_sec": 10.0, "shown": [], **(render or {})})
    write_json(tmp_path / "subs" / "cues.json", {"backend": "local_llm", "cues": [], **(cues or {})})
    return tmp_path


def piece(text="こんにちは", start=1.0, end=3.0, kind="dialogue", **more):
    return {"text": text, "start": start, "end": end, "kind": kind, "source_text": "hello there", **more}


def names(findings, severity="fail"):
    return [(f["check"], f["cause"], f["stage"]) for f in findings if f["severity"] == severity]


# ---------- the checks ----------


def test_a_good_job_passes(tmp_path):
    report = run_qa(job(tmp_path, checks={"joke": "passed", "fact": "fixed"}), media=no_media)
    assert (report["result"], report["findings"], report["retrying"]) == ("passed", [], None)
    assert summary(tmp_path) == {"result": "passed", "attempts": 1, "retrying": None, "reasons": []}


@pytest.mark.parametrize("status", ["failed", "unverified"])
def test_story_and_fact_checks_that_did_not_pass_are_the_writers_fault(status):
    script = {"checks": {"joke": status, "fact": status}}
    assert names(check_story(script)) == [("story", "llm", "script"), ("facts", "llm", "script")]
    assert check_story({"checks": {"joke": "not_needed", "fact": "passed"}}) == []


def test_a_fact_fix_that_is_generic_praise_fails():
    script = {
        "lang": "ja",
        "checks": {"fact": "fixed"},
        "lines": [{"text": "このバッジ、すごくかっこいいよね"}],
        "fact_check": [{"text": "x", "problem": "p", "fix": "このバッジ、すごくかっこいいよね"}],
    }
    assert names(check_story(script)) == [("facts", "llm", "script")]


def test_missing_translations():
    cues = {
        "backend": "local_llm",
        "cues": [{"start": 1.0, "source_text": "hello", "text": " "}],
        "burned_in": [
            {"start": 2.0, "source_text": "wait for it", "reason": "no_usable_translation"},
            {"start": 3.0, "source_text": "XJ-220", "reason": "no_usable_translation"},
        ],
    }
    found = check_translation(cues)
    assert names(found) == [("translation", "llm", "subs")] * 2
    assert names(found, "warn") == [("translation", "llm", "subs")]  # a lone word may be a plate or a name
    assert check_translation({**cues, "backend": "deepl"}) == []


def test_text_that_is_too_long_is_the_writers_fault():
    render = {
        "lang": "ja",
        "duration_sec": 10.0,
        "shown": [
            piece("あ" * 20, 1.0, 9.0),
            piece("これは読みきれないほど長いです", 1.0, 1.9),
            piece("あ" * 17, 2.0, 9.0, kind="narration", line=0),
        ],
        "voice": [{"i": 0, "start": 2.0, "end": 9.0}],
    }
    found = check_shown(render, {"backend": "local_llm"})
    assert ("line_length", "llm", "subs") in names(found) and ("line_length", "llm", "script") in names(found)
    assert ("reading_speed", "llm", "subs") in names(found)


def test_short_or_untranslated_text_shown_fast_is_only_a_warning():
    render = {
        "lang": "ja",
        "duration_sec": 10.0,
        "shown": [
            piece("やった", 1.0, 1.3),
            piece("長い長い長い長いせりふ", 2.0, 2.5, source_text="長い長い長い長いせりふ"),
        ],
    }
    found = check_shown(render, {"backend": "local_llm"})
    assert names(found) == [] and {f["check"] for f in found} == {"reading_speed"}


def test_text_outside_the_video_or_off_its_voice_is_a_pipeline_bug():
    render = {
        "lang": "ja",
        "duration_sec": 5.0,
        "voice": [{"i": 0, "start": 1.0, "end": 2.0}],
        "shown": [piece(start=4.0, end=6.0), piece(kind="narration", line=0, start=3.0, end=4.0)],
    }
    assert names(check_shown(render, {})) == [
        ("text_outside", "code", "render"),
        ("caption_sync", "code", "render"),
    ]


def test_dialogue_with_no_room_fails_but_a_dropped_caption_warns():
    left = [
        {"kind": "dialogue", "start": 1.0, "text": "a", "why": "no time to read it"},
        {"kind": "dialogue", "start": 2.0, "text": "a", "why": "duplicate"},
        {"kind": "reaction", "start": 3.0, "text": "b", "why": "no free moment next to its time"},
    ]
    render = {
        "schedule": {"left_out": left},
        "warnings": ["narration line 2 is cut at the end of the video"],
        "centred_text": ["x at 1.0 s"],
    }
    found = check_schedule(render, {"backend": "local_llm"})
    assert names(found) == [
        ("left_out", "llm", "subs"),
        ("line_length", "llm", "script"),
        ("centred_text", "code", "render"),
    ]
    assert names(found, "warn") == [("left_out", "llm", "script")]


# ---------- the retry counting ----------


def test_the_earliest_stage_with_a_fault_runs_again_and_gets_the_reasons(tmp_path):
    job(tmp_path, checks={"joke": "failed"}, cues={"cues": [{"start": 1.0, "source_text": "hello", "text": ""}]})
    report = run_qa(tmp_path, media=no_media)
    assert (report["result"], report["retrying"], report["retries"]) == (
        "failed",
        "subs",
        {"story": 1, "translation": 1},
    )
    assert "no translation for 'hello'" in feedback.note(tmp_path, "subs")
    assert "story check failed" in feedback.note(tmp_path, "script")
    assert feedback.note(tmp_path, "render") == ""


def test_each_reason_has_its_own_five_retries(tmp_path):
    job(tmp_path, checks={"joke": "failed"})
    for n in range(1, 4):
        assert run_qa(tmp_path, media=no_media)["retries"] == {"story": n}
    job(tmp_path, checks={"joke": "failed", "fact": "failed"})
    for n in (1, 2):
        assert run_qa(tmp_path, media=no_media)["retries"] == {"story": 3 + n, "facts": n}
    last = run_qa(tmp_path, media=no_media)  # story has had its five; facts has not
    assert (last["result"], last["retrying"], last["attempts"]) == ("failed", None, 6)
    assert "still failing after 5 retries" in last["message"] and "story:" in last["message"]
    assert "facts:" not in last["message"]
    assert feedback.note(tmp_path, "script") == ""  # the job has ended: a new run starts anew
    assert run_qa(tmp_path, media=no_media)["attempts"] == 1


def test_a_pipeline_bug_ends_the_job_without_a_retry(tmp_path):
    def broken(video, render):
        return [finding("sync", "audio ends +1.000 s off the video")]

    report = run_qa(job(tmp_path, checks={"joke": "failed"}), media=broken)
    assert (report["result"], report["retrying"], report["retries"]) == ("failed", None, {})
    assert "pipeline bug" in report["message"] and "sync:" in report["message"]
    assert summary(tmp_path)["reasons"][0].endswith("(pipeline bug)")


def test_warnings_never_retry(tmp_path):
    render = {"schedule": {"narration_hidden": [{"start": 1.0, "text": "x"}]}}
    report = run_qa(job(tmp_path, render=render), media=no_media)
    assert (report["result"], report["retrying"]) == ("warnings", None)
    assert summary(tmp_path)["reasons"]


# ---------- the file ----------


def decoded(**over):
    stream = {"count": 300, "first": 0.0, "end": 10.0, "gaps": 0}
    return {"returncode": 0, "errors": [], "video": dict(stream), "audio": dict(stream), "lufs": -14.0, **over}


def probed(**over):
    video = {"codec_type": "video", "codec_name": "h264", "pix_fmt": "yuv420p", "width": 1080, "height": 1920,
             "avg_frame_rate": "30/1", "nb_frames": "300", **over}  # fmt: skip
    return {"streams": [video, {"codec_type": "audio", "codec_name": "aac"}]}


RENDER = {"fps": 30.0, "duration_sec": 10.0, "loudness": {"lufs": -14.0}}


def media(tmp_path, info=None, frames=None, render=RENDER):
    (tmp_path / "final.mp4").write_bytes(b"x")
    return check_media(
        tmp_path / "final.mp4", render, probe=lambda p: info or probed(), decode=lambda p: frames or decoded()
    )


def test_media_checks(tmp_path):
    assert media(tmp_path) == []
    assert names(media(tmp_path, probed(width=720))) == [("format", "code", "render")]
    assert names(media(tmp_path, frames=decoded(errors=["[error] bad"]))) == [("decode", "code", "render")]
    late = {"count": 300, "first": 0.5, "end": 10.0, "gaps": 0}
    assert names(media(tmp_path, frames=decoded(audio=late))) == [("sync", "code", "render")]
    assert names(media(tmp_path, frames=decoded(lufs=-20.0))) == [("loudness", "code", "render")]
    assert names(media(tmp_path, probed(avg_frame_rate="60/1"), render={**RENDER, "fps": 60.0})) == []
    assert names(check_media(tmp_path / "none.mp4", {})) == [("video", "code", "render")]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
def test_a_real_file_is_probed_and_decoded(tmp_path):
    video = tmp_path / "final.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=30:duration=1",
         "-f", "lavfi", "-i", "sine=duration=1:sample_rate=48000", "-af", "volume=-8dB", "-c:v", "libx264",
         "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)],
        check=True,
    )  # fmt: skip
    found = check_media(video, {"fps": 30.0, "duration_sec": 1.0})
    assert [f for f in found if f["severity"] == "fail"] == []
    video.write_bytes(video.read_bytes()[: video.stat().st_size // 2])
    assert [f["cause"] for f in check_media(video, {}) if f["severity"] == "fail"]


# ---------- the prompts ----------


def test_the_translator_is_told_what_was_wrong():
    translator = LocalLlmTranslator(chat=None)
    translator.feedback = "\n\nThe last version failed because: too long"
    messages, _ = translator.request([Unit(0.0, 1.0, "hi", "en")], 0, 1, "ja", rules_for("ja"))
    assert messages[0]["content"].endswith("too long")


# ---------- through the pipeline ----------


def test_downstream_stages():
    assert downstream("subs") == ["script", "tts", "fit", "render", "qa"]
    assert downstream("script") == ["tts", "fit", "render", "qa"]


def pipeline(tmp_path, services, *, bad_runs):
    """The fake pipeline with a script whose story check fails in the first `bad_runs` runs."""
    libs = FakeLibs()
    write = libs.script
    libs.scripts, libs.notes = 0, []

    def script(job_dir, slots, lang, **options):
        libs.scripts += 1
        libs.notes.append(feedback.note(job_dir, "script"))
        out = write(job_dir, slots, lang, **options)
        bad = libs.scripts <= bad_runs
        path = job_dir / "narration" / "script.json"
        write_json(path, {**read(path), "checks": {"joke": "failed" if bad else "passed"}})
        return {**out, "warnings": ["the joke may be lost"] if bad else []}

    libs.script = script
    libs.qa = partial(run_qa, media=no_media)
    return make_runner(tmp_path, PipelineStages(urls=services.urls, libs=libs)), libs


def test_a_reason_that_passes_on_the_second_try_succeeds(tmp_path):
    with FakeServices(tmp_path) as services:
        runner, libs = pipeline(tmp_path, services, bad_runs=1)
        row = run_job(runner)
    assert row["status"] == st.SUCCEEDED and libs.scripts == 2
    assert libs.notes[0] == "" and "story check failed" in libs.notes[1]
    assert [path for path, _ in services.requests].count("/render") == 2
    assert [path for path, _ in services.requests].count("/transcribe") == 1
    assert "the joke may be lost" not in row["warnings"]  # the warnings of the discarded version are gone
    assert read(tmp_path / "j1" / "result.json")["qa"]["result"] == "warnings"  # the fake render lists no texts
    assert summary(tmp_path / "j1")["attempts"] == 2


def test_a_reason_that_keeps_failing_ends_the_job_failed_and_keeps_the_video(tmp_path):
    with FakeServices(tmp_path) as services:
        runner, libs = pipeline(tmp_path, services, bad_runs=99)
        row = run_job(runner)
    assert row["status"] == st.FAILED and libs.scripts == MAX_RETRIES + 1
    assert row["error"]["stage"] == "qa" and row["error"]["code"] == "qa_failed"
    assert "still failing after 5 retries" in row["message"]
    assert (tmp_path / "j1" / "out" / "final.mp4").is_file()
    report = json.loads((tmp_path / "j1" / "out" / "qa.json").read_text())
    assert report["result"] == "failed" and report["retries"] == {"story": MAX_RETRIES}


def test_a_qa_failure_is_visible_and_its_video_can_be_watched(tmp_path):
    from lss.monitor.jobs import Jobs
    from lss.orchestrator.service import Orchestrator

    with FakeServices(tmp_path) as services:
        runner, _ = pipeline(tmp_path, services, bad_runs=99)
        run_job(runner)
        orch = Orchestrator(runner.store, runner)
        status, body = orch.route("GET", "/jobs/j1", None)
        assert status == 200 and body["qa"]["result"] == "failed" and body["qa"]["reasons"][0].startswith("story:")
        assert orch.route("GET", "/jobs/j1/media/final.mp4", None)[0] == 200
        assert orch.route("GET", "/jobs/j1/result", None)[0] == 409
        shown = Jobs(tmp_path, {}).snapshot(0.0)[0]
        assert shown["status"] == "failed" and shown["qa"]["attempts"] == MAX_RETRIES + 1
        assert orch.route("POST", "/jobs/j1/rerun", {})[0] == 202  # a new start: the retries are counted anew
        assert not (tmp_path / "j1" / "out").exists()


def test_a_reviewed_video_lists_its_quality_check(tmp_path):
    from lss.orchestrator.service import Orchestrator

    with FakeServices(tmp_path) as services:
        runner, _ = pipeline(tmp_path, services, bad_runs=0)
        run_job(runner)
        _, page = Orchestrator(runner.store, runner).route("GET", "/reviews", None)
    assert page["classes"][0]["videos"][0]["qa"]["result"] == "warnings"


def test_nothing_starts_until_the_check_has_reported_its_rewind(tmp_path, monkeypatch):
    """The stages are back in the queue before the scheduler hears that `qa` ended: it must not start them then."""
    log = rn.log

    def slow_log(event, **fields):
        if event == "rewind":
            time.sleep(0.3)  # time enough for several rounds of the scheduler
        log(event, **fields)

    monkeypatch.setattr(rn, "log", slow_log)
    with FakeServices(tmp_path) as services:
        runner, libs = pipeline(tmp_path, services, bad_runs=1)
        write = libs.script

        def slow_script(*args, **kwargs):
            if libs.scripts:
                time.sleep(0.6)  # the second run is still going when `qa` reports
            return write(*args, **kwargs)

        libs.script = slow_script
        done: list[dict] = []
        worker = threading.Thread(target=lambda: done.append(run_job(runner)), daemon=True)
        worker.start()
        worker.join(20)
    assert done and done[0]["status"] == st.SUCCEEDED and libs.scripts == 2


def _draw(i, bounds, frames=(0, 30), blur=None):
    return {"id": f"ocr{i}", "start": 0.0, "first_frame": frames[0], "stop_frame": frames[1], "text_bounds": bounds,
            "blur": blur}  # fmt: skip


def test_overlay_records_are_checked_when_present():
    assert check_overlay({}) == []  # older render.json
    ok = {"mode": "blur", "picture": [0, 0, 1080, 1920], "skipped": [],
          "draws": [_draw(0, [100, 100, 500, 180], blur={"frames": [0, 30]}),
                    _draw(1, [100, 200, 500, 280], blur={"frames": [0, 30]})]}  # fmt: skip
    assert check_overlay({"overlay": ok}) == []
    bad = {**ok, "mode": "plain", "skipped": [{"id": "ocr9", "reason": "no_fit", "start": 1.0},
                                              {"id": "ocr8", "reason": "speech", "start": 1.0}]}  # fmt: skip
    got = check_overlay({"overlay": bad})
    assert [f["check"] for f in got] == ["overlay_blur", "overlay_blur", "overlay_omitted"]
    assert [f["severity"] for f in got] == ["fail", "fail", "warn"] and all(f["cause"] == "code" for f in got)
    touching = {**ok, "draws": [_draw(0, [100, 100, 500, 180], blur={"frames": [0, 30]}),
                                _draw(1, [100, 150, 500, 230], blur={"frames": [0, 30]})]}  # fmt: skip
    assert [f["check"] for f in check_overlay({"overlay": touching})] == ["overlay_geometry"]
    outside = {**ok, "draws": [_draw(0, [-5, 100, 500, 180], blur={"frames": [0, 30]})]}
    assert [f["check"] for f in check_overlay({"overlay": outside})] == ["overlay_geometry"]
    moved = {**ok, "draws": [_draw(0, [100, 100, 500, 180], blur={"frames": [0, 29]})]}
    assert [f["check"] for f in check_overlay({"overlay": moved})] == ["overlay_blur"]


def test_speech_on_its_subtitle_must_be_drawn_once_and_each_row_softened():
    draw = {"id": "ocr4", "start": 0.2, "end": 1.8, "first_frame": 6, "stop_frame": 54,
            "projected": [0, 500, 1000, 600], "text_bounds": [10, 510, 900, 590], "placement": "p4@200",
            "blur": {"frames": [6, 54]},
            "source_rows": [[0, 0, 1, 1], [0, 0, 1, 1]], "blurs": [{"frames": [6, 54]}]}  # fmt: skip
    base = {"mode": "blur", "picture": [0, 0, 1080, 1920], "draws": [draw], "skipped": []}
    got = check_overlay({"overlay": base, "placements": [{"id": "p4@200", "status": "in_place"}]})
    assert [f["check"] for f in got] == ["overlay_blur"]  # two printed rows, one rectangle
    ok = {**base, "draws": [{**draw, "blurs": [{"frames": [6, 54]}] * 2}]}
    assert check_overlay({"overlay": ok, "placements": [{"id": "p4@200", "status": "in_place"}]}) == []
    gone = check_overlay({"overlay": ok, "placements": [{"id": "p9@0", "status": "in_place"}]})
    assert [f["check"] for f in gone] == ["overlay_placement"]
    twice = check_overlay({"overlay": ok, "placements": [{"id": "p4@200", "status": "bottom"}]})
    assert [f["check"] for f in twice] == ["overlay_placement"]
