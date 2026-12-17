"""Commentary off stays off across script, resumed stages, export and QA."""

import json
from types import SimpleNamespace

import pytest

from brain_fixtures import make_job, sentence, transcript
from lss.brain import script as writer
from lss.commentary import commentary_off
from lss.config import Narration
from lss.orchestrator.request import JobRequest
from lss.orchestrator.result import build_result
from lss.orchestrator.runner import JobContext, write_json
from lss.orchestrator.stages import PipelineStages
from lss.qa.stage import check_job

PLAN = {
    "content_type": "situation",
    "joke": "A cat",
    "joke_comments": [],
    "key_detail": "",
    "angle": "A cat",
    "setup": "s",
    "twist": "t",
    "punchline": "p",
    "callback": "cat",
    "characters": [],
}
OFF = {
    "hook_title_1": "",
    "hook_title_2": "",
    "lines": [],
    "captions": [],
    "keywords": [],
    "sfx": [],
    "title": "A cat in a box",
    "description": "A cat sits in a box.",
    "hashtags": ["cat", "box", "video"],
}


@pytest.mark.parametrize("req", [{"narration": {"enabled": False}}, {"narration": {"voiceover": "none"}}])
def test_explicit_request_off_wins_over_stale_script(req):
    assert commentary_off(req, {"voiceover": "once"})
    assert not commentary_off({}, {})
    assert commentary_off({}, {"voiceover": "none"})


def test_off_writer_uses_metadata_prompt_and_keeps_dialogue(tmp_path, monkeypatch):
    job = make_job(
        tmp_path,
        transcript([sentence(0, 1, "hello")], duration=12),
        subs__cues={
            "lang": "en",
            "backend": "deepl",
            "cues": [{"start": 0, "end": 1, "text": "hello", "source_text": "hello"}],
        },
    )
    calls = []

    def ask(slots, task, messages, schema, *, step, **kwargs):
        calls.append((step, messages, schema, kwargs))
        data = dict(PLAN if step == "plan" else OFF)
        if step == "write":
            assert kwargs["check"](data) == []
            assert kwargs["check"]({**data, "captions": [{"text": "stale"}]})
            assert kwargs["check"]({**data, "title": " "})
            assert kwargs["check"]({**data, "hashtags": ["one", "two"]})
            assert kwargs["check"]({**data, "sfx": [{"category": "invalid", "time_sec": 2}]})
        return SimpleNamespace(data=data, calls=[], model="fake")

    monkeypatch.setattr(writer, "ask", ask)
    monkeypatch.setattr(writer, "_dialogue", lambda slots, system, material, plan, cues: (cues, []))
    monkeypatch.setattr(writer, "_fact_rounds", lambda *a, **kw: ([], [], False))
    monkeypatch.setattr(writer, "_nativize", lambda *a, **kw: None)
    monkeypatch.setattr(writer, "_shorter_versions", lambda *a, **kw: None)
    result = writer.write_script(
        job, None, "en", settings=Narration(voiceover="none"), voiceover_mode="once", max_sfx=0
    )
    assert result["voiceover"] == "none" and "voiceover_at" not in result
    assert result["dialogue"] == result["unplaced"]["dialogue"] and result["dialogue"]
    assert not result["lines"] and not result["captions"] and not result["hook_title"] and not result["keywords"]
    assert result["end_hold_sec"] == 0 and result["checks"]["joke"] == "not_needed"
    _, messages, schema, kwargs = next(x for x in calls if x[0] == "write")
    assert messages[0]["content"] == writer.OFF_SYSTEM
    assert messages[1]["content"].startswith(writer.OFF_USER.split("{{INPUT_JSON}}")[0])
    assert '"max_sfx": 0' in messages[1]["content"] and kwargs["advise"] is None
    assert schema["properties"]["captions"]["maxItems"] == 0


def test_resumed_off_skips_tts_and_fit_before_client(tmp_path, monkeypatch):
    ctx = JobContext("x", tmp_path, JobRequest(narration={"enabled": False}))
    write_json(tmp_path / "narration" / "script.json", {"voiceover": "once", "lines": [{"text": "stale"}]})
    write_json(tmp_path / "narration" / "narration.json", {"lines": [{"wav": "missing.wav", "duration": 99}]})
    stages = PipelineStages(None)
    monkeypatch.setattr(stages, "_voice", lambda ctx: pytest.fail("voice client constructed"))
    assert not stages._needs_model("tts", ctx) and not stages._needs_model("fit", ctx)
    stages._tts(ctx)
    stages._fit(ctx)
    record = json.loads((tmp_path / "narration" / "narration.json").read_text())
    assert record["lang"] == "ja" and record["lines"] == [] and record["timings"]["audio_sec"] == 0


def test_result_and_qa_ignore_stale_script_but_detect_rendered_commentary(tmp_path):
    request = {"target_lang": "en", "narration": {"voiceover": "none"}}
    write_json(tmp_path / "job.json", {"request": request})
    write_json(tmp_path / "src" / "meta.json", {"url": "https://example.com/source"})
    write_json(
        tmp_path / "narration" / "script.json",
        {
            "voiceover": "once",
            "title": "Upload",
            "description": "Desc",
            "hashtags": ["cat"],
            "hook_title": ["stale"],
            "captions": [{"kind": "reaction", "text": "stale"}],
        },
    )
    write_json(tmp_path / "narration" / "narration.json", {"lines": [{"text": "stale"}]})
    write_json(tmp_path / "out" / "render.json", {"voice": [], "shown": [], "end_hold_sec": 0})
    clip = build_result(tmp_path, {"request": request, "warnings": []})["clips"][0]
    assert clip["title"] == "Upload" and clip["description"] == "Desc" and clip["hashtags"] == ["cat"]
    assert clip["narration_script"] == "" and not clip["hook_title"] and not clip["commentary"]
    assert clip["credits"] == ["Source: https://example.com/source"]
    assert not [f for f in check_job(tmp_path, media=lambda *_: []) if f["check"] == "commentary_off"]
    write_json(tmp_path / "out" / "render.json", {"voice": [{"i": 0}], "shown": []})
    assert any(
        f["check"] == "commentary_off" and f["cause"] == "code" for f in check_job(tmp_path, media=lambda *_: [])
    )


def test_render_discards_stale_layers_before_voice_and_layout(tmp_path, monkeypatch):
    from fractions import Fraction

    from lss.render import stage

    write_json(tmp_path / "job.json", {"request": {"narration": {"enabled": False}, "captions": {"enabled": True}}})
    write_json(
        tmp_path / "subs" / "cues.json", {"lang": "en", "cues": [{"start": 0, "end": 1, "text": "source translation"}]}
    )
    write_json(
        tmp_path / "narration" / "script.json",
        {
            "voiceover": "once",
            "voiceover_at": "end",
            "end_hold_sec": 3,
            "hook_title": ["stale header"],
            "keywords": ["stale"],
            "captions": [{"kind": "emphasis", "text": "stale"}],
            "unplaced": {
                "dialogue": [{"start": 0, "end": 1, "text": "source translation"}],
                "captions": [{"kind": "reaction", "text": "stale"}],
            },
        },
    )
    write_json(tmp_path / "narration" / "narration.json", {"lines": [{"wav": "missing.wav"}]})
    monkeypatch.setattr(stage, "_inside", lambda *_: tmp_path / "unused")
    monkeypatch.setattr(
        stage.ff,
        "probe",
        lambda *_: SimpleNamespace(duration=5, fps=Fraction(30), width=1080, height=1920, has_audio=True),
    )
    monkeypatch.setattr(stage, "job_clips", lambda *_: {})
    monkeypatch.setattr(stage, "plan_effects", lambda *args: stage.fx.Plan())
    monkeypatch.setattr(stage, "_narration_wav", lambda *_: pytest.fail("stale wav accessed"))
    monkeypatch.setattr(stage, "in_step", lambda *_: pytest.fail("stale captions accessed"))
    monkeypatch.setattr(stage, "choose_music", lambda *a: None)
    seen = {}

    class Stop(Exception):
        pass

    def capture(speech, lang, total, **kwargs):
        seen.update(speech=speech, total=total, **kwargs)
        raise Stop

    monkeypatch.setattr(stage, "build_ass", capture)
    with pytest.raises(Stop):
        stage._render(tmp_path, None)
    assert seen["speech"] and seen["speech"][0]["text"] == "source translation"
    assert seen["total"] == 5 and not seen["title"] and not seen["captions"] and not seen["keywords"]
    assert seen["layout"].top == seen["layout"].bottom == 0


def test_restored_empty_cues_do_not_fall_back_to_asr(tmp_path):
    from lss.brain.job import load_transcript

    job = make_job(
        tmp_path,
        transcript([sentence(0, 1, "hello")], duration=5, cues=[{"start": 0, "end": 1, "text": "hello"}]),
        subs__cues={"restore": {}, "lang": "en", "cues": []},
    )
    assert writer._source_cues(job, load_transcript(job), 0, 5, "en") == []


def test_restored_placement_lock_survives_script_input(tmp_path):
    from lss.brain.job import load_transcript

    job = make_job(
        tmp_path,
        transcript([sentence(0, 1, "hello")], duration=5),
        subs__cues={
            "restore": {},
            "lang": "en",
            "backend": "deepl",
            "cues": [
                {"start": 0, "end": 1, "text": "hello", "source_text": "hello", "placement": "s0", "locked": True}
            ],
        },
    )
    [cue] = writer._source_cues(job, load_transcript(job), 0, 5, "en")
    assert cue["placement"] == "s0" and cue["locked"] is True
