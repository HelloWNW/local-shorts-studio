import json
import shutil
import subprocess

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.brain import BrainError, describe_scene
from lss.brain.llm import STR, ask, obj, open_slots
from lss.brain.scene import burned_in, frame_times
from lss.cli import main
from lss.config import Config, default_config_for
from lss.gpus import parse_nvidia_smi_csv
from lss.slots.client import user_message

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
REPLY = {
    "setting": "a room",
    "people": "a cat",
    "action": "it sits",
    "objects": ["sofa", ""],
    "overlay_text": [{"text": "POV: cat", "y": 750, "frames": 3}],
}


def _video(path, seconds=9):
    path.parent.mkdir(parents=True, exist_ok=True)
    src = f"testsrc=size=1080x1920:rate=5:duration={seconds}"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, str(path)], check=True)


def _reply(n, **extra):
    return {**REPLY, "frames": [f"frame {i}" for i in range(n)], **extra}


def test_frame_times_are_spread_and_bounded():
    assert frame_times(12) == [1.5, 4.5, 7.5, 10.5]
    assert len(frame_times(2)) == 3 and len(frame_times(60)) == 6
    assert frame_times(60)[-1] < 60


def test_burned_in_region_is_where_text_shows_most():
    blocks = [
        {"text": "POV: title", "y": 250, "frames": 6},
        {"text": "hello", "y": 700, "frames": 1},
        {"text": "world", "y": 700, "frames": 1},
    ]
    b = burned_in(blocks)
    assert b["region"] == "top" and [x["region"] for x in b["blocks"]] == ["top", "bottom", "bottom"]
    assert b["text"] == "POV: title / hello / world" and b["blocks"][0] == {
        "text": "POV: title", "y": 0.25, "region": "top",
    }  # fmt: skip
    assert burned_in([]) == {"present": False, "region": None, "text": "", "blocks": []}
    assert burned_in([{"text": " ", "y": 10, "frames": 1}])["present"] is False


@needs_ffmpeg
def test_scene_from_the_reframed_clip(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    with fake_slots(vision=[_reply(3)]) as (slots, fake):
        r = describe_scene(job, slots)
    assert json.loads((job / "scene/scene.json").read_text()) == r
    assert [f["t"] for f in r["frames"]] == [1.5, 4.5, 7.5] and r["frames"][1]["description"] == "frame 1"
    assert all((job / f["path"]).read_bytes().startswith(b"\xff\xd8\xff") for f in r["frames"])
    assert r["burned_in_text"]["region"] == "bottom" and r["objects"] == ["sofa"] and r["model"] == "vlm"
    content = fake.calls("/v1/chat/completions")[0]["messages"][-1]["content"]
    assert [p["type"] for p in content] == ["text"] + ["image_url"] * 3


@needs_ffmpeg
def test_scene_falls_back_to_the_source_segment(tmp_path):
    job = make_job(tmp_path, transcript([]), highlight__segments={"segments": [{"start": 3, "end": 9}]})
    _video(job / "src/video.mp4")
    with fake_slots(vision=[_reply(3)]) as (slots, _):
        assert [f["t"] for f in describe_scene(job, slots)["frames"]] == [1.0, 3.0, 5.0]


def test_scene_without_any_video(tmp_path):
    with fake_slots(vision=[]) as (slots, _), pytest.raises(BrainError, match="fetch stage"):
        describe_scene(make_job(tmp_path, transcript([])), slots)


# --- LLM calls -------------------------------------------------------------------------------

ASK = {"task": "text_llm", "messages": [user_message("q")], "schema": obj(a=STR), "step": "s", "retry_wait": 0}


def test_ask_repairs_once_and_shows_the_bad_reply():
    with fake_slots(["{oops", {"a": "ok"}]) as (slots, fake):
        r = ask(slots, **ASK)
    assert r.data == {"a": "ok"} and [c["round"] for c in r.calls] == ["first", "repair"]
    body = fake.calls("/v1/chat/completions")[1]
    assert body["messages"][1] == {"role": "assistant", "content": "{oops"}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_ask_gives_up_after_the_repair_round():
    with fake_slots([{"b": 1}, {"b": 1}]) as (slots, _), pytest.raises(BrainError, match="repair round") as e:
        ask(slots, **ASK)
    assert e.value.retryable


def test_ask_keeps_a_usable_reply_when_advice_is_not_followed():
    replies = [{"a": "long"}, "{oops"]
    with fake_slots(replies) as (slots, _):
        assert ask(slots, **ASK, advise=lambda d: ["too long"]).data == {"a": "long"}


def test_ask_retries_transport_errors_then_reports_them_retryable():
    with fake_slots([]) as (slots, fake):
        fake.health_status = 503
        with pytest.raises(BrainError, match="no healthy slot") as e:
            ask(slots, **ASK)
        assert e.value.retryable and len(fake.calls("/health")) == 3


def test_open_slots_urls():
    s = open_slots(env={"LSS_LLM_TEXT_URL": "http://t:1"})
    assert s.urls == {"llm-a": "http://t:1", "llm-b": "http://llm-b:8080"}
    with pytest.raises(ValueError, match="LSS_LLM_TEXT_URL"):
        open_slots(env={"LSS_LLM_TEXT_URL": "t:1"})
    gpu = parse_nvidia_smi_csv("0, NVIDIA GeForce RTX 3060, GPU-00000000-0000-0000-0000-0000000000a0, 12288\n")
    one = Config.model_validate(default_config_for(gpu))
    with pytest.raises(ValueError, match="differ"):
        open_slots(one, env={"LSS_LLM_TEXT_URL": "http://t:1", "LSS_LLM_VISION_URL": "http://v:1"})


# --- CLI -------------------------------------------------------------------------------------


def test_cli_highlight(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    job = make_job(tmp_path / "job", transcript([sentence(0, 5, "hi")], duration=10), meta={"title": "Hi"})
    assert main(["highlight", str(job)]) == 0
    assert "whole  0-10 s" in capsys.readouterr().out
    assert main(["highlight", str(tmp_path / "nope")]) == 2
    assert main(["highlight", str(job), "--min-sec", "90"]) == 2
    (job / "asr/transcript.json").unlink()
    assert main(["highlight", str(job)]) == 1
    with pytest.raises(SystemExit):
        main(["script", str(job), "--lang", "xx"])
