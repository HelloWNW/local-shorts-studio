import json
import shutil
import subprocess

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.brain import BrainError, describe_scene, locate_burned_in
from lss.brain.llm import STR, ask, obj, open_slots
from lss.brain.scene import (
    burned_in,
    extract_frame,
    extract_frames,
    frame_times,
    located,
    shot_cuts,
    subject_boxes,
)
from lss.cli import main
from lss.config import Config, default_config_for
from lss.gpus import parse_nvidia_smi_csv
from lss.slots.client import user_message

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
REPLY = {
    "situation": "A cat and its owner at home; the cat sits still.",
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


def _three_shots(path):
    """4 s red, 1 s white, 4 s blue."""
    path.parent.mkdir(parents=True, exist_ok=True)
    src = [a for c, d in (("red", 4), ("white", 1), ("blue", 4)) for a in
           ("-f", "lavfi", "-i", f"color={c}:size=180x320:rate=10:duration={d}")]  # fmt: skip
    subprocess.run(["ffmpeg", "-v", "error", "-y", *src, "-filter_complex", "concat=n=3", str(path)], check=True)


def _reply(n, **extra):
    return {**REPLY, "frames": [f"frame {i}" for i in range(n)], **extra}


def test_frame_times_are_spread_and_bounded():
    assert frame_times(12) == [1.2, 3.6, 6.0, 8.4, 10.8]
    assert len(frame_times(2)) == 3 and len(frame_times(18)) == 8 and len(frame_times(60)) == 12
    assert frame_times(60)[-1] < 60


def test_every_shot_gets_a_frame():
    times = frame_times(12, [7.77, 9.17])  # the short middle shot was missed without the cuts
    assert len(times) == 5 and times == sorted(times)
    assert [sum(a < t < b for t in times) for a, b in ((0, 7.77), (7.77, 9.17), (9.17, 12))] == [3, 1, 1]
    assert len(frame_times(5, [1, 2, 3, 4])) == 5  # more shots than the length asks for


def test_flashes_are_no_shots_and_many_cuts_stay_bounded():
    assert frame_times(12, [0.1, 6.0, 6.1, 11.9]) == frame_times(12, [6.0])
    many = frame_times(40, [float(i) for i in range(1, 37)])  # 36 shots of 1 s, then one of 4 s
    assert len(many) == 12 and many[-1] == 38.0


@needs_ffmpeg
def test_shot_cuts_found_by_ffmpeg(tmp_path):
    video = tmp_path / "src/video.mp4"
    _three_shots(video)
    assert shot_cuts(tmp_path, video, 0.0, 9.0) == pytest.approx([4.0, 5.0], abs=0.11)
    assert shot_cuts(tmp_path, video, 3.0, 1.5) == pytest.approx([1.0], abs=0.11)  # relative to the segment


@needs_ffmpeg
def test_one_pass_takes_the_same_frames_as_single_seeks(tmp_path):
    video = tmp_path / "video.mp4"
    _three_shots(video)
    times = [0.5, 2.05, 4.45, 8.85]  # the last one falls on the last frame
    one = extract_frames(video, times, tmp_path)
    assert len(one) == 4 and not (tmp_path / "frame_4.jpg").exists()
    single = [extract_frame(video, t, tmp_path / "x.jpg") for t in times]
    assert one == single and len(set(one)) == 3  # red twice, white, blue


@needs_ffmpeg
def test_frame_after_the_end_is_an_error(tmp_path):
    video = tmp_path / "video.mp4"
    _three_shots(video)
    with pytest.raises(BrainError, match="frame at 20 s"):
        extract_frames(video, [1.0, 20.0], tmp_path)


def test_shot_cuts_reuse_the_reframe_detector(tmp_path):
    scenes = [{"start": 0.0, "end": 3.2, "layout": "track"}, {"start": 3.2, "end": 9.0, "layout": "general"}]
    job = make_job(tmp_path, transcript([]), reframe__reframe={"trajectory": {"scenes": scenes}})
    assert shot_cuts(job, job / "reframe/clip.mp4", 0.0, 9.0) == [3.2]


def test_unreadable_video_means_no_cuts(tmp_path):
    assert shot_cuts(tmp_path, tmp_path / "nope.mp4", 0.0, 9.0) == []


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
    (job / "scene").mkdir()
    (job / "scene/frame_9.jpg").write_bytes(b"old")
    with fake_slots(vision=[_reply(4), *[{"blocks": []}] * 4]) as (slots, fake):
        r = describe_scene(job, slots)
    assert json.loads((job / "scene/scene.json").read_text()) == r
    assert [f["t"] for f in r["frames"]] == [1.125, 3.375, 5.625, 7.875] and r["frames"][1]["description"] == "frame 1"
    assert all((job / f["path"]).read_bytes().startswith(b"\xff\xd8\xff") for f in r["frames"])
    assert r["burned_in_text"]["region"] == "bottom" and r["objects"] == ["sofa"] and r["model"] == "vlm"
    content = fake.calls("/v1/chat/completions")[0]["messages"][-1]["content"]
    assert [p["type"] for p in content] == ["text"] + ["image_url"] * 4
    assert not (job / "scene/frame_9.jpg").exists()  # left by an earlier run
    # Issue #50: a situation brief for the translator (relationships, what they do, what is funny).
    assert r["situation"].startswith("A cat and its owner") and "what they are to each other" in content[0]["text"]


@needs_ffmpeg
def test_scene_falls_back_to_the_source_segment(tmp_path):
    job = make_job(tmp_path, transcript([]), highlight__segments={"segments": [{"start": 3, "end": 9}]})
    _video(job / "src/video.mp4")
    with fake_slots(vision=[_reply(3), *[{"blocks": []}] * 3]) as (slots, _):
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


# --- where burned-in text is ------------------------------------------------------------------


def _box(text, top, bottom):
    return {"text": text, "bbox_2d": [100, top, 800, bottom]}


def test_located_merges_a_text_over_the_frames():
    title = [_box("POV: cat", top, top + 60) for top in (240, 250, 270)]
    b = located([(1.5, [title[0], _box("hello", 640, 700)]), (4.5, [title[1]]), (7.5, [title[2], _box(" ", 1, 2)])])
    assert b["region"] == "top" and b["text"] == "POV: cat / hello"
    assert b["blocks"] == [
        {
            "text": "POV: cat",
            "y": 0.28,
            "region": "top",
            "top": 0.25,
            "bottom": 0.31,
            "left": 0.1,
            "right": 0.8,
            "seen_at": [1.5, 4.5, 7.5],
        },
        {
            "text": "hello",
            "y": 0.67,
            "region": "bottom",
            "top": 0.64,
            "bottom": 0.7,
            "left": 0.1,
            "right": 0.8,
            "seen_at": [1.5],
        },
    ]
    assert located([(1.5, [])])["present"] is False


@needs_ffmpeg
def test_scene_locates_text_frame_by_frame(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    cat = [[300, 400, 700, 900]]
    boxes = [{"blocks": [_box("POV: cat", 250, 310)], "subjects": cat}] * 2 + [{"blocks": [], "subjects": []}] * 2
    with fake_slots(vision=[_reply(4), *boxes]) as (slots, fake):
        r = describe_scene(job, slots)
    (b,) = r["burned_in_text"]["blocks"]
    assert (b["top"], b["bottom"], b["seen_at"]) == (0.25, 0.31, [1.125, 3.375])  # not the 0.75 of the first reply
    assert [c["step"] for c in r["timings"]["llm"]] == ["scene"] and r["warnings"] == []
    assert [c["step"] for c in r["timings"]["locate"]["llm"]] == ["locate_text"] * 4
    assert r["subjects"] == [
        {"t": t, "left": 0.3, "top": 0.4, "right": 0.7, "bottom": 0.9}
        for t in r["burned_in_text"]["blocks"][0]["seen_at"]
    ]
    images = [
        sum(p["type"] == "image_url" for p in c["messages"][-1]["content"]) for c in fake.calls("/v1/chat/completions")
    ]
    assert images == [4, 1, 1, 1, 1]


@needs_ffmpeg
def test_scene_keeps_the_estimate_when_text_cannot_be_located(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    with fake_slots(vision=[_reply(4), "{oops", "{oops"]) as (slots, _):
        r = describe_scene(job, slots)
    assert r["burned_in_text"]["blocks"] == [{"text": "POV: cat", "y": 0.75, "region": "bottom"}]
    assert "estimates" in r["warnings"][0]


@needs_ffmpeg
def test_scene_without_burned_in_text_asks_only_for_the_subject(tmp_path, monkeypatch):
    monkeypatch.setattr("lss.brain.scene.MAX_SUBJECT_FRAMES", 2)
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    found = [{"blocks": [_box("noise", 1, 2)], "subjects": [[100, 200, 300, 400], [500, 100, 600, 300]]}] * 2
    with fake_slots(vision=[_reply(4, overlay_text=[]), *found]) as (slots, fake):
        r = describe_scene(job, slots)
        assert locate_burned_in(job, slots) == r  # nothing left to ask
    assert len(fake.calls("/v1/chat/completions")) == 3
    assert r["burned_in_text"]["present"] is False  # text found on the way is not used
    first, last = r["frames"][0]["t"], r["frames"][-1]["t"]
    box = {"left": 0.1, "top": 0.1, "right": 0.6, "bottom": 0.4}
    assert r["subjects"] == [{"t": first, **box}, {"t": last, **box}]


def test_subject_boxes_skip_broken_ones():
    assert subject_boxes([(1.0, [[5, 5, 5, 9]]), (2.0, [])]) == []


@needs_ffmpeg
def test_text_can_be_located_later(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    found = [{"blocks": [_box("POV: cat", 250, 310)], "subjects": []}] * 4
    with fake_slots(vision=[_reply(4), *found]) as (slots, fake):
        rough = describe_scene(job, slots, locate=False)
        assert rough["burned_in_text"]["blocks"] == [{"text": "POV: cat", "y": 0.75, "region": "bottom"}]
        exact = locate_burned_in(job, slots)
        assert exact["burned_in_text"]["blocks"][0]["top"] == 0.25 and exact["frames"] == rough["frames"]
        assert locate_burned_in(job, slots) == exact  # a second run has nothing left to do
        assert len(fake.calls("/v1/chat/completions")) == 5


# --- script v4: few comments -> look at the video more often -------------------------------------------------------


def test_few_comments_are_counted_without_gifs_mentions_or_duplicates(tmp_path, monkeypatch):
    from lss.brain.job import comment_signal, few_comments

    raw = [{"text": "", "likes": 900}, {"text": "@someone @other", "likes": 50}, {"text": "🔥🔥", "likes": 40},
           {"text": "Now he gotta eat one more", "likes": 11}, {"text": "now he gotta eat one more", "likes": 3},
           {"text": "@pal look, give him more cards", "likes": 2}]  # fmt: skip
    job = make_job(tmp_path, transcript([]), comments=raw)
    assert comment_signal(job) == (2, 13)
    monkeypatch.delenv("LSS_COMMENT_THRESHOLD")
    assert few_comments(job) == "2 useful comment(s), fewer than 5"
    assert few_comments(job, {"LSS_COMMENT_THRESHOLD": "2"}).startswith("the useful comments have 13 likes")
    assert few_comments(job, {"LSS_COMMENT_THRESHOLD": "0"}) is None  # switched off
    many = make_job(tmp_path / "b", transcript([]), comments=[{"text": f"joke {i}", "likes": 9} for i in range(5)])
    assert few_comments(many) is None


def test_dense_frame_times():
    from lss.brain.scene import DENSE_MAX_FRAMES

    assert len(frame_times(14, sec_per_frame=1.0, max_frames=DENSE_MAX_FRAMES)) == 14
    assert len(frame_times(60, sec_per_frame=1.0, max_frames=DENSE_MAX_FRAMES)) == 30


@needs_ffmpeg
def test_few_comments_mean_a_frame_a_second_and_what_happens_between(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_COMMENT_THRESHOLD")
    job = make_job(tmp_path, transcript([]), comments=[{"text": "lol", "likes": 1}])
    _video(job / "reframe/clip.mp4", seconds=5)
    between = [f"step {i}" for i in range(4)]
    with fake_slots(vision=[_reply(5, between=between), *[{"blocks": []}] * 4]) as (slots, fake):
        r = describe_scene(job, slots)
    assert len(r["frames"]) == 5 and r["sampling"] == "dense" and "fewer than 5" in r["sampling_reason"]
    assert [f.get("then") for f in r["frames"]] == [*between, None]
    body = fake.calls("/v1/chat/completions")[0]
    assert "- between: 4 entries" in body["messages"][-1]["content"][0]["text"]
    image = (job / r["frames"][0]["path"]).read_bytes()
    assert image.startswith(b"\xff\xd8\xff")


@needs_ffmpeg
def test_enough_comments_keep_normal_sampling(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_COMMENT_THRESHOLD")
    comments = [{"text": f"the lid is backwards {i}", "likes": 30} for i in range(6)]
    job = make_job(tmp_path, transcript([]), comments=comments)
    _video(job / "reframe/clip.mp4", seconds=5)
    with fake_slots(vision=[_reply(3), *[{"blocks": []}] * 3]) as (slots, fake):
        r = describe_scene(job, slots)
    assert (r["sampling"], r["sampling_reason"], len(r["frames"])) == ("normal", None, 3)
    assert "between" not in fake.calls("/v1/chat/completions")[0]["messages"][-1]["content"][0]["text"]
