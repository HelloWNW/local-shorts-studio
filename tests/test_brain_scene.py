import json
import shutil
import subprocess

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.brain import BrainError, describe_scene, locate_burned_in, locate_subjects
from lss.brain.llm import STR, ask, obj, open_slots
from lss.brain.scene import (
    _around_cuts,
    _windows,
    burned_in,
    extract_frame,
    extract_frames,
    frame_times,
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


# --- where the subject is (text in the picture: lss.ocr) ------------------------------------------------------


@needs_ffmpeg
def test_scene_locates_the_subject_frame_by_frame(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    cat = [[300, 400, 700, 900]]
    with fake_slots(vision=[_reply(4), *[{"subjects": cat}] * 2, *[{"subjects": []}] * 2]) as (slots, fake):
        r = describe_scene(job, slots)
    assert [c["step"] for c in r["timings"]["llm"]] == ["scene"] and r["warnings"] == []
    assert [c["step"] for c in r["timings"]["locate"]["llm"]] == ["locate_subject"] * 4
    assert r["subjects"] == [
        {"t": f["t"], "left": 0.3, "top": 0.4, "right": 0.7, "bottom": 0.9} for f in r["frames"][:2]
    ]
    assert r["burned_in_text"]["blocks"] == [{"text": "POV: cat", "y": 0.75, "region": "bottom"}]  # only described
    calls = fake.calls("/v1/chat/completions")
    assert [sum(p["type"] == "image_url" for p in c["messages"][-1]["content"]) for c in calls] == [4, 1, 1, 1, 1]
    assert "bbox_2d" in str(calls[1]["messages"][-1]) and "caption" not in str(calls[1]["messages"][-1])


@needs_ffmpeg
def test_scene_without_a_subject_still_works(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    with fake_slots(vision=[_reply(4), "{oops", "{oops"]) as (slots, _):
        r = describe_scene(job, slots)
    assert r["subjects"] == [] and "subject not located" in r["warnings"][0]


@needs_ffmpeg
def test_subject_on_a_few_frames_only_and_once(tmp_path, monkeypatch):
    monkeypatch.setattr("lss.brain.scene.MAX_SUBJECT_FRAMES", 2)
    job = make_job(tmp_path, transcript([]))
    _video(job / "reframe/clip.mp4")
    found = [{"subjects": [[100, 200, 300, 400], [500, 100, 600, 300]]}] * 2
    with fake_slots(vision=[_reply(4, overlay_text=[]), *found]) as (slots, fake):
        rough = describe_scene(job, slots, locate=False)
        assert "subjects" not in rough
        r = locate_subjects(job, slots)
        assert locate_burned_in(job, slots) == r  # nothing left to ask
    assert len(fake.calls("/v1/chat/completions")) == 3
    first, last = r["frames"][0]["t"], r["frames"][-1]["t"]
    box = {"left": 0.1, "top": 0.1, "right": 0.6, "bottom": 0.4}
    assert r["subjects"] == [{"t": first, **box}, {"t": last, **box}]


def test_subject_boxes_skip_broken_ones():
    assert subject_boxes([(1.0, [[5, 5, 5, 9]]), (2.0, [])]) == []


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


# --- frames on both sides of every cut ------------------------------------------------------------------------


def _synthetic(monkeypatch, tmp_path, pts, cuts, duration, *, dense=False, segment=None):
    """A job whose video, frame times and images are made up: every image names its own time."""
    job = make_job(tmp_path, transcript([]), **({"highlight__segments": {"segments": [segment]}} if segment else {}))
    name = "src/video.mp4" if segment else "reframe/clip.mp4"
    (job / name).parent.mkdir(parents=True, exist_ok=True)
    (job / name).write_bytes(b"x")
    taken: list[list[float]] = []

    def selected(video, stamps, out, width):
        taken.append(list(stamps))
        return [f"{t:.4f}".encode() for t in stamps]

    monkeypatch.setattr("lss.brain.scene.probe_duration", lambda p: duration)
    monkeypatch.setattr("lss.brain.scene.shot_cuts", lambda *a: list(cuts))
    monkeypatch.setattr("lss.brain.scene._frame_pts", lambda *a: list(pts))
    monkeypatch.setattr("lss.brain.scene._extract_selected", selected)
    monkeypatch.setattr("lss.brain.scene.few_comments", lambda j: "few" if dense else None)
    return job, taken


def _extra(n, tag, dense=False):
    between = {"between": [f"{tag} t{i}" for i in range(n - 1)]} if dense else {}
    return {"frames": [f"{tag} f{i}" for i in range(n)], **between}


def _sizes(fake):
    calls = fake.calls("/v1/chat/completions")
    return [sum(p["type"] == "image_url" for p in c["messages"][-1]["content"]) for c in calls]


def test_both_sides_of_each_cut_are_real_frames():
    pts = [10.0, 10.04, 10.11, 10.2667, 10.3, 10.9]  # variable spacing, segment starting at 10 s
    shown, base, pairs, warnings = _around_cuts(pts, 10.0, 1.0, [0.05, 0.5], [0.267, 0.3])
    assert shown == pytest.approx([0.11, 0.2667, 0.3, 0.9]) and base == [0, 3]
    assert pairs == [(0.267, 0, 1), (0.3, 1, 2)] and warnings == []  # a rounded time keeps its frame; shared frames
    shown, _, pairs, warnings = _around_cuts([0.5, 0.6], 0.0, 1.0, [0.5], [0.2, 0.8])
    assert pairs == [(0.2, None, 0), (0.8, 1, None)]
    assert warnings == ["no frame before the cut at 0.200 s", "no frame after the cut at 0.800 s"]


def test_long_runs_are_split_with_one_shared_frame():
    assert _windows(30, set(range(30)), 12) == [range(0, 12), range(11, 23), range(22, 30)]
    assert _windows(8, {3}, 12) == [range(2, 5)] and _windows(8, set(), 12) == []


def test_dense_scene_adds_the_frames_around_the_cuts(tmp_path, monkeypatch):
    pts = [k / 30 for k in range(450)]
    job, taken = _synthetic(monkeypatch, tmp_path, pts, [4.6, 10.267], 15.0, dense=True)
    base = _reply(15, between=[f"step {i}" for i in range(14)])
    with fake_slots(vision=[base, _extra(4, "a", True), _extra(4, "b", True)]) as (slots, fake):
        r = describe_scene(job, slots, locate=False)
    assert len(r["frames"]) == 19 and len(taken[0]) == 19 and _sizes(fake) == [15, 4, 4]
    assert [f["path"] for f in r["frames"]] == [f"scene/frame_{i}.jpg" for i in range(19)]
    assert sum("then" in f for f in r["frames"]) == 18 and "then" not in r["frames"][-1]
    assert [c["cut"] for c in r["cut_pairs"]] == r["cuts"] == [4.6, 10.267]
    for pair in r["cut_pairs"]:
        a, b = r["frames"][pair["before"]], r["frames"][pair["after"]]
        assert pair["after"] == pair["before"] + 1 and a["t"] < pair["cut"] <= b["t"] + 0.001
    first = r["cut_pairs"][0]["before"]  # the window opens one frame earlier, on a baseline frame
    assert r["frames"][first - 1]["description"] == f"frame {first - 1}"
    assert [f["description"] for f in r["frames"][first : first + 3]] == ["a f1", "a f2", "a f3"]
    assert [f["then"] for f in r["frames"][first - 1 : first + 2]] == ["a t0", "a t1", "a t2"]
    assert r["situation"] == REPLY["situation"] and r["burned_in_text"]["present"]
    text = fake.calls("/v1/chat/completions")[1]["messages"][-1]["content"][0]["text"]
    assert "Frames 2 and 3 straddle a detected cut." in text and "timestamp" not in text
    assert len(r["timings"]["llm"]) == 3


def test_a_source_segment_offset_is_taken_off_once_and_flashes_count(tmp_path, monkeypatch):
    pts = [k / 10 for k in range(200)]
    job, taken = _synthetic(monkeypatch, tmp_path, pts, [1.0, 1.1, 1.1], 6.0, segment={"start": 3, "end": 9})
    with fake_slots(vision=[_reply(3), _extra(5, "x")]) as (slots, _):
        r = describe_scene(job, slots, locate=False)
    assert [f["t"] for f in r["frames"]] == [0.5, 0.9, 1.0, 1.1, 2.3, 4.8]
    assert taken[0] == pytest.approx([3.5, 3.9, 4.0, 4.1, 5.3, 7.8])
    assert r["cuts"] == [1.0, 1.1]
    assert [(p["before"], p["after"]) for p in r["cut_pairs"]] == [(1, 2), (2, 3)]
    assert all("then" not in f for f in r["frames"])


def test_an_empty_supplemental_description_is_an_error(tmp_path, monkeypatch):
    job, _ = _synthetic(monkeypatch, tmp_path, [k / 10 for k in range(60)], [3.0], 6.0)
    bad = {"frames": [""] * 4}
    with fake_slots(vision=[_reply(3), bad, bad]) as (slots, _), pytest.raises(BrainError, match="is empty"):
        describe_scene(job, slots, locate=False)


@needs_ffmpeg
def test_real_cuts_get_the_frames_on_both_sides(tmp_path):
    job = make_job(tmp_path, transcript([]))
    _three_shots(job / "reframe/clip.mp4")
    with fake_slots(vision=[_reply(4), _extra(7, "a")]) as (slots, _):
        r = describe_scene(job, slots, locate=False)
    assert len(r["frames"]) == 8 and r["warnings"] == []
    times = [f["t"] for f in r["frames"]]
    assert times == sorted(set(times))
    assert [(times[p["before"]], times[p["after"]]) for p in r["cut_pairs"]] == [
        (pytest.approx(3.9), pytest.approx(4.0)), (pytest.approx(4.9), pytest.approx(5.0))
    ]  # fmt: skip
    for p in r["cut_pairs"]:
        a, b = (job / r["frames"][p[k]]["path"] for k in ("before", "after"))
        assert a.read_bytes() != b.read_bytes()


def test_a_failed_cut_detector_is_reported(tmp_path):
    warnings: list[str] = []
    assert shot_cuts(tmp_path, tmp_path / "nope.mp4", 0.0, 9.0, warnings) == []
    assert warnings and "not detected" in warnings[0]


def test_clip_bounds_are_strict():
    pts = [k / 25 for k in range(250, 276)]  # 10.00 .. 11.00 s, clip [10.001, 11.001)
    shown, _, pairs, warnings = _around_cuts(pts, 10.001, 1.0, [0.5], [0.039, 0.999])
    assert shown[0] == pytest.approx(0.039) and shown[-1] == pytest.approx(0.999)  # not 10.00; 11.00 is inside
    assert pairs[0] == (0.039, None, 0) and pairs[1][2] == len(shown) - 1
    assert warnings == ["no frame before the cut at 0.039 s"]


def test_only_a_rounded_detector_time_snaps_back():
    pts = [0.0, 0.999, 1.04]
    assert _around_cuts(pts, 0.0, 2.0, [0.0], [0.9994])[2] == [(0.9994, 0, 1)]  # the same frame, rounded
    assert _around_cuts(pts, 0.0, 2.0, [0.0], [1.0])[2] == [(1.0, 1, 2)]  # 1 ms before the cut: the old shot


def test_close_cuts_stay_distinct(tmp_path, monkeypatch):
    pts, cuts = [0.96, 1.0001, 1.0004, 1.04], [1.0001, 1.0004]
    shown, _, pairs, _ = _around_cuts(pts, 0.0, 2.0, [0.0], cuts)
    assert [(shown[a], shown[b]) for _, a, b in pairs] == [(0.96, 1.0001), (1.0001, 1.0004)]
    job, _ = _synthetic(monkeypatch, tmp_path, pts, cuts, 2.0)
    with fake_slots(vision=[_reply(2), _extra(4, "x")]) as (slots, _):
        r = describe_scene(job, slots, locate=False)
    assert r["cuts"] == [1.0, 1.0]  # only the labels are rounded
    assert [(p["before"], p["after"]) for p in r["cut_pairs"]] == [(0, 1), (1, 2)]


def test_sample_times_on_one_frame_are_asked_about_once(tmp_path, monkeypatch):
    job, _ = _synthetic(monkeypatch, tmp_path, [0.0, 0.1, 1.55, 2.0, 2.5], [2.0], 3.0)
    with fake_slots(vision=[_reply(2), _extra(3, "x")]) as (slots, fake):
        r = describe_scene(job, slots, locate=False)
    assert _sizes(fake) == [2, 3]  # 0.5 s and 1.5 s both give the frame at 1.55 s
    body = fake.calls("/v1/chat/completions")[0]
    assert "These 2 frames" in body["messages"][-1]["content"][0]["text"]
    assert "at 1.55 s, 2.5 s." in body["messages"][-1]["content"][0]["text"]
    assert body["response_format"]["json_schema"]["schema"]["properties"]["frames"]["maxItems"] == 2
    assert [f["t"] for f in r["frames"]] == [1.55, 2.0, 2.5]
    assert [f["description"] for f in r["frames"]] == ["frame 0", "x f1", "x f2"]
