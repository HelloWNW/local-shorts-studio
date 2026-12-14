import json

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.brain import BrainError, HighlightRequest, select_highlight
from lss.brain.highlight import choose, fit_segment, windows
from lss.brain.job import Transcript, load_transcript, top_comments


def _t(sentences, words=()):
    return Transcript("en", False, 0.9, None, list(sentences), list(words))


def _segment(start, end, score=0.8, **extra):
    return {"start": start, "end": end, "score": score, "reason": "r", "hook": "h", "title": "t", **extra}


TALK = [sentence(i * 5, i * 5 + 4.5, f"sentence {i}") for i in range(60)]  # 300 s of speech


# --- windows ---------------------------------------------------------------------------------


def test_windows_short_transcript_is_one_window():
    assert windows(TALK) == [TALK]


def test_windows_overlap_and_cover_everything():
    long = [sentence(i * 10, i * 10 + 9, "x") for i in range(300)]  # 50 min
    parts = windows(long)
    assert len(parts) == 3
    for a, b in zip(parts, parts[1:], strict=False):
        assert a[-1]["end"] - a[0]["start"] <= 1200
        assert 40 <= a[-1]["end"] - b[0]["start"] <= 70
    assert parts[0][0] == long[0] and parts[-1][-1] == long[-1]


def test_windows_respect_the_token_budget_and_always_advance():
    dense = [sentence(i * 10, i * 10 + 9, "あ" * 900) for i in range(30)]
    parts = windows(dense, max_tokens=2000)
    assert all(len(p) <= 2 for p in parts)
    assert {s["start"] for p in parts for s in p} == {s["start"] for s in dense}
    assert len(windows([sentence(0, 5, "あ" * 9000), sentence(5, 9, "い")], max_tokens=100)) == 2


# --- snapping and duration bounds ------------------------------------------------------------


def test_fit_segment_snaps_to_sentences_with_breathing_room():
    s, e = fit_segment(101.3, 133.0, _t(TALK), 300, 20, 60)
    assert (s, e) == (99.85, 134.8)


def test_fit_segment_extends_short_and_trims_long():
    s, e = fit_segment(100, 104, _t(TALK), 300, 20, 60)
    assert 20 <= e - s <= 60 and s <= 100
    s, e = fit_segment(100, 280, _t(TALK), 300, 20, 60)
    assert 20 <= e - s <= 60


def test_fit_segment_cuts_one_endless_sentence_on_a_word():
    words = [{"start": i, "end": i + 0.8, "word": " w"} for i in range(100)]
    s, e = fit_segment(0, 100, _t([sentence(0, 100, "x")], words), 100, 20, 60)
    assert (s, e) == (0.0, 59.8)


def test_fit_segment_widens_into_silence_and_rejects_nonsense():
    assert fit_segment(50, 52, _t([sentence(50, 52, "hi")]), 60, 20, 60) == (40.0, 60)
    assert fit_segment(50, 40, _t(TALK), 300, 20, 60) is None


def test_choose_keeps_the_best_of_overlapping():
    a, b, c = _segment(0, 30, 0.5), _segment(20, 50, 0.9), _segment(60, 90, 0.7)
    assert choose([a, b, c], 3) == [b, c]
    assert choose([a, b, c], 1) == [b]


# --- stage -----------------------------------------------------------------------------------


def test_short_video_is_whole_without_llm(tmp_path):
    job = make_job(tmp_path, transcript([sentence(1, 3, "hello")], duration=17.5), meta={"description": "POV: cats"})
    r = select_highlight(job, None)
    assert r["mode"] == "whole" and not r["speechless"] and r["model"] is None
    assert (r["segments"][0]["start"], r["segments"][0]["end"]) == (0.0, 17.5)
    assert r["segments"][0]["title"] == r["segments"][0]["hook"] == "POV: cats"
    assert json.loads((job / "highlight/segments.json").read_text()) == r


def test_speechless_video_is_whole_and_long_one_warns(tmp_path):
    r = select_highlight(make_job(tmp_path / "a", transcript([], duration=12)), None)
    assert r["mode"] == "whole" and r["speechless"] and r["warnings"] == []
    r = select_highlight(make_job(tmp_path / "b", transcript([], duration=400)), None)
    assert r["mode"] == "whole" and "no speech" in r["warnings"][0]


def test_long_video_uses_the_llm(tmp_path):
    comments = [{"text": "the bit at the end!", "likes": 9, "author": "someone_42", "replies": []}]
    meta = {"title": "Talk https://spam.example"}
    job = make_job(tmp_path, transcript(TALK, duration=300), meta=meta, comments=comments)
    reply = {"segments": [_segment(10, 40, 0.4), _segment(101, 133, 0.9, title="Best"), _segment(105, 140, 0.8)]}
    with fake_slots([reply]) as (slots, fake):
        r = select_highlight(job, slots, HighlightRequest(clip_count=2, focus="the punchline", lang="ja"))
    assert r["mode"] == "highlight" and r["model"] == "text-llm"
    assert [s["title"] for s in r["segments"]] == ["Best", "t"]
    assert r["timings"]["llm"][0]["step"] == "highlight 1/1"
    prompt = fake.prompts()[0]
    assert "[100.0 - 104.5] sentence 20" in prompt and "the punchline" in prompt and "Japanese" in prompt
    assert "the bit at the end!" in prompt
    assert "someone_42" not in prompt and "spam.example" not in prompt


def test_segment_outside_the_transcript_is_repaired(tmp_path):
    job = make_job(tmp_path, transcript(TALK, duration=300))
    with fake_slots([{"segments": [_segment(900, 930)]}, {"segments": [_segment(100, 130)]}]) as (slots, fake):
        r = select_highlight(job, slots)
    assert len(r["segments"]) == 1 and [c["round"] for c in r["timings"]["llm"]] == ["first", "repair"]
    assert "not inside the transcript" in fake.prompts()[1]


def test_one_failed_window_of_many_is_a_warning(tmp_path):
    long = [sentence(i * 10, i * 10 + 9, "x") for i in range(200)]
    job = make_job(tmp_path, transcript(long, duration=2000))
    with fake_slots(["no json", "no json", {"segments": [_segment(1500, 1530)]}]) as (slots, _):
        r = select_highlight(job, slots)
    assert len(r["segments"]) == 1 and "highlight 1/2" in r["warnings"][0]


def test_request_validation():
    for bad in ({"min_sec": 30, "max_sec": 20}, {"clip_count": 0}, {"lang": "xx"}):
        with pytest.raises(ValueError):
            HighlightRequest(**bad)


# --- job folder ------------------------------------------------------------------------------


def test_missing_or_broken_inputs_are_clear_errors(tmp_path):
    with pytest.raises(BrainError, match="run the asr stage"):
        load_transcript(tmp_path)
    (tmp_path / "asr").mkdir()
    (tmp_path / "asr/transcript.json").write_text("{broken")
    with pytest.raises(BrainError, match="transcript.json unreadable"):
        load_transcript(tmp_path)


def test_cli_asr_output_is_accepted(tmp_path):
    (tmp_path / "asr").mkdir()
    rec = {"language": "en", "segments": [{"start": 0, "end": 1, "text": " hi", "words": [{"start": 0, "end": 1}]}]}
    (tmp_path / "asr/video.asr.json").write_text(json.dumps(rec))
    t = load_transcript(tmp_path)
    assert t.sentences == [{"start": 0.0, "end": 1.0, "text": "hi"}] and len(t.words) == 1


def test_top_comments_rank_dedupe_and_drop_names(tmp_path):
    raw = [
        {"text": "❤️🔥", "likes": 99, "author": "a"},
        {"text": "low", "likes": 1, "author": "b"},
        {"text": "The lid is backwards", "likes": 50, "author": "c", "replies": [{"text": "lol true", "author": "d"}]},
        {"text": "the lid is backwards", "likes": 3, "author": "e"},
    ]
    job = make_job(tmp_path, transcript([]), comments=raw)
    assert top_comments(job) == [
        {"text": "The lid is backwards", "likes": 50, "reply": "lol true"},
        {"text": "low", "likes": 1, "reply": None},
    ]


def test_the_class_says_what_makes_a_good_moment(tmp_path):
    copy = {"id": "dogs", "effective": {"prompts": {"highlight": "Prefer splashes.", "script": "not for this stage"}}}
    job = make_job(tmp_path, transcript(TALK, duration=300), classify__class_snapshot=copy)
    with fake_slots([{"segments": [_segment(10, 40)]}]) as (slots, fake):
        select_highlight(job, slots)
    system = fake.calls("/v1/chat/completions")[0]["messages"][0]["content"]
    assert system.endswith("Prefer splashes.")
