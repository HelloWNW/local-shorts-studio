"""What is said is never dropped for reading time (review of build f4f2fb5).

tests/fixtures/keep/*.json are the text and times of four v5 videos (narration captions in step with the voice,
the script's other captions, its dialogue; no media). There the schedule left out five lines of UNO, the opening
line of Miata, and the cat's punchline as a "duplicate"."""

import json
from pathlib import Path

import pytest

from lss.subs.lines import rules_for
from lss.subs.schedule import problems, schedule

FIXTURES = Path(__file__).parent / "fixtures" / "keep"
VIDEOS = sorted(p.stem for p in FIXTURES.glob("*.json"))


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def replay(fx):
    heard = [*fx["dialogue"], *fx["overlays"]]
    return schedule(fx["narration"], heard, fx["captions"], "ja", fx["duration_sec"])


def shown(speech):
    return "".join(c["text"] for c in speech).replace("\n", "").replace(" ", "")


def overlaps(pieces, at_least=0.05):
    ordered = sorted(pieces, key=lambda c: c["start"])
    return [
        (a["text"], b["text"])
        for i, a in enumerate(ordered)
        for b in ordered[i + 1 :]
        if min(a["end"], b["end"]) - max(a["start"], b["start"]) >= at_least
    ]


@pytest.mark.parametrize("name", VIDEOS)
def test_no_spoken_line_is_left_out_of_the_v5_videos(name):
    fx = load(name)
    speech, captions, report = replay(fx)
    assert not [x for x in report["left_out"] if x["kind"] == "dialogue" and x["why"] != "duplicate"]
    said = shown(speech)
    merged = "".join(p for m in report["merged"] for p in m["parts"]).replace(" ", "")
    for d in fx["dialogue"]:
        text = d["text"].replace(" ", "")
        duplicate = any(x["why"] == "duplicate" and x["text"] == d["text"] for x in report["left_out"])
        assert text in said or text in merged or duplicate, d["text"]
    assert overlaps([*speech, *captions]) == []
    assert all(c["end"] <= fx["duration_sec"] + 1e-6 for c in speech)
    assert not [x for x in problems(speech, "ja", fx["duration_sec"]) if "no text" in x or "line over" in x]


def test_a_build_up_with_a_changed_last_line_is_not_a_duplicate():
    """The cat: "Forking..." five times as the same Japanese, then "Forking him!"."""
    fx = load("cat")
    for d in fx["dialogue"]:
        if d["source_text"] == "Forking him!":
            d["text"] = "刺しちゃえ！"
    speech, _, report = replay(fx)
    assert "刺しちゃえ！" in shown(speech)
    assert all(x["text"] == "フォークで…" for x in report["left_out"] if x["why"] == "duplicate")
    # The same translation for a different source line is kept too: only the same source may go.
    last = [{"start": 0.0, "end": 0.8, "text": "フォークで…", "source_text": "Forking..."},
            {"start": 0.9, "end": 1.7, "text": "フォークで…", "source_text": "Forking him!"}]  # fmt: skip
    speech, _, report = schedule([], last, [], "ja", 9.0)
    assert len(speech) == 2 and not report["left_out"]
    same = [{**last[0]}, {**last[1], "source_text": "forking"}]
    speech, _, report = schedule([], same, [], "ja", 9.0)
    assert len(speech) == 1 and report["left_out"][0]["why"] == "duplicate"


def test_lines_of_one_speaker_merge_and_extend_before_anything_is_hidden():
    narration = [{"start": 2.6, "end": 6.0, "text": "ナレーション", "kind": "narration", "line": 1}]
    lines = [{"start": 0.0, "end": 1.6, "text": "うん", "speaker": "人"},
             {"start": 1.7, "end": 2.0, "text": "あ" * 16, "speaker": "人"}]  # fmt: skip
    speech, captions, report = schedule(narration, lines, [], "ja", 9.0)
    assert report["merged"][0]["parts"] == ["うん", "あ" * 16]
    assert not report["narration_hidden"] and not report["left_out"]
    assert speech[0]["start"] == 0.0 and speech[-1]["end"] <= 2.6 + 1e-6


def test_a_shorter_translation_is_used_before_our_caption_gives_way():
    narration = [{"start": 0.0, "end": 1.7, "text": "フック", "kind": "narration", "line": 0},
                 {"start": 2.65, "end": 5.8, "text": "ナレーション", "kind": "narration", "line": 1}]  # fmt: skip
    line = {
        "start": 0.3,
        "end": 2.6,
        "text": "やばい、あの車見て！ あのミアータ、最高じゃん！",
        "short": "あのミアータ最高！",
    }
    speech, captions, report = schedule(narration, [line], [], "ja", 12.0)
    assert [c["text"] for c in speech] == ["あのミアータ最高！"]
    assert report["shortened"][0]["from"] == line["text"] and not report["narration_hidden"]
    assert problems(speech, "ja", 12.0) == []


def test_key_dialogue_takes_even_the_opening_captions_time():
    opening = [{"start": 0.0, "end": 5.0, "text": "フック", "kind": "narration", "line": 0}]
    key = {"start": 1.0, "end": 2.0, "text": "これは大事なせりふだよ", "key": True}
    speech, captions, report = schedule(opening, [key], [], "ja", 5.0)
    assert speech and report["narration_hidden"] and not report["left_out"]
    assert overlaps([*speech, *captions]) == []


def test_only_the_captions_under_the_reading_time_give_way():
    narration = [{"start": 0.0, "end": 1.0, "text": "フック", "kind": "narration", "line": 0}] + [
        {"start": t, "end": t + 1.0, "text": f"字幕{t}", "kind": "narration", "line": 1} for t in (1.0, 2.0, 3.0, 4.0)
    ]
    line = {"start": 0.5, "end": 5.0, "text": "あ" * 16}  # 2 s to read, 4.5 s of speech
    speech, _, report = schedule(narration, [line], [], "ja", 5.0)
    assert speech[-1]["end"] <= 3.0 + 1e-6 and [x["start"] for x in report["narration_hidden"]] == [1.0, 2.0]


def test_a_line_with_no_free_moment_joins_its_neighbour():
    lines = [{"start": 0.0, "end": 1.0, "text": "あ" * 8, "speaker": "a"},
             {"start": 0.2, "end": 0.9, "text": "い" * 8, "speaker": "b"}]  # fmt: skip
    speech, _, report = schedule([], lines, [], "ja", 1.0)
    assert shown(speech) == "あ" * 8 + "い" * 8 and not report["left_out"]
    assert speech[-1]["end"] <= 1.0 + 1e-6
    assert rules_for("ja").min_sec > 0  # sanity
