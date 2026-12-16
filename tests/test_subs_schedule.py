"""One schedule of every text after TTS (lss.subs.schedule), replayed on the eight videos of the 2026-12-16 review.

tests/fixtures/timing/*.json are the text and times of those videos (script, cues, voice times; no media). Their
QA report found: speech at 18-25 chars/s (Miata), a caption after the end of the video (Miata), translations up for
0.4 s (UNO, Twingo), a translation of a licence plate with no Japanese in it, and up to four text layers at once."""

import json
from pathlib import Path

import pytest

from lss.subs.burned import overlay_texts, plan, translated, units, versions
from lss.subs.lines import rules_for
from lss.subs.schedule import need_sec, problems, schedule, split

FIXTURES = Path(__file__).parent / "fixtures" / "timing"
VIDEOS = sorted(p.stem for p in FIXTURES.glob("*.json"))


def load(name):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def replay(fx, burned=None):
    script, end = fx["script"], fx["duration_sec"]
    narration = [c for c in script["captions"] if c["kind"] == "narration"]
    others = [c for c in script["captions"] if c["kind"] != "narration"]
    speech = script["dialogue"] or fx["cues"]["cues"]
    entries = fx["cues"]["burned_in"] if burned is None else burned
    heard = [*speech, *overlay_texts(entries, "ja", end)]
    return schedule(narration, heard, others, "ja", end)


def overlaps(pieces, at_least=0.05):
    found = []
    ordered = sorted(pieces, key=lambda c: c["start"])
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            if min(a["end"], b["end"]) - max(a["start"], b["start"]) >= at_least:
                found.append((a["text"], b["text"]))
    return found


@pytest.mark.parametrize("name", VIDEOS)
def test_the_review_videos_now_pass_the_readability_rules(name):
    fx = load(name)
    speech, captions, report = replay(fx)
    assert problems([*speech, *captions], "ja", fx["duration_sec"]) == []
    assert overlaps([*speech, *captions]) == []  # one text layer at a time
    assert all(c["end"] <= fx["duration_sec"] + 1e-6 for c in [*speech, *captions])
    reasons = {"no time to read it", "duplicate", "no free moment next to its time", "after the end of the video"}
    assert {x["why"] for x in report["left_out"]} <= reasons
    assert len(VIDEOS) == 8


def test_miata_fast_speech_is_left_out_with_a_note_and_key_dialogue_is_reported():
    fx = load("miata-default")
    speech, captions, report = replay(fx)
    # 23 characters between two voice lines 0.93 s apart: unreadable, left out and listed.
    first = fx["script"]["dialogue"][0]["text"]
    assert not any(c["text"] in first for c in speech)
    assert any(x["kind"] == "dialogue" and x["start"] == 1.72 for x in report["left_out"])
    # The key line 7.76-10.2 is shown (it may stay up to a second after it is said).
    assert any(7.7 <= c["start"] < 10.2 for c in speech)
    # the inner-voice caption that ran 0.13 s past the end of the video is placed inside it or left out
    assert all(c["end"] <= fx["duration_sec"] for c in captions)
    # Marked key, the same line takes the time of the next narration caption (our voice is still heard) ...
    narration = [c for c in fx["script"]["captions"] if c["kind"] == "narration"]
    key = {**fx["script"]["dialogue"][0], "key": True}
    speech, captions, report = schedule(narration, [key], [], "ja", fx["duration_sec"])
    assert speech and speech[0]["start"] == pytest.approx(1.724)
    assert report["narration_hidden"] and report["narration_hidden"][0]["start"] >= 2.6
    assert overlaps([*speech, *captions]) == []
    # ... but never the opening line's: then it is left out with a warning.
    opening = [{"start": 0.0, "end": 5.0, "text": "フック", "kind": "narration", "line": 0}]
    _, _, report = schedule(opening, [{**key, "start": 1.0, "end": 2.0}], [], "ja", 9.0)
    assert report["warnings"][0].startswith("key dialogue not shown at 1.0 s")


def test_twingo_translation_waits_for_the_line_it_names():
    """The list "Christmas List: BMW / Twingo / YOU" grows; the translation that names "you" waits for it."""
    fx = load("twingo-default")
    burned = [dict(e) for e in fx["cues"]["burned_in"]]
    second = "クリスマスリスト：BMW、トゥインゴ、あなた！"
    burned[0]["states"] = [
        {"t": 0.0, "source_text": "Christmas List: BMW", "text": "クリスマスリスト：BMW"},
        {"t": 5.2, "source_text": "Christmas List: BMW Twingo YOL", "text": second},
    ]  # fmt: skip
    texts = overlay_texts(burned, "ja", fx["duration_sec"])
    you = [c for c in texts if "あなた" in c["text"]]
    assert you and min(c["start"] for c in you) >= 5.2
    first = next(c for c in texts if c["source_text"] == "Christmas List: BMW")
    assert first["end"] - first["start"] < 11.3 and first["end"] <= 5.2  # as long as readable, not 11.3 s
    speech, captions, _ = replay(fx, burned)
    assert not any("あなた" in c["text"] and c["start"] < 5.2 for c in speech)
    assert overlaps([*speech, *captions]) == []


def test_false_ocr_reads_and_unusable_translations_get_no_caption():
    blocks = [
        {"text": "RENAT", "start": 15.9, "end": 16.3, "kind": "subtitle", "box": [0.3, 0.4, 0.7, 0.45]},  # 0.4 s
        {"text": "A", "start": 0.0, "end": 5.0, "kind": "subtitle", "box": [0.3, 0.5, 0.4, 0.55]},  # one letter
        {"text": "DeTW99", "start": 11.3, "end": 13.0, "kind": "subtitle", "box": [0.3, 0.6, 0.7, 0.65]},
        {"text": "Twingo", "start": 0.0, "end": 5.0, "kind": "subtitle", "box": [0.3, 0.7, 0.7, 0.75]},
        {"text": "Hello", "start": 6.0, "end": 8.0, "kind": "subtitle", "box": [0.3, 0.8, 0.7, 0.85]},
    ]
    entries = plan({"blocks": blocks}, "ja")
    assert [(e["action"], e.get("reason")) for e in entries[:2]] == [("keep", "false_read")] * 2
    todo = units(entries)
    assert [u.text for u in todo] == ["DeTW99", "Twingo", "Hello"]
    done = translated(entries, ["D.TW99", "トゥインゴ", "Hello"], "ja")  # no Japanese / same as the source
    assert [(e["source_text"], e["action"]) for e in done[2:]] == [
        ("DeTW99", "keep"), ("Twingo", "translate"), ("Hello", "keep")
    ]  # fmt: skip
    assert [c["text"] for c in overlay_texts(done, "ja", 20.0)] == ["トゥインゴ"]


def test_a_list_item_read_apart_is_not_translated_twice():
    blocks = [
        {"text": "Christmas List: BMW Twingo YOU", "start": 0.0, "end": 11.3, "kind": "subtitle",
         "box": [0.2, 0.27, 0.78, 0.6], "states": [{"t": 0.0, "text": "Christmas List: BMW"},
                                                  {"t": 5.2, "text": "Christmas List: BMW Twingo YOU"}]},
        {"text": "Twingo", "start": 7.1, "end": 8.3, "kind": "subtitle", "box": [0.38, 0.44, 0.66, 0.5]},
        {"text": "Twingo", "start": 0.0, "end": 5.1, "kind": "subtitle", "box": [0.38, 0.44, 0.66, 0.5]},
    ]  # fmt: skip
    entries = plan({"blocks": blocks}, "ja")
    assert [e["action"] for e in entries] == ["translate", "keep", "translate"]
    assert [(a, src) for a, _, src, _ in versions(entries[0])] == [
        (0.0, "Christmas List: BMW"), (5.2, "Christmas List: BMW Twingo YOU")
    ]  # fmt: skip
    assert [(u.start, u.text) for u in units(entries)] == [
        (0.0, "Christmas List: BMW"), (5.2, "Christmas List: BMW Twingo YOU"), (0.0, "Twingo")
    ]  # fmt: skip


def test_speech_reading_time_and_labels():
    rules = rules_for("ja")
    assert need_sec("やあ", rules) == rules.min_sec
    assert need_sec("あ" * 24, rules) == pytest.approx(3.0)  # 8 chars/s
    # a text that waits for a free moment after our voice, within a second of its speech
    narration = [{"start": 0.0, "end": 2.0, "text": "ナレーション", "kind": "narration"}]
    speech, _, _ = schedule(narration, [{"start": 1.5, "end": 2.2, "text": "うそでしょ", "speaker": "猫"}], [], "ja", 9)
    assert [(c["start"], c["end"]) for c in speech] == [(2.0, 2.8)]
    pieces = split([{"start": 0.0, "end": 6.0, "text": "あ" * 40, "speaker": "猫"}], rules)
    assert len(pieces) == 2 and "continued" not in pieces[0] and pieces[1]["continued"]
    assert problems([{"start": 0, "end": 0.3, "text": "やあ"}], "ja", 9) == ["dialogue at 0.00 s is up for 0.30 s only"]
