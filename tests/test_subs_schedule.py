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
    # In-place OCR replacements stay inside the source rectangle on their own track.
    ordered = sorted((c for c in pieces if not c.get("boxes")), key=lambda c: c["start"])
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


def test_miata_fast_speech_is_never_dropped():
    fx = load("miata-default")
    speech, captions, report = replay(fx)
    # 23 characters in the 0.93 s between two voice lines: our caption after it gives way instead of the line.
    first = fx["script"]["dialogue"][0]["text"]
    assert any("".join(c["text"].split()) in "".join(first.split()) for c in speech)
    assert not [x for x in report["left_out"] if x["kind"] == "dialogue"]
    assert any(7.7 <= c["start"] < 10.2 for c in speech)
    # the inner-voice caption that ran 0.13 s past the end of the video is placed inside it or left out
    assert all(c["end"] <= fx["duration_sec"] for c in captions)
    # Even the opening line's caption gives way when there is no other room: our voice is still heard.
    opening = [{"start": 0.0, "end": 5.0, "text": "フック", "kind": "narration", "line": 0}]
    key = {**fx["script"]["dialogue"][0], "key": True, "start": 1.0, "end": 2.0}
    speech, captions, report = schedule(opening, [key], [], "ja", 9.0)
    assert speech and overlaps([*speech, *captions]) == []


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
    assert [e["action"] for e in entries[:2]] == ["translate"] * 2  # one rule: OCR's still-frame minimum, nothing else
    todo = units(entries)
    assert [u.text for u in todo] == ["RENAT", "A", "DeTW99", "Twingo", "Hello"]
    done = translated(entries, ["レナト", "エー", "D.TW99", "トゥインゴ", "Hello"], "ja")  # no Japanese / same
    assert [(e["source_text"], e["action"]) for e in done[2:]] == [
        ("DeTW99", "keep"), ("Twingo", "translate"), ("Hello", "keep")
    ]  # fmt: skip
    assert [c["text"] for c in overlay_texts(done, "ja", 20.0)] == [
        "エー",
        "トゥインゴ",
    ]  # RENAT: 0.4 s is under the language caption minimum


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


def test_owned_state_does_not_hide_other_states_or_become_a_caption():
    from lss.subs.burned import live, speech_matches, units

    entry = {
        "id": 4,
        "action": "translate",
        "kind": "subtitle",
        "start": 0,
        "end": 9,
        "source_text": "second",
        "min_sec": 3,
        "clip_end": 9,
        "claimed_states": [0.0],
        "states": [{"t": 0, "source_text": "first"}, {"t": 4, "source_text": "second"}],
    }
    assert live(entry) == [False, True]
    assert [u.text for u in units([entry])] == ["second"]
    assert speech_matches([entry]) == [{"id": 4, "start": 0.0, "end": 4.0, "source_text": "first", "members": [4]}]


def test_locked_printed_piece_is_not_split_or_dropped_for_reading_speed():
    cue = {
        "start": 0.5,
        "end": 0.8,
        "limit": 0.8,
        "text": "これはとても長い翻訳文です" * 5,
        "source": "overlay",
        "boxes": [(0.5, 0.8, [0.2, 0.5, 0.8, 0.6])],
        "locked": True,
    }
    speech, _, report = schedule([], [cue], [], "ja", 2)
    assert len(speech) == 1 and speech[0]["text"] == cue["text"]
    assert (speech[0]["start"], speech[0]["end"]) == (0.5, 0.8)
    assert not report["left_out"] and report["fast"]
