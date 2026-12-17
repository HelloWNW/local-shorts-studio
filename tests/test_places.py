"""Minimal OCR, script and render excerpts from the five text placement samples. No media."""

import json
import re
from pathlib import Path

import pytest

from lss.classes.model import Edit
from lss.sounds.routes import render_options
from lss.subs import burned
from lss.subs.ass import Layout, build_ass, centre_zone, centred_texts
from lss.subs.cues import Unit
from lss.subs.schedule import schedule

SAMPLES = json.loads((Path(__file__).parent / "fixtures/places.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("code", "matched"),
    [
        ("DgAxqJIBZu2", ["scale"]),
        ("Dg1V7Gfhxbj", ["first time trying", "Popeyes", "pretty good", "what the"]),
        (
            "DZeDsfzuGvO",
            [
                "Yo, I'm driving and a hawk, afucking hawk hits my car",
                "Shits",
                "Shits as it hits my car and it drops this fucking uchipmunk",
            ],
        ),
        ("DY-ODN9v5hh", []),
        ("DgdmM-ryWzd", ["What?"]),
    ],
)
def test_places(code, matched):
    sample = SAMPLES[code]
    speech = sample["dialogue"]
    units = [Unit(c["start"], c["end"], c["source_text"]) for c in speech]
    entries = burned.match_speech(burned.plan(sample, "ja", "en"), units)
    assert [e["source_text"] for e in entries if e.get("reason") == "speech"] == matched
    todo = burned.units(entries)
    assert not any(u.text in matched for u in todo)
    if code == "DgdmM-ryWzd":
        assert any(u.text == "XEAT NOTE" for u in todo)  # scene label
        assert todo[0].start == 8.2
    done = burned.translated(entries, [sample["translations"].get(u.text, "別の言葉") for u in todo], "ja")
    end = sample["duration"]
    voice = [{"kind": "narration", "text": "そこなの？", "start": 0, "end": 2, "line": 0}]
    shown, caps, report = schedule(voice, [*speech, *burned.overlay_texts(done, "ja", end)], [], "ja", end, once=True)
    assert caps == voice and not report["narration_hidden"]
    assert not any(x["kind"] == "dialogue" for x in report["left_out"])
    for layout in (Layout(), Layout(250, 90)):
        ass = build_ass(shown, "ja", end, layout=layout, zones=burned.zones(done, None, layout), captions=caps)
        top, bottom = centre_zone(layout)
        for kind in ("Dialogue", "Narration"):
            ys = [int(x) for x in re.findall(rf",{kind},.*?\\pos\(540,(\d+)\)", ass)]
            assert bool(ys) == (bool(speech) or kind == "Narration")
            assert all(y >= bottom if kind == "Dialogue" else y <= top for y in ys)
        assert not centred_texts(ass, layout)
        if code == "DY-ODN9v5hh":
            assert ",Replacement," in ass and "アウディ" in ass and r"\p1" not in ass and r"\clip" not in ass
            assert rf"\pos(540,{round(layout.y((0.2521 + 0.3708) / 2))})" in ass
        if code == "Dg1V7Gfhxbj":
            assert ",Replacement," not in ass


def test_source_only_at_the_same_time():
    b = {
        "text": "afucking hawk drops this uchipmunk",
        "start": 2,
        "end": 6,
        "kind": "subtitle",
        "box": [0, 0.3, 0.5, 0.4],
    }
    entries = burned.plan({"blocks": [b]}, "ja")
    assert burned.match_speech(entries, [Unit(1, 2, b["text"])]) == entries
    assert burned.match_speech(entries, [Unit(2, 5, "an unrelated joke")]) == entries
    heard = [Unit(1, 3, "a fucking hawk"), Unit(3, 5, "drops this chipmunk")]
    assert burned.match_speech(entries, heard)[0]["reason"] == "speech"


def test_class_inherits_voiceover_and_can_reset_to_full():
    base = Edit(voiceover="once")
    assert Edit().over(base).voiceover == "once"
    assert Edit(voiceover="full").over(base).voiceover == "full"
    assert render_options()["voiceover"] == ["full", "once"]
    assert render_options()["burned_in_mode"] == ["plain", "blur"]


@pytest.mark.parametrize(
    ("text", "box"),
    [("NO", [0.76, 0.2, 0.998, 0.28]), ("@some.creator", [0.3, 0.5, 0.7, 0.55]), ("Acme TV", [0.02, 0.9, 0.3, 0.94])],
)
def test_marks_and_cut_off_scene_text_are_not_covered(text, box):
    block = {"text": text, "start": 0, "end": 3, "kind": "scene", "box": box}
    (entry,) = burned.plan({"blocks": [block]}, "ja")
    assert entry["action"] == "keep" and not burned.overlay_texts([entry], "ja", 3)
