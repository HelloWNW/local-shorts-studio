# ruff: noqa: F811
"""Printed text in the picture before translation: rows of one caption become one text, a printed subtitle that says
what the speech says is completed with the speech and drawn in its place (lss.subs.place, docs/ocr.md)."""

from __future__ import annotations

import json

import pytest

from lss.subs.burned import match_speech, overlay_texts, plan, units
from lss.subs.cues import Unit
from lss.subs.lines import rules_for
from lss.subs.place import attach_speech, complete_speech, group_captions, is_filler
from lss.subs.stage import run_subs
from lss.subs.translate import LocalLlmTranslator
from test_overlay_render import BOX, job, render  # noqa: F401
from test_subs_stage import job as stage_job


def words(text, start=0.0, step=0.3):
    out, t = [], start
    for w in text.split():
        out.append({"word": w, "start": round(t, 3), "end": round(t + step, 3)})
        t += step
    return out


def block(text, box, start=0.0, end=12.367, kind="title", **more):
    frames = [{"t": start, "box": box}, {"t": end - 0.1, "box": box}]
    return {"text": text, "start": start, "end": end, "kind": kind, "box": box, "lines": 1, "frames": frames,
            "script": "Latn", "lang": None, **more}  # fmt: skip


POV = [0.4426, 0.2521, 0.5556, 0.3021]
AUDI = [0.1833, 0.3042, 0.7944, 0.3760]


def audi():
    return {"blocks": [block("POV", POV, id=0), block("Peak Audi Experience", AUDI, id=1)]}


# ---------- one caption, one translation ----------


def test_the_two_rows_of_a_title_are_one_text_to_translate():
    entries = group_captions(plan(audi(), "ja"))
    assert len(entries) == 1
    e = entries[0]
    assert e["source_text"] == "POV Peak Audi Experience" and [r["id"] for r in e["rows"]] == [0, 1]
    assert [(u.text, u.kind) for u in units(entries)] == [("POV Peak Audi Experience", "caption")]
    assert e["box"] == [0.1833, 0.2521, 0.7944, 0.376]  # the union: the translation is centred on it
    swapped = group_captions(plan({"blocks": audi()["blocks"][::-1]}, "ja"))
    assert swapped[0]["source_text"] == "POV Peak Audi Experience"


def test_the_caption_is_translated_once_and_both_rows_are_blurred_apart():
    entry = {**group_captions(plan(audi(), "ja"))[0], "text": "この視点で味わう最高のアウディ"}
    got = overlay_texts([entry], "ja", 12.367)
    assert len(got) == 1 and got[0]["text"] == "この視点で味わう最高のアウディ"
    start, end, union, rows = got[0]["boxes"][0]
    assert (start, end) == (0.0, 12.367) and len(rows) == 2 and rows[0] == POV


def test_texts_that_are_not_one_caption_stay_apart():
    far = {"blocks": [block("POV", POV, id=0), block("Peak Audi Experience", [0.18, 0.62, 0.79, 0.69], id=1)]}
    assert len(group_captions(plan(far, "ja"))) == 2  # too far apart
    later = {"blocks": [block("POV", POV, id=0), block("Peak Audi Experience", AUDI, start=1.0, id=1)]}
    assert len(group_captions(plan(later, "ja"))) == 2  # not at the same time
    column = [0.05, 0.3042, 0.15, 0.376]
    assert len(group_captions(plan({"blocks": [block("POV", POV, id=0), block("Audi", column, id=1)]}, "ja"))) == 2
    mixed = {"blocks": [block("POV", POV, id=0, kind="subtitle"), block("Peak Audi Experience", AUDI, id=1)]}
    assert len(group_captions(plan(mixed, "ja"))) == 2  # a title and a subtitle
    middle = {"blocks": [*audi()["blocks"], block("watch", [0.45, 0.2865, 0.55, 0.3], kind="scene", id=2)]}
    assert len(group_captions(plan(middle, "ja"))) == 3  # another text sits between the rows


def test_each_caption_gets_one_id_and_its_kind_in_the_request():
    translator = LocalLlmTranslator(lambda *a, **k: None, review=False)
    u = units(group_captions(plan(audi(), "ja")))
    messages, schema = translator.request(u, 0, 1, "ja", rules_for("ja"))
    body = json.loads(messages[1]["content"])
    assert [(x["id"], x["kind"], x["text"]) for x in body["lines"]] == [(0, "caption", "POV Peak Audi Experience")]
    assert body["lines"][0]["max_chars"] <= 32 and schema["properties"]["lines"]["maxItems"] == 1
    assert "never borrow a subject from another id" in messages[0]["content"]


# ---------- the speech completes the printed subtitle ----------


def test_the_subtitle_gets_the_words_it_left_out_and_not_the_fillers():
    got = complete_speech("I do like this car", words("Um, I really do like this car, oh"), "en")
    assert got["text"] == "I really do like this car" and got["added"] == ["really"]
    assert got["ignored"] == ["Um,", "oh"]


def test_a_conflict_is_never_guessed():
    assert complete_speech("I have 3 cats", words("I have 5 cats"), "en") is None
    assert complete_speech("Peak Audi", words("something else entirely"), "en") is None


def test_fillers_are_whole_words_of_the_language_of_the_turn():
    assert (
        is_filler("ummm", "en") and is_filler("Oh,", "en") and is_filler("んーー", "ja") and is_filler("えっと", "ja")
    )
    assert not is_filler("Ohio", "en") and not is_filler("like", "en") and not is_filler("um", None)
    assert not is_filler("no", "en") and not is_filler("what", "en")


def test_japanese_speech_completes_per_character():
    spoken = [{"word": "んー", "start": 0, "end": 0.3}, {"word": "体重計に乗ってね", "start": 0.3, "end": 1.2}]
    got = complete_speech("体重計に乗って", spoken, "ja")
    assert got["text"] == "体重計に乗ってね" and got["ignored"] == ["んー"]


STREET = [  # two people, two turns: the second subtitle misses "don't run"
    {"word": " Step", "start": 2.3, "end": 2.6}, {"word": " on", "start": 2.6, "end": 2.8},
    {"word": " the", "start": 2.8, "end": 3.0}, {"word": " scale.", "start": 3.0, "end": 3.8},
    {"word": " Step", "start": 4.0, "end": 4.3}, {"word": " on", "start": 4.3, "end": 4.5},
    {"word": " the", "start": 4.5, "end": 4.7}, {"word": " scale,", "start": 4.7, "end": 4.95},
    {"word": " don't", "start": 5.0, "end": 5.2}, {"word": " run.", "start": 5.2, "end": 5.34},
]  # fmt: skip

TWO = {"blocks": [
    block("Step on the scale", [0.2, 0.7, 0.8, 0.75], 2.28, 3.90, "subtitle", id=3),
    block("Step on the scale", [0.2, 0.7, 0.8, 0.75], 3.98, 5.34, "subtitle", id=4),
]}  # fmt: skip


def street_units():
    return [
        Unit(2.3, 3.8, "Step on the scale.", "en", STREET[:4], "S3"),
        Unit(4.0, 5.34, "Step on the scale, don't run.", "en", STREET[4:], "S1"),
    ]


def test_each_turn_gets_its_own_message_and_only_the_second_gains_words():
    heard = street_units()
    entries, left = attach_speech(match_speech(plan(TWO, "ja", "en"), heard), heard)
    assert [e["action"] for e in entries] == ["translate", "translate"]
    assert [e["speech"]["text"] for e in entries] == ["Step on the scale.", "Step on the scale, don't run."]
    assert entries[1]["speech"]["added"] == ["don't", "run."] and entries[0]["speech"]["added"] == []
    assert [e["speech"]["voice"] for e in entries] == ["S3", "S1"]
    assert left == []  # every word is used once: nothing is said again at the bottom
    assert [(u.kind, u.voice) for u in units(entries)] == [("matched_speech", "S3"), ("matched_speech", "S1")]


def test_speech_the_subtitle_does_not_say_stays_for_the_bottom():
    heard = street_units()
    one = {"blocks": TWO["blocks"][:1]}
    entries, left = attach_speech(match_speech(plan(one, "ja", "en"), heard), heard)
    assert entries[0]["action"] == "translate"
    assert [u.text for u in left] == ["Step on the scale, don't run."]


def test_a_title_must_be_said_almost_word_for_word():
    printed = {"blocks": [block("the scale", [0.2, 0.2, 0.8, 0.25], 2.28, 5.34, "title", id=3)]}
    heard = street_units()
    entries, left = attach_speech(match_speech(plan(printed, "ja", "en"), heard), heard)
    assert entries[0]["action"] != "translate" and len(left) == 2  # one noun in common is not the speech


def test_a_creators_mark_is_never_taken_for_speech():
    printed = {"blocks": [block("@someone", [0.02, 0.02, 0.2, 0.05], 0, 3, "scene", id=0)]}
    entries = match_speech(plan(printed, "ja", "en"), [Unit(0, 3, "someone", "en")])
    assert entries[0]["reason"] == "cut_off_or_mark"


# ---------- the stage ----------


NAMES = ["あいうえお", "かきくけこ", "さしすせそ"]


class Fake:
    name = "fake"

    def __init__(self):
        self.units = []

    def translate(self, units_, target, rules):
        self.units = list(units_)
        return [NAMES[k] for k, _ in enumerate(units_)]


def transcript():
    return {
        "language": "en", "duration_sec": 12.4, "words": STREET,
        "sentences": [{"words": [0, 4], "language": "en", "voice": "S3"},
                      {"words": [4, 10], "language": "en", "voice": "S1"}],
        "cues": [{"start": 2.3, "end": 5.34, "text": "x", "words": [0, 10]}],
    }  # fmt: skip


def test_the_audi_title_is_translated_as_one_text(tmp_path):
    fake = Fake()
    speechless = {"language": None, "speechless": True, "cues": [], "duration_sec": 12.4}
    res = run_subs(stage_job(tmp_path, speechless, **{"ocr/ocr": audi()}), "ja", translator=fake)
    assert [(u.text, u.kind) for u in fake.units] == [("POV Peak Audi Experience", "caption")]
    shown = [e for e in res["burned_in"] if e["action"] == "translate"]
    assert len(shown) == 1 and shown[0]["text"] == NAMES[0] and len(shown[0]["rows"]) == 2


def test_the_stage_makes_one_message_per_matched_subtitle_with_its_words(tmp_path):
    fake = Fake()
    res = run_subs(stage_job(tmp_path, transcript(), **{"ocr/ocr": TWO}), "ja", translator=fake)
    assert [u.kind for u in fake.units] == ["matched_speech", "matched_speech"]
    assert [u.text for u in fake.units] == ["Step on the scale.", "Step on the scale, don't run."]
    assert [p["text"] for p in res["placements"]] == NAMES[:2]
    assert [p["voice"] for p in res["placements"]] == ["S3", "S1"]
    assert [c["placement"] for c in res["cues"]] == [p["id"] for p in res["placements"]]
    assert all(c["voice"] for c in res["cues"])
    # The speech says the words; with no text model the heard sentence is used (the stage restores with one).
    assert (
        res["restore"]["rows"][1]["text"] == "Step on the scale, don't run." and res["restore"]["status"] == "fallback"
    )
    assert [p["case"] for p in res["placements"]] == ["b", "a"]


def test_same_language_speech_is_used_as_completed_with_no_translator(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_LLM_TEXT_URL", raising=False)
    one = {"blocks": TWO["blocks"][1:]}
    res = run_subs(stage_job(tmp_path, transcript(), **{"ocr/ocr": one}), "en")
    # Speech already in the output language is only blurred (owner decision 12): nothing is translated or drawn.
    assert res["backend"] == "none" and res["placements"] == [] and res["cues"] == []
    assert [r["text"] for r in res["restore"]["rows"]] == ["Step on the scale.", "Step on the scale, don't run."]


# ---------- the render ----------


def write_ocr(job_dir, blocks):
    """The stored lines of the clip: blur mode softens every one of them."""
    (job_dir / "ocr").mkdir(exist_ok=True)
    full = [{**b, "frames": [{"t": b["start"], "box": b["box"]}]} for b in blocks]
    (job_dir / "ocr/ocr.json").write_text(json.dumps({"blocks": full}))


def matched_cues(job_dir, *, at=BOX, text="体重計に乗って、走らないで"):
    cues = json.loads((job_dir / "subs/cues.json").read_text())
    cues["burned_in"] = []
    cue = {"start": 0.2, "end": 1.8, "text": text, "source_text": "Step on the scale", "voice": "S1",
           "placement": "p4@200"}  # fmt: skip
    cues["cues"] = [cue]
    cues["placements"] = [{
        "id": "p4@200", "kind": "matched_speech", "line": 4, "members": [4], "start": 0.2, "end": 1.8,
        "source_interval": [0.0, 2.0], "source_text": "Step on the scale", "printed": "Step on the scale",
        "heard": "Step on the scale", "added": [], "ignored": [], "coverage": 1.0, "similarity": 1.0,
        "voice": "S1", "text": text, "boxes": [[0.0, 2.0, at, [at]]], "beside": [],
    }]  # fmt: skip
    (job_dir / "subs/cues.json").write_text(json.dumps(cues))
    write_ocr(job_dir, [{"id": 4, "start": 0.0, "end": 2.0, "box": at}])
    script = {"lang": "ja", "people": [{"id": "A", "colour": "#38C6F4", "lines": [1]}],
              "unplaced": {"dialogue": [{**cue, "person": "A", "dialogue_id": 1, "key": True}],
                           "captions": []}}  # fmt: skip
    (job_dir / "narration/script.json").write_text(json.dumps(script))


def test_the_speech_is_drawn_on_its_subtitle_in_the_colour_of_its_person_and_not_at_the_bottom(job):
    matched_cues(job)
    got = render(job)  # no mode: the default is blur
    assert (got["overlay"]["mode"], got["overlay"]["mode_source"]) == ("blur", "default")
    [draw] = got["overlay"]["draws"]
    assert draw["placement"] == "p4@200" and draw["person"] == "A" and draw["fill"] == "#38C6F4"
    assert (
        draw["anchor"][1] == round((BOX[1] + BOX[3]) / 2 * 1920)
        and got["overlay"]["blur_plan"]["lines"][0]["first"] == 0
    )
    assert [(p["status"], p["person"]) for p in got["placements"]] == [("in_place", "A")]
    assert job.rec.graphs[-1].count("boxblur") == 1
    assert len(got["shown"]) == 1 and got["shown"][0]["placement"] == "p4@200"  # not once more at the bottom


def test_explicit_plain_draws_the_same_text_without_blur(job):
    matched_cues(job)
    plain, blur = render(job, "plain"), render(job, "blur")
    keys = ("text", "anchor", "font_px", "first_frame", "stop_frame", "person", "fill")
    assert [{k: d[k] for k in keys} for d in plain["overlay"]["draws"]] == [
        {k: d[k] for k in keys} for d in blur["overlay"]["draws"]
    ]
    assert plain["overlay"]["draws"][0]["blur"] is None and "boxblur" not in job.rec.graphs[0]


def test_speech_that_cannot_be_drawn_on_its_subtitle_goes_back_to_the_bottom(job):
    matched_cues(job, at=[0.2, 0.0, 0.8, 0.01])  # cut off by the top of the picture
    got = render(job)
    assert [(p["status"], p["reason"]) for p in got["placements"]] == [("bottom", "no_fit")]
    assert got["overlay"]["draws"] == [] and job.rec.graphs[-1].count("boxblur") == 1  # the line is stored: blurred
    assert len(got["shown"]) == 1 and "placement" not in got["shown"][0]
    assert any("speech at the bottom" in w for w in got["warnings"])


def test_captions_off_shows_neither_the_speech_on_the_subtitle_nor_blur(job):
    from lss.render import run_render

    matched_cues(job)
    (job / "job.json").write_text(json.dumps({"request": {"captions": {"enabled": False}}}))
    got = run_render(job)
    assert got["overlay"]["draws"] == [] and got["placements"][0]["status"] == "bottom"


@pytest.mark.parametrize("mode", ["plain", "blur"])
def test_a_caption_of_two_rows_gets_one_text_and_a_blur_per_row(job, mode):
    group = group_captions(plan(audi(), "ja"))[0]
    cues = json.loads((job / "subs/cues.json").read_text())
    cues["burned_in"] = [{**group, "text": "この視点で味わう最高のアウディ"}]
    (job / "subs/cues.json").write_text(json.dumps(cues))
    write_ocr(
        job, [{"id": r["id"], "start": group["start"], "end": group["end"], "box": r["box"]} for r in group["rows"]]
    )
    got = render(job, mode)["overlay"]
    [draw] = got["draws"]
    assert draw["text"].replace("\n", "") == "この視点で味わう最高のアウディ" and len(draw["source_rows"]) == 2
    assert job.rec.graphs[-1].count("boxblur") == (2 if mode == "blur" else 0)
    assert abs((draw["projected"][1] + draw["projected"][3]) / 2 - draw["anchor"][1]) <= 1  # centred on the union


def test_the_ass_event_of_speech_on_its_subtitle_has_its_persons_fill_and_a_readable_stroke():
    from lss.subs.ass import _replacements

    class Draw:
        anchor, px, stroke, cs, rows, id = (540, 1238), 64, 5, (20, 180), ("やあ",), "ocr4"

    light, dark, plain = Draw(), Draw(), Draw()
    light.fill, dark.fill, plain.fill = "#38C6F4", "#202080", None
    assert r"\1c&HF4C638&\3c&H000000&" in _replacements([light])[0][3]  # sky blue (BGR) on a black stroke
    assert r"\1c&H802020&\3c&HFFFFFF&" in _replacements([dark])[0][3]  # a dark fill gets a white stroke
    assert r"\1c&HFFFFFF&\3c&H000000&" in _replacements([plain])[0][3]  # a translation of a sign stays white
