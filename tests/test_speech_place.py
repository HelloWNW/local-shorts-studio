# ruff: noqa: F811
"""Printed text in the picture before translation: rows of one caption become one text, a printed subtitle that says
what the speech says is completed with the speech and drawn in its place (lss.subs.place, docs/ocr.md)."""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from lss.subs.ass import Layout
from lss.subs.burned import active_boxes, match_speech, overlay_texts, plan, reconcile_runs, units
from lss.subs.cues import Unit
from lss.subs.lines import rules_for
from lss.subs.overlay import plan_blur
from lss.subs.place import attach_speech, complete_speech, group_captions, is_filler
from lss.subs.stage import _reconcile_unclaimed, run_subs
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


def test_ocr_rows_form_one_continuous_print_run_with_provenance():
    rows = [
        block("HELLO", [0.2, 0.2, 0.8, 0.25], start=0, end=1, id=10),
        block("HELLO", [0.201, 0.2, 0.799, 0.25], start=1, end=2, id=11),
        block("GOODBYE", [0.2, 0.2, 0.8, 0.25], start=2, end=3, id=12),
        block("HELLO", [0.2, 0.2, 0.8, 0.25], start=4, end=5, id=13),
    ]
    got = reconcile_runs(rows)
    assert [(x["start"], x["end"], x["text"]) for x in got] == [
        (0.0, 2.0, "HELLO"),
        (2.0, 3.0, "GOODBYE"),
        (4.0, 5.0, "HELLO"),
    ]
    assert [x["id"] for x in got[0]["provenance"]] == [10, 11]


def test_reconcile_does_not_merge_a_real_number_change_or_a_moving_repeat():
    rows = [
        block("score 3", [0.2, 0.2, 0.8, 0.25], start=0, end=1, id=20),
        block("score 4", [0.2, 0.2, 0.8, 0.25], start=1, end=2, id=21),
        block("same", [0.2, 0.2, 0.8, 0.25], start=2, end=3, id=22),
        block("same", [0.25, 0.2, 0.85, 0.25], start=3, end=4, id=23),
    ]
    got = reconcile_runs(rows)
    assert [(item["start"], item["end"]) for item in got] == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_plan_keeps_run_provenance_while_the_original_rows_remain_independent_for_blur():
    entries = plan(
        {"blocks": [block("HELLO", POV, start=0, end=1, id=1), block("HELLO", POV, start=1, end=2, id=2)]}, "ja"
    )
    assert [e["id"] for e in entries] == [1, 2]
    merged = _reconcile_unclaimed(entries, {0: []})
    assert len(merged) == 1 and [p["id"] for p in merged[0]["provenance"]] == [1, 2]


def _saved_reel_02() -> Path | None:
    root = os.environ.get("LSS_BLUR_CHECK_DIR") or Path(__file__).parents[1] / "test_data" / "blur-check"
    path = Path(root) / "02" / "ocr.json"
    return path if path.exists() else None


REEL_02_OCR = _saved_reel_02()


@pytest.mark.skipif(REEL_02_OCR is None, reason="saved reel 02 OCR is not available")
def test_saved_reel_02_variants_are_one_continuous_translation_with_all_blur_provenance():
    data = json.loads(REEL_02_OCR.read_text(encoding="utf-8"))
    blocks = [b for b in data["blocks"] if 2 <= int(b.get("id", -1)) <= 7]
    assert [int(b["id"]) for b in blocks] == list(range(2, 8))
    [run] = reconcile_runs(blocks)
    assert (run["start"], run["end"]) == pytest.approx((7.433, 22.8))
    assert [p["id"] for p in run["provenance"]] == list(range(2, 8))
    assert [f["t"] for p in run["provenance"] for f in p["frames"]]
    entries = group_captions(plan({"blocks": blocks}, "ja"))
    merged = _reconcile_unclaimed(entries, {})
    assert len([e for e in merged if e["action"] == "translate"]) == 1
    assert [p["id"] for p in merged[0]["provenance"]] == list(range(2, 8))


@pytest.mark.skipif(REEL_02_OCR is None, reason="saved reel 02 OCR is not available")
def test_reel_02_runs_through_the_normal_stage_without_losing_original_blur_states(tmp_path):
    data = json.loads(REEL_02_OCR.read_text(encoding="utf-8"))
    transcript = {
        "language": "ko",
        "duration_sec": 22.8,
        "words": [{"word": "이거 뭐 경락마사지야 뭐야", "start": 0.0, "end": 6.867}],
        "sentences": [{"id": 0, "words": [0, 1], "language": "ko", "voice": "S1"}],
        "cues": [],
    }
    root = stage_job(tmp_path, transcript, **{"ocr/ocr": data})
    translator = Fake()
    result = run_subs(root, "ja", translator=translator)
    translated = [e for e in result["burned_in"] if e["action"] == "translate" and e["id"] == 2]
    assert len(translated) == 1
    assert [p["id"] for p in translated[0]["provenance"]] == list(range(2, 8))
    run = next(r for r in result["restore"]["print_runs"] if r["run_id"].startswith("print-2-"))
    keys = []
    for i in range(2, 8):
        block_ = next(b for b in data["blocks"] if int(b["id"]) == i)
        keys.append(f"{i}@{round(block_['start'] * 1000)}")
    assert run["member_state_keys"] == keys
    assert (run["start"], run["end"], run["covered_ms"], run["eligible"]) == (7.433, 22.8, 15367, True)
    assert sum(unit.text == "뭐야나예뻐짐?" for unit in translator.units) == 1
    assert result["matched_blocks"][0]["id"] == 0
    assert 0 not in {key.split("@")[0] for key in run["member_state_keys"]}

    media = SimpleNamespace(fps=Fraction(30), width=1080, height=1920, duration=22.8)
    blur = plan_blur(data, {"burned_in": result["burned_in"]}, media, Layout())
    expected = [
        (int(block["id"]), first, stop, list(map(float, box)))
        for block in data["blocks"]
        for a, b, box in active_boxes(block)
        for first, stop in [(round(a * 30), round(min(b, 22.8) * 30))]
        if stop > first
    ]
    actual = [(line["id"], line["first"], line["stop"], line["box"]) for line in blur.lines]
    assert actual == [(i, first, stop, box) for i, first, stop, box in expected]
    assert json.loads((root / "ocr/ocr.json").read_text(encoding="utf-8")) == data


def test_each_caption_gets_one_id_and_its_kind_in_the_request():
    translator = LocalLlmTranslator(lambda *a, **k: None, review=False)
    u = units(group_captions(plan(audi(), "ja")))
    messages, schema = translator.request(u, 0, 1, "ja", rules_for("ja"))
    body = json.loads(messages[1]["content"])
    assert [(x["id"], x["kind"], x["text"]) for x in body["lines"]] == [(0, "caption", "POV Peak Audi Experience")]
    assert "max_chars" not in body["lines"][0] and schema["properties"]["lines"]["maxItems"] == 1
    assert "Never complete a fragment from context" in messages[0]["content"]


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


class RestoreChat:
    """A real stage chat callable: dispatch only on the schema requested by the stage."""

    def __init__(self):
        self.calls = []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        schema = kwargs["json_schema"]
        if "sentences" in schema["properties"]:
            answer = {"sentences": [{"id": 0, "text": "hello", "fixes": []}]}
        else:
            answer = {"rows": [{"id": 1, "text": "world", "inserted_word_indices": []}]}
        return type("Response", (), {"json": lambda self: answer})()


def test_normal_stage_entrypoint_restores_claimed_and_unclaimed_sentences_and_caches_them(tmp_path):
    transcript = {
        "language": "en",
        "duration_sec": 2.0,
        "words": [
            {"word": "hello", "start": 0.0, "end": 0.8},
            {"word": "world", "start": 1.0, "end": 1.8},
        ],
        "sentences": [
            {"id": 0, "words": [0, 1], "language": "en", "voice": "S1"},
            {"id": 1, "words": [1, 2], "language": "en", "voice": "S1"},
        ],
        "cues": [],
    }
    ocr = {"blocks": [block("hello", POV, start=0.0, end=0.8, kind="subtitle", id=50)]}
    chat = RestoreChat()
    first = run_subs(stage_job(tmp_path, transcript, **{"ocr/ocr": ocr}), "en", chat=chat, translator=Fake())
    assert [row["text"] for row in first["restore"]["rows"]] == ["hello", "world"]
    assert {row["modality"] for row in first["restore"]["rows"]} == {"paired", "speech"}
    assert first["restore"]["modality"] == "mixed" and first["restore"]["status"] == "ok"
    assert len(chat.calls) == 2

    again_chat = RestoreChat()
    second = run_subs(tmp_path, "en", chat=again_chat, translator=Fake())
    assert second["restore"]["status"] == "ok" and again_chat.calls == []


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
