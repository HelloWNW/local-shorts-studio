"""Who is speaking and in which colour (lss.brain.speakers): the five review samples as row sets, a scripted model.

The sample lines and voices are those of the videos; the scene descriptions are stand-ins."""

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.brain.job import load_transcript
from lss.brain.llm import BrainError
from lss.brain.script import write_script
from lss.brain.speakers import check_partition, check_speakers, speaker_evidence
from lss.classes.model import SubtitleLook
from lss.qa.content import check_voices
from lss.render.stage import speaker_fills
from lss.subs.ass import Layout, build_ass, centred_texts, dialogue_colours
from lss.subs.lines import rules_for
from lss.subs.schedule import schedule, split
from test_brain_script import NOFACT, NOSHORT, PLAN, SCENE, _written, localized

SKY = r"\1c&HFFCE69&"  # #69CEFF


def row(start, end, voice, text="x"):
    return {"start": start, "end": end, "source_text": text} | ({"voice": voice} if voice else {})


REEL = [
    row(0.0, 1.04, "S1", "Does height matter in a man?"),
    row(1.16, 2.28, "S2", "Height, 100%."),
    row(2.28, 3.9, "S3", "Step on the scale."),
    row(3.98, 5.34, "S1", "Step on the scale, don't run."),
    row(5.58, 6.38, "S1", "Why are you running?"),
    row(8.0, 8.88, "S1", "Double standard."),
]


def notebook():
    """Sample 21: one performer, four voice ids, three lines without one."""
    groups = {"S2": [8, 21], "S3": [10, 14, 27], "S4": [18, 24, 26, 28, 29], None: [3, 15, 25]}
    voice = {n: v for v, numbers in groups.items() for n in numbers}
    return [row(n, n + 0.8, voice.get(n, "S1")) for n in range(1, 30)]


def person(voices, lines, confidence=0.95, reason="Independent answer"):
    return {"voices": voices, "lines": lines, "confidence": confidence, "reason": reason}


def answer(*people, basis=None):
    basis = basis or ("distinct_people" if len(people) > 1 else "one_performer")
    return {"basis": basis, "count": len(people), "people": list(people)}


def alone(confidence=0.95, lines=(), basis="one_performer", reason=None, voices=("S1", "S2", "S3", "S4")):
    reason = reason or ("Roles only" if basis == "uncertain" else "Same performer")
    return answer(person(list(voices), list(lines), confidence, reason), basis=basis)


# What prompt v2 expects for sample 19.
TWO = answer(
    person(["S1", "S3"], [1, 3, 4, 5, 6], 0.95, "Repeated command"),
    person(["S2"], [2], 0.9, "Independent answer"),
)


def asked(rows, replies, scene=None):
    calls = []
    with fake_slots(replies) as (slots, fake):
        people, status = check_speakers(slots, rows, [], scene or {}, calls)
        prompts = fake.prompts()
    return people, status, calls, prompts


# ---------- the answer ----------


def with_first(**change):
    return answer({**TWO["people"][0], **change}, TWO["people"][1])


@pytest.mark.parametrize(
    "bad",
    [
        with_first(lines=[1, 3, 4, 5]),  # line 6 missing
        with_first(lines=[1, 2, 3, 4, 5, 6]),  # line 2 twice
        with_first(lines=[]),  # only a single group may leave them out
        with_first(voices=["S1"]),  # S3 nowhere
        with_first(voices=["S1", "S2", "S3"]),  # S2 twice
        with_first(voices=["S1", "S3", "S9"]),  # invented
        with_first(confidence=1.2),
        with_first(confidence=True),
        with_first(confidence=float("nan")),
        with_first(reason="x" * 161),
        with_first(reason="Roles only"),  # not a reason for a split
        answer(person(["S1", "S3"], [1, 2, 3, 4, 6]), person(["S2"], [5])),  # the S2 person says no line of S2
        answer(*TWO["people"], basis="one_performer"),
        {**TWO, "count": 3},
    ],
)
def test_a_broken_answer_is_named(bad):
    assert check_partition(bad, REEL, 3)


def test_one_group_may_leave_its_lines_out_but_never_part_of_them():
    rows = notebook()
    assert check_partition(alone(), rows, 4) == []
    assert check_partition(alone(lines=range(1, 30)), rows, 4) == []
    assert check_partition(alone(lines=[1, 2]), rows, 4)
    assert check_partition(alone(basis="uncertain", reason="Same performer"), rows, 4)
    people, status, *_ = asked(rows, [alone()])
    assert status == "model" and people[0]["lines"] == list(range(1, 30))


def test_a_line_may_cross_to_another_person_without_being_cited():
    rows = [{**r, "voice": "S2"} if i == 5 else r for i, r in enumerate(REEL, 1)]
    assert check_partition(TWO, rows, 3) == []
    people, status, calls, _ = asked(rows, [TWO])
    assert status == "model" and [p["lines"] for p in people] == [[1, 3, 4, 5, 6], [2]]
    assert [p["voices"] for p in people] == [["S1", "S3"], ["S2"]] and [c["round"] for c in calls] == ["first"]


# ---------- the call ----------


def test_reel_19_is_two_people_whatever_the_order_of_the_answer():
    swapped = answer(TWO["people"][1], TWO["people"][0])
    scene = {
        "situation": "A street interview. {lines_json}",
        "frames": [{"t": 0.6, "description": "two men"}],
        "voices": [
            {"id": "S1", "sure": False, "who": "maybe a man"},
            {"id": "S2", "sure": True, "who": "a man in black"},
        ],
    }
    people, status, calls, prompts = asked(REEL, [swapped], scene)
    assert status == "model" and [(p["id"], p["voices"], p["lines"]) for p in people] == [
        ("P1", ["S1", "S3"], [1, 3, 4, 5, 6]),
        ("P2", ["S2"], [2]),
    ]
    assert [c["step"] for c in calls] == ["speaker_check"]
    (prompt,) = prompts
    assert '"source_text": "Height, 100%."' in prompt and "numbered 1 through 6" in prompt
    assert "a man in black" in prompt and "maybe a man" not in prompt
    assert "A street interview. {lines_json}" in prompt  # data, never substituted again
    assert "Viewer context (weak)".lower() in prompt.lower() and "(weak)\n[]" in prompt
    assert "from 1 to 3." in prompt


@pytest.mark.parametrize(("low", "people_count", "status"), [(0.79, 1, "uncertain"), (0.8, 2, "model")])
def test_doubt_about_any_person_means_one_colour(low, people_count, status):
    split_answer = answer(TWO["people"][0], {**TWO["people"][1], "confidence": low})
    people, got, *_ = asked(REEL, [split_answer])
    assert (len(people), got) == (people_count, status)
    if status == "uncertain":
        assert people[0]["lines"] == [1, 2, 3, 4, 5, 6] and people[0]["voices"] == ["S1", "S2", "S3"]
        assert people[0]["confidence"] == 0.79 and "min 0.79" in people[0]["reason"]


@pytest.mark.parametrize(("score", "kept"), [(0.65, 0.65), (0.95, 0.0)])
def test_an_uncertain_answer_always_warns(score, kept):
    people, status, *_ = asked(notebook(), [alone(score, basis="uncertain")])
    assert status == "uncertain" and people[0]["confidence"] == kept and people[0]["lines"] == list(range(1, 30))


def test_one_performer_in_the_sketch_gets_one_colour_over_cuts_and_missing_ids():
    people, status, *_ = asked(notebook(), [alone(0.91)])
    assert status == "model" and len(people) == 1 and people[0]["lines"] == list(range(1, 30))


def test_one_repair_may_save_an_answer():
    people, status, calls, _ = asked(REEL, ["{oops", TWO])
    assert status == "model" and len(people) == 2 and [c["round"] for c in calls] == ["first", "repair"]


def test_two_bad_answers_give_one_colour_and_keep_going():
    people, status, calls, _ = asked(REEL, ["{oops", answer(person(["S1"], [1]))])
    assert status == "fallback" and calls == []
    assert people[0]["confidence"] == 0.0 and people[0]["lines"] == [1, 2, 3, 4, 5, 6]


def test_no_slot_gives_one_colour(monkeypatch):
    def down(*a, **k):
        raise BrainError("speaker_check: no slot")

    monkeypatch.setattr("lss.brain.speakers.ask", down)
    people, status, *_ = asked(REEL, [])
    assert status == "fallback" and len(people) == 1


@pytest.mark.parametrize(
    ("rows", "status", "count"),
    [
        ([row(0, 1, "S1"), row(1, 2, None), row(2, 3, "S1")], "rule", 1),  # samples 15 and 03
        ([row(0, 1, None)], "undetected", 1),
        ([], "none", 0),  # sample 06
    ],
)
def test_one_voice_needs_no_model(rows, status, count):
    people, got, calls, prompts = asked(rows, [])
    assert (got, len(people), calls, prompts) == (status, count, [], [])
    if status == "rule":
        assert people[0]["voices"] == ["S1"] and people[0]["lines"] == [1, 2, 3] and people[0]["confidence"] == 1.0


def test_voice_seconds_are_heard_word_time_inside_the_clip(tmp_path):
    words = [{"start": 9.0, "end": 11.0, "word": " a", "voice": "S1"}, {"start": 12.0, "end": 13.0, "word": " b"}]
    t = load_transcript(make_job(tmp_path, transcript([sentence(9, 13, "a b")], words=words)))
    rows = [row(0.0, 1.0, "S1"), row(2.0, 2.5, "S2")]  # the clip starts at 10 s of the source
    assert speaker_evidence(rows, t, 10.0, 20.0) == [{"id": "S1", "seconds": 1.0}, {"id": "S2", "seconds": 0.5}]


# ---------- the script ----------

LOC = ["身長って大事？", "身長、絶対！", "体重計に乗って", "逃げないで乗ってよ", "なんで逃げるの？", "ダブスタだね"]
KEYS = {"lines": [{"id": i, "key": True} for i in range(1, 7)]}


def reel_job(tmp_path, **files):
    said = [sentence(r["start"], r["end"], r["source_text"]) | {"voice": r["voice"]} for r in REEL]
    return make_job(tmp_path, transcript(said, duration=9.0), scene__scene=SCENE, **files)


def test_the_script_records_people_and_colours(tmp_path):
    job = reel_job(tmp_path)
    plan = {**PLAN, "content_type": "talking", "characters": ["男性"]}
    replies = [plan, *localized(*LOC), KEYS, TWO, _written([], captions=[]), NOFACT, NOSHORT]
    with fake_slots(replies) as (slots, _):
        r = write_script(job, slots, "ja", voiceover="none")
    assert [(p["id"], p["colour"]) for p in r["people"]] == [("P1", "#FFFFFF"), ("P2", "#69CEFF")]
    said = r["unplaced"]["dialogue"]
    assert [d["person"] for d in said] == ["P1", "P2", "P1", "P1", "P1", "P1"]
    assert said[2]["voice"] == "S3" and all(d["speaker"] is None for d in said)
    assert [d["dialogue_id"] for d in said] == [1, 2, 3, 4, 5, 6]
    assert [v["id"] for v in r["voices"]] == ["S1", "S2", "S3"] and r["characters"] == ["男性"]
    assert r["speaker_check"] == "model" and "speaker_check" in [c["step"] for c in r["timings"]["llm"]]


def test_with_captions_off_nobody_is_asked_and_no_speech_is_kept(tmp_path):
    job = reel_job(tmp_path, job={"request": {"captions": {"enabled": False}}})
    plan = {**PLAN, "content_type": "talking"}
    with fake_slots([plan, *localized(*LOC), KEYS, _written([], captions=[]), NOFACT, NOSHORT]) as (slots, _):
        r = write_script(job, slots, "ja", voiceover="none")
    assert r["people"] == [] and r["voices"] == [] and r["dialogue"] == [] and r["unplaced"]["dialogue"] == []


# ---------- colours ----------


def test_the_first_speaker_keeps_the_subtitle_colour_and_near_colours_are_skipped():
    assert dialogue_colours(3) == ["#FFFFFF", "#69CEFF", "#FFAF86"]
    assert dialogue_colours(2, "emphasis") == ["#FFF000", "#69CEFF"]
    assert dialogue_colours(1) == ["#FFFFFF"] and dialogue_colours(0) == []
    look = SubtitleLook(primary="#69CEFF", accent="#FFAF86")
    assert dialogue_colours(3, look=look) == ["#69CEFF", "#70E4A0", "#C6A0FF"]
    assert len(set(dialogue_colours(6, look=look))) == 6


# ---------- drawing ----------

FILLS = {"P1": "#FFFFFF", "P2": "#69CEFF"}
CUES = [
    {"start": 0, "end": 1, "text": "一人目", "person": "P1"},
    {"start": 2, "end": 3, "text": "{二}", "person": "P2"},
]


def dialogue_rows(ass):
    return [r for r in ass.splitlines() if ",Dialogue,," in r]


@pytest.mark.parametrize(("lang", "style"), [("ja", "standard"), ("en", "emphasis")])
@pytest.mark.parametrize("layout", [Layout(), Layout(top=250, bottom=90)])
def test_the_second_person_has_a_colour_and_the_first_looks_as_before(lang, style, layout):
    fills = FILLS | {"P1": dialogue_colours(1, style)[0]}
    ass = build_ass(CUES, lang, 4, style=style, layout=layout, people=fills)
    first, second = dialogue_rows(ass)
    assert "\\1c" not in first and SKY in second and "｛二｝" in second and not centred_texts(ass, layout)
    plain = build_ass(CUES, lang, 4, style=style, layout=layout)
    assert dialogue_rows(plain)[0] == first and SKY not in plain  # no map: one colour


@pytest.mark.parametrize("text_fx", ["pop", "bounce", "slide", "karaoke"])
def test_an_animated_line_keeps_its_speaker_colour(text_fx):
    second = dialogue_rows(build_ass(CUES, "ja", 4, people=FILLS, text_fx=text_fx))[1]
    assert (r"\1c&HFFCE69&\2c&HFFCE69&" if text_fx == "karaoke" else SKY) in second
    assert "&H4040FF&" not in second  # never the accent of commentary


def test_an_unreadable_box_is_backed_in_black():
    look = SubtitleLook(outline="#FFFFFF", primary="#000000")
    second = dialogue_rows(build_ass(CUES, "ja", 4, people=FILLS | {"P1": "#000000"}, look=look))[1]
    assert r"\3c&H000000&\3a&H00&\4c&H000000&" in second


def test_the_first_speaker_too_gets_a_readable_backing():
    look = SubtitleLook(outline="#FFFFFF", primary="#FFFFFF")
    cue = [{"start": 0, "end": 1, "text": "一人", "person": "P1"}]
    (with_map,) = dialogue_rows(build_ass(cue, "ja", 2, people={"P1": "#FFFFFF"}, look=look))
    (without,) = dialogue_rows(build_ass(cue, "ja", 2, look=look))
    assert r"\3c&H000000&\3a&H00&" in with_map and "\\1c" not in with_map
    assert with_map.split("\\pos(")[1].split(")")[0] == without.split("\\pos(")[1].split(")")[0]


@pytest.mark.parametrize("text_fx", ["none", "karaoke"])
def test_a_cue_of_two_people_changes_colour_inside(text_fx):
    cue = {
        "start": 0,
        "end": 2,
        "text": "はい いいえ",
        "runs": [{"person": "P1", "text": "はい"}, {"person": "P2", "text": "いいえ"}],
    }
    (line,) = dialogue_rows(build_ass([cue], "ja", 3, people=FILLS, text_fx=text_fx))
    assert line.index(r"\1c&HFFFFFF&") < line.index("は") < line.index(SKY) < line.index("いい")
    assert "\\2a" not in line  # words to come are not faded where two colours share the line


def test_a_broken_colour_record_means_one_colour():
    good = {"people": [{"id": "P1", "colour": "#FFFFFF"}]}
    assert speaker_fills(good, [{"person": "P1"}], []) == {"P1": "#FFFFFF"}
    assert speaker_fills({}, [], []) is None and speaker_fills({"people": []}, [], []) is None
    for people, said in (
        ([{"id": "P1", "colour": "red"}], []),
        ([{"id": "P1"}], []),
        ([{"id": "P1", "colour": "#FFFFFF"}, {"id": "P1", "colour": "#000000"}], []),
        ([{"id": "P1", "colour": "#FFFFFF"}], [{"person": "P2"}]),
        ([{"id": "P1", "colour": "#FFFFFF"}], [{"person": "P1"}, {"text": "nobody's"}]),
        ([{"id": "P1", "colour": "#FFFFFF"}], [{"person": ""}]),
        ([{"id": "", "colour": "#FFFFFF"}], [{"person": ""}]),
    ):
        warnings = []
        assert speaker_fills({"people": people}, said, warnings) is None and warnings


# ---------- timing ----------


def spoken(start, end, text, who, voice="S1"):
    return {"start": start, "end": end, "text": text, "source_text": text, "person": who, "voice": voice}


def test_only_lines_of_one_person_merge_or_count_as_repeats():
    same = [spoken(0.0, 0.3, "ねえ", "P1", "S1"), spoken(0.35, 0.7, "ちょっと待って", "P1", "S3")]
    pieces, _, _ = schedule([], same, [], "ja", 3.0)
    assert {p["person"] for p in pieces} == {"P1"}
    replies = [spoken(0.0, 1.0, "はい", "P1"), spoken(1.2, 2.2, "はい", "P2")]
    pieces, _, report = schedule([], replies, [], "ja", 5.0)
    assert [(p["text"], p["person"]) for p in pieces] == [("はい", "P1"), ("はい", "P2")] and not report["left_out"]
    again = [spoken(0.0, 1.0, "はい", "P1"), spoken(1.2, 2.2, "はい", "P1")]
    _, _, report = schedule([], again, [], "ja", 5.0)
    assert [x["why"] for x in report["left_out"]] == ["duplicate"]


@pytest.mark.parametrize(
    "lines",
    [
        # no free moment for the first: it goes with the next
        [spoken(0.0, 0.3, "あいうえお", "P1"), spoken(0.3, 1.0, "かきくけこ", "P2")],
        # ... and the last one with the line before
        [spoken(0.0, 0.9, "あいうえお", "P1"), spoken(0.9, 1.0, "かきくけこ", "P2")],
    ],
)
def test_a_forced_join_keeps_each_persons_words_and_colour(lines):
    pieces, _, _ = schedule([], [{**x, "short": x["text"][:3]} for x in lines], [], "ja", 1.0)
    runs = [r for p in pieces for r in p.get("runs") or [{"person": p.get("person"), "text": p["text"]}]]
    said = "".join(r["text"] for r in runs if r["person"] == "P1")
    other = "".join(r["text"] for r in runs if r["person"] == "P2")
    assert said.startswith("あいう") and other.startswith("かきく")


def test_splitting_a_shared_cue_shares_the_runs_out_by_characters():
    text = "あ" * 20 + " " + "い" * 20
    runs = [{"person": "P1", "text": "あ" * 20}, {"person": "P2", "text": "い" * 20}]
    pieces = split([{"start": 0.0, "end": 8.0, "text": text, "runs": runs}], rules_for("ja"))
    assert len(pieces) > 1 and pieces[0]["person"] == "P1" and pieces[-1]["person"] == "P2"
    for p in pieces:
        shown = [r["text"] for r in p.get("runs") or [{"text": p["text"]}]]
        assert "".join("".join(shown).split()) == "".join(p["text"].split())


def test_older_scripts_keep_equal_replies_of_different_voices():
    lines = [
        {"start": t, "end": t + 1, "text": "はい", "source_text": "yes", "voice": v}
        for t, v in ((0, "S1"), (1.2, "S2"))
    ]
    pieces, _, report = schedule([], lines, [], "ja", 5.0)
    assert len(pieces) == 2 and not report["left_out"]


# ---------- quality check ----------


def test_qa_warns_about_doubt_only():
    people = [{"id": "P1", "reason": "Uncertain."}]
    for status in ("model", "rule", "none"):
        assert check_voices({"people": people, "speaker_check": status}) == []
    for status, cause in (("uncertain", "llm"), ("fallback", "llm"), ("undetected", "code")):
        (found,) = check_voices({"people": people, "speaker_check": status})
        assert (found["severity"], found["cause"], found["stage"]) == ("warn", cause, "script")
    assert check_voices({"people": [], "speaker_check": "none"}) == []
    assert check_voices({"voices": [{"label": "A"}, {"label": "A"}]})  # an older script
