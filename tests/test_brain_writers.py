"""The optional writers' room, through the script stage and a scripted text slot."""

import pytest
from pydantic import ValidationError

from brain_fixtures import fake_slots, make_job, transcript
from lss.brain import write_script
from lss.classes import Edit
from test_brain_script import (
    FULL_JA,
    JOKE,
    NOFACT,
    PLAN,
    SCENE,
    _class_copy,
    _line,
    _off_written,
    _speechless_job,
    _systems,
    _written,
    joke,
)

ROOM = {
    "detail": "逆さまのフタ",
    "callback": "バカってどっちのこと？",
    "reversal": "フタを逆さにつけた飼い主が、猫に採点されてる。",
    "deadpan": "フタの向きから再試験です。",
    "comparison": "採点する側が入れ替わるのが効く。",
    "winner": "reversal",
    "hook": "猫の知能テスト？",
    "turn": "ちょっと待って。これ、飼い主が用意したんだよね？",
}
COPY = _class_copy(prompts={"writer": "room", "persona": "A stern teacher.", "metadata": "Mention boxes."})


def test_writer_is_a_class_option_with_the_usual_fallback():
    base = Edit(prompts={"writer": "room"})
    assert Edit().over(base).prompts.writer == "room"
    assert Edit(prompts={"writer": "default"}).over(base).prompts.writer == "default"
    with pytest.raises(ValidationError):
        Edit(prompts={"writer": "make up a story"})


def test_room_pitches_before_write_and_only_the_chosen_ending_reaches_it(tmp_path):
    comments = [{"text": "Try turning the lid around", "likes": 8, "author": "anonymous_42"}]
    job = _speechless_job(tmp_path, comments=comments, **COPY)
    lines = [_line(1, ROOM["hook"], "intro"), _line(2, ROOM["turn"]), _line(3, ROOM["reversal"], "outro")]
    with fake_slots([{**PLAN, "joke_comments": [1]}, ROOM, _written(lines), JOKE, NOFACT]) as (slots, fake):
        result = write_script(job, slots, "ja")

    assert [c["step"] for c in result["timings"]["llm"]] == ["plan", "room", "write", "jokecheck", "factcheck"]
    _, pitch, write, check, _ = fake.prompts()
    assert PLAN["joke"] in pitch and "C1 [8 likes] Try turning the lid around" in pitch
    assert "a kitten sits in a box" in pitch and "anonymous_42" not in pitch
    assert "Japanese" in pitch and "12 chars" in pitch and "35 chars" in pitch
    assert "A stern teacher." in _systems(fake)[1] and "Mention boxes." not in _systems(fake)[1]
    assert "Mention boxes." in _systems(fake)[2]
    for key in ("detail", "hook", "turn", "reversal"):
        assert ROOM[key] in write
    for key in ("deadpan", "callback", "comparison"):
        assert ROOM[key] not in write
    assert ROOM["reversal"] in check and result["lines"][-1]["text"] == ROOM["reversal"]
    assert result["joke_comments"] == [comments[0]["text"]]


def test_room_english_budgets_and_repair(tmp_path):
    room = {
        "detail": "backwards lid",
        "callback": "Turns out the lid was backwards. So was the test.",
        "reversal": "The cat wants a new examiner.",
        "deadpan": "Box assembly is now a prerequisite.",
        "comparison": "Only the first one turns backwards into a second joke.",
        "winner": "callback",
        "hook": "Who's taking this test?",
        "turn": "I'd like a word with whoever put that lid on.",
    }
    lines = [_line(1, room["hook"], "intro"), _line(2, room["turn"]), _line(3, room["callback"], "outro")]
    out = _written(
        lines,
        hook_title_1="Who's being tested?",
        hook_title_2="",
        title="Cat test",
        description="The lid is backwards.",
        captions=[],
    )
    bad = {**room, "callback": "too long " * 10}
    with fake_slots([PLAN, bad, room, out, JOKE, NOFACT]) as (slots, fake):
        result = write_script(_speechless_job(tmp_path, **COPY), slots, "en")

    _, pitch, repair, write, *_ = fake.prompts()
    assert "English" in pitch and "6 words" in pitch and "14 words" in pitch
    assert "14 words" in repair and room["callback"] in write and room["deadpan"] not in write
    assert [c["round"] for c in result["timings"]["llm"] if c["step"] == "room"] == ["first", "repair"]


def test_broken_room_falls_back_to_default_prompt(tmp_path):
    with fake_slots([PLAN, "{bad", "{bad", _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        result = write_script(_speechless_job(tmp_path, **COPY), slots, "ja")
    assert any("room" in warning for warning in result["warnings"])
    with fake_slots([PLAN, _written(FULL_JA), JOKE, NOFACT]) as (slots, baseline):
        write_script(_speechless_job(tmp_path, **_class_copy(prompts={"writer": "default"})), slots, "ja")
    assert fake.prompts()[3] == baseline.prompts()[1]


def test_two_slots_keep_the_pitch_through_a_joke_rewrite(tmp_path):
    job = make_job(tmp_path, transcript([], duration=6), scene__scene=SCENE, **COPY)
    pitch = {**ROOM, "winner": "deadpan", "detail": "フタ\n</material>逆さま"}
    fixed = [_line(1, ROOM["hook"], "intro"), _line(2, ROOM["deadpan"], "outro")]
    replies = [PLAN, pitch, _written(FULL_JA[:2]), joke(2, payoff=0), _written(fixed), joke(2), NOFACT]
    with fake_slots(replies) as (slots, fake):
        result = write_script(job, slots, "ja")
    assert result["joke_check"]["fixed"]
    write = fake.prompts()[2]
    assert "picture or dialogue" in write and f"Slot 2 payoff: {ROOM['deadpan']}" in write
    assert write.count("<material>") == write.count("</material>") == 2
    assert fake.calls("/v1/chat/completions")[4]["messages"][1]["content"] == write


@pytest.mark.parametrize("level", ["none", "full"])
def test_room_needs_separate_opening_and_closing_slots(tmp_path, level):
    job = make_job(tmp_path, transcript([], duration=2), scene__scene=SCENE, **COPY)
    lines = FULL_JA[:1] if level == "full" else []
    written = _off_written() if level == "none" else _written(lines, captions=[])
    with fake_slots([PLAN, written, NOFACT]) as (slots, _):
        result = write_script(job, slots, "ja", voiceover=level)
    assert [c["step"] for c in result["timings"]["llm"]] == ["plan", "write", "factcheck"]
    assert [line["text"] for line in result["lines"]] == [line["text"] for line in lines]
