import json
from pathlib import Path

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.brain import BrainError, narration_captions, shorten, write_script
from lss.brain.job import load_transcript
from lss.brain.lang import caption_chunks, foreign_bits, plain, units, wrong_language
from lss.brain.script import (
    SYSTEM,
    ensure_intro,
    gaps_between,
    speech_in_clip,
    tidy_captions,
    tidy_sfx,
    voice_level,
    voice_slots,
)
from lss.config import Narration
from lss.render.stage import split_texts
from lss.subs.ass import KINDS, build_ass

ROOT = Path(__file__).resolve().parents[1]

SCENE = {
    "frames": [{"t": 2.0, "path": "scene/frame_0.jpg", "description": "a kitten sits in a box"}],
    "setting": "room",
    "people": "a kitten",
    "action": "it falls over",
    "burned_in_text": {"present": True, "region": "bottom", "text": "dumb cat"},
}
PLAN = {
    "content_type": "situation",
    "joke": "The owner calls the cat dumb, but put the lid on backwards.",
    "joke_comments": [],
    "angle": "The lid is on backwards, so the owner is the dumb one.",
    "setup": "s",
    "twist": "t",
    "punchline": "p",
    "callback": "the word dumb",
    "characters": ["猫"],
}
NOFACT = {"flagged": []}


DIALOGUE = {"lines": [{"id": 1, "speaker": "猫", "text": "どうも、相席いいですか"}]}


def _line(slot, text, kind="comment"):
    return {"slot": slot, "text": text, "kind": kind}


def _written(lines, **extra):
    return {
        "hook_title_1": "実はバカだったのは",
        "hook_title_2": "飼い主だった",
        "lines": lines,
        "captions": [
            {"start": 1, "end": 2.5, "text": "え…？", "kind": "inner_voice", "speaker": "猫"},
            {"start": 9, "end": 11, "text": "飼い主ェ…", "kind": "reaction", "speaker": ""},
        ],
        "sfx": [{"time_sec": 3, "category": "funny"}],
        "keywords": ["飼い主", "飼い主", "犬"],
        "title": "バカなのは飼い主でした",
        "description": "猫は悪くない。",
        "hashtags": ["#猫", "cat life", "猫", "🐱"],
        **extra,
    }


FULL_JA = [_line(1, "猫がバカだって？", "intro"), _line(2, "いや、よく見て。"), _line(3, "悪いのは飼い主！", "outro")]


def _speechless_job(path, **kw):
    return make_job(path, transcript([], duration=12.0), scene__scene=SCENE, **kw)


# --- how much voice, and where ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("setting", "content", "speechless", "cut", "level"),
    [
        ("auto", "talking", False, 1.0, "minimal"),
        ("auto", "situation", False, 1.0, "full"),
        ("auto", "situation", True, 1.0, "full"),
        ("auto", "talking", False, 0.05, "full"),  # a short cut out of a long video needs the story told
        ("none", "situation", True, 1.0, "none"),
        ("full", "talking", False, 1.0, "full"),
    ],
)
def test_voice_level(setting, content, speechless, cut, level):
    assert voice_level(setting, content, speechless=speechless, cut_ratio=cut) == level


def test_gaps_merge_words_and_keep_distance():
    assert gaps_between([(2, 3), (3.1, 4), (8, 9)], 10) == [(0.2, 1.8), (4.2, 7.8), (9.2, 10)]
    assert gaps_between([], 5) == [(0.2, 5)]


def test_full_voice_over_fills_a_speechless_clip():
    slots = voice_slots([], 12.0, "full")
    assert len(slots) == 3 and slots[0] == (0.0, 2.5) and slots[-1][1] == pytest.approx(12.0)
    assert all(a[1] < b[0] for a, b in zip(slots, slots[1:], strict=False))


def test_full_voice_over_stays_in_gaps_unless_there_are_hardly_any():
    inside = voice_slots([(0, 4), (10, 12)], 12.0, "full")
    assert inside[0] == (0.0, 2.5)  # the intro talks over the first words
    assert len(inside) > 1 and all(s >= 4.2 and e <= 9.8 for s, e in inside[1:])
    over = voice_slots([(0, 40)], 40.0, "full")
    assert over[0] == (0.0, 2.5) and over[1][0] < 3 and over[-1][1] == pytest.approx(40)


def test_minimal_voice_over_is_the_intro_and_the_longest_pause():
    slots = voice_slots([(0, 5), (8, 17)], 17.5, "minimal")
    assert slots == [(0.0, 2.5), (17.2, 20.5)]  # the held last frame is longer than the pause at 5.2-7.8
    assert voice_slots([(0, 17.5)], 17.5, "minimal") == [(0.0, 2.5), (17.7, 20.5)]
    assert voice_slots([], 10, "none") == []


@pytest.mark.parametrize(
    ("speech", "clip", "intro"),
    [
        ([], 12.0, (0.0, 2.5)),  # silence at the start: the hook is short, so is its slot
        ([(2.0, 5.0)], 12.0, (0.0, 1.8)),  # a pause of 1.8 s before the first word
        ([(0.5, 5.0)], 12.0, (0.0, 2.5)),  # too short a pause: talk over the speech (ducked)
        ([(0.0, 1.0)], 1.0, (0.0, 1.0)),  # a very short clip
    ],
)
def test_narration_always_opens_the_video(speech, clip, intro):
    for level in ("minimal", "full"):
        assert voice_slots(speech, clip, level)[0] == intro


def test_ensure_intro_moves_or_adds_the_opening_line():
    warnings = []
    first = {"start": 0.0, "end": 3.0, "text": "見て", "kind": "comment"}
    assert ensure_intro([first], (0.0, 3.0), ["題"], "ja", 7.0, warnings)[0]["kind"] == "intro" and not warnings
    later = [{"start": 6.0, "end": 9.0, "text": "あとで", "kind": "comment"}]
    got = ensure_intro(later, (0.0, 3.0), ["実はバカだったのは", "飼い主だった"], "ja", 3.0, warnings)
    assert got[0] == {
        "start": 0.0,
        "end": 3.0,
        "text": "実はバカだったのは",
        "kind": "intro",
    }  # the whole hook is too long
    assert got[1:] == later and "hook title opens" in warnings[0]
    moved = ensure_intro(later, (0.0, 3.0), [], "ja", 7.0, warnings)
    assert moved[0]["start"] == 0.0 and moved[0]["end"] == 3.0


# --- text ------------------------------------------------------------------------------------


def test_units_count_characters_or_words():
    assert units("え、マジで？", "ja") == 4
    assert units("スーパー", "ja") == 4
    assert units("that's not a cat", "en") == 4


def test_wrong_language():
    assert wrong_language(["This is English"], "ja") and wrong_language(["これは日本語です"], "en")
    assert not wrong_language(["飼い主だった"], "ja") and not wrong_language(["最強猫"], "ja")
    assert not wrong_language(["!!!"], "en")


def test_caption_chunks():
    assert caption_chunks("Look at that, he really did it again today", "en") == [
        "Look at that", "he really did it", "again today",
    ]  # fmt: skip
    assert caption_chunks("He's unboxing antimatter on camera.", "en") == ["He's unboxing antimatter on camera."]
    text = "動画を投稿した飼い主、トイレの使い方が間違ってた！"
    chunks = caption_chunks(text, "ja")
    assert "".join(chunks) == text.replace("、", "") and chunks[0].endswith("飼い主")
    assert all(units(c, "ja") <= 10 for c in chunks)


@pytest.mark.parametrize(
    ("text", "code", "chunks"),
    [
        ("見てよこの落ち着き。完全に自分たちのテリトリーだって顔してるよね。", "ja",
         ["見てよこの落ち着き", "完全に自分たちの", "テリトリーだって", "顔してるよね"]),
        ("飼い主さん、引っ越し先で思い出に浸ってる場合じゃないって！", "ja",
         ["飼い主さん", "引っ越し先で", "思い出に浸ってる", "場合じゃないって！"]),
        # A word or two between punctuation marks is too short to read on its own.
        ("開封しようとする男。これ、マジでやばいですよ。", "ja", ["開封しようとする男", "これ、マジでやばいですよ"]),
        ("That's definitely not a good idea.", "en", ["That's definitely not", "a good idea."]),
    ],
)  # fmt: skip
def test_caption_chunks_break_between_phrases(text, code, chunks):
    assert caption_chunks(text, code) == chunks


def test_caption_chunks_edge_cases():
    assert caption_chunks("", "ja") == [] and caption_chunks("。", "ja") == [] and caption_chunks("あ", "ja") == ["あ"]
    assert "".join(caption_chunks("あ" * 200, "ja")) == "あ" * 200


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("*なにこれ？*", "なにこれ？"),
        ("＊計算中＊", "計算中"),
        ("**マジ**で__ヤバい__", "マジでヤバい"),
        ("# That's *so* `good` ~~no~~", "That's so good no"),
        ("RIP 💀✨", "RIP"),
        ("「バカ」だって？", "「バカ」だって？"),
        ("「うまそう…」", "うまそう…"),
        ("うまそう…」", "うまそう…"),
        ('"What?"', "What?"),
        ('"No" and "yes"', '"No" and "yes"'),
        ("’Cause it's 2*3, file_name ♪", "’Cause it's 2*3, file_name ♪"),
        (None, ""),
    ],
)
def test_plain(raw, shown):
    assert plain(raw) == shown


def test_narration_captions_follow_measured_durations():
    lines = [{"start": 1.0, "end": 5.0, "text": "one two three four five six seven eight"}]
    est = narration_captions(lines, "en", per_sec=2.5)  # 8 words in 3.2 s
    assert est[0]["start"] == 1.0 and est[-1]["end"] == pytest.approx(4.2)
    real = narration_captions(lines, "en", durations=[2.0])
    assert [c["end"] for c in real] == [2.0, 3.0] and {c["line"] for c in real} == {0}


def test_tidy_captions_clamps_and_separates():
    raw = [
        {"start": 2, "end": 2.1, "text": "a", "kind": "emphasis", "speaker": "cat"},
        {"start": 2.5, "end": 30, "text": "b", "kind": "inner_voice", "speaker": "cat"},
        {"start": 11.9, "end": 14, "text": "late", "kind": "reaction", "speaker": ""},
    ]
    assert tidy_captions(raw, 12) == [
        {"start": 2.0, "end": 3.0, "text": "a", "kind": "emphasis", "speaker": None},
        {"start": 3.0, "end": 6.5, "text": "b", "kind": "inner_voice", "speaker": "cat"},
    ]


@pytest.mark.parametrize("raw", ["猫「うまそう…」", "猫: うまそう…", "*うまそう…*", "うまそう…"])
def test_inner_voice_is_bare(raw):
    (c,) = tidy_captions([{"start": 1, "end": 3, "text": raw, "kind": "inner_voice", "speaker": "猫"}], 12)
    assert c["text"] == "うまそう…"


def test_speaker_label_is_dropped_whatever_its_case():
    (c,) = tidy_captions(
        [{"start": 1, "end": 3, "text": "Cat: I sense danger", "kind": "inner_voice", "speaker": "cat"}], 12
    )
    assert c["text"] == "I sense danger"


def test_partial_speaker_label_is_dropped():
    raw = [
        {"start": 1, "end": 3, "text": "cats: spot reserved", "kind": "inner_voice", "speaker": "grey and white cat"}
    ]
    assert tidy_captions(raw, 12)[0]["text"] == "spot reserved"


def test_speaker_name_inside_a_thought_stays():
    (c,) = tidy_captions([{"start": 1, "end": 3, "text": "猫じゃないもん", "kind": "inner_voice", "speaker": "猫"}], 12)
    assert c["text"] == "猫じゃないもん"


def test_captions_without_words_are_dropped():
    raw = [
        {"start": i, "end": i + 1, "text": t, "kind": "emphasis", "speaker": ""} for i, t in enumerate(("💀", "..."))
    ]
    assert tidy_captions(raw, 12) == []


def test_foreign_bits():
    assert foreign_bits(["反物質の开箱", "猫は interested だった"], "ja") == ["开", "interested"]
    assert foreign_bits(["飼い主の POV、IQ200 の Kawasaki"], "ja") == []
    assert foreign_bits(["骨只剩えた"], "ja") == ["剩"]
    assert foreign_bits(["开箱 interested"], "en") == []


def test_tidy_sfx_spacing_limit_and_speech():
    raw = [{"time_sec": t, "category": "pop"} for t in (0.5, 1, 4.3, 8, 12)]
    assert [s["time_sec"] for s in tidy_sfx(raw, 10, [(4.1, 4.5)])] == [0.5, 4.5, 8.0]
    assert tidy_sfx([{"time_sec": 5, "category": "pop"}], 10, [(3, 9)]) == []
    assert len(tidy_sfx([{"time_sec": i * 4, "category": "pop"} for i in range(9)], 60, [], 2)) == 2


# --- stage -----------------------------------------------------------------------------------


def test_speechless_clip_gets_a_full_story(tmp_path):
    job = _speechless_job(tmp_path, comments=[{"text": "the lid is backwards", "likes": 5, "author": "someone_42"}])
    with fake_slots([{**PLAN, "joke_comments": [1]}, _written(FULL_JA), NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert json.loads((job / "narration/script.json").read_text()) == r
    assert (r["joke"], r["joke_comments"]) == (PLAN["joke"], ["the lid is backwards"])
    assert (r["lang"], r["style"], r["voiceover"], r["content_type"]) == ("ja", "commentary", "full", "situation")
    assert [x["text"] for x in r["lines"]] == [x["text"] for x in FULL_JA]
    assert r["hook_title"] == ["実はバカだったのは", "飼い主だった"]
    assert r["keywords"] == ["飼い主"]  # "犬" is in no text on screen
    assert {c["kind"] for c in r["captions"]} == {"narration", "inner_voice", "reaction"}
    assert r["sfx"] == [{"time_sec": 3.0, "category": "funny"}] and r["end_hold_sec"] == 0
    assert [c["step"] for c in r["timings"]["llm"]] == ["plan", "write", "factcheck"]
    plan_prompt, write_prompt, _ = fake.prompts()
    # The comments come first, numbered, with their likes; the plan's joke and its sources reach the writer.
    assert plan_prompt.index("C1 [5 likes] the lid is backwards") < plan_prompt.index("a kitten sits in a box")
    assert f"The joke: {PLAN['joke']} (viewers say so: C1)" in write_prompt
    for text in ("the lid is backwards", "a kitten sits in a box", "dumb cat", "(nobody speaks)"):
        assert text in plan_prompt and text in write_prompt
    assert "someone_42" not in plan_prompt + write_prompt
    assert "Japanese" in write_prompt and PLAN["angle"] in write_prompt


def test_talking_clip_gets_minimal_voice_and_a_hold(tmp_path):
    words = [{"start": i * 0.5, "end": i * 0.5 + 0.5, "word": " w"} for i in range(34)]  # talks until 17.0
    job = make_job(tmp_path, transcript([sentence(0, 17, "hey guys")], duration=17.5, words=words), scene__scene=SCENE)
    lines = [_line(1, "Look at this bench.", "intro"), _line(2, "Honestly, they picked him.", "outro")]
    out = _written(lines, hook_title_1="They chose him", hook_title_2="",
                   captions=[], title="New bench", description="Cats.")  # fmt: skip
    said = {"lines": [{"id": 1, "speaker": "", "text": "Hi folks"}]}
    with fake_slots([{**PLAN, "content_type": "talking", "characters": []}, said, out, NOFACT]) as (slots, fake):
        r = write_script(job, slots, "en")
    # Same language: the words stay as spoken, whatever the model sends back.
    assert [(x["text"], x["speaker"]) for x in r["dialogue"]] == [("hey guys", None)]
    assert r["voiceover"] == "minimal" and r["hook_title"] == ["They chose him"]
    intro, line = r["lines"]
    assert (intro["start"], intro["kind"]) == (0.0, "intro")  # over the speech, which is ducked
    assert line["start"] == 17.2 and 0 < r["end_hold_sec"] <= 3
    assert line["end"] == pytest.approx(17.5 + r["end_hold_sec"])
    assert "[0.0-17.0] hey guys" in fake.prompts()[0]
    assert "opens the video" in fake.prompts()[2]


def test_a_script_without_an_opening_line_gets_one(tmp_path):
    later = [_line(2, "いや、よく見て。"), _line(3, "悪いのは飼い主！", "outro")]
    with fake_slots([PLAN, _written(later), _written(later), NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "slot 1 needs a line" in fake.prompts()[2]  # one repair round first
    assert r["lines"][0]["start"] == 0.0 and r["lines"][0]["kind"] == "intro"
    assert r["lines"][0]["text"] in ("実はバカだったのは 飼い主だった", "実はバカだったのは")


def test_no_markup_reaches_the_screen_or_the_voice(tmp_path):
    lines = [_line(1, "*猫*がバカだって？💀", "intro"), _line(2, "「いや、よく見て。」"), _line(3, "💀", "outro")]
    styled = _written(
        lines, hook_title_1="**実はバカ**だったのは", keywords=["**飼い主**"], title="「バカなのは飼い主」",
        description="*猫*は悪くない。✨",
        captions=[{"start": 1, "end": 2.5, "text": "*え…？*", "kind": "inner_voice", "speaker": "猫"},
                  {"start": 4, "end": 5.5, "text": "*RIP 💀*", "kind": "emphasis", "speaker": ""}],
    )  # fmt: skip
    with fake_slots([{**PLAN, "characters": ["*猫*"]}, styled, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert [x["text"] for x in r["lines"]] == ["猫がバカだって？", "いや、よく見て。"]  # an emoji is no line
    assert [c["text"] for c in r["captions"] if c["kind"] != "narration"] == ["え…？", "RIP"]
    assert r["hook_title"][0] == "実はバカだったのは" and r["keywords"] == ["飼い主"] and r["characters"] == ["猫"]
    assert not set("*「」💀✨") & set(json.dumps(r, ensure_ascii=False))
    assert "no asterisks" in fake.calls("/v1/chat/completions")[0]["messages"][0]["content"]


def test_sounds_that_are_not_words_are_no_dialogue(tmp_path):
    words = [{"start": 1, "end": 2, "word": " hey"}, {"start": 5, "end": 11, "word": " ..."}]
    said = [sentence(1, 2, "hey"), sentence(5, 11, "...")]
    job = make_job(tmp_path, transcript(said, duration=12, words=words), scene__scene=SCENE)
    assert speech_in_clip(load_transcript(job), 0, 12) == [(1, 2)]
    with fake_slots([PLAN, DIALOGUE, _written([_line(1, "見てこれ"), _line(2, "見てこれ")]), NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert [x["source_text"] for x in r["dialogue"]] == ["hey"] and "..." not in fake.prompts()[0]


def test_job_request_options(tmp_path):
    with fake_slots([PLAN, _written([]), NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja", voiceover="none", focus="the owner's mistake")
    assert r["voiceover"] == "none" and "The user asked for: the owner's mistake" in fake.prompts()[0]


def test_voiceover_none_still_has_captions(tmp_path):
    with fake_slots([PLAN, _written([]), NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja", settings=Narration(voiceover="none"))
    assert r["lines"] == [] and [c["kind"] for c in r["captions"]] == ["inner_voice", "reaction"]


def test_clip_times_are_relative_to_the_chosen_segment(tmp_path):
    asr = transcript([sentence(0, 90, "before"), sentence(101, 110, "inside")], duration=600)
    job = make_job(tmp_path, asr, scene__scene=SCENE, highlight__segments={"segments": [{"start": 100, "end": 130}]})
    with fake_slots([PLAN, DIALOGUE, _written([_line(i, "見てこれ") for i in range(1, 6)]), NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert (r["dialogue"][0]["start"], r["dialogue"][0]["end"]) == (1.0, 10.0)
    assert "[1.0-10.0] inside" in fake.prompts()[0] and "before" not in fake.prompts()[0]
    assert r["lines"][0]["start"] == 0.0  # the intro, over the ducked speech
    assert all(x["start"] >= 10.2 and x["end"] <= 30 for x in r["lines"][1:])


def test_translated_cues_are_preferred(tmp_path):
    cues = {"lang": "ja", "cues": [{"start": 1, "end": 2, "text": "どうも", "source_text": "hey"}]}
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE, subs__cues=cues)
    with fake_slots([PLAN, DIALOGUE, _written(FULL_JA[:2]), NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert r["dialogue"] == [
        {"start": 1, "end": 2, "text": "どうも、相席いいですか", "speaker": "猫", "source_text": "hey"}
    ]
    assert "1. [1.0-2.0 s] hey" in fake.prompts()[1] and r["characters"] == ["猫"]
    assert "[1.0-2.0] どうも (original: hey)" in fake.prompts()[0]


def test_failed_dialogue_is_a_warning_not_a_failed_job(tmp_path):
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE)
    with fake_slots([PLAN, {"lines": []}, "{oops", _written(FULL_JA[:2]), NOFACT]) as (slots, _):
        r = write_script(job, slots, "ja")
    assert r["dialogue"] == [] and "dialogue" in r["warnings"][0] and r["lines"]


def test_wrong_language_is_repaired(tmp_path):
    english = _written([_line(1, "Look at this")] * 1, hook_title_1="Dumb owner", hook_title_2="", title="x",
                       description="y")  # fmt: skip
    with fake_slots([PLAN, english, _written(FULL_JA), NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "Japanese" in fake.prompts()[2] and "fill every slot" in fake.prompts()[2]
    assert len(r["lines"]) == 3


def test_overlong_title_gets_one_chance_then_stands(tmp_path):
    long = _written(FULL_JA, hook_title_1="とても長すぎるタイトルなのでここには入りません")
    with fake_slots([PLAN, long, long, NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["hook_title"][0].startswith("とても長すぎる") and len(r["timings"]["llm"]) == 4  # + the fact check


def test_overlong_line_is_shortened(tmp_path):
    lines = [FULL_JA[0], _line(2, "あ" * 50), FULL_JA[2]]
    with fake_slots([PLAN, _written(lines), NOFACT, {"text": "短いよ"}]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["lines"][1]["text"] == "短いよ" and r["warnings"] == []


def test_only_foreign_texts_are_rewritten(tmp_path):
    mixed = _written([_line(1, "骨 holding 骨"), *FULL_JA[1:]], title="骨只剩えた")
    fixed = {"lines": [{"id": 1, "text": "骨だけ残った"}, {"id": 2, "text": "骨が骨を抱く"}]}
    with fake_slots([PLAN, mixed, NOFACT, fixed]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert (r["title"], r["lines"][0]["text"], r["warnings"]) == ("骨だけ残った", "骨が骨を抱く", [])
    assert [c["step"] for c in r["timings"]["llm"]] == ["plan", "write", "factcheck", "nativize"]
    assert FULL_JA[1]["text"] not in fake.prompts()[3]


def test_foreign_text_left_over_is_a_warning(tmp_path):
    same = {"lines": [{"id": 1, "text": "骨 holding 骨"}]}
    with fake_slots([PLAN, _written([_line(1, "骨 holding 骨"), *FULL_JA[1:]]), NOFACT, same, same]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "holding" in r["warnings"][0] and r["lines"]


def test_missing_scene_is_a_warning(tmp_path):
    job = make_job(tmp_path, transcript([], duration=12.0))
    with fake_slots([PLAN, _written(FULL_JA), NOFACT]) as (slots, _):
        assert "scene.json missing" in write_script(job, slots, "ja")["warnings"][0]


# --- shorten ---------------------------------------------------------------------------------


def test_shorten_uses_the_measured_speed():
    with fake_slots([{"text": "one two three"}]) as (slots, fake):
        assert shorten(slots, "a b c d e f g h i j", 2.0, "en", measured_sec=5.0) == "one two three"
    assert "at most 4 words (it has 10)" in fake.prompts()[0]


def test_shorten_never_returns_a_longer_text():
    with fake_slots([{"text": "a b c d e"}, {"text": "a b c d e f"}]) as (slots, _):
        with pytest.raises(BrainError, match="shorter than 4"):
            shorten(slots, "a b c d", 1.0, "en")


# --- what lss.render reads -------------------------------------------------------------------


def test_render_can_lay_out_the_script(tmp_path):
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE)
    captions = [{"start": 5, "end": 6.5, "text": "え…？", "kind": "inner_voice", "speaker": "猫"},
                {"start": 9, "end": 11, "text": "飼い主ェ…", "kind": "reaction", "speaker": ""}]  # fmt: skip
    with fake_slots([PLAN, DIALOGUE, _written(FULL_JA[:2], captions=captions), NOFACT]) as (slots, _):
        r = write_script(job, slots, "ja")
    assert {c["kind"] for c in r["captions"]} <= set(KINDS)
    assert all((ROOT / "sounds" / "sfx" / c).is_dir() for c in ("surprise", "funny", "focus", "pop", "transition"))
    ass = build_ass(
        split_texts(r["dialogue"], "ja", 12), "ja", 12, captions=split_texts(r["captions"], "ja", 12),
        title=r["hook_title"], characters=r["characters"], keywords=r["keywords"],
    )  # fmt: skip
    for style in ("Title1", "Title2", "Dialogue", "Narration", "InnerVoice"):
        assert f",{style}," in ass
    assert "猫:" in ass  # the speaker label above the dialogue


# --- the class of the job ---------------------------------------------------------------------


def _systems(fake):
    return [b["messages"][0]["content"] for b in fake.calls("/v1/chat/completions")]


def _class_copy(**edit):
    return {"classify__class_snapshot": {"id": "dogs", "effective": edit}}


def test_hashtags_are_single_words_without_duplicates(tmp_path):
    with fake_slots([PLAN, _written(FULL_JA), NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["hashtags"] == ["猫", "catlife"]
    assert all(s == SYSTEM for s in _systems(fake))  # no class: our own prompts, nothing else


def test_class_prompts_and_sounds_reach_the_model(tmp_path):
    prompts = {"persona": "A dry old sailor.", "script": "Short words.", "metadata": "Start with a dog emoji."}
    copy = _class_copy(prompts=prompts, sound={"sfx_tags": ["ding", "pop"], "sfx_max": 1})
    written = _written(FULL_JA, sfx=[{"time_sec": 3, "category": "focus"}])
    with fake_slots([PLAN, written, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path, **copy), slots, "ja")
    plan, write, fact = _systems(fake)
    assert fact == SYSTEM  # the fact check has no persona
    assert plan.startswith(SYSTEM) and "A dry old sailor.\nShort words." in plan and "emoji." not in plan[len(SYSTEM) :]
    assert write.startswith(SYSTEM) and write.endswith("Short words.\nStart with a dog emoji.")
    schema = json.dumps(fake.calls("/v1/chat/completions")[1]["response_format"])
    assert '"enum": ["focus", "pop"]' in schema and "funny" not in schema  # old sfx_tags: ding, pop
    assert "1 to 1 sound effects" in fake.prompts()[1] and r["sfx"] == [{"time_sec": 3.0, "category": "focus"}]


def test_shorten_keeps_the_persona():
    with fake_slots([{"text": "猫が"}]) as (slots, fake):
        shorten(slots, "猫がとてもバカだ", 1.0, "ja", persona="A dry old sailor.")
    assert _systems(fake)[0].endswith("A dry old sailor.")


# --- script quality (owner 2026-12-15: comments explain the joke, hook, density, facts, one layer) ---------------


def test_one_caption_layer_at_a_time():
    from lss.brain.layers import one_layer

    narration = [{"start": 0.0, "end": 2.0, "text": "n", "kind": "narration", "speaker": None, "line": 0}]
    dialogue = [
        {"start": 1.0, "end": 4.0, "text": "said", "speaker": None},  # the part after our voice stays
        {"start": 0.5, "end": 2.3, "text": "gone", "speaker": None},  # only 0.3 s left: hidden
    ]
    own = [
        {"start": 3.5, "end": 5.0, "text": "moves", "kind": "reaction", "speaker": None},  # after the dialogue
        {"start": 1.0, "end": 2.0, "text": "nowhere", "kind": "emphasis", "speaker": None},  # 2.5+ s away from a gap
    ]
    warnings = []
    captions, said = one_layer([*narration, *own], dialogue, 5.0, warnings)
    assert [(c["start"], c["end"]) for c in said] == [(2.0, 4.0)]
    assert [(c["text"], c["start"], c["end"]) for c in captions] == [("n", 0.0, 2.0), ("moves", 4.0, 5.0)]
    assert warnings == [
        "1 dialogue subtitle(s) hidden under our voice",
        "1 caption(s) left out: no free moment next to their time",
    ]
    spans = sorted((c["start"], c["end"]) for c in [*captions, *said])
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))


def test_quiet_stretches_allow_one_pause_before_the_punchline():
    from lss.brain.layers import quiet_stretches

    assert quiet_stretches([(0, 1), (5, 6)], 8.0) == [(1.0, 5.0)]
    assert quiet_stretches([(0, 1), (5, 6)], 8.0, punch_at=5.0) == []  # a deliberate pause
    assert quiet_stretches([(0, 1), (7, 8)], 8.0, punch_at=7.0) == [(1.0, 7.0)]  # too long, even before a punchline


def test_generic_praise_words():
    from lss.brain.lang import generic_words

    assert generic_words("このツインゴ、最高に綺麗です", "ja") == ["最高", "綺麗"]
    assert generic_words("ドアの丸いライトが目みたい", "ja") == []
    assert generic_words("That is AMAZING", "en") == ["amazing"] and generic_words("the bestseller", "en") == []


def test_comments_with_like_count_or_without_likes(tmp_path):
    from lss.brain.job import context_text, top_comments

    raw = {"comments": [{"text": "second", "like_count": 3}, {"text": "first", "like_count": 40}]}
    job = make_job(tmp_path, transcript([]), comments=raw)
    found = top_comments(job)
    assert [c["text"] for c in found] == ["first", "second"]
    assert context_text({"title": "T"}, found).splitlines() == [
        "What viewers found funny or interesting, most liked first (more likes = more viewers agree):",
        "C1 [40 likes] first",
        "C2 [3 likes] second",
        "title: T",
    ]
    unranked = [{"text": "b"}, {"text": "a"}]  # anonymous fetch: the platform's order stands
    assert context_text({}, [{"text": t, "likes": 0, "reply": None} for t in ("b", "a")]).splitlines()[1] == "C1 b"
    assert [c["text"] for c in top_comments(make_job(tmp_path / "x", transcript([]), comments=unranked))] == ["b", "a"]


def test_a_cited_comment_must_exist(tmp_path):
    job = _speechless_job(tmp_path, comments=[{"text": "lid backwards", "likes": 2}])
    with fake_slots([{**PLAN, "joke_comments": [4]}, {**PLAN, "joke_comments": [1]}, _written(FULL_JA), NOFACT]) as (
        slots,
        fake,
    ):
        r = write_script(job, slots, "ja")
    assert "numbers from 1 to 1" in fake.prompts()[1] and r["joke_comments"] == ["lid backwards"]


def test_long_hook_generic_praise_and_quiet_stretches_get_a_repair_round(tmp_path):
    weak = _written(
        [_line(1, "今年のクリスマスリスト、見てください", "intro"), _line(3, "最高に綺麗です", "outro")],
        hook_title_1="ルノーツインゴ16Vの魅力", captions=[],
    )  # fmt: skip
    with fake_slots([PLAN, weak, _written(FULL_JA), NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    repair = fake.prompts()[2]
    assert "the hook (slot 1) has 17 chars, at most 12" in repair
    assert "generic praise (最高, 綺麗)" in repair and "longer than 11 characters" in repair
    assert "nothing is said or shown from" in repair
    assert r["lines"][0]["text"] == FULL_JA[0]["text"] and not [w for w in r["warnings"] if "quiet" in w]


def test_a_hook_still_too_long_is_shortened(tmp_path):
    long = _written([_line(1, "今年のクリスマスリスト、見てください", "intro"), *FULL_JA[1:]])
    with fake_slots([PLAN, long, long, NOFACT, {"text": "BMWより先に？"}]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["lines"][0]["text"] == "BMWより先に？" and "at most 12 chars" in fake.prompts()[-1]


def test_the_fact_check_rewrites_or_drops_wrong_claims(tmp_path):
    written = _written(
        FULL_JA,
        captions=[
            {"start": 1, "end": 2.5, "text": "え…？", "kind": "inner_voice", "speaker": "猫"},
            {"start": 9, "end": 11, "text": "全部黒く見えてるよ", "kind": "reaction", "speaker": ""},
        ],
    )
    # ids: 1-4 titles and description, 5-7 lines, 8-9 captions
    facts = {"flagged": [
        {"id": 9, "problem": "cats see some colours", "fix": ""},
        {"id": 6, "problem": "unsure", "fix": "いや、ちゃんと見て。"},
        {"id": 1, "problem": "unsure", "fix": ""},
    ]}  # fmt: skip
    with fake_slots([PLAN, written, facts]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "black and white" in fake.prompts()[2] and "9. 全部黒く見えてるよ" in fake.prompts()[2]
    assert [c["text"] for c in r["captions"] if c["kind"] != "narration"] == ["え…？"]
    assert r["lines"][1]["text"] == "いや、ちゃんと見て。" and r["hook_title"][0] == "実はバカだったのは"
    assert [f["fix"] for f in r["fact_check"]] == [None, "いや、ちゃんと見て。", None]
    assert any("unsure claims kept in the titles" in w for w in r["warnings"])


def test_a_failed_fact_check_is_a_warning(tmp_path):
    with fake_slots([PLAN, _written(FULL_JA), "{bad", "{bad"]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["lines"] and any(w.startswith("fact check skipped") for w in r["warnings"])


def test_narration_over_speech_hides_the_dialogue_beneath(tmp_path):
    words = [{"start": 0.3, "end": 1.2, "word": " hey"}, {"start": 6, "end": 8, "word": " look"}]
    said = [sentence(0.3, 1.2, "hey"), sentence(6, 8, "look")]
    job = make_job(tmp_path, transcript(said, duration=12, words=words), scene__scene=SCENE)
    two = {"lines": [{"id": 1, "speaker": "猫", "text": "やあ"}, {"id": 2, "speaker": "猫", "text": "見て"}]}
    with fake_slots([PLAN, two, _written(FULL_JA), NOFACT]) as (slots, _):
        r = write_script(job, slots, "ja")
    assert [x["text"] for x in r["dialogue"]] == ["見て"]  # "hey" is under the opening line
    shown = sorted((c["start"], c["end"]) for c in [*r["captions"], *r["dialogue"]])
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(shown, shown[1:], strict=False))
    assert r["clip_sec"] == 12.0


def test_comments_with_string_likes_and_empty_text(tmp_path):
    from lss.brain.job import top_comments

    raw = [
        {"text": "", "like_count": "900"},  # a GIF or sticker comment: no text
        {"text": None, "likes": 800},
        {"text": "  ", "like_count": 700},
        {"text": "the lid", "like_count": "1,234"},
        {"text": "low", "like_count": "12"},
        {"text": "odd", "like_count": "many"},
    ]
    found = top_comments(make_job(tmp_path, transcript([]), comments=raw))
    assert [(c["text"], c["likes"]) for c in found] == [("the lid", 1234), ("low", 12), ("odd", 0)]
