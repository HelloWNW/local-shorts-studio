import json
import re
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
from lss.subs.ass import KINDS, build_ass
from lss.subs.lines import rules_for
from lss.subs.schedule import split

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
    "key_detail": "",
    "angle": "The lid is on backwards, so the owner is the dumb one.",
    "setup": "s",
    "twist": "t",
    "punchline": "p",
    "callback": "the word dumb",
    "characters": ["猫"],
}
NOFACT = {"flagged": []}


def joke(n=3, **kw):
    """A joke-check reply that finds the story intact in `n` voice lines."""
    return {"setup": 1, "misdirection": max(1, n - 1), "payoff": n, "payoff_tells_joke": True,
            "payoff_keeps_detail": True, "against": [], "angle_line": n, "restates": [], "too_early": [],
            "title_spoils": False,             "title_frames_joke": True, "problem": "", **kw}  # fmt: skip


JOKE = joke()


DIALOGUE = {"lines": [{"id": 1, "key": True}]}  # which lines matter: the text is localized before


def localized(*texts):
    """Reply of the shared localization (lss.subs.translate) for lines 0.., then its check pass finds nothing."""
    return [{"lines": [{"id": i, "text": t} for i, t in enumerate(texts)]}, CHECKED]


CHECKED = {"flagged": []}
NOSHORT = {"lines": []}  # no shorter versions of the dialogue
LOC = localized("どうも、相席いいですか")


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


def _off_written():
    return _written(
        [], hook_title_1="", hook_title_2="", captions=[], keywords=[], sfx=[], hashtags=["猫", "cat", "video"]
    )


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


def test_minimal_voice_over_uses_every_pause_and_a_hold():
    slots = voice_slots([(0, 5), (8, 17)], 17.5, "minimal")
    assert slots == [(0.0, 2.5), (5.2, 7.8), (17.2, 20.5)]  # speech to the end: the last frame is held
    assert voice_slots([(0, 17.5)], 17.5, "minimal") == [(0.0, 2.5), (17.7, 20.5)]
    # Room at the end of the clip: no hold; a long pause is cut into slots of about 4 s.
    room = [tuple(round(x, 3) for x in slot) for slot in voice_slots([(0, 3)], 12.0, "minimal")]
    assert room == [(0.0, 2.5), (3.2, 7.45), (7.6, 12.0)]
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
    assert foreign_bits(["骨只剩えた"], "ja") == ["剩", "只剩"]  # the character and the Chinese word (issue #50)
    assert foreign_bits(["开箱 interested"], "en") == []


def test_tidy_sfx_spacing_limit_and_speech():
    raw = [{"time_sec": t, "category": "pop"} for t in (0.5, 1, 4.3, 8, 12)]
    assert [s["time_sec"] for s in tidy_sfx(raw, 10, [(4.1, 4.5)])] == [0.5, 4.5, 8.0]
    assert tidy_sfx([{"time_sec": 5, "category": "pop"}], 10, [(3, 9)]) == []
    assert len(tidy_sfx([{"time_sec": i * 4, "category": "pop"} for i in range(9)], 60, [], 2)) == 2


# --- stage -----------------------------------------------------------------------------------


def test_speechless_clip_gets_a_full_story(tmp_path):
    job = _speechless_job(tmp_path, comments=[{"text": "the lid is backwards", "likes": 5, "author": "someone_42"}])
    with fake_slots([{**PLAN, "joke_comments": [1]}, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert json.loads((job / "narration/script.json").read_text()) == r
    assert (r["joke"], r["joke_comments"]) == (PLAN["joke"], ["the lid is backwards"])
    assert (r["lang"], r["style"], r["voiceover"], r["content_type"]) == ("ja", "commentary", "full", "situation")
    assert [x["text"] for x in r["lines"]] == [x["text"] for x in FULL_JA]
    assert r["hook_title"] == ["実はバカだったのは", "飼い主だった"]
    assert r["keywords"] == ["飼い主"]  # "犬" is in no text on screen
    assert {c["kind"] for c in r["captions"]} == {"narration", "inner_voice", "reaction"}
    assert r["sfx"] == [{"time_sec": 3.0, "category": "funny"}] and r["end_hold_sec"] == 0
    assert [c["step"] for c in r["timings"]["llm"]] == ["plan", "write", "jokecheck", "factcheck"]
    assert r["joke_check"] == {**{k: v for k, v in JOKE.items() if k != "problem"}, "problems": []}
    plan_prompt, write_prompt, joke_prompt, _ = fake.prompts()
    # Each line has the time its slot starts, so the check can find a line that comes before what it talks about.
    assert re.search(r"2\. \[\d+\.\d s\] いや、よく見て。", joke_prompt) and PLAN["joke"] in joke_prompt
    assert r["checks"] == {"joke": "passed", "fact": "passed"}
    # v4: the joke check sees what the frames show and the titles (spoilers, the real joke).
    assert "[2.0 s] a kitten sits in a box" in joke_prompt and "- バカなのは飼い主でした" in joke_prompt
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
    said = {"lines": [{"id": 1, "key": True}]}  # it matters: no talking over it
    with fake_slots([{**PLAN, "content_type": "talking", "characters": []}, said, out, joke(2), NOFACT]) as (
        slots,
        fake,
    ):
        r = write_script(job, slots, "en")
    # Same language: the words stay as spoken, nothing is localized.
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
    with fake_slots([PLAN, _written(later), _written(later), joke(2), NOFACT]) as (slots, fake):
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
    filled = {"lines": [{"slot": 3, "text": "**悪いのは飼い主**"}]}  # slot 3 had no words: our voice went quiet
    with fake_slots([{**PLAN, "characters": ["*猫*"]}, styled, styled, filled, JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    # An emoji is no line.
    assert [x["text"] for x in r["lines"]] == ["猫がバカだって？", "いや、よく見て。", "悪いのは飼い主"]
    assert [c["text"] for c in r["captions"] if c["kind"] != "narration"] == ["え…？", "RIP"]
    assert r["hook_title"][0] == "実はバカだったのは" and r["keywords"] == ["飼い主"] and r["characters"] == ["猫"]
    assert not set("*「」💀✨") & set(json.dumps(r, ensure_ascii=False))
    assert "no asterisks" in fake.calls("/v1/chat/completions")[0]["messages"][0]["content"]


def test_sounds_that_are_not_words_are_no_dialogue(tmp_path):
    words = [{"start": 1, "end": 2, "word": " hey"}, {"start": 5, "end": 11, "word": " ..."}]
    said = [sentence(1, 2, "hey"), sentence(5, 11, "...")]
    job = make_job(tmp_path, transcript(said, duration=12, words=words), scene__scene=SCENE)
    assert speech_in_clip(load_transcript(job), 0, 12) == [(1, 2)]
    two = _written([_line(1, "見てこれ"), _line(2, "見てこれ")])
    filled = {"lines": [{"slot": 3, "text": "箱の向きが逆"}]}
    with fake_slots([PLAN, *LOC, DIALOGUE, two, two, filled, JOKE, NOFACT, NOSHORT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert [x["source_text"] for x in r["dialogue"]] == ["hey"] and "..." not in fake.prompts()[0]


def test_job_request_options(tmp_path):
    with fake_slots([PLAN, _off_written(), NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja", voiceover="none", focus="the owner's mistake")
    assert r["voiceover"] == "none" and "The user asked for: the owner's mistake" in fake.prompts()[0]


def test_voiceover_none_has_no_commentary_captions(tmp_path):
    with fake_slots([PLAN, _off_written(), NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja", settings=Narration(voiceover="none"))
    assert r["lines"] == [] and r["captions"] == [] and r["hook_title"] == []


def test_clip_times_are_relative_to_the_chosen_segment(tmp_path):
    asr = transcript([sentence(0, 90, "before"), sentence(101, 110, "inside")], duration=600)
    job = make_job(tmp_path, asr, scene__scene=SCENE, highlight__segments={"segments": [{"start": 100, "end": 130}]})
    eight = _written([_line(1, "見てこれ"), *(_line(i, "見てこれ、箱の向きが逆") for i in range(2, 9))])
    with fake_slots([PLAN, *LOC, DIALOGUE, eight, joke(8), NOFACT, NOSHORT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert (r["dialogue"][0]["start"], r["dialogue"][0]["source_text"]) == (1.0, "inside")  # in clip time
    assert r["dialogue"][0]["end"] < 10.0  # shown until our voice cuts in
    assert "[1.0-10.0] inside" in fake.prompts()[0] and "before" not in fake.prompts()[0]
    assert r["lines"][0]["start"] == 0.0  # the intro, over the ducked speech
    # 9 s of talk that matters is longer than KEY_HOLD_SEC: our voice cuts in about every 4 s (script v4).
    starts = [x["start"] for x in r["lines"]]
    assert sum(1 for t in starts if 0 < t < 10) == 2 and all(x["end"] <= 30 for x in r["lines"])
    assert not [w for w in r["warnings"] if "silent" in w]


def test_localized_cues_are_the_dialogue(tmp_path):
    """Issue #50: subtitles and dialogue come from one localization: the subs stage's, reused as it is."""
    cues = {"lang": "ja", "localized": True, "cues": [{"start": 1, "end": 2, "text": "どうも", "source_text": "hey"}]}
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE, subs__cues=cues)
    with fake_slots([PLAN, DIALOGUE, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert r["dialogue"] == [
        {"start": 1, "end": 2, "text": "どうも", "speaker": None, "key": True, "source_text": "hey",
         "dialogue_id": 1, "person": "P1"}
    ]  # fmt: skip
    assert "1. [1.0-2.0 s] hey  (subtitle: どうも)" in fake.prompts()[1] and r["characters"] == ["猫"]
    assert "[1.0-2.0] どうも (original: hey)" in fake.prompts()[0]


def test_old_cues_are_localized_again_with_the_situation_and_the_joke(tmp_path):
    cues = {
        "lang": "ja",
        "backend": "local_llm",
        "cues": [{"start": 1, "end": 2, "text": "ヘイ", "source_text": "hey"}],
    }
    scene = {**SCENE, "situation": "A kitten and its owner; the owner put the lid on backwards."}
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=scene, subs__cues=cues)
    with fake_slots([PLAN, *localized("ねえ"), DIALOGUE, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        r = write_script(job, slots, "ja")
    assert r["dialogue"][0]["text"] == "ねえ"
    body = json.loads(fake.prompts()[1])  # the localization request
    assert body["situation"].startswith("A kitten") and body["point_of_the_video"] == PLAN["joke"]
    assert body["lines"][0]["seen"] == "a kitten sits in a box"
    assert [c["step"] for c in r["timings"]["llm"]][:3] == ["plan", "localize", "localizecheck"]


def test_failed_dialogue_is_a_warning_not_a_failed_job(tmp_path):
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE)
    with fake_slots([PLAN, {"lines": []}, "{oops", _written(FULL_JA), JOKE, NOFACT]) as (slots, _):
        r = write_script(job, slots, "ja")
    assert r["dialogue"] == [] and "dialogue" in r["warnings"][0] and r["lines"]


def test_wrong_language_is_repaired(tmp_path):
    english = _written([_line(1, "Look at this")] * 1, hook_title_1="Dumb owner", hook_title_2="", title="x",
                       description="y")  # fmt: skip
    with fake_slots([PLAN, english, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "Japanese" in fake.prompts()[2] and "fill every slot" in fake.prompts()[2]
    assert len(r["lines"]) == 3


def test_overlong_title_gets_one_chance_then_stands(tmp_path):
    long = _written(FULL_JA, hook_title_1="とても長すぎるタイトルなのでここには入りません")
    with fake_slots([PLAN, long, long, JOKE, NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["hook_title"][0].startswith("とても長すぎる") and len(r["timings"]["llm"]) == 5  # + joke and fact check


def test_overlong_line_is_shortened(tmp_path):
    lines = [FULL_JA[0], _line(2, "あ" * 50), FULL_JA[2]]
    with fake_slots([PLAN, _written(lines), JOKE, NOFACT, {"text": "短いよ"}]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["lines"][1]["text"] == "短いよ" and r["warnings"] == []


def test_only_foreign_texts_are_rewritten(tmp_path):
    mixed = _written([_line(1, "骨 holding 骨"), *FULL_JA[1:]], title="骨只剩えた")
    fixed = {"lines": [{"id": 1, "text": "骨だけ残った"}, {"id": 2, "text": "骨が骨を抱く"}]}
    with fake_slots([PLAN, mixed, JOKE, NOFACT, fixed]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert (r["title"], r["lines"][0]["text"], r["warnings"]) == ("骨だけ残った", "骨が骨を抱く", [])
    assert [c["step"] for c in r["timings"]["llm"]] == ["plan", "write", "jokecheck", "factcheck", "nativize"]
    assert FULL_JA[1]["text"] not in fake.prompts()[4]


def test_foreign_text_left_over_is_a_warning(tmp_path):
    same = {"lines": [{"id": 1, "text": "骨 holding 骨"}]}
    mixed = _written([_line(1, "骨 holding 骨"), *FULL_JA[1:]])
    with fake_slots([PLAN, mixed, JOKE, NOFACT, same, same]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "holding" in r["warnings"][0] and r["lines"]


def test_missing_scene_is_a_warning(tmp_path):
    job = make_job(tmp_path, transcript([], duration=12.0))
    with fake_slots([PLAN, _written(FULL_JA), JOKE, NOFACT]) as (slots, _):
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
    with fake_slots([PLAN, *LOC, DIALOGUE, _written(FULL_JA, captions=captions), JOKE, NOFACT, NOSHORT]) as (slots, _):
        r = write_script(job, slots, "ja")
    assert {c["kind"] for c in r["captions"]} <= set(KINDS)
    assert all((ROOT / "sounds" / "sfx" / c).is_dir() for c in ("surprise", "funny", "focus", "pop", "transition"))
    ass = build_ass(
        split(r["dialogue"], rules_for("ja")), "ja", 12, captions=split(r["captions"], rules_for("ja")),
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
    with fake_slots([PLAN, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["hashtags"] == ["猫", "catlife"]
    assert all(s == SYSTEM for s in _systems(fake))  # no class: our own prompts, nothing else


def test_class_prompts_and_sounds_reach_the_model(tmp_path):
    prompts = {"persona": "A dry old sailor.", "script": "Short words.", "metadata": "Start with a dog emoji."}
    copy = _class_copy(prompts=prompts, sound={"sfx_tags": ["ding", "pop"], "sfx_max": 1})
    written = _written(FULL_JA, sfx=[{"time_sec": 3, "category": "focus"}])
    with fake_slots([PLAN, written, JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path, **copy), slots, "ja")
    plan, write, story, fact = _systems(fake)
    assert fact == story == SYSTEM  # the joke and fact checks have no persona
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
    with fake_slots(
        [{**PLAN, "joke_comments": [4]}, {**PLAN, "joke_comments": [1]}, _written(FULL_JA), JOKE, NOFACT]
    ) as (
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
    with fake_slots([PLAN, weak, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    repair = fake.prompts()[2]
    assert "the hook (slot 1) has 17 chars, at most 12" in repair
    assert "generic praise (最高, 綺麗)" in repair and "longer than 11 characters" in repair
    assert "nothing is said or shown from" in repair
    assert r["lines"][0]["text"] == FULL_JA[0]["text"] and not [w for w in r["warnings"] if "quiet" in w]


def test_a_hook_still_too_long_is_shortened(tmp_path):
    long = _written([_line(1, "今年のクリスマスリスト、見てください", "intro"), *FULL_JA[1:]])
    with fake_slots([PLAN, long, long, JOKE, NOFACT, {"text": "BMWより先に？"}]) as (slots, fake):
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
    with fake_slots([PLAN, written, JOKE, facts, NOFACT, JOKE]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "black and white" in fake.prompts()[3] and "9. 全部黒く見えてるよ" in fake.prompts()[3]
    assert [c["text"] for c in r["captions"] if c["kind"] != "narration"] == ["え…？"]
    assert r["lines"][1]["text"] == "いや、ちゃんと見て。" and r["hook_title"][0] == "実はバカだったのは"
    assert [f["fix"] for f in r["fact_check"]] == [None, "いや、ちゃんと見て。", None]
    assert any("unsure claims kept in the titles" in w for w in r["warnings"])


def test_a_failed_fact_check_is_a_warning(tmp_path):
    with fake_slots([PLAN, _written(FULL_JA), JOKE, "{bad", "{bad"]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["lines"] and any(w.startswith("fact check skipped") for w in r["warnings"])


def test_narration_over_speech_hides_the_dialogue_beneath(tmp_path):
    words = [{"start": 0.3, "end": 1.2, "word": " hey"}, {"start": 6, "end": 8, "word": " look"}]
    said = [sentence(0.3, 1.2, "hey"), sentence(6, 8, "look")]
    job = make_job(tmp_path, transcript(said, duration=12, words=words), scene__scene=SCENE)
    two = {"lines": [{"id": 1, "key": True}, {"id": 2, "key": True}]}
    with fake_slots([PLAN, *localized("やあ", "見て"), two, _written(FULL_JA), JOKE, NOFACT]) as (slots, _):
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
    # v4: a GIF or sticker is kept once (the most liked), as a sign of how strongly viewers reacted.
    expected = [("the lid", 1234), ("[GIF reaction]", 900), ("low", 12), ("odd", 0)]
    assert [(c["text"], c["likes"]) for c in found] == expected


# --- script v3 (owner 2026-12-15 night): voice every ~4 s, the joke kept, weak lines -------------------------------


def test_only_speech_that_matters_is_kept_clear():
    from lss.brain.script import protected_speech

    speech = [(0.5, 1.0), (2.0, 3.0), (6.0, 7.0)]
    dialogue = [{"start": 0.4, "end": 1.1, "key": False}, {"start": 1.9, "end": 3.1, "key": True},
                {"start": 6.0, "end": 7.0, "key": False}]  # fmt: skip
    assert protected_speech(speech, dialogue) == [(2.0, 3.0)]
    assert protected_speech(speech, []) == speech  # no labelled dialogue: keep all speech clear, as before


def _exclaiming_job(tmp_path):
    """A man exclaims over the whole clip (like the Miata reel): nothing he says carries the story."""
    words = [{"start": 1.7 + i * 0.5, "end": 2.1 + i * 0.5, "word": " wow"} for i in range(20)]  # 1.7 - 11.6 s
    said = [sentence(1.7, 6.7, "oh my god look at that car"), sentence(7.0, 11.6, "he's a race car driver")]
    return make_job(tmp_path, transcript(said, duration=13.0, words=words), scene__scene=SCENE)


def test_exclamations_are_talked_over_so_the_voice_never_goes_quiet(tmp_path):
    shouts = {"lines": [{"id": 1, "key": False}, {"id": 2, "key": False}]}
    lines = [_line(1, "フェラーリより？", "intro"), _line(2, "注目はこのマツダ。"), _line(3, "見られたい車と、"),
             _line(4, "走りたい車は違う。", "outro")]  # fmt: skip
    with fake_slots([{**PLAN, "content_type": "talking"}, *localized("やばい、あの車見て！", "レーサーだね！"), shouts,
                     _written(lines), joke(4), NOFACT, NOSHORT]) as (slots, fake):  # fmt: skip
        r = write_script(_exclaiming_job(tmp_path), slots, "ja")
    assert r["voiceover"] == "minimal" and len(r["lines"]) == 4  # was: the hook, then nothing until 11.8 s
    starts = [x["start"] for x in r["lines"]]
    assert starts[0] == 0.0 and all(b - a < 5.0 for a, b in zip(starts, starts[1:], strict=False))
    shown = sorted((c["start"], c["end"]) for c in [*r["captions"], *r["dialogue"]])  # the shouts only between lines
    assert all(a[1] <= b[0] + 1e-6 for a, b in zip(shown, shown[1:], strict=False))
    assert "(over their talk, which is turned down)" in fake.prompts()[4]
    assert not [w for w in r["warnings"] if "silent" in w]


def test_a_silent_stretch_of_our_voice_gets_a_repair_round(tmp_path):
    shouts = {"lines": [{"id": 1, "key": False}, {"id": 2, "key": False}]}
    sparse = [_line(1, "フェラーリより？", "intro"), _line(4, "走りたい車は違う。", "outro")]
    full = [*sparse[:1], _line(2, "注目はこのマツダ。"), _line(3, "見られたい車と、"), sparse[1]]
    with fake_slots(
        [PLAN, *localized("やばい", "レーサーだ"), shouts, _written(sparse), _written(full), joke(4), NOFACT]
    ) as (
        slots,
        fake,
    ):
        r = write_script(_exclaiming_job(tmp_path), slots, "ja")
    assert "our voice is silent from 0.9 to 9.6 s: write a line for slot 2" in fake.prompts()[5]
    assert len(r["lines"]) == 4


def test_joke_problems():
    from lss.brain.script import joke_problems

    texts = ["Christmas list?", "A BMW, a Twingo", "and you. Romantic!", "You lost to a car."]
    ok = {"setup": 1, "misdirection": 3, "payoff": 4, "payoff_tells_joke": True, "against": []}
    assert joke_problems(ok, texts, "j") == []
    assert joke_problems({**ok, "payoff": 0}, texts, "j") == ["no line is the payoff of the joke"]
    assert "out of order" in joke_problems({**ok, "misdirection": 4, "payoff": 2}, texts, "j")[0]
    (told,) = joke_problems({**ok, "payoff_tells_joke": False}, texts, "the car wins")
    assert "'You lost to a car.'" in told and told.endswith("the car wins")
    (against,) = joke_problems({**ok, "against": [3, 9]}, texts, "j")  # 9: no such line
    assert against.startswith("line 3 ('and you. Romantic!') contradicts")


def test_a_lost_joke_is_written_again(tmp_path):
    lost = [_line(1, "BMWよりツインゴ？", "intro"), _line(2, "結局は君が一番大切"), _line(3, "16Vが正解だよ", "outro")]
    kept = [
        _line(1, "一番欲しいものは？", "intro"),
        _line(2, "なんだ、ロマンチック…"),
        _line(3, "君、車に負けてる", "outro"),
    ]
    verdict = joke(3, payoff_tells_joke=False, against=[2], problem="line 2 says the person wins")
    with fake_slots([PLAN, _written(lost), verdict, _written(kept), JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    fix = fake.prompts()[3]
    assert "The joke got lost" in fix and "contradicts or undercuts the joke" in fix and PLAN["joke"] in fix
    assert "結局は君が一番大切" in fake.calls("/v1/chat/completions")[3]["messages"][2]["content"]  # its own reply
    assert "Change only line(s) 2, 3." in fix
    assert [x["text"] for x in r["lines"]] == [lost[0]["text"], kept[1]["text"], kept[2]["text"]]
    assert r["joke_check"]["fixed"] is True and r["joke_check"]["against"] == [2]
    assert r["checks"] == {"joke": "fixed", "fact": "passed"}
    assert [c["step"] for c in r["timings"]["llm"]] == [
        "plan", "write", "jokecheck", "jokefix", "jokecheck", "factcheck",
    ]  # fmt: skip


def test_a_failed_joke_fix_keeps_the_lines_with_a_warning(tmp_path):
    verdict = joke(3, payoff=0)
    with fake_slots([PLAN, _written(FULL_JA), verdict, "{bad", "{bad", NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert [x["text"] for x in r["lines"]] == [x["text"] for x in FULL_JA]
    assert any(w.startswith("the joke may be lost: no line is the payoff") for w in r["warnings"])
    assert "fixed" not in r["joke_check"]


def test_one_voice_line_needs_no_joke_check(tmp_path):
    job = make_job(tmp_path, transcript([], duration=3.0), scene__scene=SCENE)  # room for the hook only
    with fake_slots([PLAN, _written([FULL_JA[0]], captions=[]), NOFACT]) as (slots, _):
        r = write_script(job, slots, "ja")
    assert r["joke_check"] is None and len(r["lines"]) == 1


def test_weak_lines_proof_and_more_generic_praise_get_a_repair_round(tmp_path):
    from lss.brain.lang import generic_words, proof_words

    assert generic_words("このブルーのツインゴ、かっこいい", "ja") == ["かっこいい"]
    assert proof_words("16Vのエンブレムが正解の証拠だよ", "ja") == ["証拠"]
    assert proof_words("The badge proves it", "en") == ["proves"] and proof_words("improves", "en") == []
    weak = [*FULL_JA[:2], _line(3, "エンブレムが証拠だよ", "outro")]
    with fake_slots([PLAN, _written(weak), _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        write_script(_speechless_job(tmp_path), slots, "ja")
    assert "sells a detail as proof (証拠)" in fake.prompts()[2]
    write = fake.prompts()[1]
    assert 'never "proof"' in write and "setup (what we are led to expect), misdirection" in write
    assert "君、完全に車に負けてる。" in write  # the example story (another video)
    assert "かっこいい" in write  # in the list of generic praise


def test_the_fact_check_looks_for_claims_that_do_not_follow(tmp_path):
    with fake_slots([PLAN, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        write_script(_speechless_job(tmp_path), slots, "ja")
    assert "does not follow" in fake.prompts()[3]


# --- script v4 (owner 2026-12-16): our voice every 4 s, titles, our own take, the key detail -------------------------


def test_voice_deadline_and_silences():
    from lss.brain.layers import voice_deadline, voice_silences

    assert voice_deadline(2.0, []) == 6.0
    assert voice_deadline(2.0, [(5.0, 9.0)]) == 9.0  # a key line of 4 s is not cut into
    assert voice_deadline(2.0, [(5.0, 12.0)]) == 6.0  # 7 s of it is: longer than KEY_HOLD_SEC
    assert voice_silences([(0, 2), (5, 7)], [], 10.0) == []
    assert voice_silences([(0, 2), (7, 8)], [], 10.0) == [(2.0, 7.0)]
    assert voice_silences([(0, 2), (7, 8)], [(4.0, 8.0)], 10.0) == []  # the key line ends where our voice starts
    assert voice_silences([(0, 2), (7, 8)], [], 10.0, punch_at=7.0) == []  # a pause of 1 s before the punchline
    assert voice_silences([(0, 2), (8, 9)], [], 10.0, punch_at=8.0) == [(2.0, 8.0)]  # 2 s: too long a pause
    assert voice_silences([(0, 2)], [], 9.0) == [(2.0, 9.0)]  # the end of the clip counts
    assert voice_silences([], [], 9.0) == [(0.0, 9.0)]


def _silent(slots, speech, clip):
    from lss.brain.layers import merge_spans, voice_silences
    from lss.brain.script import SPEECH_PAD_SEC, voice_end

    voice = [(s, voice_end((s, e))) for s, e in slots]
    return voice_silences(voice, merge_spans(speech, SPEECH_PAD_SEC), clip)


def test_v3_samples_get_a_slot_where_the_voice_went_quiet():
    """Speech that matters, as in the v3 sample jobs (clip time). v3 planned no slot between 7.7 and 12.3 s (UNO) and
    between 6.1 and 14.9 s (balloons): too short a pause, or key dialogue that ran for 8.8 s."""
    uno = [(7.86, 8.32), (8.32, 8.68), (10.34, 11.2), (11.2, 12.12)]
    slots = voice_slots(uno, 14.025, "full")
    assert (8.88, 10.14) in slots and _silent(slots, uno, 14.025) == []  # the 1.3 s pause between his lines
    balloons = [(6.34, 7.4), (7.4, 8.46), (9.02, 10.2), (10.92, 12.5), (12.5, 14.72)]
    slots = voice_slots(balloons, 23.034, "full")
    carved = [s for s in slots if 6.3 < s[0] < 14.7]
    assert carved == [(8.46, 10.46)]  # over the dialogue, from the end of a word
    assert _silent(slots, balloons, 23.034) == []
    miata = [(7.76, 9.7), (9.7, 11.64)]  # a key line of 3.9 s in a talking video: kept clear
    assert voice_slots(miata, 13.1, "minimal")[1:] == [(2.65, 7.56), (11.84, 15.84)]


def test_a_talking_video_is_not_talked_over_to_fill_a_silence():
    assert voice_slots([(0, 17.5)], 17.5, "minimal") == [(0.0, 2.5), (17.7, 20.5)]
    # A short free moment still gets a short line.
    assert (8.7, 9.8) in voice_slots([(0, 8.5), (10.0, 17.5)], 17.5, "minimal")


def test_align_lines_starts_a_short_line_later_in_its_slot():
    from lss.brain.script import align_lines

    lines = [{"start": 0.0, "end": 2.5, "text": "クリスマスに一番欲しいものは", "kind": "intro"},  # 14 chars: 1.8 s
             {"start": 2.65, "end": 7.5, "text": "これは逆", "kind": "comment"},  # 4 chars: 0.5 s, then 6.8 s quiet
             {"start": 10.0, "end": 12.0, "text": "飼い主だ", "kind": "outro"}]  # fmt: skip
    got = align_lines(lines, [], "ja", 7.6)
    assert got[1]["start"] == pytest.approx(14 / 7.6 + 4, abs=0.01)  # as late as the silence before it allows
    assert align_lines([{**lines[0], "text": "見て"}, *lines[1:]], [], "ja", 7.6)[1]["start"] == pytest.approx(
        2 / 7.6 + 4, abs=0.01
    )
    assert got[0] == lines[0] and got[2] == lines[2] and lines[1]["start"] == 2.65  # a copy
    assert align_lines(lines[:2], [], "ja", 7.6) == lines[:2]  # the last line stays where it is


def test_joke_problems_v4():
    from lss.brain.script import joke_problems

    texts = ["Christmas list?", "A BMW, a Twingo", "and you. Romantic!", "You lost to a car."]
    ok = {"setup": 2, "misdirection": 3, "payoff": 4, "payoff_tells_joke": True, "payoff_keeps_detail": True,
          "against": [], "angle_line": 4, "restates": [2], "title_spoils": False,
          "title_frames_joke": True}  # fmt: skip
    assert joke_problems(ok, texts, "j", "the big YOU") == []  # the setup may describe
    found = joke_problems(
        {**ok, "angle_line": 0, "restates": [2, 3], "title_spoils": True, "title_frames_joke": False,
         "payoff_keeps_detail": False}, texts, "you vs the car", "the big YOU",
    )  # fmt: skip
    assert any("lost the funniest detail viewers point out: the big YOU" in x for x in found)
    assert any(x.startswith("no line adds our own take") for x in found)
    assert [x[:7] for x in found if "only describes" in x] == ["line 3 "]
    assert any("give the payoff away" in x for x in found) and any(x.endswith("(you vs the car)") for x in found)
    assert joke_problems({**ok, "payoff_keeps_detail": False}, texts, "j", "") == []  # no detail to keep


def test_a_silence_left_by_the_writer_is_filled_with_one_short_call(tmp_path):
    sparse = [_line(1, "猫がバカだって？", "intro"), _line(3, "悪いのは飼い主！", "outro")]  # nothing in slot 2
    filled = {"lines": [{"slot": 2, "text": "蓋の向き、逆じゃない？"}]}
    with fake_slots([PLAN, _written(sparse), _written(sparse), filled, JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "our voice is silent from" in fake.prompts()[2] and "write a line for slot 2" in fake.prompts()[2]
    fill = fake.prompts()[3]
    assert fill.startswith("Our voice-over goes silent") and "[slot 2: write this line, at most" in fill
    assert "- 0.0 s: 猫がバカだって？" in fill and PLAN["joke"] in fill
    assert [x["text"] for x in r["lines"]] == ["猫がバカだって？", "蓋の向き、逆じゃない？", "悪いのは飼い主！"]
    assert [c["step"] for c in r["timings"]["llm"]] == ["plan", "write", "write", "gapfill", "jokecheck", "factcheck"]
    assert not [w for w in r["warnings"] if "silent" in w]


def test_a_failed_gap_fill_is_a_warning(tmp_path):
    sparse = [_line(1, "猫がバカだって？", "intro"), _line(3, "悪いのは飼い主！", "outro")]
    with fake_slots([PLAN, _written(sparse), _written(sparse), "{bad", "{bad", joke(2), NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert len(r["lines"]) == 2
    assert any(w.startswith("silent stretches left unfilled") for w in r["warnings"])
    assert any(w.startswith("our voice is silent from") for w in r["warnings"])


def test_key_detail_titles_and_our_own_take_reach_the_model(tmp_path):
    plan = {**PLAN, "key_detail": "the lid upside down"}
    spoiler = joke(3, title_spoils=True, restates=[2], angle_line=0)
    fixed = _written(FULL_JA, hook_title_1="バカなのは", hook_title_2="どっち？")
    with fake_slots([plan, _written(FULL_JA), spoiler, fixed, JOKE, NOFACT]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    plan_prompt, write_prompt, joke_prompt, fix, _, fact = fake.prompts()
    assert "key_detail" in plan_prompt and "overstated" in plan_prompt
    assert "Funniest detail (the payoff keeps it): the lid upside down" in write_prompt
    assert "Never give the payoff or the reveal away" in write_prompt and "our own take" in write_prompt
    assert "Funniest detail viewers point out: the lid upside down" in joke_prompt
    assert "give the payoff away" in fix and "only describes what viewers already see" in fix
    assert "no line adds our own take" in fix and "and the titles" in fix
    assert "overstated claim" in fact and "colour-blind" in fact
    assert r["hook_title"] == ["バカなのは", "どっち？"] and r["key_detail"] == "the lid upside down"
    assert r["joke_check"]["fixed"] is True and r["joke_check"]["title_spoils"] is True


def test_the_script_reads_15_comments_and_the_moments_between_frames(tmp_path):
    from lss.brain.job import context_text, top_comments

    comments = [{"text": f"comment {i}", "likes": 100 - i} for i in range(20)] + [{"text": "", "likes": 5}]
    scene = {**SCENE, "frames": [{**SCENE["frames"][0], "then": "it tips the box over"}]}
    job = make_job(tmp_path, transcript([], duration=12.0), scene__scene=scene, comments=comments)
    assert "[GIF reaction]" in context_text({}, top_comments(job, limit=25))
    with fake_slots([PLAN, _written(FULL_JA), JOKE, NOFACT]) as (slots, fake):
        write_script(job, slots, "ja")
    plan_prompt, _, joke_prompt, _ = fake.prompts()
    assert "C15 [86 likes] comment 14" in plan_prompt and "C16" not in plan_prompt
    assert "a kitten sits in a box Then: it tips the box over" in plan_prompt + joke_prompt


def test_hard_words_in_our_texts_are_made_simple(tmp_path):
    """Issue #50: for teens and 20s, rare kanji and long compounds in our own texts are rewritten; one that stays is
    no error."""
    hard = _written([_line(1, "想定外展開！", "intro"), *FULL_JA[1:]])
    with fake_slots([PLAN, hard, JOKE, NOFACT, {"lines": [{"id": 1, "text": "まさかの展開！"}]}]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["lines"][0]["text"] == "まさかの展開！" and r["warnings"] == []
    assert "simpler words for: 想定外展開" in fake.prompts()[4] and "teenager" in fake.prompts()[4]
    with fake_slots([PLAN, hard, JOKE, NOFACT, {"lines": [{"id": 1, "text": "想定外展開！"}]}]) as (slots, _):
        r = write_script(_speechless_job(tmp_path / "again"), slots, "ja")
    assert r["lines"][0]["text"] == "想定外展開！" and r["warnings"] == []


def test_narrator_style_asks_for_simple_words_for_young_viewers():
    from lss.brain.lang import language

    for code in ("ja", "en"):
        assert "teens" in language(code).style and "middle-schooler" in language(code).style
    assert "只剩" in language("ja").style


def test_the_render_gets_everything_to_schedule(tmp_path):
    """The script's draft layering trims what collides; the render places all of it again with the recorded voice."""
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE)
    with fake_slots([PLAN, *LOC, DIALOGUE, _written(FULL_JA), JOKE, NOFACT, NOSHORT]) as (slots, _):
        r = write_script(job, slots, "ja")
    said = r["unplaced"]["dialogue"]
    assert [x["text"] for x in said] == ["どうも、相席いいですか"] and said[0]["start"] == 1.0
    assert {c["kind"] for c in r["unplaced"]["captions"]} <= {"inner_voice", "reaction", "emphasis"}


def test_the_final_lines_are_judged_again_after_the_fit(tmp_path):
    """Review 2026-12-16: the lines the fit shortened or dropped are what the viewer hears."""
    from lss.brain import recheck_script

    job = _speechless_job(tmp_path)
    with fake_slots([PLAN, _written(FULL_JA), JOKE, NOFACT]) as (slots, _):
        r = write_script(job, slots, "ja")
    path = job / "narration" / "script.json"
    with fake_slots([]) as (slots, fake):
        assert recheck_script(job, slots, [0, 1, 2]) == [] and not fake.prompts()  # nothing changed

    def shorten_line(i, text):
        script = json.loads(path.read_text(encoding="utf-8"))
        script["lines"][i]["text"] = text
        path.write_text(json.dumps(script, ensure_ascii=False), encoding="utf-8")

    shorten_line(2, "飼い主！")
    r = json.loads(path.read_text(encoding="utf-8"))
    flagged = {"flagged": [{"id": 1, "problem": "overstated", "fix": "別の言い方"}]}
    with fake_slots([joke(2, payoff=0), flagged]) as (slots, fake):
        warnings = recheck_script(job, slots, [0, 2])  # the fit dropped the middle line
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["checks"] == {"joke": "failed", "fact": "failed"}
    assert r["lines"][1]["text"] not in fake.prompts()[0].split("Lines:")[1].split("Titles:")[0]
    assert any("no line is the payoff" in w for w in warnings) and any("unsure claim" in w for w in warnings)
    assert saved["hook_title"] == r["hook_title"] and saved["lines"] == r["lines"]  # reported, not rewritten
    assert "1. 飼い主！" in fake.prompts()[1] and "猫がバカだって？" not in fake.prompts()[1]  # passed: not again

    shorten_line(0, "バカ？")

    with fake_slots(["{bad"] * 4) as (slots, _):
        recheck_script(job, slots, [0, 1])
    assert json.loads(path.read_text(encoding="utf-8"))["checks"] == {"joke": "unverified", "fact": "unverified"}


# --- keep fixing until the checks pass (review of build f4f2fb5) --------------------------------------------------


def test_the_joke_check_rewrites_up_to_three_times_then_fails(tmp_path):
    lost = joke(3, payoff_tells_joke=False)
    rounds = [r for i in range(3) for r in (_written([*FULL_JA[:2], _line(3, f"オチ{i}", "outro")]), lost)]
    with fake_slots([PLAN, _written(FULL_JA), lost, *rounds, NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["checks"]["joke"] == "failed" and r["joke_check"]["rounds"] == 3
    assert [c["step"] for c in r["timings"]["llm"]].count("jokefix") == 3
    assert any(w.startswith("the joke may be lost") for w in r["warnings"])


def test_the_second_rewrite_of_a_joke_can_pass(tmp_path):
    lost = joke(3, payoff_tells_joke=False)
    better = _written([*FULL_JA[:2], _line(3, "蓋を逆にした人の勝ち", "outro")])
    with fake_slots([PLAN, _written(FULL_JA), lost, _written(FULL_JA), lost, better, JOKE, NOFACT]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["checks"]["joke"] == "fixed" and r["lines"][2]["text"] == "蓋を逆にした人の勝ち"


def test_a_fact_fix_must_keep_the_writers_rules(tmp_path):
    praise = {"flagged": [{"id": 6, "problem": "unproven", "fix": "すごくかっこいいよね"}]}
    again = {"lines": [{"id": 1, "text": "蓋を見て。"}]}
    with fake_slots([PLAN, _written(FULL_JA), JOKE, praise, again, NOFACT, JOKE]) as (slots, fake):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert "generic praise" in fake.prompts()[4]
    assert r["lines"][1]["text"] == "蓋を見て。" and r["checks"]["fact"] == "fixed"


def test_a_claim_still_flagged_after_three_rounds_is_dropped_and_fails(tmp_path):
    def flag(n, fix):
        return {"flagged": [{"id": n, "problem": "unsure", "fix": fix}]}

    # Round 1 flags line 2 (id 6 of the titles and lines); the later rounds see only the new text (id 1).
    facts = [flag(6, "言い方その一"), flag(1, "言い方その二"), flag(1, "言い方その三"), flag(1, "言い方その四")]
    with fake_slots([PLAN, _written(FULL_JA), JOKE, *facts, joke(2)]) as (slots, _):
        r = write_script(_speechless_job(tmp_path), slots, "ja")
    assert r["checks"]["fact"] == "failed" and len(r["lines"]) == 2
    assert not any("言い方" in x["text"] for x in r["lines"])


def test_long_dialogue_gets_a_shorter_version_for_the_schedule(tmp_path):
    job = make_job(tmp_path, transcript([sentence(1, 2, "hey")], duration=12), scene__scene=SCENE)
    short = {"lines": [{"id": 0, "text": "相席いい？"}]}
    with fake_slots([PLAN, *LOC, DIALOGUE, _written(FULL_JA), JOKE, NOFACT, short]) as (slots, fake):
        r = write_script(job, slots, "ja")
    request = json.loads(fake.prompts()[-1])
    assert "max_chars" not in request
    assert request["lines"] == [{"id": 0, "source": "hey", "translation": "どうも、相席いいですか"}]
    assert r["unplaced"]["dialogue"][0]["text"] == "どうも、相席いいですか"
    assert r["unplaced"]["dialogue"][0]["short"] == "相席いい？"


@pytest.mark.parametrize(("slot", "at", "kind"), [(1, "start", "intro"), (2, "end", "outro")])
def test_once_writer_chooses_one_edge_and_checks_its_line(tmp_path, slot, at, kind):
    job = _speechless_job(tmp_path, classify__class_snapshot={"effective": {"voiceover": "once"}})
    line = "これ、飼い主の試験？"
    reply = _written([_line(slot, line, kind)], captions=[])
    with fake_slots([PLAN, reply, joke(1), NOFACT]) as (slots, fake):
        result = write_script(job, slots, "ja")
        prompt = fake.prompts()[1]
    assert "exactly one" in prompt.lower() and "every 4 s" not in prompt
    assert result["voiceover_at"] == at and result["voiceover"] == "once"
    assert result["checks"] == {"joke": "passed", "fact": "passed"}
    assert result["judged"] == [line] and not result["warnings"]
    (only,) = result["lines"]
    assert only["kind"] == kind and only["text"] == line
    assert only["start"] == 0 if slot == 1 else only["end"] == 12 and only["start"] >= 9
    assert {c["kind"] for c in result["captions"]} == {"narration"}
    assert result["unplaced"]["captions"] == []


def test_once_rewrites_even_a_setup_that_just_describes_the_picture(tmp_path):
    job = _speechless_job(tmp_path)
    bad = _written([_line(1, "猫がいる", "intro")], captions=[])
    good = _written([_line(2, "飼い主が落第！", "outro")], captions=[])
    with fake_slots([PLAN, bad, joke(1, restates=[1]), good, joke(1), NOFACT]) as (slots, _):
        result = write_script(job, slots, "ja", voiceover="once")
    assert result["voiceover_at"] == "end" and result["checks"]["joke"] == "fixed"
    assert result["lines"][0]["text"] == "飼い主が落第！"


def test_once_keeps_the_only_line_when_no_fact_fix_works(tmp_path):
    job = _speechless_job(tmp_path)
    line = "この家、猫の方が賢い"
    reply = _written([_line(2, line, "outro")], captions=[])
    flag = {"flagged": [{"id": 5, "problem": "not shown", "fix": ""}]}  # four titles come first
    again = {"lines": [{"id": 1, "text": line}]}  # the second try repeats it
    with fake_slots([PLAN, reply, joke(1), flag, again]) as (slots, fake):
        result = write_script(job, slots, "ja", voiceover="once")
        prompts = fake.prompts()
    assert "[voice, end, max 16 chars] " + line in prompts[3] and "entire commentary" in prompts[3]
    assert "previous fix failed" in prompts[4].lower()
    assert [x["text"] for x in result["lines"]] == [line] and result["checks"]["fact"] == "failed"
    assert any("only commentary line" in w for w in result["warnings"])


def test_once_title_rewrite_leaves_the_line(tmp_path):
    job = _speechless_job(tmp_path)
    first = _written([_line(2, "飼い主が落第！", "outro")], captions=[])
    second = {**_written([_line(1, "別の一言", "intro")], captions=[]), "title": "賢いのはどっち？"}
    with fake_slots([PLAN, first, joke(1, title_spoils=True), second, joke(1), NOFACT]) as (slots, fake):
        result = write_script(job, slots, "ja", voiceover="once")
        assert "Revise the previous JSON" in fake.prompts()[3]
    assert [x["text"] for x in result["lines"]] == ["飼い主が落第！"] and result["voiceover_at"] == "end"
    assert result["title"] == "賢いのはどっち？" and result["checks"]["joke"] == "fixed"
