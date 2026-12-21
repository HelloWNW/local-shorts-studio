# ruff: noqa: F811
"""Release blockers 2 to 5 of the restoration re-review, with the examples as written there."""

from __future__ import annotations

import json

import pytest

from lss.subs.burned import live, needs_translation, plan, reconcile_runs, versions
from lss.subs.restore import _speech_reconstruction, pair, restore, sentences_in_clip, speech_restore
from lss.subs.stage import print_run_plan, run_subs
from test_restore import Chat, transcript, views
from test_restore import block as row_block
from test_speech_place import POV, Fake, block
from test_subs_stage import job as stage_job

SILENT = {"speechless": True, "duration_sec": 8.0, "words": [], "cues": []}


def stateful(*texts, sec=2.0):
    states = [{"t": n * sec, "text": t} for n, t in enumerate(texts)]
    return block(texts[0], POV, start=0.0, end=sec * len(texts), id=7, states=states)


def test_2_two_touching_states_with_one_reading_are_live():
    [entry] = plan({"blocks": [stateful("hello", "hello")]}, "ja")
    [run] = print_run_plan([entry], {}, 3.0, 8.0)
    assert (run["covered_ms"], run["eligible"]) == (4000, True)
    assert all(live(entry))
    entry.update(min_sec=3.0, clip_end=8.0)
    assert all(live(entry))


def test_2_the_stage_asks_once_for_the_touching_states_and_draws_all_4_seconds(tmp_path):
    root = stage_job(tmp_path, SILENT, **{"ocr/ocr": {"blocks": [stateful("hello", "hello")]}})
    translator = Fake()
    result = run_subs(root, "ja", translator=translator)
    assert [u.text for u in translator.units] == ["hello"]
    [e] = result["burned_in"]
    assert e["action"] == "translate" and (e["start"], e["end"]) == (0.0, 4.0)


def test_2_rival_readings_do_not_add_up_to_pass_the_gate():
    [entry] = plan({"blocks": [stateful("hello", "goodbye")]}, "ja")
    entry.update(min_sec=3.0, clip_end=8.0)
    assert live(entry) == [False, False]


TIMED = [("I", 0.0, 0.2), (" never", 0.2, 0.4), (" go", 0.4, 0.6), (" now", 0.6, 0.8)]


def words_of(timed):
    return [{"word": w, "start": a, "end": b} for w, a, b in timed]


def test_3_a_word_cited_out_of_its_timed_order_is_refused():
    assert _speech_reconstruction("I go now", "I go never now", words_of(TIMED), [1])
    assert _speech_reconstruction("I go now", "I never go now", words_of(TIMED), [1]) is None


def test_3_refused_even_when_the_word_times_overlap():
    loose = [("I", 0.0, 0.5), (" never", 0.1, 0.7), (" go", 0.2, 0.6), (" now", 0.3, 0.8)]
    assert _speech_reconstruction("I go now", "I go never now", words_of(loose), [1])


def two_sentences():
    t = transcript(
        [("S1", [("hello", 0.0, 0.2), (" world", 0.2, 0.4)]), ("S2", [("good", 1.0, 1.2), (" day", 1.2, 1.4)])]
    )
    return sentences_in_clip(t, 0, 20)


def row(ident, text):
    return {"id": ident, "text": text, "inserted_word_indices": []}


def test_4_a_missing_second_id_and_a_failed_retry_keep_the_first_restoration():
    chat = Chat({"rows": [row(0, "Hello world.")]}, RuntimeError("down"))
    got = speech_restore(two_sentences(), chat)
    assert (got.rows[0].text, got.rows[0].status) == ("Hello world.", "restored")
    assert (got.rows[1].text, got.rows[1].status) == ("good day", "heard")
    assert got.rows[1].reason == "speech_validation_failed" and got.status == "partial"


def test_4_a_duplicate_id_invalidates_only_that_id():
    chat = Chat({"rows": [row(0, "Hello world."), row(1, "good day"), row(1, "good day")]}, RuntimeError("down"))
    got = speech_restore(two_sentences(), chat)
    assert got.rows[0].text == "Hello world." and got.rows[1].status == "heard"
    assert got.status == "partial"


def test_5_an_entry_wholly_outside_the_clip_is_skipped():
    entries = plan({"blocks": [block("hello", POV, start=10.0, end=14.0, id=4)]}, "ja")
    assert print_run_plan(entries, {}, 3.0, 8.0) == []
    entries[0].update(min_sec=3.0, clip_end=8.0)
    assert live(entries[0]) == [False]


def test_5_the_stage_finishes_with_a_text_wholly_outside_the_clip(tmp_path):
    ocr = {"blocks": [block("hello", POV, start=30.0, end=34.0, id=4)]}
    root = stage_job(tmp_path, SILENT, **{"ocr/ocr": ocr})
    result = run_subs(root, "ja", translator=Fake())
    assert [e["action"] for e in result["burned_in"]] == ["keep"]


# ---------- Astra's round 2 review: "Must fix" 1 to 9, with its examples ----------


def two_sec_states(ident, *texts, at=0.0):
    states = [{"t": at + n * 2.0, "text": t} for n, t in enumerate(texts)]
    return block(texts[0], POV, start=at, end=at + 2.0 * len(texts), id=ident, states=states)


def requests(tmp_path, blocks, lang="ja"):
    translator = Fake()
    result = run_subs(stage_job(tmp_path, SILENT, **{"ocr/ocr": {"blocks": blocks}}), lang, translator=translator)
    drawn = [(e["source_text"], e["start"], e["end"]) for e in result["burned_in"] if e["action"] == "translate"]
    return [u.text for u in translator.units], drawn


def test_r1_a_reading_that_crosses_two_entries_is_one_translation(tmp_path):
    blocks = [two_sec_states(1, "goodbye", "hello"), block("hello", POV, start=4.0, end=6.0, id=2)]
    assert requests(tmp_path, blocks) == (["hello"], [("hello", 2.0, 6.0)])


def test_r1_touching_states_of_one_reading_are_asked_once(tmp_path):
    translator = Fake()
    ocr = {"blocks": [two_sec_states(1, "hello", "hello", "goodbye")]}
    result = run_subs(stage_job(tmp_path, SILENT, **{"ocr/ocr": ocr}), "ja", translator=translator)
    assert [u.text for u in translator.units] == ["hello"]
    [entry] = result["burned_in"]
    shown = [(a, b, src) for (a, b, src, _), ok in zip(versions(entry), live(entry), strict=True) if ok]
    assert shown == [(0.0, 4.0, "hello")]


def test_r2_a_gap_of_one_millisecond_splits_the_runs(tmp_path):
    blocks = [block("hello", POV, start=0.0, end=1.5, id=1), block("hello", POV, start=1.501, end=3.001, id=2)]
    assert not needs_translation({"blocks": blocks}, "ja")
    assert requests(tmp_path, blocks) == ([], [])


def test_r3_a_decoration_seen_once_is_another_reading():
    blocks = [block("Chapter", POV, start=0.0, end=2.0, id=1), block("①Chapter2", POV, start=2.0, end=4.0, id=2)]
    assert [r["text"] for r in reconcile_runs(blocks)] == ["Chapter", "①Chapter2"]


def test_r3_the_longest_shown_reading_wins_over_a_recurring_decoration():
    spans = [("①Chapter2", 0.0, 1.0), ("Chapter", 1.0, 6.0), ("①Chapter2", 6.0, 7.0)]
    blocks = [block(t, POV, start=a, end=b, id=n) for n, (t, a, b) in enumerate(spans)]
    assert [(r["text"], r["start"], r["end"]) for r in reconcile_runs(blocks)] == [("Chapter", 0.0, 7.0)]


def test_r4_the_slot_check_reads_the_states_as_the_stage_does(tmp_path):
    title = two_sec_states(1, "こんにちは", "hello")
    title["end"] = 6.0
    assert needs_translation({"blocks": [title]}, "ja")
    assert requests(tmp_path, [title])[0] == ["hello"]


def test_r5_a_lost_decimal_point_is_refused():
    assert _speech_reconstruction("価格は3.14円", "価格は314円", [], [])
    assert _speech_reconstruction("価格は3.14円", "価格は3.14円。", [], []) is None


def test_r6_two_possible_left_anchors_are_refused():
    timed = words_of([("I", 0.0, 0.2), (" I", 0.2, 0.4), (" really", 0.4, 0.6), (" go", 0.6, 0.8)])
    assert _speech_reconstruction("I go", "I really go", timed, [2])


def two_claimed():
    sents = sentences_in_clip(transcript([("S1", [("hello", 0.0, 0.4)]), ("S1", [("world", 1.0, 1.4)])]), 0, 20)
    printed = views([row_block(0, "hello", 0.0, 0.4), row_block(1, "world", 1.0, 1.4)])
    claims = pair(sents, printed)
    assert claims.get(0) and claims.get(1)
    return sents, claims


def said(ident, text):
    return {"id": ident, "text": text, "fixes": []}


def sent_ids(call):
    content = call[0][1]["content"]
    payload, _ = json.JSONDecoder().raw_decode(content[content.index("{") :])
    return [r["id"] for r in payload["sentences"]]


def test_r7_a_valid_paired_row_survives_a_failed_retry():
    sents, claims = two_claimed()
    chat = Chat({"sentences": [said(0, "Hello!")]}, RuntimeError("down"))
    got = restore(sents, claims, chat)
    assert (got.rows[0].text, got.rows[1].text, got.status) == ("Hello!", "world", "partial")


def test_r8_the_paired_retry_sends_the_whole_batch_and_keeps_accepted_rows():
    sents, claims = two_claimed()
    chat = Chat(
        {"sentences": [said(0, "Hello!"), said(1, "invented")]},
        {"sentences": [said(0, "HELLO"), said(1, "World.")]},
    )
    got = restore(sents, claims, chat)
    assert [sent_ids(c) for c in chat.calls] == [[0, 1], [0, 1]]
    assert (got.rows[0].text, got.rows[1].text, got.status) == ("Hello!", "World.", "ok")


def test_r8_a_mixed_clip_sends_all_sentences_to_the_paired_pass(tmp_path):
    speech = transcript([("S1", [("hello", 0.0, 0.8)]), ("S1", [("world", 1.0, 1.8)])])
    ocr = {"blocks": [block("hello", POV, start=0.0, end=0.8, kind="subtitle", id=50)]}
    chat = Chat(
        {"sentences": [said(0, "hello"), said(1, "other")]},
        {"rows": [{"id": 1, "text": "world", "inserted_word_indices": []}]},
    )
    result = run_subs(stage_job(tmp_path, speech, **{"ocr/ocr": ocr}), "en", chat=chat, translator=Fake())
    assert sent_ids(chat.calls[0]) == [0, 1]
    assert [r["text"] for r in result["restore"]["rows"]] == ["hello", "world"]
    assert result["restore"]["status"] == "ok"


def test_r9_cue_only_speech_keeps_its_text_and_skips_the_speech_pass(tmp_path):
    cue_only = {
        "language": "en",
        "duration_sec": 2.0,
        "words": [{"word": "hello", "start": 0.0, "end": 0.8}],
        "cues": [{"start": 0.0, "end": 0.8, "text": "hello"}],
    }
    chat, translator = Chat({"rows": [{"id": 0, "text": "Hello!", "inserted_word_indices": []}]}), Fake()
    run_subs(stage_job(tmp_path, cue_only, **{"ocr/ocr": {"blocks": []}}), "ja", chat=chat, translator=translator)
    assert chat.calls == [] and [u.text for u in translator.units] == ["hello"]


# ---------- Astra's round 3 ----------


def korean_reads(first, middle):
    spans = [(first, 0.0, 2.0), (middle, 2.0, 2.8), (first, 2.8, 4.8)]
    return [block(t, POV, start=a, end=b, kind="subtitle", id=n, script="Kore") for n, (t, a, b) in enumerate(spans)]


@pytest.mark.parametrize(
    "first,middle",
    [
        ("민수 선수", "지훈 선수"),
        ("선수 민수", "선수 지훈"),
        ("우리팀 민수", "우리팀 지훈"),
        ("우리팀 민수", "우리팀 지훈이"),
    ],
)
def test_s1_a_complete_rival_reading_sharing_a_word_stays_apart(tmp_path, first, middle):
    blocks = korean_reads(first, middle)
    assert [r["text"] for r in reconcile_runs(blocks)] == [first, middle, first]
    assert not needs_translation({"blocks": blocks}, "ja")
    assert requests(tmp_path, blocks) == ([], [])


@pytest.mark.parametrize("damaged", ["뭐야나예빠집", "뭐야나예", "이뭐야나예며"])
def test_s1_the_damaged_reads_of_reel_02_still_join(damaged):
    [run] = reconcile_runs(korean_reads("뭐야나예뻐짐?", damaged))
    assert (run["text"], run["start"], run["end"]) == ("뭐야나예뻐짐?", 0.0, 4.8)


@pytest.mark.parametrize(
    "heard,text",
    [("일주일에 2, 3번", "일주일에 23번"), ("It’s .5 liters", "It’s 5 liters"), ("量は.5です", "量は5です")],
)
def test_s2_numeric_boundaries_and_leading_points_are_kept(heard, text):
    assert _speech_reconstruction(heard, text, [], [])


@pytest.mark.parametrize(
    "heard,text",
    [
        ("일주일에 2, 3번", "일주일에 2 3번."),
        ("It’s .5 liters", "It’s .5 liters."),
        ("価格は3.14円", "価格は、3.14円。"),
        ("hello, world", "hello world!"),
        ("答えは5.", "答えは5"),
    ],
)
def test_s2_plain_sentence_punctuation_may_differ(heard, text):
    assert _speech_reconstruction(heard, text, [], []) is None


def test_s3_the_audit_record_keeps_every_state_of_a_run(tmp_path):
    ocr = {"blocks": [two_sec_states(1, "hello", "hello", "goodbye")]}
    result = run_subs(stage_job(tmp_path, SILENT, **{"ocr/ocr": ocr}), "ja", translator=Fake())
    run = result["restore"]["print_runs"][0]
    assert run["member_state_keys"] == ["1@0", "1@2000"] and run["raw_readings"] == ["hello", "hello"]
    assert not any(k.startswith("_") for e in result["burned_in"] for k in e)


def test_s3_a_split_piece_keeps_every_state_of_its_run(tmp_path):
    blocks = [two_sec_states(1, "goodbye", "hello", "hello"), block("hello", POV, start=6.0, end=8.0, id=2)]
    result = run_subs(stage_job(tmp_path, SILENT, **{"ocr/ocr": {"blocks": blocks}}), "ja", translator=Fake())
    run = next(r for r in result["restore"]["print_runs"] if r["selected_text"] == "hello")
    assert run["member_state_keys"] == ["1@2000", "1@4000", "2@6000"]
