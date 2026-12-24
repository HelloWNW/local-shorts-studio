"""Restoring the spoken sentence and placing its translation (lss.subs.restore, lss.subs.anchor), docs/restore.md."""

import json
import os
from pathlib import Path

import pytest

from lss.subs.anchor import place_sentences, worth_translating
from lss.subs.burned import needs_translation, plan, reconcile_runs
from lss.subs.place import group_captions
from lss.subs.restore import (
    SYSTEM,
    USER,
    Row,
    _speech_reconstruction,
    pair,
    restore,
    sentences_in_clip,
    speech_restore,
    validate_row,
    views_of,
)


def word(w, a, b, p=0.9):
    return {"word": w, "start": a, "end": b, "probability": p}


def transcript(sentences):
    """sentences: [(voice, [(word, start, end)])] -> a transcript dict."""
    words, sents = [], []
    for i, (voice, ws) in enumerate(sentences):
        a = len(words)
        words += [word(w, s, e) for w, s, e in ws]
        sents.append({"id": i, "voice": voice, "words": [a, len(words)], "language": "en"})
    return {"language": "en", "words": words, "sentences": sents, "cues": [], "duration_sec": 20.0}


def block(i, text, a, b, box=(0.3, 0.6, 0.7, 0.65), kind="subtitle"):
    return {"id": i, "start": a, "end": b, "text": text, "kind": kind, "box": list(box), "lines": 1, "script": "Latn",
            "frames": [{"t": a, "box": list(box)}]}  # fmt: skip


def test_restore_rejects_a_lost_repetition_even_when_print_contains_the_word():
    row, reason = validate_row(
        {"id": 0, "text": "shits as it hits", "fixes": []},
        "shits shits as it hits",
        [{"id": 1, "text": "shits as it hits"}],
    )
    assert row is None and reason == "dropped: shits"


def test_restore_rejects_reordered_heard_words():
    row, reason = validate_row(
        {"id": 0, "text": "second first", "fixes": []}, "first second", [{"id": 1, "text": "first second"}]
    )
    assert row is None and reason == "heard words out of order"


def test_sentence_restore_uses_the_reviewed_prompt_contract():
    assert SYSTEM.startswith("Restore each sentence from the supplied text and timing data.")
    assert "Start with heard." in SYSTEM
    assert "Use printed wording only when timing and surrounding words clearly support" in SYSTEM
    assert 'winner: "asr" or "ocr"' in SYSTEM
    assert USER == "Restore every sentence in this batch.\n{video}"
    assert "stuffing his face" not in SYSTEM


def test_validator_accepts_supported_snuffing_to_stuffing_ocr_correction():
    fix = {"asr": "snuffing", "ocr": "stuffing", "lines": [5], "winner": "ocr"}
    row, reason = validate_row(
        {"id": 0, "text": "stuffing his face", "fixes": [fix]},
        "snuffing his face",
        [{"id": 5, "text": "stuffing his face"}],
    )
    assert reason is None and row is not None and row.text == "stuffing his face"
    row, reason = validate_row(
        {"id": 0, "text": "stuffing his face", "fixes": []},
        "snuffing his face",
        [{"id": 5, "text": "stuffing his face"}],
    )
    assert row is None and reason == "dropped: snuffing"


def test_shared_unspaced_caption_is_partitioned_by_token_offsets():
    from lss.subs.restore import Sentence

    sents = [
        Sentence(0, 0, 1, "こんにちは", "ja", "S1", [{"word": "こんにちは", "start": 0, "end": 1}]),
        Sentence(1, 0.5, 1.5, "ありがとう", "ja", "S2", [{"word": "ありがとう", "start": 0.5, "end": 1.5}]),
    ]
    claims = pair(sents, views([block(0, "こんにちはありがとう", 0, 2)]))
    assert [claims[i][0].text for i in (0, 1)] == ["こんにちは", "ありがとう"]
    assert all(claims[i][0].case14 for i in (0, 1))


def views(blocks):
    return views_of(group_captions(plan({"blocks": blocks}, "", "en")))


class Chat:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, messages, **kw):
        self.calls.append((messages, kw))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return type("R", (), {"json": lambda self_: a})()


WORDS = [("Does", 0.0, 0.26), (" height", 0.26, 0.42), (" matter", 0.42, 0.7), (" in", 0.7, 0.78), (" a", 0.78, 0.88),
         (" man?", 0.88, 1.04)]  # fmt: skip
WORD_BY_WORD = [block(0, "does", 0.0, 0.18), block(1, "height", 0.2, 0.38, (0.3, 0.6, 0.6, 0.66)),
                block(2, "matter", 0.38, 0.58), block(3, "feminin", 0.58, 0.67), block(4, "feminisi", 0.67, 0.75),
                block(5, "femiman", 0.75, 1.15)]  # fmt: skip
HEARD = "Does height matter in a man?"


def test_sentences_keep_their_words_voice_and_clip_time():
    t = transcript([("S1", WORDS)])
    [s] = sentences_in_clip(t, 0.0, 20.0)
    assert (s.id, s.voice, s.text, s.start, s.end) == (0, "S1", HEARD, 0.0, 1.04)
    [s] = sentences_in_clip(t, 0.5, 20.0)
    assert s.words[0]["word"] == " matter" and s.start == pytest.approx(0.0)  # a cut never shows words not heard
    assert sentences_in_clip({**t, "speechless": True}, 0.0, 20.0) == []


def test_word_by_word_captions_exclude_unmatched_readings():
    [s] = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    claims = pair([s], views(WORD_BY_WORD))[0]
    assert [c.view.ids[0] for c in claims] == [0, 1, 2]
    assert all(not c.weak for c in claims)


def test_a_caption_outside_the_voice_or_a_note_is_not_speech():
    [s] = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    other = [block(0, "*finger*", 0.0, 1.0), block(1, "POV you are tall", 0.0, 1.0), block(2, "height", 5.0, 5.5)]
    assert pair([s], views(other))[0] == []


def test_a_caption_that_carries_two_sentences_is_split_between_them():
    t = transcript([("S1", [("Damn", 0.0, 0.4), (" it!", 0.4, 0.7)]),
                    ("S1", [("He", 0.9, 1.1), (" got", 1.1, 1.3), (" me!", 1.3, 1.6)])])  # fmt: skip
    sents = sentences_in_clip(t, 0, 20)
    claims = pair(sents, views([block(0, "DAMMIT HE GOT ME!!!", 0.0, 1.7)]))
    assert [c.text for c in claims[0]] == ["DAMMIT"] and [c.text for c in claims[1]] == ["HE GOT ME!!!"]
    assert claims[0][0].end == claims[1][0].start == pytest.approx(0.8)  # the middle of the silence between them


def test_the_model_restores_what_the_print_shows_and_the_speech_keeps_its_own_words():
    t = transcript([("S1", [("I", 0.0, 0.1), (" was", 0.1, 0.3), (" snuffing", 0.3, 0.8), (" you", 0.8, 1.0)])])
    sents = sentences_in_clip(t, 0, 20)
    claims = pair(sents, views([block(0, "I was stuffing yu", 0.0, 1.0)]))
    fix = {"asr": "snuffing", "ocr": "stuffing", "lines": [0], "winner": "ocr"}
    chat = Chat({"sentences": [{"id": 0, "text": "I was stuffing you", "fixes": [fix]}]})
    got = restore(sents, claims, chat)
    assert got.rows[0].text == "I was stuffing you" and got.status == "ok" and len(chat.calls) == 1
    kw = chat.calls[0][1]
    assert kw["temperature"] == 0 and kw["json_schema"]["properties"]["sentences"]["maxItems"] == 1
    assert "I was stuffing yu" in chat.calls[0][0][1]["content"]  # the printed line is evidence, as printed


def test_no_printed_evidence_means_no_model_call_and_the_heard_text():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    chat = Chat()
    got = restore(sents, pair(sents, []), chat)
    assert chat.calls == [] and got.rows[0].text == HEARD and got.status == "none"


def test_speech_only_uses_timed_words_and_omits_ocr_from_request():
    sents = sentences_in_clip(transcript([("S1", [("I", 0.0, 0.1), (" am", 0.1, 0.2), (" here", 0.2, 0.4)])]), 0, 20)
    chat = Chat({"rows": [{"id": 0, "text": "I am right here", "inserted_word_indices": [2]}]})
    sents[0].words.insert(2, word(" right", 0.19, 0.2))  # the timed words are in spoken order
    got = speech_restore(sents, chat)
    assert got.status == "ok" and got.rows[0].inserted_word_indices == [2]
    assert '"ocr"' not in chat.calls[0][0][1]["content"]


def test_speech_user_message_contains_a_flat_sentences_payload():
    sents = sentences_in_clip(transcript([("S1", [("hello", 0.0, 0.4)])]), 0, 20)
    chat = Chat({"rows": [{"id": 0, "text": "hello", "inserted_word_indices": []}]})
    speech_restore(sents, chat)
    payload = json.loads(chat.calls[0][0][1]["content"])
    assert isinstance(payload["sentences"], list)
    assert all(isinstance(row, dict) for row in payload["sentences"])


def test_speech_only_retries_unsupported_insertion_then_falls_back():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    bad = {"rows": [{"id": 0, "text": "Does height matter mansion?", "inserted_word_indices": [0]}]}
    got = speech_restore(sents, Chat(bad, bad))
    assert got.status == "fallback" and got.rows[0].text == HEARD and got.rows[0].reason == "speech_validation_failed"


def test_speech_only_rejects_an_uncited_supported_timed_word_and_hallucination():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    sents[0].words.append(word(" right", 1.05, 1.10))
    bad = {"rows": [{"id": 0, "text": "Does height matter right mansion?", "inserted_word_indices": [6]}]}
    got = speech_restore(sents, Chat(bad, bad))
    assert got.status == "fallback" and got.rows[0].reason == "speech_validation_failed"


def test_speech_insertions_must_be_between_neighbors_and_keep_lexical_punctuation():
    timed = [word("one", 0.0, 0.2), word("extra", 0.2, 0.3), word("two", 0.3, 0.5)]
    assert "between timed neighbors" in (_speech_reconstruction("one two", "extra one two", timed, [1]) or "")
    assert "between timed neighbors" in (_speech_reconstruction("one two", "one two extra", timed, [1]) or "")
    protected = [word("I", 0, 0.1), word("can't", 0.1, 0.2), word("pay", 0.2, 0.3), word("3.14", 0.3, 0.4)]
    assert _speech_reconstruction("I can't pay 3.14", "I cant pay 314", protected, [])


def test_speech_retry_keeps_valid_rows_and_retries_only_failed_ids():
    t = transcript(
        [("S1", [("hello", 0.0, 0.2), (" world", 0.2, 0.4)]), ("S2", [("good", 1.0, 1.2), (" day", 1.2, 1.4)])]
    )
    bad_then_good = Chat(
        {
            "rows": [
                {"id": 0, "text": "hello world", "inserted_word_indices": []},
                {"id": 1, "text": "invented", "inserted_word_indices": []},
            ]
        },
        {"rows": [{"id": 1, "text": "good day", "inserted_word_indices": []}]},
    )
    got = speech_restore(sentences_in_clip(t, 0, 20), bad_then_good)
    assert got.status == "ok" and [got.rows[i].text for i in (0, 1)] == ["hello world", "good day"]
    assert len(bad_then_good.calls) == 2
    retry_payload = json.loads(bad_then_good.calls[1][0][1]["content"])
    assert [row["id"] for row in retry_payload["sentences"]] == [1]


def test_speech_cache_hit_is_revalidated_against_current_evidence():
    sents = sentences_in_clip(transcript([("S1", [("one", 0.0, 0.2), (" two", 0.2, 0.4)])]), 0, 20)
    first = speech_restore(sents, Chat({"rows": [{"id": 0, "text": "one two", "inserted_word_indices": []}]}))
    cached = first.record()
    cached["rows"][0]["text"] = "two one"
    retry = Chat({"rows": [{"id": 0, "text": "one two", "inserted_word_indices": []}]})
    got = speech_restore(sents, retry, cached=cached)
    assert got.status == "ok" and len(retry.calls) == 1


def test_ocr_run_gate_is_strict_after_union_and_replacements_do_not_merge():
    assert not needs_translation({"blocks": [block(0, "hello", 0, 3.0)]}, "ja")
    assert needs_translation({"blocks": [block(0, "hello", 0, 3.001)]}, "ja")
    rows = [block(0, "I will always remember Alice", 0, 1), block(1, "I will always remember Alicia", 1, 2)]
    assert len(reconcile_runs(rows)) == 2


def test_an_ungrounded_answer_is_retried_once_then_the_heard_text_is_used():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    claims = pair(sents, views(WORD_BY_WORD))
    bad = {"sentences": [{"id": 0, "text": "Does height matter in a mansion?", "fixes": []}]}
    chat = Chat(bad, bad)
    got = restore(sents, claims, chat)
    retry = chat.calls[1][0][1]["content"]
    assert len(chat.calls) == 2 and "Recheck" in retry and "mansion" not in retry
    assert got.rows[0].text == HEARD and got.rows[0].status == "fallback" and got.status == "fallback"


def test_a_failed_call_is_retried_once_and_a_missing_model_falls_back():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    claims = pair(sents, views(WORD_BY_WORD))
    good = {"sentences": [{"id": 0, "text": HEARD, "fixes": []}]}
    chat = Chat(RuntimeError("boom"), good)
    assert restore(sents, claims, chat).status == "ok" and len(chat.calls) == 2
    assert restore(sents, claims, None).status == "fallback"


def test_a_cached_answer_is_reused_for_the_same_input_only():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    claims = pair(sents, views(WORD_BY_WORD))
    good = {"sentences": [{"id": 0, "text": HEARD, "fixes": []}]}
    first = restore(sents, claims, Chat(good))
    chat = Chat()
    again = restore(sents, claims, chat, cached=first.record())
    assert again.status == "cached" and chat.calls == []
    changed = restore(sents, pair(sents, views(WORD_BY_WORD[:2])), Chat(good), cached=first.record())
    assert changed.status == "ok"


def test_validation_checks_quotes_lines_and_additions():
    lines = [{"id": 5, "start": 0, "end": 1, "text": "stuffing his face"}]
    fix = {"asr": "snuffing", "ocr": "stuffing", "lines": [5], "winner": "ocr"}
    ok = {"id": 0, "text": "stuffing his face", "fixes": [fix]}
    heard = "snuffing his face"
    assert validate_row(ok, heard, lines)[0].text == "stuffing his face"
    assert validate_row({**ok, "fixes": [{**fix, "lines": [9]}]}, heard, lines)[1] == "fix_lines"
    assert validate_row({**ok, "fixes": [{**fix, "ocr": "stuffed"}]}, heard, lines)[1] == "fix_ocr_not_printed"
    assert validate_row({"id": 0, "text": "snuffing his face now", "fixes": []}, heard, lines)[1].startswith("added")
    assert validate_row({"id": 0, "text": "his face", "fixes": []}, heard, lines)[1].startswith("dropped")
    assert validate_row({"id": 0, "text": "hello", "fixes": []}, "bye", [])[1] == "changed_without_print"


def rows_of(sents):
    return {s.id: Row(s.id, s.text, s.text) for s in sents}


def test_rule_a_word_by_word_print_is_placed_on_the_mean_of_its_lines_for_the_voice_time():
    sents = sentences_in_clip(transcript([("S1", WORDS)]), 0, 20)
    [p] = place_sentences(sents, pair(sents, views(WORD_BY_WORD)), rows_of(sents), 20.0)
    assert (p.case, p.start, p.end) == ("a", 0.0, 1.04) and p.members == [0, 1, 2]
    assert p.anchor[0] == pytest.approx((2 * 0.5 + 0.45) / 3)
    assert p.anchor[1] == pytest.approx((2 * 0.625 + 0.63) / 3)


def test_rule_b_a_full_long_caption_keeps_its_own_time_and_place():
    t = transcript([("S1", [("What", 0.0, 0.3), (" is", 0.3, 0.5), (" this?", 0.5, 1.0)])])
    sents = sentences_in_clip(t, 0, 20)
    claims = pair(sents, views([block(0, "What is this?", 0.2, 1.5, (0.1, 0.7, 0.9, 0.75))]))
    [p] = place_sentences(sents, claims, rows_of(sents), 20.0)
    assert (p.case, p.start, p.end) == (
        "b",
        0.0,
        1.5,
    )  # starts with the voice, ends with the print and p.anchor == pytest.approx((0.5, 0.725))
    short = pair(sents, views([block(0, "What is this?", 0.0, 0.7, (0.1, 0.7, 0.9, 0.75))]))
    assert place_sentences(sents, short, rows_of(sents), 20.0)[0].case == "a"  # 0.7 s is under 75% of the 1.0 s voice


def test_rule_c_a_sentence_without_print_borrows_the_anchors_of_its_voice_else_anyones():
    t = transcript(
        [
            ("S1", [("One", 0, 0.5), (" two", 0.5, 1)]),
            ("S2", [("Mid", 1.5, 2)]),
            ("S1", [("Three", 3, 3.5), (" four", 3.5, 4)]),
            ("S1", [("Five", 5, 5.5), (" six", 5.5, 6)]),
        ]
    )
    sents = sentences_in_clip(t, 0, 20)
    bl = [block(0, "One two", 0, 1, (0.2, 0.2, 0.4, 0.3)), block(1, "Five six", 5, 6, (0.6, 0.4, 0.8, 0.5)),
          block(2, "Three four", 3, 4, (0.2, 0.2, 0.4, 0.3))]  # fmt: skip
    placed = {p.sentence.id: p for p in place_sentences(sents, pair(sents, views(bl)), rows_of(sents), 20.0)}
    assert placed[1].case == "c" and placed[1].donors == [0, 2, 3]  # S2 has no anchor of its own: anyone's
    assert placed[1].anchor == pytest.approx(((0.3 + 0.3 + 0.7) / 3, (0.25 + 0.25 + 0.45) / 3))
    lone = sents[1:2]
    [d] = place_sentences(lone, pair(lone, []), rows_of(lone), 20.0, 0.7)  # nothing to borrow: the default height
    assert d.anchor == (0.5, 0.7) and d.anchor_source == "default_height"


@pytest.mark.parametrize(("seconds", "translated"), [(2.999, False), (3.0, False), (3.001, True)])
def test_rule_d_unpaired_text_is_translated_only_when_shown_longer_than_the_setting(seconds, translated):
    assert worth_translating(1.0, 1.0 + seconds) is translated
    assert worth_translating(1.0, 2.5, min_sec=1.0) is True


# --- the owner's samples (JSON snapshots, not in the repository): skipped when absent ---------------------------------
SAMPLES = Path(os.environ["LSS_BLUR_CHECK_DIR"]) if os.environ.get("LSS_BLUR_CHECK_DIR") else None


def _sample(n):
    d = SAMPLES / n
    t, o = json.loads((d / "transcript.json").read_text()), json.loads((d / "ocr.json").read_text())
    sents = sentences_in_clip(t, 0.0, float(t["duration_sec"]))
    claims = pair(sents, views_of(group_captions(plan(o, "", t.get("language")))))
    return sents, claims, place_sentences(sents, claims, rows_of(sents), float(t["duration_sec"]))


@pytest.mark.skipif(SAMPLES is None or not (SAMPLES / "19" / "ocr.json").exists(), reason="no sample data")
def test_sample_19_six_sentences_all_rule_a_on_the_mean_of_their_lines():
    _, _, placed = _sample("19")
    assert [p.case for p in placed] == ["a"] * 6 and placed[0].members == [0, 1, 2]
    assert placed[0].anchor == pytest.approx((0.4987666667, 0.5006833333), abs=1e-6)
    assert (placed[0].start, placed[0].end) == (0.0, 1.04)
    assert sorted(i for p in placed for i in p.members) == [i for i in range(27) if i not in (3, 4, 5, 21, 22, 23, 24)]


@pytest.mark.skipif(SAMPLES is None or not (SAMPLES / "21" / "ocr.json").exists(), reason="no sample data")
def test_sample_21_twenty_four_b_and_four_a_with_the_shared_caption_split():
    _, _, placed = _sample("21")
    cases = [p.case for p in placed]
    assert cases.count("b") == 24 and cases.count("a") == 4
    by = {p.sentence.id: p for p in placed}
    # The owner's tail-cut rule ends s17's extension when s18 starts.
    assert by[17].end == pytest.approx(31.64) and by[18].start == pytest.approx(31.64)
    assert by[0].anchor == pytest.approx((0.49905, 0.6896), abs=1e-6)


def test_minimum_tail_ends_at_next_translation_start():
    t = transcript([("S1", [("Hi", 0.0, 0.3)]), ("S1", [("Yes", 0.5, 0.8)]), ("S2", [("There", 5, 5.3)])])
    sents = sentences_in_clip(t, 0, 20)
    bl = [block(0, "Hi", 0.0, 0.3), block(1, "Yes", 0.5, 0.8), block(2, "There", 5, 5.3, (0.1, 0.2, 0.3, 0.25))]
    one, two, three = place_sentences(sents, pair(sents, views(bl)), rows_of(sents), 20.0)
    assert (one.start, one.end) == (0.0, 0.5)
    assert (two.start, two.end) == (0.5, 1.5) and (three.start, three.end) == (5.0, 6.0)
    assert [p.shifted for p in (one, two, three)] == [False, False, False]


def test_long_speech_overlap_is_provisionally_excluded_as_a_donor():
    t = transcript([("S1", [("Hi", 0.0, 3.5)]), ("S2", [("Yes", 0.5, 3.0)]), ("S3", [("Lost", 5, 5.4)])])
    sents = sentences_in_clip(t, 0, 20)
    bl = [block(0, "Hi", 0.0, 3.5, (0.1, 0.2, 0.3, 0.25)), block(1, "Yes", 0.5, 3.0, (0.1, 0.2, 0.3, 0.25))]
    one, two, three = place_sentences(sents, pair(sents, views(bl)), rows_of(sents), 20.0)
    assert (one.start, one.end) == (0.0, 3.5)
    assert [p.shifted for p in (one, two)] == [False, True]
    assert three.case == "c" and three.donors == [0]  # the shifted one is not counted as an anchor


def test_a_moving_printed_box_gives_one_average_position():
    from lss.subs.burned import _average_track

    e = {"start": 0.0, "end": 2.0, "box": [0, 0, 1, 1], "frames": [{"t": 0.0, "box": [0.0, 0.2, 0.2, 0.3]},
                                                                  {"t": 1.0, "box": [0.4, 0.2, 0.6, 0.3]}]}  # fmt: skip
    [(a, b, box)] = _average_track(e)
    assert (a, b) == (0.0, 2.0) and box == pytest.approx([0.2, 0.2, 0.4, 0.3])


def test_many_sentences_go_in_batches_with_their_own_budget_and_retry():
    t = transcript([("S1", [(f"w{i}", i, i + 0.5)]) for i in range(10)])
    sents = sentences_in_clip(t, 0, 20)
    claims = pair(sents, views([block(i, f"w{i}", i, i + 0.5) for i in range(10)]))

    def answer(ids):
        return {"sentences": [{"id": i, "text": f"w{i}", "fixes": []} for i in ids]}

    chat = Chat(answer(range(4)), answer(range(4, 8)), answer(range(8, 10)))
    got = restore(sents, claims, chat)
    assert got.status == "ok" and len(chat.calls) == 3
    assert [c[1]["json_schema"]["properties"]["sentences"]["maxItems"] for c in chat.calls] == [4, 4, 2]
    assert all(1500 <= c[1]["max_tokens"] <= 8192 for c in chat.calls)
    chat = Chat(answer(range(4)), RuntimeError("cut off"), answer(range(4, 8)), answer(range(8, 10)))
    got = restore(sents, claims, chat)
    assert got.status == "ok" and len(chat.calls) == 4  # only the batch that failed is asked again


def test_only_real_changes_are_shown():
    from lss.subs.restore import real_changes

    same = {"asr": "why are you running", "ocr": "why you running", "lines": [1], "winner": "asr"}
    real = {"asr": "snuffing", "ocr": "stuffing", "lines": [2], "winner": "ocr"}
    assert real_changes([same, real]) == [real]
