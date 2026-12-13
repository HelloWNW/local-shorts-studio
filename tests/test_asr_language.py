"""Per-chunk language detection, mixed-language runs, Hindi/Urdu guard, script detection."""

import pytest

from lss.asr.core import (
    aggregate_weighted,
    detect_script,
    language_chunks,
    language_runs,
    pick_detect_indices,
    resolve_twins,
    script_hint,
)


def test_language_chunks_group_speech_up_to_max():
    speech = [(0, 10), (12, 25), (26, 40), (50, 55)]
    chunks = language_chunks(speech, max_speech_sec=30)
    assert chunks == [(0, 25), (26, 55)]  # 23 s, then 14 + 5 = 19 s
    long = language_chunks([(0, 75)], max_speech_sec=30)
    assert long == [(0, 30), (30, 60), (60, 75)]
    assert language_chunks([], 30) == []


def test_pick_detect_indices():
    assert pick_detect_indices(5, 10) == [0, 1, 2, 3, 4]
    idx = pick_detect_indices(100, 5)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 5 and idx == sorted(idx)


def test_runs_single_language():
    chunks = [(0, 20), (20, 40), (40, 60)]
    det = [("en", 0.9), ("en", 0.95), ("en", 0.8)]
    assert language_runs(chunks, det) == [{"start": 0, "end": 60, "language": "en", "speech_sec": 60}]


def test_runs_mixed_languages_split():
    chunks = [(0, 15), (15, 30), (30, 50), (50, 70)]
    det = [("en", 0.95), ("en", 0.9), ("ja", 0.97), ("ja", 0.92)]
    runs = language_runs(chunks, det)
    assert [(r["start"], r["end"], r["language"]) for r in runs] == [(0, 30, "en"), (30, 70, "ja")]


def test_runs_absorb_short_or_unsure_blips():
    chunks = [(0, 20), (20, 25), (25, 45), (45, 65)]
    det = [("en", 0.9), ("de", 0.9), ("en", 0.9), ("fr", 0.3)]  # 5 s "de" blip, low-confidence "fr"
    runs = language_runs(chunks, det)
    assert [r["language"] for r in runs] == ["en"]
    assert runs[0]["start"] == 0 and runs[0]["end"] == 65


def test_runs_fill_undetected_chunks_from_nearest():
    chunks = [(0, 20), (20, 40), (40, 60), (60, 80)]
    det = [("en", 0.9), None, None, ("ja", 0.9)]
    runs = language_runs(chunks, det)
    assert [r["language"] for r in runs] == ["en", "ja"]
    assert runs[0]["end"] == 40 and runs[1]["start"] == 40


def test_aggregate_weighted():
    lang, conf, probs = aggregate_weighted([[("en", 0.8), ("de", 0.2)], [("de", 0.9), ("en", 0.1)]], [30, 10])
    assert lang == "en" and conf == pytest.approx((0.8 * 30 + 0.1 * 10) / 40)
    assert probs["de"] == pytest.approx((0.2 * 30 + 0.9 * 10) / 40)
    with pytest.raises(ValueError):
        aggregate_weighted([], [])


@pytest.mark.parametrize(
    "text,script",
    [("Hello world", "Latn"), ("नमस्ते दोस्तों", "Deva"), ("اس نے مزید کہا", "Arab"), ("こんにちは", "Jpan"),
     ("今日は晴れ", "Jpan"), ("안녕하세요", "Hang"), ("Привет", "Cyrl"), ("שלום", "Hebr"),
     ("", None), ("123 !!", None)],
)  # fmt: skip
def test_detect_script(text, script):
    assert detect_script(text) == script


def test_script_hint_for_twins():
    assert script_hint(["نمستے", "Some English title"]) == "Arab"
    assert script_hint([None, "", "  "]) is None


def test_resolve_twins_close_call_uses_hint():
    probs = {"hi": 0.55, "ur": 0.40}
    assert resolve_twins("hi", probs, hint_script="Arab", hint_languages=[], default=None) == (
        "ur",
        "script_ambiguous: hi/ur 0.55/0.40; chose ur from the title/description script",
    )
    lang, warn = resolve_twins("hi", probs, hint_script=None, hint_languages=["ur"], default=None)
    assert lang == "ur" and "subtitle track" in warn
    lang, warn = resolve_twins("hi", probs, hint_script=None, hint_languages=[], default="ur")
    assert lang == "ur" and "default" in warn
    lang, warn = resolve_twins("hi", probs, hint_script=None, hint_languages=[], default=None)
    assert lang == "hi" and "kept" in warn


def test_resolve_twins_clear_or_unrelated():
    assert resolve_twins("hi", {"hi": 0.9, "ur": 0.05}, hint_script="Arab", hint_languages=[], default="ur") == (
        "hi",
        None,
    )
    assert resolve_twins("en", {"en": 0.5, "de": 0.45}, hint_script=None, hint_languages=[], default="ur") == (
        "en",
        None,
    )


def test_find_switch_between_last_a_and_first_b():
    from lss.asr.core import find_switch

    wins = [(10, 14, "en"), (12, 16, "en"), (14, 18, "ja"), (16, 20, "ja"), (18, 22, "ja")]
    assert find_switch(wins, "en", "ja") == pytest.approx(15.0)  # between centres 14 and 16
    assert find_switch([(0, 4, "ja"), (2, 6, "ja")], "en", "ja") == 0  # all b: switch at the region start
    assert find_switch([(0, 4, "en"), (2, 6, "en")], "en", "ja") is None  # no b at all
    # a stray "en" after the first "ja" moves the switch past it
    wins = [(0, 4, "en"), (2, 6, "ja"), (4, 8, "en"), (6, 10, "ja"), (8, 12, "ja")]
    assert find_switch(wins, "en", "ja") == pytest.approx(7.0)


def test_snap_to_pause():
    from lss.asr.core import pause_gaps, snap_to_pause

    gaps = pause_gaps([(0, 14.9), (15.3, 30), (40, 50)])
    assert gaps == [(14.9, 15.3), (30, 40)]
    assert snap_to_pause(15.6, gaps, max_shift=3.0) == pytest.approx(15.1)
    assert snap_to_pause(22.0, gaps, max_shift=3.0) == 22.0  # nothing within 3 s
    assert snap_to_pause(28.0, gaps, max_shift=3.0) == pytest.approx(30.0)  # long gap: snap to its near edge
