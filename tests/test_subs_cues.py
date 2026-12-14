"""Source time -> clip time, and display-time rules."""

from itertools import pairwise

import pytest

from lss.subs.cues import build_cues, fit_times, units_in_clip
from lss.subs.lines import RULES


def words(*items):
    return [{"word": f" {w}", "start": s, "end": e} for w, s, e in items]


W = words(("hello", 10.0, 10.5), ("there", 10.5, 11.0), ("cats", 11.0, 11.5), ("are", 14.0, 14.5), ("nice", 14.5, 15.0))
TRANSCRIPT = {
    "language": "en",
    "words": W,
    "sentences": [
        {"start": 10.0, "end": 11.5, "text": "hello there cats", "language": "en", "words": [0, 3]},
        {"start": 14.0, "end": 15.0, "text": "are nice", "language": "en", "words": [3, 5]},
    ],
    "cues": [{"start": 10.0, "end": 15.0, "text": "hello there cats\nare nice", "words": [0, 5]}],
}


def test_units_are_shifted_and_cut_words_dropped():
    units = units_in_clip(TRANSCRIPT, 10.5, 14.6)
    assert [(u.text, u.start, u.end) for u in units] == [("there cats", 0.0, 1.0), ("are", 3.5, 4.0)]


def test_cues_without_words():
    t = {
        "language": "en",
        "cues": [
            {"start": 0.0, "end": 5.1, "text": "only a tail"},
            {"start": 6.0, "end": 8.0, "text": "two\nlines"},
            {"start": 20.0, "end": 21.0, "text": "outside"},
        ],
    }
    units = units_in_clip(t, 5.0, 10.0)
    assert [(u.text, u.start, u.end, u.lang) for u in units] == [("two lines", 1.0, 3.0, "en")]


def test_sounds_that_are_not_words_make_no_cue():
    cues = [{"start": 0, "end": 2, "text": "hey"}, {"start": 3, "end": 9, "text": "..."}]
    assert [u.text for u in units_in_clip({"language": "en", "cues": cues}, 0, 10)] == ["hey"]
    words = [{"start": 3, "end": 9, "word": " ..."}]
    t = {"language": "en", "words": words, "sentences": [{"start": 3, "end": 9, "text": "...", "words": [0, 1]}]}
    assert units_in_clip(t, 0, 10) == []


def test_speechless():
    assert units_in_clip({**TRANSCRIPT, "speechless": True}, 0, 20) == []
    assert build_cues([], [], RULES["ja"], 10) == []


def test_long_sentence_is_cut_at_cue_boundaries():
    w = words(*[(f"w{i}", float(i), i + 1.0) for i in range(20)])
    t = {
        "language": "en",
        "words": w,
        "sentences": [{"start": 0, "end": 20, "text": "", "language": "en", "words": [0, 20]}],
        "cues": [{"start": a, "end": b, "text": "", "words": [a, b]} for a, b in ((0, 7), (7, 14), (14, 20))],
    }
    assert [(u.start, u.end) for u in units_in_clip(t, 0, 20)] == [(0, 7), (7, 14), (14, 20)]


def test_pieces_follow_the_pause_in_the_source():
    w = words(("aaaa", 0.0, 2.0), ("bbbb", 8.0, 10.0))
    t = {"language": "en", "words": w, "sentences": [{"words": [0, 2], "language": "en"}]}
    unit = units_in_clip(t, 0, 10)[0]
    assert unit.time_at(0.25) == pytest.approx(1.0)
    assert unit.time_at(0.75) == pytest.approx(9.0)
    assert unit.text_between(5, 10) == "bbbb"


def cue(start, end, text="text"):
    return {"start": start, "end": end, "text": text, "source_text": text}


def spans(cues):
    return [(c["start"], c["end"]) for c in cues]


def test_short_cue_uses_free_time_after_then_before():
    r = RULES["en"]
    assert spans(fit_times([cue(1, 1.2), cue(5, 6)], r, 10)) == [(1, 1.8), (5, 6)]
    assert spans(fit_times([cue(9.8, 10)], r, 10)) == [(9.2, 10)]


def test_short_cue_merges_when_it_fits():
    got = fit_times([cue(0, 2, "猫だ"), cue(2, 2.2, "ね"), cue(2.2, 5, "犬もいるよ")], RULES["ja"], 5)
    assert spans(got) == [(0, 2.2), (2.2, 5)]
    assert got[0]["text"] == "猫だ ね"


def test_short_cue_borrows_when_merge_does_not_fit():
    long = "あいうえおかきくけこさしすせそた\nあいうえおかきくけこさしすせそた"
    got = fit_times([cue(0, 3, long), cue(3, 3.2, "はい"), cue(3.2, 6, long)], RULES["ja"], 6)
    assert got[1]["end"] - got[1]["start"] >= 0.8 - 1e-6
    assert all(a["end"] <= b["start"] for a, b in pairwise(got))


def test_overlap_and_max_time():
    assert spans(fit_times([cue(0, 4), cue(3, 20)], RULES["en"], 30)) == [(0, 3), (3, 9)]


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_build_cues_invariants(lang):
    text = {
        "ja": "こんにちは猫たち、今日はとてもいい天気だね。公園に行こうか？",
        "en": "Hello cats, what nice weather today.",
    }
    units = units_in_clip(TRANSCRIPT, 9.0, 16.0)
    cues = build_cues(units, [text[lang], text[lang][:8]], RULES[lang], 7.0)
    assert cues
    for c in cues:
        assert 0.8 - 1e-6 <= c["end"] - c["start"] <= 6.0
        assert 0 <= c["start"] < c["end"] <= 7.0
        assert c["source_text"]
    assert all(a["end"] <= b["start"] for a, b in pairwise(cues))


def test_sound_without_words_is_no_unit():
    cues = [{"start": 0, "end": 1, "text": "Hi."}, {"start": 1, "end": 3, "text": "..."}]
    assert [u.text for u in units_in_clip({"language": "en", "cues": cues}, 0, 5)] == ["Hi."]
