"""The per-clip decision that the printed subtitles, not the speech, are the source (lss.subs.print_language)."""

import pytest

from lss.subs.print_language import PROFILES, decide, profile_of
from lss.subs.restore import sentences_in_clip


def transcript(*spoken, sentences=True):
    """(start, end, language) per sentence."""
    out = {"language": "it", "duration_sec": 20, "words": [], "sentences": []}
    for n, (a, b, lang) in enumerate(spoken):
        out["words"].append({"word": " ciao", "start": a, "end": b})
        out["sentences"].append({"id": n, "words": [n, n + 1], "language": lang})
    if not sentences:
        out = {"language": "it", "cues": [{"start": a, "end": b, "text": "ciao"} for a, b, _ in spoken]}
    return out


ITALIAN = transcript((0.0, 20.0, "it"))


def row(n, text, start, end, kind="subtitle", top=0.7, **extra):
    box = [0.2, top, 0.8, top + 0.06]
    return {"id": n, "text": text, "start": start, "end": end, "kind": kind, "box": box, "lines": 1,
            "frames": [{"t": start, "box": box}], "script": "Latn", "lang": None, **extra}  # fmt: skip


def subtitles(*texts, **extra):
    return {"blocks": [row(n, t, 1.0 + 2 * n, 2.5 + 2 * n, **extra) for n, t in enumerate(texts)]}


ENGLISH = ("we already met", "with the cat", "what's your name?")


def run(ocr, data=ITALIAN, clip=20.0):
    return decide(data, sentences_in_clip(data, 0.0, clip), ocr, clip)


def test_profiles_share_no_marker():
    every = [m for markers in PROFILES.values() for m in markers]
    assert len(every) == len(set(every))
    assert profile_of("with the cat") == "en"
    assert profile_of("Anna Maria 12") is None
    assert profile_of("これは猫です") == "ja"


def test_english_print_over_italian_speech():
    assert run(subtitles(*ENGLISH)) == {
        "lang": "en",
        "speech_lang": "it",
        "basis": "subtitles",
        "votes": {"en": 3},
        "markers": 5,
    }


@pytest.mark.parametrize(
    "texts",
    [
        ("we already met", "with the cat"),  # two readings
        ("we met", "we ran", "we sat"),  # one marker
        ("we met", "we met", "WE MET!", "with the cat"),  # the same words count once
        ("Anna Maria", "Anna Maria 12", "Roma 2024"),  # names and numbers
        (*ENGLISH, "che sono qui", "anche questo"),  # 3 of 5 votes
        ("io che sono", "anche questo qui", "siamo nella stanza"),  # the print is in the language spoken
    ],
)
def test_weak_or_conflicting_evidence_keeps_the_speech(texts):
    assert run(subtitles(*texts)) is None


def test_the_language_the_ocr_states_contradicts_a_vote():
    assert run(subtitles(*ENGLISH, lang="it")) is None


@pytest.mark.parametrize(
    "data",
    [
        transcript((0.0, 16.0, "it"), (16.0, 20.0, "en")),  # 80 % Italian
        {"language": "it", "speechless": True, "words": [], "sentences": []},
        transcript((0.0, 20.0, "it"), sentences=False),  # cues only
    ],
)
def test_mixed_or_missing_speech_abstains(data):
    assert run(subtitles(*ENGLISH), data) is None


def test_unknown_time_counts_against_the_dominant_language():
    data = transcript((0.0, 16.0, "it"), (16.0, 20.0, None))
    data["language"] = None
    assert run(subtitles(*ENGLISH), data) is None


def test_readings_outside_the_speech_do_not_vote():
    assert run(subtitles(*ENGLISH), transcript((10.0, 20.0, "it"))) is None


TITLE = "what you have when we are this"


def titles(*rows):
    return {"blocks": [row(n, t, a, b, "title", top) for n, (t, a, b, top) in enumerate(rows)]}


def test_a_title_speaks_only_without_dialogue_subtitles():
    assert run(titles((TITLE, 0.0, 15.0, 0.1)))["basis"] == "title"
    assert run(titles((TITLE, 0.0, 11.0, 0.1))) is None  # under 60 % of the clip
    assert run(titles(("what we saw", 0.0, 15.0, 0.1))) is None  # two markers
    both = {"blocks": [*titles((TITLE, 0.0, 15.0, 0.1))["blocks"], row(9, "Roma", 1.0, 2.0)]}
    assert run(both) is None  # titles are never pooled with subtitles


def test_titles_are_not_pooled_and_conflicts_abstain():
    assert run(titles(("what we saw", 0.0, 15.0, 0.1), ("with the cat", 0.0, 15.0, 0.5))) is None
    french = "je vous nous suis avec"
    assert run(titles((TITLE, 0.0, 15.0, 0.1), (french, 0.0, 15.0, 0.5))) is None


HAN_ONLY = ("現在地", "目的地", "到着予定時刻", "通行不可", "有料道路")
JAPANESE = transcript((0.0, 20.0, "ja"))


def test_han_only_captions_over_japanese_speech_keep_the_speech():
    assert run(subtitles(*HAN_ONLY), JAPANESE) is None
    assert run(titles(("現在的是不有", 0.0, 15.0, 0.1)), JAPANESE) is None


def test_chinese_only_characters_still_switch_japanese_speech():
    assert run(subtitles("这是我的", "我们在这里", "你不知道"), JAPANESE)["lang"] == "zh"
