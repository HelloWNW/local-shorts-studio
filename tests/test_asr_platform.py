"""Platform subtitle tracks: choice and quality checks (docs/decisions/subtitle-approach.md)."""

from lss.asr.platform import check_track, choose_tracks, normalize_lang

SPEECH = [(1.0, 10.0), (11.0, 20.0)]


def cue(s, e, t):
    return {"start": s, "end": e, "text": t}


GOOD_EN = [cue(1.0, 4.0, "Hello and welcome back."), cue(4.0, 9.5, "Today we build a shelf."),
           cue(11.0, 15.0, "First, measure the wall."), cue(15.0, 19.8, "Then cut the boards.")]  # fmt: skip


def test_normalize_lang():
    assert normalize_lang("en-US") == "en"
    assert normalize_lang("iw") == "he"
    assert normalize_lang("in") == "id"
    assert normalize_lang("zh-Hans") == "zh"
    assert normalize_lang("ja-orig") == "ja"
    assert normalize_lang("pt_BR") == "pt"
    assert normalize_lang(None) is None


def test_good_track_passes():
    assert check_track(GOOD_EN, track_lang="en", spoken_lang="en", speech=SPEECH) == []


def test_language_mismatch():
    reasons = check_track(GOOD_EN, track_lang="de", spoken_lang="en", speech=SPEECH)
    assert any(r.startswith("language") for r in reasons)


def test_script_mismatch():
    reasons = check_track(GOOD_EN, track_lang="ja", spoken_lang="ja", speech=SPEECH)  # romaji-only "ja" track
    assert any(r.startswith("script") for r in reasons)


def test_low_coverage_and_long_gap():
    speech = [(0.0, 60.0)]
    reasons = check_track([cue(0.0, 5.0, "Only the start is captioned.")], track_lang="en", spoken_lang="en",
                          speech=speech)  # fmt: skip
    assert any(r.startswith("coverage") for r in reasons)
    assert any(r.startswith("gap") for r in reasons)


def test_offset_track():
    shifted = [dict(c, start=c["start"] + 5, end=c["end"] + 5) for c in GOOD_EN]
    reasons = check_track(shifted, track_lang="en", spoken_lang="en", speech=SPEECH)
    assert any(r.startswith("timing") for r in reasons)


def test_sanity_music_tags_speed_and_long_cues():
    tags = [cue(1.0, 9.5, "[Music]"), cue(11.0, 19.8, "♪ ♪")]
    assert any(r.startswith("sanity") for r in check_track(tags, track_lang="en", spoken_lang="en", speech=SPEECH))
    fast = [cue(1.0, 9.5, "x" * 400), cue(11.0, 19.8, "y" * 400)]
    assert any("characters per second" in r for r in check_track(fast, track_lang="en", spoken_lang="en",
                                                                 speech=SPEECH))  # fmt: skip
    long = [cue(1.0, 19.8, "One very long cue that covers everything at once without a break.")]
    assert any("longer than" in r for r in check_track(long, track_lang="en", spoken_lang="en", speech=SPEECH))


def test_empty_track_fails():
    assert check_track([], track_lang="en", spoken_lang="en", speech=SPEECH)


TRACKS = [
    {"lang": "en", "kind": "manual", "source_language": True, "ext": "vtt", "file": "subtitles/en.manual.vtt"},
    {"lang": "ja", "kind": "manual", "source_language": False, "ext": "vtt", "file": "subtitles/ja.manual.vtt"},
    {"lang": "fr", "kind": "manual", "source_language": False, "ext": "vtt", "file": None, "reason": "failed"},
    {"lang": "en-orig", "kind": "auto", "source_language": True, "ext": "vtt", "file": "subtitles/en-orig.auto.vtt"},
    {"lang": "ja", "kind": "auto", "source_language": False, "ext": "vtt", "file": "subtitles/ja.auto.vtt"},
]


def test_choose_tracks():
    manual, auto, refs = choose_tracks(TRACKS, "en")
    assert [t["file"] for t in manual] == ["subtitles/en.manual.vtt"]
    assert [t["file"] for t in auto] == ["subtitles/en-orig.auto.vtt"]  # auto-translated ja is never used
    assert [t["file"] for t in refs] == ["subtitles/ja.manual.vtt"]  # creator translation, kept for #8
    manual, auto, refs = choose_tracks(TRACKS, "de")
    assert manual == [] and auto == []
    assert choose_tracks([], "en") == ([], [], [])
