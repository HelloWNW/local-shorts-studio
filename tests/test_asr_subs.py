"""WebVTT output and SRT/VTT parsing for platform subtitle tracks."""

from lss.asr.subs import parse_subtitles, to_vtt

SRT = """1
00:00:01,000 --> 00:00:02,500
Hello there.

2
00:00:03,000 --> 00:00:04,000
Second <i>line</i>
continues
"""

VTT = """WEBVTT
Kind: captions
Language: en

NOTE a comment

00:01.000 --> 00:02.500 align:start position:0%
Hello there.

cue-2
00:00:03.000 --> 00:00:04.000
Second &amp; <b>line</b>
"""

# YouTube automatic captions: rolling cues repeat the previous line and carry inline word timings.
YT_AUTO = """WEBVTT
Kind: captions
Language: en

00:00:00.000 --> 00:00:02.000 align:start position:0%
hello<00:00:00.500><c> world</c>

00:00:02.000 --> 00:00:02.010 align:start position:0%
hello world


00:00:02.010 --> 00:00:04.000 align:start position:0%
hello world
this<00:00:02.500><c> is</c><00:00:03.000><c> new</c>
"""


def test_parse_srt():
    cues = parse_subtitles(SRT)
    assert cues == [
        {"start": 1.0, "end": 2.5, "text": "Hello there."},
        {"start": 3.0, "end": 4.0, "text": "Second line\ncontinues"},
    ]


def test_parse_vtt_header_notes_settings_ids_entities():
    cues = parse_subtitles(VTT)
    assert cues == [
        {"start": 1.0, "end": 2.5, "text": "Hello there."},
        {"start": 3.0, "end": 4.0, "text": "Second & line"},
    ]


def test_parse_youtube_rolling_captions_dedupes_repeated_lines():
    cues = parse_subtitles(YT_AUTO)
    assert [c["text"] for c in cues] == ["hello world", "this is new"]
    assert cues[1]["start"] == 2.01


def test_parse_bom_crlf_and_garbage():
    assert parse_subtitles("\ufeff1\r\n00:00:00,000 --> 00:00:01,000\r\nHi\r\n") == [
        {"start": 0.0, "end": 1.0, "text": "Hi"}
    ]
    assert parse_subtitles("not a subtitle file") == []


def test_to_vtt():
    out = to_vtt([{"start": 0.0, "end": 1.5, "text": "a\nb"}, {"start": 61.25, "end": 3725.0, "text": "c"}])
    assert out.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:01.500\na\nb\n" in out
    assert "00:01:01.250 --> 01:02:05.000\nc\n" in out
    assert to_vtt([]) == "WEBVTT\n"
