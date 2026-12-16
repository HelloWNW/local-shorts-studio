from lss.orchestrator.fit import fit_lines, retime_captions


class Voice:
    """One second of speech per 10 characters."""

    def __init__(self, shorter=lambda text: text[: len(text) // 2]):
        self.shorter, self.shortened = shorter, []

    def shorten(self, text, max_sec, lang, measured):
        self.shortened.append((text, max_sec, lang, measured))
        return self.shorter(text)

    def synthesize(self, text, lang, wav):
        wav.write_bytes(text.encode())
        return len(text) / 10


def record(tmp_path, *lines):
    (tmp_path / "narration").mkdir(exist_ok=True)
    out = []
    for i, (start, end, text) in enumerate(lines):
        wav = f"narration/line_{i}.wav"
        (tmp_path / wav).write_bytes(text.encode())
        out.append({"i": i, "start": start, "end": end, "text": text, "wav": wav, "duration": len(text) / 10})
    return {"lang": "en", "lines": out}


def fit(tmp_path, voice, rec):
    return fit_lines(tmp_path, rec, shorten=voice.shorten, synthesize=voice.synthesize)


def test_line_that_fits_is_left_alone(tmp_path):
    voice, rec = Voice(), record(tmp_path, (0, 2, "x" * 20))
    assert fit(tmp_path, voice, rec) == (rec, [])
    assert not voice.shortened


def test_long_line_is_shortened_until_it_fits(tmp_path):
    voice = Voice()
    out, warnings = fit(tmp_path, voice, record(tmp_path, (0, 2, "x" * 60)))
    assert out["lines"][0]["text"] == "x" * 15 and out["lines"][0]["shortened"] == 2
    assert voice.shortened[0][1:] == (2, "en", 6.0) and not warnings


def test_small_overrun_after_two_rounds_is_left_to_the_render_stage(tmp_path):
    voice = Voice(shorter=lambda t: t[:-1])
    out, warnings = fit(tmp_path, voice, record(tmp_path, (0, 2, "x" * 23)))
    assert len(voice.shortened) == 2 and out["lines"][0]["duration"] == 2.1 and not warnings


def test_hopeless_line_is_dropped_with_a_warning(tmp_path):
    voice = Voice(shorter=lambda t: t)  # nothing shorter to offer
    rec = record(tmp_path, (0, 2, "x" * 60), (3, 5, "y" * 10))
    out, warnings = fit(tmp_path, voice, rec)
    assert [x["i"] for x in out["lines"]] == [1]
    assert "line 0 dropped" in warnings[0] and not (tmp_path / "narration" / "line_0.wav").exists()


def test_captions_follow_the_recorded_voice():
    script = {
        "lines": [{"start": 0, "end": 2, "text": "long"}, {"start": 3, "end": 5, "text": "gone"}],
        "captions": [
            {"start": 4, "end": 5, "text": "*wow*", "kind": "emphasis"},
            {"start": 0, "end": 2, "text": "long", "kind": "narration", "line": 0},
            {"start": 3, "end": 5, "text": "gone", "kind": "narration", "line": 1},
        ],
    }
    seen = {}

    def narration_captions(lines, lang, durations):
        seen.update(lang=lang, durations=durations)
        return [
            {"start": x["start"], "end": x["start"] + 1, "text": x["text"], "kind": "narration", "line": i}
            for i, x in enumerate(lines)
        ]

    spoken = {"lang": "en", "lines": [{"i": 0, "text": "short", "duration": 2.1}]}
    out = retime_captions(script, spoken, narration_captions)
    assert seen == {"lang": "en", "durations": [2, None]}
    assert [c["text"] for c in out["captions"]] == ["short", "*wow*"]
    assert out["lines"][0]["text"] == "short"


def test_hold_of_the_last_frame_follows_the_closing_line():
    script = {
        "lines": [{"start": 0, "end": 2, "text": "a"}, {"start": 9, "end": 12, "text": "bye"}],
        "end_hold_sec": 2.0,  # the clip ends at 10
    }
    first = {"i": 0, "text": "a", "duration": 1.0}

    def hold(*spoken):
        return retime_captions(script, {"lang": "en", "lines": list(spoken)}, lambda *a, **k: [])["end_hold_sec"]

    assert hold(first, {"i": 1, "text": "bye", "duration": 2.5}) == 1.5
    assert hold(first) == 0.0  # dropped: no silent freeze


def test_longer_recorded_voice_moves_a_caption_off_it():
    from lss.brain import narration_captions, one_layer

    script = {
        "lines": [{"start": 0, "end": 4, "text": "one two three four five six"}],
        "captions": [{"start": 2.5, "end": 3.5, "text": "wow", "kind": "emphasis", "speaker": None}],
        "dialogue": [{"start": 3.0, "end": 3.5, "text": "hi", "speaker": None}],
        "clip_sec": 6.0,
    }
    spoken = {"lang": "en", "lines": [{"i": 0, "text": "one two three four five six", "duration": 3.6}]}
    out = retime_captions(script, spoken, narration_captions, one_layer)
    assert out["dialogue"] == []  # under the voice, too short to read after it
    assert [(c["text"], c["start"]) for c in out["captions"] if c["kind"] == "emphasis"] == [("wow", 3.6)]


def test_once_payoff_ends_with_the_clip_or_a_short_hold(tmp_path):
    from lss.brain import narration_captions, one_layer

    voice = Voice(shorter=lambda text: text)
    for duration, expected in [(1, (9, 10)), (3, (8, 11))]:
        rec = record(tmp_path, (8, 10, "a" * int(duration * 10)))
        script = {
            "voiceover_at": "end",
            "clip_sec": 10,
            "lines": rec["lines"],
            "dialogue": [{"start": 9, "end": 10, "text": "hello"}],
        }
        fitted, warnings = fit_lines(tmp_path, rec, shorten=voice.shorten, synthesize=voice.synthesize, script=script)
        assert not warnings
        revised = retime_captions(script, fitted, narration_captions, one_layer)
        for data in (fitted, revised):
            (line,) = data["lines"]
            assert (line["start"], line["end"]) == expected
        assert revised["captions"][-1]["end"] == expected[1]
        assert revised["end_hold_sec"] == expected[1] - 10
        assert revised["dialogue"] == script["dialogue"]
