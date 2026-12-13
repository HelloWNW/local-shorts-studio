import pytest

from lss.orchestrator.fit import fit_lines, retime_captions


class Voice:
    """One second of speech per 10 characters."""

    def __init__(self, shorter=lambda text: text[: len(text) // 2]):
        self.shorter, self.shortened, self.stretched = shorter, [], []

    def shorten(self, text, max_sec, lang):
        self.shortened.append((text, max_sec, lang))
        return self.shorter(text)

    def synthesize(self, text, lang, wav):
        wav.write_bytes(text.encode())
        return len(text) / 10

    def stretch(self, wav, factor):
        self.stretched.append(factor)
        return round(len(wav.read_bytes()) / 10 / factor, 3)


def record(tmp_path, *lines):
    (tmp_path / "narration").mkdir(exist_ok=True)
    out = []
    for i, (start, end, text) in enumerate(lines):
        wav = f"narration/line_{i}.wav"
        (tmp_path / wav).write_bytes(text.encode())
        out.append({"i": i, "start": start, "end": end, "text": text, "wav": wav, "duration": len(text) / 10})
    return {"lang": "en", "lines": out}


def fit(tmp_path, voice, rec):
    return fit_lines(tmp_path, rec, shorten=voice.shorten, synthesize=voice.synthesize, stretch=voice.stretch)


def test_line_that_fits_is_left_alone(tmp_path):
    voice, rec = Voice(), record(tmp_path, (0, 2, "x" * 20))
    assert fit(tmp_path, voice, rec) == (rec, [])
    assert not voice.shortened and not voice.stretched


def test_long_line_is_shortened_until_it_fits(tmp_path):
    voice = Voice()
    out, warnings = fit(tmp_path, voice, record(tmp_path, (0, 2, "x" * 60)))
    assert out["lines"][0]["text"] == "x" * 15 and out["lines"][0]["shortened"] == 2
    assert voice.shortened[0][1:] == (2, "en") and not warnings


def test_small_overrun_after_two_rounds_is_stretched(tmp_path):
    voice = Voice(shorter=lambda t: t[:-1])
    out, warnings = fit(tmp_path, voice, record(tmp_path, (0, 2, "x" * 23)))
    assert len(voice.shortened) == 2 and voice.stretched == [pytest.approx(1.05)]
    assert out["lines"][0]["duration"] == pytest.approx(2.0) and not warnings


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

    spoken = {"lang": "en", "lines": [{"i": 0, "text": "short", "duration": 1.2}]}
    out = retime_captions(script, spoken, narration_captions)
    assert seen == {"lang": "en", "durations": [1.2, None]}
    assert [c["text"] for c in out["captions"]] == ["short", "*wow*"]
    assert out["lines"][0]["text"] == "short"
