"""Speaking rate: the service stretches the model's audio itself (pitch kept) instead of using the model's control."""

import io
import json
import math
import shutil
import struct
import wave

import pytest

from lss.tts import service as svc
from lss.tts.audio import StretchError, ends_abruptly, stretch
from lss.tts.engine import Reply


class FakeEngine:
    def __init__(self, body):
        self.body, self.sent = body, []

    def request(self, path, data, *, urgent=False):
        self.sent.append(json.loads(data))
        return Reply(200, self.body, "audio/wav", "gpu0")


def tone(seconds):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48_000)
        n = int(48_000 * seconds)
        w.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 20))) for i in range(n)))
    return out.getvalue()


def test_the_model_speaks_normally_and_the_audio_is_stretched(monkeypatch):
    monkeypatch.setattr(svc, "stretch", lambda data, rate: data + f"x{rate}".encode())
    engine = FakeEngine(b"wav")
    status, data, *_ = svc.TtsService(engine).speech("/v1/audio/speech", {"input": "a", "speed": 1.75})
    assert status == 200 and data == b"wavx1.75"
    assert "speed" not in engine.sent[0] and engine.sent[0]["response_format"] == "wav"


def test_normal_speed_is_passed_through_untouched(monkeypatch):
    monkeypatch.setattr(svc, "stretch", lambda *a: pytest.fail("not wanted"))
    assert svc.TtsService(FakeEngine(b"wav")).speech("/v1/audio/speech", {"input": "a"})[1] == b"wav"


def test_a_predicted_duration_is_divided_by_the_speed():
    engine = FakeEngine(json.dumps({"seconds": 3.5}).encode())
    data = svc.TtsService(engine).speech("/v1/audio/speech/duration", {"input": "a", "speed": 1.75})[1]
    assert json.loads(data)["seconds"] == 2.0


@pytest.mark.parametrize("body", [{"speed": 0}, {"speed": "2"}, {"speed": 9}, {"speed": 2, "response_format": "mp3"}])
def test_bad_speed_requests_are_refused(body):
    assert svc.TtsService(FakeEngine(b"")).speech("/v1/audio/speech", {"input": "a", **body})[0] == 400


def test_a_failed_stretch_is_an_error_not_normal_speed_audio(monkeypatch):
    def fail(data, rate):
        raise StretchError("no ffmpeg")

    monkeypatch.setattr(svc, "stretch", fail)
    assert svc.TtsService(FakeEngine(b"wav")).speech("/v1/audio/speech", {"input": "a", "speed": 2})[0] == 500


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_stretch_shortens_and_keeps_the_format():
    with wave.open(io.BytesIO(stretch(tone(2.0), 2.0))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (48_000, 1, 2)
        assert w.getnframes() / 48_000 == pytest.approx(1.0, abs=0.05)


class Replies(FakeEngine):
    def __init__(self, *bodies):
        super().__init__(None)
        self.bodies = list(bodies)

    def request(self, path, data, *, urgent=False):
        self.body = self.bodies.pop(0)
        return super().request(path, data)


def quiet_end(wav):
    with wave.open(io.BytesIO(wav)) as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(frames + bytes(48_000 // 5))
    return out.getvalue()


def test_speech_cut_at_the_end_is_generated_again_with_a_longer_budget():
    cut, whole = tone(0.3), quiet_end(tone(0.3))
    assert ends_abruptly(cut) and not ends_abruptly(whole) and not ends_abruptly(b"not a wav")
    engine = Replies(cut, whole)
    assert svc.TtsService(engine).speech("/v1/audio/speech", {"input": "a"})[1] == whole
    assert [r["irodori"].get("duration_scale") for r in engine.sent] == [None, 1.15]


def test_the_retries_are_limited_and_a_length_chosen_by_the_client_is_kept():
    engine = Replies(*[tone(0.3)] * 3)
    assert svc.TtsService(engine).speech("/v1/audio/speech", {"input": "a"})[0] == 200
    assert [r["irodori"].get("duration_scale") for r in engine.sent] == [None, 1.15, 1.3]
    engine = Replies(tone(0.3))
    svc.TtsService(engine).speech("/v1/audio/speech", {"input": "a", "irodori": {"seconds": 1.0}})
    assert len(engine.sent) == 1


def test_a_reference_voice_is_named_and_replaces_the_caption():
    engine = FakeEngine(b"wav")
    body = {"input": "a", "irodori": {"reference": "bubbly", "voice_caption": "x", "style_caption": "y"}}
    assert svc.TtsService(engine).speech("/v1/audio/speech", body)[0] == 200
    sent = engine.sent[0]["irodori"]
    assert sent == {"style_caption": "y", "ref_wav": str(svc.REFERENCES["bubbly"])}
    with wave.open(sent["ref_wav"]) as w:
        assert w.getframerate() == 48_000


@pytest.mark.parametrize(
    "irodori", [{"reference": "../bubbly"}, {"reference": ["bubbly"]}, {"ref_wav": "/tmp/a.wav"}, {"ref_wavs": []}]
)
def test_clients_cannot_bring_their_own_reference_audio(irodori):
    engine = FakeEngine(b"wav")
    assert svc.TtsService(engine).speech("/v1/audio/speech", {"input": "a", "irodori": irodori})[0] == 400
    assert engine.sent == []
