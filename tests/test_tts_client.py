import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lss.asr.devices import candidates_for
from lss.cli import main
from lss.config import Config, TtsSettings
from lss.tts.client import TtsClient, TtsError, narrate, wav_duration


def wav(seconds, rate=48000, channels=1):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\0\0" * channels * int(rate * seconds))
    return buf.getvalue()


class FakeTts:
    def __init__(self):
        self.requests, self.auth = [], []
        self.audio = lambda body: wav(0.5 * len(self.requests))
        self.fail_at = None
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                fake.auth.append(self.headers.get("Authorization"))
                status, data = 200, b""
                if fake.fail_at == len(fake.requests):
                    status, data = 503, b'{"error": {"message": "no device"}}'
                elif self.path.endswith("/duration"):
                    data = b'{"seconds": 2.5}'
                else:
                    data = fake.audio(body)
                self.send_response(status)
                self.send_header("X-LSS-TTS-Device", "gpu2")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


@pytest.fixture
def fake():
    f = FakeTts()
    yield f
    f.srv.shutdown()
    f.srv.server_close()


LINES = [
    {"start": 0.5, "end": 2.0, "text": " 最初の行です。 ", "kind": "intro"},
    {"start": 4.0, "end": 4.6, "text": "二行目。", "kind": "comment"},
]


def job(tmp_path, lang="ja", lines=LINES):
    d = tmp_path / "job1" / "narration"
    d.mkdir(parents=True)
    (d / "script.json").write_text(json.dumps({"lang": lang, "lines": lines}), encoding="utf-8")
    return d.parent


def test_narrate_writes_the_contract_files(tmp_path, fake):
    d = job(tmp_path)
    (d / "narration" / "line_7.wav").write_bytes(b"stale")
    settings = TtsSettings()
    narrate(d, TtsClient(fake.url), settings)
    got = json.loads((d / "narration" / "narration.json").read_text(encoding="utf-8"))
    assert got["lang"] == "ja" and got["engine"] == "irodori-tts-v5" and got["device"] == "gpu2"
    assert got["lines"] == [
        {"i": 0, "start": 0.5, "end": 2.0, "text": "最初の行です。", "wav": "narration/line_0.wav", "duration": 0.5},
        {"i": 1, "start": 4.0, "end": 4.6, "text": "二行目。", "wav": "narration/line_1.wav", "duration": 1.0},
    ]
    assert got["timings"]["audio_sec"] == 1.5 and len(got["timings"]["line_sec"]) == 2
    assert sorted(p.name for p in (d / "narration").glob("*.wav")) == ["line_0.wav", "line_1.wav"]
    ja = settings.voices["ja"]
    assert fake.requests[0] == {
        "model": "irodori-tts",
        "input": f"{ja.tag}最初の行です。",
        "voice": "none",
        "response_format": "wav",
        "speed": ja.speed,
        "irodori": {
            "voice_caption": ja.voice_caption,
            "style_caption": ja.style_caption,
            "seed": ja.seed,
            "reference": "cute",
        },
    }


def test_language_selects_the_voice(tmp_path, fake):
    narrate(job(tmp_path, "en"), TtsClient(fake.url), TtsSettings())
    assert "English speaker" in fake.requests[0]["irodori"]["voice_caption"]
    with pytest.raises(TtsError, match="no tts voice for language 'fr'"):
        narrate(tmp_path / "job1", TtsClient(fake.url), TtsSettings(), lang="fr")


def test_script_without_lines_needs_no_server(tmp_path):
    d = job(tmp_path, lines=[])
    res = narrate(d, TtsClient("http://127.0.0.1:1"), TtsSettings())
    assert res["lines"] == [] and res["device"] is None
    assert (d / "narration" / "narration.json").is_file()


def test_failure_midway_keeps_the_previous_files(tmp_path, fake):
    d = job(tmp_path)
    old = d / "narration" / "line_0.wav"
    old.write_bytes(b"old")
    fake.fail_at = 2
    with pytest.raises(TtsError, match="no device") as e:
        narrate(d, TtsClient(fake.url), TtsSettings())
    assert e.value.retryable
    assert old.read_bytes() == b"old" and not (d / "narration" / "narration.json").exists()


@pytest.mark.parametrize("lines", [None, [{"text": "a"}], [{"text": " ", "start": 0, "end": 1}], ["x"]])
def test_bad_script_is_rejected(tmp_path, lines):
    with pytest.raises(TtsError) as e:
        narrate(job(tmp_path, lines=lines), TtsClient("http://127.0.0.1:1"), TtsSettings())
    assert not e.value.retryable


@pytest.mark.parametrize("data", [b"not audio", wav(1, rate=24000), wav(1, channels=2), wav(0)])
def test_only_48k_mono_wav_is_accepted(data):
    with pytest.raises(TtsError):
        wav_duration(data)


def test_unreachable_service_is_retryable():
    with pytest.raises(TtsError) as e:
        TtsClient("http://127.0.0.1:1").speech("a", TtsSettings().voices["en"])
    assert e.value.retryable


def test_predict_duration_and_bearer_token(fake, monkeypatch):
    monkeypatch.setenv("LSS_TTS_URL", fake.url)
    monkeypatch.setenv("LSS_TTS_API_KEY", "k")
    settings = TtsSettings()
    assert TtsClient.from_settings(settings).predict_duration("a", settings.voices["en"]) == 2.5
    assert fake.auth == ["Bearer k"]


def test_cli_job_and_say(tmp_path, fake, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LSS_TTS_URL", fake.url)
    assert main(["tts", str(job(tmp_path))]) == 0
    assert "OVER by 0.4 s" in capsys.readouterr().out
    assert main(["tts", "say", "hello", "--lang", "en", "-o", "x.wav"]) == 0
    assert wav_duration((tmp_path / "x.wav").read_bytes()) == 1.5
    assert main(["tts", "say", "hello"]) == 2
    assert main(["tts", "job1", "text"]) == 2
    monkeypatch.setenv("LSS_TTS_URL", "http://127.0.0.1:1")
    assert main(["tts", "say", "hello", "--lang", "en"]) == 75


def config(**placement):
    gpus = {
        f"gpu{i}": {"uuid": f"GPU-00000000-0000-0000-0000-00000000000{i}", "slot": f"llm-{'abc'[i]}"} for i in (0, 1)
    }
    return {
        "allow_cpu_fallback": True,
        "gpus": gpus,
        "placement": {"text_llm": ["gpu0"], "vlm": ["gpu1"], "asr": ["gpu1", "cpu"], **placement},
        "models": {"text_llm": {"file": "t.gguf"}, "vlm": {"file": "v.gguf", "mmproj": "m.gguf"}},
    }


def test_config_placement_tts_defaults_to_asr_order():
    cfg = Config.model_validate(config())
    assert [c.name for c in candidates_for(cfg, task="tts")] == ["gpu1", "cpu"]
    cfg = Config.model_validate(config(tts=["gpu0", "gpu1"]))
    assert [c.name for c in candidates_for(cfg, task="tts")] == ["gpu0", "gpu1", "cpu"]
    with pytest.raises(ValueError, match="unknown GPU 'gpu9' in placement.tts"):
        Config.model_validate(config(tts=["gpu9"]))


def test_default_voices_are_fast_and_custom_voices_are_normal_speed():
    voices = TtsSettings().voices
    assert all(1.5 <= v.speed <= 2.0 and v.seed == voices["ja"].seed for v in voices.values())
    assert TtsSettings(voices={"fr": {"voice_caption": "x"}}).voices["fr"].speed == 1.0


def test_config_voices_extend_the_built_in_ones():
    cfg = Config.model_validate(config() | {"tts": {"voices": {"fr": {"voice_caption": "x"}}}})
    assert set(cfg.tts.voices) == {"ja", "en", "fr"}
