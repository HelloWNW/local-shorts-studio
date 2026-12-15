"""Client for the tts service: narration/script.json -> narration/line_<i>.wav + narration.json. Stdlib only."""

from __future__ import annotations

import http.client
import io
import json
import os
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

from lss.config import TtsSettings, TtsVoice

ENGINE = "irodori-tts-v5"
CREDIT = "Irodori-TTS (Aratako, MIT)"
SAMPLE_RATE = 48_000
DEVICE_HEADER = "X-LSS-TTS-Device"
PRIORITY_HEADER = "X-LSS-Priority"  # "preview": served before queued job lines


class TtsError(RuntimeError):
    """`retryable`: the service was unreachable or no device worked; the same request may succeed later."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


def voice_for(settings: TtsSettings, lang: str) -> TtsVoice:
    try:
        return settings.voices[lang]
    except KeyError:
        known = ", ".join(sorted(settings.voices))
        raise TtsError(f"no tts voice for language '{lang}' (tts.voices has: {known})") from None


def wav_duration(data: bytes) -> float:
    """Seconds of audio; raises TtsError unless it is 48 kHz mono WAV with samples in it."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            rate, channels, frames = w.getframerate(), w.getnchannels(), w.getnframes()
    except (wave.Error, EOFError) as e:
        raise TtsError(f"tts service returned no valid WAV: {e}") from e
    if rate != SAMPLE_RATE or channels != 1 or frames == 0:
        raise TtsError(f"expected 48 kHz mono audio, got {rate} Hz, {channels} channel(s), {frames} frames")
    return round(frames / rate, 3)


class TtsClient:
    def __init__(self, url: str, *, api_key: str | None = None, timeout: float = 900.0):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: TtsSettings) -> TtsClient:
        return cls(os.environ.get("LSS_TTS_URL") or settings.url, api_key=os.environ.get("LSS_TTS_API_KEY") or None)

    def _post(self, path: str, payload: dict, *, preview: bool = False) -> tuple[bytes, dict[str, str]]:
        headers = {"Content-Type": "application/json"}
        if preview:
            headers[PRIORITY_HEADER] = "preview"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as e:
            raise TtsError(f"tts service: HTTP {e.code}: {_message(e.read())}", retryable=e.code == 503) from e
        except (OSError, http.client.HTTPException) as e:
            raise TtsError(f"tts service unreachable at {self.url}: {e}", retryable=True) from e

    @staticmethod
    def payload(text: str, voice: TtsVoice) -> dict:
        irodori = {"voice_caption": voice.voice_caption, "style_caption": voice.style_caption, "seed": voice.seed}
        irodori["reference"] = voice.reference
        return {
            "model": "irodori-tts",
            "input": (voice.tag or "") + text,
            "voice": "none",
            "response_format": "wav",
            "speed": voice.speed,
            "irodori": {k: v for k, v in irodori.items() if v is not None},
        }

    def speech(self, text: str, voice: TtsVoice, *, preview: bool = False) -> tuple[bytes, str | None]:
        """(48 kHz mono WAV, device used). `preview`: the next turn on the model, ahead of waiting job lines."""
        data, headers = self._post("/v1/audio/speech", self.payload(text, voice), preview=preview)
        device = next((v for k, v in headers.items() if k.lower() == DEVICE_HEADER.lower()), None)
        return data, device

    def predict_duration(self, text: str, voice: TtsVoice) -> float:
        """Predicted seconds, without synthesizing: cheap enough for the script's fit loop."""
        data, _ = self._post("/v1/audio/speech/duration", self.payload(text, voice))
        try:
            return float(json.loads(data)["seconds"])
        except (ValueError, KeyError, TypeError) as e:
            raise TtsError(f"tts service returned no duration: {data[:200]!r}") from e


def _message(body: bytes) -> str:
    try:
        return str(json.loads(body)["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return body[:200].decode("utf-8", "replace")


def _read_script(path: Path) -> dict:
    try:
        script = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise TtsError(f"cannot read {path}: {e}") from e
    except ValueError as e:
        raise TtsError(f"{path} is not valid JSON: {e}") from e
    lines = script.get("lines") if isinstance(script, dict) else None
    if not isinstance(lines, list):
        raise TtsError(f"{path} has no 'lines' list")
    for i, line in enumerate(lines):
        ok = isinstance(line, dict) and isinstance(line.get("text"), str) and line["text"].strip()
        if not ok or not all(isinstance(line.get(k), int | float) for k in ("start", "end")):
            raise TtsError(f"{path}: line {i} needs text, start and end")
    return script


def narrate(job_dir: str | Path, client: TtsClient, settings: TtsSettings, *, lang: str | None = None) -> dict:
    """Voice every line of <job>/narration/script.json. Returns what is written to narration.json.

    A script without lines is valid (a clip that needs no voice-over): no request is made.
    """
    out = Path(job_dir) / "narration"
    script = _read_script(out / "script.json")
    lang = lang or script.get("lang")
    if not lang:
        raise TtsError("script.json has no 'lang'; pass one")
    voice = voice_for(settings, lang)
    t0 = time.monotonic()
    audio: list[bytes] = []
    lines: list[dict] = []
    line_sec: list[float] = []
    devices: list[str] = []
    for i, line in enumerate(script["lines"]):
        t = time.monotonic()
        data, device = client.speech(line["text"].strip(), voice)
        line_sec.append(round(time.monotonic() - t, 3))
        if device and device not in devices:
            devices.append(device)
        audio.append(data)
        lines.append(
            {
                "i": i,
                "start": line["start"],
                "end": line["end"],
                "text": line["text"].strip(),
                "wav": f"narration/line_{i}.wav",
                "duration": wav_duration(data),
            }
        )
    result = {
        "lang": lang,
        "voice": voice.model_dump(),
        "lines": lines,
        "engine": ENGINE,
        "device": ",".join(devices) or None,  # more than one only when a device failed midway
        "timings": {
            "total_sec": round(time.monotonic() - t0, 3),
            "line_sec": line_sec,
            "audio_sec": round(sum(x["duration"] for x in lines), 3),
        },
    }
    # Write only once every line is voiced, so a failed run never leaves a mix of old and new audio.
    for stale in out.glob("line_*.wav"):
        stale.unlink()
    for i, data in enumerate(audio):
        (out / f"line_{i}.wav").write_bytes(data)
    tmp = out / "narration.json.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(out / "narration.json")
    return result
