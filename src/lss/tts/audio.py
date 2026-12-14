"""Speaking rate: the synthesized WAV is time-stretched with ffmpeg `atempo` (pitch kept).

The model has its own rate control (`duration_scale`), but it drops and garbles sounds well before 2x; stretching
normal speech stays clear (services/tts/README.md has the measurements).
"""

from __future__ import annotations

import io
import subprocess
import wave

SAMPLE_RATE = 48_000


class StretchError(RuntimeError):
    pass


def stretch(wav: bytes, rate: float) -> bytes:
    """48 kHz mono 16-bit WAV played `rate` times as fast."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0", "-af", f"atempo={rate}"]
    # Raw samples out: ffmpeg cannot write a WAV length into a pipe.
    cmd += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"]
    try:
        pcm = subprocess.run(cmd, input=wav, capture_output=True, timeout=60, check=True).stdout
    except (OSError, subprocess.SubprocessError) as e:
        detail = getattr(e, "stderr", None) or b""
        raise StretchError(f"ffmpeg atempo failed: {e} {detail[-300:].decode('utf-8', 'replace')}") from e
    if not pcm:
        raise StretchError("ffmpeg atempo returned no audio")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return out.getvalue()
