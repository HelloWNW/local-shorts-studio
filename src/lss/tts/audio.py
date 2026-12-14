"""Speaking rate: the synthesized WAV is time-stretched with ffmpeg `atempo` (pitch kept).

The model has its own rate control (`duration_scale`), but it drops and garbles sounds well before 2x; stretching
normal speech stays clear (services/tts/README.md has the measurements).
"""

from __future__ import annotations

import array
import io
import math
import subprocess
import sys
import wave

SAMPLE_RATE = 48_000
TAIL_SEC = 0.06
TAIL_DBFS = -25.0  # speech that ends by itself has faded well below this; louder means it was cut off


class StretchError(RuntimeError):
    pass


def ends_abruptly(wav: bytes) -> bool:
    """True when a 16-bit WAV is still loud in its last few milliseconds. False for anything unreadable."""
    try:
        with wave.open(io.BytesIO(wav), "rb") as w:
            if w.getsampwidth() != 2:
                return False
            n = min(w.getnframes(), int(w.getframerate() * TAIL_SEC))
            w.setpos(w.getnframes() - n)
            samples = array.array("h", w.readframes(n))
    except (wave.Error, EOFError):
        return False
    if not samples:
        return False
    if sys.byteorder == "big":
        samples.byteswap()
    rms = math.sqrt(sum(s * s for s in samples) / len(samples)) / 32768
    return rms > 10 ** (TAIL_DBFS / 20)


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
