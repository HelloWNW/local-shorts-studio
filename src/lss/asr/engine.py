"""One ASR pass over decoded 16 kHz mono audio: VAD -> speechless check -> language -> transcript.

The model and VAD are passed in, so this runs with fakes in tests and with faster-whisper in the worker.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from lss.asr.core import DEFAULT_MIN_SPEECH_RATIO, aggregate_language, is_speechless, pick_windows, speech_ratio

SAMPLE_RATE = 16000
LANG_WINDOW_SEC = 30.0  # Whisper's input length
LANG_MAX_WINDOWS = 3


def _concat(parts: list[Any]) -> Any:
    if not parts:
        return []
    if hasattr(parts[0], "dtype"):  # numpy arrays from the real decoder
        import numpy as np

        return np.concatenate(parts)
    return [x for p in parts for x in p]


def _seg_dict(seg: Any) -> dict:
    words = [
        {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word, "probability": round(w.probability, 4)}
        for w in (seg.words or [])
    ]
    return {"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text.strip(), "words": words}


def transcribe_audio(
    audio: Sequence[float],
    *,
    load_model: Callable[[], Any],
    vad: Callable[[Any], list[tuple[float, float]]],
    language: str | None = None,
    min_speech_ratio: float = DEFAULT_MIN_SPEECH_RATIO,
    beam_size: int = 5,
) -> dict:
    """Return the result record fields for one clip (no device info; the worker adds that)."""
    timings: dict[str, float] = {}
    duration = len(audio) / SAMPLE_RATE
    out: dict[str, Any] = {
        "duration_sec": round(duration, 3),
        "speech_ratio": 0.0,
        "speechless": False,
        "language": language,
        "language_confidence": None,
        "language_forced": language is not None,
        "segments": [],
        "warnings": [],
        "timings": timings,
    }

    t = time.monotonic()
    speech = vad(audio)
    timings["vad_sec"] = round(time.monotonic() - t, 3)
    out["speech_ratio"] = round(speech_ratio(speech, duration), 4)
    if is_speechless(out["speech_ratio"], min_speech_ratio):
        out["speechless"] = True
        out["language"] = None
        out["language_forced"] = False
        out["warnings"].append(f"speechless: speech covers {out['speech_ratio']:.1%} (< {min_speech_ratio:.0%})")
        return out

    t = time.monotonic()
    model = load_model()
    timings["load_sec"] = round(time.monotonic() - t, 3)

    t = time.monotonic()
    if language is None:
        # Detect on speech-only audio (README §7.4), spread over the clip, not just the first 30 s.
        speech_audio = _concat([audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)] for s, e in speech])
        windows = pick_windows(len(speech_audio) / SAMPLE_RATE, LANG_WINDOW_SEC, LANG_MAX_WINDOWS)
        probs = []
        for s, e in windows:
            _, _, all_probs = model.detect_language(audio=speech_audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)])
            probs.append(all_probs)
        lang, conf, warns = aggregate_language(probs)
        out.update(language=lang, language_confidence=round(conf, 4))
        out["warnings"].extend(warns)
    timings["language_sec"] = round(time.monotonic() - t, 3)

    t = time.monotonic()
    segments, _info = model.transcribe(
        audio, language=out["language"], vad_filter=True, word_timestamps=True, beam_size=beam_size
    )
    out["segments"] = [_seg_dict(s) for s in segments]  # generator: decoding happens here
    timings["transcribe_sec"] = round(time.monotonic() - t, 3)
    return out
