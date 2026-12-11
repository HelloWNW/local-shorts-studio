"""ASR pure logic: speech coverage, speechless flag, language-detection windows and voting."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

DEFAULT_MIN_SPEECH_RATIO = 0.10  # README §10 input.min_speech_ratio
LOW_LANGUAGE_CONFIDENCE = 0.5


def speech_ratio(intervals: Iterable[tuple[float, float]], duration: float) -> float:
    """Fraction of [0, duration] covered by speech intervals (overlaps merged)."""
    if duration <= 0:
        return 0.0
    covered = 0.0
    cur_start = cur_end = None
    for s, e in sorted((max(0.0, s), min(duration, e)) for s, e in intervals):
        if e <= s:
            continue
        if cur_end is None or s > cur_end:
            if cur_end is not None:
                covered += cur_end - cur_start
            cur_start, cur_end = s, e
        else:
            cur_end = max(cur_end, e)
    if cur_end is not None:
        covered += cur_end - cur_start
    return covered / duration


def is_speechless(ratio: float, min_speech_ratio: float = DEFAULT_MIN_SPEECH_RATIO) -> bool:
    return ratio < min_speech_ratio


def pick_windows(total: float, window: float = 30.0, max_windows: int = 3, min_len: float = 2.0):
    """Up to max_windows (start, end) windows over `total` seconds of speech-only audio.

    Full windows are spread evenly (first, ..., last); a trailing partial window is a candidate
    only if it is at least min_len long (or is all there is).
    """
    if total <= 0 or max_windows <= 0:
        return []
    n_full = int(total // window)
    wins = [(i * window, (i + 1) * window) for i in range(n_full)]
    tail = total - n_full * window
    if tail > 1e-9 and (tail >= min_len or not wins):
        wins.append((n_full * window, total))
    if len(wins) <= max_windows:
        return wins
    if max_windows == 1:
        return [wins[0]]
    step = (len(wins) - 1) / (max_windows - 1)
    return [wins[int(i * step + 0.5)] for i in range(max_windows)]


def aggregate_language(
    window_probs: Sequence[Sequence[tuple[str, float]]], min_confidence: float = LOW_LANGUAGE_CONFIDENCE
) -> tuple[str, float, list[str]]:
    """Average per-window language probabilities; return (language, confidence, warnings)."""
    if not window_probs:
        raise ValueError("no speech windows to detect the language on")
    totals: dict[str, float] = {}
    for probs in window_probs:
        for lang, p in probs:
            totals[lang] = totals.get(lang, 0.0) + p
    lang, total = max(totals.items(), key=lambda kv: kv[1])
    conf = total / len(window_probs)
    warnings = []
    if conf < min_confidence:
        warnings.append(f"low language confidence: {lang} {conf:.2f} (< {min_confidence}); consider --language")
    return lang, conf, warnings
