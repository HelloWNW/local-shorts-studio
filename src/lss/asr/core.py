"""ASR pure logic: speech coverage, speechless flag, language detection (windows, chunks, mixed-language runs),
scripts and the Hindi/Urdu guard."""

from __future__ import annotations

import unicodedata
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


# ---------- per-chunk language detection and mixed-language runs (docs/decisions/subtitle-approach.md) ----------


def language_chunks(speech: Iterable[tuple[float, float]], max_speech_sec: float = 30.0) -> list[tuple[float, float]]:
    """Group VAD speech intervals (in time order) into chunks holding at most max_speech_sec of speech.

    Chunk bounds fall on speech intervals, so a later split by language cuts in a pause. A single interval
    longer than max_speech_sec is cut into pieces.
    """
    pieces: list[tuple[float, float]] = []
    for s, e in sorted(speech):
        while e - s > max_speech_sec:
            pieces.append((s, s + max_speech_sec))
            s += max_speech_sec
        if e > s:
            pieces.append((s, e))
    chunks: list[tuple[float, float]] = []
    cur: list[tuple[float, float]] = []
    total = 0.0
    for s, e in pieces:
        if cur and total + (e - s) > max_speech_sec + 1e-9:
            chunks.append((cur[0][0], cur[-1][1]))
            cur, total = [], 0.0
        cur.append((s, e))
        total += e - s
    if cur:
        chunks.append((cur[0][0], cur[-1][1]))
    return chunks


def pick_detect_indices(n: int, cap: int) -> list[int]:
    """Which of n chunks get language detection: all if n <= cap, else cap evenly spaced (first and last kept)."""
    if n <= cap:
        return list(range(n))
    if cap <= 1:
        return [0]
    return sorted({round(i * (n - 1) / (cap - 1)) for i in range(cap)})


def language_runs(
    chunks: Sequence[tuple[float, float]],
    detections: Sequence[tuple[str, float] | None],
    *,
    min_run_sec: float = 10.0,
    min_share: float = 0.15,
    min_p: float = 0.5,
) -> list[dict]:
    """Contiguous same-language runs over the chunks: [{start, end, language, speech_sec}].

    Chunks without a detection take the nearest detected chunk's language; detections below min_p take the
    majority language. A language whose run is shorter than min_run_sec, or whose total share is below
    min_share, is absorbed into its longer neighbour, so one noisy chunk never splits the transcript.
    """
    n = len(chunks)
    if n == 0:
        return []
    dur = [e - s for s, e in chunks]
    weight: dict[str, float] = {}
    for d, det in zip(dur, detections, strict=True):
        if det and det[1] >= min_p:
            weight[det[0]] = weight.get(det[0], 0.0) + d
    majority = max(weight, key=weight.get) if weight else None
    detected = [i for i, det in enumerate(detections) if det]
    labels: list[str | None] = []
    for i, det in enumerate(detections):
        if det is None:
            near = min(detected, key=lambda j: (abs(j - i), j > i)) if detected else None
            det = detections[near] if near is not None else None
        labels.append(det[0] if det and det[1] >= min_p else majority)

    def merge(lbls: list[str | None]) -> list[list]:
        runs: list[list] = []  # [start_idx, end_idx_exclusive, lang]
        for i, lang in enumerate(lbls):
            if runs and runs[-1][2] == lang:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1, lang])
        return runs

    runs = merge(labels)
    total = sum(dur) or 1.0
    while len(runs) > 1:
        share = {}
        for a, b, lang in runs:
            share[lang] = share.get(lang, 0.0) + sum(dur[a:b])
        small = [
            (sum(dur[a:b]), k)
            for k, (a, b, lang) in enumerate(runs)
            if sum(dur[a:b]) < min_run_sec or share[lang] / total < min_share
        ]
        if not small:
            break
        _, k = min(small)
        neigh = [m for m in (k - 1, k + 1) if 0 <= m < len(runs)]
        m = max(neigh, key=lambda x: sum(dur[runs[x][0] : runs[x][1]]))
        a, b, _ = runs[k]
        for i in range(a, b):
            labels[i] = runs[m][2]
        runs = merge(labels)
    return [
        {"start": chunks[a][0], "end": chunks[b - 1][1], "language": lang, "speech_sec": round(sum(dur[a:b]), 3)}
        for a, b, lang in runs
    ]


def aggregate_weighted(
    prob_lists: Sequence[Sequence[tuple[str, float]]], weights: Sequence[float]
) -> tuple[str, float, dict[str, float]]:
    """Duration-weighted average of per-chunk language probabilities -> (language, confidence, all probs)."""
    if not prob_lists:
        raise ValueError("no speech chunks to detect the language on")
    total = sum(weights) or float(len(prob_lists))
    ws = weights if sum(weights) else [1.0] * len(prob_lists)
    probs: dict[str, float] = {}
    for pl, w in zip(prob_lists, ws, strict=True):
        for lang, p in pl:
            probs[lang] = probs.get(lang, 0.0) + p * w / total
    lang = max(probs, key=probs.get)
    return lang, probs[lang], probs


# ---------- scripts and near-twin languages (Hindi/Urdu) ----------

_SCRIPT_PREFIX = {
    "LATIN": "Latn", "DEVANAGARI": "Deva", "ARABIC": "Arab", "HIRAGANA": "Jpan", "KATAKANA": "Jpan",
    "CJK": "Hani", "HANGUL": "Hang", "CYRILLIC": "Cyrl", "HEBREW": "Hebr", "THAI": "Thai", "GREEK": "Grek",
}  # fmt: skip
TWINS = {"hi": ("ur", "Deva"), "ur": ("hi", "Arab")}  # language -> (twin, own script)
TWIN_MARGIN = 0.3


def _script_counts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        for prefix, script in _SCRIPT_PREFIX.items():
            if name.startswith(prefix):
                counts[script] = counts.get(script, 0) + 1
                break
    return counts


def detect_script(text: str) -> str | None:
    """Dominant script of the letters in text (ISO 15924-style code); kana anywhere makes it Jpan."""
    counts = _script_counts(text or "")
    if not counts:
        return None
    if counts.get("Jpan"):
        counts["Jpan"] += counts.pop("Hani", 0)
    return max(counts, key=counts.get)


def script_hint(texts: Iterable[str | None], scripts: tuple[str, ...] = ("Deva", "Arab")) -> str | None:
    """Which of `scripts` dominates the given texts (title, description), or None if none appears."""
    counts = _script_counts(" ".join(t for t in texts if t))
    found = {s: counts.get(s, 0) for s in scripts if counts.get(s)}
    return max(found, key=found.get) if found else None


def resolve_twins(
    lang: str,
    probs: dict[str, float],
    *,
    hint_script: str | None,
    hint_languages: Sequence[str],
    default: str | None,
    margin: float = TWIN_MARGIN,
) -> tuple[str, str | None]:
    """Hindi vs Urdu: when the two are within `margin`, pick by subtitle-track language, then title/description
    script, then the configured default. Returns (language, warning or None)."""
    if lang not in TWINS:
        return lang, None
    twin = TWINS[lang][0]
    p, q = probs.get(lang, 0.0), probs.get(twin, 0.0)
    if p - q > margin:
        return lang, None
    head = f"script_ambiguous: {lang}/{twin} {p:.2f}/{q:.2f}; "
    for cand in hint_languages:
        if cand in (lang, twin):
            return cand, head + f"chose {cand} from the subtitle track language"
    for cand in (lang, twin):
        if hint_script and TWINS[cand][1] == hint_script:
            return cand, head + f"chose {cand} from the title/description script"
    if default in (lang, twin):
        return default, head + f"chose {default} (asr.hi_ur_default)"
    return lang, head + f"kept {lang} (no hint)"


# ---------- locating a language switch inside a chunk ----------


def find_switch(windows: Sequence[tuple[float, float, str]], a: str, b: str) -> float | None:
    """Time where language a turns into b, from short overlapping detection windows (start, end, language) in time
    order: midway between the centre of the last `a` window and the next window. None if b never follows a."""
    if not any(lang == b for _, _, lang in windows):
        return None
    last_a = max((i for i, (_, _, lang) in enumerate(windows) if lang == a), default=None)
    if last_a is None:
        return windows[0][0]
    if last_a == len(windows) - 1:
        return None

    def centre(i: int) -> float:
        return (windows[i][0] + windows[i][1]) / 2

    return (centre(last_a) + centre(last_a + 1)) / 2


def pause_gaps(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """Silences between speech intervals (from a fine VAD pass)."""
    out, prev_end = [], None
    for s, e in sorted(intervals):
        if prev_end is not None and s > prev_end:
            out.append((prev_end, s))
        prev_end = e if prev_end is None else max(prev_end, e)
    return out


def snap_to_pause(t: float, gaps: Sequence[tuple[float, float]], max_shift: float = 3.0) -> float:
    """Move a cut to the nearest pause within max_shift: a short pause's middle, or a long pause's nearest edge."""
    best, best_d = t, max_shift + 1e-9
    for gs, ge in gaps:
        point = (gs + ge) / 2 if ge - gs <= 1.0 else min(max(t, gs), ge)
        if abs(point - t) < best_d:
            best, best_d = point, abs(point - t)
    return best
