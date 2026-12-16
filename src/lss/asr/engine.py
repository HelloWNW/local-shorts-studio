"""One ASR pass over decoded 16 kHz mono audio: VAD -> speechless check -> language -> transcript.

Language is detected per chunk of speech (in time order), so audio that switches language is split into
same-language runs and each run is transcribed with its language forced. A manual platform subtitle track in
the spoken language replaces transcription when it passes the checks in lss.asr.platform. Sentences and cues
are built from word timestamps (lss.asr.segment). See docs/decisions/subtitle-approach.md.

The model and VAD are passed in, so this runs with fakes in tests and with faster-whisper in the worker.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from lss.asr import voices
from lss.asr.core import (
    DEFAULT_MIN_SPEECH_RATIO,
    LOW_LANGUAGE_CONFIDENCE,
    aggregate_weighted,
    find_switch,
    is_speechless,
    language_chunks,
    language_runs,
    pause_gaps,
    pick_detect_indices,
    resolve_twins,
    snap_to_pause,
    speech_ratio,
)
from lss.asr.platform import check_track, normalize_lang
from lss.asr.segment import NO_SPACE_LANGS, build_cues, build_sentences, cap_words, unlikely

SAMPLE_RATE = 16000
LANG_CHUNK_SEC = 10.0  # speech per language-ID chunk: short enough to see a switch, long enough to be reliable
LANG_MAX_DETECT = 60  # detections per clip; other chunks take the nearest detected language
SWITCH_WIN_SEC, SWITCH_STEP_SEC = 3.0, 1.0  # finer windows around a language boundary
SWITCH_SNAP_SEC = 1.0  # move the cut to a pause at most this far


def _concat(parts: list[Any]) -> Any:
    if not parts:
        return []
    if hasattr(parts[0], "dtype"):  # numpy arrays from the real decoder
        import numpy as np

        return np.concatenate(parts)
    return [x for p in parts for x in p]


def _slice(audio: Any, start: float, end: float) -> Any:
    return audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]


def _seg_dict(seg: Any, offset: float = 0.0) -> dict:
    words = [
        {
            "start": round(w.start + offset, 3),
            "end": round(w.end + offset, 3),
            "word": w.word,
            "probability": round(w.probability, 4),
        }
        for w in (seg.words or [])
    ]
    return {
        "start": round(seg.start + offset, 3),
        "end": round(seg.end + offset, 3),
        "text": seg.text.strip(),
        "words": words,
    }


def _empty_result(duration: float, language: str | None) -> dict:
    return {
        "duration_sec": round(duration, 3),
        "speech_ratio": 0.0,
        "speechless": False,
        "language": language,
        "language_confidence": None,
        "language_forced": language is not None,
        "language_windows": [],
        "language_runs": [],
        "source": "asr",
        "platform_track": None,
        "segments": [],
        "words": [],
        "voices": [],
        "diarizer": None,
        "sentences": [],
        "cues": [],
        "warnings": [],
        "timings": {},
    }


def detect_languages(model: Any, audio: Any, speech: Sequence[tuple[float, float]]) -> tuple[list, list, list]:
    """Language ID per chunk of speech-only audio. Returns (chunks, detection per chunk or None, windows)."""
    chunks = language_chunks(speech, LANG_CHUNK_SEC)
    detections: list[tuple[str, float, list] | None] = [None] * len(chunks)
    windows = []
    for i in pick_detect_indices(len(chunks), LANG_MAX_DETECT):
        cs, ce = chunks[i]
        parts = [_slice(audio, max(s, cs), min(e, ce)) for s, e in speech if e > cs and s < ce]
        lang, p, all_probs = model.detect_language(audio=_concat(parts))
        detections[i] = (lang, p, list(all_probs))
        windows.append({"start": round(cs, 3), "end": round(ce, 3), "language": lang, "p": round(p, 4)})
    return chunks, detections, windows


def _run_probs(run: dict, chunks: Sequence, detections: Sequence) -> dict[str, float]:
    idx = [
        i for i, (s, e) in enumerate(chunks) if detections[i] and s >= run["start"] - 1e-9 and e <= run["end"] + 1e-9
    ]
    if not idx:
        return {}
    return aggregate_weighted([detections[i][2] for i in idx], [chunks[i][1] - chunks[i][0] for i in idx])[2]


def refine_boundaries(
    model: Any, audio: Any, runs: list[dict], chunks: Sequence[tuple[float, float]], gaps: Sequence
) -> None:
    """Move each boundary between language runs to where the language actually switches: detect on short
    overlapping windows over the two chunks next to the boundary, then snap the cut to the nearest pause."""
    for r1, r2 in zip(runs, runs[1:], strict=False):
        lo = max((s for s, _ in chunks if r1["start"] - 1e-9 <= s < r1["end"]), default=r1["start"])
        hi = min((e for _, e in chunks if r2["start"] < e <= r2["end"] + 1e-9), default=r2["end"])
        wins, t = [], lo
        while t + SWITCH_WIN_SEC <= hi + 1e-9:
            lang, _p, _all = model.detect_language(audio=_slice(audio, t, t + SWITCH_WIN_SEC))
            wins.append((t, t + SWITCH_WIN_SEC, lang))
            t += SWITCH_STEP_SEC
        switch = find_switch(wins, r1["language"], r2["language"])
        if switch is None:
            continue
        cut = min(max(snap_to_pause(switch, gaps, SWITCH_SNAP_SEC), r1["start"] + 0.5), r2["end"] - 0.5)
        if r1["end"] <= cut <= r2["start"]:
            continue  # already in the silence between the runs
        r1["end"] = r2["start"] = round(cut, 3)


def track_transcript(cues: Sequence[dict], language: str | None) -> tuple[list[dict], list[dict]]:
    """Sentences and cues from a platform track (cue timing only, no words). Sentences index cues via `cues`."""
    sep = "" if language in NO_SPACE_LANGS else " "
    pseudo = [{"start": c["start"], "end": c["end"], "word": sep + c["text"].replace("\n", sep)} for c in cues]
    sentences = build_sentences(pseudo, language, pause_sec=1.5)
    for s in sentences:
        s["cues"] = s.pop("words")
    out_cues = [{"start": c["start"], "end": c["end"], "text": c["text"], "sentences": []} for c in cues]
    for s in sentences:
        for k in range(*s["cues"]):
            out_cues[k]["sentences"].append(s["id"])
    return sentences, out_cues


def drop_unlikely(out: dict, words_lang: list[str | None]) -> None:
    """Cap stretched words, then remove the sentences that are probably not speech from `out["words"]` (and the matching
    entries of `words_lang`). Nothing left: the clip is speechless."""
    words = cap_words(out["words"])
    keep: list[int] = []
    for s in build_sentences(words, out["language"], word_languages=words_lang):
        i, j = s["words"]
        if reason := unlikely(words[i:j]):
            out["warnings"].append(f"dropped {s['text']!r} at {s['start']:.1f}-{s['end']:.1f} s: {reason}")
        else:
            keep += range(i, j)
    if words and not keep:
        out.update(speechless=True, language=None, language_forced=False)
        out["warnings"].append("speechless: no sentence is likely to be speech")
    out["words"] = [words[k] for k in keep]
    words_lang[:] = [words_lang[k] for k in keep]


def label_voices(out: dict, audio: Any, diarizers: Sequence[tuple[str, Callable[[], voices.Diarizer]]]) -> None:
    """Put a voice id on every word (platform tracks: every cue) and `out["voices"]`, with the first backend that
    works. A failure here (model not downloaded) only costs the speaker labels."""
    items = out["words"] if out["words"] is not None else out["cues"]
    if not items:
        return
    words = [{"start": x["start"], "end": x["end"], "word": x.get("word", x.get("text", ""))} for x in items]
    t = time.monotonic()
    for name, load in diarizers:
        try:
            ids = load()(audio, words)
        except Exception as e:  # noqa: BLE001  the transcript is worth more than the labels
            out["warnings"].append(
                f"no speaker detection with {name}: {type(e).__name__}: {' '.join(str(e).split())[:200]}"
            )
            continue
        for x, voice in zip(items, ids, strict=True):
            if voice:
                x["voice"] = voice
        out["voices"] = voices.summary(words, ids)
        out["diarizer"] = name
        out["timings"]["voices_sec"] = round(time.monotonic() - t, 3)
        return


def _segment_voices(out: dict) -> None:
    for seg in out["segments"]:
        heard = [w["voice"] for w in out["words"] if w.get("voice") and seg["start"] <= w["start"] < seg["end"]]
        if heard:
            seg["voice"] = max(heard, key=heard.count)


def transcribe_audio(
    audio: Sequence[float],
    *,
    load_model: Callable[[], Any],
    vad: Callable[[Any], list[tuple[float, float]]],
    language: str | None = None,
    min_speech_ratio: float = DEFAULT_MIN_SPEECH_RATIO,
    beam_size: int = 5,
    hints: dict | None = None,
    twin_default: str | None = None,
    platform_tracks: Sequence[dict] | None = None,
    pauses: Callable[[Any], list[tuple[float, float]]] | None = None,
    diarizers: Sequence[tuple[str, Callable[[], voices.Diarizer]]] = (),
) -> dict:
    """Return the result record fields for one clip (no device info; the worker adds that).

    hints: {"script": "Arab"|"Deva"|None, "languages": [...]} for the Hindi/Urdu guard (from the bundle's title,
    description and subtitle tracks). platform_tracks: manual tracks [{"file", "lang", "cues"}] from the bundle.
    diarizers: (name, loader) of the speaker backends to try (lss.asr.voices); none: no voice ids.
    pauses: a fine VAD (short silences kept) used only to place a cut between languages; default: `vad`.
    """
    hints = hints or {}
    timings: dict[str, float] = {}
    duration = len(audio) / SAMPLE_RATE
    out = _empty_result(duration, language)
    out["timings"] = timings

    t = time.monotonic()
    speech = vad(audio)
    timings["vad_sec"] = round(time.monotonic() - t, 3)
    out["speech_ratio"] = round(speech_ratio(speech, duration), 4)
    if is_speechless(out["speech_ratio"], min_speech_ratio):
        out.update(speechless=True, language=None, language_forced=False)
        out["warnings"].append(f"speechless: speech covers {out['speech_ratio']:.1%} (< {min_speech_ratio:.0%})")
        return out

    t = time.monotonic()
    model = load_model()
    timings["load_sec"] = round(time.monotonic() - t, 3)

    t = time.monotonic()
    if language is not None:
        runs = [{"start": 0.0, "end": duration, "language": language, "speech_sec": None}]
    else:
        chunks, detections, windows = detect_languages(model, audio, speech)
        out["language_windows"] = windows
        idx = [i for i, d in enumerate(detections) if d]
        lang, conf, probs = aggregate_weighted(
            [detections[i][2] for i in idx], [chunks[i][1] - chunks[i][0] for i in idx]
        )
        runs = language_runs(chunks, [(d[0], d[1]) if d else None for d in detections])
        for r in runs:
            r["language"] = r["language"] or lang
            r["language"], warn = resolve_twins(
                r["language"],
                _run_probs(r, chunks, detections) or probs,
                hint_script=hints.get("script"),
                hint_languages=[normalize_lang(x) for x in hints.get("languages", [])],
                default=twin_default,
            )
            if warn:
                out["warnings"].append(warn)
        main = max(runs, key=lambda r: r["speech_sec"] or 0)["language"]
        out.update(language=main, language_confidence=round(probs.get(main, conf), 4))
        if out["language_confidence"] < LOW_LANGUAGE_CONFIDENCE:
            out["warnings"].append(
                f"low language confidence: {main} {out['language_confidence']:.2f} (< {LOW_LANGUAGE_CONFIDENCE}); "
                "consider --language"
            )
        if len(runs) > 1:
            refine_boundaries(model, audio, runs, chunks, pause_gaps((pauses or vad)(audio)))
            parts = ", ".join(f"{r['language']} {r['start']:.1f}-{r['end']:.1f} s" for r in runs)
            out["warnings"].append(f"mixed_language: {parts}")
    out["language_runs"] = [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in runs]
    timings["language_sec"] = round(time.monotonic() - t, 3)

    # A manual platform track in the spoken language replaces transcription when it passes the checks.
    if len(runs) == 1:
        for track in platform_tracks or []:
            if normalize_lang(track.get("lang")) != out["language"]:
                continue
            reasons = check_track(
                track["cues"], track_lang=track.get("lang"), spoken_lang=out["language"], speech=speech
            )
            if reasons:
                out["warnings"].append(f"platform track {track.get('file')} not used: {'; '.join(reasons)}")
                continue
            out["sentences"], out["cues"] = track_transcript(track["cues"], out["language"])
            out.update(source="platform_manual", platform_track=track.get("file"), words=None)
            label_voices(out, audio, diarizers)
            for s in out["sentences"]:
                if voice := out["cues"][s["cues"][0]].get("voice"):
                    s["voice"] = voice
            return out

    t = time.monotonic()
    words_lang: list[str | None] = []
    for r in runs:
        whole = len(runs) == 1
        clip = audio if whole else _slice(audio, r["start"], r["end"])
        offset = 0.0 if whole else r["start"]
        segments, _info = model.transcribe(
            clip, language=r["language"], vad_filter=True, word_timestamps=True, beam_size=beam_size
        )
        for s in segments:  # generator: decoding happens here
            d = _seg_dict(s, offset)
            out["segments"].append(d)
            out["words"].extend(d["words"])
            words_lang.extend([r["language"]] * len(d["words"]))
    timings["transcribe_sec"] = round(time.monotonic() - t, 3)
    drop_unlikely(out, words_lang)
    label_voices(out, audio, diarizers)
    _segment_voices(out)
    out["sentences"] = build_sentences(out["words"], out["language"], word_languages=words_lang)
    out["cues"] = build_cues(out["sentences"], out["words"])
    return out
