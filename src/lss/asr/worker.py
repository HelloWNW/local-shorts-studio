"""ASR worker process: `python -m lss.asr.worker <request.json> <result.json>`, or `--serve` to stay resident.

With `--serve` it reads one request per line on stdin and answers one JSON line each on stdout, keeping the model
loaded in between (loading can take far longer than transcribing a short clip).

Started by the runner with CUDA_VISIBLE_DEVICES set to one GPU UUID (or empty for CPU), so the
chosen GPU is always CUDA device 0 here and index order on the host never matters.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

from lss.asr.core import DEFAULT_MIN_SPEECH_RATIO
from lss.asr.engine import SAMPLE_RATE, transcribe_audio
from lss.asr.voices import backends


def decode_audio(path: str) -> Any:
    """Any audio/video file -> 16 kHz mono float32 numpy array (first audio stream).

    Own decoder instead of faster_whisper.decode_audio, which passes an argument newer PyAV removed.
    """
    import av
    import numpy as np

    chunks = []
    with av.open(path, mode="r") as container:
        if not container.streams.audio:
            raise RuntimeError(f"no audio stream in {path}")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            frame.pts = None
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _vad(audio: Any, **options: Any) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    chunks = get_speech_timestamps(audio, VadOptions(**options))
    return [(c["start"] / SAMPLE_RATE, c["end"] / SAMPLE_RATE) for c in chunks]


def _pauses(audio: Any) -> list[tuple[float, float]]:
    """Fine VAD that keeps short silences (the default merges pauses under 2 s and pads speech by 0.4 s)."""
    return _vad(audio, min_silence_duration_ms=150, speech_pad_ms=30)


def _loader(model: str, device: str, compute_types: list[str], used: dict, cache: dict | None = None) -> Any:
    """`cache` keeps the latest model between requests: {"key", "model", "compute_type"}."""
    key = (model, device, tuple(compute_types))

    def load():
        if cache is not None:
            if cache.get("key") == key:
                used["compute_type"] = cache["compute_type"]
                return cache["model"]
            cache.clear()  # free the other model before loading this one
        loaded = fresh()
        if cache is not None:
            cache.update(key=key, model=loaded, compute_type=used["compute_type"])
        return loaded

    def fresh():
        from faster_whisper import WhisperModel

        if device == "cuda":
            import ctranslate2

            if ctranslate2.get_cuda_device_count() < 1:
                raise RuntimeError("no CUDA device visible to the worker (check CUDA_VISIBLE_DEVICES / driver)")
        errors = []
        for ct in compute_types:
            try:
                m = WhisperModel(model, device=device, device_index=0, compute_type=ct)
            except ValueError as e:  # compute type not supported on this device
                errors.append(f"{ct}: {e}")
                continue
            used["compute_type"] = ct
            return m
        raise RuntimeError("no supported compute type: " + "; ".join(errors))

    return load


def run_request(req: dict, cache: dict | None = None) -> dict:
    used: dict = {"compute_type": None}
    t = time.monotonic()
    audio = decode_audio(req["input"])
    decode_sec = round(time.monotonic() - t, 3)
    out = transcribe_audio(
        audio,
        load_model=_loader(req["model"], req["device"], list(req["compute_types"]), used, cache),
        vad=_vad,
        pauses=_pauses,
        diarizers=backends(),
        language=req.get("language"),
        min_speech_ratio=req.get("min_speech_ratio", DEFAULT_MIN_SPEECH_RATIO),
        hints=req.get("hints"),
        twin_default=req.get("twin_default"),
        platform_tracks=req.get("platform_tracks"),
    )
    out["compute_type"] = used["compute_type"]
    out["timings"] = {"decode_sec": decode_sec, **out["timings"]}
    return out


def serve(requests: Any, answers: Any) -> int:
    """One JSON request per line until EOF. A failed request is answered with {"error"}; the supervisor decides."""
    cache: dict = {}
    for line in requests:
        try:
            out = run_request(json.loads(line), cache)
        except Exception as e:  # noqa: BLE001
            out = {"error": f"{type(e).__name__}: {' '.join(str(e).split())}"}
        answers.write(json.dumps(out, ensure_ascii=False) + "\n")
        answers.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["--serve"]:
        # The answers get stdout for themselves: whatever a library prints goes to stderr.
        answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
        os.dup2(2, 1)
        return serve(sys.stdin, answers)
    if len(argv) != 2:
        print("usage: python -m lss.asr.worker <request.json> <result.json>", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        req = json.load(f)
    try:
        out = run_request(req)
    except Exception as e:  # one line for the runner's attempt log; the runner tries the next device
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1
    with open(argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
