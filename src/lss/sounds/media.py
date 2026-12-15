"""Check and convert an uploaded sound: only wav, mp3, ogg, flac and m4a, within the size and length limits of its
kind, to a 48 kHz stereo PCM wav at a fixed level (sfx: peak -1 dBFS; bgm: about -20 LUFS).

The container format is found from the file's first bytes, and ffprobe and ffmpeg are told that format (`-f`): they
never guess, so none of ffmpeg's other demuxers (playlists, concat lists, images...) is ever used on an upload. Only
the `file` protocol is allowed and the upload is passed as `file:<path>`. The original is never kept.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from lss.render import ffmpeg as ff


@dataclass(frozen=True)
class Limits:
    max_bytes: int
    max_sec: float


LIMITS = {"sfx": Limits(2 * 1024**2, 6.0), "bgm": Limits(25 * 1024**2, 240.0)}
DEMUXER = {"wav": "wav", "mp3": "mp3", "ogg": "ogg", "flac": "flac", "m4a": "mov"}  # format -> ffmpeg demuxer
SFX_PEAK_DB, BGM_LUFS, BGM_TP = -1.0, -20.0, -2.0
MAX_GAIN_DB = 30.0
TIMEOUT_SEC = 120.0
SILENT_DB = -70.0


class UploadError(ValueError):
    """The upload is refused; the message says why, for the user."""


def sniff(head: bytes) -> str | None:
    """wav, mp3, ogg, flac or m4a from the first bytes of a file; None for anything else."""
    if head[:4] == b"RIFF" and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "ogg"
    if head[4:8] == b"ftyp" and head[8:12] in (b"M4A ", b"M4B ", b"mp42", b"isom", b"iso2", b"dash"):
        return "m4a"
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    return None


def _input(fmt: str, path: Path) -> list[str]:
    return ["-protocol_whitelist", "file", "-f", DEMUXER[fmt], "-i", f"file:{path}"]


def probe(path: Path, fmt: str) -> float:
    """Duration in seconds; UploadError when there is no audio, or there is a real video stream."""
    cmd = [
        *("ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", DEMUXER[fmt]),
        *("-show_entries", "format=duration:stream=codec_type:stream_disposition=attached_pic", "-of", "json"),
        f"file:{path}",
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60)
    except subprocess.TimeoutExpired as e:
        raise UploadError("the file could not be read in time") from e
    if p.returncode != 0:
        raise UploadError(f"not a readable {fmt} file")
    data = json.loads(p.stdout or "{}")
    streams = data.get("streams") or []
    if not any(s.get("codec_type") == "audio" for s in streams):
        raise UploadError("the file has no audio")
    if any(s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic") for s in streams):
        raise UploadError("the file has a video; upload sound only")
    try:
        return float((data.get("format") or {}).get("duration") or 0)
    except ValueError:
        return 0.0


def _peak_db(log: str) -> float:
    for line in log.splitlines():
        if "max_volume:" in line:
            return float(line.split("max_volume:")[1].split("dB")[0])
    raise ff.FfmpegError("no volume measurement in the ffmpeg log")


def convert(src: Path, dst: Path, kind: str) -> float:
    """Check `src` and write the library wav to `dst`; returns its duration. UploadError when refused."""
    limits = LIMITS[kind]
    size = src.stat().st_size
    if size > limits.max_bytes:
        raise UploadError(f"{kind} files may be at most {limits.max_bytes // 1024**2} MB")
    with src.open("rb") as f:
        fmt = sniff(f.read(16))
    if fmt is None:
        raise UploadError("only wav, mp3, ogg, flac and m4a files are accepted")
    duration = probe(src, fmt)
    if duration > limits.max_sec + 0.05:
        raise UploadError(f"{kind} clips may be at most {limits.max_sec:g} s long; this one is {duration:.1f} s")
    # Measured and changed after the conversion to stereo: a mono file loses 3 dB in the upmix.
    head = [*_input(fmt, src), "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", f"{limits.max_sec + 0.5:.2f}"]
    try:
        if kind == "sfx":
            peak = _peak_db(
                ff.ffmpeg([*head, "-af", f"{ff.AFMT},volumedetect", "-f", "null", "-"], timeout=TIMEOUT_SEC)
            )
            if peak <= SILENT_DB:
                raise UploadError("the file is silent")
            level = f"volume={max(-MAX_GAIN_DB, min(MAX_GAIN_DB, SFX_PEAK_DB - peak)):.2f}dB"
        else:
            measure = f"loudnorm=I={BGM_LUFS}:TP={BGM_TP}:LRA=11:print_format=json"
            m = ff.parse_loudnorm(
                ff.ffmpeg([*head, "-af", f"{ff.AFMT},{measure}", "-f", "null", "-"], timeout=TIMEOUT_SEC)
            )
            if not m["input_i"] > ff.SILENCE_LUFS:
                raise UploadError("the file is silent")
            level = (
                f"loudnorm=I={BGM_LUFS}:TP={BGM_TP}:LRA=11:linear=true:measured_I={m['input_i']}"
                f":measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
                f":offset={m['target_offset']}"
            )
        ff.ffmpeg(
            [*head, "-af", f"{ff.AFMT},{level}", "-c:a", "pcm_s16le", "-f", "wav", f"file:{dst}"],
            timeout=TIMEOUT_SEC,
        )
    except ff.FfmpegError as e:
        dst.unlink(missing_ok=True)
        raise UploadError(f"the file could not be converted ({fmt})") from e
    from lss.sounds.library import wav_seconds

    out = wav_seconds(dst)
    if out <= 0.05 or out > limits.max_sec + 0.05:
        dst.unlink(missing_ok=True)
        raise UploadError(f"{kind} clips must be between 0.05 and {limits.max_sec:g} s long")
    return out
