"""`result.json` (README §6.5) from the files the stages left in the job folder."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lss.asr.srt import to_srt
from lss.commentary import commentary_off
from lss.qa.report import summary as qa_summary

TTS_CREDIT = "Irodori-TTS (Aratako, MIT)"


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def fingerprint(path: Path) -> dict:
    """SHA-256 and size of the finished video, as the store keeps them."""
    try:
        with path.open("rb") as f:
            return {"video_sha256": hashlib.file_digest(f, "sha256").hexdigest(), "video_size": path.stat().st_size}
    except OSError:
        return {"video_sha256": None, "video_size": None}


def credits_for(job_dir: Path, *, off: bool = False) -> list[str]:
    """Narration engine and the source clip."""
    out = []
    if not off and read_json(job_dir / "narration" / "narration.json").get("lines"):
        out.append(f"Narration: {TTS_CREDIT}")
    meta = read_json(job_dir / "src" / "meta.json")
    url = meta.get("webpage_url") or meta.get("url")
    if url:
        out.append(f"Source: {meta['uploader']} - {url}" if meta.get("uploader") else f"Source: {url}")
    return out


def build_result(job_dir: Path, job: dict) -> dict:
    req = job["request"]
    meta = read_json(job_dir / "src" / "meta.json")
    asr = read_json(job_dir / "asr" / "transcript.json")
    highlight = read_json(job_dir / "highlight" / "segments.json")
    segment = (highlight.get("segments") or [{}])[0]
    script = read_json(job_dir / "narration" / "script.json")
    spoken = read_json(job_dir / "narration" / "narration.json")
    cues = read_json(job_dir / "subs" / "cues.json")
    class_id = job.get("class_id")
    class_version = read_json(job_dir / "classify" / "class_snapshot.json").get("version")
    render = read_json(job_dir / "out" / "render.json")
    off = commentary_off(req, script) or render.get("voiceover") == "none"
    # Render shows the speaker-labelled dialogue when there is one, else the plain translation (CONTRACTS).
    resolved = [c for c in render.get("shown") or [] if c.get("kind") == "dialogue"]
    shown = resolved if "shown" in render else script.get("dialogue") or cues.get("cues") or []
    start, end = segment.get("start"), segment.get("end")
    duration = render.get("duration_sec") or render.get("duration")
    if duration is None and start is not None and end is not None:
        duration = round(end - start, 3)
    clip = {
        "title": script.get("title") or segment.get("title") or meta.get("title"),
        "description": script.get("description"),
        "hashtags": script.get("hashtags") or [],
        "duration_sec": duration,
        "file": "out/final.mp4",
        "thumbnail": "out/thumb.jpg" if (job_dir / "out" / "thumb.jpg").is_file() else None,
        "source_url": meta.get("webpage_url") or meta.get("url") or req.get("url"),
        "source_range": {"start": start, "end": end},
        "source_lang": asr.get("language"),
        "speechless": bool(highlight.get("speechless", asr.get("speechless"))),
        "highlight_reason": segment.get("reason"),
        "subtitles": to_srt(shown) if shown else "",
        "subtitles_lang": cues.get("lang") or req["target_lang"],
        "narration_script": "" if off else "\n".join(x["text"] for x in spoken.get("lines") or []),
        "voiceover": "none" if off else script.get("voiceover"),
        "voiceover_at": None if off else script.get("voiceover_at"),
        "hook_title": [] if off else script.get("hook_title") or [],
        "commentary": []
        if off
        else [
            {k: c.get(k) for k in ("start", "end", "text", "kind", "speaker")}
            for c in script.get("captions") or []
            if c.get("kind") != "narration"  # that text is narration_script
        ],
        "sfx": render.get("sfx") or [],
        "credits": credits_for(job_dir, off=off),
    }
    return {
        "class_id": class_id,
        "class_version": class_version,
        **{k: clip[k] for k in ("title", "description", "hashtags")},
        "clips": [clip],
        "qa": qa_summary(job_dir),
        "notes": "File paths are relative to the job folder.",
        "warnings": job["warnings"],
    }
