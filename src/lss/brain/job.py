"""Reading a job folder: transcript, metadata, comments, video. All of it is untrusted text from the source site."""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lss.brain.llm import BrainError

VIDEO_EXTS = {".mp4", ".webm", ".mkv", ".mov", ".m4v"}
_URL = re.compile(r"(?:https?://|www\.)\S+")
_SPACE = re.compile(r"\s+")


def read_json(path: Path, default: Any = None) -> Any:
    """The file's JSON, or `default` if it doesn't exist. A broken file is an error, never silently skipped."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, ValueError) as e:
        raise BrainError(f"{path.parent.name}/{path.name} unreadable: {e}") from e


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def clean(text: Any, limit: int = 0) -> str:
    """One line without URLs; `limit` characters at most (0 = no limit)."""
    s = _SPACE.sub(" ", _URL.sub("", str(text or ""))).strip()
    return s if not limit or len(s) <= limit else s[: limit - 1].rstrip() + "…"


@dataclass(frozen=True)
class Transcript:
    language: str | None
    speechless: bool
    speech_ratio: float
    duration: float | None
    sentences: list[dict]  # {start, end, text}
    words: list[dict] = field(default_factory=list)  # {start, end, word}
    cues: list[dict] = field(default_factory=list)  # like sentences, but short enough to display


def load_transcript(job_dir: Path) -> Transcript:
    """asr/transcript.json (asr service), or asr/<name>.asr.json (`lss asr --out-dir <job>/asr`)."""
    rec = read_json(job_dir / "asr" / "transcript.json")
    if rec is None:
        found = sorted((job_dir / "asr").glob("*.asr.json"))
        if not found:
            raise BrainError("asr/transcript.json not found; run the asr stage first")
        rec = read_json(found[0])
    sentences = rec.get("sentences") or rec.get("segments") or rec.get("cues") or []
    cues = rec.get("cues") or sentences

    def texts(items: list[dict]) -> list[dict]:
        return [
            {"start": float(s["start"]), "end": float(s["end"]), "text": clean(s["text"])}
            | ({"voice": s["voice"]} if s.get("voice") else {})
            for s in items
            if clean(s.get("text"))
        ]

    words = rec.get("words") or [w for s in rec.get("segments") or [] for w in s.get("words") or []]
    return Transcript(
        language=rec.get("language"),
        speechless=bool(rec.get("speechless")) or not sentences,
        speech_ratio=float(rec.get("speech_ratio") or 0.0),
        duration=rec.get("duration_sec"),
        sentences=texts(sentences),
        cues=texts(cues),
        words=[w for w in words if isinstance(w, dict) and w.get("start") is not None and w.get("end") is not None],
    )


def voice_of(t: Transcript, start: float, end: float) -> str | None:
    """The voice (lss.asr.voices) heard most between `start` and `end`, in source time."""
    heard: dict[str, float] = {}
    for x in [w for w in t.words if w.get("voice")] or [c for c in t.cues if c.get("voice")]:
        overlap = min(end, float(x["end"])) - max(start, float(x["start"]))
        if overlap > 0:
            heard[x["voice"]] = heard.get(x["voice"], 0.0) + overlap
    return max(heard, key=heard.get) if heard else None


def source_video(job_dir: Path) -> Path:
    for p in sorted((job_dir / "src").glob("video.*")):
        if p.suffix.lower() in VIDEO_EXTS:
            return p
    raise BrainError("src/video.* not found; run the fetch stage first")


def probe_duration(path: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True).stdout
        return float(out.strip())
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise BrainError(f"cannot read the duration of {path.name}: {e}") from e


def load_meta(job_dir: Path) -> dict:
    return read_json(job_dir / "src" / "meta.json", {}) or {}


def _likes(c: dict) -> int:
    """`likes` (bundle format), or `like_count` as the platform calls it; 0 when unknown."""
    value = c.get("likes") if c.get("likes") is not None else c.get("like_count")
    if isinstance(value, str):  # "42", "1,234", " 7 " from some sources
        value = re.sub(r"[\s,._]", "", value)
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


GIF_TEXT = "[GIF reaction]"  # a comment without text: a GIF or sticker, still a sign of how viewers reacted
SCRIPT_COMMENTS = 15  # comments the script step reads (classify and propose read 5)
COMMENT_THRESHOLD_ENV, DEFAULT_COMMENT_THRESHOLD = "LSS_COMMENT_THRESHOLD", 5
MIN_COMMENT_LIKES = 20  # useful comments with fewer likes than this in total say too little about the joke


def _raw_comments(job_dir: Path) -> list[dict]:
    raw = read_json(job_dir / "src" / "comments.json", []) or []
    if isinstance(raw, dict):  # {"comments": [...], ...} as well as the plain list
        raw = raw.get("comments") or []
    return [c for c in raw if isinstance(c, dict)]


def _useful(text: str) -> bool:
    """Text with letters that is more than a mention (@name ...)."""
    rest = re.sub(r"@[\w.]+", "", text)
    return any(ch.isalpha() for ch in rest)


def top_comments(job_dir: Path, limit: int = 10, max_chars: int = 200) -> list[dict]:
    """The most liked comments with their top reply: {text, likes, reply}. Commenter names are left out on purpose,
    so they can never reach the output. Emoji-only and mention-only comments say nothing about the video; a comment
    without any text is a GIF or sticker and is kept once (the most liked) as GIF_TEXT, a sign of a strong reaction.
    Without like counts the order of the file stands (the platform's own order)."""
    out: list[dict] = []
    seen: set[str] = set()
    for c in sorted(_raw_comments(job_dir), key=lambda c: -_likes(c)):
        text = clean(c.get("text"), max_chars) or GIF_TEXT
        if (text != GIF_TEXT and not _useful(text)) or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        replies = [clean(r.get("text"), max_chars) for r in c.get("replies") or [] if isinstance(r, dict)]
        out.append({"text": text, "likes": _likes(c), "reply": next((r for r in replies if _useful(r)), None)})
        if len(out) == limit:
            break
    return out


def comment_signal(job_dir: Path) -> tuple[int, int]:
    """(useful comments, their likes in total): text with letters, not a mention only, no duplicates, no GIFs."""
    texts: dict[str, int] = {}
    for c in _raw_comments(job_dir):
        text = clean(c.get("text"))
        if _useful(text):
            texts.setdefault(text.casefold(), _likes(c))
    return len(texts), sum(texts.values())


def few_comments(job_dir: Path, env: dict | None = None) -> str | None:
    """Why the comments are too few to explain the joke (then the scene stage looks at the video more often), or None.
    Threshold: $LSS_COMMENT_THRESHOLD useful comments (default 5; 0 switches this off), or MIN_COMMENT_LIKES likes in
    total."""
    env = os.environ if env is None else env
    try:
        threshold = int(env.get(COMMENT_THRESHOLD_ENV) or DEFAULT_COMMENT_THRESHOLD)
    except ValueError:
        threshold = DEFAULT_COMMENT_THRESHOLD
    if threshold <= 0:  # switched off
        return None
    n, likes = comment_signal(job_dir)
    if n < threshold:
        return f"{n} useful comment(s), fewer than {threshold}"
    if likes < MIN_COMMENT_LIKES:
        return f"the useful comments have {likes} likes in total, fewer than {MIN_COMMENT_LIKES}"
    return None


def context_text(meta: dict, comments: list[dict]) -> str:
    """Comments and metadata as a prompt block. The comments come first and are numbered (C1, C2...), so a step can
    say which ones it relies on: what viewers found funny is the best hint at the joke a weak model would miss."""
    lines = []
    if comments:
        if any(c["likes"] for c in comments):
            lines.append("What viewers found funny or interesting, most liked first (more likes = more viewers agree):")
        else:
            lines.append("What viewers wrote (no like counts, so it is unknown how many agree):")
        for i, c in enumerate(comments, 1):
            likes = f" [{c['likes']} likes]" if c["likes"] else ""
            reply = f" (top reply: {c['reply']})" if c["reply"] else ""
            lines.append(f"C{i}{likes} {c['text']}{reply}")
        if any(c["text"] == GIF_TEXT for c in comments):
            lines.append(f"({GIF_TEXT}: a comment that is only a GIF or sticker, no words: a strong reaction)")
    lines += [f"{k}: {v}" for k in ("title", "description") if (v := clean(meta.get(k), 600))]
    return "\n".join(lines) or "(no title, description or comments)"


def segment_for(job_dir: Path, duration: float | None = None) -> tuple[float, float]:
    """(start, end) of the chosen clip in source time; the whole video if highlight has not run. `duration` is the
    source length if the caller knows it, else the file is probed."""
    segs = (read_json(job_dir / "highlight" / "segments.json", {}) or {}).get("segments") or []
    if segs:
        return float(segs[0]["start"]), float(segs[0]["end"])
    return 0.0, duration or probe_duration(source_video(job_dir))
