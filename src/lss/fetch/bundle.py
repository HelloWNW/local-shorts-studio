"""Ingest bundle (issue #21): one URL -> <job>/src/ with video, subtitles, meta.json and comments.json.

Layout:
    src/video.<ext>                          capped download (fetcher.download); the only required part
    src/subtitles/<lang>.<manual|auto>.<ext> uploaded and auto-generated tracks, .vtt or .srt
    src/meta.json                            title, description, ..., subtitles[], comments_summary, missing{}
    src/comments.json                        [{id, author, text, likes, timestamp, replies: [...]}]

Anything but the video may be missing; `meta.json["missing"]` then says why and the job still succeeds.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import lss.fetch.fetcher as _fetcher
from lss.fetch.comments import build_tree, count, max_depth, trim
from lss.fetch.errors import FetchError, classify_error
from lss.fetch.fetcher import (
    FetchLimits,
    FetchResult,
    YdlFactory,
    _base_params,
    _Logger,
    download,
)

# Only single-video extractors of the supported platforms. Excludes `generic`, so the service cannot be
# pointed at arbitrary (internal) URLs, and playlist/channel extractors. Names are regexes, lowercased.
SUPPORTED_EXTRACTORS = ["youtube", "tiktok", "instagram", "twitter", "twitter:card", "twitter:amplify"]

# Platforms whose posts have no title of their own (yt-dlp makes one up from the uploader or the text).
NO_TITLE_PLATFORMS = {"tiktok", "instagram", "x"}
# yt-dlp has no comment extractor for these (as of the pinned version); comments are still requested, so a
# future yt-dlp that adds one is used automatically. Other sources plug in via `comments_provider` (issue #22).
NO_COMMENT_EXTRACTOR = {"tiktok", "x"}
# Deepest reply level the platform returns through yt-dlp (0 = top-level only). Unlisted: no known limit.
PLATFORM_MAX_DEPTH = {"instagram": 0}
# Platforms that return top-level comments already in "top" order (we ask YouTube for comment_sort=top).
PLATFORM_SORTED = {"youtube", "youtube_shorts"}

SUBTITLE_EXTS = ("vtt", "srt")
MAX_MANUAL_TRACKS = 20
MAX_COMMENTS_REQUESTED = 5000
_REPLY_FALLBACK = 100  # per-thread fetch cap when max_replies is None

_ISO3 = {
    "eng": "en", "jpn": "ja", "kor": "ko", "spa": "es", "fra": "fr", "fre": "fr", "deu": "de", "ger": "de",
    "por": "pt", "ita": "it", "zho": "zh", "chi": "zh", "cmn": "zh", "rus": "ru", "ind": "id", "tha": "th",
    "vie": "vi", "ara": "ar", "hin": "hi", "tur": "tr", "pol": "pl", "nld": "nl", "dut": "nl",
}  # fmt: skip


# (url, yt-dlp info dict, options) -> flat comments in yt-dlp form ({id, parent, author, text, like_count,
# timestamp}) or None if it has none. Used when yt-dlp returns no comments; trimming stays generic.
CommentsProvider = Callable[[str, dict, "CommentOptions"], list[dict] | None]


@dataclass(frozen=True)
class CommentOptions:
    top: int = 20
    depth: int = 2
    max_replies: int | None = 10

    def __post_init__(self) -> None:
        if self.top < 0 or self.depth < 0 or (self.max_replies is not None and self.max_replies < 0):
            raise ValueError("comments top, depth and max_replies must be >= 0")


@dataclass
class Bundle:
    job_dir: Path
    meta: dict

    @property
    def src(self) -> Path:
        return self.job_dir / "src"

    def manifest(self) -> dict:
        """File names are relative to `src_dir`."""
        return {
            "src_dir": str(self.src),
            "video": self.meta["video"]["file"],
            "subtitles": [s["file"] for s in self.meta["subtitles"] if s.get("file")],
            "comments": "comments.json",
            "meta": "meta.json",
            "missing": self.meta["missing"],
        }


# --- pure helpers (unit-tested) ---------------------------------------------------------


def lang_base(code: str) -> str:
    """'en-US' -> 'en', 'ja-orig' -> 'ja', 'eng-US' -> 'en'."""
    c = code.lower().replace("_", "-").removesuffix("-orig")
    base = c.split("-")[0]
    return _ISO3.get(base, base)


def source_language(info: dict) -> str | None:
    if info.get("language"):
        return lang_base(info["language"])
    for key in info.get("automatic_captions") or {}:
        if key.endswith("-orig"):
            return lang_base(key)
    return None


def _pick_format(formats: list[dict]) -> dict | None:
    for ext in SUBTITLE_EXTS:
        for f in formats or []:
            if f.get("ext") == ext and (f.get("url") or f.get("data") is not None):
                return f
    return None


def select_subtitles(info: dict, prefer: list[str] | tuple[str, ...]) -> list[dict]:
    """Tracks to save: every uploaded track (preferred languages first, capped) and auto-generated
    tracks in the source language or a preferred language. Each: {lang, kind, source_language, ext, _format}."""
    src = source_language(info)
    wanted = list(dict.fromkeys(lang_base(x) for x in [src, *prefer] if x))
    manual = {k: v for k, v in (info.get("subtitles") or {}).items() if k != "live_chat"}
    auto = info.get("automatic_captions") or {}

    def rank(key: str) -> int:
        b = lang_base(key)
        return wanted.index(b) if b in wanted else len(wanted)

    out: list[dict] = []

    def add(key: str, kind: str, formats: list[dict]) -> None:
        fmt = _pick_format(formats)
        out.append(
            {
                "lang": key,
                "kind": kind,
                "source_language": src is not None and lang_base(key) == src,
                "ext": fmt.get("ext") if fmt else None,
                "_format": fmt,
            }
        )

    for key in sorted(manual, key=rank)[:MAX_MANUAL_TRACKS]:
        add(key, "manual", manual[key])
    auto_keys = [k for k in auto if k.endswith("-orig") or lang_base(k) in wanted]
    for key in sorted(auto_keys, key=rank):
        add(key, "auto", auto[key])
    return out


def youtube_comment_args(opts: CommentOptions) -> list[str]:
    """yt-dlp youtube:max_comments = total, parents, replies, replies-per-thread, depth (top-level = depth 1).

    Fetches somewhat more than needed; the exact top-X / depth-Y cut is done by comments.trim.
    """
    per_thread = 0 if opts.depth == 0 else (opts.max_replies if opts.max_replies is not None else _REPLY_FALLBACK)
    per_thread *= max(1, opts.depth)  # nested replies count against the same thread
    replies = min(opts.top * per_thread, MAX_COMMENTS_REQUESTED)
    total = min(opts.top + replies, MAX_COMMENTS_REQUESTED)
    return [str(total), str(opts.top), str(replies), str(per_thread), str(opts.depth + 1)]


def _iso_date(info: dict) -> str | None:
    d = info.get("upload_date")
    if isinstance(d, str) and re.fullmatch(r"\d{8}", d):
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"
    ts = info.get("timestamp")
    if isinstance(ts, int | float):
        return datetime.fromtimestamp(ts, UTC).date().isoformat()
    return None


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)[:40] or "und"


# --- the bundle -----------------------------------------------------------------------------


def _extras_params(base: dict, platform: str, opts: CommentOptions, with_comments: bool) -> dict:
    params = {**base, "skip_download": True}
    if with_comments:
        params["getcomments"] = True
        if platform.startswith("youtube"):
            params["extractor_args"] = {
                "youtube": {"max_comments": youtube_comment_args(opts), "comment_sort": ["top"]}
            }
    return params


def _save_subtitles(ydl, info: dict, prefer, out_dir: Path) -> list[dict]:
    tracks = select_subtitles(info, prefer)
    for t in tracks:
        fmt = t.pop("_format")
        t["file"] = None
        if fmt is None:
            t["reason"] = "no .vtt or .srt format offered"
            continue
        name = f"{_safe(t['lang'])}.{t['kind']}.{fmt['ext']}"
        try:
            data = fmt.get("data")
            if data is None:
                data = ydl.urlopen(fmt["url"]).read()
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / name).write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
            t["file"] = f"subtitles/{name}"
        except Exception as e:  # one failed track must not fail the job
            t["reason"] = f"download failed: {classify_error(e).message[:200]}"
    return tracks


def fetch_bundle(
    url: str,
    job_dir: str | Path,
    *,
    comments: CommentOptions | None = None,
    subtitle_langs: list[str] | tuple[str, ...] = ("ja", "en"),
    limits: FetchLimits | None = None,
    cookies_file: str | Path | None = None,
    ydl_factory: YdlFactory | None = None,
    allowed_extractors: list[str] | None = SUPPORTED_EXTRACTORS,
    comments_provider: CommentsProvider | None = None,
) -> Bundle:
    """Download the video (required), then subtitles and comments (best effort), and write meta.json.

    Raises FetchError when the video cannot be fetched; <job_dir>/src is then removed if this call created it.
    """
    opts = comments or CommentOptions()
    limits = limits or FetchLimits()
    factory = ydl_factory or _fetcher._default_factory()  # module lookup: tests patch it
    job_dir = Path(job_dir)
    src = job_dir / "src"
    created = not src.exists()
    try:
        result = download(
            url,
            job_dir,
            limits=limits,
            cookies_file=cookies_file,
            ydl_factory=factory,
            allowed_extractors=allowed_extractors,
        )
        meta = _complete(
            url,
            result,
            opts,
            list(subtitle_langs),
            limits,
            cookies_file,
            factory,
            allowed_extractors,
            comments_provider,
        )
    except FetchError:
        if created:
            shutil.rmtree(src, ignore_errors=True)
        raise
    except Exception as e:
        if created:
            shutil.rmtree(src, ignore_errors=True)
        raise FetchError("internal", f"building the bundle failed: {e}") from e
    return Bundle(job_dir=job_dir, meta=meta)


def _complete(
    url: str,
    result: FetchResult,
    opts: CommentOptions,
    subtitle_langs: list[str],
    limits: FetchLimits,
    cookies_file,
    factory: YdlFactory,
    allowed: list[str] | None,
    provider: CommentsProvider | None = None,
) -> dict:
    m = result.metadata
    src = result.path.parent
    platform = m.platform
    missing: dict[str, str] = {}
    warnings = list(result.warnings)

    # One metadata pass for comments + subtitle URLs. If comment extraction breaks it, retry without comments.
    want_comments = opts.top > 0
    info: dict = {}
    tracks: list[dict] = []
    comments_error = None
    for with_comments in [True, False] if want_comments else [False]:
        logger = _Logger()
        params = _extras_params(_base_params(limits, cookies_file, logger, allowed), platform, opts, with_comments)
        try:
            with factory(params) as ydl:
                info = ydl.extract_info(url, download=False) or {}
                tracks = _save_subtitles(ydl, info, subtitle_langs, src / "subtitles")
            warnings += logger.warnings
            break
        except Exception as e:
            err = classify_error(e)
            if with_comments:
                comments_error = f"comment extraction failed ({err.code}): {err.message[:300]}"
            else:
                missing["extras"] = f"metadata pass for subtitles failed ({err.code}): {err.message[:300]}"

    # title / description
    title = info.get("title") or m.title
    if platform in NO_TITLE_PLATFORMS:
        title = None
        missing["title"] = f"{platform} posts have no separate title; the post text is in description"
    elif not title:
        missing["title"] = "platform returned no title"
    description = info.get("description") or m.description or None
    if not description:
        missing["description"] = "platform returned no description"

    # subtitles
    if not any(t.get("file") for t in tracks) and "extras" not in missing:
        if not (info.get("subtitles") or info.get("automatic_captions")):
            missing["subtitles"] = "platform offers no subtitles for this video"
        elif tracks:
            missing["subtitles"] = "no subtitle track could be saved: " + "; ".join(
                f"{t['lang']}: {t.get('reason')}" for t in tracks[:5]
            )
        else:
            missing["subtitles"] = f"no track in the source language or {', '.join(subtitle_langs)}"

    # comments: whatever yt-dlp returned; else the optional provider; else empty with a reason
    tree: list[dict] = []
    raw = info.get("comments")
    source = "yt-dlp" if raw is not None else None
    if raw is None and provider is not None and opts.top > 0:
        try:
            raw = provider(url, info, opts)
            source = "provider" if raw is not None else None
        except Exception as e:  # a broken extra source must not fail the job
            comments_error = f"comment provider failed: {e}"[:300]
    if opts.top == 0:
        missing["comments"] = "not requested (comments.top = 0)"
    elif raw is None and comments_error:
        missing["comments"] = comments_error
    elif raw is None:
        missing["comments"] = (
            f"yt-dlp has no comment extractor for {platform}; no comments returned"
            if platform in NO_COMMENT_EXTRACTOR
            else "platform returned no comments (disabled, or login cookies needed)"
        )
    else:
        tree = trim(
            build_tree(raw),
            opts.top,
            opts.depth,
            max_replies=opts.max_replies,
            platform_sorted=platform in PLATFORM_SORTED and source == "yt-dlp",
        )
        if not raw:
            missing["comments"] = "the post has no comments"
        cap = PLATFORM_MAX_DEPTH.get(platform)
        if cap is not None and cap < opts.depth and source == "yt-dlp":
            missing["comment_depth"] = f"{platform} returns comments {cap} level(s) deep only; asked for {opts.depth}"
    (src / "comments.json").write_text(json.dumps(tree, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    meta = {
        "url": url,
        "webpage_url": info.get("webpage_url") or m.webpage_url,
        "platform": platform,
        "extractor": info.get("extractor_key") or m.extractor,
        "id": info.get("id") or m.id,
        "title": title,
        "description": description,
        "uploader": info.get("uploader") or info.get("channel") or m.uploader,
        "upload_date": _iso_date(info),
        "duration": info.get("duration") or m.duration_sec,
        "width": m.width,
        "height": m.height,
        "orientation": m.orientation,
        "video": {"file": result.path.name, "bytes": result.path.stat().st_size},
        "subtitles": tracks,
        "subtitle_languages_available": {
            "manual": sorted(k for k in (info.get("subtitles") or {}) if k != "live_chat"),
            "auto": sorted(info.get("automatic_captions") or {}),
        },
        "comments_summary": {
            "requested": asdict(opts),
            "source": source,
            "sort": "top" if platform in PLATFORM_SORTED and source == "yt-dlp" else "likes",
            "returned_by_platform": None if raw is None else len(raw),
            "top_level": len(tree),
            "total": count(tree),
            "max_depth": max_depth(tree),
            "file": "comments.json",
        },
        "missing": missing,
        "warnings": list(dict.fromkeys(warnings)),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    tmp = src / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(src / "meta.json")
    return meta
