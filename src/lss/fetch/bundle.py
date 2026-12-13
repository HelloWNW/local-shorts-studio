"""Ingest bundle (issue #21): one URL -> <job>/src/ with video, subtitles, meta.json and comments.json.

Layout:
    src/video.<ext>                          capped download (fetcher.download); the only required part
    src/subtitles/<lang>.<manual|auto>.<ext> uploaded and auto-generated tracks, .vtt or .srt
    src/meta.json                            title, description, ..., subtitles[], comments_summary, missing{}
    src/comments.json                        [{id, author, text, likes, reply_count, timestamp, replies: [...]}]

Anything but the video may be missing; `meta.json["missing"]` then says why and the job still succeeds.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import lss.fetch.fetcher as _fetcher
from lss.fetch.comment_sources import (  # noqa: F401 (re-exported for callers and tests)
    DEFAULT_SOURCES,
    CommentSource,
    YtDlpComments,
    no_source_reason,
    sources_for,
    youtube_comment_args,
)
from lss.fetch.comments import CommentOptions, count, max_depth, to_tree, trim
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
SUBTITLE_EXTS = ("vtt", "srt")
MAX_MANUAL_TRACKS = 20

_ISO3 = {
    "eng": "en", "jpn": "ja", "kor": "ko", "spa": "es", "fra": "fr", "fre": "fr", "deu": "de", "ger": "de",
    "por": "pt", "ita": "it", "zho": "zh", "chi": "zh", "cmn": "zh", "rus": "ru", "ind": "id", "tha": "th",
    "vie": "vi", "ara": "ar", "hin": "hi", "tur": "tr", "pol": "pl", "nld": "nl", "dut": "nl",
}  # fmt: skip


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


def _extras_params(base: dict, comment_params: dict) -> dict:
    return {**base, "skip_download": True, **comment_params}


def _comment_order(platform, opts: CommentOptions, sources, used, cookies_file, missing: dict):
    """(order, ranked_by, pool) for comments_summary; adds missing.comment_order when the order isn't popular.

    order: "popular", or "not popular: <reason>" (never pretends); None when comments weren't requested.
    ranked_by: "platform" (the source returned the platform's own ranking) or "score" (likes + replies).
    """
    if opts.top == 0:
        return None, None, None
    if used is None:
        reason = no_source_reason(platform) if not sources else "no comments returned"
        return f"not popular: {reason}", None, None
    ranked_by = "platform" if used.platform_sorted else "score"
    pool = {"requested": opts.top if used.platform_sorted else opts.pool}
    if getattr(used, "popular_needs_login", False) and not cookies_file:
        missing["comment_order"] = (
            f"{platform} shows its popular comments only to a logged-in session and no cookies were used; "
            "ranked by likes + replies among the comments it returned"
        )
        return "not popular: no login", ranked_by, pool
    return "popular", ranked_by, pool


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
    comment_sources: Mapping[str, Sequence[CommentSource]] | None = None,
) -> Bundle:
    """Download the video (required), then subtitles and comments (best effort), and write meta.json.

    comment_sources: platform -> sources tried in order (default: DEFAULT_SOURCES; see comment_sources.py).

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
            comment_sources,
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
    registry: Mapping[str, Sequence[CommentSource]] | None = None,
) -> dict:
    m = result.metadata
    src = result.path.parent
    platform = m.platform
    missing: dict[str, str] = {}
    warnings = list(result.warnings)

    # One metadata pass for subtitle URLs, plus comments for sources that ride on yt-dlp.
    # If comment extraction breaks the pass, retry it without comments.
    sources = sources_for(platform, registry) if opts.top > 0 else ()
    comment_params: dict = {}
    for source in sources:
        comment_params.update(source.ydl_params(platform, opts))
    want_comments = bool(comment_params)
    info: dict = {}
    tracks: list[dict] = []
    comments_error = None
    for with_comments in [True, False] if want_comments else [False]:
        logger = _Logger()
        base = _base_params(limits, cookies_file, logger, allowed)
        params = _extras_params(base, comment_params if with_comments else {})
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

    # comments: first source that returns a list -> to_tree -> trim; else empty with a reason
    tree: list[dict] = []
    raw: list[dict] | None = None
    used: CommentSource | None = None
    errors = [comments_error] if comments_error else []
    for source in sources:
        try:
            got = source.fetch(url, info, opts)
        except Exception as e:  # a broken source must not fail the job
            errors.append(f"comment source {source.name} failed: {e}"[:300])
            continue
        if got is not None:
            raw, used = list(got), source
            break
    if opts.top == 0:
        missing["comments"] = "not requested (comments.top = 0)"
    elif not sources:
        missing["comments"] = no_source_reason(platform)
    elif used is None:
        missing["comments"] = "; ".join(errors) or "platform returned no comments (disabled, or login cookies needed)"
    else:
        full = to_tree(raw)
        received = len(full)
        tree = trim(full, opts.top, opts.depth, max_replies=opts.max_replies, platform_sorted=used.platform_sorted)
        if not raw:
            missing["comments"] = "the post has no comments"
        cap = used.max_depth
        if cap is not None and cap < opts.depth:
            missing["comment_depth"] = (
                f"{used.name} returns {platform} comments {cap} level(s) deep only; asked for {opts.depth}"
            )
    order, ranked_by, pool = _comment_order(platform, opts, sources, used, cookies_file, missing)
    if used is not None:
        pool["received"] = received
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
            "source": used.name if used else None,
            "order": order,
            "ranked_by": ranked_by,
            "pool": pool,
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
