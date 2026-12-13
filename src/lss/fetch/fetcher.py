"""Metadata probe, preflight limits and capped download on top of the yt-dlp Python API (README §7.1-7.3, §9)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lss.fetch.errors import FetchError, classify_error

MB = 1024 * 1024

YdlFactory = Callable[[dict], Any]  # params -> context manager with extract_info(url, download=...)


@dataclass(frozen=True)
class FetchLimits:
    """Preflight and download caps. Defaults follow README §10 `limits`."""

    max_duration_sec: int = 3600
    max_filesize_mb: int = 1500
    disk_reserve_mb: int = 2048
    max_short_side: int = 1080  # cap on min(width, height), so vertical 1080x1920 stays full quality

    @property
    def max_filesize_bytes(self) -> int:
        return self.max_filesize_mb * MB

    @property
    def disk_needed_bytes(self) -> int:
        """README §9 disk guard: free_disk >= max_filesize x 3 + reserve."""
        return (self.max_filesize_mb * 3 + self.disk_reserve_mb) * MB


@dataclass(frozen=True)
class Metadata:
    url: str
    id: str | None
    title: str | None
    uploader: str | None
    platform: str
    duration_sec: float | None
    width: int | None
    height: int | None
    orientation: str
    filesize_bytes: int | None
    is_live: bool = False
    description: str | None = None
    webpage_url: str | None = None
    extractor: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FetchResult:
    metadata: Metadata
    path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "metadata": self.metadata.to_dict(),
            "path": str(self.path) if self.path else None,
            "warnings": self.warnings,
        }


# --- pure helpers -----------------------------------------------------------


def orientation_of(width: int | None, height: int | None, square_tolerance: float = 0.05) -> str:
    if not width or not height:
        return "unknown"
    ratio = max(width, height) / min(width, height)
    if ratio <= 1 + square_tolerance:
        return "square"
    return "portrait" if height > width else "landscape"


_PLATFORMS = {"youtube": "youtube", "tiktok": "tiktok", "instagram": "instagram", "twitter": "x"}


def platform_of(extractor_key: str | None, url: str) -> str:
    key = (extractor_key or "").lower()
    platform = _PLATFORMS.get(key, key or "unknown")
    if platform == "youtube" and "/shorts/" in url:
        return "youtube_shorts"
    return platform


def format_selector(max_short_side: int) -> tuple[str, list[str]]:
    """Format string plus sort order capping the shorter side, so both 16:9 and 9:16 sources get <= N p."""
    s = max_short_side
    # yt-dlp's `res` is min(width, height). Last resort (only larger formats exist): best, still capped by size.
    fmt = f"bv*[res<={s}]+ba/b[res<={s}]/bv*+ba/b"
    # Same resolution: prefer h264 (Pascal NVDEC has no AV1; ffmpeg everywhere handles h264), then mp4/m4a.
    return fmt, [f"res:{s}", "vcodec:h264", "ext:mp4:m4a"]


# --- yt-dlp plumbing ----------------------------------------------------------


class _Logger:
    """Keeps yt-dlp quiet; collects warnings for the result."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def debug(self, msg: str) -> None:
        pass

    def info(self, msg: str) -> None:
        pass

    def warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def error(self, msg: str) -> None:
        pass


def _default_factory() -> YdlFactory:
    try:
        import yt_dlp
    except ImportError as e:
        raise FetchError("missing_dependency", "yt-dlp is not installed; pip install 'lss[fetch]'") from e
    return yt_dlp.YoutubeDL


def _base_params(
    limits: FetchLimits,
    cookies_file: str | Path | None,
    logger: _Logger,
    allowed_extractors: list[str] | None = None,
) -> dict:
    fmt, sort = format_selector(limits.max_short_side)
    params: dict[str, Any] = {
        "quiet": True,
        "no_warnings": False,
        "noprogress": True,
        "noplaylist": True,
        "format": fmt,
        "format_sort": sort,
        "socket_timeout": 30,
        "retries": 3,
        "logger": logger,
    }
    if allowed_extractors:
        params["allowed_extractors"] = list(allowed_extractors)
    if cookies_file is not None:
        p = Path(cookies_file)
        if not p.is_file():
            raise FetchError("bad_cookies", f"cookies file not found: {p}")
        params["cookiefile"] = str(p)
    return params


def _raise_classified(exc: BaseException, cookies_file: str | Path | None) -> None:
    err = classify_error(exc)
    if err.code == "needs_login":
        hint = (
            "the cookies file did not grant access (expired, wrong account or wrong site?)"
            if cookies_file
            else "this site needs login cookies; set COOKIES_FILE (Netscape format) and retry"
        )
        err = FetchError("needs_login", f"{err.message} [{hint}]")
    raise err from exc


def _video_dims(info: dict) -> tuple[int | None, int | None]:
    w, h = info.get("width"), info.get("height")
    if w and h:
        return w, h
    for f in info.get("requested_formats") or []:
        if f.get("vcodec") not in (None, "none") and f.get("width") and f.get("height"):
            return f["width"], f["height"]
    return None, None


def _filesize(info: dict) -> int | None:
    parts = info.get("requested_formats") or []
    if parts:
        sizes = [f.get("filesize") or f.get("filesize_approx") for f in parts]
        return int(sum(sizes)) if all(sizes) else None
    size = info.get("filesize") or info.get("filesize_approx")
    return int(size) if size else None


def _metadata(url: str, info: dict) -> Metadata:
    w, h = _video_dims(info)
    page = info.get("webpage_url") or url
    duration = info.get("duration")
    return Metadata(
        url=url,
        id=info.get("id"),
        title=info.get("title"),
        uploader=info.get("uploader") or info.get("channel") or info.get("uploader_id"),
        platform=platform_of(info.get("extractor_key"), url if "/shorts/" in url else page),
        duration_sec=float(duration) if duration is not None else None,
        width=w,
        height=h,
        orientation=orientation_of(w, h),
        filesize_bytes=_filesize(info),
        is_live=bool(info.get("is_live")),
        description=info.get("description"),
        webpage_url=page,
        extractor=info.get("extractor_key"),
    )


# --- public API ---------------------------------------------------------------


def probe(
    url: str,
    *,
    limits: FetchLimits | None = None,
    cookies_file: str | Path | None = None,
    ydl_factory: YdlFactory | None = None,
    warnings: list[str] | None = None,
    allowed_extractors: list[str] | None = None,
) -> Metadata:
    """Metadata only (no download). The capped format is resolved too, so filesize reflects what would download."""
    limits = limits or FetchLimits()
    logger = _Logger()
    params = {**_base_params(limits, cookies_file, logger, allowed_extractors), "skip_download": True}
    factory = ydl_factory or _default_factory()
    try:
        with factory(params) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:  # yt-dlp raises many types; classify them all
        _raise_classified(e, cookies_file)
    if warnings is not None:
        warnings.extend(logger.warnings)
    if not info:
        raise FetchError("unavailable", f"no information returned for {url}")
    if info.get("_type") in ("playlist", "multi_video"):
        raise FetchError("unsupported", "playlists and multi-video posts are not supported; pass one video URL")
    return _metadata(url, info)


def _existing_ancestor(path: Path) -> Path:
    path = path.absolute()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def preflight(meta: Metadata, limits: FetchLimits, job_dir: str | Path, *, check_disk: bool = True) -> list[str]:
    """Raise FetchError if the source breaks a limit; return warnings for limits that could not be checked."""
    warnings: list[str] = []
    if meta.is_live:
        raise FetchError("unsupported", "live streams are not supported; wait until the broadcast has ended")
    if meta.duration_sec is None:
        warnings.append("duration unknown; max_duration_sec not checked")
    elif meta.duration_sec > limits.max_duration_sec:
        raise FetchError(
            "too_long",
            f"source is {meta.duration_sec:.0f} s; limit is {limits.max_duration_sec} s (max_source_duration_sec)",
        )
    if meta.filesize_bytes is None:
        warnings.append("file size unknown before download; the download is capped by max_filesize_mb instead")
    elif meta.filesize_bytes > limits.max_filesize_bytes:
        raise FetchError(
            "too_large",
            f"source is ~{meta.filesize_bytes / MB:.0f} MB; limit is {limits.max_filesize_mb} MB (max_filesize_mb)",
        )
    if check_disk:
        where = _existing_ancestor(Path(job_dir))
        free = shutil.disk_usage(where).free
        if free < limits.disk_needed_bytes:
            raise FetchError(
                "disk_full",
                f"{free / MB:.0f} MB free at {where}; need {limits.disk_needed_bytes / MB:.0f} MB "
                f"(max_filesize_mb x 3 + disk_reserve_mb)",
            )
    return warnings


def _size_guard(cap: int) -> Callable[[dict], None]:
    """Progress hook aborting once the bytes written (all parts of a merged format) pass the cap."""
    written: dict[str, int] = {}

    def hook(d: dict) -> None:
        if d.get("status") not in ("downloading", "finished"):
            return
        written[d.get("filename") or ""] = d.get("downloaded_bytes") or d.get("total_bytes") or 0
        if sum(written.values()) > cap:
            raise FetchError("too_large", f"download passed the {cap // MB} MB cap (max_filesize_mb); aborted")

    return hook


VIDEO_STEM = "video"  # <job>/src/video.<ext> (issue #21 bundle layout)


def _cleanup(src: Path) -> None:
    for p in src.glob(f"{VIDEO_STEM}.*"):
        p.unlink(missing_ok=True)


def download(
    url: str,
    job_dir: str | Path,
    *,
    limits: FetchLimits | None = None,
    cookies_file: str | Path | None = None,
    ydl_factory: YdlFactory | None = None,
    allowed_extractors: list[str] | None = None,
) -> FetchResult:
    """Probe, preflight, then download the capped format to <job_dir>/src/video.<ext>."""
    limits = limits or FetchLimits()
    factory = ydl_factory or _default_factory()
    warnings: list[str] = []
    meta = probe(
        url,
        limits=limits,
        cookies_file=cookies_file,
        ydl_factory=factory,
        warnings=warnings,
        allowed_extractors=allowed_extractors,
    )
    warnings += preflight(meta, limits, job_dir)

    src = Path(job_dir) / "src"
    src.mkdir(parents=True, exist_ok=True)
    logger = _Logger()
    params = {
        **_base_params(limits, cookies_file, logger, allowed_extractors),
        "outtmpl": {"default": str(src / f"{VIDEO_STEM}.%(ext)s")},
        "max_filesize": limits.max_filesize_bytes,
        "merge_output_format": "mp4",
        "progress_hooks": [_size_guard(limits.max_filesize_bytes)],
    }
    try:
        with factory(params) as ydl:
            info = ydl.extract_info(url, download=True)
    except Exception as e:
        _cleanup(src)
        _raise_classified(e, cookies_file)
    warnings += logger.warnings

    path = None
    for d in (info or {}).get("requested_downloads") or []:
        if d.get("filepath") and Path(d["filepath"]).is_file():
            path = Path(d["filepath"])
    if path is None:
        found = sorted(p for p in src.glob(f"{VIDEO_STEM}.*") if not p.name.endswith((".part", ".ytdl")))
        path = found[0] if found else None
    if path is None:
        # yt-dlp skips (without raising) a format whose announced size exceeds max_filesize.
        raise FetchError(
            "too_large", f"no file was downloaded; the source is probably over {limits.max_filesize_mb} MB"
        )
    return FetchResult(metadata=_metadata(url, info) if info else meta, path=path, warnings=warnings)
