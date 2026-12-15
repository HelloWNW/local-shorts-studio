"""Pluggable comment sources for the ingest bundle (issue #21; X and TikTok sources follow in #22).

Pipeline:  source.fetch() -> raw comments -> comments.to_tree() -> comments.trim(top, depth) -> comments.json

A source returns raw comments in either form, or None when it has none for this post:
- flat, yt-dlp style: [{id, parent: "root" | <id>, author, text, like_count | likes, timestamp}]
- nested:             [{id, author, text, like_count | likes, timestamp, replies: [...]}]
The bundle tries a platform's sources in order and uses the first that returns a list.

A source may raise CommentSourceSkipped (lss.fetch.instagram_comments) to step aside for the next source;
its `warning` (e.g. "comments_anonymous") becomes a job warning. Optional attribute `ranks_by_likes`
(default True): False when the source has no real like counts (comments_summary.ranked_by = "none").

Adding a source (e.g. twscrape for X): implement CommentSource and register it, e.g.
    fetch_bundle(..., comment_sources={**DEFAULT_SOURCES, "x": (TwscrapeComments(...),)})
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from lss.fetch.comments import CommentOptions
from lss.fetch.instagram_comments import CommentSourceSkipped, InstagramSessionComments  # noqa: F401

MAX_COMMENTS_REQUESTED = 5000
_REPLY_FALLBACK = 100  # per-thread fetch cap when max_replies is None

# yt-dlp has no comment code for these (only comment_count); see the #22 research.
NOT_SUPPORTED_BY_YTDLP = {"tiktok", "x"}
NOT_SUPPORTED_REASON = "not supported by yt-dlp; see #22"


@runtime_checkable
class CommentSource(Protocol):
    name: str  # recorded in meta.json comments_summary.source
    platform_sorted: bool  # True if top-level comments already come in the platform's "top" order
    max_depth: int | None  # deepest reply level the source can return (0 = top-level only); None = unknown

    def ydl_params(self, platform: str, opts: CommentOptions) -> dict:
        """Extra yt-dlp params for the bundle's metadata pass ({} if the source doesn't use yt-dlp)."""
        ...

    def fetch(self, url: str, info: dict, opts: CommentOptions) -> list[dict] | None:
        """Raw comments (flat or nested), or None if this source has none for the post. May raise."""
        ...


def youtube_comment_args(opts: CommentOptions) -> list[str]:
    """yt-dlp youtube:max_comments = total, parents, replies, replies-per-thread, depth (top-level = depth 1).

    Fetches somewhat more than needed; the exact top-X / depth-Y cut is done by comments.trim.
    """
    per_thread = 0 if opts.depth == 0 else (opts.max_replies if opts.max_replies is not None else _REPLY_FALLBACK)
    per_thread *= max(1, opts.depth)  # nested replies count against the same thread
    replies = min(opts.top * per_thread, MAX_COMMENTS_REQUESTED)
    total = min(opts.top + replies, MAX_COMMENTS_REQUESTED)
    return [str(total), str(opts.top), str(replies), str(per_thread), str(opts.depth + 1)]


class YtDlpComments:
    """Comments yt-dlp extracts during the bundle's metadata pass (info["comments"], flat form)."""

    name = "yt-dlp"

    def __init__(self, *, platform_sorted: bool = False, max_depth: int | None = None, ranks_by_likes: bool = True):
        self.platform_sorted = platform_sorted
        self.max_depth = max_depth
        self.ranks_by_likes = ranks_by_likes

    def ydl_params(self, platform: str, opts: CommentOptions) -> dict:
        params: dict = {"getcomments": True}
        if platform.startswith("youtube"):
            params["extractor_args"] = {
                "youtube": {"max_comments": youtube_comment_args(opts), "comment_sort": ["top"]}
            }
        return params

    def fetch(self, url: str, info: dict, opts: CommentOptions) -> list[dict] | None:
        return info.get("comments")


_YOUTUBE = (YtDlpComments(platform_sorted=True),)  # we ask for comment_sort=top
DEFAULT_SOURCES: dict[str, tuple[CommentSource, ...]] = {
    "youtube": _YOUTUBE,
    "youtube_shorts": _YOUTUBE,
    # With the saved session: up to 150 comments with like counts, ranked, replies of the top 5. Without one
    # (or when Instagram refuses it): anonymous yt-dlp, top-level only, no like counts.
    "instagram": (InstagramSessionComments(), YtDlpComments(max_depth=0, ranks_by_likes=False)),
    "tiktok": (),  # #22: Evil0ctal/Douyin_TikTok_Download_API sidecar
    "x": (),  # #22: twscrape
}


def sources_for(platform: str, registry: Mapping[str, Sequence[CommentSource]] | None = None) -> tuple:
    """Sources for a platform. Platforms not in the registry (e.g. with --any-site) try yt-dlp."""
    reg = DEFAULT_SOURCES if registry is None else registry
    if platform in reg:
        return tuple(reg[platform])
    return () if platform in NOT_SUPPORTED_BY_YTDLP else (YtDlpComments(),)


def no_source_reason(platform: str) -> str:
    return NOT_SUPPORTED_REASON if platform in NOT_SUPPORTED_BY_YTDLP else f"no comment source for {platform}"
