"""Pluggable comment sources for the ingest bundle (issue #21; X and TikTok sources follow in #22).

Pipeline:  source.fetch() -> raw comments -> comments.to_tree() -> comments.trim(top, depth) -> comments.json

Popular order (what the app shows):
- A source that can get the platform's own ranking requests it and sets platform_sorted = True:
  YouTube "top" (here); for #22, TikTok's default order and X's "most relevant" (Relevancy).
- Otherwise comments.trim ranks by likes + reply count. The source should then fetch CommentOptions.pool
  top-level candidates (and reply_pool() per thread), not just `top`, so there is something to rank.
- popular_needs_login (optional, default False): the platform only returns its popular comments to a
  logged-in session (Instagram). Without cookies the bundle records comments_summary.order =
  "not popular: no login" instead of pretending.

A source returns raw comments in either form, or None when it has none for this post:
- flat, yt-dlp style: [{id, parent: "root" | <id>, author, text, like_count | likes, timestamp}]
- nested:             [{id, author, text, like_count | likes, timestamp, replies: [...]}]
The bundle tries a platform's sources in order and uses the first that returns a list.

Adding a source (e.g. twscrape for X): implement CommentSource and register it, e.g.
    fetch_bundle(..., comment_sources={**DEFAULT_SOURCES, "x": (TwscrapeComments(...),)})
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from lss.fetch.comments import CommentOptions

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
    # Optional attribute (read with getattr, default False): popular_needs_login, see the module docstring.

    def ydl_params(self, platform: str, opts: CommentOptions) -> dict:
        """Extra yt-dlp params for the bundle's metadata pass ({} if the source doesn't use yt-dlp)."""
        ...

    def fetch(self, url: str, info: dict, opts: CommentOptions) -> list[dict] | None:
        """Raw comments (flat or nested), or None if this source has none for the post. May raise."""
        ...


def youtube_comment_args(opts: CommentOptions) -> list[str]:
    """yt-dlp youtube:max_comments = total, parents, replies, replies-per-thread, depth (top-level = depth 1).

    Top-level comments come in YouTube's own "top" order, so `top` parents are enough. Replies are ranked by
    score, so each thread fetches a reply pool. The exact top-X / depth-Y cut is done by comments.trim.
    """
    pool = opts.reply_pool()
    per_thread = 0 if opts.depth == 0 else (pool if pool is not None else _REPLY_FALLBACK)
    per_thread *= max(1, opts.depth)  # nested replies count against the same thread
    replies = min(opts.top * per_thread, MAX_COMMENTS_REQUESTED)
    total = min(opts.top + replies, MAX_COMMENTS_REQUESTED)
    return [str(total), str(opts.top), str(replies), str(per_thread), str(opts.depth + 1)]


class YtDlpComments:
    """Comments yt-dlp extracts during the bundle's metadata pass (info["comments"], flat form)."""

    name = "yt-dlp"

    def __init__(
        self, *, platform_sorted: bool = False, max_depth: int | None = None, popular_needs_login: bool = False
    ):
        self.platform_sorted = platform_sorted
        self.max_depth = max_depth
        self.popular_needs_login = popular_needs_login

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
    # yt-dlp: one page of top-level comments, no replies or reply counts; popular ones need a login
    "instagram": (YtDlpComments(max_depth=0, popular_needs_login=True),),
    "tiktok": (),  # #22: Evil0ctal/Douyin_TikTok_Download_API sidecar (default order = popular; platform_sorted)
    "x": (),  # #22: twscrape (sort "Relevancy" = most relevant; platform_sorted)
}


def sources_for(platform: str, registry: Mapping[str, Sequence[CommentSource]] | None = None) -> tuple:
    """Sources for a platform. Platforms not in the registry (e.g. with --any-site) try yt-dlp."""
    reg = DEFAULT_SOURCES if registry is None else registry
    if platform in reg:
        return tuple(reg[platform])
    return () if platform in NOT_SUPPORTED_BY_YTDLP else (YtDlpComments(),)


def no_source_reason(platform: str) -> str:
    return NOT_SUPPORTED_REASON if platform in NOT_SUPPORTED_BY_YTDLP else f"no comment source for {platform}"
