"""Per-platform comment sources that yt-dlp does not cover (research: docs/research/comments-x-tiktok.md).

Each source is off by default and enabled by its own environment flag. Output nodes use the
#21 `comments.json` shape: `{id, author, text, likes, timestamp, replies: [...]}`.
"""

from lss.fetch.comments_sources.tiktok_web import ENABLE_ENV as TIKTOK_WEB_ENABLE_ENV
from lss.fetch.comments_sources.tiktok_web import build_tree as tiktok_build_tree
from lss.fetch.comments_sources.tiktok_web import fetch_comments as tiktok_fetch_comments
from lss.fetch.comments_sources.tiktok_web import is_enabled as tiktok_web_enabled

__all__ = [
    "TIKTOK_WEB_ENABLE_ENV",
    "tiktok_build_tree",
    "tiktok_fetch_comments",
    "tiktok_web_enabled",
]
