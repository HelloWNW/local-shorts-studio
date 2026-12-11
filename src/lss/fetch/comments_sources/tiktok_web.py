"""TikTok comments with reply trees from the public web comment endpoints (no login).

yt-dlp's TikTok extractor reports only `comment_count`; it has no comment extraction. The TikTok
web player loads comments from two JSON endpoints, which answered without cookies in our tests:

- `/api/comment/list/?aweme_id=<video>&count=<n>&cursor=<c>`: top-level comments in TikTok's
  own ranking (roughly by likes), with `reply_comment_total` per comment.
- `/api/comment/list/reply/?item_id=<video>&comment_id=<cid>&count=<n>&cursor=<c>`: every reply
  in one thread, flat. `reply_to_reply_id` names the reply being answered (`"0"` = direct reply),
  so the tree can be rebuilt deeper than the two levels the app shows.

Undocumented endpoints: they can change without notice and their use is outside TikTok's official
APIs (README §12). Off by default; set `LSS_COMMENTS_TIKTOK_WEB=1` to enable.
Trimming to top-X / depth-Y is #21's job; this module only limits how much it requests.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any

ENABLE_ENV = "LSS_COMMENTS_TIKTOK_WEB"
BASE = "https://www.tiktok.com/api/comment/list/"
PAGE_SIZE = 20  # what the web player asks for; larger values are silently capped
MAX_PAGES = 50  # hard stop against a cursor that never ends

GetJson = Callable[[str], dict]


def is_enabled(env: dict[str, str] | None = None) -> bool:
    value = (env if env is not None else os.environ).get(ENABLE_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _node(raw: dict) -> dict:
    user = raw.get("user") or {}
    return {
        "id": str(raw["cid"]),
        "author": user.get("unique_id") or user.get("nickname"),
        "text": raw.get("text") or "",
        "likes": raw.get("digg_count"),
        "timestamp": raw.get("create_time"),
        "replies": [],
    }


def _unique(raws: Iterable[dict]) -> list[dict]:
    """Drop repeats by `cid`, keeping first-seen order (reply pages overlap)."""
    seen: set[str] = set()
    out = []
    for r in raws:
        cid = str(r.get("cid") or "")
        if cid and cid not in seen:
            seen.add(cid)
            out.append(r)
    return out


def build_tree(top_level: list[dict], replies: dict[str, list[dict]]) -> list[dict]:
    """Raw API comments -> nested nodes.

    `replies` maps a top-level `cid` to the flat reply list of its thread. A reply whose
    `reply_to_reply_id` is `"0"`, missing, or not in the fetched set hangs off the top-level comment.
    """
    tree = []
    for raw in _unique(top_level):
        root = _node(raw)
        thread = _unique(replies.get(root["id"], []))
        nodes = {str(r["cid"]): _node(r) for r in thread}
        for r in thread:
            target = str(r.get("reply_to_reply_id") or "0")
            child = nodes[str(r["cid"])]
            parent = nodes.get(target) if target != child["id"] else None
            (parent or root)["replies"].append(child)
        tree.append(root)
    return tree


def _url(path: str, **params: Any) -> str:
    return BASE + path + "?" + urllib.parse.urlencode({"aid": 1988, **params})


def _paged(get_json: GetJson, path: str, want: int, **params: Any) -> list[dict]:
    out: list[dict] = []
    cursor = 0
    for _ in range(MAX_PAGES):
        data = get_json(_url(path, count=PAGE_SIZE, cursor=cursor, **params))
        if data.get("status_code") not in (0, None):
            raise RuntimeError(f"tiktok comment api status {data.get('status_code')}: {data.get('status_msg')}")
        page = data.get("comments") or []
        out.extend(page)
        if len(_unique(out)) >= want or not page or not data.get("has_more"):
            break
        cursor = data.get("cursor", cursor + len(page))
    return _unique(out)[:want]


def fetch_comments(
    video_id: str,
    top: int,
    depth: int,
    get_json: GetJson | None = None,
    max_replies_per_comment: int = 100,
) -> list[dict]:
    """Up to `top` top-level comments (TikTok's order); with `depth >= 1` also their reply threads."""
    get_json = get_json or default_get_json()
    top_level = _paged(get_json, "", top, aweme_id=video_id) if top > 0 else []
    replies: dict[str, list[dict]] = {}
    if depth >= 1:
        for raw in top_level:
            if raw.get("reply_comment_total"):
                cid = str(raw["cid"])
                replies[cid] = _paged(get_json, "reply/", max_replies_per_comment, item_id=video_id, comment_id=cid)
    return build_tree(top_level, replies)


def default_get_json(cookies_file: str | None = None, timeout: float = 20.0) -> GetJson:
    """yt-dlp's opener when installed (cookies file, its proxy settings), else stdlib urllib."""
    headers = {"Referer": "https://www.tiktok.com/"}
    try:
        from yt_dlp import YoutubeDL
        from yt_dlp.networking import Request
    except ImportError:
        ua = {"User-Agent": "Mozilla/5.0", **headers}

        def get_stdlib(url: str) -> dict:
            with urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=timeout) as r:
                return json.loads(r.read() or b"{}")

        return get_stdlib

    params: dict[str, Any] = {"quiet": True, "no_warnings": True, "socket_timeout": timeout}
    if cookies_file:
        params["cookiefile"] = cookies_file
    ydl = YoutubeDL(params)

    def get_ydl(url: str) -> dict:
        return json.loads(ydl.urlopen(Request(url, headers=headers)).read() or b"{}")

    return get_ydl
