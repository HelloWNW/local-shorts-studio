"""Comment trees for the ingest bundle: normalise a source's raw comments, trim to top-X / depth-Y (issue #21).

A comment source (see comment_sources.py) returns either a flat list whose `parent` is "root" or another
comment's id (yt-dlp's form) or a nested list with `replies`. `to_tree` turns both into nodes
{id, author, text, likes, timestamp, replies}; `trim` then applies the request, whatever the source returned.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CommentOptions:
    top: int = 50  # top-level comments to keep; 0 = none (script v4: was 20)
    depth: int = 2  # reply levels: 0 = top-level only, 1 = plus direct replies, ...
    max_replies: int | None = 3  # per comment; None = no cap (script v4: was 10)

    def __post_init__(self) -> None:
        if self.top < 0 or self.depth < 0 or (self.max_replies is not None and self.max_replies < 0):
            raise ValueError("comments top, depth and max_replies must be >= 0")


def _node(c: dict) -> dict:
    node = {
        "id": str(c.get("id")),
        "author": c.get("author"),
        "text": c.get("text") or "",
        "likes": (c.get("like_count") if c.get("like_count") is not None else c.get("likes")) or 0,
        "timestamp": c.get("timestamp"),
        "replies": [],
    }
    if c.get("reply_count") is not None:  # the platform's total, when the source knows it (Instagram session)
        node["reply_count"] = c["reply_count"]
    return node


def build_tree(flat: Iterable[dict]) -> list[dict]:
    """Nest yt-dlp comments by `parent`. Platform order is kept; orphans (parent not returned) become top-level."""
    items = [c for c in flat if c.get("id") is not None]
    nodes = {str(c["id"]): _node(c) for c in items}
    roots: list[dict] = []
    for c in items:
        node = nodes[str(c["id"])]
        parent = str(c.get("parent") or "root")
        if parent != "root" and parent in nodes and parent != node["id"]:
            nodes[parent]["replies"].append(node)
        else:
            roots.append(node)
    return roots


def _nested(c: dict) -> dict:
    node = _node(c)
    node["replies"] = [_nested(r) for r in c.get("replies") or [] if isinstance(r, dict) and r.get("id") is not None]
    return node


def to_tree(raw: Iterable[dict]) -> list[dict]:
    """Normalise a source's comments: flat with `parent` ids (yt-dlp) or nested with `replies`.

    Accepts `like_count` or `likes`. Entries without an id are dropped.
    """
    items = [c for c in raw if isinstance(c, dict)]
    if any("replies" in c for c in items):
        return [_nested(c) for c in items if c.get("id") is not None]
    return build_tree(items)


def _by_likes(nodes: list[dict]) -> list[dict]:
    # Most liked first; ties keep the oldest first. sorted() is stable, so equal keys keep platform order.
    return sorted(nodes, key=lambda n: (-(n["likes"] or 0), n["timestamp"] or 0))


def trim(
    tree: list[dict],
    top: int,
    depth: int,
    *,
    max_replies: int | None = None,
    platform_sorted: bool = False,
) -> list[dict]:
    """Keep `top` top-level comments and replies down to `depth` levels (0 = top-level only).

    platform_sorted: the platform already returned top-level comments in "top" order (YouTube);
    otherwise they are ranked by likes. Replies are ranked by likes; `max_replies` caps each thread.
    The input is not modified.
    """
    if top < 0 or depth < 0:
        raise ValueError("top and depth must be >= 0")
    if max_replies is not None and max_replies < 0:
        raise ValueError("max_replies must be >= 0")

    def cut(nodes: list[dict], level: int) -> list[dict]:
        out = []
        for n in nodes:
            kids: list[dict] = []
            if level < depth and n["replies"]:
                ranked = _by_likes(n["replies"])
                if max_replies is not None:
                    ranked = ranked[:max_replies]
                kids = cut(ranked, level + 1)
            out.append({**n, "replies": kids})
        return out

    roots = tree if platform_sorted else _by_likes(tree)
    return cut(roots[:top], 0)


def max_depth(tree: list[dict]) -> int:
    """Deepest reply level present: -1 for no comments, 0 for top-level only, 1 with direct replies, ..."""
    if not tree:
        return -1
    return max(1 + max_depth(n["replies"]) if n["replies"] else 0 for n in tree)


def count(tree: list[dict]) -> int:
    return sum(1 + count(n["replies"]) for n in tree)
