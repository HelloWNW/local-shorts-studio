"""Comment trees for the ingest bundle: normalise a source's raw comments, trim to top-X / depth-Y (issue #21).

A comment source (see comment_sources.py) returns either a flat list whose `parent` is "root" or another
comment's id (yt-dlp's form) or a nested list with `replies`. `to_tree` turns both into nodes
{id, author, text, likes, reply_count, timestamp, replies}; `trim` then applies the request, whatever the
source returned.

Popular order: top-level comments keep the platform's own ranking when the source returned it (platform_sorted);
otherwise every level is ranked by a popularity score = likes + reply count (the platform's count when the
source gives one, else the replies received), ties: older first. Sources fetch a candidate pool larger than
`top` (CommentOptions.pool) so the ranking has something to choose from.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class CommentOptions:
    top: int = 20  # top-level comments to keep; 0 = none
    depth: int = 2  # reply levels: 0 = top-level only, 1 = plus direct replies, ...
    max_replies: int | None = 10  # per comment; None = no cap
    pool_factor: int = 5  # candidates fetched before ranking = top * pool_factor ...
    max_pool: int = 500  # ... capped here (never below top)

    def __post_init__(self) -> None:
        if self.top < 0 or self.depth < 0 or (self.max_replies is not None and self.max_replies < 0):
            raise ValueError("comments top, depth and max_replies must be >= 0")
        if self.pool_factor < 1 or self.max_pool < 1:
            raise ValueError("comments pool_factor and max_pool must be >= 1")

    @property
    def pool(self) -> int:
        """Top-level candidates to fetch before ranking."""
        return max(self.top, min(self.top * self.pool_factor, self.max_pool))

    def reply_pool(self) -> int | None:
        """Reply candidates to fetch per thread before ranking (None = no cap)."""
        if self.max_replies is None:
            return None
        return max(self.max_replies, min(self.max_replies * self.pool_factor, self.max_pool))


REPLY_COUNT_KEYS = ("reply_count", "child_comment_count", "replies_count")


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _node(c: dict) -> dict:
    likes = _int(c.get("like_count"))
    reply_count = next((_int(c.get(k)) for k in REPLY_COUNT_KEYS if _int(c.get(k)) is not None), None)
    return {
        "id": str(c.get("id")),
        "author": c.get("author"),
        "text": c.get("text") or "",
        "likes": (likes if likes is not None else _int(c.get("likes"))) or 0,
        "reply_count": reply_count,  # the platform's count; filled from replies received if it gave none
        "timestamp": c.get("timestamp"),
        "replies": [],
    }


def _fill_reply_counts(nodes: list[dict]) -> list[dict]:
    for n in nodes:
        _fill_reply_counts(n["replies"])
        if n["reply_count"] is None:
            n["reply_count"] = len(n["replies"])
    return nodes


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
    return _fill_reply_counts(roots)


def _nested(c: dict) -> dict:
    node = _node(c)
    node["replies"] = [_nested(r) for r in c.get("replies") or [] if isinstance(r, dict) and r.get("id") is not None]
    return node


def to_tree(raw: Iterable[dict]) -> list[dict]:
    """Normalise a source's comments: flat with `parent` ids (yt-dlp) or nested with `replies`.

    Accepts `like_count` or `likes`, and `reply_count` / `child_comment_count` / `replies_count`.
    Entries without an id are dropped.
    """
    items = [c for c in raw if isinstance(c, dict)]
    if any("replies" in c for c in items):
        return _fill_reply_counts([_nested(c) for c in items if c.get("id") is not None])
    return build_tree(items)


def score(n: dict) -> int:
    """Popularity: likes + replies (the platform's reply count, else the replies received)."""
    replies = n.get("reply_count")
    return (n.get("likes") or 0) + (replies if replies is not None else len(n.get("replies") or []))


def by_score(nodes: list[dict]) -> list[dict]:
    """Most popular first; ties: older first, then no timestamp. sorted() is stable: equal keys keep source order."""
    return sorted(nodes, key=lambda n: (-score(n), n.get("timestamp") is None, n.get("timestamp") or 0))


def trim(
    tree: list[dict],
    top: int,
    depth: int,
    *,
    max_replies: int | None = None,
    platform_sorted: bool = False,
) -> list[dict]:
    """Keep `top` top-level comments and replies down to `depth` levels (0 = top-level only).

    platform_sorted: the source returned top-level comments in the platform's own popular order (YouTube "top");
    otherwise they are ranked by `score`. Replies are always ranked by `score`; `max_replies` caps each thread.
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
                ranked = by_score(n["replies"])
                if max_replies is not None:
                    ranked = ranked[:max_replies]
                kids = cut(ranked, level + 1)
            out.append({**n, "replies": kids})
        return out

    roots = tree if platform_sorted else by_score(tree)
    return cut(roots[:top], 0)


def max_depth(tree: list[dict]) -> int:
    """Deepest reply level present: -1 for no comments, 0 for top-level only, 1 with direct replies, ..."""
    if not tree:
        return -1
    return max(1 + max_depth(n["replies"]) if n["replies"] else 0 for n in tree)


def count(tree: list[dict]) -> int:
    return sum(1 + count(n["replies"]) for n in tree)
