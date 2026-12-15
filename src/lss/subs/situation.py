"""The situation a translation needs (issue #50): text alone does not carry it ("double pet" became ダブルペット,
with DeepL too). Built from the scene stage (what the vision model saw), the post's title and the most liked comments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_COMMENTS = 5
NOTE_CHARS = 300


def _short(text: object, limit: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


@dataclass(frozen=True)
class Situation:
    brief: str = ""  # who is who to whom, what they do, where, what is funny
    title: str = ""
    comments: tuple[str, ...] = ()  # most liked first
    frames: tuple[tuple[float, str], ...] = ()  # (clip time, what the frame shows)
    joke: str = ""  # the point of the video, when the script has found it

    def seen(self, start: float, end: float) -> str:
        """What the picture shows while a line from `start` to `end` (clip time) is said: the frames inside it, else
        the nearest one."""
        inside = [d for t, d in self.frames if start - 0.5 <= t <= end + 0.5 and d]
        if not inside and self.frames:
            mid = (start + end) / 2
            inside = [min(self.frames, key=lambda f: abs(f[0] - mid))[1]]
        return _short(" / ".join(inside[:2]), NOTE_CHARS)

    def block(self) -> dict:
        """The part of a prompt body that tells the situation; empty fields left out."""
        out = {
            "situation": self.brief,
            "video_title": self.title,
            "point_of_the_video": self.joke,
            "top_viewer_comments": list(self.comments),
        }
        return {k: v for k, v in out.items() if v}

    def __bool__(self) -> bool:
        return bool(self.brief or self.title or self.comments or self.frames or self.joke)


def situation_from(
    scene: Mapping | None, meta: Mapping | None = None, comments: Sequence[str] = (), joke: str = ""
) -> Situation:
    """scene/scene.json (its `situation` brief; older scenes: setting, people and action) + the post."""
    scene, meta = scene or {}, meta or {}
    brief = scene.get("situation") or " ".join(
        f"{k.capitalize()}: {scene[k]}" for k in ("setting", "people", "action") if scene.get(k)
    )
    frames = tuple(
        (float(f["t"]), _short(f.get("description"), NOTE_CHARS))
        for f in scene.get("frames") or []
        if isinstance(f, Mapping) and "t" in f
    )
    return Situation(
        brief=_short(brief, 1200),
        title=_short(meta.get("title"), 200),
        comments=tuple(_short(c, 200) for c in comments if str(c).strip())[:MAX_COMMENTS],
        frames=frames,
        joke=_short(joke, 300),
    )
