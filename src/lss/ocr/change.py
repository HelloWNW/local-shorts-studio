"""Has the text in a box changed? Cheap pixel tests on every source frame, so that the models run only when needed.

A burned-in subtitle is drawn on the same pixels of every frame it is shown in, while the picture behind it moves. A
`Template` remembers the strong edges of a text box (the glyph outlines); `changed` is the share of them that no longer
have their grey value. `Surface` notices edges that newly hold still anywhere in the frame: text that just appeared.
Frames here are grey uint8 arrays (the green channel of the RGB frame).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

EDGE = 70  # grey step between neighbouring pixels that counts as an edge: text outlines, rarely the picture
SAME_GREY = 48  # a pixel this close to the template's grey still shows it
CHANGED = 0.3  # share of a box's glyph pixels that differ: other text (compression alone stays under 0.1)
STATIC_LEFT = 0.3  # share of the edges that hold still in the next frame for the template to be trusted
MIN_PIXELS = 24  # a template with fewer pixels cannot tell anything
FAINT_EDGE, FAINT_GREY = 24, 12  # the same two steps for text too faint for EDGE and SAME_GREY
SHIFT = 6  # px: how far `moved` looks
MOVED = 0.2  # share of the old glyph pixels that may differ there
INK, INK_PAD = 2, 0.08  # pixels that make a row or column part of the text; margin, of the detector box's height

CELL = 32  # px of the half-size frame: the grid of `Surface`
NEW_EDGES = 40  # static edge pixels a cell gains over the last look at it: something new holds still there


def edges(grey: Any, step: int = EDGE) -> Any:
    """Mask of the pixels next to a strong step in grey."""
    import numpy as np

    g = grey.astype(np.int16)
    out = np.zeros(g.shape, bool)
    dx = np.abs(g[:, 1:] - g[:, :-1]) > step
    dy = np.abs(g[1:] - g[:-1]) > step
    out[:, 1:] |= dx
    out[:, :-1] |= dx
    out[1:] |= dy
    out[:-1] |= dy
    return out


class Template:
    """The glyph pixels of a text box (pixel coordinates x0, y0, x1, y1) as one frame shows them."""

    def __init__(self, grey: Any, box: tuple[int, int, int, int]):
        import numpy as np

        self.box = box
        x0, y0, x1, y1 = box
        crop = grey[y0:y1, x0:x1]
        self.mask, self.tolerance = edges(crop), SAME_GREY
        if self.mask.sum() < MIN_PIXELS:
            self.mask, self.tolerance = edges(crop, FAINT_EDGE), FAINT_GREY
        self.values = crop.astype(np.int16)

    def _differ(self, grey: Any) -> Any:
        import numpy as np

        x0, y0, x1, y1 = self.box
        return np.abs(grey[y0:y1, x0:x1].astype(np.int16) - self.values) > self.tolerance

    def settle(self, grey: Any) -> None:
        """Keep only the edges that hold still in a neighbouring frame: the moving picture behind the text drops out.
        Left as it is when hardly any do (the text changed in that very frame)."""
        still = self.mask & ~self._differ(grey)
        if still.sum() >= max(MIN_PIXELS, STATIC_LEFT * self.mask.sum()):
            self.mask = still

    def changed(self, grey: Any) -> float:
        """Share of the glyph pixels that differ in `grey` (0: the same text in the same place). 1 without enough
        glyph pixels to tell: that text holds only where the detector has seen it."""
        total = int(self.mask.sum())
        if total < MIN_PIXELS:
            return 1.0
        return float((self.mask & self._differ(grey)).sum()) / total

    def tight(self, within: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """The text itself inside the detector's box `within`: the extent of the glyph pixels plus a few px. The
        detector draws its box with a wide margin around the text."""
        import numpy as np

        rows, cols = (np.flatnonzero(self.mask.sum(axis) >= INK) for axis in (1, 0))
        if not len(rows) or not len(cols):
            return within
        x0, y0 = self.box[0], self.box[1]
        pad = max(2, round(INK_PAD * (within[3] - within[1])))
        out = (
            max(within[0], x0 + int(cols[0]) - pad),
            max(within[1], y0 + int(rows[0]) - pad),
            min(within[2], x0 + int(cols[-1]) + 1 + pad),
            min(within[3], y0 + int(rows[-1]) + 1 + pad),
        )
        return out if out[0] < out[2] and out[1] < out[3] else within

    def holds(self, grey: Any) -> bool:
        return self.changed(grey) <= CHANGED

    def moved(self, grey: Any, new: Template) -> bool:
        """Whether `new`, of the frame `grey`, shows the glyphs of this one a few px away: text on something that
        moves, not other text. Both ways round: the old glyphs are there, and the new box has few others."""
        import numpy as np

        total, x0, y0, x1, y1 = int(self.mask.sum()), *self.box
        if total < MIN_PIXELS:
            return False
        h, w = grey.shape
        for dy in range(-SHIFT, SHIFT + 1, 2):
            for dx in range(-SHIFT, SHIFT + 1, 2):
                if x0 + dx < 0 or y0 + dy < 0 or x1 + dx > w or y1 + dy > h:
                    continue
                there = grey[y0 + dy : y1 + dy, x0 + dx : x1 + dx].astype(np.int16)
                if (self.mask & (np.abs(there - self.values) > SAME_GREY)).sum() > MOVED * total:
                    continue
                # the other way: the new glyph pixels, looked up in the old picture
                rows, cols = np.nonzero(new.mask)
                oy, ox = rows + new.box[1] - y0 - dy, cols + new.box[0] - x0 - dx
                inside = (oy >= 0) & (ox >= 0) & (oy < y1 - y0) & (ox < x1 - x0)
                differ = (
                    np.abs(new.values[rows[inside], cols[inside]] - self.values[oy[inside], ox[inside]]) > SAME_GREY
                )
                if differ.sum() + (~inside).sum() <= CHANGED * len(rows):
                    return True
        return False


class Surface:
    """Where the frame holds still, on a coarse grid: `appeared` gives the cells that have had many more static edges
    than at the last look (new text) in two frames running, without looking at any box. Nothing has been looked at
    before the first frame, so text that is there from the start counts as new."""

    def __init__(self) -> None:
        self._previous: Any = None
        self._marked: Any = None
        self._now: Any = None
        self._new: Any = None

    def appeared(self, grey: Any) -> Any:
        """Boolean grid (cells of 2 * CELL px of the frame), or None on the first frame."""
        import numpy as np

        small = grey[::2, ::2].astype(np.int16)
        e = edges(small)
        previous, self._previous = self._previous, (small, e)
        if previous is None:
            return None
        still = e & previous[1] & (np.abs(small - previous[0]) <= SAME_GREY)
        rows, cols = -(-still.shape[0] // CELL), -(-still.shape[1] // CELL)
        padded = np.zeros((rows * CELL, cols * CELL), bool)
        padded[: still.shape[0], : still.shape[1]] = still
        self._now = padded.reshape(rows, CELL, cols, CELL).sum((1, 3))
        if self._marked is None:
            self._marked = np.zeros_like(self._now)
        before, self._new = self._new, self._now - self._marked >= NEW_EDGES
        return self._new if before is None else self._new & before

    def known(self, cells: Any, boxes: Sequence[tuple[int, int, int, int]]) -> Any:
        """`cells` without those whose middle is at text that is being followed."""
        side = 2 * CELL
        out = cells.copy()
        for x0, y0, x1, y1 in boxes:
            out[
                max(0, (y0 + side // 2 - 1) // side) : (y1 + side // 2) // side,
                max(0, (x0 + side // 2 - 1) // side) : (x1 + side // 2) // side,
            ] = False
        return out

    def mark(self, looked: Sequence[tuple[int, int, int, int]] | None = None) -> None:
        """The detector has looked at these boxes of the current frame. None: at the whole frame, where small text
        that is new may have been missed, so new cells stay new until a look at them alone."""
        import numpy as np

        if self._now is None:
            return
        if looked is None:
            self._marked = np.where(self._new, self._marked, self._now)
            return
        side = 2 * CELL
        for x0, y0, x1, y1 in looked:
            cells = (slice(y0 // side, -(-y1 // side)), slice(x0 // side, -(-x1 // side)))
            self._marked[cells] = self._now[cells]


def regions(cells: Any) -> list[tuple[int, int, int, int]]:
    """Boxes (frame px) around the groups of adjacent true cells of `Surface.appeared`."""
    side = 2 * CELL
    todo = {(int(r), int(c)) for r, c in zip(*cells.nonzero(), strict=True)}
    out = []
    while todo:
        stack, group = [todo.pop()], []
        while stack:
            r, c = stack.pop()
            group.append((r, c))
            near = {(r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1)} & todo
            todo -= near
            stack.extend(near)
        rows, cols = [r for r, _ in group], [c for _, c in group]
        out.append((min(cols) * side, min(rows) * side, (max(cols) + 1) * side, (max(rows) + 1) * side))
    return sorted(out)


def shift(before: Any, after: Any, box: tuple[int, int, int, int], reach: int = 24) -> tuple[int, int] | None:
    """How far (dx, dy, in px of these grey images) the picture around `box` moved from `before` to `after`; the
    text itself is left out. None when the surroundings are too flat or match nowhere."""
    import numpy as np

    h, w = before.shape
    x0, y0, x1, y1 = box
    pad = max(12, y1 - y0)
    left, top, right, bottom = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    patch = before[top:bottom, left:right].astype(np.int16)
    ring = np.ones(patch.shape, bool)
    ring[max(0, y0 - top) : y1 - top, max(0, x0 - left) : x1 - left] = False
    if ring.sum() < MIN_PIXELS or patch[ring].std() < 6:
        return None
    rows, cols = np.nonzero(ring)
    values = patch[rows, cols]
    rows, cols = rows + top, cols + left
    flat = after.astype(np.int16).ravel()

    def error(dx: int, dy: int) -> float:
        r, c = rows + dy, cols + dx
        inside = (r >= 0) & (c >= 0) & (r < h) & (c < w)
        if inside.sum() < len(values) / 2:
            return np.inf
        return float(np.abs(flat[r[inside] * w + c[inside]] - values[inside]).mean())

    coarse = min((error(dx, dy), dx, dy) for dx in range(-reach, reach + 1, 3) for dy in range(-reach, reach + 1, 3))
    fine = min((error(coarse[1] + i, coarse[2] + j), coarse[1] + i, coarse[2] + j)
               for i in (-1, 0, 1) for j in (-1, 0, 1))  # fmt: skip
    return (fine[1], fine[2]) if fine[0] <= 0.8 * values.std() else None
