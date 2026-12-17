"""Has the text in a box changed? Cheap pixel tests on every source frame, so that the models run only when needed.

A burned-in subtitle is drawn on the same pixels of every frame it is shown in, while the picture behind it moves. A
`Template` remembers the strong edges of a text box (the glyph outlines); `changed` is the share of them that no longer
have their grey value, and `offsets` finds where each side of the text is now. `Surface` notices edges that newly
hold still anywhere in the frame: text that just appeared.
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
FAINT_SHARE = 0.02  # text with fewer strong edges than this share of its box is faint
REACH = 8  # px: how far `offsets` looks for a side of the text
QUIET = 0.1  # share of differing glyph pixels up to which the text has not moved at all
KEPT_REACH = 0.85  # share of its width and height that a refined template keeps
MATCH = 0.2  # share of differing pixels at which a side is found somewhere else
BETTER = 0.1  # how much better than in place a side must be seen elsewhere to have moved: less is noise behind it
SEARCH_PIXELS = 700  # glyph pixels of one side compared per offset, at most
INSIDE = 2  # px around the text box whose edges are its own (a line right above or below is not)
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


def _reach(mask: Any, axis: int) -> int:
    """How far the set pixels of `mask` reach across `axis`: width for 0, height for 1."""
    used = mask.any(axis=axis).nonzero()[0]
    return int(used[-1] - used[0]) + 1 if used.size else 0


class Template:
    """The glyph pixels of a text box (pixel coordinates x0, y0, x1, y1) as one frame shows them."""

    def __init__(
        self,
        grey: Any,
        box: tuple[int, int, int, int],
        text: tuple[int, int, int, int] | None = None,
        others: Sequence[tuple[int, int, int, int]] = (),
    ):
        """`box`: the pixels looked at. `text`: the detector's box in it, whose edges alone are the template, without
        those of `others` (lines lying across it)."""
        import numpy as np

        self.box = box
        x0, y0, x1, y1 = box
        crop = grey[y0:y1, x0:x1]
        own = np.ones(crop.shape, bool)
        if text:
            own[:] = False
            own[
                max(0, text[1] - INSIDE - y0) : text[3] + INSIDE - y0,
                max(0, text[0] - INSIDE - x0) : text[2] + INSIDE - x0,
            ] = True
        for o in others:
            own[max(0, o[1] - y0) : max(0, o[3] - y0), max(0, o[0] - x0) : max(0, o[2] - x0)] = False
        self.mask, self.tolerance = edges(crop) & own, SAME_GREY
        if self.mask.sum() < max(MIN_PIXELS, FAINT_SHARE * own.sum()):  # too faint for the usual steps
            self.mask, self.tolerance = edges(crop, FAINT_EDGE) & own, FAINT_GREY
        self.values = crop.astype(np.int16)
        self._sides: list[tuple[Any, Any, Any]] | None = None
        self.full: int | None = None  # pixels of the template before `refine`

    def _differ(self, grey: Any) -> Any:
        import numpy as np

        x0, y0, x1, y1 = self.box
        return np.abs(grey[y0:y1, x0:x1].astype(np.int16) - self.values) > self.tolerance

    def settle(self, grey: Any) -> None:
        """Keep only the edges that hold still in a neighbouring frame: the moving picture behind the text drops out.
        Left as it is when hardly any do (the text changed in that very frame)."""
        still = self.mask & ~self._differ(grey)
        if still.sum() >= max(MIN_PIXELS, STATIC_LEFT * self.mask.sum()):
            self.mask, self._sides = still, None

    def refine(self, grey: Any) -> None:
        """Of a frame that shows the text in place: edges that changed were the picture behind it, not the text."""
        still = self.mask & ~self._differ(grey)
        if self.full is None:
            self.full = int(self.mask.sum())
        enough = still.sum() >= max(MIN_PIXELS, STATIC_LEFT * self.full) and still.sum() < self.mask.sum()
        # a part of what was read is not it: the edges left have to reach as far as before
        if enough and all(_reach(still, axis) >= KEPT_REACH * _reach(self.mask, axis) for axis in (0, 1)):
            self.mask, self._sides = still, None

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

    def offsets(self, grey: Any) -> tuple[int, int, int, int] | None:
        """How far the left, right, top and bottom of the text are from where the template has them, in px: the two
        halves across and the two halves down are looked for on their own, so that text that grows or shrinks shows.
        None when a half is nowhere within REACH: these are other pixels."""
        changed = self.changed(grey)
        if changed <= QUIET:
            return (0, 0, 0, 0)
        if int(self.mask.sum()) < MIN_PIXELS:
            return None
        found = [self._find(grey, side) for side in self._halves()]
        if any(f is None for f in found):
            return None
        left, right, top, bottom = found
        return (left[0], right[0], top[1], bottom[1])

    def holds(self, grey: Any) -> bool:
        return self.offsets(grey) is not None

    def _halves(self) -> list[tuple[Any, Any, Any]]:
        """(rows, columns, grey values) of the glyph pixels of the left, right, top and bottom half, in the frame."""
        import numpy as np

        if self._sides is None:
            rows, cols = np.nonzero(self.mask)
            values = self.values[rows, cols]
            middle_x, middle_y = (cols.min() + cols.max()) / 2, (rows.min() + rows.max()) / 2
            self._sides = []
            for part in (cols <= middle_x, cols > middle_x, rows <= middle_y, rows > middle_y):
                picked = np.flatnonzero(part)
                picked = picked[:: max(1, len(picked) // SEARCH_PIXELS)]
                self._sides.append((rows[picked] + self.box[1], cols[picked] + self.box[0], values[picked]))
        return self._sides

    def _find(self, grey: Any, side: tuple[Any, Any, Any]) -> tuple[int, int] | None:
        """(dx, dy) at which the pixels of one half are seen best, the smallest of equal ones; None: nowhere."""
        import numpy as np

        rows, cols, values = side
        if not len(rows):
            return (0, 0)
        h, w = grey.shape
        steps = np.arange(-REACH, REACH + 1)
        dy, dx = (g.ravel() for g in np.meshgrid(steps, steps, indexing="ij"))
        r = np.clip(rows[None, :] + dy[:, None], 0, h - 1)
        c = np.clip(cols[None, :] + dx[:, None], 0, w - 1)
        differ = (np.abs(grey[r, c].astype(np.int16) - values) > self.tolerance).mean(1)
        far = np.abs(dx) + np.abs(dy)
        best = np.lexsort((far, differ))[0]
        here = int(np.flatnonzero(far == 0)[0])
        if differ[here] - differ[best] < BETTER:
            best = here
        # in place, as much may differ as of other text never does; somewhere else, only a good match counts
        return (int(dx[best]), int(dy[best])) if differ[best] <= (CHANGED if best == here else MATCH) else None


class Surface:
    """Where the frame holds still, on a coarse grid: `appeared` gives the cells that have had many more static edges
    than at the last look (new text) in the frame that has just stayed still, without looking at any box. Nothing has
    been looked at before the first frame, so text that is there from the start counts as new."""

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
        self._new = self._now - self._marked >= NEW_EDGES
        return self._new  # one frame is enough: text that stays 2 frames is stored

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
