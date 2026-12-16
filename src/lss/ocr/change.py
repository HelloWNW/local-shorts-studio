"""Has the text in a box changed? Cheap pixel tests on every source frame, so that the models run only when needed.

A burned-in subtitle is drawn on the same pixels of every frame it is shown in, while the picture behind it moves. A
`Template` remembers the strong edges of a text box (the glyph outlines); `changed` is the share of them that no longer
have their grey value. `Surface` notices edges that newly hold still anywhere in the frame: text that just appeared.
Frames here are grey uint8 arrays (the green channel of the RGB frame).
"""

from __future__ import annotations

from typing import Any

EDGE = 70  # grey step between neighbouring pixels that counts as an edge: text outlines, rarely the picture
SAME_GREY = 48  # a pixel this close to the template's grey still shows it
CHANGED = 0.3  # share of a box's glyph pixels that differ: other text (compression alone stays under 0.1)
STATIC_LEFT = 0.3  # share of the edges that hold still in the next frame for the template to be trusted
MIN_PIXELS = 24  # a template with fewer pixels cannot tell anything
SHIFT = 6  # px: how far `moved` looks
MOVED = 0.2  # share of the old glyph pixels that may differ there
INK, INK_PAD = 2, 0.08  # pixels that make a row or column part of the text; margin, of the detector box's height

CELL = 32  # px of the half-size frame: the grid of `Surface`
NEW_EDGES = 40  # static edge pixels a cell gains over the last detection: something new holds still there


def edges(grey: Any) -> Any:
    """Mask of the pixels next to a strong step in grey."""
    import numpy as np

    g = grey.astype(np.int16)
    out = np.zeros(g.shape, bool)
    dx = np.abs(g[:, 1:] - g[:, :-1]) > EDGE
    dy = np.abs(g[1:] - g[:-1]) > EDGE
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
        self.mask = edges(crop)
        self.values = crop.astype(np.int16)

    def _differ(self, grey: Any) -> Any:
        import numpy as np

        x0, y0, x1, y1 = self.box
        return np.abs(grey[y0:y1, x0:x1].astype(np.int16) - self.values) > SAME_GREY

    def settle(self, grey: Any) -> None:
        """Keep only the edges that hold still in a neighbouring frame: the moving picture behind the text drops out.
        Left as it is when hardly any do (the text changed in that very frame)."""
        still = self.mask & ~self._differ(grey)
        if still.sum() >= max(MIN_PIXELS, STATIC_LEFT * self.mask.sum()):
            self.mask = still

    def changed(self, grey: Any) -> float:
        """Share of the glyph pixels that differ in `grey` (0: the same text in the same place)."""
        total = int(self.mask.sum())
        if total < MIN_PIXELS:
            return 0.0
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
    """Where the frame holds still, on a coarse grid: `appeared` is true when a cell has many more static edges than at
    the last `mark` (new text), without looking at any box."""

    def __init__(self) -> None:
        self._previous: Any = None
        self._marked: Any = None
        self._now: Any = None

    def appeared(self, grey: Any) -> bool:
        import numpy as np

        small = grey[::2, ::2].astype(np.int16)
        e = edges(small)
        previous, self._previous = self._previous, (small, e)
        if previous is None:
            return False
        still = e & previous[1] & (np.abs(small - previous[0]) <= SAME_GREY)
        h, w = still.shape[0] // CELL * CELL, still.shape[1] // CELL * CELL
        self._now = still[:h, :w].reshape(h // CELL, CELL, w // CELL, CELL).sum((1, 3))
        return self._marked is not None and bool((self._now - self._marked >= NEW_EDGES).any())

    def mark(self) -> None:
        """A detection has looked at the current frame."""
        self._marked = self._now
