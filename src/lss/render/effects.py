"""Edit effects on the picture: cut transitions (flash, zoom, whip, freeze), punch-ins and shakes (docs/classes.md,
"Effects").

Pure functions: when each effect happens, which sound effects move onto it, and the ffmpeg filters that draw it. The
text animation is in lss.subs.animate. Everything is computed from the job's files, so a re-render is identical.

The picture moves by scaling the video area up for a moment and cropping it back to its size (`scale` with
`eval=frame`, then `crop`): outside the effects the size does not change and the scaler is not used, so a video
with a few effects costs about as much as one without.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from lss.classes.model import Effects
from lss.render.audio import sfx_category

EDGE_SEC = 0.4  # no cut effect this close to the start or the end of the clip
CUT_GAP_SEC = 1.0  # cuts closer together than this are one
MAX_CUTS = 12
PUNCH_GAP_SEC = 1.5
MAX_PUNCHES = 10
ALIGN_SEC = 0.3  # a sound effect this close to a cut or a punch-in moves onto it
PUNCH_IN_SEC, PUNCH_OUT_SEC = 0.25, 0.4
CUT_ZOOM, CUT_ZOOM_SEC = 0.15, 0.35  # the new shot starts this much bigger and settles back
WHIP_SEC, WHIP_ZOOM, WHIP_PX, WHIP_BLUR = 0.12, 0.10, 50, 40  # half length; slide in px over the half; blur radius
SHAKE_SEC, SHAKE_ZOOM, SHAKE_PX, SHAKE_HZ = 0.3, 0.04, 12, 14
FLASH = ((0.05, 0.85), (0.05, 0.55), (0.05, 0.25))  # steps of (seconds, white opacity)
FREEZE_SEC, MAX_FREEZES = 0.5, 4  # the picture stops on a reaction; the sound goes on
SCENE_THRESHOLD = 0.3  # ffmpeg's scene score for a cut when the reframe stage found none
CUT_SFX = frozenset({"transition"})  # sound effects that belong on a cut
PUNCH_SFX = frozenset({"pop", "surprise"})  # ... and on a punch-in
SHAKE_SFX = frozenset({"surprise"})


@dataclass(frozen=True)
class Settings:
    """A class's `edit.effects` with every default filled in. The defaults are the look before effects."""

    cut: str = "none"
    punch: bool = False
    punch_scale: float = 1.1
    punch_at: str = "emphasis"
    text: str = "none"
    keywords: str = "colour"
    title: str = "static"
    shake: bool = False

    @classmethod
    def of(cls, fx: Effects | None) -> Settings:
        if fx is None:
            return cls()
        p, d = fx.punch_in, cls()
        return cls(
            cut=fx.cut or d.cut,
            punch=bool(p and p.on),
            punch_scale=p.scale if p and p.scale is not None else d.punch_scale,
            punch_at=p.at if p and p.at else d.punch_at,
            text=fx.text or d.text,
            keywords=fx.keywords or d.keywords,
            title=fx.title or d.title,
            shake=bool(fx.shake),
        )


@dataclass(frozen=True)
class Plan:
    """When the picture effects happen, in seconds of the clip."""

    cuts: tuple[float, ...] = ()
    punches: tuple[float, ...] = ()
    shakes: tuple[float, ...] = ()
    freezes: tuple[float, ...] = ()

    def record(self, s: Settings) -> dict:
        """The part of render.json that says what was done."""
        return {
            "cut": s.cut,
            "cuts": [round(t, 3) for t in self.cuts],
            "freezes": [round(t, 3) for t in self.freezes],
            "punch_in": {"scale": s.punch_scale, "at": s.punch_at} if s.punch else None,
            "punch_ins": [round(t, 3) for t in self.punches],
            "shakes": [round(t, 3) for t in self.shakes],
            "text": s.text,
            "keywords": s.keywords,
            "title": s.title,
        }


def scene_starts(reframe: Mapping | None) -> list[float]:
    """Starts of the scenes the reframe stage found (after the first): the cuts inside the clip. Empty for a clip
    that was only trimmed or padded, which has no scene record."""
    scenes = ((reframe or {}).get("trajectory") or {}).get("scenes") or []
    return sorted(float(s["start"]) for s in scenes if isinstance(s, Mapping) and float(s.get("start") or 0) > 0)


def parse_scene_log(log: str) -> list[float]:
    """Times of the frames ffmpeg's `select='gt(scene,X)',showinfo` let through."""
    return sorted({round(float(t), 3) for t in re.findall(r"pts_time:\s*([0-9.]+)", log)})


def cut_times(scenes: Iterable[float], hook_end: float | None, clip_sec: float) -> list[float]:
    """The cuts that get a transition: the clip's own cuts and the end of the hook (our opening line), inside the
    clip, one per CUT_GAP_SEC, at most MAX_CUTS."""
    out: list[float] = []
    for t in sorted([*scenes, *([hook_end] if hook_end is not None else [])]):
        if not EDGE_SEC <= t <= clip_sec - EDGE_SEC or (out and t - out[-1] < CUT_GAP_SEC):
            continue
        out.append(t)
    return out[:MAX_CUTS]


def freeze_times(s: Settings, captions: Sequence[Mapping], hook_end: float | None, clip_sec: float) -> list[float]:
    """`cut: freeze`: the picture stops for FREEZE_SEC where a reaction caption comes in, and where the hook ends."""
    if s.cut != "freeze":
        return []
    wanted = [float(c["start"]) for c in captions if c.get("kind") == "reaction"]
    wanted += [hook_end] if hook_end is not None else []
    out: list[float] = []
    for t in sorted(wanted):
        if not EDGE_SEC <= t <= clip_sec - FREEZE_SEC - 0.1 or (out and t - out[-1] < FREEZE_SEC + CUT_GAP_SEC):
            continue
        out.append(t)
    return out[:MAX_FREEZES]


def _contains(text: str, words: Sequence[str]) -> bool:
    low = text.lower()
    return any(w and w.lower() in low for w in words)


def punch_times(
    s: Settings,
    clip_sec: float,
    *,
    captions: Sequence[Mapping] = (),
    keywords: Sequence[str] = (),
    sfx: Sequence[tuple[str, float]] = (),
    cuts: Sequence[float] = (),
) -> list[float]:
    """When the picture punches in: at emphasis captions, narration captions with a keyword, or sound effects (not
    transitions, those are on cuts). Never right on a cut that has its own zoom; PUNCH_GAP_SEC apart."""
    if not s.punch:
        return []
    if s.punch_at == "emphasis":
        wanted = [float(c["start"]) for c in captions if c.get("kind") == "emphasis"]
    elif s.punch_at == "keywords":
        wanted = [
            float(c["start"]) for c in captions if c.get("kind") == "narration" and _contains(str(c["text"]), keywords)
        ]
    else:
        wanted = [t for category, t in sfx if category not in CUT_SFX]
    moving_cuts = cuts if s.cut in ("zoom", "whip") else ()
    out: list[float] = []
    for t in sorted(wanted):
        if not 0 <= t <= clip_sec - PUNCH_IN_SEC:
            continue
        if any(abs(t - c) < 0.5 for c in moving_cuts) or (out and t - out[-1] < PUNCH_GAP_SEC):
            continue
        out.append(t)
    return out[:MAX_PUNCHES]


def align_sfx(events: Sequence[Mapping], cuts: Sequence[float], punches: Sequence[float]) -> list[dict]:
    """The script's sound effects, with a transition that is within ALIGN_SEC of a cut moved onto the cut, and a
    pop or surprise within ALIGN_SEC of a punch-in moved onto it. Nothing is added: the others stay where they are."""
    out = []
    for e in events:
        e = dict(e)
        category, at = sfx_category(e), float(e["time_sec"])
        targets = cuts if category in CUT_SFX else punches if category in PUNCH_SFX else ()
        near = min(targets, key=lambda x: abs(x - at), default=None)
        if near is not None and abs(near - at) <= ALIGN_SEC:
            e["time_sec"] = round(near, 3)
        out.append(e)
    return out


def shake_times(s: Settings, effects: Iterable[tuple[str, float]]) -> list[float]:
    """The sound effects that shake the picture: every `surprise`, when the class wants it."""
    return sorted(t for category, t in effects if s.shake and category in SHAKE_SFX)


# ---------- keeping clear of burned-in text ----------
def suppress(plan: Plan, s: Settings, protected: Sequence[tuple[float, float]]) -> tuple[Plan, list[dict]]:
    """The plan without the picture movements (zoom or whip cut, punch-in, shake, freeze) whose whole active time
    meets a protected time (seconds: a translation of burned-in text and the blur under it are placed on the
    picture as it is, not on a moving or held one). Flash and everything else stay. Same in plain and blur mode, so
    the two can be compared. Returns the plan and what was left out."""
    left_out: list[dict] = []

    def keep(kind: str, times: Sequence[float], length: Callable[[float], tuple[float, float]]) -> tuple[float, ...]:
        kept = []
        for t in times:
            a, b = length(t)
            if any(a < pe and ps < b for ps, pe in protected):
                left_out.append({"effect": kind, "time": round(t, 3), "interval": [round(a, 3), round(b, 3)]})
            else:
                kept.append(t)
        return tuple(kept)

    cuts = plan.cuts
    if s.cut == "zoom":
        cuts = keep("zoom_cut", plan.cuts, lambda t: (t, t + CUT_ZOOM_SEC))
    elif s.cut == "whip":
        cuts = keep("whip_cut", plan.cuts, lambda t: (t - WHIP_SEC, t + WHIP_SEC))
    punches = keep("punch_in", plan.punches, lambda t: (t, t + PUNCH_IN_SEC + PUNCH_OUT_SEC))
    shakes = keep("shake", plan.shakes, lambda t: (t, t + SHAKE_SEC))
    freezes = keep("freeze", plan.freezes, lambda t: (t, t + FREEZE_SEC))
    return Plan(cuts=cuts, punches=punches, shakes=shakes, freezes=freezes), left_out


# ---------- ffmpeg ----------
def _max(terms: Sequence[str]) -> str:
    """max() of any number of terms (ffmpeg's takes two)."""
    out = terms[0]
    for t in terms[1:]:
        out = f"max({out},{t})"
    return out


def _between(a: float, b: float) -> str:
    return f"gte(t,{a:.3f})*lt(t,{b:.3f})"


def zoom_expression(plan: Plan, s: Settings) -> str | None:
    """The scale of the video area over time (1 = as it is); None when it never changes."""
    terms = []
    for p in plan.punches:
        end = p + PUNCH_IN_SEC + PUNCH_OUT_SEC
        terms.append(f"{s.punch_scale - 1:.3f}*clip(min((t-{p:.3f})/{PUNCH_IN_SEC},({end:.3f}-t)/{PUNCH_OUT_SEC}),0,1)")
    for c in plan.cuts:
        if s.cut == "zoom":
            terms.append(f"{CUT_ZOOM}*clip(({c + CUT_ZOOM_SEC:.3f}-t)/{CUT_ZOOM_SEC},0,1)*gte(t,{c:.3f})")
        elif s.cut == "whip":
            terms.append(f"{WHIP_ZOOM}*{_between(c - WHIP_SEC, c + WHIP_SEC)}")
    terms += [f"{SHAKE_ZOOM}*{_between(x, x + SHAKE_SEC)}" for x in plan.shakes]
    return f"1+{_max(terms)}" if terms else None


def offset_expressions(plan: Plan, s: Settings) -> tuple[str, str]:
    """(dx, dy) in px of the crop window: the whip's slide and the shake. "0" when still."""
    dx, dy = [], []
    if s.cut == "whip":
        dx += [f"{_between(c - WHIP_SEC, c + WHIP_SEC)}*{-WHIP_PX}*(t-{c:.3f})/{WHIP_SEC}" for c in plan.cuts]
    for x in plan.shakes:
        fade = f"{_between(x, x + SHAKE_SEC)}*(1-(t-{x:.3f})/{SHAKE_SEC})"
        dx.append(f"{fade}*{SHAKE_PX}*sin({2 * SHAKE_HZ}*PI*(t-{x:.3f}))")
        dy.append(f"{fade}*{SHAKE_PX * 2 // 3}*cos({2 * SHAKE_HZ}*PI*(t-{x:.3f}))")
    return "+".join(dx) or "0", "+".join(dy) or "0"


def picture_filters(plan: Plan, s: Settings, width: int, height: int) -> list[str]:
    """Filters for the video area (`width` x `height`, before the bands are added); empty when nothing moves.
    Freezes are not here: they change the frame order, see `freeze_graph`."""
    out = []
    zoom = zoom_expression(plan, s)
    if zoom:
        dx, dy = offset_expressions(plan, s)
        out += [
            f"scale=w='2*trunc({width}*({zoom})/2)':h='2*trunc({height}*({zoom})/2)':eval=frame",
            f"crop={width}:{height}:x='(iw-{width})/2+{dx}':y='(ih-{height})/2+{dy}'",
        ]
    if s.cut == "whip" and plan.cuts:
        on = "+".join(_between(c - WHIP_SEC, c + WHIP_SEC) for c in plan.cuts)
        out.append(f"avgblur=sizeX={WHIP_BLUR}:sizeY=1:enable='{on}'")
    if s.cut == "flash" and plan.cuts:
        start = 0.0
        for length, alpha in FLASH:
            on = "+".join(_between(c + start, c + start + length) for c in plan.cuts)
            out.append(f"drawbox=x=0:y=0:w=iw:h=ih:color=white@{alpha}:t=fill:enable='{on}'")
            start += length
    return out


def freeze_graph(freezes: Sequence[float], fps: Fraction, src: str, dst: str) -> list[str]:
    """One graph part from [src] to [dst] that holds one frame for FREEZE_SEC at each time; the frames after it are
    dropped, so the length, the timing and the sound stay as they are. Single stream (loop, select, setpts): the
    split + freezeframes graph stalled on long clips. Empty without freezes; `null` when the fps is too low to hold."""
    if not freezes:
        return []
    filters = []
    for t in freezes:
        first, count = round(t * fps), max(1, round(FREEZE_SEC * fps))
        if count < 2:
            continue
        filters += [
            f"loop=loop={count - 1}:size=1:start={first + 1}",  # ffmpeg counts `start` from 1: holds frame `first`
            f"select='not(between(n,{first + count},{first + 2 * count - 2}))'",
            "setpts=N",  # fps upstream sets the time base to one frame
        ]
    return [f"[{src}]" + (",".join(filters) or "null") + f"[{dst}]"]
