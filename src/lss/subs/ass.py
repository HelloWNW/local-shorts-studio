"""ASS output: versioned style files (`styles/*.ass`), the 1080x1920 layout, and placement around burned-in text."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from lss.classes.model import SubtitleLook
from lss.subs import animate
from lss.subs.lines import clean_text

WIDTH, HEIGHT = 1080, 1920
STYLES = ("standard", "emphasis")
POSITIONS = ("auto", "top", "bottom")
TEXT_WIDTH = 980  # widest text line in px
UI_BOTTOM = 1540  # the Shorts title and buttons cover the picture below this
UI_TOP = 130
# Speaker subtitles end here (owner 2026-12-16: they sat too low): the text's bottom is at about 77 % of the frame.
SPEECH_BOTTOM = 1488
# Our text stays out of the middle of the picture, where the subject is (owner 2026-12-16). As fractions of the video
# area: a little under half of it, placed so that two lines fit above the Shorts buttons as well as at the top.
CENTRE = (0.22, 0.68)
OUR_STYLES = ("Dialogue", "Narration", "InnerVoice", "Emphasis", "Reaction")
CREDIT_Y = 1600
CREDIT = {"ja": "引用元: ", "en": "Source: "}


@dataclass(frozen=True)
class Font:
    family: str
    scale: float  # of the sizes in the style files
    line: float  # line height / em: ASS font sizes are line heights
    half: float  # average width of a non-CJK character in em (bold)


FONTS = {
    "ja": Font("Noto Sans CJK JP", 1.0, 1.448, 0.60),
    "en": Font("Noto Sans", 0.84, 1.362, 0.60),
}
# The fonts a class can choose: the family it names, and the one of the same kind for each language.
FAMILIES = {
    "Noto Sans CJK JP": FONTS,
    "Noto Serif CJK JP": {
        "ja": Font("Noto Serif CJK JP", 1.0, 1.437, 0.60),
        "en": Font("Noto Serif", 0.84, 1.362, 0.62),
    },
}
# What the colours of a class change. The rest of a style file (boxes, borders, pops) stays.
PRIMARY_STYLES = ("Dialogue", "Narration", "Title2")
ACCENT_STYLES = ("Title1", "Reaction")
FIXED_OUTLINE = ("Emphasis", "Credit")
FIXED_SIZE = ("Title1", "Title2", "Credit")  # the title band and the credit corner do not grow with the text


@dataclass(frozen=True)
class Kind:
    """One type of on-screen text: its style and where its centre goes when nothing is in the way."""

    style: str
    y: int


KINDS = {  # in placement order: an earlier kind keeps its place, a later one moves
    "dialogue": Kind("Dialogue", 1430),
    "narration": Kind("Narration", 400),
    "inner_voice": Kind("InnerVoice", 480),
    "emphasis": Kind("Emphasis", 480),
    "reaction": Kind("Reaction", 480),
}
COMMENTARY = ("Narration", "InnerVoice", "Emphasis", "Reaction", "Title1", "Title2")  # our own words
COMMENTARY_PAD = 9  # px of the solid box around commentary
# (ink, key words, backing). Commentary is dark ink on a solid light box: a family of its own, apart from the white
# of translated burned-in text and from every speaker fill. The first set that keeps clear of the colours in use wins.
COMMENTARY_SETS = (
    ("#30105C", "#861244", "#FFDC4A"),  # plum on gold
    ("#02384D", "#431A14", "#ACEFF7"),  # deep teal on ice blue
    ("#0B3D2E", "#5A1030", "#B5F0C0"),  # forest on mint
    ("#1B1B4B", "#701818", "#FFC9A8"),  # indigo on apricot
)
COMMENTARY_CONTRAST = 7.0
EMPHASIS_TILT = 0.105  # sin 6 degrees: how much a tilted line of the Emphasis style adds to its height, per px wide
POP = r"\fscx40\fscy40\t(0,120,\fscx112\fscy112)\t(120,200,\fscx100\fscy100)"
SPEAKER_COLOURS = ("&HB478FF&", "&HFFC850&", "&H78E678&", "&H50B4FF&")  # BGR: pink, blue, green, orange
KEYWORD_COLOURS = ("&H4040FF&", "&H00F0FF&", "&HFFFF00&")  # red, yellow, cyan
# Fills of the second and later speakers (the first keeps the subtitle's own colour): sky, peach, mint, lavender,
# rose, and two reserves for class colours. All read on black; none is the red, yellow or cyan of key words.
SPEAKER_FILLS = ("#69CEFF", "#FFAF86", "#70E4A0", "#C6A0FF", "#FF86BC", "#A7DB56", "#57E0D3")
NEAR_COLOUR = 25  # RGB distance: closer than this looks the same
MIN_CONTRAST = 4.5


@dataclass(frozen=True)
class Layout:
    """Black bands (px) above and below the video. The 9:16 clip keeps its width and is cropped evenly in height."""

    top: int = 0
    bottom: int = 0

    @property
    def video_height(self) -> int:
        return HEIGHT - self.top - self.bottom

    def y(self, fraction: float) -> float:
        """Canvas y of a point at `fraction` of the clip height."""
        return fraction * HEIGHT - (HEIGHT - self.video_height) / 2 + self.top


Zone = tuple[float, float]  # canvas y range
TimedZone = tuple[float, float, Zone]  # (start, end, y range): the range is taken during this time


def styles_dir() -> Path:
    return Path(os.environ.get("LSS_STYLES_DIR") or Path(__file__).with_name("styles"))


def ass_time(sec: float) -> str:
    cs = max(0, round(sec * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_escape(text: str) -> str:
    """Plain text -> ASS text. Text can come from a video or an LLM, so override tags must not get through."""
    text = text.replace("\\", "＼").replace("{", "｛").replace("}", "｝")
    return text.replace("\r", "").replace("\n", "\\N")


def text_width(line: str, size: float, font: Font) -> float:
    """Estimated width in px."""
    return sum(1.0 if ord(c) >= 0x2E80 else font.half for c in line) * size / font.line


def _overlap(a: Zone, b: Zone) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


@dataclass(frozen=True)
class Box:
    """One text that needs a place: when it is shown and how high it is."""

    start: float
    end: float
    height: float

    def overlap(self, y: float, zones: Iterable[TimedZone]) -> float:
        """Covered px x seconds when the text is centred at `y`."""
        own = (y - self.height / 2, y + self.height / 2)
        return sum(max(0.0, min(b, self.end) - max(a, self.start)) * _overlap(own, z) for a, b, z in zones)


def centre_zone(layout: Layout) -> Zone:
    """Canvas y range of the middle of the picture, which our text never covers."""
    return (layout.top + CENTRE[0] * layout.video_height, layout.top + CENTRE[1] * layout.video_height)


def edge_zones(layout: Layout) -> list[Zone]:
    """Where our text may be: above and below the middle of the picture, inside what the Shorts UI leaves visible."""
    top, bottom = centre_zone(layout)
    return [(max(UI_TOP, layout.top + 15), top), (bottom, min(UI_BOTTOM, HEIGHT - layout.bottom))]


def choose_y(
    want: float,
    boxes: Sequence[Box],
    burned: Sequence[TimedZone],
    taken: Sequence[TimedZone],
    layout: Layout,
    subjects: Sequence[TimedZone] = (),
    *,
    edge: Zone | None = None,
) -> int:
    """One centre y for all `boxes` in an edge zone (never the middle of the picture), closest to `want`, that covers
    neither our own texts, nor the main subject, nor burned-in text while they are shown. When there is no free place,
    covering burned-in text is the lesser evil, then covering the subject."""
    half = max(b.height for b in boxes) / 2
    edges = [edge] if edge else edge_zones(layout)
    spans = [(a + half, b - half) for a, b in edges if b - a >= 2 * half]
    if not spans:  # taller than both (the caller shrinks it to fit): against the outer side of the larger one
        a, b = max(edges, key=lambda z: z[1] - z[0])
        spans = [(a + half, a + half) if a < HEIGHT / 2 else (b - half, b - half)]

    def cost(y: float) -> tuple[float, float, float]:
        mine = sum(b.overlap(y, taken) for b in boxes)
        if not subjects:
            return mine, sum(b.overlap(y, burned) for b in boxes), abs(y - want)
        return mine, sum(b.overlap(y, subjects) for b in boxes), sum(b.overlap(y, burned) for b in boxes), abs(y - want)

    steps: list[float] = []
    for low, high in spans:
        steps += [low + k * 10 for k in range(int((high - low) // 10) + 1)] + [high, min(max(want, low), high)]
    return round(min(steps, key=cost))


def color_words(text: str, words: Sequence[str], colour: str) -> str:
    """Escaped `text` with every occurrence of `words` in `colour` (Latin words match whole words, any case)."""
    found = [rf"\b{re.escape(w)}\b" if w.isascii() else re.escape(w) for w in sorted(words, key=len, reverse=True) if w]
    if not found:
        return ass_escape(text)
    parts = re.split(f"({'|'.join(found)})", text, flags=re.I)  # odd items are the matches
    return "".join(f"{{\\c{colour}}}{ass_escape(p)}{{\\c}}" if i % 2 else ass_escape(p) for i, p in enumerate(parts))


def prominent(text: str) -> str | None:
    """The most prominent word of a text: longest kanji/katakana run, or longest Latin word."""
    runs = list(re.finditer(r"[一-鿿々]{2,}|[゠-ヿ]{2,}|[^\W\d_ぁ-鿿]{5,}", text))
    return max(runs, key=lambda m: len(m.group())).group() if runs else None


def highlight(text: str, n: int, colours: Sequence[str] = KEYWORD_COLOURS) -> str:
    """Without keywords from the script: colour the most prominent word of a narration chunk."""
    word = prominent(text)
    if not word:
        return ass_escape(text)
    return color_words(text, [word], colours[n % len(colours)])


def _bgr(colour: str) -> str:
    """#RRGGBB -> BBGGRR."""
    return (colour[5:7] + colour[3:5] + colour[1:3]).upper()


def _recoloured(row: dict[str, str], look: SubtitleLook) -> dict[str, str]:
    """A style row with the colours of a class; each colour keeps the transparency of the style file."""

    def dye(colour: str, *fields: str) -> dict[str, str]:
        return {f: row[f][:4] + _bgr(colour) for f in fields}

    name, out = row["Name"], dict(row)
    if look.primary and name in PRIMARY_STYLES:
        out |= dye(look.primary, "PrimaryColour", "SecondaryColour")
    if look.accent and name in ACCENT_STYLES:
        out |= dye(look.accent, "PrimaryColour", "SecondaryColour")
    if look.outline and name not in FIXED_OUTLINE:
        boxed = row["BorderStyle"] == "3"  # the box is drawn in the outline colour
        out |= dye(look.outline, "OutlineColour", *(("BackColour",) if boxed else ()))
    return out


def commentary_colours(taken: Iterable[str] = ()) -> dict[str, str]:
    """{ink, key, back, reason}: the colours of our commentary and titles. The first set of COMMENTARY_SETS whose
    backing is further than NEAR_COLOUR from white, the default yellow, every speaker swatch and every colour in
    `taken` (the fills in use), and whose ink and key words read on it (contrast >= 7). If every set collides, the
    one that keeps the most distance."""
    avoid = ["#FFFFFF", "#FFF000", *SPEAKER_FILLS, *(c for c in taken if c)]

    def gap(back: str) -> float:
        return min(math.dist(_rgb(back), _rgb(a.upper())) for a in avoid)

    def reads(ink: str, key: str, back: str) -> bool:
        lum = _luminance(_rgb(back))
        return all(_contrast(_luminance(_rgb(c)), lum) >= COMMENTARY_CONTRAST for c in (ink, key))

    for n, (ink, key, back) in enumerate(COMMENTARY_SETS):
        if reads(ink, key, back) and gap(back) > NEAR_COLOUR:
            return {"ink": ink, "key": key, "back": back, "reason": "default" if n == 0 else f"set {n}: colours in use"}
    ink, key, back = max(COMMENTARY_SETS, key=lambda c: gap(c[2]))
    return {"ink": ink, "key": key, "back": back, "reason": "every set is near a colour in use: the furthest one"}


def _load_styles(
    style: str, font: Font, look: SubtitleLook, commentary: Mapping[str, str] | None = None
) -> tuple[str, dict[str, float], dict[str, str]]:
    """Style file with the language's font and the class's look applied, the font size and the text colour
    (as an override value) of each style. `commentary` (lss.subs.ass.commentary_colours) paints our own words."""
    commentary = commentary or commentary_colours()
    sizes: dict[str, float] = {}
    colours: dict[str, str] = {}
    fields: list[str] = []
    out = []
    for line in (styles_dir() / f"{style}.ass").read_text(encoding="utf-8").splitlines():
        key, _, rest = line.partition(":")
        if key == "Format":
            fields = [f.strip() for f in rest.split(",")]
        elif key == "Style":
            row = dict(zip(fields, rest.strip().split(","), strict=True))
            scale = 1.0 if row["Name"] in FIXED_SIZE else look.size_scale or 1.0
            size = round(float(row["Fontsize"]) * font.scale * scale)
            row = _recoloured(row, look)
            if row["Name"] in COMMENTARY:  # ink on a solid box of its own colour, whatever the class says
                ink, back = (f"&H00{_bgr(commentary[k])}" for k in ("ink", "back"))
                row |= {"PrimaryColour": ink, "SecondaryColour": ink, "OutlineColour": back, "BackColour": back}
                row |= {"BorderStyle": "3", "Outline": str(COMMENTARY_PAD), "Shadow": "0"}
            row |= {"Fontname": font.family, "Fontsize": str(size)}
            sizes[row["Name"]] = size
            colours[row["Name"]] = f"&H{row['PrimaryColour'][-6:]}&"
            line = "Style: " + ",".join(row[f] for f in fields)
        out.append(line)
        if key == "Style" and row["Name"] == "Dialogue":
            # Translations of burned-in text: white with a black stroke, whatever the class says. The size and the
            # stroke are set per event (lss.subs.overlay).
            white, black = "&H00FFFFFF", "&H00000000"
            replacement = row | {
                "Name": "Replacement",
                "PrimaryColour": white,
                "SecondaryColour": white,
                "OutlineColour": black,
                "BackColour": black,
                "Bold": "-1",
                "BorderStyle": "1",
                "Outline": "4",
                "Shadow": "0",
            }
            out.append("Style: " + ",".join(replacement[f] for f in fields))
    return "\n".join(out).rstrip(), sizes, colours


def _rgb(colour: str) -> tuple[int, int, int]:
    """#RRGGBB -> (r, g, b)."""
    return int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)


def _luminance(rgb: Sequence[float]) -> float:
    linear = [c / 255 / 12.92 if c / 255 <= 0.04045 else ((c / 255 + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: float, b: float) -> float:
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def _more_fills() -> list[str]:
    """A fixed grid of further fills: light enough to read on black, and none near a key word colour."""
    keywords = [_rgb(f"#{k[6:8]}{k[4:6]}{k[2:4]}") for k in KEYWORD_COLOURS]
    levels = range(96, 225, 32)
    return [
        f"#{r:02X}{g:02X}{b:02X}"
        for r in levels
        for g in levels
        for b in levels
        if _contrast(_luminance((r, g, b)), 0.0) >= MIN_CONTRAST
        and all(math.dist((r, g, b), k) > NEAR_COLOUR for k in keywords)
    ]


def _neutral(colour: str) -> bool:
    """White, grey or black: the spread of the channels is within what looks the same."""
    rgb = _rgb(colour)
    return max(rgb) - min(rgb) <= NEAR_COLOUR


def dialogue_colours(
    n: int, style: str = "standard", lang: str = "ja", look: SubtitleLook | None = None, *, detected: bool = False
) -> list[str]:
    """The fills (#RRGGBB) of `n` speakers: the first keeps the Dialogue colour of the style and class, the others
    take the next swatch that is not near one already taken or the class accent. With `detected` voices a first
    colour that is white, grey or black is not used: the people are told apart by colour, and black and white belong
    to burned-in text."""
    look = look or SubtitleLook()
    _, _, plain = _load_styles(style, FAMILIES[look.font or "Noto Sans CJK JP"][lang], look)
    bgr = plain["Dialogue"][2:-1]
    first = f"#{bgr[4:6]}{bgr[2:4]}{bgr[0:2]}".upper()
    chosen = [] if detected and _neutral(first) and n > 0 else [first]
    accent = [look.accent] if look.accent else []
    for colour in SPEAKER_FILLS:
        if len(chosen) >= n:
            break
        if all(math.dist(_rgb(colour), _rgb(x)) > NEAR_COLOUR for x in [*chosen, *accent]):
            chosen.append(colour)
    for colour in _more_fills():  # more voices than swatches
        if len(chosen) >= n:
            break
        if all(math.dist(_rgb(colour), _rgb(x)) > NEAR_COLOUR for x in [*chosen, *accent]):
            chosen.append(colour)
    while len(chosen) < n:  # even those ran out: colours come round again
        chosen.append(chosen[len(chosen) % len(set(chosen))])
    return chosen[:n]


class _Speech:
    """Override tags that draw speech in a speaker's fill, keeping it readable on the box or outline of the style."""

    def __init__(self, header: str, default: str):
        names = [f.strip() for f in re.search(r"^Format: (Name,.*)$", header, re.M)[1].split(",")]
        row = re.search(r"^Style: (Dialogue,.*)$", header, re.M)[1].split(",")
        self.row, self.default = dict(zip(names, row, strict=True)), default
        self.boxed = self.row["BorderStyle"] == "3"

    def _backing_luminance(self) -> list[float]:
        value = self.row["OutlineColour"][2:].rjust(8, "0")
        alpha, colour = int(value[:2], 16) / 255, _rgb(f"#{value[6:8]}{value[4:6]}{value[2:4]}")
        under = (0, 255) if self.boxed else (None,)  # a box lets the picture through: over black and over white
        return [_luminance([c if u is None else (1 - alpha) * c + alpha * u for c in colour]) for u in under]

    def contrast(self, fill: str) -> float:
        own, back = _luminance(_rgb(fill)), self._backing_luminance()
        if min(back) < own < max(back):
            return 1.0
        return min(_contrast(own, x) for x in back)

    def backing(self, fill: str) -> str | None:
        """The black or white to back `fill` with when the style's own backing makes it unreadable, else None."""
        if self.contrast(fill) >= MIN_CONTRAST:
            return None
        own = _luminance(_rgb(fill))
        return "#000000" if _contrast(own, 0.0) >= _contrast(own, 1.0) else "#FFFFFF"

    def _edge(self, colour: str, alpha: str, back: tuple[str, str]) -> str:
        tags = f"\\3c&H{colour}&\\3a&H{alpha}&"
        return tags + (f"\\4c&H{back[0]}&\\4a&H{back[1]}&" if self.boxed else "")

    def tags(self, fill: str) -> str:
        """For a whole event. The style's own colour keeps its look, but it too needs a backing it can be read on."""
        out = "" if fill.upper() == self.default else f"\\1c&H{_bgr(fill)}&"
        if backing := self.backing(fill):
            out += self._edge(_bgr(backing), "00", (_bgr(backing), "00"))
        return out

    def run_tags(self, fills: Sequence[str]) -> list[str]:
        """For the parts of one event said by different people: every part names all its colours."""
        fixed = any(self.backing(f) for f in fills)
        out = []
        for fill in fills:
            tags = f"\\1c&H{_bgr(fill)}&\\2c&H{_bgr(fill)}&"
            if fixed:
                if backing := self.backing(fill):
                    tags += self._edge(_bgr(backing), "00", (_bgr(backing), "00"))
                else:
                    edge, shade = self.row["OutlineColour"], self.row["BackColour"]
                    tags += self._edge(edge[-6:], edge[2:4], (shade[-6:], shade[2:4]))
            out.append(tags)
        return out


def _run_starts(text: str, runs: Sequence[Mapping]) -> list[int]:
    """Where each run begins in the wrapped `text` (runs are counted in characters that are not spaces)."""
    at = [i for i, c in enumerate(text) if not c.isspace()]
    out, done = [], 0
    for r in runs:
        out.append(0 if not done else at[done] if done < len(at) else len(text))
        done += sum(not c.isspace() for c in r["text"])
    return out


def _replacements(draws: Iterable) -> list[tuple]:
    """One event per draw (lss.subs.overlay): centred on the centre of the detected box, white with a black stroke.
    Nothing is clipped or covered: the original is only softened by the video filter, and only in `blur` mode."""
    events = []
    for d in draws:
        fill = getattr(d, "fill", None)  # speech on its printed subtitle: the colour of the person who says it
        ink, edge = ("FFFFFF", "000000") if not fill else (_bgr_of(fill), _edge_for(fill))
        tags = rf"\an5\pos({d.anchor[0]},{d.anchor[1]})\fs{d.px}\bord{d.stroke}\shad0\1c&H{ink}&\3c&H{edge}&\alpha&H00&"
        events.append(
            (d.cs[0] / 100, d.cs[1] / 100, "Replacement", f"{{{tags}}}" + ass_escape("\n".join(d.rows)), 1, d.id)
        )
    return events


def _bgr_of(colour: str) -> str:
    return _bgr(colour)


def _edge_for(fill: str) -> str:
    """Black or white stroke, whichever reads better on the fill (BGR hex)."""
    lum = _luminance(_rgb(fill))
    on_black, on_white = _contrast(lum, 0.0), _contrast(lum, 1.0)
    return "000000" if on_black >= on_white else "FFFFFF"


def build_ass(
    cues: Iterable[Mapping],
    lang: str,
    duration: float,
    *,
    style: str = "standard",
    position: str = "auto",
    layout: Layout | None = None,
    zones: Sequence[TimedZone] = (),
    captions: Iterable[Mapping] = (),
    title: Sequence[str] = (),
    credit: str = "",
    characters: Sequence[str] = (),
    keywords: Sequence[str] = (),
    look: SubtitleLook | None = None,
    text_fx: str = "none",
    keyword_fx: str = "colour",
    title_fx: str = "static",
    subjects: Sequence[TimedZone] = (),
    people: Mapping[str, str] | None = None,
    overlays: Sequence | None = None,
) -> str:
    """`cues` = translated speech, `captions` = commentary ({start, end, text, kind, speaker}), both already split into
    lines. `title` = up to two lines for the top band, `credit` = uploader name; both stay for the whole `duration`.
    Speech has no speaker label: its `person` (or `runs` [{person, text}] of a cue two people share) picks its fill
    from `people` {id: #RRGGBB}. A `speaker` on a caption becomes a coloured label above it; `characters` fixes the
    colour of each.
    `keywords` are coloured in the title and in the narration captions. `zones` = burned-in text to keep clear of.
    Each kind of text gets one place for the whole clip; only a text that would cover something there moves.
    `look` = fonts, colours and size of the job's class; without it, everything is as in the style file.
    Effects (lss.subs.animate): `text_fx` none|pop|bounce|karaoke|slide = how captions come in (emphasis always
    pops), `keyword_fx` colour|colour_scale, `title_fx` static|slide|pop. A reaction caption that would make a third
    layer of text next to a narration caption and a dialogue line is left out.
    `subjects` = where the main subject is (captions keep off it).
    Cues with `boxes` are translations of burned-in text: `overlays` = their draws (lss.subs.overlay.plan, with the
    frame grid and the blur of the final render); without it they are planned here from the cues' times."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}")
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {', '.join(POSITIONS)}, not {position!r}")
    if lang not in FONTS:
        raise ValueError(f"no subtitle font for {lang!r} (have: {', '.join(sorted(FONTS))})")
    look = look or SubtitleLook()
    font, layout = FAMILIES[look.font or "Noto Sans CJK JP"][lang], layout or Layout()
    palette = commentary_colours([*(people or {}).values(), look.primary or "", look.accent or ""])
    header, sizes, plain_colours = _load_styles(style, font, look, palette)
    speakers = _Speech(header, dialogue_colours(1, style, lang, look)[0]) if people else None
    animated = (text_fx, keyword_fx) != ("none", "colour")
    scale_kw = keyword_fx == "colour_scale"
    accents = (f"&H{_bgr(look.accent)}&",) if look.accent else KEYWORD_COLOURS  # speech
    key = (f"&H{_bgr(palette['key'])}&",)  # key words of commentary and titles

    def accent_for(kind: str) -> Sequence[str]:
        return accents if kind == "dialogue" else key

    def fit(lines: Sequence[str], name: str, grow: Sequence[str] = ()) -> tuple[float, str]:
        """Font size that keeps every line inside TEXT_WIDTH, and the override tag when it is not the style's own.
        `grow`: words shown bigger (keywords under colour_scale)."""

        def width(x: str, size: float) -> float:
            extra = sum(text_width(x[a:b], size, font) for a, b in animate.keyword_spans(x, grow))
            return text_width(x, size, font) + extra * (animate.KEYWORD_SCALE * 1.05 - 1)

        size = sizes[name]
        size = min(size, size * TEXT_WIDTH / max(1.0, *(width(x, size) for x in lines)))
        return size, "" if size == sizes[name] else f"\\fs{size:.0f}"

    events: list[tuple[float, float, str, str]] = []
    for n, line in enumerate(title[:2]):
        y = layout.top * (n + 0.5) / len(title[:2]) + (8 if n == 0 else -8) * (len(title) > 1)
        name = f"Title{n + 1}"
        body = color_words(line, keywords, key[0])
        place = animate.title_entry(title_fx, WIDTH // 2, y, n)
        events.append((0.0, duration, name, f"{{{place}{fit([line], name)[1]}}}{body}"))
    if credit:
        text = ass_escape(CREDIT[lang] + credit[:40])
        events.append((0.0, duration, "Credit", f"{{\\an1\\pos(40,{CREDIT_Y})}}{text}"))

    texts = []
    boxed = [c for c in cues if c.get("boxes")]
    if overlays is None and boxed:
        from lss.subs import overlay

        overlays = overlay.plan(boxed, lang=lang, layout=layout, font=font, size_scale=look.size_scale).draws
    events.extend(_replacements(overlays or []))
    for c in cues:
        if not c.get("boxes"):
            texts.append({**c, "kind": "dialogue"})
    texts += [{**c, "kind": c.get("kind") if c.get("kind") in KINDS else "reaction"} for c in captions]
    texts = [c for c in texts if not _third_layer(c, texts)]
    order = list(KINDS)
    colours = {clean_text(str(x))[:20]: SPEAKER_COLOURS[i % len(SPEAKER_COLOURS)] for i, x in enumerate(characters)}
    # At least one subtitle line stays clear below a speaker subtitle, down to the bottom of the video area.
    speech_floor = HEIGHT - layout.bottom - sizes["Dialogue"]
    for c in texts:
        unlabelled = c["kind"] == "dialogue" or c.get("continued")
        c["label"] = "" if unlabelled else clean_text(str(c.get("speaker") or ""))[:20]
        style_name = KINDS[c["kind"]].style
        rows = c["text"].split("\n")
        height = (len(rows) + bool(c["label"])) * sizes[style_name] + 24
        if style_name == "Emphasis":
            height += EMPHASIS_TILT * min(TEXT_WIDTH, max(text_width(x, sizes[style_name], font) for x in rows))
        # The old position hint must never swap speakers and commentary. If the preferred area is
        # occupied, use the rest of the same edge before accepting an overlap with source text.
        top, bottom = edge_zones(layout)
        speech = (bottom[0], min(bottom[1], SPEECH_BOTTOM, speech_floor))
        edge = {"dialogue": speech, "narration": top}.get(c["kind"])  # None: our other captions take either
        if c.get("source_y") is not None:  # old translations without a tracked rectangle
            edge = top if layout.y(float(c["source_y"])) < sum(centre_zone(layout)) / 2 else speech
        c["edge"] = edge
        tallest = edge[1] - edge[0] if edge else max(b - a for a, b in (top, bottom))
        c["shrink"] = min(1.0, (tallest - 1) / height)  # a text too tall for an edge zone gets smaller
        c["box"] = Box(c["start"], c["end"], height * c["shrink"])
    placed: list[TimedZone] = []
    home: dict[str, int] = {}
    narrated = 0
    # Under the credit and in the margin the app covers: only for speech or commentary with no clean place in its edge
    taken_credit = [(0.0, duration, (CREDIT_Y - 42, CREDIT_Y + 4))] if credit else []

    def place(want: float, boxes: list[Box], edge: Zone | None) -> int:
        y = choose_y(want, boxes, zones, placed, layout, subjects, edge=edge)
        if edge is None or not any(b.overlap(y, zones) for b in boxes):
            return y
        if edge[0] < HEIGHT / 2:
            lows = [(max(layout.top + 10, 12), edge[1])]
        else:
            # Speech keeps one line clear under it; only if even then it would sit on other text, the margin.
            floors = [speech_floor] if edge[1] <= SPEECH_BOTTOM else []
            lows = [(edge[0], low) for low in [*floors, HEIGHT - 12]]
        for outer in lows:
            y = choose_y(want, boxes, zones, [*placed, *taken_credit], layout, subjects, edge=outer)
            if not any(b.overlap(y, zones) for b in boxes):
                break
        return y

    for c in sorted(texts, key=lambda c: (order.index(c["kind"]), c["start"])):
        kind, box = KINDS[c["kind"]], c["box"]
        if c["kind"] not in home:
            want = kind.y
            same = [x["box"] for x in texts if x["kind"] == c["kind"]]
            if c["kind"] == "dialogue":  # one bottom line for the whole clip: more lines grow upwards
                tall = max(b.height for b in same) / 2
                home["dialogue"] = place(c["edge"][1] - tall, same, c["edge"]) + tall
            else:
                home[c["kind"]] = place(want, same, c["edge"])
        lines = c["text"].split("\n")
        grow = keywords if scale_kw and c["kind"] == "narration" else ()
        size, size_tag = fit(lines, kind.style, grow)
        if size > sizes[kind.style] * c["shrink"]:
            size = sizes[kind.style] * c["shrink"]
            size_tag = f"\\fs{size:.0f}"
        label = c["label"]
        want = home[c["kind"]] - box.height / 2 if c["kind"] == "dialogue" else home[c["kind"]]
        y = place(want, [box], c["edge"])
        placed.append((c["start"], c["end"], (y - box.height / 2, y + box.height / 2)))
        if not animated:
            tags = f"\\an5\\pos({WIDTH // 2},{y}){size_tag}{POP if c['kind'] == 'emphasis' else ''}"
        elif c["kind"] == "emphasis":
            tags = f"\\an5\\pos({WIDTH // 2},{y}){size_tag}{POP}"
        else:
            effect = "pop" if text_fx == "karaoke" and c["kind"] not in ("narration", "dialogue") else text_fx
            karaoke = text_fx == "karaoke" and c["kind"] in ("narration", "dialogue")
            tags = f"\\an5{animate.entry('none' if karaoke else effect, WIDTH // 2, y)}{size_tag}"
        fill, tints = None, None
        if speakers and c["kind"] == "dialogue" and c.get("source") != "overlay" and c.get("source_y") is None:
            if runs := c.get("runs"):
                fills = [people.get(r.get("person"), speakers.default) for r in runs]
                tints = dict(zip(_run_starts(c["text"], runs), speakers.run_tags(fills), strict=True))
                fill = fills[0]
            elif fill := people.get(c.get("person")):
                tags += speakers.tags(fill)
        if animated and c["kind"] in ("narration", "dialogue", "reaction", "inner_voice"):
            plain = plain_colours.get(kind.style, "&HFFFFFF&")
            words: Sequence[str] = []
            colour = accent_for(c["kind"])[0]
            if c["kind"] == "narration":
                colour = key[0]
                words = keywords or [w for w in [prominent(c["text"])] if w]
                narrated += 1
            karaoke = text_fx == "karaoke" and c["kind"] in ("narration", "dialogue")
            highlight_colour = accent_for(c["kind"])[0]
            if fill:  # speech keeps its speaker's colour: the words to come are only a little fainter
                highlight_colour = plain = f"&H{_bgr(fill)}&"
            if karaoke:
                tags += animate.karaoke_head(highlight_colour, plain)
                # Not where two people share the line: the fainter words to come could be unreadable for one of them.
                if fill and not tints and speakers.contrast(fill) >= 7:
                    tags += r"\2a&H50&"
            body = animate.styled(
                c["text"],
                words,
                colour,
                escape=ass_escape,
                effect="none" if karaoke else ("pop" if text_fx == "karaoke" else text_fx),
                scale_keywords=scale_kw and c["kind"] == "narration",
                karaoke=(c["end"] - c["start"], highlight_colour, plain) if karaoke else None,
                tints=tints,
            )
        elif c["kind"] == "narration":
            body = color_words(c["text"], keywords, key[0]) if keywords else highlight(c["text"], narrated, key)
            narrated += 1
        elif tints:
            body = animate.styled(c["text"], [], "", escape=ass_escape, tints=tints)
        else:
            body = ass_escape(c["text"])
        if label:
            colour = colours.setdefault(label, SPEAKER_COLOURS[len(colours) % len(SPEAKER_COLOURS)])
            body = f"{{\\c{colour}}}{ass_escape(label)}:{{\\c}}\\N{body}"
        events.append((c["start"], c["end"], kind.style, f"{{{tags}}}{body}"))

    rows = []
    for a, b, name, text, *more in sorted(events, key=lambda e: e[0]):
        layer, ident = more or (0, "")
        rows.append(f"Dialogue: {layer},{ass_time(a)},{ass_time(b)},{name},{ident},0,0,0,,{text}")
    fmt = "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"
    return "\n".join([header, "", "[Events]", fmt, *rows]) + "\n"


def centred_texts(ass: str, layout: Layout) -> list[str]:
    """The layout check: our texts (not the title or the credit) that reach into the middle of the picture, as
    "<style> at <start>". Positions are read from the events' \\pos / \\move; heights from size and line count."""
    top, bottom = centre_zone(layout)
    sizes, out = {}, []
    for row in ass.splitlines():
        if row.startswith("Style: "):
            fields = row[7:].split(",")
            sizes[fields[0]] = float(fields[2])
        if not row.startswith("Dialogue:"):
            continue
        _, start, _, style, *_, text = row.split(",", 9)
        place = re.search(r"\\pos\(-?\d+,(-?\d+)|\\move\(-?\d+,-?\d+,-?\d+,(-?\d+)", text)
        if style not in OUR_STYLES or not place:
            continue
        y = float(place[1] or place[2])
        size = re.search(r"\\fs(\d+)", text.split("}", 1)[0])  # the event's own size
        rows = text.count("\\N") + 1
        half = rows * float(size[1] if size else sizes[style]) / 2
        if y + half > top + 1 and y - half < bottom - 1:
            out.append(f"{style} at {start}")
    return out


def _third_layer(c: Mapping, texts: Sequence[Mapping], min_sec: float = 0.3) -> bool:
    """A reaction caption shown while a narration caption and a dialogue line are both on screen: three layers of
    text at once are too much to read, and the reaction is the one that says the least."""
    if c.get("kind") != "reaction":
        return False

    def over(kind: str) -> bool:
        return any(
            x.get("kind") == kind and min(c["end"], x["end"]) - max(c["start"], x["start"]) >= min_sec for x in texts
        )

    return over("narration") and over("dialogue")
