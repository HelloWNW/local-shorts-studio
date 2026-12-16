"""ASS output: versioned style files (`styles/*.ass`), the 1080x1920 layout, and placement around burned-in text."""

from __future__ import annotations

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
    "narration": Kind("Narration", 1430),
    "inner_voice": Kind("InnerVoice", 480),
    "emphasis": Kind("Emphasis", 480),
    "reaction": Kind("Reaction", 480),
}
EMPHASIS_TILT = 0.105  # sin 6 degrees: how much a tilted line of the Emphasis style adds to its height, per px wide
POSITION_Y = {"top": 400, "bottom": 1430}
POP = r"\fscx40\fscy40\t(0,120,\fscx112\fscy112)\t(120,200,\fscx100\fscy100)"
SPEAKER_COLOURS = ("&HB478FF&", "&HFFC850&", "&H78E678&", "&H50B4FF&")  # BGR: pink, blue, green, orange
KEYWORD_COLOURS = ("&H4040FF&", "&H00F0FF&", "&HFFFF00&")  # red, yellow, cyan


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
) -> int:
    """One centre y for all `boxes` in an edge zone (never the middle of the picture), closest to `want`, that covers
    neither our own texts, nor the main subject, nor burned-in text while they are shown. When there is no free place,
    covering burned-in text is the lesser evil, then covering the subject."""
    half = max(b.height for b in boxes) / 2
    edges = edge_zones(layout)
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


def _load_styles(style: str, font: Font, look: SubtitleLook) -> tuple[str, dict[str, float], dict[str, str]]:
    """Style file with the language's font and the class's look applied, the font size and the text colour
    (as an override value) of each style."""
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
            row |= {"Fontname": font.family, "Fontsize": str(size)}
            sizes[row["Name"]] = size
            colours[row["Name"]] = f"&H{row['PrimaryColour'][-6:]}&"
            line = "Style: " + ",".join(row[f] for f in fields)
        out.append(line)
    return "\n".join(out).rstrip(), sizes, colours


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
) -> str:
    """`cues` = translated speech, `captions` = commentary ({start, end, text, kind, speaker}), both already split into
    lines. `title` = up to two lines for the top band, `credit` = uploader name; both stay for the whole `duration`.
    A `speaker` on a cue or caption becomes a coloured label above it; `characters` fixes the colour of each speaker.
    `keywords` are coloured in the title and in the narration captions. `zones` = burned-in text to keep clear of.
    Each kind of text gets one place for the whole clip; only a text that would cover something there moves.
    `look` = fonts, colours and size of the job's class; without it, everything is as in the style file.
    Effects (lss.subs.animate): `text_fx` none|pop|bounce|karaoke|slide = how captions come in (emphasis always
    pops), `keyword_fx` colour|colour_scale, `title_fx` static|slide|pop. A reaction caption that would make a third
    layer of text next to a narration caption and a dialogue line is left out.
    `subjects` = where the main subject is (captions keep off it)."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}")
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {', '.join(POSITIONS)}, not {position!r}")
    if lang not in FONTS:
        raise ValueError(f"no subtitle font for {lang!r} (have: {', '.join(sorted(FONTS))})")
    look = look or SubtitleLook()
    font, layout = FAMILIES[look.font or "Noto Sans CJK JP"][lang], layout or Layout()
    header, sizes, plain_colours = _load_styles(style, font, look)
    animated = (text_fx, keyword_fx) != ("none", "colour")
    scale_kw = keyword_fx == "colour_scale"
    accents = (f"&H{_bgr(look.accent)}&",) if look.accent else KEYWORD_COLOURS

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
        body = color_words(line, keywords, KEYWORD_COLOURS[0])
        place = animate.title_entry(title_fx, WIDTH // 2, y, n)
        events.append((0.0, duration, name, f"{{{place}{fit([line], name)[1]}}}{body}"))
    if credit:
        text = ass_escape(CREDIT[lang] + credit[:40])
        events.append((0.0, duration, "Credit", f"{{\\an1\\pos(40,{CREDIT_Y})}}{text}"))

    texts = [{**c, "kind": "dialogue"} for c in cues]
    texts += [{**c, "kind": c.get("kind") if c.get("kind") in KINDS else "reaction"} for c in captions]
    texts = [c for c in texts if not _third_layer(c, texts)]
    order = list(KINDS)
    colours = {clean_text(str(x))[:20]: SPEAKER_COLOURS[i % len(SPEAKER_COLOURS)] for i, x in enumerate(characters)}
    for c in texts:
        c["label"] = "" if c.get("continued") else clean_text(str(c.get("speaker") or ""))[:20]
        style_name = KINDS[c["kind"]].style
        rows = c["text"].split("\n")
        height = (len(rows) + bool(c["label"])) * sizes[style_name] + 24
        if style_name == "Emphasis":
            height += EMPHASIS_TILT * min(TEXT_WIDTH, max(text_width(x, sizes[style_name], font) for x in rows))
        tallest = max(b - a for a, b in edge_zones(layout))
        c["shrink"] = min(1.0, (tallest - 1) / height)  # a text too tall for an edge zone gets smaller
        c["box"] = Box(c["start"], c["end"], height * c["shrink"])
    placed: list[TimedZone] = []
    home: dict[str, int] = {}
    narrated = 0
    for c in sorted(texts, key=lambda c: (order.index(c["kind"]), c["start"])):
        kind, box = KINDS[c["kind"]], c["box"]
        if c["kind"] not in home:
            want = POSITION_Y.get(position, kind.y) if c["kind"] == "dialogue" else kind.y
            same = [x["box"] for x in texts if x["kind"] == c["kind"]]
            home[c["kind"]] = choose_y(want, same, zones, placed, layout, subjects)
        lines = c["text"].split("\n")
        grow = keywords if scale_kw and c["kind"] == "narration" else ()
        size, size_tag = fit(lines, kind.style, grow)
        if size > sizes[kind.style] * c["shrink"]:
            size = sizes[kind.style] * c["shrink"]
            size_tag = f"\\fs{size:.0f}"
        label = c["label"]
        want = home[c["kind"]]
        if c.get("source_y") is not None:  # a translation of text in the picture: the edge nearest to it
            top, bottom = edge_zones(layout)
            middle = sum(centre_zone(layout)) / 2
            want = top[1] if layout.y(float(c["source_y"])) < middle else bottom[0]
        y = choose_y(want, [box], zones, placed, layout, subjects)
        placed.append((c["start"], c["end"], (y - box.height / 2, y + box.height / 2)))
        if not animated:
            tags = f"\\an5\\pos({WIDTH // 2},{y}){size_tag}{POP if c['kind'] == 'emphasis' else ''}"
        elif c["kind"] == "emphasis":
            tags = f"\\an5\\pos({WIDTH // 2},{y}){size_tag}{POP}"
        else:
            effect = "pop" if text_fx == "karaoke" and c["kind"] not in ("narration", "dialogue") else text_fx
            karaoke = text_fx == "karaoke" and c["kind"] in ("narration", "dialogue")
            tags = f"\\an5{animate.entry('none' if karaoke else effect, WIDTH // 2, y)}{size_tag}"
        if animated and c["kind"] in ("narration", "dialogue", "reaction", "inner_voice"):
            plain = plain_colours.get(kind.style, "&HFFFFFF&")
            words: Sequence[str] = []
            colour = accents[0]
            if c["kind"] == "narration":
                colour = accents[narrated % len(accents)]
                words = keywords or [w for w in [prominent(c["text"])] if w]
                narrated += 1
            karaoke = text_fx == "karaoke" and c["kind"] in ("narration", "dialogue")
            highlight_colour = accents[0]
            if karaoke:
                tags += animate.karaoke_head(highlight_colour, plain)
            body = animate.styled(
                c["text"],
                words,
                colour,
                escape=ass_escape,
                effect="none" if karaoke else ("pop" if text_fx == "karaoke" else text_fx),
                scale_keywords=scale_kw and c["kind"] == "narration",
                karaoke=(c["end"] - c["start"], highlight_colour, plain) if karaoke else None,
            )
        elif c["kind"] == "narration":
            colour = accents[narrated % len(accents)]
            body = color_words(c["text"], keywords, colour) if keywords else highlight(c["text"], narrated, accents)
            narrated += 1
        else:
            body = ass_escape(c["text"])
        if label:
            colour = colours.setdefault(label, SPEAKER_COLOURS[len(colours) % len(SPEAKER_COLOURS)])
            body = f"{{\\c{colour}}}{ass_escape(label)}:{{\\c}}\\N{body}"
        events.append((c["start"], c["end"], kind.style, f"{{{tags}}}{body}"))

    rows = [
        f"Dialogue: 0,{ass_time(a)},{ass_time(b)},{name},,0,0,0,,{text}"
        for a, b, name, text in sorted(events, key=lambda e: e[0])
    ]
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
        size = re.search(r"\\fs(\d+)", text)
        half = (text.count("\\N") + 1) * float(size[1] if size else sizes[style]) / 2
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
