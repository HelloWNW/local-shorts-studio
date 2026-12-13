"""ASS output: versioned style files (`styles/*.ass`), the 1080x1920 layout, and placement around burned-in text."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from lss.subs.lines import clean_text

WIDTH, HEIGHT = 1080, 1920
STYLES = ("standard", "emphasis")
POSITIONS = ("auto", "top", "bottom")
TEXT_WIDTH = 980  # widest text line in px
UI_BOTTOM = 1540  # the Shorts title and buttons cover the picture below this
UI_TOP = 130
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


@dataclass(frozen=True)
class Kind:
    """One type of on-screen text: its style and where its centre goes when nothing is in the way."""

    style: str
    y: int
    lines: int = 2  # room that is reserved, so one- and two-line texts of a kind stay at the same height


KINDS = {  # in placement order: an earlier kind keeps its place, a later one moves
    "dialogue": Kind("Dialogue", 1330),
    "narration": Kind("Narration", 1330, 1),
    "inner_voice": Kind("InnerVoice", 1100),
    "emphasis": Kind("Emphasis", 560, 1),
    "reaction": Kind("Reaction", 840, 1),
}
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


Zone = tuple[float, float]
REGION_ZONES: dict[str, Zone] = {"top": (0.08, 0.36), "middle": (0.38, 0.62), "bottom": (0.64, 0.88)}
# A burned-in block is given by its approximate centre (seen up to 0.12 too high), so the zone reaches further down.
BLOCK_ABOVE, BLOCK_BELOW = 0.055, 0.12


def burned_in_zones(scene: Mapping | None, layout: Layout) -> list[Zone]:
    """Canvas y ranges with burned-in text: every entry of `blocks` when scene.json has them, else `region`."""
    info = (scene or {}).get("burned_in_text") or {}
    if not info.get("present"):
        return []
    blocks = [float(b["y"]) for b in info.get("blocks") or [] if b.get("y") is not None]
    zones = [(y - BLOCK_ABOVE, y + BLOCK_BELOW) for y in blocks]
    if not zones and info.get("region") in REGION_ZONES:
        zones = [REGION_ZONES[info["region"]]]
    return [(layout.y(a), layout.y(b)) for a, b in zones]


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


def choose_y(want: float, height: float, burned: Sequence[Zone], taken: Sequence[Zone], layout: Layout) -> int:
    """Centre y closest to `want` that covers neither our own texts shown at the same time nor burned-in text. When
    there is no free place, covering burned-in text is the lesser evil."""
    low = max(UI_TOP, layout.top + 15) + height / 2
    high = max(low, min(UI_BOTTOM, HEIGHT - layout.bottom) - height / 2)

    def cost(y: float) -> tuple[float, float, float]:
        box = (y - height / 2, y + height / 2)
        return sum(_overlap(box, z) for z in taken), sum(_overlap(box, z) for z in burned), abs(y - want)

    steps = [low + k * 10 for k in range(int((high - low) // 10) + 1)] + [high, min(max(want, low), high)]
    return round(min(steps, key=cost))


def color_words(text: str, words: Sequence[str], colour: str) -> str:
    """Escaped `text` with every occurrence of `words` in `colour` (Latin words match whole words, any case)."""
    found = [rf"\b{re.escape(w)}\b" if w.isascii() else re.escape(w) for w in sorted(words, key=len, reverse=True) if w]
    if not found:
        return ass_escape(text)
    parts = re.split(f"({'|'.join(found)})", text, flags=re.I)  # odd items are the matches
    return "".join(f"{{\\c{colour}}}{ass_escape(p)}{{\\c}}" if i % 2 else ass_escape(p) for i, p in enumerate(parts))


def highlight(text: str, n: int) -> str:
    """Without keywords from the script: colour the most prominent word of a narration chunk (longest kanji/katakana
    run, or longest Latin word)."""
    runs = list(re.finditer(r"[一-鿿々]{2,}|[゠-ヿ]{2,}|[^\W\d_ぁ-鿿]{5,}", text))
    if not runs:
        return ass_escape(text)
    word = max(runs, key=lambda m: len(m.group())).group()
    return color_words(text, [word], KEYWORD_COLOURS[n % len(KEYWORD_COLOURS)])


def _load_styles(style: str, font: Font) -> tuple[str, dict[str, float]]:
    """Style file with the language's font applied, and the font size of each style."""
    sizes: dict[str, float] = {}
    fields: list[str] = []
    out = []
    for line in (styles_dir() / f"{style}.ass").read_text(encoding="utf-8").splitlines():
        key, _, rest = line.partition(":")
        if key == "Format":
            fields = [f.strip() for f in rest.split(",")]
        elif key == "Style":
            row = dict(zip(fields, rest.strip().split(","), strict=True))
            size = round(float(row["Fontsize"]) * font.scale)
            row |= {"Fontname": font.family, "Fontsize": str(size)}
            sizes[row["Name"]] = size
            line = "Style: " + ",".join(row[f] for f in fields)
        out.append(line)
    return "\n".join(out).rstrip(), sizes


def build_ass(
    cues: Iterable[Mapping],
    lang: str,
    duration: float,
    *,
    style: str = "standard",
    position: str = "auto",
    layout: Layout | None = None,
    zones: Sequence[Zone] = (),
    captions: Iterable[Mapping] = (),
    title: Sequence[str] = (),
    credit: str = "",
    characters: Sequence[str] = (),
    keywords: Sequence[str] = (),
) -> str:
    """`cues` = translated speech, `captions` = commentary ({start, end, text, kind, speaker}), both already split into
    lines. `title` = up to two lines for the top band, `credit` = uploader name; both stay for the whole `duration`.
    A `speaker` on a cue or caption becomes a coloured label above it; `characters` fixes the colour of each speaker.
    `keywords` are coloured in the title and in the narration captions."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}")
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {', '.join(POSITIONS)}, not {position!r}")
    if lang not in FONTS:
        raise ValueError(f"no subtitle font for {lang!r} (have: {', '.join(sorted(FONTS))})")
    font, layout = FONTS[lang], layout or Layout()
    header, sizes = _load_styles(style, font)

    def fit(lines: Sequence[str], name: str) -> tuple[float, str]:
        """Font size that keeps every line inside TEXT_WIDTH, and the override tag when it is not the style's own."""
        size = sizes[name]
        size = min(size, size * TEXT_WIDTH / max(1.0, *(text_width(x, size, font) for x in lines)))
        return size, "" if size == sizes[name] else f"\\fs{size:.0f}"

    events: list[tuple[float, float, str, str]] = []
    for n, line in enumerate(title[:2]):
        y = layout.top * (n + 0.5) / len(title[:2]) + (8 if n == 0 else -8) * (len(title) > 1)
        name = f"Title{n + 1}"
        body = color_words(line, keywords, KEYWORD_COLOURS[0])
        events.append(
            (
                0.0,
                duration,
                name,
                f"{{\\pos({WIDTH // 2},{y:.0f}){fit([line], name)[1]}}}{body}",
            )
        )
    if credit:
        text = ass_escape(CREDIT[lang] + credit[:40])
        events.append((0.0, duration, "Credit", f"{{\\an1\\pos(40,{CREDIT_Y})}}{text}"))

    texts = [{**c, "kind": "dialogue"} for c in cues]
    texts += [{**c, "kind": c.get("kind") if c.get("kind") in KINDS else "reaction"} for c in captions]
    order = list(KINDS)
    colours = {clean_text(str(x))[:20]: SPEAKER_COLOURS[i % len(SPEAKER_COLOURS)] for i, x in enumerate(characters)}
    placed: list[tuple[float, float, Zone]] = []
    narrated = 0
    for c in sorted(texts, key=lambda c: (order.index(c["kind"]), c["start"])):
        kind = KINDS[c["kind"]]
        lines = c["text"].split("\n")
        size, size_tag = fit(lines, kind.style)
        label = clean_text(str(c.get("speaker") or ""))[:20]
        height = max(len(lines), kind.lines) * sizes[kind.style] + (sizes[kind.style] if label else 0) + 30
        taken = [z for a, b, z in placed if a < c["end"] and c["start"] < b]
        want = POSITION_Y.get(position, kind.y) if c["kind"] == "dialogue" else kind.y
        y = choose_y(want, height, zones, taken, layout)
        placed.append((c["start"], c["end"], (y - height / 2, y + height / 2)))
        tags = f"\\an5\\pos({WIDTH // 2},{y}){size_tag}{POP if c['kind'] == 'emphasis' else ''}"
        if c["kind"] == "narration":
            colour = KEYWORD_COLOURS[narrated % len(KEYWORD_COLOURS)]
            body = color_words(c["text"], keywords, colour) if keywords else highlight(c["text"], narrated)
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
