"""ffmpeg calls: probing, loudness measurement and the filter graphs for the mix and the final encode."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from lss.render.audio import DUCK_GAIN, MAX_STRETCH, Effect, Music, Voice, duck_expression
from lss.subs.ass import HEIGHT, WIDTH, Layout
from lss.subs.burned import Cover

TARGET_LUFS, TRUE_PEAK, LRA = -14.0, -1.5, 11.0
MIX_LUFS = {"original": -18.0, "voice": -16.0, "music": -20.0}  # levels before the final loudnorm (music: at volume 1)
SFX_GAIN = 0.5
MAX_GAIN_DB = 20.0
MAX_FPS = 60
NICE = 10
SILENCE_LUFS = -60.0  # at or below: treat as silent, do not amplify
AFMT = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"


class FfmpegError(RuntimeError):
    pass


def _run(
    cmd: list[str], *, cwd: Path | None, timeout: float, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    tool = cmd[0]
    env = {**os.environ, **env} if env else None
    if shutil.which(cmd[0]) and shutil.which("nice"):  # never starve the host's other services
        cmd = ["nice", "-n", str(NICE), *cmd]
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
    except FileNotFoundError as e:
        raise FfmpegError(f"{tool} is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise FfmpegError(f"{tool} took longer than {timeout:.0f} s") from e
    if p.returncode != 0:
        tail = " | ".join(p.stderr.strip().splitlines()[-4:])
        raise FfmpegError(f"{tool} failed ({p.returncode}): {tail[-600:]}")
    return p


def ffmpeg(
    args: Sequence[str], *, cwd: Path | None = None, timeout: float = 900.0, env: dict[str, str] | None = None
) -> str:
    """Run ffmpeg (overwrites outputs) and return its log."""
    return _run(["ffmpeg", "-hide_banner", "-nostdin", "-y", *args], cwd=cwd, timeout=timeout, env=env).stderr


@dataclass(frozen=True)
class Media:
    duration: float
    fps: Fraction
    has_audio: bool


def stretch(path: str | Path, factor: float) -> float:
    """Change the tempo of a narration wav in place (factor > 1 = faster, same pitch); returns the new duration."""
    if not 1 - MAX_STRETCH - 1e-9 <= factor <= 1 + MAX_STRETCH + 1e-9:
        raise ValueError(f"tempo factor {factor:.3f} is outside ±{MAX_STRETCH:.0%}")
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.wav")
    try:
        ffmpeg(["-i", str(path), "-af", f"atempo={factor:.6f}", "-ar", "48000", "-ac", "1", str(tmp)])
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def probe(path: Path) -> Media:
    fields = "format=duration:stream=codec_type,avg_frame_rate,duration"
    p = _run(["ffprobe", "-v", "error", "-show_entries", fields, "-of", "json", str(path)], cwd=None, timeout=60)
    data = json.loads(p.stdout or "{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise FfmpegError(f"{path.name} has no video stream")
    num, _, den = str(video.get("avg_frame_rate") or "30/1").partition("/")
    fps = Fraction(int(num), int(den or 1)) if int(num) and int(den or 1) else Fraction(30)
    duration = float(video.get("duration") or (data.get("format") or {}).get("duration") or 0)
    if duration <= 0:
        raise FfmpegError(f"{path.name} has no duration")
    return Media(duration, min(fps, Fraction(MAX_FPS)), any(s.get("codec_type") == "audio" for s in streams))


def detect_cuts(path: Path, threshold: float) -> list[float]:
    """Times of the cuts inside a clip (ffmpeg's scene score on a small copy of the picture, no sound)."""
    from lss.render.effects import parse_scene_log

    vf = f"scale=160:-2,select='gt(scene,{threshold})',showinfo"
    return parse_scene_log(ffmpeg(["-i", str(path), "-an", "-sn", "-vf", vf, "-f", "null", "-"], timeout=600))


def parse_loudnorm(log: str) -> dict[str, float]:
    """The JSON block that `loudnorm=print_format=json` prints at the end of the log."""
    found = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", log)
    if not found:
        raise FfmpegError("no loudnorm measurement in the ffmpeg log")
    return {k: float(v) for k, v in json.loads(found[-1]).items() if k != "normalization_type"}


def measure(path: Path) -> dict[str, float]:
    """input_i (LUFS), input_tp (dBTP), input_lra, input_thresh, target_offset of the first audio stream."""
    af = f"loudnorm=I={TARGET_LUFS}:TP={TRUE_PEAK}:LRA={LRA}:print_format=json"
    return parse_loudnorm(ffmpeg(["-i", str(path), "-map", "0:a:0", "-af", af, "-f", "null", "-"]))


def gain_db(measured_lufs: float, target: float) -> float:
    if not measured_lufs > SILENCE_LUFS:  # also true for nan; -inf = silence or shorter than 0.4 s
        return 0.0
    return max(-MAX_GAIN_DB, min(MAX_GAIN_DB, target - measured_lufs))


def mix_graph(
    total: float,
    *,
    has_audio: bool,
    original_gain: float = 0.0,
    voices: Sequence[Voice] = (),
    voice_gains: Sequence[float] = (),
    effects: Sequence[Effect] = (),
    duck_gain: float = DUCK_GAIN,
    sfx_volume: float = 1.0,
    music: Music | None = None,
) -> str:
    """Input 0 = clip, then one input per voice line, then one per effect, then the music (looped by its input
    options, see `music_input`). Output label: [mix]."""
    parts = []
    if has_audio:
        chain = [AFMT, f"volume={original_gain:.2f}dB"]
        duck = duck_expression([(v.start, v.end) for v in voices], duck_gain)
        if duck:
            chain.append(f"volume='{duck}':eval=frame")
        parts.append(f"[0:a:0]{','.join(chain)},apad,atrim=0:{total:.3f}[orig]")
    else:
        parts.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{total:.3f}[orig]")
    labels = ["[orig]"]
    for n, (v, gain) in enumerate(zip(voices, voice_gains, strict=True), start=1):
        tempo = f"atempo={v.tempo:.6f}," if abs(v.tempo - 1) > 1e-6 else ""
        parts.append(
            f"[{n}:a:0]{AFMT},{tempo}atrim=0:{v.end - v.start:.3f},volume={gain:.2f}dB,"
            f"adelay={round(v.start * 1000)}:all=1[v{n}]"
        )
        labels.append(f"[v{n}]")
    for n, e in enumerate(effects, start=1 + len(voices)):
        parts.append(f"[{n}:a:0]{AFMT},volume={SFX_GAIN * sfx_volume:.3g},adelay={round(e.time * 1000)}:all=1[s{n}]")
        labels.append(f"[s{n}]")
    if music is not None and music.volume > 0:
        n = 1 + len(voices) + len(effects)
        chain = [AFMT, f"atrim=0:{total:.3f}", f"volume={music.gain_db:.2f}dB", f"volume={music.volume:.3g}"]
        fade = min(music.fade_sec, total / 2)
        if fade > 0:
            chain += [f"afade=t=in:d={fade:.3f}", f"afade=t=out:st={total - fade:.3f}:d={fade:.3f}"]
        duck = duck_expression([(v.start, v.end) for v in voices], music.duck_gain)
        if duck:
            chain.append(f"volume='{duck}':eval=frame")
        parts.append(f"[{n}:a:0]{','.join(chain)}[bgm]")
        labels.append("[bgm]")
    parts.append(f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0[mix]")
    return ";\n".join(parts)


def music_input(path: Path) -> list[str]:
    """Input options of the music: looped without end; the graph cuts it to the video."""
    return ["-stream_loop", "-1", "-i", str(path)]


def corner_radius(pct: float, layout: Layout) -> int:
    """Pixels of a corner radius given in % of the video area's shorter side."""
    return round(max(0.0, min(50.0, pct)) / 100 * min(WIDTH, layout.video_height))


def corner_alpha(width: int, height: int, radius: int) -> str:
    """geq expression: 255 in the corners outside the rounded rectangle, 0 inside, with one pixel of soft edge."""
    cx = f"clip(X,{radius},{width - 1 - radius})"
    cy = f"clip(Y,{radius},{height - 1 - radius})"
    return f"255-255*clip({radius}+1-hypot(X-{cx},Y-{cy}),0,1)"


# Blur a copy at 1/16 size and scale it back: as soft as a big box blur, at a fraction of the cost per frame.
COVER_BLUR = (
    "scale=trunc(iw/32)*2:trunc(ih/32)*2:flags=area,"
    "boxblur=luma_radius='min(3,h/2-1)':luma_power=2:chroma_radius='min(2,ch/2-1)':chroma_power=2,"
    "scale={w}:{h}:flags=bicubic"
)
COVER_DARKEN = "eq=brightness=-0.12:saturation=0.75"
MASK_SCALE = 4  # the mask of the boxes is drawn at 1/4 size; blurring it there gives soft, rounded edges
MASK_BLUR = "boxblur=2:2"
MIN_COVER_PX = 48  # smaller is no text line


def _even(x: float) -> int:
    return round(x / 2) * 2


def cover_graph(covers: Sequence[Cover], layout: Layout, src: str, dst: str) -> list[str]:
    """Graph parts from [src] (the video area, WIDTH x layout.video_height) to [dst]: a blurred, darkened copy of the
    picture shows through a mask with a white box for each cover while it is on screen (lss.subs.burned.covers).
    All of it is done in the smallest stretch that holds every box, so the cost per frame is one blur and one
    overlay of that size however many boxes there are. Empty without covers."""
    boxes = []
    for c in covers:
        x0, x1 = _even(c.left * WIDTH), _even(c.right * WIDTH)
        y0, y1 = (_even(layout.y(f) - layout.top) for f in (c.top, c.bottom))
        y0, y1 = max(0, y0), min(layout.video_height, y1)
        if x1 - x0 >= MIN_COVER_PX and y1 - y0 >= MIN_COVER_PX:
            boxes.append((x0, y0, x1, y1, c.start, c.end))
    if not boxes:
        return []
    step = 2 * MASK_SCALE  # the stretch's edges fall on mask pixels, and stay even
    left = max(0, min(b[0] for b in boxes) // step * step)
    top = max(0, min(b[1] for b in boxes) // step * step)
    right = min(WIDTH, -(-max(b[2] for b in boxes) // step) * step)
    bottom = min(layout.video_height, -(-max(b[3] for b in boxes) // step) * step)
    w, h = right - left, bottom - top
    draws = []
    for x0, y0, x1, y1, start, end in boxes:
        on = f"gte(t,{start:.3f})" if end == float("inf") else f"between(t,{start:.3f},{end:.3f})"
        x, y = (x0 - left) // MASK_SCALE, (y0 - top) // MASK_SCALE
        bw, bh = (x1 - x0) // MASK_SCALE, (y1 - y0) // MASK_SCALE
        draws.append(f"drawbox=x={x}:y={y}:w={bw}:h={bh}:color=white:t=fill:enable='{on}'")
    return [
        f"[{src}]split=3[cv][cb][cm]",
        f"[cb]crop={w}:{h}:{left}:{top},{COVER_BLUR.format(w=w, h=h)},{COVER_DARKEN},format=yuva420p[cbl]",
        f"[cm]crop={w}:{h}:{left}:{top},scale={w // MASK_SCALE}:{h // MASK_SCALE}:flags=neighbor,format=gray,"
        f"drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill,{','.join(draws)},{MASK_BLUR},"
        f"scale={w}:{h}:flags=bilinear[cmk]",
        "[cbl][cmk]alphamerge[ca]",
        f"[cv][ca]overlay={left}:{top}:shortest=1[{dst}]",
    ]


def video_filter(
    fps: Fraction,
    hold: float,
    ass_file: str,
    layout: Layout,
    background: str = "#000000",
    corner_pct: float = 0.0,
    *,
    picture: Sequence[str] = (),
    freeze: Sequence[str] = (),
    covers: Sequence[Cover] = (),
) -> str:
    """Crop the 9:16 clip to the video area, put it on the background colour (bands and rounded corners), hold the
    last frame, burn the text. A filter graph: input [0:v:0], output [vout].

    Rounded corners: an image of the video area that is the background colour in the corners and clear elsewhere,
    drawn once (one frame of geq, looped) and laid over the video, so they cost one overlay per frame.

    Effects (lss.render.effects): `picture` = filters on the video area (zoom, blur, flash), `freeze` = graph parts
    from [fps] to [frozen] that hold frames. `covers`: blurred boxes over burned-in text (`cover_graph`), drawn on the
    video area before the effects, so that they move with the picture."""
    hexa = background.lstrip("#").upper()
    colour = f"0x{hexa}"
    rate = f"fps={fps.numerator}/{fps.denominator}"
    area = [
        *([] if freeze else [rate]),
        f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase",
        f"crop={WIDTH}:{layout.video_height}",
    ]
    head = [*picture, "setsar=1", f"pad={WIDTH}:{HEIGHT}:0:{layout.top}:{colour}"]
    pre = [f"[0:v:0]{rate}[fps]", *freeze] if freeze else []
    src = "[frozen]" if freeze else "[0:v:0]"
    if hidden := cover_graph(covers, layout, "area", "covered"):
        pre += [f"{src}{','.join(area)}[area]", *hidden]
        src = "[covered]"
    else:
        head = [*area, *head]
    tail = []
    if hold > 0:
        tail.append(f"tpad=stop_mode=clone:stop_duration={hold:.3f}")
    tail += [f"ass={ass_file}", "format=yuv420p"]
    radius = corner_radius(corner_pct, layout)
    if radius <= 0:
        return ";".join([*pre, f"{src}{','.join([*head, *tail])}[vout]"])
    w, h = WIDTH, layout.video_height
    r, g, b = (int(hexa[i : i + 2], 16) for i in (0, 2, 4))
    return ";".join(
        [
            *pre,
            f"{src}{','.join(head)}[base]",
            f"color=c={colour}:s={w}x{h}:d=1,format=rgba,"
            f"geq=r={r}:g={g}:b={b}:a='{corner_alpha(w, h, radius)}',"
            "trim=end_frame=1,loop=loop=-1:size=1[corners]",
            f"[base][corners]overlay=0:{layout.top}:shortest=1:eof_action=endall,{','.join(tail)}[vout]",
        ]
    )


def loudnorm_filter(m: dict[str, float]) -> str | None:
    """Second loudnorm pass from a measurement; None for a silent mix."""
    if not m["input_i"] > SILENCE_LUFS:
        return None
    return (
        f"loudnorm=I={TARGET_LUFS}:TP={TRUE_PEAK}:LRA={LRA}:linear=true"
        f":measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}"
        f":measured_thresh={m['input_thresh']}:offset={m['target_offset']}"
    )


def parse_fonts(log: str) -> list[str]:
    """Fonts libass really used: the last field of its `fontselect: (wanted) -> path, index, name` lines."""
    return sorted({m.strip() for m in re.findall(r"fontselect: \([^)]*\) -> .*, ([^,\n]+)$", log, flags=re.M)})


def missing_glyphs(log: str) -> list[str]:
    return sorted(set(re.findall(r"[Gg]lyph (0x[0-9A-Fa-f]+) not found", log)))
