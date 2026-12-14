"""render stage: <job>/{reframe, subs, narration, scene} -> <job>/out/{final.mp4, thumb.jpg, render.json}."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

from lss.classes.model import job_edit
from lss.config import Config
from lss.render import encoder as enc
from lss.render import ffmpeg as ff
from lss.render.audio import duck_gain, load_sfx, pick_sfx, schedule_voice
from lss.subs.ass import Layout, build_ass
from lss.subs.burned import burned_in_zones, split_repeated
from lss.subs.lines import clean_text, is_spoken, rules_for, split_text
from lss.subs.stage import SubsError, read_json, write_atomic

TITLE_BAND, BOTTOM_BAND = 250, 90  # px; the 9:16 clip loses 18% of its height to them


class RenderError(RuntimeError):
    """`code` is stable for callers: input_not_found, bad_input, ffmpeg_failed or gpu_unavailable (retryable)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.retryable = code == "gpu_unavailable"


def sfx_dir() -> Path:
    return Path(os.environ.get("LSS_SFX_DIR") or Path(__file__).resolve().parents[3] / "sfx")


def _inside(job_dir: Path, rel: str) -> Path:
    path = (job_dir / rel).resolve()
    if job_dir not in path.parents:
        raise RenderError("bad_input", f"path leaves the job folder: {rel}")
    if not path.is_file():
        raise RenderError("input_not_found", f"missing input: {rel}")
    return path


def _narration_wav(job_dir: Path, name: str) -> Path:
    """`wav` in narration.json: relative to the job folder, or a bare file name in narration/."""
    return _inside(job_dir, name if "/" in name else f"narration/{name}")


def split_texts(items: list[dict], lang: str, total: float) -> list[dict]:
    """Script captions or dialogue laid out by the line rules. Long texts become several in a row."""
    rules = rules_for(lang)
    out = []
    for c in items:
        start, end = max(0.0, float(c["start"])), min(float(c["end"]), total)
        pieces = split_text(str(c["text"]), rules)
        if end <= start or not pieces:
            continue
        size, done = sum(map(len, pieces)), 0
        for p in pieces:
            a, b = (start + (end - start) * x / size for x in (done, done + len(p)))
            out.append({"start": a, "end": b, "text": p, "kind": c.get("kind"), "speaker": c.get("speaker")})
            done += len(p)
    return out


def run_render(job_dir: str | Path, *, cfg: Config | None = None) -> dict:
    """Render the job and return the content of render.json.

    Required: reframe/clip.mp4 and subs/cues.json. Optional: narration/ (narration.json, wavs, script.json),
    scene/scene.json, src/meta.json (credit), job.json (request options). The ASS is built again here, because
    burned-in text and the commentary are only known after the subs stage.
    """
    job_dir = Path(job_dir).resolve()
    try:
        return _render(job_dir, cfg)
    except SubsError as e:
        raise RenderError("input_not_found" if "missing" in str(e) else "bad_input", str(e)) from e
    except enc.GpuUnavailable as e:
        raise RenderError("gpu_unavailable", str(e)) from e
    except ff.FfmpegError as e:
        raise RenderError("ffmpeg_failed", str(e)) from e
    except (KeyError, TypeError, ValueError) as e:
        raise RenderError("bad_input", f"{type(e).__name__}: {e}") from e


def _render(job_dir: Path, cfg: Config | None) -> dict:
    t0 = time.monotonic()
    timings: dict[str, float] = {}

    def lap(name: str, since: float) -> float:
        now = time.monotonic()
        timings[name] = round(now - since, 3)
        return now

    clip = _inside(job_dir, "reframe/clip.mp4")
    subs = read_json(job_dir / "subs" / "cues.json", required=True)
    script = read_json(job_dir / "narration" / "script.json") or {}
    narration = read_json(job_dir / "narration" / "narration.json") or {}
    scene = read_json(job_dir / "scene" / "scene.json")
    request = (read_json(job_dir / "job.json") or {}).get("request") or {}
    edit = job_edit(job_dir)
    options, sfx_options = request.get("captions") or {}, request.get("sfx") or {}
    title = [t for t in map(clean_text, script.get("hook_title") or []) if t][:2]
    layout = Layout(top=TITLE_BAND, bottom=BOTTOM_BAND) if title else Layout()
    uploader = clean_text(str((read_json(job_dir / "src" / "meta.json") or {}).get("uploader") or ""))
    lang = subs["lang"]

    media = ff.probe(clip)
    lines = narration.get("lines") or []
    wavs = {str(x["wav"]): _narration_wav(job_dir, str(x["wav"])) for x in lines}
    voices, hold, warnings = schedule_voice(lines, media.duration, float(script.get("end_hold_sec") or 0.0))
    total = media.duration + hold
    effects, sfx_warnings = pick_sfx(
        (script.get("sfx") or []) if sfx_options.get("enabled", True) else [],
        load_sfx(sfx_dir()),
        total,
        max_count=next(x for x in (sfx_options.get("max"), edit.sound.sfx_max, 5) if x is not None),
    )
    warnings += sfx_warnings
    caption_lang = script.get("lang") or lang
    # The script's localized, speaker-labelled dialogue replaces the plain translation when there is one.
    dialogue = script.get("dialogue") or []
    shown, repeated = split_repeated([c for c in dialogue or subs.get("cues") or [] if is_spoken(c["text"])], scene)
    speech = split_texts(shown, caption_lang, total) if dialogue else shown
    ass = build_ass(
        speech if options.get("enabled", True) else [],
        lang,
        total,
        style=options.get("style") or subs.get("style", "standard"),
        position=options.get("position") or subs.get("position", "auto"),
        layout=layout,
        zones=burned_in_zones(scene, layout),
        captions=split_texts(script.get("captions") or [], caption_lang, total),
        title=title,
        credit=uploader,
        characters=script.get("characters") or [],
        keywords=[w for w in map(clean_text, script.get("keywords") or []) if w],
        look=edit.subtitles,
    )

    out = job_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lss-render-") as tmp:
        work = Path(tmp)
        (work / "subs.ass").write_text(ass, encoding="utf-8")
        t = time.monotonic()
        original_gain = ff.gain_db(ff.measure(clip)["input_i"], ff.MIX_LUFS["original"]) if media.has_audio else 0.0
        gains = [ff.gain_db(ff.measure(wavs[v.wav])["input_i"], ff.MIX_LUFS["voice"]) for v in voices]
        t = lap("measure_sec", t)

        graph = ff.mix_graph(
            total,
            has_audio=media.has_audio,
            original_gain=original_gain,
            voices=voices,
            voice_gains=gains,
            effects=effects,
            duck_gain=duck_gain(edit.sound.duck_db),
            sfx_volume=1.0 if edit.sound.sfx_volume is None else edit.sound.sfx_volume,
        )
        inputs = [clip, *(wavs[v.wav] for v in voices), *(e.path for e in effects)]
        args = [a for p in inputs for a in ("-i", str(p))]
        ff.ffmpeg([*args, "-filter_complex", graph, "-map", "[mix]", "-c:a", "pcm_f32le", str(work / "mix.wav")])
        mix = ff.measure(work / "mix.wav")
        t = lap("mix_sec", t)

        loudnorm = ff.loudnorm_filter(mix)
        partial = out / "final.tmp.mp4"

        def encode(video: enc.Encoder) -> str:
            return ff.ffmpeg(
                [
                    *video.input_args,
                    *("-i", str(clip), "-i", "mix.wav", "-map", "0:v:0", "-map", "1:a:0"),
                    *("-vf", ff.video_filter(media.fps, hold, "subs.ass", layout)),
                    *(("-af", loudnorm) if loudnorm else ()),
                    *video.output_args,
                    *("-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"),
                    *("-t", f"{total:.3f}", "-map_metadata", "-1", "-movflags", "+faststart", str(partial)),
                ],
                cwd=work,
                timeout=3600,
                env=video.env,
            )

        try:
            with enc.pick(cfg, warnings) as video:
                timings["gpu_wait_sec"] = video.wait_sec
                t = time.monotonic()
                try:
                    log = encode(video)
                except ff.FfmpegError as e:
                    if video.gpu is None or not enc.settings_from(cfg).allow_cpu_fallback:
                        raise
                    warnings.append(f"encoded on the CPU, NVENC failed: {e}")
                    video = enc.cpu()
                    log = encode(video)
            partial.replace(out / "final.mp4")
        finally:
            partial.unlink(missing_ok=True)
        t = lap("encode_sec", t)

    final = ff.measure(out / "final.mp4")
    thumb_at = min(1.0, total / 3)
    ff.ffmpeg(
        ["-ss", f"{thumb_at:.3f}", "-i", str(out / "final.mp4"), "-frames:v", "1", "-q:v", "3", str(out / "thumb.jpg")]
    )
    lap("check_sec", t)
    fonts, missing = ff.parse_fonts(log), ff.missing_glyphs(log)
    if any("Noto" not in f for f in fonts):
        warnings.append(f"subtitles used a substitute font: {', '.join(fonts)}")
    if missing:
        warnings.append(f"no glyph for: {', '.join(missing)}")
    timings["total_sec"] = round(time.monotonic() - t0, 3)
    result = {
        "video": "out/final.mp4",
        "thumb": "out/thumb.jpg",
        "lang": lang,
        "encoder": video.name,
        "gpu": video.gpu,
        "width": ff.WIDTH,
        "height": ff.HEIGHT,
        "fps": round(float(media.fps), 3),
        "duration_sec": round(ff.probe(out / "final.mp4").duration, 3),
        "end_hold_sec": round(hold, 3),
        "loudness": {"lufs": _finite(final["input_i"]), "true_peak_db": _finite(final["input_tp"])},
        "fonts": fonts,
        "voice": [
            {"i": v.i, "start": round(v.start, 3), "end": round(v.end, 3), "tempo": round(v.tempo, 4)} for v in voices
        ],
        "sfx": [{"tag": e.tag, "time_sec": round(e.time, 3)} for e in effects],
        "repeated_subtitles": [c["text"] for c in repeated],  # not shown: the video has them burned in
        "warnings": warnings,
        "timings": timings,
    }
    write_atomic(out / "render.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def _finite(x: float) -> float | None:
    """-inf (silence) is not valid JSON."""
    return round(x, 2) if x == x and abs(x) != float("inf") else None
