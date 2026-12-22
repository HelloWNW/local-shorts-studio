"""render stage: <job>/{reframe, subs, narration, scene} -> <job>/out/{final.mp4, thumb.jpg, render.json}."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from lss import jobscope
from lss.classes.model import Edit, job_edit, job_sounds
from lss.commentary import commentary_off
from lss.config import Config
from lss.render import effects as fx
from lss.render import encoder as enc
from lss.render import ffmpeg as ff
from lss.render.audio import Chooser, Music, duck_gain, pick_sfx, schedule_voice
from lss.sounds.builtin import builtin_dir
from lss.sounds.choice import pick
from lss.sounds.library import DEFAULT_DIR, DIR_ENV, SoundLibrary, locate
from lss.subs import overlay as ov
from lss.subs.ass import FAMILIES, Layout, build_ass, centred_texts, commentary_colours
from lss.subs.burned import match_speech, overlay_texts, speech_matches, subject_zones, zones
from lss.subs.cues import Unit
from lss.subs.lines import clean_text, is_spoken
from lss.subs.schedule import problems, schedule
from lss.subs.stage import SubsError, read_json, write_atomic

TITLE_BAND, BOTTOM_BAND = 250, 90  # px; the 9:16 clip loses 18% of its height to them


class RenderError(RuntimeError):
    """`code` is stable for callers: input_not_found, bad_input, ffmpeg_failed or gpu_unavailable (retryable)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.retryable = code == "gpu_unavailable"


MUSIC_VOLUME, MUSIC_DUCK_DB, MUSIC_FADE_SEC = 0.25, -10.0, 1.0  # defaults of a class's `music`


def user_sounds_dir() -> Path:
    """The user's clips, mounted read-only into the render container."""
    return Path(os.environ.get(DIR_ENV) or DEFAULT_DIR)


def job_clips(job_dir: Path, edit: Edit) -> dict:
    """The clips of the job's class as they were when the class was chosen; a job without that record (older, or a
    stage run by hand) resolves its edit against the library now."""
    found = job_sounds(job_dir)
    if found is not None:
        return found
    lib = SoundLibrary(user_sounds_dir())
    return {"sfx": lib.resolve("sfx", edit.sound.sfx)[0], "bgm": lib.resolve("bgm", edit.music.bgm or {})[0]}


def chooser(clips: dict, kind: str, job_id: str) -> Chooser:
    """A clip of a category, random but the same on every render of this job. Clips that are gone or changed since
    the class was chosen are left out."""
    usable: dict[str, list[tuple[Path, str]]] = {}
    roots = {"builtin_root": builtin_dir(), "user_root": user_sounds_dir()}

    def choose(category: str, index: int) -> tuple[Path, str] | None:
        if category not in usable:
            entries = ((clips.get(kind) or {}).get(category) or {}).get("clips") or []
            usable[category] = [(path, str(c["id"])) for c in entries if (path := locate(c, **roots))]
        return pick(usable[category], job_id, kind, index)

    return choose


def choose_music(script: dict, clips: dict, edit: Edit, job_id: str, warnings: list[str]) -> Music | None:
    """The script's music mood (one for the whole video), or a seeded one for a script that has no choice."""
    moods = clips.get("bgm") or {}
    volume = MUSIC_VOLUME if edit.music.volume is None else edit.music.volume
    if not moods or volume <= 0:
        return None
    category = script["music"] if "music" in script else pick(sorted(moods), job_id, "bgm-mood", 0)
    if category is None:
        return None
    found = chooser(clips, "bgm", job_id)(category, 0) if category in moods else None
    if not found:
        warnings.append(f"no background music: no usable clip in {category!r}")
        return None
    return Music(
        category=category,
        clip=found[1],
        path=found[0],
        volume=volume,
        duck_gain=duck_gain(MUSIC_DUCK_DB if edit.music.duck_db is None else edit.music.duck_db),
        fade_sec=MUSIC_FADE_SEC if edit.music.fade_sec is None else edit.music.fade_sec,
    )


def plan_effects(
    job_dir: Path, clip: Path, look: fx.Settings, script: dict, voices: list, clip_sec: float, timings: dict
) -> fx.Plan:
    """Cuts, freezes and the punch-ins that do not depend on the sound effects. The clip's cuts come from the
    reframe record or scene.json; a clip without either is scanned, but only when a cut effect needs them."""
    hook_end = min(voices[0].end, clip_sec) if voices and voices[0].start <= 0.5 else None
    cuts: list[float] = []
    if look.cut in ("flash", "zoom", "whip"):
        record = read_json(job_dir / "reframe" / "reframe.json") or {}
        scene = read_json(job_dir / "scene" / "scene.json") or {}
        if (record.get("trajectory") or {}).get("scenes") is not None:
            scenes = fx.scene_starts(record)
        elif isinstance(scene.get("cuts"), list):  # the scene stage looked for them already
            scenes = [float(c) for c in scene["cuts"]]
        else:
            t = time.monotonic()
            scenes = ff.detect_cuts(clip, fx.SCENE_THRESHOLD)
            timings["cuts_sec"] = round(time.monotonic() - t, 3)
        cuts = fx.cut_times(scenes, hook_end, clip_sec)
    captions = script.get("captions") or []
    keywords = [w for w in map(clean_text, script.get("keywords") or []) if w]
    punches = fx.punch_times(look, clip_sec, captions=captions, keywords=keywords, cuts=cuts)
    freezes = fx.freeze_times(look, captions, hook_end, clip_sec)
    return fx.Plan(cuts=tuple(cuts), punches=tuple(punches), freezes=tuple(freezes))


def with_sound(plan: fx.Plan, look: fx.Settings, script: dict, effects: list, clip_sec: float) -> fx.Plan:
    """The plan with the effects that follow the chosen sound effects: punch-ins `at: sfx` and shakes."""
    chosen = [(e.category, e.time) for e in effects]
    punches = plan.punches
    if look.punch and look.punch_at == "sfx":
        punches = tuple(fx.punch_times(look, clip_sec, sfx=chosen, cuts=plan.cuts))
    shakes = tuple(t for t in fx.shake_times(look, chosen) if t < clip_sec)
    return fx.Plan(cuts=plan.cuts, punches=punches, shakes=shakes, freezes=plan.freezes)


DEFAULT_MODE = "blur"  # a class or job that says nothing softens the original text under our translation


def burned_in_mode(request: dict, edit: Edit) -> tuple[str, str]:
    """(mode, where it came from): the job's own request, else the class as it was when the job chose it, else blur.
    Resolved once per render from the job folder, never from the live class."""
    asked = (request.get("captions") or {}).get("burned_in_mode")
    for value, source in ((asked, "job"), (edit.subtitles.burned_in_mode, "class")):
        if value is None:
            continue
        if value not in ov.MODES:
            raise RenderError("bad_input", f"burned_in_mode must be one of {', '.join(ov.MODES)}, not {value!r}")
        return value, source
    return DEFAULT_MODE, "default"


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


def speaker_fills(script: dict, dialogue: list[dict], warnings: list[str]) -> dict[str, str] | None:
    """{person: #RRGGBB} of the script's speakers (lss.brain.speakers); None, one colour for all, when there are
    none or the script's record of them is broken."""
    people = script.get("people")
    if not people:
        return None
    try:
        fills = {p["id"]: p["colour"] for p in people}
        ok = len(fills) == len(people) and all(re.fullmatch(r"#[0-9A-Fa-f]{6}", c) for c in fills.values())
        ok = ok and all(isinstance(i, str) and i for i in fills) and all(c.get("person") in fills for c in dialogue)
    except (KeyError, TypeError):
        ok = False
    if not ok:
        warnings.append("the speaker colours in the script are broken: all speech in one colour")
        return None
    return fills


def _colour_record(c: dict, fills: dict[str, str] | None) -> dict:
    """The speaker and fill of a piece of speech, for render.json."""
    if (
        not fills
        or (c.get("source") == "overlay" and not c.get("placement"))
        or (c.get("kind") or "dialogue") != "dialogue"
    ):
        return {}
    if c.get("runs"):
        return {"runs": [{**r, "colour": fills.get(r.get("person"))} for r in c["runs"]]}
    person = c.get("person")
    return {"person": person, "colour": fills[person]} if person in fills else {}


def in_step(script: dict, voices: list) -> tuple[list[dict], list[dict]]:
    """(narration captions, the script's other captions). A narration caption moves with its voice line when the
    voice schedule (lss.render.audio.schedule_voice) moved that line; one of a line that is not voiced is gone (a
    job without any recorded voice keeps them as they are)."""
    lines = script.get("lines") or []
    moved = {v.i: v.start - float(lines[v.i]["start"]) for v in voices if 0 <= v.i < len(lines)}
    narration, others = [], []
    for c in script.get("captions") or []:
        if c.get("kind") != "narration":
            others.append(c)
        elif not voices or c.get("line") is None or c["line"] in moved:
            shift = moved.get(c.get("line"), 0.0)
            narration.append({**c, "start": float(c["start"]) + shift, "end": float(c["end"]) + shift})
    return narration, others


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


def _busy(draws: list, blur_plan: ov.BlurPlan | None, fps) -> list[tuple[float, float]]:
    """Times in which the picture must not be cut, zoomed or shaken: our drawn texts and every softened line."""
    spans = [(d.start, d.end) for d in draws]
    if blur_plan:
        spans += [(a / fps, b / fps) for _, frames in blur_plan.regions for a, b in frames]
    return spans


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
    off = commentary_off(request, script)
    subtitles_only = bool(request.get("subtitles_only", False))
    narration_off = off or subtitles_only
    edit = job_edit(job_dir)
    options, sfx_options = request.get("captions") or {}, request.get("sfx") or {}
    full_bleed = edit.frame.layout == "full_bleed"  # the video over the whole canvas: no headline band
    title = [] if full_bleed or narration_off else [t for t in map(clean_text, script.get("hook_title") or []) if t][:2]
    layout = Layout(top=TITLE_BAND, bottom=BOTTOM_BAND) if title else Layout()
    uploader = clean_text(str((read_json(job_dir / "src" / "meta.json") or {}).get("uploader") or ""))
    lang = subs["lang"]

    media = ff.probe(clip)
    lines = [] if narration_off else narration.get("lines") or []
    wavs = {str(x["wav"]): _narration_wav(job_dir, str(x["wav"])) for x in lines}
    hold_requested = 0.0 if narration_off else float(script.get("end_hold_sec") or 0.0)
    voices, hold, warnings = schedule_voice(lines, media.duration, hold_requested)
    # The script's own checks (joke, fact): a check that did not run or did not pass is never silent.
    checks = script.get("checks") or {}
    if narration_off:
        checks = {**checks, "joke": "not_needed"}
    warnings += [
        f"{name} check {status}: {'it could not run' if status == 'unverified' else 'problems left'}"
        for name, status in checks.items()
        if status in ("unverified", "failed")
    ]
    total = media.duration + hold
    clips = job_clips(job_dir, edit)
    look = fx.Settings() if subtitles_only else fx.Settings.of(edit.effects)
    effect_script = {**script, "captions": [], "keywords": [], "hook_title": []} if off or subtitles_only else script
    plan = (
        fx.Plan()
        if subtitles_only
        else plan_effects(job_dir, clip, look, effect_script, voices, media.duration, timings)
    )
    caption_lang = script.get("lang") or lang
    # The script's localized, speaker-labelled dialogue replaces the plain translation when there is one; all of it,
    # as it was before the script's draft layering (the schedule below places it with the recorded voice).
    unplaced = script.get("unplaced") or script
    dialogue = unplaced.get("dialogue") or []
    burned = subs.get("burned_in") if options.get("enabled", True) else []
    shown = [c for c in dialogue or subs.get("cues") or [] if is_spoken(c["text"])]
    if "restore" in subs and "cues" in subs and not subs["cues"]:
        shown = []  # restored empty output is authoritative, even against stale script dialogue
    if burned and "matched_blocks" not in subs:
        # Older cues.json files lack the subs stage's ASR matches. Never compare translations.
        same_language = subs.get("source_lang") == lang
        sources = [
            Unit(c["start"], c["end"], c.get("source_text") or (c["text"] if same_language else "")) for c in shown
        ]
        burned = match_speech(burned, sources)
    if narration_off:
        narration_text, others = [], []
    else:
        narration_text, others = in_step({**script, "captions": script.get("captions") or []}, voices)
        if "captions" in unplaced:
            others = [c for c in unplaced["captions"] if c.get("kind") != "narration"]
    enabled = bool(options.get("enabled", True))
    mode, mode_source = burned_in_mode(request, edit)
    font = FAMILIES[edit.subtitles.font or "Noto Sans CJK JP"][lang]
    fills = speaker_fills(script, dialogue, warnings)
    placements = {p["id"]: p for p in subs.get("placements") or []} if enabled else {}
    restored_job = "restore" in subs
    # Speech that has a printed subtitle goes on it (blurred in blur mode). What cannot be drawn there (no room, the
    # box is cut off, no time to read it) goes back to the bottom with the rest of the speech, and the original stays.
    demoted: dict[str, str] = {}
    for _ in range(len(placements) + 2):
        heard = (
            [
                *(
                    [c for c in shown if not c.get("placement")]
                    if restored_job
                    else at_bottom(shown, placements, demoted)
                ),
                *in_place(shown, placements, demoted),
                *overlay_texts(burned, caption_lang, total),
            ]
            if enabled
            else []
        )
        speech, captions, timetable = schedule(
            narration_text,
            heard,
            others,
            caption_lang,
            total,
            once=not narration_off and bool(script.get("voiceover_at")),
        )
        drawn = ov.plan(
            [c for c in speech if c.get("boxes")],
            lang=lang,
            layout=layout,
            font=font,
            size_scale=edit.subtitles.size_scale,
            fps=media.fps,
            clip_sec=media.duration,
            mode="plain",  # what is softened is the blur plan's job (every stored line), not the draw's
            src_size=(media.width, media.height),
        )
        failed = failed_placements(heard, speech, drawn)
        if restored_job:
            warnings += [f"restored placement not drawn ({why}): {pid}" for pid, why in failed.items()]
            break
        if not failed:
            break
        demoted |= {k: v for k, v in failed.items() if k not in demoted}
    warnings += timetable["warnings"]
    warnings += [f"speech at the bottom, not on its subtitle ({why}): {k}" for k, why in demoted.items()]
    blur_plan = None
    if mode == "blur":
        ocr = read_json(job_dir / "ocr" / "ocr.json")
        if ocr:
            blur_plan = ov.plan_blur(ocr, subs, media, layout)
        else:
            warnings.append("no ocr.json: the original text is not softened (coverage unverified)")
    drawn.draws = [replace(d, fill=(fills or {}).get(d.person) if d.placement else None) for d in drawn.draws]
    plan, suppressed = fx.suppress(plan, look, _busy(drawn.draws, blur_plan, media.fps))
    effects, sfx_warnings = (
        ([], [])
        if subtitles_only
        else pick_sfx(
            fx.align_sfx(
                (script.get("sfx") or []) if sfx_options.get("enabled", True) else [], plan.cuts, plan.punches
            ),
            chooser(clips, "sfx", job_dir.name),
            total,
            max_count=next(x for x in (sfx_options.get("max"), edit.sound.sfx_max, 5) if x is not None),
        )
    )
    warnings += sfx_warnings
    plan = with_sound(plan, look, effect_script, effects, media.duration)
    plan, more = fx.suppress(plan, look, _busy(drawn.draws, blur_plan, media.fps))
    suppressed += [x for x in more if x not in suppressed]
    music = None if subtitles_only else choose_music(script, clips, edit, job_dir.name, warnings)
    if voices and voices[0].start > 0.3 and not narration_off and script.get("voiceover_at") != "end":
        warnings.append(f"the narration starts at {voices[0].start:.1f} s, not at the start of the video")
    warnings += [f"readability: {x}" for x in problems([*speech, *captions], caption_lang, total)]
    palette = commentary_colours([*(fills or {}).values(), edit.subtitles.primary or "", edit.subtitles.accent or ""])
    ass = build_ass(
        speech,
        lang,
        total,
        style=options.get("style") or subs.get("style", "standard"),
        position=options.get("position") or subs.get("position", "auto"),
        layout=layout,
        zones=zones(burned, scene, layout),
        captions=captions,
        title=title,
        credit=uploader,
        characters=script.get("characters") or [],
        keywords=[] if narration_off else [w for w in map(clean_text, script.get("keywords") or []) if w],
        people=fills,
        look=edit.subtitles,
        text_fx=look.text,
        keyword_fx=look.keywords,
        title_fx=look.title,
        subjects=subject_zones(scene, layout),
        overlays=drawn.draws,
    )

    centred = centred_texts(ass, layout)
    warnings += [f"text in the middle of the picture: {x}" for x in centred]
    out = job_dir / "out"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lss-render-") as tmp:
        work = Path(tmp)
        (work / "subs.ass").write_text(ass, encoding="utf-8")
        t = time.monotonic()
        original_gain = ff.gain_db(ff.measure(clip)["input_i"], ff.MIX_LUFS["original"]) if media.has_audio else 0.0
        gains = [ff.gain_db(ff.measure(wavs[v.wav])["input_i"], ff.MIX_LUFS["voice"]) for v in voices]
        if music:
            gain = ff.gain_db(ff.measure(music.path)["input_i"], ff.MIX_LUFS["music"])
            music = Music(**{**music.__dict__, "gain_db": gain})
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
            music=music,
        )
        inputs = [clip, *(wavs[v.wav] for v in voices), *(e.path for e in effects)]
        args = [a for p in inputs for a in ("-i", str(p))] + (ff.music_input(music.path) if music else [])
        ff.ffmpeg([*args, "-filter_complex", graph, "-map", "[mix]", "-c:a", "pcm_f32le", str(work / "mix.wav")])
        mix = ff.measure(work / "mix.wav")
        t = lap("mix_sec", t)

        loudnorm = ff.loudnorm_filter(mix)
        partial = out / "final.tmp.mp4"
        frame = (edit.frame.background or "#000000", edit.frame.corner_radius_pct or 0.0)
        moves = {
            "picture": fx.picture_filters(plan, look, ff.WIDTH, layout.video_height),
            "freeze": fx.freeze_graph(plan.freezes, media.fps, "fps", "frozen"),
            "blurs": blur_plan.regions if blur_plan else [],  # empty in plain mode: the graph is the one without blur
        }

        def encode(video: enc.Encoder) -> str:
            return ff.ffmpeg(
                [
                    *video.input_args,
                    *("-i", str(clip), "-i", "mix.wav"),
                    *("-filter_complex", ff.video_filter(media.fps, hold, "subs.ass", layout, *frame, **moves)),
                    *("-map", "[vout]", "-map", "1:a:0"),
                    *(("-af", loudnorm) if loudnorm else ()),
                    *video.output_args,
                    *("-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"),
                    *("-t", f"{total:.3f}", "-map_metadata", "-1", "-movflags", "+faststart", str(partial)),
                ],
                cwd=work,
                timeout=jobscope.work_sec("render"),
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
        "narration_inputs": len(voices),
        "sfx": [{"category": e.category, "clip": e.clip, "time_sec": round(e.time, 3)} for e in effects],
        "music": {"category": music.category, "clip": music.clip, "volume": music.volume} if music else None,
        "frame": {
            "layout": "full_bleed" if full_bleed else "bands",
            "effective_layout": "bands" if title else "full_bleed",
            "background": frame[0],
            "corner_radius_pct": frame[1],
        },
        "effects": plan.record(look),
        "overlay": {
            "mode": mode,
            "mode_source": mode_source,
            "enabled": bool(options.get("enabled", True)),
            "fps": [media.fps.numerator, media.fps.denominator],
            "canvas": [ff.WIDTH, ff.HEIGHT],
            "picture": [0, layout.top, ff.WIDTH, ff.HEIGHT - layout.bottom],
            "draws": [d.record() for d in drawn.draws],
            "blur_plan": blur_plan.record() if blur_plan else None,
            "skipped": [*skipped_sources(burned), *drawn.skipped],
            "skipped_counts": _counts([*skipped_sources(burned), *drawn.skipped]),
            "fixed_fallback": drawn.fixed_fallback,
            **({"fallback_reason": drawn.fallback_reason} if drawn.fallback_reason else {}),
            "suppressed_effects": suppressed,
        },
        "colours": colour_record(fills, palette),
        "matched_blocks": speech_matches(burned),
        "placements": placement_record(
            subs.get("placements") or [], placements, demoted, drawn, fills, restored=restored_job, enabled=enabled
        ),
        "voiceover": "none" if narration_off else script.get("voiceover"),
        "voiceover_at": None if narration_off else script.get("voiceover_at"),
        "hook_title": title,
        "translated_text": [{"source": r["source_text"], "text": r["text"]} for r in burned or [] if r.get("text")],
        "schedule": {k: timetable[k] for k in ("left_out", "merged", "shortened", "fast", "narration_hidden")},
        "shown": [
            {k: c.get(k) for k in ("start", "end", "text", "line", "source_text")}
            | (
                {
                    "start": min(d.start for d in draws_of(c, drawn.draws)),
                    "end": max(d.end for d in draws_of(c, drawn.draws)),
                }
                if c.get("boxes") and draws_of(c, drawn.draws)
                else {}
            )
            | {
                "kind": "overlay"
                if c.get("source") == "overlay" and not c.get("placement")
                else c.get("kind") or "dialogue"
            }
            | ({"placement": c["placement"]} if c.get("placement") else {})
            | ({"draws": [d.key for d in draws_of(c, drawn.draws)]} if c.get("boxes") else {})
            | _colour_record(c, fills)
            for c in [*speech, *captions]
            if not c.get("boxes") or draws_of(c, drawn.draws)
        ],
        "centred_text": centred,  # the layout check: our texts in the middle of the picture (should be none)
        "checks": checks,
        "warnings": warnings,
        "timings": timings,
    }
    write_atomic(out / "render.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def at_bottom(shown: list[dict], placements: dict[str, dict], demoted: dict[str, str]) -> list[dict]:
    """The speech that is not drawn on a printed subtitle: all of it, but what `in_place` takes."""
    return [
        {k: v for k, v in c.items() if k != "placement"} if c.get("placement") in demoted else c
        for c in shown
        if c.get("placement") not in placements or c["placement"] in demoted
    ]


def in_place(shown: list[dict], placements: dict[str, dict], demoted: dict[str, str]) -> list[dict]:
    """The speech cues that go on their printed subtitle, as overlay cues: the box(es) of the subtitle over time, the
    other texts of the picture, and the time the original is there as the limit. `cue_ix` finds them again."""
    out = []
    for n, c in enumerate(shown):
        p = placements.get(c.get("placement") or "")
        if p is None or p["id"] in demoted:
            continue
        out.append(
            {
                **c,
                "source": "overlay",
                "id": p["line"],
                "state": float(c["start"]),
                "limit": float(c["end"]) if c.get("locked") else max(float(c["end"]), float(p["source_interval"][1])),
                "boxes": [tuple(b[:3]) + (b[3],) for b in p["boxes"]],
                "beside": [tuple(b) for b in p.get("beside") or []],
                "cue_ix": n,
                **({"voice_interval": p["voice_interval"]} if c.get("locked") and p.get("voice_interval") else {}),
            }
        )
    return out


READ_TOL = 0.1  # s of a piece that may be left undrawn (frame rounding)


def failed_placements(heard: list[dict], speech: list[dict], drawn: ov.Result) -> dict[str, str]:
    """{placement id: why} for each placement that is not wholly drawn on its subtitle: a piece the schedule left out,
    a piece without a draw, or a draw that was skipped. All of its pieces go to the bottom then."""
    wanted: dict[str, set[int]] = {}
    for c in heard:
        if c.get("placement"):
            wanted.setdefault(c["placement"], set()).add(c["cue_ix"])
    bad: dict[str, str] = {}
    for s in drawn.skipped:
        if s.get("placement"):
            bad.setdefault(s["placement"], str(s["reason"]))
    got: dict[str, dict[int, list]] = {}
    for c in speech:
        if c.get("placement") and c.get("boxes"):
            got.setdefault(c["placement"], {}).setdefault(c["cue_ix"], []).append(c)
    for pid, ixs in wanted.items():
        if pid in bad:
            continue
        for ix in ixs:
            pieces = got.get(pid, {}).get(ix)
            if not pieces:
                bad[pid] = "no_time"
                break
            if any(
                sum(d.end - d.start for d in draws_of(c, drawn.draws)) < (c["end"] - c["start"]) - READ_TOL
                for c in pieces
            ):
                bad[pid] = "not_drawn"
                break
    return bad


def placement_record(
    found: list[dict],
    placed: dict[str, dict],
    demoted: dict[str, str],
    drawn: ov.Result,
    fills: dict | None,
    *,
    restored: bool = False,
    enabled: bool = True,
) -> list[dict]:
    """render.json: where each speech message went, `in_place` or `bottom` (with the reason)."""
    out = []
    for p in found:
        mine = [d for d in drawn.draws if d.placement == p["id"]]
        status = "in_place" if p["id"] in placed and p["id"] not in demoted and mine else "bottom"
        if restored and status == "bottom":
            status = "error" if enabled else "disabled"
        person = next((d.person for d in mine if d.person), None)
        out.append(
            {
                "id": p["id"],
                "members": p["members"],
                "status": status,
                **(
                    {"reason": demoted.get(p["id"], "disabled" if not placed else "no_draw")}
                    if status in ("bottom", "error", "disabled")
                    else {}
                ),
                "source_text": p["source_text"],
                "printed": p["printed"],
                "added": p["added"],
                "ignored": p["ignored"],
                "person": person,
                "fill": (fills or {}).get(person) if person else None,
                "draws": [d.key for d in mine],
            }
        )
    return out


def draws_of(cue: dict, draws: list) -> list:
    """The draws of one scheduled piece of a translation of burned-in text."""
    return [
        d
        for d in draws
        if d.line == cue.get("id") and d.start >= float(cue["start"]) - 1e-6 and d.end <= float(cue["end"]) + 1e-6
    ]


def skipped_sources(burned: list[dict] | None) -> list[dict]:
    """Burned-in texts that get no translation, with the reason (speech, short, readable, no usable translation)."""
    return [
        {"id": f"ocr{e.get('id')}", "line": e.get("id"), "start": round(float(e["start"]), 3),
         "end": round(float(e["end"]), 3), "reason": e.get("reason") or "kept"}
        for e in burned or []
        if e.get("action") == "keep"
    ]  # fmt: skip


def _counts(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r["reason"]] = out.get(r["reason"], 0) + 1
    return out


def colour_record(fills: dict[str, str] | None, palette: dict[str, str]) -> dict:
    """The fills of every family of text, for render.json: translations of burned-in text white on black, speech
    one colour per person, commentary ink on a solid box."""
    from lss.subs.ass import _contrast, _luminance, _rgb

    def ratio(a: str, b: str) -> float:
        return round(_contrast(_luminance(_rgb(a)), _luminance(_rgb(b))), 2)

    return {
        "translation": {"fill": "#FFFFFF", "stroke": "#000000", "contrast": ratio("#FFFFFF", "#000000")},
        "speech": {"people": dict(fills or {})},
        "commentary": {
            "ink": palette["ink"],
            "key": palette["key"],
            "back": palette["back"],
            "opacity": 1.0,
            "contrast": {"ink": ratio(palette["ink"], palette["back"]), "key": ratio(palette["key"], palette["back"])},
            "reason": palette["reason"],
        },
    }


def _finite(x: float) -> float | None:
    """-inf (silence) is not valid JSON."""
    return round(x, 2) if x == x and abs(x) != float("inf") else None
