"""render: audio plan, filter graphs, service, and a small real render when ffmpeg has libass."""

import json
import math
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
import wave
from fractions import Fraction
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from lss.classes import ClassStore
from lss.qa.stage import run_qa
from lss.render import RenderError, encoder, run_render, stretch
from lss.render import ffmpeg as ff
from lss.render.audio import Effect, Music, Voice, duck_expression, fit_tempo, pick_sfx, schedule_voice
from lss.render.service import RenderService, _ffmpeg_ok, make_handler
from lss.render.stage import chooser
from lss.sounds.builtin import builtin_dir
from lss.sounds.library import SoundLibrary
from lss.subs.ass import Layout, build_ass


def line(i, start, duration):
    return {"i": i, "start": start, "end": start + duration, "wav": f"narration/line_{i}.wav", "duration": duration}


# --- audio plan -------------------------------------------------------------------------------------------------


def test_fit_tempo():
    assert fit_tempo(1.0, 2.0) == 1.0
    assert fit_tempo(2.1, 2.0) == pytest.approx(1.05)
    assert fit_tempo(2.2, 2.0) == pytest.approx(1.1)
    assert fit_tempo(2.3, 2.0) is None
    assert fit_tempo(1.0, 0.0) is None


def test_stretch_refuses_more_than_ten_percent(tmp_path):
    with pytest.raises(ValueError, match="10%"):
        stretch(tmp_path / "a.wav", 1.2)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_stretch_in_place(tmp_path):
    tone(tmp_path / "a.wav", 2.0)
    assert stretch(tmp_path / "a.wav", 1.08) == pytest.approx(2 / 1.08, abs=0.05)
    assert [p.name for p in tmp_path.iterdir()] == ["a.wav"]


def test_schedule_fits_as_is():
    voices, hold, warnings = schedule_voice([line(1, 5, 2), line(0, 1, 2)], 10, 0)
    assert [(v.i, v.start, v.end, v.tempo) for v in voices] == [(0, 1, 3, 1.0), (1, 5, 7, 1.0)]
    assert hold == 0 and warnings == []


def test_schedule_speeds_up_then_pushes_back():
    voices, _, warnings = schedule_voice([line(0, 0, 3.1), line(1, 3, 1)], 10, 0)
    assert 1 < voices[0].tempo < 1.1 and voices[0].end <= 3 and warnings == []
    voices, _, warnings = schedule_voice([line(0, 0, 5), line(1, 3, 1)], 10, 0)
    assert voices[0].tempo == pytest.approx(1.1)
    assert voices[1].start > voices[0].end
    assert "late" in warnings[0]


def test_schedule_extends_hold_up_to_the_limit():
    _, hold, warnings = schedule_voice([line(0, 9, 2)], 10, 0.5)
    assert hold == pytest.approx(1.1) and warnings == []
    voices, hold, warnings = schedule_voice([line(0, 9, 20), line(1, 14, 1)], 10, 9)
    assert hold == 3 and max(v.end for v in voices) <= 13
    assert any("cut" in w or "dropped" in w for w in warnings)


def evaluate(expr, t):
    return eval(expr, {"t": t, "min": min, "clip": lambda x, a, b: max(a, min(b, x))})  # noqa: S307


def test_duck_expression():
    assert duck_expression([]) is None
    expr = duck_expression([(5, 6), (2, 3), (3.2, 4)], gain=0.25)
    assert evaluate(expr, 0) == evaluate(expr, 9) == 1
    for t in (2, 2.5, 3.1, 4, 5.5):  # 3 -> 3.2 is too short a gap to come back up
        assert evaluate(expr, t) == pytest.approx(0.25)
    assert 0.25 < evaluate(expr, 1.9) < 1


def test_pick_sfx_limits_spacing_and_unknown_categories():
    def choose(category, index):
        return (Path(f"{category}-{index}.wav"), f"clip{index}") if category == "pop" else None

    wanted = [{"time_sec": t, "category": "pop"} for t in (1, 2, 5, 99)] + [{"time_sec": 8, "category": "nope"}]
    got, warnings = pick_sfx(wanted, choose, 20)
    assert [(e.time, e.path.name, e.clip) for e in got] == [(1, "pop-0.wav", "clip0"), (5, "pop-2.wav", "clip2")]
    assert len(warnings) == 3
    old, _ = pick_sfx([{"time_sec": 1, "tag": "pop"}, {"time_sec": 9, "tag": "whoosh"}], lambda c, i: (Path(c), c), 20)
    assert [e.category for e in old] == ["pop", "transition"]  # scripts written before categories


def test_clip_choice_is_random_but_the_same_on_every_render(tmp_path):
    lib = SoundLibrary(tmp_path / "user")
    clips = {"sfx": lib.resolve("sfx", {"funny": "all"})[0]}
    assert [c["id"] for c in clips["sfx"]["funny"]["clips"]] == ["boing", "laugh-short"]
    runs = [[chooser(clips, "sfx", job)("funny", i)[1] for i in range(12)] for job in ("job-a", "job-a", "job-b")]
    assert runs[0] == runs[1] and runs[0] != runs[2]
    assert set(runs[0]) == {"boing", "laugh-short"}  # both clips get used
    assert chooser(clips, "sfx", "job-a")("surprise", 0) is None  # not selected by the class


def test_changed_or_missing_clips_are_left_out(tmp_path):
    clips = {"sfx": SoundLibrary(tmp_path / "user").resolve("sfx", {"pop": "all"})[0]}
    clips["sfx"]["pop"]["clips"][0]["sha256"] = "0" * 64  # the file is not the one the class chose
    assert chooser(clips, "sfx", "j")("pop", 0) is None
    clips["sfx"]["pop"]["clips"][0]["file"] = "../../etc/passwd"
    assert chooser(clips, "sfx", "j")("pop", 0) is None


def test_bundled_sounds_are_all_licensed():
    root = builtin_dir()
    lib = SoundLibrary(root / "no-user-dir", builtin=root)
    listed = {root / kind / c["id"] / f"{x['id']}.wav" for kind in ("sfx", "bgm") for c in lib.categories(kind)
              for x in c["clips"]}  # fmt: skip
    assert listed and listed == set(root.glob("*/*/*.wav"))
    assert all(c["clips"] for kind in ("sfx", "bgm") for c in lib.categories(kind))  # no empty built-in category


# --- filter graphs ----------------------------------------------------------------------------------------------


def test_mix_graph():
    voices = [Voice(0, "a", 1.0, 2.0, 1.05), Voice(1, "b", 4.0, 5.0, 1.0)]
    effects = [Effect("pop", 3.0, Path("p.wav"))]
    g = ff.mix_graph(10, has_audio=True, original_gain=-2, voices=voices, voice_gains=[1, 2], effects=effects)
    orig, v1, v2, s3, mix = g.split(";\n")
    assert "volume=-2.00dB" in orig and ":eval=frame" in orig and orig.endswith("apad,atrim=0:10.000[orig]")
    assert v1.startswith("[1:a:0]") and "atempo=1.050000" in v1 and "adelay=1000:all=1[v1]" in v1
    assert "atempo" not in v2 and "adelay=4000" in v2
    assert s3.startswith("[3:a:0]") and "adelay=3000" in s3
    assert mix == "[orig][v1][v2][s3]amix=inputs=4:duration=first:normalize=0[mix]"


def test_mix_graph_music_is_looped_faded_and_ducked_under_the_voice():
    voices = [Voice(0, "a", 1.0, 2.0, 1.0)]
    music = Music("calm", "calm", Path("m.wav"), volume=0.3, duck_gain=0.32, fade_sec=1.5, gain_db=4)
    g = ff.mix_graph(10, has_audio=True, voices=voices, voice_gains=[0], effects=[], music=music)
    *_, bgm, mix = g.split(";\n")
    assert bgm.startswith("[2:a:0]") and bgm.endswith("[bgm]")
    assert "atrim=0:10.000,volume=4.00dB,volume=0.3" in bgm
    assert "afade=t=in:d=1.500" in bgm and "afade=t=out:st=8.500:d=1.500" in bgm
    expr = bgm.split("volume='")[1].split("'")[0]
    assert evaluate(expr, 1.5) == pytest.approx(0.32) and evaluate(expr, 6) == 1  # ducked only while we speak
    assert mix == "[orig][v1][bgm]amix=inputs=3:duration=first:normalize=0[mix]"
    assert ff.music_input(Path("m.wav")) == ["-stream_loop", "-1", "-i", "m.wav"]
    silent = ff.mix_graph(10, has_audio=True, music=Music("calm", "calm", Path("m.wav"), volume=0))
    assert "[bgm]" not in silent


def test_mix_graph_without_audio_or_voice():
    assert ff.mix_graph(3, has_audio=False).startswith("anullsrc")
    assert "eval=frame" not in ff.mix_graph(3, has_audio=True)


def test_video_filter():
    vf = ff.video_filter(Fraction(30000, 1001), 1.5, "subs.ass", Layout(top=250, bottom=90))
    assert vf.startswith("[0:v:0]fps=30000/1001,scale=1080:1920") and vf.endswith("[vout]")
    assert "crop=1080:1580,setsar=1,pad=1080:1920:0:250:0x000000" in vf
    assert vf.index("tpad=stop_mode=clone:stop_duration=1.500") < vf.index("ass=subs.ass")  # subtitles stay live
    assert "tpad" not in ff.video_filter(Fraction(30), 0, "subs.ass", Layout())
    assert ":0xFF8800," in ff.video_filter(Fraction(30), 0, "subs.ass", Layout(), "#ff8800")


def test_rounded_corners_filter_graph():
    layout = Layout(top=250, bottom=90)
    assert ff.corner_radius(10, layout) == 108 and ff.corner_radius(50, layout) == 540
    g = ff.video_filter(Fraction(30), 1.0, "subs.ass", layout, "#112233", 10)
    base, corners, out = g.split(";")
    assert base.startswith("[0:v:0]") and base.endswith("pad=1080:1920:0:250:0x112233[base]")
    assert "s=1080x1580" in corners and "geq=r=17:g=34:b=51:a=" in corners
    assert corners.endswith("trim=end_frame=1,loop=loop=-1:size=1[corners]")  # drawn once
    assert out.startswith("[base][corners]overlay=0:250:shortest=1:eof_action=endall")
    assert out.endswith("format=yuv420p[vout]") and out.index("tpad") < out.index("ass=subs.ass")


def test_corner_alpha_values():
    w, h, r = 100, 60, 20
    expr = ff.corner_alpha(w, h, r)
    assert expr == "255-255*clip(20+1-hypot(X-clip(X,20,79),Y-clip(Y,20,39)),0,1)"

    def at(x, y):  # the same expression in Python
        cx, cy = min(max(x, r), w - 1 - r), min(max(y, r), h - 1 - r)
        return 255 - 255 * min(max(r + 1 - ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5, 0), 1)

    assert at(0, 0) == 255 and at(99, 59) == 255  # corners: background
    assert at(50, 30) == 0 and at(0, 30) == 0 and at(50, 0) == 0  # inside and along the straight edges: video


def test_loudness_helpers():
    log = 'x\n{\n"input_i" : "-20.1",\n"input_tp" : "-3",\n"input_lra" : "2",\n"input_thresh" : "-30",\n'
    log += '"normalization_type" : "dynamic",\n"target_offset" : "0.1"\n}\n'
    m = ff.parse_loudnorm(log)
    assert "measured_I=-20.1" in ff.loudnorm_filter(m) and "linear=true" in ff.loudnorm_filter(m)
    assert ff.loudnorm_filter({**m, "input_i": -math.inf}) is None
    assert ff.gain_db(-20, -16) == 4
    assert ff.gain_db(-math.inf, -16) == 0
    assert ff.gain_db(-50, -16) == ff.MAX_GAIN_DB
    with pytest.raises(ff.FfmpegError):
        ff.parse_loudnorm("nothing")


def test_font_log():
    log = (
        "[Parsed_ass_5 @ 0x1] fontselect: (Noto Sans CJK JP, 700, 0) -> /f/CJK-Bold.ttc, 0, NotoSansCJKjp-Bold\n"
        "[Parsed_ass_5 @ 0x1] Glyph 0x1F431 not found, selecting one more font\n"
    )
    assert ff.parse_fonts(log) == ["NotoSansCJKjp-Bold"]
    assert ff.missing_glyphs(log) == ["0x1F431"]


# --- service ----------------------------------------------------------------------------------------------------


@pytest.fixture
def server(tmp_path):
    def fake(job_dir):
        if job_dir.name == "bad":
            raise RenderError("input_not_found", "missing input: reframe/clip.mp4")
        if job_dir.name == "boom":
            raise RuntimeError("x")
        return {"video": "out/final.mp4"}

    for name in ("ok", "bad", "boom"):
        (tmp_path / name).mkdir()
    service = RenderService(tmp_path, render=fake)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield service, f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()
    srv.server_close()


def call(url, body=None):
    data = None if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data)) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_service(server):
    service, url = server
    assert call(f"{url}/render", {"job_id": "ok"}) == (200, {"job_id": "ok", "video": "out/final.mp4"})
    assert call(f"{url}/render", {"job_id": "bad"})[0] == 404
    assert call(f"{url}/render", {"job_id": "boom"})[0] == 500
    assert call(f"{url}/render", {"job_id": "nope"})[0] == 404
    assert call(f"{url}/render", {"job_id": "../ok"})[0] == 400
    assert call(f"{url}/render", {"job_id": "ok", "x": 1})[0] == 400
    assert call(f"{url}/render", b"{")[0] == 400
    assert call(f"{url}/other", {})[0] == 404
    status, health = call(f"{url}/health")
    assert status == 200 and health["busy"] is False and "pop" in health["sfx"]


def test_service_renders_as_many_at_once_as_configured(tmp_path):
    for name in "abc":
        (tmp_path / name).mkdir()
    meet, done = threading.Barrier(3, timeout=10), threading.Event()

    def slow(job_dir):
        meet.wait()
        done.wait(10)
        return {}

    service = RenderService(tmp_path, render=slow, concurrency=2)
    threads = [threading.Thread(target=service.render, args=({"job_id": x},)) for x in "ab"]
    for t in threads:
        t.start()
    meet.wait()  # both are rendering
    assert service.render({"job_id": "c"})[1]["error"]["class"] == "busy"
    assert service.render({"job_id": "a"})[1]["error"]["class"] == "busy"
    done.set()
    for t in threads:
        t.join()
    service._render = lambda job_dir: {}
    assert service.render({"job_id": "c"})[0] == 200


# --- stage ------------------------------------------------------------------------------------------------------


def test_missing_inputs(tmp_path):
    with pytest.raises(RenderError, match="reframe/clip.mp4") as e:
        run_render(tmp_path)
    assert e.value.code == "input_not_found"
    (tmp_path / "reframe").mkdir()
    (tmp_path / "reframe/clip.mp4").touch()
    with pytest.raises(RenderError, match="subs/cues.json") as e:
        run_render(tmp_path)
    assert e.value.code == "input_not_found"


def tone(path, seconds, hz=440):
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        w.writeframes(
            b"".join(
                int(9000 * math.sin(2 * math.pi * hz * n / 48000)).to_bytes(2, "little", signed=True)
                for n in range(int(seconds * 48000))
            )
        )


needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffprobe") and _ffmpeg_ok()), reason="needs ffmpeg with libass and ffprobe"
)


def make_job(tmp_path, *, audio=True):
    for d in ("reframe", "subs", "narration", "scene"):
        (tmp_path / d).mkdir()
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=270x480:r=10:d=3"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=f=300:d=3", "-c:a", "aac"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", str(tmp_path / "reframe/clip.mp4")], check=True)
    cues = [{"start": 0.2, "end": 1.5, "text": "hello", "source_text": "hello"}] if audio else []
    (tmp_path / "subs/cues.json").write_text(json.dumps({"lang": "en", "source_lang": "en", "cues": cues}))
    return tmp_path


@needs_ffmpeg
def test_real_render(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    d = make_job(tmp_path)
    tone(d / "narration/line_0.wav", 1.5)
    script = {
        "lang": "en",
        "hook_title": ["A test pattern", "with a twist"],
        "captions": [{"start": 1, "end": 2.4, "text": "What a test", "kind": "emphasis"}],
        "sfx": [{"time_sec": 0.5, "tag": "pop"}],  # a script from before categories
    }
    (d / "narration/script.json").write_text(json.dumps(script))
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 2, 1.5)]}))
    (d / "scene/scene.json").write_text(json.dumps({"burned_in_text": {"present": True, "region": "bottom"}}))
    res = run_render(d)
    assert res["duration_sec"] == pytest.approx(3.6, abs=0.15)  # the voice line runs 0.5 s past the clip
    assert res["loudness"]["lufs"] == pytest.approx(-14, abs=1.5)
    assert res["sfx"] == [{"category": "pop", "clip": "pop", "time_sec": 0.5}]
    assert res["music"] is None and res["frame"] == {
        "layout": "bands",
        "background": "#000000",
        "corner_radius_pct": 0.0,
    }
    assert (d / "out/thumb.jpg").stat().st_size > 0
    assert json.loads((d / "out/render.json").read_text(encoding="utf-8")) == res
    assert sorted(p.name for p in (d / "out").iterdir()) == ["final.mp4", "render.json", "thumb.jpg"]


@needs_ffmpeg
def test_subtitles_only_ignores_narration_and_script_extras(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    d = make_job(tmp_path)
    tone(d / "narration/line_0.wav", 1.5)
    (d / "job.json").write_text(json.dumps({"request": {"subtitles_only": True, "narration": {"enabled": True}}}))
    (d / "narration/script.json").write_text(
        json.dumps(
            {
                "lang": "en",
                "hook_title": ["must not be shown"],
                "end_hold_sec": 3,
                "captions": [{"start": 1, "end": 2, "text": "extra text", "kind": "emphasis"}],
            }
        )
    )
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 2, 1.5)]}))

    result = run_render(d)

    assert result["voice"] == [] and result["narration_inputs"] == 0
    assert result["end_hold_sec"] == 0 and result["duration_sec"] == pytest.approx(3, abs=0.15)
    assert result["hook_title"] == [] and result["voiceover"] == "none"
    assert result["loudness"]["lufs"] is not None  # the clip's original audio remains in the mix


@needs_ffmpeg
def test_a_real_render_passes_the_quality_check(tmp_path, monkeypatch):
    """What the render writes and what lss.qa reads must agree: a healthy video has no fault."""
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    d = make_job(tmp_path)
    tone(d / "narration/line_0.wav", 1.5)
    captions = [{"start": 0.0, "end": 1.5, "text": "What a test", "kind": "narration", "line": 0}]
    lines = [{"start": 0.0, "end": 1.5, "text": "What a test"}]
    (d / "narration/script.json").write_text(json.dumps({"lang": "en", "lines": lines, "captions": captions}))
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 0, 1.5)]}))
    res = run_render(d)
    assert {"narration", "dialogue"} <= {x["kind"] for x in res["shown"]}
    report = run_qa(d)
    assert [f for f in report["findings"] if f["severity"] == "fail"] == []
    assert report["result"] in ("passed", "warnings")


@needs_ffmpeg
def test_real_render_with_music_and_rounded_corners(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    (tmp_path / "job-1").mkdir()
    d = make_job(tmp_path / "job-1")
    tone(d / "narration/line_0.wav", 1.0)
    edit = {
        "music": {"bgm": {"calm": "all"}, "volume": 0.4},
        "frame": {"background": "#3366FF", "corner_radius_pct": 8},
    }
    store = ClassStore(tmp_path / "classes", sounds=SoundLibrary(tmp_path / "sounds"))
    store.create({"id": "dogs", "name": "Dogs", "fit": {"description": "Dogs."}, "edit": edit})
    (d / "classify").mkdir()
    (d / "classify/class_snapshot.json").write_text(json.dumps(store.snapshot(store.get("dogs"))))
    script = {"lang": "en", "sfx": [{"time_sec": 0.5, "category": "funny"}], "music": "calm"}
    (d / "narration/script.json").write_text(json.dumps(script))
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 0, 1.0)]}))
    res = run_render(d)
    assert res["music"] == {"category": "calm", "clip": "calm", "volume": 0.4}
    assert res["frame"] == {"layout": "bands", "background": "#3366FF", "corner_radius_pct": 8.0}
    assert res["sfx"][0]["category"] == "funny" and res["sfx"][0]["clip"] in ("boing", "laugh-short")
    assert res["duration_sec"] == pytest.approx(3.0, abs=0.15)
    assert run_render(d)["sfx"] == res["sfx"]  # the same clip on every render


@needs_ffmpeg
def test_real_render_silent_clip_without_subtitles(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    res = run_render(make_job(tmp_path, audio=False))
    assert res["loudness"]["lufs"] is None
    assert res["duration_sec"] == pytest.approx(3, abs=0.15)


@needs_ffmpeg
def test_render_prefers_the_script_dialogue(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    seen = {}

    def spy(cues, *args, **kw):
        seen.update(cues=[dict(c) for c in cues], **kw)
        return build_ass(cues, *args, **kw)

    monkeypatch.setattr("lss.render.stage.build_ass", spy)
    d = make_job(tmp_path)
    script = {
        "lang": "en",
        "dialogue": [{"start": 0.5, "end": 2, "text": "Localized line", "speaker": "man"}],
        "characters": ["cat", "man"],
        "keywords": ["line"],
    }
    (d / "narration/script.json").write_text(json.dumps(script))
    run_render(d)
    assert [(c["text"], c["speaker"]) for c in seen["cues"]] == [("Localized line", "man")]
    assert seen["characters"] == ["cat", "man"] and seen["keywords"] == ["line"]


@needs_ffmpeg
def test_render_keeps_speech_and_hides_wordless_subtitles(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    seen = {}

    def spy(cues, *args, **kw):
        seen.update(cues=[c["text"] for c in cues])
        return build_ass(cues, *args, **kw)

    monkeypatch.setattr("lss.render.stage.build_ass", spy)
    d = make_job(tmp_path)
    lines = [(0.2, 0.9, "Look at that cat"), (1, 1.8, "..."), (2, 2.8, "It sleeps all day")]
    dialogue = [{"start": a, "end": b, "text": t, "speaker": None} for a, b, t in lines]
    (d / "narration/script.json").write_text(json.dumps({"lang": "en", "dialogue": dialogue}))
    # The video shows the first line as burned-in text (the ocr stage's track, in subs/cues.json).
    burned = {"start": 0.0, "end": 1.0, "source_text": "look at that cat", "text": None, "action": "keep",
              "box": [0.2, 0.68, 0.8, 0.72], "frames": []}  # fmt: skip
    cues = {"lang": "en", "source_lang": "en", "cues": [], "burned_in": [burned]}
    (d / "subs/cues.json").write_text(json.dumps(cues))
    result = run_render(d)
    assert result["matched_blocks"][0]["source_text"] == "look at that cat"
    assert seen["cues"] == ["Look at that cat", "It sleeps all day"]


@needs_ffmpeg
def test_render_draws_each_persons_colour(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    seen = []

    def spy(cues, *args, **kw):
        seen.append(build_ass(cues, *args, **kw))
        return seen[-1]

    monkeypatch.setattr("lss.render.stage.build_ass", spy)
    d = make_job(tmp_path)
    dialogue = [
        {"start": 0.2, "end": 1.2, "text": "Look at that", "speaker": None, "person": "P1"},
        {"start": 1.4, "end": 2.8, "text": "I am looking", "speaker": None, "person": "P2"},
    ]
    people = [{"id": "P1", "colour": "#FFFFFF"}, {"id": "P2", "colour": "#69CEFF"}]
    (d / "narration/script.json").write_text(json.dumps({"lang": "en", "dialogue": dialogue, "people": people}))
    shown = run_render(d)["shown"]
    assert [(c["person"], c["colour"]) for c in shown] == [("P1", "#FFFFFF"), ("P2", "#69CEFF")]
    rows = [r for r in seen[0].splitlines() if ",Dialogue,," in r]
    assert "\\1c" not in rows[0] and "\\1c&HFFCE69&" in rows[1]


def test_render_without_a_gpu_is_retryable(tmp_path, monkeypatch):
    def no_gpu(*a, **k):
        raise encoder.GpuUnavailable("no GPU for NVENC")

    monkeypatch.setattr("lss.render.stage._render", no_gpu)
    with pytest.raises(RenderError) as e:
        run_render(tmp_path)
    assert e.value.code == "gpu_unavailable" and e.value.retryable


@needs_ffmpeg
@pytest.mark.parametrize("cut", ["flash", "whip", "freeze"])
def test_real_render_with_effects(tmp_path, monkeypatch, cut):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    (tmp_path / "job-1").mkdir()
    d = make_job(tmp_path / "job-1")
    tone(d / "narration/line_0.wav", 1.0)
    effects = {"cut": cut, "punch_in": {"on": True, "at": "sfx"}, "text": "karaoke", "keywords": "colour_scale",
               "title": "slide", "shake": True}  # fmt: skip
    store = ClassStore(tmp_path / "classes", sounds=SoundLibrary(tmp_path / "sounds"))
    store.create({"id": "dogs", "name": "Dogs", "fit": {"description": "Dogs."}, "edit": {"effects": effects}})
    (d / "classify").mkdir()
    (d / "classify/class_snapshot.json").write_text(json.dumps(store.snapshot(store.get("dogs"))))
    script = {
        "lang": "en",
        "hook_title": ["A test", "pattern"],
        "keywords": ["test"],
        "captions": [
            {"start": 0, "end": 1, "text": "a test line", "kind": "narration"},
            {"start": 1.6, "end": 2.6, "text": "ha", "kind": "reaction"},
        ],  # fmt: skip
        # sound effects are 3 s apart at least: one per render of this 3 s clip
        "sfx": [{"time_sec": 2.0, "category": "surprise"}]
        if cut == "freeze"
        else [{"time_sec": 1.15, "category": "transition"}],
    }
    (d / "narration/script.json").write_text(json.dumps(script))
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 0, 1.0)]}))
    (d / "scene/scene.json").write_text(json.dumps({"cuts": [], "frames": []}))
    res = run_render(d)
    fx = res["effects"]
    assert fx["cut"] == cut and fx["text"] == "karaoke"
    if cut == "freeze":
        assert (fx["freezes"], fx["cuts"], fx["punch_ins"], fx["shakes"]) == ([1.0], [], [2.0], [2.0])
    else:  # the whoosh moved onto the cut at the end of the hook; transitions are not punched in
        assert (fx["cuts"], fx["punch_ins"], res["sfx"][0]["time_sec"]) == ([1.0], [], 1.0)
    assert res["duration_sec"] == pytest.approx(3.0, abs=0.15)
    assert run_render(d)["effects"] == fx  # the same on every render


@needs_ffmpeg
def test_real_render_full_bleed_with_one_text_layer(tmp_path, monkeypatch):
    """frame.layout full_bleed: no headline band, and the texts go through the one schedule after TTS."""
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    monkeypatch.delenv("LSS_GPU_BROKER_URL", raising=False)
    seen = {}

    def spy(cues, *args, **kw):
        seen.update(cues=[dict(c) for c in cues], **kw)
        return build_ass(cues, *args, **kw)

    monkeypatch.setattr("lss.render.stage.build_ass", spy)
    (tmp_path / "job-1").mkdir()
    d = make_job(tmp_path / "job-1")
    store = ClassStore(tmp_path / "classes", sounds=SoundLibrary(tmp_path / "sounds"))
    edit = {"frame": {"layout": "full_bleed"}}
    store.create({"id": "calm", "name": "Calm", "fit": {"description": "Calm."}, "edit": edit})
    (d / "classify").mkdir()
    (d / "classify/class_snapshot.json").write_text(json.dumps(store.snapshot(store.get("calm"))))
    tone(d / "narration/line_0.wav", 1.0)
    script = {
        "lang": "en",
        "hook_title": ["A test pattern", "with a twist"],
        "lines": [{"start": 0.0, "end": 1.5, "text": "Look", "kind": "intro"}],
        "captions": [{"start": 0.0, "end": 1.0, "text": "Look", "kind": "narration", "line": 0}],
        "dialogue": [{"start": 0.4, "end": 1.8, "text": "Somebody speaks here", "speaker": None}],
        "checks": {"joke": "unverified", "fact": "passed"},
    }
    (d / "narration/script.json").write_text(json.dumps(script))
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 0, 1.0)]}))
    res = run_render(d)
    assert seen["title"] == [] and seen["layout"].top == 0 and seen["layout"].video_height == 1920
    (said,) = seen["cues"]
    assert said["start"] >= 1.0  # after our voice, not under it
    assert res["frame"]["layout"] == "full_bleed" and res["checks"] == {"joke": "unverified", "fact": "passed"}
    assert "joke check unverified: it could not run" in res["warnings"]
    assert (d / "out/final.mp4").stat().st_size > 0
