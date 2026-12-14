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
from itertools import pairwise
from pathlib import Path

import pytest

from lss.render import RenderError, encoder, run_render, stretch
from lss.render import ffmpeg as ff
from lss.render.audio import Effect, Voice, duck_expression, fit_tempo, load_sfx, pick_sfx, schedule_voice
from lss.render.service import RenderService, _ffmpeg_ok, make_handler
from lss.render.stage import sfx_dir, split_texts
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


def test_split_texts():
    script = {
        "captions": [
            {"start": 1, "end": 2, "text": "*yes*", "kind": "inner_voice", "speaker": "cat"},
            {"start": 0, "end": 4, "text": "word " * 25},
            {"start": 9, "end": 12, "text": "late"},
        ]
    }
    got = split_texts(script["captions"], "en", 8)
    assert got[0] == {"start": 1, "end": 2, "text": "*yes*", "kind": "inner_voice", "speaker": "cat"}
    long = got[1:]
    assert len(long) > 1 and long[0]["start"] == 0 and long[-1]["end"] == 4
    assert all(a["end"] == b["start"] for a, b in pairwise(long))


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


def test_sfx_library_and_limits(tmp_path):
    for name in ("pop/a.wav", "pop/unlisted.wav", "ding/b.wav"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).touch()
    assert load_sfx(tmp_path) == {}
    (tmp_path / "LICENSES.csv").write_text("file,license,source\npop/a.wav,CC0-1.0,x\nding/b.wav,,x\n../e.wav,CC0,x\n")
    lib = load_sfx(tmp_path)
    assert lib == {"pop": [tmp_path / "pop/a.wav"]}
    wanted = [{"time_sec": t, "tag": "pop"} for t in (1, 2, 5, 99)] + [{"time_sec": 8, "tag": "nope"}]
    got, warnings = pick_sfx(wanted, lib, 20)
    assert [e.time for e in got] == [1, 5]
    assert len(warnings) == 3


def test_bundled_sfx_are_all_licensed():
    root = sfx_dir()
    listed = {p for files in load_sfx(root).values() for p in files}
    assert listed and listed == set(root.glob("*/*.wav"))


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


def test_mix_graph_without_audio_or_voice():
    assert ff.mix_graph(3, has_audio=False).startswith("anullsrc")
    assert "eval=frame" not in ff.mix_graph(3, has_audio=True)


def test_video_filter():
    vf = ff.video_filter(Fraction(30000, 1001), 1.5, "subs.ass", Layout(top=250, bottom=90))
    assert vf.startswith("fps=30000/1001,scale=1080:1920")
    assert "crop=1080:1580,pad=1080:1920:0:250:black" in vf
    assert vf.index("tpad=stop_mode=clone:stop_duration=1.500") < vf.index("ass=subs.ass")  # subtitles stay live
    assert "tpad" not in ff.video_filter(Fraction(30), 0, "subs.ass", Layout())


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
        "sfx": [{"time_sec": 0.5, "tag": "pop"}],
    }
    (d / "narration/script.json").write_text(json.dumps(script))
    (d / "narration/narration.json").write_text(json.dumps({"lang": "en", "lines": [line(0, 2, 1.5)]}))
    (d / "scene/scene.json").write_text(json.dumps({"burned_in_text": {"present": True, "region": "bottom"}}))
    res = run_render(d)
    assert res["duration_sec"] == pytest.approx(3.6, abs=0.15)  # the voice line runs 0.5 s past the clip
    assert res["loudness"]["lufs"] == pytest.approx(-14, abs=1.5)
    assert res["sfx"] == [{"tag": "pop", "time_sec": 0.5}]
    assert (d / "out/thumb.jpg").stat().st_size > 0
    assert json.loads((d / "out/render.json").read_text(encoding="utf-8")) == res
    assert sorted(p.name for p in (d / "out").iterdir()) == ["final.mp4", "render.json", "thumb.jpg"]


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
def test_render_hides_repeated_and_wordless_subtitles(tmp_path, monkeypatch):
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
    block = {"text": "look at that cat", "y": 0.7, "region": "bottom", "top": 0.68, "bottom": 0.72, "seen_at": [0.5]}
    scene = {"frames": [{"t": 0.5}], "burned_in_text": {"present": True, "region": "bottom", "blocks": [block]}}
    (d / "scene/scene.json").write_text(json.dumps(scene))
    assert run_render(d)["repeated_subtitles"] == ["Look at that cat"]
    assert seen["cues"] == ["It sleeps all day"]


def test_render_without_a_gpu_is_retryable(tmp_path, monkeypatch):
    def no_gpu(*a, **k):
        raise encoder.GpuUnavailable("no GPU for NVENC")

    monkeypatch.setattr("lss.render.stage._render", no_gpu)
    with pytest.raises(RenderError) as e:
        run_render(tmp_path)
    assert e.value.code == "gpu_unavailable" and e.value.retryable
