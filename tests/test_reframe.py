"""Reframe stage: path choice, placement, device fallback, service, CLI. No GPU, models or ML packages needed."""

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from lss.cli import main
from lss.config import Config, default_config_for
from lss.gpus import DetectedGpu
from lss.reframe import engine, runner
from lss.reframe.core import clip_range, mode_for, parse_probe, trajectory_summary
from lss.reframe.devices import CPU, Candidate, candidates_for
from lss.reframe.engine import InputError
from lss.reframe.service import ReframeService, make_handler

ROOT = Path(__file__).resolve().parents[1]
U = [f"GPU-00000000-0000-0000-0000-00000000000{i}" for i in range(3)]
GPU2 = Candidate("gpu2", "cuda", U[2])
GPU0 = Candidate("gpu0", "cuda", U[0])


def three_gpus() -> dict:
    return default_config_for([DetectedGpu(i, U[i], f"gpu{i}", mem) for i, mem in enumerate((12288, 11264, 11264))])


# --- which path a source takes ----------------------------------------------


@pytest.mark.parametrize(
    ("size", "mode"),
    [
        ((1080, 1920), "trim"),
        ((720, 1280), "trim"),
        ((1080, 2340), "trim"),
        ((1080, 1080), "pad"),
        ((1080, 1350), "pad"),
        ((1920, 1080), "track"),
        ((1440, 1080), "track"),
    ],
)
def test_mode_for(size, mode):
    assert mode_for(*size) == mode


def test_probe_applies_rotation_and_ignores_cover_art():
    data = {
        "streams": [
            {"codec_type": "video", "width": 600, "height": 600, "disposition": {"attached_pic": 1}},
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "30000/1001",
                "side_data_list": [{"rotation": -90}],
            },
            {"codec_type": "audio"},
        ],
        "format": {"duration": "12.5"},
    }
    meta = parse_probe(data)
    assert (meta["width"], meta["height"]) == (1080, 1920)  # a phone video: vertical, not landscape
    assert meta["fps"] == pytest.approx(29.97) and meta["duration_sec"] == 12.5 and meta["has_audio"]


@pytest.mark.parametrize("data", [{"streams": [{"codec_type": "audio"}]}, {}])
def test_probe_without_video_is_rejected(data):
    with pytest.raises(ValueError, match="no video"):
        parse_probe(data)


def test_clip_range():
    assert clip_range(None, None, 20.0) == (0.0, 20.0, True)
    assert clip_range(0, 20.3, 20.0) == (0.0, 20.0, True)  # within the rounding tolerance
    assert clip_range(0, 17.647, 17.648) == (0.0, 17.648, True)  # the caller's duration has one digit less
    assert clip_range(0, 17.5, 17.648) == (0.0, 17.5, False)
    assert clip_range(5, 12.5, 20.0) == (5.0, 12.5, False)
    for bad in [(5, 5), (-1, 3), (21, 25), (0, 30), (float("nan"), 3)]:
        with pytest.raises(ValueError):
            clip_range(*bad, 20.0)


def test_trajectory_summary():
    xs = [10, 10, 13, 16, None, None, None, None]
    ranges = [{"start": 0.0, "end": 1.0, "layout": "track"}, {"start": 1.0, "end": 2.0, "layout": "general"}]
    out = trajectory_summary(xs, ranges, 606, 1080, 1920, 4.0)
    assert out["scenes"][0] == {
        "start": 0.0,
        "end": 1.0,
        "layout": "track",
        "x_min": 10,
        "x_max": 16,
        "travel_px": 6,
    }
    assert out["scenes"][1] == {"start": 1.0, "end": 2.0, "layout": "general"}
    assert out["keyframes"] == [[0.0, 10], [0.5, 13], [0.75, 16], [1.0, None]]
    assert out["keyframes_thinned"] is False


def test_trajectory_keyframes_are_bounded():
    out = trajectory_summary(list(range(5000)), [], 606, 1080, 1920, 30.0)
    assert len(out["keyframes"]) <= 200 and out["keyframes_thinned"] is True


# --- placement --------------------------------------------------------------


def test_default_placement_is_the_asr_list():
    cfg = Config.model_validate(three_gpus())
    assert cfg.placement.reframe == cfg.placement.asr == ["gpu2", "gpu0", "gpu1", "cpu"]


def test_config_without_reframe_follows_asr_and_yolo_is_off():
    data = three_gpus()
    del data["placement"]["reframe"]
    data["placement"]["asr"] = ["gpu1", "cpu"]
    cfg = Config.model_validate(data)
    assert cfg.placement.reframe == ["gpu1", "cpu"]
    assert cfg.reframe.yolo is False


def test_unknown_gpu_in_reframe_placement_rejected():
    data = three_gpus()
    data["placement"]["reframe"] = ["gpu9", "cpu"]
    with pytest.raises(ValueError, match=r"unknown GPU 'gpu9' in placement\.reframe"):
        Config.model_validate(data)


def test_candidates():
    data = three_gpus()
    data["placement"]["reframe"] = ["gpu2", "gpu0"]
    assert candidates_for(Config.model_validate(data)) == [GPU2, GPU0]  # no CPU unless allowed
    cfg = Config.model_validate({**data, "allow_cpu_fallback": True})
    assert candidates_for(cfg) == [GPU2, GPU0, CPU]  # then CPU is the last resort
    assert candidates_for(cfg, "gpu0") == [GPU0]
    assert candidates_for(cfg, "cpu") == candidates_for(None) == [CPU]
    with pytest.raises(ValueError, match="unknown device"):
        candidates_for(cfg, "gpu7")
    with pytest.raises(ValueError, match="needs a config"):
        candidates_for(None, "gpu0")


def test_child_env_pins_one_gpu_by_uuid():
    env = GPU2.child_env({"CUDA_VISIBLE_DEVICES": "0,1,2"})
    assert env["CUDA_VISIBLE_DEVICES"] == U[2]
    assert (env["TRANSNETV2_DEVICE"], env["FFMPEG_ENCODER"], env["GPU_DECODE"]) == ("cuda", "auto", "1")
    env = CPU.child_env({"CUDA_VISIBLE_DEVICES": U[0], "FFMPEG_ENCODER": "nvenc"})
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert (env["TRANSNETV2_DEVICE"], env["FFMPEG_ENCODER"], env["GPU_DECODE"]) == ("cpu", "x264", "0")


# --- runner: fallback -------------------------------------------------------


def fake_spawn(fail=(), calls=None):
    """Worker stand-in: devices whose UUID is in `fail` raise, others write the clip."""

    def spawn(request, env):
        if calls is not None:
            calls.append((request, env))
        if env["CUDA_VISIBLE_DEVICES"] in fail:
            raise runner.WorkerError("worker exited 1: CUDA out of memory")
        Path(request["output"]).write_bytes(b"clip")
        return {"mode": "track", "encoder": "libx264", "timings": {"cut_sec": 1.0}, "warnings": []}

    return spawn


def test_runner_uses_first_device_and_cleans_up(tmp_path):
    calls = []
    out = runner.run_reframe(
        "in.mp4", tmp_path / "clip.mp4", [GPU2, CPU], start=1, end=2, work_root=tmp_path, spawn=fake_spawn(calls=calls)
    )
    assert (out["device"], out["device_uuid"]) == ("gpu2", U[2])
    assert [a["device"] for a in out["attempts"]] == ["gpu2"]
    request, env = calls[0]
    assert (request["start"], request["end"], request["device"]) == (1, 2, "cuda")
    assert env["TMPDIR"] == request["work_dir"] and Path(request["work_dir"]).parent == tmp_path
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"]  # no work folder or partial file left


def test_runner_falls_back_in_order_then_cpu(tmp_path):
    out = runner.run_reframe(
        "in.mp4", tmp_path / "clip.mp4", [GPU2, GPU0, CPU], spawn=fake_spawn(fail={U[0], U[2]}), work_root=tmp_path
    )
    assert out["device"] == "cpu" and out["device_uuid"] is None
    assert [(a["device"], a["ok"]) for a in out["attempts"]] == [("gpu2", False), ("gpu0", False), ("cpu", True)]
    assert "out of memory" in out["attempts"][0]["error"]
    assert out["timings"]["cut_sec"] == 1.0 and "total_sec" in out["timings"]


def test_runner_failure_everywhere_keeps_the_previous_clip(tmp_path):
    (tmp_path / "clip.mp4").write_bytes(b"old")
    with pytest.raises(runner.ReframeError, match="every device") as e:
        runner.run_reframe("in.mp4", tmp_path / "clip.mp4", [CPU], spawn=fake_spawn(fail={""}), work_root=tmp_path)
    assert e.value.attempts[0]["ok"] is False
    assert (tmp_path / "clip.mp4").read_bytes() == b"old"


def test_gemini_and_yolo_are_off_in_the_worker_whatever_the_environment(tmp_path):
    calls = []
    env = {"SCREENCAST_LAYOUT": "1", "SPLIT_LAYOUT": "1", "LSS_REFRAME_YOLO": "1"}
    runner.run_reframe("in.mp4", tmp_path / "c.mp4", [CPU], spawn=fake_spawn(calls=calls), env=env)
    runner.run_reframe("in.mp4", tmp_path / "c.mp4", [CPU], spawn=fake_spawn(calls=calls), env=env, yolo=True)
    assert [c[1]["SCREENCAST_LAYOUT"] + c[1]["SPLIT_LAYOUT"] for c in calls] == ["00", "00"]
    assert [c[1]["LSS_REFRAME_YOLO"] for c in calls] == ["0", "1"]


def test_bad_input_stops_without_trying_other_devices(tmp_path):
    """Real worker process: a file that is not a video fails the same way everywhere."""
    if not HAVE_FFMPEG:
        pytest.skip("needs ffprobe")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(InputError, match="not a readable video"):
        runner.run_reframe(bad, tmp_path / "clip.mp4", [CPU, CPU], work_root=tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["bad.mp4"]


def test_free_memory_comes_from_torch_not_nvidia_smi(monkeypatch):
    """The container has no nvidia-smi; torch only sees the pinned card."""

    def mem_get_info():
        return 8123 * 2**20, 11264 * 2**20

    cuda = SimpleNamespace(mem_get_info=mem_get_info)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert engine._pinned_free_mb() == 8123

    def broken():
        raise RuntimeError("no CUDA")

    cuda.mem_get_info = broken
    assert engine._pinned_free_mb() is None


# --- service ----------------------------------------------------------------


def make_service(tmp_path, cfg=None, **run_kw):
    (tmp_path / "job1" / "src").mkdir(parents=True)
    (tmp_path / "job1" / "src" / "video.mp4").write_bytes(b"x")
    calls = []

    def run(media, output, candidates, **kw):
        calls.append((media, candidates, kw))
        if "error" in run_kw:
            raise run_kw["error"]
        return runner.run_reframe(media, output, candidates, spawn=fake_spawn(), **kw)

    return ReframeService(tmp_path, cfg, run=run), calls


def test_service_writes_clip_and_record(tmp_path):
    svc, calls = make_service(tmp_path, Config.model_validate(three_gpus()))
    stale = tmp_path / "job1" / "reframe" / ".work-old"
    stale.mkdir(parents=True)
    status, body = svc.reframe({"job_id": "job1", "start": 1.5, "end": 4})
    assert status == 200 and body["device"] == "gpu2"
    assert body["files"] == {"clip": "job1/reframe/clip.mp4", "record": "job1/reframe/reframe.json"}
    assert body["input"] == "job1/src/video.mp4"
    assert json.loads((tmp_path / body["files"]["record"]).read_text()) == body
    assert (tmp_path / body["files"]["clip"]).is_file() and not stale.exists()
    assert calls[0][2] == {
        "start": 1.5,
        "end": 4.0,
        "yolo": False,
        "work_root": (tmp_path / "job1" / "reframe").resolve(),
    }


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        (None, 400, "bad_request"),
        ({}, 400, "bad_request"),
        ({"job_id": "../x"}, 400, "bad_request"),
        ({"job_id": "job1", "start": -1}, 400, "bad_request"),
        ({"job_id": "job1", "start": "1"}, 400, "bad_request"),
        ({"job_id": "job1", "start": True}, 400, "bad_request"),
        ({"job_id": "job1", "end": float("inf")}, 400, "bad_request"),
        ({"job_id": "job1", "start": 5, "end": 5}, 400, "bad_request"),
        ({"job_id": "job1", "path": "/etc/passwd"}, 400, "bad_request"),
        ({"job_id": "job1", "device": "gpu 0; ls"}, 400, "bad_request"),
        ({"job_id": "job1", "device": "gpu9"}, 422, "bad_device"),
        ({"job_id": "nope"}, 404, "input_not_found"),
    ],
)
def test_service_rejects_bad_requests(tmp_path, body, status, code):
    svc, calls = make_service(tmp_path)
    got, out = svc.reframe(body)
    assert (got, out["error"]["code"]) == (status, code)
    assert calls == []


def test_service_ignores_a_video_symlink_that_leaves_the_job(tmp_path):
    svc, _ = make_service(tmp_path / "jobs")
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"x")
    video = tmp_path / "jobs" / "job1" / "src" / "video.mp4"
    video.unlink()
    video.symlink_to(secret)
    assert svc.reframe({"job_id": "job1"})[0] == 404


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (InputError("range 5..99 s is outside the video"), 422, "bad_input"),
        (runner.ReframeError("failed everywhere", [{"device": "cpu"}]), 503, "reframe_failed"),
        (OSError("disk full"), 500, "internal"),
    ],
)
def test_service_error_classes_and_recovers(tmp_path, error, status, code):
    svc, _ = make_service(tmp_path, error=error)
    for _ in range(2):  # the second call proves the lock was released
        got, out = svc.reframe({"job_id": "job1"})
        assert (got, out["error"]["code"]) == (status, code)


def test_service_busy(tmp_path):
    svc, _ = make_service(tmp_path)
    with svc._lock:
        status, out = svc.reframe({"job_id": "job1"})
    assert (status, out["error"]["code"]) == (503, "busy")


def test_http_api(tmp_path, monkeypatch):
    monkeypatch.setattr("lss.reframe.service.cuda_device_count", lambda: 0)
    svc, _ = make_service(tmp_path)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        health = json.load(urllib.request.urlopen(f"{base}/health"))
        assert health["devices"] == ["cpu"] and health["yolo_enabled"] is False
        assert set(health["models"]) == {"mediapipe_face", "transnetv2"}
        req = urllib.request.Request(f"{base}/reframe", data=b'{"job_id": "job1"}')
        assert json.load(urllib.request.urlopen(req))["device"] == "cpu"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(f"{base}/reframe", data=b"{nope"))
        assert e.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()


def test_compose_service_is_hardened_and_internal():
    svc = yaml.safe_load((ROOT / "compose" / "compose.yaml").read_text(encoding="utf-8"))["services"]["reframe"]
    assert svc["networks"] == ["lss-internal"] and "ports" not in svc
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"]
    assert svc["security_opt"] == ["no-new-privileges:true"]
    assert svc["build"]["args"]["WITH_YOLO"].endswith(":-0}")  # AGPL code stays out of the default image


# --- real ffmpeg on small synthetic clips -----------------------------------

HAVE_FFMPEG = all(
    subprocess.run(["which", tool], capture_output=True).returncode == 0 for tool in ("ffmpeg", "ffprobe")
)
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg")


def synth(path, size, seconds=2, source="testsrc2"):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"{source}=s={size}:r=15:d={seconds}"]
    cmd += ["-f", "lavfi", "-i", f"sine=d={seconds}", "-c:v", "libx264", "-preset", "ultrafast"]
    subprocess.run([*cmd, "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)], check=True)
    return path


@needs_ffmpeg
def test_vertical_whole_clip_is_untouched(tmp_path):
    src = synth(tmp_path / "v.mp4", "180x320")
    out = runner.run_reframe(src, tmp_path / "clip.mp4", [CPU])
    assert (out["mode"], out["encoder"]) == ("trim", "copy")

    def video_md5(p):
        cmd = ["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:v", "-c", "copy", "-f", "md5", "-"]
        return subprocess.run(cmd, check=True, capture_output=True).stdout

    assert video_md5(src) == video_md5(tmp_path / "clip.mp4")


@needs_ffmpeg
def test_vertical_range_is_trimmed_at_the_same_size(tmp_path):
    out = runner.run_reframe(synth(tmp_path / "v.mp4", "180x320", 3), tmp_path / "clip.mp4", [CPU], start=0.5, end=1.5)
    assert (out["mode"], out["encoder"]) == ("trim", "libx264")
    assert (out["output"]["width"], out["output"]["height"]) == (180, 320)
    assert out["output"]["duration_sec"] == pytest.approx(1.0, abs=0.15) and out["output"]["has_audio"]


@needs_ffmpeg
def test_square_is_padded_to_vertical(tmp_path):
    src = synth(tmp_path / "s.mp4", "240x240", source="smptebars")
    out = runner.run_reframe(src, tmp_path / "clip.mp4", [CPU])
    assert out["mode"] == "pad"
    assert (out["output"]["width"], out["output"]["height"]) == (1080, 1920)


@needs_ffmpeg
def test_range_outside_the_video_is_an_input_error(tmp_path):
    src = synth(tmp_path / "v.mp4", "180x320")
    with pytest.raises(InputError, match="outside the video"):
        runner.run_reframe(src, tmp_path / "clip.mp4", [CPU], start=10, end=12)


@needs_ffmpeg
def test_cli_writes_clip_and_record(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    src = synth(tmp_path / "v.mp4", "180x320")
    assert main(["reframe", str(src), "--start", "0.5", "--end", "1.5", "--out-dir", str(tmp_path / "out")]) == 0
    rec = json.loads((tmp_path / "out" / "v.reframe.json").read_text(encoding="utf-8"))
    assert rec["device"] == "cpu" and (tmp_path / "out" / "v.reframe.mp4").is_file()
    assert "trim on cpu/libx264" in capsys.readouterr().out
    assert main(["reframe", str(src), "--start", "9"]) == 2
    assert main(["reframe", str(tmp_path / "missing.mp4")]) == 2
    assert main(["reframe", str(src), "--device", "gpu0"]) == 2


# --- landscape: the vendored engine (needs the `reframe` extra) --------------

TRACK_SCRIPT = """
import json, sys
from lss.reframe import engine
from lss.reframe.vendor import add_to_path
add_to_path()
import numpy as np
import main as m

def bright_box(frame):  # stand-in for MediaPipe: the "face" is the white square
    ys, xs = np.where(frame.min(axis=2) > 200)
    if not len(xs):
        return []
    box = [int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1]
    return [{"box": box, "score": box[2] * box[3]}]

m.detect_face_candidates = bright_box
out = engine.reframe(sys.argv[1], sys.argv[2], sys.argv[3], start=None, end=None, device="cpu")
print("RESULT " + json.dumps(out))
"""


def run_track(tmp_path, graph):
    for module in ("mediapipe", "scenedetect", "transnetv2_pytorch", "cv2"):
        pytest.importorskip(module)
    src = tmp_path / "l.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", graph, "-pix_fmt", "yuv420p", str(src)]
    subprocess.run(cmd, check=True)
    env = CPU.child_env(runner.vendor_env({**os.environ, "PYTHONPATH": str(ROOT / "src")}, yolo=False))
    args = [sys.executable, "-c", TRACK_SCRIPT, str(src), str(tmp_path / "clip.mp4"), str(tmp_path)]
    proc = subprocess.run(args, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(next(x for x in proc.stdout.splitlines() if x.startswith("RESULT "))[7:])


@needs_ffmpeg
def test_landscape_crop_follows_the_face(tmp_path):
    """A white square drifts to the right at walking pace; the crop must move with it and keep it inside."""
    moving = "color=c=gray:s=1280x720:r=15:d=6[b];color=c=white:s=120x120:r=15:d=6[f];[b][f]overlay=x=400+40*t:y=200"
    out = run_track(tmp_path, moving)
    traj = out["trajectory"]
    assert out["mode"] == "track" and out["output"]["height"] == 1920 and out["output"]["width"] == 1080
    assert [s["layout"] for s in traj["scenes"]] == ["track"]
    assert traj["scenes"][0]["x_max"] - traj["scenes"][0]["x_min"] > 80
    xs = {round(t * 15): x for t, x in traj["keyframes"]}
    x = 0
    for i in range(traj["frames"]):
        x = xs.get(i, x)
        face = 400 + 40 * i / 15 + 60
        assert x <= face <= x + traj["crop_w"], f"face left the crop at frame {i}"


@needs_ffmpeg
def test_landscape_without_a_face_uses_the_blurred_background(tmp_path):
    out = run_track(tmp_path, "color=c=gray:s=1280x720:r=15:d=3")
    assert [s["layout"] for s in out["trajectory"]["scenes"]] == ["general"]
    assert (out["output"]["width"], out["output"]["height"]) == (1080, 1920)
    assert out["detector"]["frames_with_face"] == 0 and out["detector"]["person_fallback"] is None


def test_torch_is_only_needed_for_tracking(monkeypatch, tmp_path):
    """Importing torch takes longer than cutting a vertical clip."""
    from lss.reframe import engine

    size = {"width": 1080, "height": 1920, "fps": 30.0, "duration_sec": 12.0, "codec": "vp9", "has_audio": True}
    asked = []
    nvenc = SimpleNamespace(QUALITY_FAST="fast", nvenc_available=lambda: True)
    monkeypatch.setitem(sys.modules, "ffmpeg_utils", nvenc)
    monkeypatch.setattr(engine, "add_to_path", lambda: None)
    monkeypatch.setattr(engine, "probe", lambda path: size)
    monkeypatch.setattr(engine, "_ffmpeg", lambda args: None)
    monkeypatch.setattr(engine, "_encode", lambda *a, **k: None)
    monkeypatch.setattr(engine, "_require_cuda", lambda: asked.append(True))

    def run(end):
        return engine.reframe("in.mp4", "out.mp4", str(tmp_path), start=0, end=end, device="cuda")["encoder"]

    assert run(12.0) == "copy" and run(8.0) == "h264_nvenc" and not asked
    nvenc.nvenc_available = lambda: False  # then the card itself is checked, as before
    run(8.0)
    assert asked
