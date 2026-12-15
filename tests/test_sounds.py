"""Sound library: categories, uploads (checked and converted with ffmpeg), delete rules, HTTP routes, class choices."""

import http.client
import json
import shutil
import subprocess
import threading
import wave
from pathlib import Path

import pytest
from pydantic import ValidationError

from lss.classes import ClassError, ClassStore, Sound
from lss.orchestrator.http import make_server
from lss.sounds.library import MAX_CLIPS, SoundError, SoundLibrary, slug
from lss.sounds.media import LIMITS, UploadError, convert, sniff
from lss.sounds.routes import SoundRoutes, render_options

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
FIT = {"description": "Dogs."}


@pytest.fixture
def lib(tmp_path):
    return SoundLibrary(tmp_path / "sounds", clock=lambda: 50.0)


@pytest.fixture
def classes(tmp_path, lib):
    return ClassStore(tmp_path / "classes", sounds=lib, clock=lambda: 100.0)


def make_audio(path: Path, seconds: float, *args: str) -> Path:
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=f=440:d={seconds}", *args, str(path)]
    subprocess.run(cmd, check=True)
    return path


def wav_info(path: Path) -> tuple[int, int]:
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels()


# --- library -----------------------------------------------------------------------------------------------------


def test_built_in_categories(lib):
    sfx = {c["id"]: [x["id"] for x in c["clips"]] for c in lib.categories("sfx")}
    assert sfx == {
        "surprise": ["record-scratch"],
        "funny": ["boing", "laugh-short"],
        "focus": ["ding"],
        "pop": ["pop"],
        "transition": ["whoosh"],
    }
    bgm = lib.categories("bgm")
    assert [c["id"] for c in bgm] == ["upbeat", "calm", "suspense"]
    clip = bgm[0]["clips"][0]
    assert clip["builtin"] and 10 < clip["duration_sec"] < 30 and len(clip["sha256"]) == 64
    assert all(c["builtin"] and c["description"] for c in bgm)
    with pytest.raises(SoundError, match="kind"):
        lib.categories("video")


def test_categories_are_added_changed_and_checked(lib):
    made = lib.add_category("sfx", {"id": "cute", "name": "Cute", "description": "Something sweet happens."})
    assert made == {"id": "cute", "kind": "sfx", "name": "Cute", "description": "Something sweet happens.",
                    "builtin": False, "clips": []}  # fmt: skip
    assert lib.patch_category("sfx", "cute", {"description": "Aww."})["description"] == "Aww."
    for body in ({"id": "../x", "name": "x", "description": "x"}, {"id": "cute2", "name": "x", "description": ""},
                 {"id": "cute3", "name": "x", "description": "x" * 301}, {"id": "ab", "name": "x", "description": "x",
                 "extra": 1}):  # fmt: skip
        with pytest.raises(ValidationError):
            lib.add_category("sfx", body)
    with pytest.raises(SoundError, match="exists"):
        lib.add_category("sfx", {"id": "funny", "name": "x", "description": "x"})
    with pytest.raises(SoundError, match="reserved"):
        lib.add_category("sfx", {"id": "clips", "name": "x", "description": "x"})
    with pytest.raises(SoundError) as e:
        lib.patch_category("sfx", "funny", {"name": "Fun"})
    assert e.value.code == "builtin"
    assert "cute" not in [c["id"] for c in lib.categories("bgm")]  # each kind has its own


def test_slug_from_any_name():
    assert slug("Big Boing!", set()) == "big-boing"
    assert slug("../../etc/passwd", set()) == "etc-passwd"
    assert slug("ねこ", set()) == "clip" and slug("ねこ", {"clip"}) == "clip-2"
    assert slug("clips", set()) == "clip"
    assert slug("x", set()) == "clip"  # too short for an id


def test_sniff():
    assert sniff(b"RIFF\x00\x00\x00\x00WAVEfmt ") == "wav"
    assert sniff(b"ID3\x04") == "mp3" and sniff(b"\xff\xfb\x90\x00") == "mp3"
    assert sniff(b"OggS\x00") == "ogg" and sniff(b"fLaC\x00") == "flac"
    assert sniff(b"\x00\x00\x00\x20ftypM4A \x00\x00") == "m4a"
    for other in (b"#EXTM3U\n", b"ffconcat version 1.0", b"\x89PNG\r\n\x1a\n", b"\x00\x00\x00\x20ftypqt  ", b""):
        assert sniff(other) is None


# --- uploads -----------------------------------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["wav", "mp3", "flac", "ogg", "m4a"])
def test_accepted_formats_become_48k_stereo_wav(tmp_path, ext):
    extra = {"ogg": ["-c:a", "libopus"], "m4a": ["-c:a", "aac"]}.get(ext, [])
    src = make_audio(tmp_path / f"in.{ext}", 1.0, *extra)
    out = tmp_path / "out.wav"
    assert convert(src, out, "sfx") == pytest.approx(1.0, abs=0.08)
    assert wav_info(out) == (48000, 2)


@needs_ffmpeg
def test_sfx_are_peak_normalised_and_bgm_loudness_normalised(tmp_path):
    quiet = make_audio(tmp_path / "q.wav", 2.0, "-af", "volume=-10dB")  # peak about -28 dBFS
    convert(quiet, tmp_path / "s.wav", "sfx")
    log = subprocess.run(["ffmpeg", "-i", str(tmp_path / "s.wav"), "-af", "volumedetect", "-f", "null", "-"],
                         capture_output=True, text=True).stderr  # fmt: skip
    assert -2.0 < float(log.split("max_volume:")[1].split("dB")[0]) <= -0.5
    convert(quiet, tmp_path / "b.wav", "bgm")
    log = subprocess.run(["ffmpeg", "-i", str(tmp_path / "b.wav"), "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr  # fmt: skip
    assert float(log.rsplit("I:", 1)[1].split("LUFS")[0]) == pytest.approx(-20, abs=1.5)


@needs_ffmpeg
def test_uploads_that_are_refused(tmp_path):
    (tmp_path / "text.wav").write_text("hello, this is not a sound")
    (tmp_path / "list.m3u8").write_text("#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n")
    (tmp_path / "concat.txt").write_text("ffconcat version 1.0\nfile /etc/passwd\n")
    for name in ("text.wav", "list.m3u8", "concat.txt"):
        with pytest.raises(UploadError, match="only wav"):
            convert(tmp_path / name, tmp_path / "o.wav", "sfx")
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"RIFF\x24\x00\x00\x00WAVEjunkjunkjunk")
    with pytest.raises(UploadError, match="not a readable wav"):
        convert(broken, tmp_path / "o.wav", "sfx")
    with pytest.raises(UploadError, match="at most 6 s"):
        convert(make_audio(tmp_path / "long.wav", 7.0), tmp_path / "o.wav", "sfx")
    with pytest.raises(UploadError, match="silent"):
        convert(make_audio(tmp_path / "s.wav", 1.0, "-af", "volume=0"), tmp_path / "o.wav", "sfx")
    video = tmp_path / "v.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=d=1:s=64x64", "-f", "lavfi", "-i",
                    "sine=d=1", "-f", "mp4", str(video)], check=True)  # fmt: skip
    with pytest.raises(UploadError, match="has a video"):
        convert(video, tmp_path / "o.wav", "sfx")
    big = tmp_path / "big.wav"
    big.write_bytes(b"RIFF" + b"\x00" * (LIMITS["sfx"].max_bytes + 1))
    with pytest.raises(UploadError, match="at most 2 MB"):
        convert(big, tmp_path / "o.wav", "sfx")
    assert not (tmp_path / "o.wav").exists()


@needs_ffmpeg
def test_clips_are_added_and_deleted(tmp_path, lib):
    wav = tmp_path / "x.wav"
    convert(make_audio(tmp_path / "in.wav", 1.0), wav, "sfx")
    clip = lib.add_clip("sfx", "funny", "My Boing", wav)
    assert clip["id"] == "my-boing" and not clip["builtin"] and clip["category"] == "funny" and not wav.exists()
    assert (lib.dir / "sfx/funny/my-boing.wav").is_file()
    assert [c["id"] for c in lib.category("sfx", "funny")["clips"]] == ["boing", "laugh-short", "my-boing"]
    assert json.loads((lib.dir / "library.json").read_text())["clips"][0]["sha256"] == clip["sha256"]
    with pytest.raises(SoundError, match="classes use") as e:
        lib.delete_clip("sfx", "funny", "my-boing", lambda *a: ["dogs"])
    assert e.value.classes == ["dogs"]
    lib.delete_clip("sfx", "funny", "my-boing", lambda *a: [])
    assert not (lib.dir / "sfx/funny/my-boing.wav").exists()
    with pytest.raises(SoundError) as e:
        lib.delete_clip("sfx", "funny", "boing", lambda *a: [])
    assert e.value.code == "builtin"
    assert (lib.builtin_dir / "sfx/funny/boing.wav").is_file()


def test_clip_limit(tmp_path, lib, monkeypatch):
    monkeypatch.setattr("lss.sounds.library.MAX_CLIPS", 2)
    with pytest.raises(SoundError, match="at most 2 clips"):
        lib.add_clip("sfx", "funny", "third", tmp_path / "never-read.wav")
    assert MAX_CLIPS == 30


# --- classes -----------------------------------------------------------------------------------------------------


def test_old_sfx_tags_become_categories():
    assert Sound.model_validate({"sfx_tags": ["boing", "ding", "laugh-short"]}).sfx == {
        "funny": ["boing", "laugh-short"],
        "focus": ["ding"],
    }
    assert Sound.model_validate({"sfx": {"pop": "all"}, "sfx_tags": ["ding"]}).sfx == {"focus": ["ding"]}
    with pytest.raises(ValidationError):
        Sound.model_validate({"sfx_tags": ["explosion"]})
    with pytest.raises(ValidationError):
        Sound.model_validate({"sfx": {"../x": "all"}})
    with pytest.raises(ValidationError):
        Sound.model_validate({"sfx": {"pop": "some"}})


def test_snapshot_records_the_clips(classes, lib):
    lib.add_category("bgm", {"id": "chill", "name": "Chill", "description": "Lo-fi."})
    classes.create({"id": "dogs", "name": "Dogs", "fit": FIT, "edit": {"music": {"bgm": {"calm": "all"}}}})
    snap = classes.snapshot(classes.get("dogs"))
    sounds = snap["sounds"]
    assert set(sounds["sfx"]) == {"surprise", "funny", "focus", "pop", "transition"}  # no choice: every category
    assert "sfx" not in snap["effective"]["sound"]
    assert list(sounds["bgm"]) == ["calm"] and sounds["warnings"] == []
    (entry,) = sounds["bgm"]["calm"]["clips"]
    assert entry == {"id": "calm", "sha256": entry["sha256"], "builtin": True, "file": "bgm/calm/calm.wav"}
    cats = classes.snapshot(classes.get("cats"))["sounds"]
    assert cats["bgm"] == {} and len(cats["sfx"]) == 5  # cats: no music unless switched on


def test_a_category_without_clips_is_not_offered(classes, lib):
    lib.add_category("sfx", {"id": "cute", "name": "Cute", "description": "Aww."})
    classes.create({"id": "dogs", "name": "Dogs", "fit": FIT})
    assert "cute" not in classes.snapshot(classes.get("dogs"))["sounds"]["sfx"]


def test_classes_may_only_name_sounds_that_exist(classes):
    with pytest.raises(ClassError, match="'nope' is not in the library") as e:
        classes.create({"id": "dogs", "name": "Dogs", "fit": FIT, "edit": {"sound": {"sfx": {"nope": "all"}}}})
    assert e.value.code == "invalid"
    classes.create({"id": "dogs", "name": "Dogs", "fit": FIT})
    with pytest.raises(ClassError, match="funny/nope"):
        classes.patch("dogs", {"edit": {"sound": {"sfx": {"funny": ["nope"]}}}})


def test_proposed_classes_are_not_candidates(classes):
    classes.create({"id": "dogs", "name": "Dogs", "fit": FIT, "status": "proposed"})
    assert [c.id for c in classes.candidates()] == ["cats"]
    assert classes.patch("dogs", {"status": "draft"}).status == "draft"


# --- HTTP --------------------------------------------------------------------------------------------------------


@pytest.fixture
def api(classes, lib):
    routes = SoundRoutes(lib, classes)

    def route(method, path, body):
        return routes.route(method, path, body) or (404, {"error": {"code": "not_found"}})

    server = make_server("test", route, "127.0.0.1", 0, raw=routes.upload_target)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, *, raw=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
        hdrs = dict(headers or {})
        data = raw
        if body is not None:
            data, hdrs["Content-Type"] = json.dumps(body).encode(), "application/json"
        elif raw is not None:
            hdrs.setdefault("Content-Type", "application/octet-stream")
        conn.request(method, path, body=data, headers=hdrs)
        r = conn.getresponse()
        payload = r.read()
        kind = r.getheader("Content-Type") or ""
        return r.status, json.loads(payload) if "json" in kind else payload

    yield call
    server.shutdown()
    server.server_close()


def test_http_lists_and_manages_categories(api, classes):
    status, both = api("GET", "/sounds")
    assert status == 200 and set(both) == {"sfx", "bgm"}
    assert set(api("GET", "/sounds?kind=bgm")[1]) == {"bgm"}
    assert api("GET", "/sounds?kind=video")[0] == 400
    assert api("POST", "/sounds/sfx/categories", {"id": "cute", "name": "Cute", "description": "Aww."})[0] == 201
    assert api("POST", "/sounds/sfx/categories", {"id": "cute", "name": "Cute", "description": "Aww."})[0] == 409
    assert api("PATCH", "/sounds/sfx/categories/cute", {"name": "Cuter"})[1]["name"] == "Cuter"
    classes.create({"id": "dogs", "name": "Dogs", "fit": FIT, "edit": {"sound": {"sfx": {"cute": "all"}}}})
    status, err = api("DELETE", "/sounds/sfx/categories/cute")
    assert status == 409 and err["error"]["code"] == "sound_in_use" and err["error"]["classes"] == ["dogs"]
    classes.patch("dogs", {"edit": {"sound": {"sfx": None}}})
    assert api("DELETE", "/sounds/sfx/categories/cute") == (200, {"deleted": "cute", "kind": "sfx"})
    assert api("DELETE", "/sounds/sfx/categories/funny")[0] == 409  # built in
    assert api("DELETE", "/sounds/sfx/categories/nope")[0] == 404
    assert api("GET", "/sounds/sfx/../../etc/clips")[0] == 404


@needs_ffmpeg
def test_http_upload_play_and_delete(api, tmp_path, lib):
    data = make_audio(tmp_path / "in.mp3", 1.0).read_bytes()
    status, clip = api("POST", "/sounds/sfx/funny/clips?name=Squeak%20toy", raw=data)
    assert status == 201 and clip["id"] == "squeak-toy" and clip["duration_sec"] == pytest.approx(1.0, abs=0.08)
    assert list((lib.dir / ".incoming").iterdir()) == []  # nothing of the upload is kept
    status, wav = api("GET", "/sounds/sfx/funny/clips/squeak-toy.wav", headers={"Range": "bytes=0-11"})
    assert status == 206 and wav == b"RIFF" + wav[4:8] + b"WAVE"
    assert api("GET", "/sounds/sfx/funny/clips/boing.wav")[0] == 200  # built-ins play too
    assert api("DELETE", "/sounds/sfx/funny/clips/squeak-toy")[0] == 200
    assert api("GET", "/sounds/sfx/funny/clips/squeak-toy.wav")[0] == 404


def test_http_refuses_bad_uploads(api, lib):
    status, err = api("POST", "/sounds/sfx/funny/clips?name=x", raw=b"<html>not audio</html>")
    assert status == 415 and "only wav" in err["error"]["message"]
    too_big = {"Content-Type": "application/octet-stream", "Content-Length": str(LIMITS["sfx"].max_bytes + 1)}
    assert api("POST", "/sounds/sfx/funny/clips", headers=too_big)[0] == 413  # refused before the body is read
    assert api("POST", "/sounds/sfx/funny/clips", {"file": "x"})[0] == 415  # JSON instead of the file
    assert api("POST", "/sounds/sfx/nope/clips", raw=b"RIFF")[0] == 404
    assert api("POST", "/sounds/sfx/categories", raw=b"RIFF")[0] == 415  # only upload paths take files
    assert list((lib.dir / ".incoming").iterdir()) == []


def test_render_options(api):
    status, options = api("GET", "/render/options")
    assert status == 200 and options == json.loads(json.dumps(render_options()))
    assert options["fonts"] == ["Noto Sans CJK JP", "Noto Serif CJK JP"]
    assert options["voice_references"] == ["bubbly", "cute"]
    limits = options["limits"]
    assert limits["frame"]["corner_radius_pct"] == {"min": 0, "max": 50}
    assert limits["music"]["volume"] == {"min": 0, "max": 1}
    assert limits["uploads"]["bgm"]["max_sec"] == 240 and limits["uploads"]["sfx"]["max_bytes"] == 2 * 1024**2
