import json
import shutil
from collections import namedtuple

import pytest

from lss.cli import main
from lss.fetch import (
    FetchError,
    FetchLimits,
    Metadata,
    classify_error,
    download,
    format_selector,
    orientation_of,
    platform_of,
    preflight,
    probe,
)

MB = 1024 * 1024
Usage = namedtuple("Usage", "total used free")


def yt_info(**over):
    info = {
        "id": "abc123",
        "title": "Sample talk",
        "uploader": "Sample Channel",
        "duration": 600,
        "width": 1920,
        "height": 1080,
        "extractor_key": "Youtube",
        "extractor": "youtube",
        "webpage_url": "https://www.youtube.com/watch?v=abc123",
        "description": "desc",
        "format_id": "137+140",
        "requested_formats": [
            {
                "format_id": "137",
                "vcodec": "avc1",
                "acodec": "none",
                "width": 1920,
                "height": 1080,
                "filesize": 80 * MB,
            },
            {"format_id": "140", "vcodec": "none", "acodec": "mp4a", "filesize_approx": 10 * MB},
        ],
    }
    info.update(over)
    return info


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL: records params, returns a canned info dict or raises."""

    instances: list["FakeYDL"] = []

    def __init__(self, params, info=None, exc=None, payload=b"x" * 1024):
        self.params = params
        self.info, self.exc, self.payload = info, exc, payload
        FakeYDL.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=True):
        if self.exc:
            raise self.exc
        info = dict(self.info)
        if download:
            path = self.params["outtmpl"]["default"].replace("%(ext)s", "mp4")
            with open(path, "wb") as f:
                f.write(self.payload)
            for hook in self.params.get("progress_hooks", []):
                hook({"status": "downloading", "downloaded_bytes": len(self.payload)})
            info["requested_downloads"] = [{"filepath": path}]
        return info


def factory(**kw):
    FakeYDL.instances.clear()
    return lambda params: FakeYDL(params, **kw)


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 10**12))


# --- pure helpers ---------------------------------------------------------


@pytest.mark.parametrize(
    "w,h,expected",
    [
        (1920, 1080, "landscape"),
        (1080, 1920, "portrait"),
        (1080, 1080, "square"),
        (720, 700, "square"),
        (None, 1080, "unknown"),
    ],
)
def test_orientation(w, h, expected):
    assert orientation_of(w, h) == expected


@pytest.mark.parametrize(
    "key,url,expected",
    [
        ("Youtube", "https://www.youtube.com/watch?v=x", "youtube"),
        ("Youtube", "https://www.youtube.com/shorts/x", "youtube_shorts"),
        ("TikTok", "https://www.tiktok.com/@a/video/1", "tiktok"),
        ("Instagram", "https://www.instagram.com/reel/x/", "instagram"),
        ("Twitter", "https://x.com/a/status/1", "x"),
        ("Vimeo", "https://vimeo.com/1", "vimeo"),
    ],
)
def test_platform(key, url, expected):
    assert platform_of(key, url) == expected


class GeoRestrictedError(Exception):
    pass


class UnsupportedError(Exception):
    pass


class DownloadError(Exception):
    def __init__(self, msg, exc_info=None):
        super().__init__(msg)
        self.exc_info = exc_info


@pytest.mark.parametrize(
    "exc,code",
    [
        (
            Exception("ERROR: [youtube] x: Sign in to confirm you're not a bot. Use --cookies-from-browser"),
            "needs_login",
        ),
        (
            Exception("ERROR: [Instagram] x: Requested content is not available, rate-limit reached or login required"),
            "needs_login",
        ),
        (
            Exception("ERROR: [youtube] x: Private video. Sign in if you've been granted access to this video"),
            "needs_login",
        ),
        (
            Exception(
                "ERROR: [youtube] x: Sign in to confirm your age. This video may be inappropriate for some users."
            ),
            "needs_login",
        ),
        (
            Exception("ERROR: [youtube] x: The uploader has not made this video available in your country"),
            "geo_blocked",
        ),
        (GeoRestrictedError("whatever"), "geo_blocked"),
        (
            Exception("ERROR: [youtube] x: Video unavailable. This video has been removed by the uploader"),
            "unavailable",
        ),
        (Exception("ERROR: [twitter] 1: No video could be found in this tweet"), "unavailable"),
        (Exception("ERROR: [TikTok] 1: Unable to download webpage: HTTP Error 404: Not Found"), "unavailable"),
        (UnsupportedError("ERROR: Unsupported URL: https://example.com/"), "unsupported"),
        (Exception("ERROR: Unable to download webpage: <urlopen error timed out>"), "network"),
        (Exception("ERROR: unable to download video data: HTTP Error 503: Service Unavailable"), "network"),
        (Exception("something odd"), "internal"),
    ],
)
def test_classify_error(exc, code):
    err = classify_error(exc)
    assert isinstance(err, FetchError)
    assert err.code == code


def test_classify_unwraps_download_error():
    inner = GeoRestrictedError("blocked")
    outer = DownloadError("ERROR: something", exc_info=(type(inner), inner, None))
    assert classify_error(outer).code == "geo_blocked"


def test_error_classes_map_to_design():
    assert FetchError("needs_login", "m").error_class == "non_retryable_input"
    assert not FetchError("too_long", "m").retryable
    assert FetchError("network", "m").error_class == "retryable_network"
    assert FetchError("network", "m").retryable
    with pytest.raises(ValueError):
        FetchError("nope", "m")


# --- probe ----------------------------------------------------------------


def test_probe_builds_metadata_and_capped_options():
    meta = probe("https://www.youtube.com/watch?v=abc123", ydl_factory=factory(info=yt_info()))
    assert isinstance(meta, Metadata)
    assert meta.platform == "youtube"
    assert meta.duration_sec == 600
    assert meta.orientation == "landscape"
    assert meta.uploader == "Sample Channel"
    assert meta.filesize_bytes == 90 * MB
    params = FakeYDL.instances[0].params
    assert params["skip_download"] is True
    assert params["noplaylist"] is True
    assert "res:1080" in params["format_sort"]
    assert "cookiefile" not in params


def test_probe_vertical_short_dimensions_from_requested_formats():
    info = yt_info(width=None, height=None, webpage_url="https://www.youtube.com/shorts/abc123")
    info["requested_formats"][0].update(width=1080, height=1920)
    meta = probe("https://www.youtube.com/shorts/abc123", ydl_factory=factory(info=info))
    assert meta.platform == "youtube_shorts"
    assert (meta.width, meta.height, meta.orientation) == (1080, 1920, "portrait")


def test_probe_detects_shorts_from_input_url():
    # yt-dlp normalizes webpage_url to watch?v=, so the input URL decides
    meta = probe("https://www.youtube.com/shorts/abc123", ydl_factory=factory(info=yt_info()))
    assert meta.platform == "youtube_shorts"


def test_probe_passes_cookies_file(tmp_path):
    cookies = tmp_path / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n")
    probe("https://x.com/a/status/1", cookies_file=cookies, ydl_factory=factory(info=yt_info(extractor_key="Twitter")))
    assert FakeYDL.instances[0].params["cookiefile"] == str(cookies)


def test_probe_missing_cookies_file(tmp_path):
    with pytest.raises(FetchError) as e:
        probe("https://x.com/a/status/1", cookies_file=tmp_path / "nope.txt", ydl_factory=factory(info=yt_info()))
    assert e.value.code == "bad_cookies"


def test_probe_rejects_playlist():
    info = {"_type": "playlist", "id": "PL1", "title": "list", "entries": []}
    with pytest.raises(FetchError) as e:
        probe("https://www.youtube.com/playlist?list=PL1", ydl_factory=factory(info=info))
    assert e.value.code == "unsupported"


def test_probe_classifies_ytdlp_errors():
    exc = DownloadError("ERROR: [Instagram] x: login required")
    with pytest.raises(FetchError) as e:
        probe("https://www.instagram.com/reel/x/", ydl_factory=factory(exc=exc))
    assert e.value.code == "needs_login"


def test_probe_needs_login_mentions_cookies_when_given(tmp_path):
    cookies = tmp_path / "c.txt"
    cookies.write_text("")
    with pytest.raises(FetchError) as e:
        probe("https://x.com/a/status/1", cookies_file=cookies, ydl_factory=factory(exc=Exception("login required")))
    assert "cookies" in str(e.value).lower()


# --- preflight ------------------------------------------------------------


def meta_with(**over):
    base = probe("https://www.youtube.com/watch?v=abc123", ydl_factory=factory(info=yt_info()))
    return Metadata(**{**base.to_dict(), **over})


def test_preflight_ok(tmp_path):
    assert preflight(meta_with(), FetchLimits(), tmp_path) == []


def test_preflight_too_long(tmp_path):
    with pytest.raises(FetchError) as e:
        preflight(meta_with(duration_sec=4000), FetchLimits(max_duration_sec=3600), tmp_path)
    assert e.value.code == "too_long"


def test_preflight_too_large(tmp_path):
    with pytest.raises(FetchError) as e:
        preflight(meta_with(filesize_bytes=2000 * MB), FetchLimits(max_filesize_mb=1500), tmp_path)
    assert e.value.code == "too_large"


def test_preflight_live_is_unsupported(tmp_path):
    with pytest.raises(FetchError) as e:
        preflight(meta_with(is_live=True), FetchLimits(), tmp_path)
    assert e.value.code == "unsupported"


def test_preflight_unknown_duration_warns(tmp_path):
    warnings = preflight(meta_with(duration_sec=None, filesize_bytes=None), FetchLimits(), tmp_path)
    assert any("duration" in w for w in warnings)
    assert any("size" in w for w in warnings)


def test_preflight_disk_guard(tmp_path, monkeypatch):
    limits = FetchLimits(max_filesize_mb=1000, disk_reserve_mb=500)
    need = (1000 * 3 + 500) * MB
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, need - 1))
    with pytest.raises(FetchError) as e:
        preflight(meta_with(), limits, tmp_path / "jobs" / "j1")  # dir need not exist yet
    assert e.value.code == "disk_full"
    assert e.value.retryable
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, need))
    assert preflight(meta_with(), limits, tmp_path / "jobs" / "j1") == []


# --- download -------------------------------------------------------------


def test_download_writes_into_job_src(tmp_path):
    result = download("https://www.youtube.com/watch?v=abc123", tmp_path / "job", ydl_factory=factory(info=yt_info()))
    assert result.path.parent == tmp_path / "job" / "src"
    assert result.path.exists()
    assert result.metadata.title == "Sample talk"
    dl_params = FakeYDL.instances[-1].params
    assert dl_params["max_filesize"] == FetchLimits().max_filesize_mb * MB
    assert dl_params["merge_output_format"] == "mp4"
    assert "skip_download" not in dl_params


def test_download_preflight_blocks_before_download(tmp_path):
    with pytest.raises(FetchError) as e:
        download(
            "https://www.youtube.com/watch?v=abc123",
            tmp_path / "job",
            limits=FetchLimits(max_duration_sec=60),
            ydl_factory=factory(info=yt_info()),
        )
    assert e.value.code == "too_long"
    assert len(FakeYDL.instances) == 1  # probe only
    assert not (tmp_path / "job" / "src").exists()


def test_download_aborts_when_stream_exceeds_cap(tmp_path):
    limits = FetchLimits(max_filesize_mb=1)
    info = yt_info(requested_formats=[], filesize=None, filesize_approx=None)
    with pytest.raises(FetchError) as e:
        download("https://u", tmp_path / "job", limits=limits, ydl_factory=factory(info=info, payload=b"x" * (2 * MB)))
    assert e.value.code == "too_large"
    assert not any((tmp_path / "job" / "src").glob("video.*"))


def test_download_missing_output_is_error(tmp_path):
    class NoFile(FakeYDL):
        def extract_info(self, url, download=True):
            return dict(self.info)

    with pytest.raises(FetchError) as e:
        download("https://u", tmp_path / "job", ydl_factory=lambda p: NoFile(p, info=yt_info()))
    assert e.value.code == "too_large"  # yt-dlp silently skips files over --max-filesize


# --- CLI ------------------------------------------------------------------


@pytest.fixture
def fake_cli_ydl(monkeypatch):
    holder = {"info": yt_info(), "exc": None}
    monkeypatch.setattr("lss.fetch.fetcher._default_factory", lambda: factory(**holder))
    return holder


def test_cli_meta_only_prints_json(fake_cli_ydl, capsys):
    assert main(["fetch", "https://www.youtube.com/watch?v=abc123", "--meta-only"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["metadata"]["platform"] == "youtube"
    assert out["path"] is None


def test_cli_download(fake_cli_ydl, tmp_path, capsys):
    assert main(["fetch", "https://u", "--job-dir", str(tmp_path / "j")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["job_id"] == "j"
    assert out["manifest"]["video"] == "video.mp4"
    assert (tmp_path / "j" / "src" / "meta.json").exists()


def test_cli_error_exit_codes(fake_cli_ydl, capsys):
    fake_cli_ydl["exc"] = Exception("Sign in to confirm you're not a bot")
    assert main(["fetch", "https://u", "--meta-only"]) == 1
    assert "needs_login" in capsys.readouterr().err
    fake_cli_ydl["exc"] = Exception("Unable to download webpage: timed out")
    assert main(["fetch", "https://u", "--meta-only"]) == 75


def test_cli_cookies_from_env(fake_cli_ydl, tmp_path, monkeypatch):
    cookies = tmp_path / "c.txt"
    cookies.write_text("")
    monkeypatch.setenv("COOKIES_FILE", str(cookies))
    assert main(["fetch", "https://u", "--meta-only"]) == 0
    assert FakeYDL.instances[0].params["cookiefile"] == str(cookies)


def test_cli_without_ytdlp(monkeypatch, capsys):
    def boom():
        raise FetchError("missing_dependency", "yt-dlp is not installed; pip install 'lss[fetch]'")

    monkeypatch.setattr("lss.fetch.fetcher._default_factory", boom)
    assert main(["fetch", "https://u", "--meta-only"]) == 1
    assert "lss[fetch]" in capsys.readouterr().err


def test_cli_reads_limits_and_cookies_from_config(fake_cli_ydl, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("COOKIES_FILE", raising=False)
    cookies = tmp_path / "c.txt"
    cookies.write_text("")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "gpus: {gpu0: {uuid: GPU-00000000-0000-0000-0000-000000000000, slot: llm-a}}\n"
        "placement: {text_llm: [gpu0], vlm: [gpu0], asr: [gpu0, cpu]}\n"
        "models: {text_llm: {file: t.gguf}, vlm: {file: v.gguf, mmproj: m.gguf}}\n"
        f"limits: {{max_source_duration_sec: 300}}\ninput: {{cookies_file: {cookies}}}\n"
    )
    assert main(["fetch", "https://u", "--meta-only", "--config", str(cfg)]) == 1
    assert "too_long" in capsys.readouterr().err
    assert FakeYDL.instances[0].params["cookiefile"] == str(cookies)
    assert main(["fetch", "https://u", "--meta-only", "--config", str(cfg), "--max-duration-sec", "900"]) == 0


def test_config_limits_default_backward_compatible():
    from lss.config import Config

    cfg = Config.model_validate(
        {
            "gpus": {"gpu0": {"uuid": "GPU-00000000-0000-0000-0000-000000000000", "slot": "llm-a"}},
            "placement": {"text_llm": ["gpu0"], "vlm": ["gpu0"], "asr": ["gpu0"]},
            "models": {"text_llm": {"file": "t"}, "vlm": {"file": "v", "mmproj": "m"}},
        }
    )
    assert cfg.limits.max_source_duration_sec == 3600
    assert cfg.limits.max_filesize_mb == 1500
    assert cfg.input.cookies_file is None


def test_format_selector_caps_short_side():
    # res = shorter side, so a 1080x1920 short is not downscaled to 608x1080
    fmt, sort = format_selector(720)
    assert fmt.startswith("bv*[res<=720]+ba/b[res<=720]")
    assert sort[:2] == ["res:720", "vcodec:h264"]
