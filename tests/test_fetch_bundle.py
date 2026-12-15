import io
import json
import shutil
from collections import namedtuple

import pytest

from lss.fetch import FetchError
from lss.fetch.bundle import (
    SUPPORTED_EXTRACTORS,
    CommentOptions,
    fetch_bundle,
    lang_base,
    select_subtitles,
    source_language,
    youtube_comment_args,
)

MB = 1024 * 1024
Usage = namedtuple("Usage", "total used free")


@pytest.fixture(autouse=True)
def plenty_of_disk(monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: Usage(10**13, 0, 10**12))


@pytest.fixture(autouse=True)
def no_saved_sessions(monkeypatch, tmp_path):
    """The default Instagram session source must find no session here (and so never make a request)."""
    for var, sub in [("LSS_SESSION_STORE", "s"), ("LSS_SESSION_STATUS", "st"), ("LSS_SESSION_USAGE", "u")]:
        monkeypatch.setenv(var, str(tmp_path / "sessions" / sub))


def vtt(url):
    return [{"ext": "json3", "url": url + ".json"}, {"ext": "vtt", "url": url}]


def com(id, parent="root", likes=0):
    return {"id": id, "parent": parent, "like_count": likes, "author": "a" + id, "text": "t" + id, "timestamp": 1}


YT_COMMENTS = [
    com("p", likes=1),  # pinned: YouTube "top" order puts it first
    com("a", likes=100),
    com("b", likes=50),
    com("a1", "a", likes=5),
    com("a1x", "a1", likes=2),
    com("a1xy", "a1x"),
]


def yt_info(**over):
    info = {
        "id": "vid1",
        "title": "A talk",
        "description": "About things",
        "uploader": "Chan",
        "upload_date": "20240131",
        "duration": 120,
        "width": 1920,
        "height": 1080,
        "extractor_key": "Youtube",
        "webpage_url": "https://www.youtube.com/watch?v=vid1",
        "language": "en",
        "filesize": 10 * MB,
        "subtitles": {"en": vtt("u:en"), "de": vtt("u:de"), "live_chat": [{"ext": "json", "url": "u:chat"}]},
        "automatic_captions": {"en-orig": vtt("u:a-en-orig"), "ja": vtt("u:a-ja"), "fr": vtt("u:a-fr")},
    }
    info.update(over)
    return info


class Scenario:
    def __init__(self, info, comments=None, comments_exc=None, video_exc=None, fail_urls=()):
        self.info, self.comments = info, comments
        self.comments_exc, self.video_exc = comments_exc, video_exc
        self.fail_urls = set(fail_urls)
        self.calls: list[dict] = []

    def factory(self, params):
        self.calls.append(params)
        return FakeYDL(params, self)


class FakeYDL:
    def __init__(self, params, sc):
        self.params, self.sc = params, sc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def extract_info(self, url, download=True):
        sc = self.sc
        info = json.loads(json.dumps(sc.info))
        if download:
            if sc.video_exc:
                raise sc.video_exc
            path = self.params["outtmpl"]["default"].replace("%(ext)s", "mp4")
            with open(path, "wb") as f:
                f.write(b"v" * 100)
            info["requested_downloads"] = [{"filepath": path}]
            return info
        if self.params.get("getcomments"):
            if sc.comments_exc:
                raise sc.comments_exc
            if sc.comments is not None:
                info["comments"] = sc.comments
        return info

    def urlopen(self, url):
        if url in self.sc.fail_urls:
            raise Exception("HTTP Error 429: Too Many Requests")
        return io.BytesIO(f"WEBVTT\n\n{url}\n".encode())


def run(tmp_path, sc, **kw):
    return fetch_bundle("https://www.youtube.com/watch?v=vid1", tmp_path / "job", ydl_factory=sc.factory, **kw)


# --- layout ---------------------------------------------------------------------------------


def test_bundle_layout_youtube(tmp_path):
    sc = Scenario(yt_info(), comments=YT_COMMENTS)
    b = run(tmp_path, sc, comments=CommentOptions(top=2, depth=1, max_replies=5))
    src = tmp_path / "job" / "src"
    files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file())
    assert files == [
        "comments.json",
        "meta.json",
        "subtitles/de.manual.vtt",
        "subtitles/en-orig.auto.vtt",
        "subtitles/en.manual.vtt",
        "subtitles/ja.auto.vtt",
        "video.mp4",
    ]
    meta = json.loads((src / "meta.json").read_text())
    assert meta == b.meta
    for key in ("title", "description", "uploader", "upload_date", "duration", "platform", "orientation", "url"):
        assert key in meta
    assert meta["title"] == "A talk"
    assert meta["upload_date"] == "2024-01-31"
    assert meta["platform"] == "youtube"
    assert meta["missing"] == {}
    subs = {(s["lang"], s["kind"]): s for s in meta["subtitles"]}
    assert subs[("en", "manual")]["source_language"] is True
    assert subs[("ja", "auto")]["source_language"] is False
    assert ("fr", "auto") not in subs  # not source, not preferred
    assert ("live_chat", "manual") not in subs

    tree = json.loads((src / "comments.json").read_text())
    assert [c["id"] for c in tree] == ["p", "a"]  # platform "top" order kept, top=2
    assert [r["id"] for r in tree[1]["replies"]] == ["a1"]
    assert tree[1]["replies"][0]["replies"] == []  # depth 1
    s = meta["comments_summary"]
    assert (s["top_level"], s["total"], s["max_depth"], s["sort"]) == (2, 3, 1, "top")
    assert s["returned_by_platform"] == len(YT_COMMENTS)

    m = b.manifest()
    assert m["video"] == "video.mp4" and "subtitles/ja.auto.vtt" in m["subtitles"]


def test_requests_capped_comments_and_restricted_extractors(tmp_path):
    sc = Scenario(yt_info(), comments=YT_COMMENTS)
    run(tmp_path, sc, comments=CommentOptions(top=3, depth=2, max_replies=4))
    extras = [p for p in sc.calls if p.get("getcomments")]
    assert len(extras) == 1
    yt = extras[0]["extractor_args"]["youtube"]
    assert yt["comment_sort"] == ["top"]
    assert yt["max_comments"][1] == "3" and yt["max_comments"][4] == "3"
    assert all(p["allowed_extractors"] == SUPPORTED_EXTRACTORS for p in sc.calls)
    assert "generic" not in SUPPORTED_EXTRACTORS


# --- missing parts with reasons ---------------------------------------------------------------


def test_tiktok_missing_parts_have_reasons(tmp_path):
    info = yt_info(
        extractor_key="TikTok",
        webpage_url="https://www.tiktok.com/@a/video/1",
        title="TikTok video #1",
        subtitles={},
        automatic_captions={},
        language=None,
        width=576,
        height=1024,
    )
    sc = Scenario(info)
    b = fetch_bundle("https://www.tiktok.com/@a/video/1", tmp_path / "job", ydl_factory=sc.factory)
    meta = b.meta
    assert meta["platform"] == "tiktok"
    assert meta["title"] is None and "no separate title" in meta["missing"]["title"]
    assert meta["missing"]["comments"] == "not supported by yt-dlp; see #22"
    assert "no subtitles" in meta["missing"]["subtitles"]
    assert not any(p.get("getcomments") for p in sc.calls)  # no source for TikTok yet: don't ask yt-dlp
    assert meta["comments_summary"]["source"] is None
    assert json.loads((tmp_path / "job" / "src" / "comments.json").read_text()) == []
    assert (tmp_path / "job" / "src" / "video.mp4").exists()


def test_instagram_top_level_only_is_reported(tmp_path):
    info = yt_info(extractor_key="Instagram", subtitles={}, automatic_captions={}, description=None)
    sc = Scenario(info, comments=[com("x", likes=1), com("y", likes=9)])
    b = fetch_bundle("https://www.instagram.com/reel/abc/", tmp_path / "job", ydl_factory=sc.factory)
    assert [c["id"] for c in json.loads((tmp_path / "job" / "src" / "comments.json").read_text())] == ["y", "x"]
    assert b.meta["comments_summary"]["sort"] == "likes"
    assert "level(s) deep only" in b.meta["missing"]["comment_depth"]
    assert b.meta["missing"]["description"]
    # No saved session: anonymous yt-dlp, flagged for the job.
    s = b.meta["comments_summary"]
    assert (s["source"], s["ranked_by"]) == ("yt-dlp", "none")
    assert "session_missing" in s["skipped"][0]
    assert b.manifest()["warnings"] == ["comments_anonymous"] == b.meta["job_warnings"]


def test_instagram_session_comments_ranked_with_replies(tmp_path):
    from lss.fetch.comment_sources import YtDlpComments

    ranked = [
        {"id": "9", "author": "a", "text": "lol", "like_count": 900, "reply_count": 2, "timestamp": 5,
         "replies": [{"id": "91", "author": "b", "text": "same", "like_count": 3, "reply_count": 0,
                      "timestamp": 6, "replies": []}]},
        {"id": "1", "author": "c", "text": "ok", "like_count": 4, "reply_count": 0, "timestamp": 1, "replies": []},
    ]  # fmt: skip
    session = FakeSource("instagram_session", result=ranked, max_depth=1)
    anon = YtDlpComments(max_depth=0, ranks_by_likes=False)
    info = yt_info(extractor_key="Instagram", subtitles={}, automatic_captions={})
    b = fetch_bundle(
        "https://www.instagram.com/reel/abc/",
        tmp_path / "job",
        ydl_factory=Scenario(info, comments=[com("x")]).factory,
        comments=CommentOptions(top=20, depth=1),
        comment_sources={"instagram": (session, anon)},
    )
    tree = json.loads((tmp_path / "job" / "src" / "comments.json").read_text())
    assert [n["id"] for n in tree] == ["9", "1"] and tree[0]["likes"] == 900 and tree[0]["reply_count"] == 2
    assert tree[0]["replies"][0]["text"] == "same"
    s = b.meta["comments_summary"]
    assert (s["source"], s["ranked_by"], s["total"]) == ("instagram_session", "likes", 3)
    assert b.manifest()["warnings"] == [] and "comment_depth" not in b.meta["missing"]


def test_skipped_source_falls_back_with_warning(tmp_path):
    from lss.fetch.instagram_comments import CommentSourceSkipped

    session = FakeSource("instagram_session", exc=CommentSourceSkipped("Instagram refused the session: HTTP 429"))
    b = fetch_bundle(
        "https://www.instagram.com/reel/abc/",
        tmp_path / "job",
        ydl_factory=Scenario(yt_info(extractor_key="Instagram"), comments=[]).factory,
        comment_sources={"instagram": (session,)},
    )
    assert "HTTP 429" in b.meta["missing"]["comments"] and b.meta["job_warnings"] == ["comments_anonymous"]


def test_comment_failure_falls_back_and_keeps_subtitles(tmp_path):
    sc = Scenario(yt_info(), comments_exc=Exception("ERROR: Sign in to confirm you're not a bot"))
    b = run(tmp_path, sc)
    assert "comment extraction failed (needs_login)" in b.meta["missing"]["comments"]
    assert any(s["file"] for s in b.meta["subtitles"])
    assert b.meta["comments_summary"]["max_depth"] == -1


def test_comments_not_returned(tmp_path):
    b = run(tmp_path, Scenario(yt_info(), comments=None))
    assert "returned no comments" in b.meta["missing"]["comments"]


def test_top_zero_skips_comments(tmp_path):
    sc = Scenario(yt_info(), comments=YT_COMMENTS)
    b = run(tmp_path, sc, comments=CommentOptions(top=0, depth=0))
    assert not any(p.get("getcomments") for p in sc.calls)
    assert b.meta["missing"]["comments"].startswith("not requested")


def test_one_subtitle_track_failing_is_reported(tmp_path):
    b = run(tmp_path, Scenario(yt_info(), comments=[], fail_urls=["u:de"]))
    de = next(s for s in b.meta["subtitles"] if s["lang"] == "de")
    assert de["file"] is None and "429" in de["reason"]
    assert "subtitles" not in b.meta["missing"]
    assert b.meta["missing"]["comments"] == "the post has no comments"


def test_subtitles_only_in_other_languages(tmp_path):
    info = yt_info(language="ko", subtitles={}, automatic_captions={"fr": vtt("u:fr")})
    b = run(tmp_path, Scenario(info, comments=[]))
    assert "no track in the source language" in b.meta["missing"]["subtitles"]


# --- failures and error classes --------------------------------------------------------------


def test_video_failure_raises_and_cleans_up(tmp_path):
    sc = Scenario(yt_info(), video_exc=Exception("ERROR: [youtube] vid1: Private video. Sign in"))
    with pytest.raises(FetchError) as e:
        run(tmp_path, sc)
    assert e.value.code == "needs_login"
    assert e.value.error_class == "non_retryable_input"
    assert not (tmp_path / "job" / "src").exists()


def test_preflight_failure_cleans_up(tmp_path):
    from lss.fetch import FetchLimits

    with pytest.raises(FetchError) as e:
        run(tmp_path, Scenario(yt_info(duration=99999)), limits=FetchLimits(max_duration_sec=60))
    assert e.value.code == "too_long"
    assert not (tmp_path / "job" / "src").exists()


def test_unsupported_site_is_rejected(tmp_path):
    class UnsupportedError(Exception):
        pass

    def factory(params):
        raise UnsupportedError("Unsupported URL: http://llm-a:8080/")

    with pytest.raises(FetchError) as e:
        fetch_bundle("http://llm-a:8080/", tmp_path / "job", ydl_factory=factory)
    assert e.value.code == "unsupported"


def test_existing_src_is_kept_on_failure(tmp_path):
    (tmp_path / "job" / "src").mkdir(parents=True)
    (tmp_path / "job" / "src" / "keep.txt").write_text("x")
    with pytest.raises(FetchError):
        run(tmp_path, Scenario(yt_info(), video_exc=Exception("Video unavailable")))
    assert (tmp_path / "job" / "src" / "keep.txt").exists()


# --- pure helpers ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,base", [("en-US", "en"), ("ja-orig", "ja"), ("eng-US", "en"), ("pt_BR", "pt"), ("zh-Hans", "zh")]
)
def test_lang_base(code, base):
    assert lang_base(code) == base


def test_source_language_from_orig_track():
    assert source_language({"automatic_captions": {"ja": [], "ko-orig": []}}) == "ko"
    assert source_language({"language": "es-419"}) == "es"
    assert source_language({}) is None


def test_select_subtitles_prefers_vtt_then_srt_and_reports_unusable():
    info = {
        "language": "ko",
        "subtitles": {
            "fr": [{"ext": "srt", "url": "s"}],
            "ko": [{"ext": "ttml", "url": "t"}],
        },
        "automatic_captions": {"ko-orig": vtt("k"), "en": vtt("e"), "de": vtt("d")},
    }
    got = [(t["lang"], t["kind"], t["ext"]) for t in select_subtitles(info, ["ja", "en"])]
    assert got == [("ko", "manual", None), ("fr", "manual", "srt"), ("ko-orig", "auto", "vtt"), ("en", "auto", "vtt")]


def test_youtube_comment_args():
    assert youtube_comment_args(CommentOptions(top=5, depth=0)) == ["5", "5", "0", "0", "1"]
    total, parents, replies, per_thread, depth = youtube_comment_args(CommentOptions(top=5, depth=2, max_replies=3))
    assert (parents, per_thread, depth) == ("5", "6", "3")
    assert int(total) == 5 + int(replies)
    assert int(youtube_comment_args(CommentOptions(top=10_000, depth=3, max_replies=None))[0]) <= 5000


def test_comment_options_validation():
    with pytest.raises(ValueError):
        CommentOptions(top=-1)


class FakeSource:
    """A non-yt-dlp source, e.g. twscrape for X: returns a nested tree."""

    def __init__(self, name, result=None, exc=None, platform_sorted=False, max_depth=None):
        self.name, self.result, self.exc = name, result, exc
        self.platform_sorted, self.max_depth = platform_sorted, max_depth
        self.calls = []

    def ydl_params(self, platform, opts):
        return {}

    def fetch(self, url, info, opts):
        self.calls.append((url, opts.top, info.get("id")))
        if self.exc:
            raise self.exc
        return self.result


NESTED = [
    {"id": "r1", "author": "u1", "text": "t1", "likes": 3, "timestamp": 1, "replies": []},
    {
        "id": "r2",
        "author": "u2",
        "text": "t2",
        "likes": 7,
        "timestamp": 2,
        "replies": [{"id": "r2a", "likes": 1, "replies": [{"id": "r2aa", "likes": 0}]}],
    },
]


def x_info():
    return yt_info(extractor_key="Twitter", subtitles={}, automatic_captions={})


def test_source_interface_and_defaults():
    from lss.fetch.comment_sources import DEFAULT_SOURCES, CommentSource, YtDlpComments, sources_for

    assert isinstance(YtDlpComments(), CommentSource)
    assert isinstance(FakeSource("x"), CommentSource)
    assert sources_for("x") == () and sources_for("tiktok") == ()
    assert [s.name for s in sources_for("youtube")] == ["yt-dlp"]
    assert [s.name for s in DEFAULT_SOURCES["instagram"]] == ["instagram_session", "yt-dlp"]
    assert DEFAULT_SOURCES["instagram"][1].max_depth == 0
    assert [s.name for s in sources_for("vimeo")] == ["yt-dlp"]  # --any-site platforms try yt-dlp


def test_registered_source_fills_x_comments(tmp_path):
    src = FakeSource("twscrape", result=NESTED)
    sc = Scenario(x_info())
    b = fetch_bundle(
        "https://x.com/a/status/1",
        tmp_path / "job",
        ydl_factory=sc.factory,
        comments=CommentOptions(top=1, depth=1),
        comment_sources={"x": (src,)},
    )
    assert src.calls == [("https://x.com/a/status/1", 1, "vid1")]  # gets yt-dlp's info too
    assert not any(p.get("getcomments") for p in sc.calls)  # a non-yt-dlp source adds no yt-dlp params
    s = b.meta["comments_summary"]
    assert (s["source"], s["sort"], s["top_level"], s["total"], s["max_depth"]) == ("twscrape", "likes", 1, 2, 1)
    tree = json.loads((tmp_path / "job" / "src" / "comments.json").read_text())
    assert tree[0]["id"] == "r2" and tree[0]["replies"][0]["id"] == "r2a"
    assert set(tree[0]) == {"id", "author", "text", "likes", "timestamp", "replies"}
    assert "comments" not in b.meta["missing"]


def test_sources_tried_in_order(tmp_path):
    first = FakeSource("primary", result=None)
    broken = FakeSource("broken", exc=RuntimeError("blocked"))
    last = FakeSource("fallback", result=NESTED, max_depth=0)
    b = fetch_bundle(
        "https://x.com/a/status/1",
        tmp_path / "job",
        ydl_factory=Scenario(x_info()).factory,
        comment_sources={"x": (first, broken, last)},
    )
    assert b.meta["comments_summary"]["source"] == "fallback"
    assert "fallback returns x comments 0 level(s) deep only" in b.meta["missing"]["comment_depth"]


def test_all_sources_failing_is_a_reason(tmp_path):
    src = FakeSource("evil0ctal", exc=RuntimeError("sidecar down"))
    b = fetch_bundle(
        "https://www.tiktok.com/@a/video/1",
        tmp_path / "job",
        ydl_factory=Scenario(yt_info(extractor_key="TikTok", subtitles={}, automatic_captions={})).factory,
        comment_sources={"tiktok": (src,)},
    )
    assert "comment source evil0ctal failed: sidecar down" in b.meta["missing"]["comments"]
    assert (tmp_path / "job" / "src" / "video.mp4").exists()


def test_ytdlp_source_can_be_registered_for_tiktok(tmp_path):
    from lss.fetch.comment_sources import YtDlpComments

    info = yt_info(extractor_key="TikTok", subtitles={}, automatic_captions={})
    sc = Scenario(info, comments=[com("x", likes=1), com("y", likes=9), com("y1", "y", likes=0)])
    b = fetch_bundle(
        "https://www.tiktok.com/@a/video/1",
        tmp_path / "job",
        ydl_factory=sc.factory,
        comment_sources={"tiktok": (YtDlpComments(),)},
    )
    assert any(p.get("getcomments") for p in sc.calls)
    s = b.meta["comments_summary"]
    assert (s["source"], s["top_level"], s["max_depth"]) == ("yt-dlp", 2, 1)
