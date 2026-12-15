"""Instagram comments with a saved session. Fake HTTP with synthetic responses: no request reaches Instagram."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from lss.fetch.comments import CommentOptions
from lss.fetch.instagram_comments import (
    Client,
    CommentSourceSkipped,
    InstagramSessionComments,
    Limits,
    Refused,
    classify,
    collect,
    media_pk,
    shortcode_of,
)
from lss.sessions import SessionLoad, crypto, store, usage
from lss.sessions.cookies import extract_platform_cookies
from sessions_fixtures import IG_SESSION, NOW, browser_jar

OPTS = CommentOptions(top=20, depth=1)
URL = "https://www.instagram.com/reel/aye83DjauH/"


@pytest.fixture
def ig_cookies():
    return extract_platform_cookies(browser_jar(), "instagram", now=NOW)


def c(pk, likes=0, replies=0, ts=1, text=None, preview=()):
    return {
        "pk": str(pk),
        "text": text or f"comment {pk}",
        "created_at": ts,
        "comment_like_count": likes,
        "child_comment_count": replies,
        "user": {"username": f"user{pk}", "pk": "1"},
        "preview_child_comments": list(preview),
    }


def ok(payload, status=200):
    return status, {"content-type": "application/json"}, json.dumps({**payload, "status": "ok"}).encode()


class FakeIG:
    """Serves comment pages by cursor and child comments by comment id; records every request."""

    def __init__(self, pages, children=None, refuse_at=None, refuse=(302, {"location": "/accounts/login/"}, b"")):
        self.pages, self.children = pages, children or {}
        self.refuse_at, self.refuse = refuse_at, refuse
        self.calls = []

    def __call__(self, url, headers):
        self.calls.append((url, headers))
        if self.refuse_at is not None and len(self.calls) > self.refuse_at:
            return self.refuse
        u = urlsplit(url)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path.endswith("/child_comments/"):
            cid = u.path.rstrip("/").split("/")[-2]
            return ok({"child_comments": self.children.get(cid, []), "has_more_tail_child_comments": False})
        i = int(q.get("min_id", "0"))
        more = i + 1 < len(self.pages)
        return ok({"comments": self.pages[i], "has_more_comments": more, "next_min_id": str(i + 1) if more else None})


class Clock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def client(cookies, http, limits=None, clock=None):
    clock = clock or Clock()
    return Client(cookies, http, URL, limits or Limits(), sleep=clock.sleep, clock=clock)


# --- helpers -------------------------------------------------------------------------------


def test_media_pk_and_shortcode():
    assert media_pk("aye83DjauH") == "482584233761418119"  # pair from yt-dlp's own tests
    assert media_pk("aye83DjauH" + "x" * 28) == "482584233761418119"
    assert shortcode_of("https://www.instagram.com/reel/Abc_1-x/?igsh=1") == "Abc_1-x"
    assert shortcode_of("https://www.instagram.com/reels/Abc/") == "Abc"
    assert shortcode_of("https://www.instagram.com/someone/p/Abc/") == "Abc"
    assert shortcode_of("https://example.com/x", {"id": "Zz9"}) == "Zz9"
    assert shortcode_of("https://example.com/x", {"id": "../etc"}) is None


@pytest.mark.parametrize(
    "status,headers,body,result",
    [
        (200, {}, b'{"comments": [], "status": "ok"}', "ok"),
        (302, {"location": "https://www.instagram.com/accounts/login/?next=x"}, b"", "expired"),
        (302, {"location": "https://www.instagram.com/challenge/abc/"}, b"", "expired"),
        (302, {"location": "https://www.instagram.com/"}, b"", "expired"),
        (302, {"location": "https://www.instagram.com/reel/abc/"}, b"", "error"),
        (401, {}, b'{"message": "login_required", "require_login": true, "status": "fail"}', "expired"),
        (400, {}, b'{"message": "checkpoint_required", "checkpoint_url": "/c/", "status": "fail"}', "expired"),
        (400, {}, b'{"message": "challenge_required", "status": "fail"}', "expired"),
        (429, {}, b"", "rate_limited"),
        (400, {}, b'{"message": "Please wait a few minutes before you try again.", "spam": true}', "rate_limited"),
        (403, {}, b"<html>", "expired"),
        (404, {}, b'{"message": "Media not found"}', "error"),
        (500, {}, b"", "error"),
        (200, {}, b"<html>login</html>", "error"),
        (200, {}, b'{"status": "fail"}', "error"),
    ],
)
def test_classify(status, headers, body, result):
    assert classify(status, headers, body)[0] == result


# --- collect -------------------------------------------------------------------------------


def test_collect_pages_ranks_and_fetches_replies_of_top5(ig_cookies):
    pages = [
        [c(1, likes=3), c(2, likes=50, replies=12), c(3, likes=7, replies=1, preview=[c(31, likes=2)])],
        [c(4, likes=9, replies=3), c(2, likes=50), c(5, likes=0, replies=4), c(6, likes=8, replies=2)],
        [c(7, likes=1, replies=5), c(8, likes=60)],
    ]
    children = {
        "2": [c(f"2{i}", likes=i) for i in range(12)],
        "4": [c(41, likes=1), c(42, likes=5), c(43)],
        "6": [c(61), c(62, likes=3)],
        "7": [c(71)],  # not in the top 5: never requested
    }
    http = FakeIG(pages, children)
    clock = Clock()
    top, stats = collect(client(ig_cookies, http, clock=clock), media_pk("aye83DjauH"))
    assert [n["id"] for n in top] == ["8", "2", "4", "6", "3", "1", "7", "5"]
    assert top[1]["like_count"] == 50 and top[1]["reply_count"] == 12 and top[1]["author"] == "user2"
    assert len(top[1]["replies"]) == 10 and top[1]["replies"][0]["id"] == "211"  # capped, most liked first
    assert [r["id"] for r in top[2]["replies"]] == ["42", "41", "43"]
    assert [r["id"] for r in top[4]["replies"]] == ["31"]  # preview covered its only reply: no request
    assert top[6]["replies"] == []
    child_paths = [urlsplit(u).path for u, _ in http.calls if "child_comments" in u]
    assert child_paths == [f"/api/v1/media/{media_pk('aye83DjauH')}/comments/{i}/child_comments/" for i in (2, 4, 6)]
    assert stats == {"pages": 3, "reply_threads": 3, "requests": 6, "stopped": None}
    # Polite: never two requests within a second.
    assert len(clock.sleeps) == 5 and all(s == pytest.approx(1.0) for s in clock.sleeps)
    first = parse_qs(urlsplit(http.calls[0][0]).query)
    assert first == {"can_support_threading": ["true"], "permalink_enabled": ["false"]}
    assert parse_qs(urlsplit(http.calls[1][0]).query)["min_id"] == ["1"]


def test_collect_headers_carry_session_but_not_in_errors(ig_cookies):
    http = FakeIG([[c(1)]])
    collect(client(ig_cookies, http), "1")
    h = http.calls[0][1]
    assert IG_SESSION in h["Cookie"] and h["X-CSRFToken"] == "synthetic-ig-csrf" and h["X-IG-App-ID"]
    cl = client(ig_cookies, lambda u, h: (_ for _ in ()).throw(OSError(f"boom {h['Cookie']}")))
    with pytest.raises(Refused) as e:
        cl.get("/x")
    assert IG_SESSION not in str(e.value) and IG_SESSION not in repr(cl)


def test_collect_stops_at_150_and_on_empty_pages(ig_cookies):
    pages = [[c(p * 100 + i) for i in range(40)] for p in range(6)]
    http = FakeIG(pages)
    top, stats = collect(client(ig_cookies, http), "1")
    assert len(top) == 150 and stats["pages"] == 4
    same = FakeIG([[c(1)], [c(1)], [c(2)]])
    top, stats = collect(client(ig_cookies, same), "1")
    assert [n["id"] for n in top] == ["1"] and stats["pages"] == 2  # page with nothing new: stop


def test_collect_respects_request_budget(ig_cookies):
    pages = [[c(p * 10 + i, replies=2) for i in range(2)] for p in range(30)]
    http = FakeIG(pages)
    top, stats = collect(client(ig_cookies, http, Limits(max_requests=8)), "1")
    assert stats["requests"] == 8 and len(http.calls) == 8
    assert stats["pages"] == 3 and stats["reply_threads"] == 5


def test_refusal_first_page_raises_later_keeps(ig_cookies):
    with pytest.raises(Refused) as e:
        collect(client(ig_cookies, FakeIG([[c(1)]], refuse_at=0)), "1")
    assert e.value.result == "expired"
    http = FakeIG([[c(1, likes=1)], [c(2)]], refuse_at=1, refuse=(429, {}, b""))
    top, stats = collect(client(ig_cookies, http), "1")
    assert [n["id"] for n in top] == ["1"] and stats["stopped"] == "HTTP 429" and len(http.calls) == 2


# --- the source ----------------------------------------------------------------------------


def source(tmp_path, http, loads, *, reloads=None, now=NOW):
    clock = Clock()
    return InstagramSessionComments(
        http=http,
        loader=lambda: loads,
        reloader=reloads or (lambda prev: SessionLoad(None, "session_expired")),
        usage_dir=tmp_path / "usage",
        sleep=clock.sleep,
        clock=clock,
        now=lambda: now,
    )


def test_source_ok_records_use(tmp_path, ig_cookies):
    http = FakeIG([[c(1, likes=2), c(2, likes=5)]])
    got = source(tmp_path, http, SessionLoad(ig_cookies, None, "t")).fetch(URL, {}, OPTS)
    assert [n["id"] for n in got] == ["2", "1"]
    use = usage.read_use(tmp_path / "usage", "instagram")
    assert use["result"] == "ok" and use["consumer"] == "fetch"
    assert IG_SESSION not in (tmp_path / "usage" / "instagram" / "last_use.json").read_text()


def test_source_without_session_steps_aside(tmp_path):
    http = FakeIG([[c(1)]])
    with pytest.raises(CommentSourceSkipped) as e:
        source(tmp_path, http, SessionLoad(None, "session_missing")).fetch(URL, {}, OPTS)
    assert e.value.warning == "comments_anonymous" and "session_missing" in e.value.reason
    assert http.calls == [] and usage.read_use(tmp_path / "usage", "instagram") is None


def test_source_expired_tries_a_newer_save_once(tmp_path, ig_cookies):
    http = FakeIG([[c(1)]], refuse_at=0)
    reloads = []

    def reload(prev):
        reloads.append(prev.saved_at)
        return SessionLoad(ig_cookies, None, "newer") if len(reloads) == 1 else SessionLoad(None, "session_expired")

    with pytest.raises(CommentSourceSkipped) as e:
        source(tmp_path, http, SessionLoad(ig_cookies, None, "old"), reloads=reload).fetch(URL, {}, OPTS)
    assert reloads == ["old"] and len(http.calls) == 2  # the newer save is tried once; no loop
    assert "login page" in e.value.reason
    assert usage.read_use(tmp_path / "usage", "instagram")["result"] == "expired"


def test_source_rate_limit_cools_down(tmp_path, ig_cookies):
    http = FakeIG([[c(1)]], refuse_at=0, refuse=(429, {}, b""))
    loads = SessionLoad(ig_cookies, None, "t")
    with pytest.raises(CommentSourceSkipped):
        source(tmp_path, http, loads).fetch(URL, {}, OPTS)
    assert usage.read_use(tmp_path / "usage", "instagram")["result"] == "rate_limited" and len(http.calls) == 1
    with pytest.raises(CommentSourceSkipped) as e:
        source(tmp_path, http, loads, now=NOW + 600).fetch(URL, {}, OPTS)
    assert "slow down" in e.value.reason and len(http.calls) == 1  # no request during the cooldown
    http.refuse_at = None
    assert source(tmp_path, http, loads, now=NOW + 3700).fetch(URL, {}, OPTS)


def test_source_with_real_store(tmp_path, ig_cookies):
    """load_for_consumer end to end: a consumer's rejected use makes the session expired until a newer save."""
    priv, pub = crypto.generate_keypair()
    st, sd, ud = tmp_path / "store", tmp_path / "status", tmp_path / "usage"
    env = {"LSS_SESSION_STORE": str(st), "LSS_SESSION_STATUS": str(sd), "SESSION_ENCRYPTION_KEY_INSTAGRAM": priv}
    store.SessionStore(st).write("instagram", ig_cookies, pub, source="browser", now=NOW - 100)
    http = FakeIG([[c(1)]], refuse_at=0)
    src = InstagramSessionComments(http=http, env=env, usage_dir=ud, sleep=lambda s: None, now=lambda: NOW)
    with pytest.raises(CommentSourceSkipped):
        src.fetch(URL, {}, OPTS)
    assert len(http.calls) == 1
    row = store.combined_status(st, sd, ["instagram"], ud)[0]
    assert row["state"] == "expired" and row["last_result"] == "expired" and "fetch" in row["reason"]
    assert store.load_for_consumer("instagram", st, sd, env=env, usage_dir=ud).reason == "session_expired"
    with pytest.raises(CommentSourceSkipped):
        src.fetch(URL, {}, OPTS)
    assert len(http.calls) == 1  # the dead session is not sent again
    store.SessionStore(st).write("instagram", ig_cookies, pub, source="browser", now=NOW + 100)
    http.refuse_at = None
    assert src.fetch(URL, {}, OPTS)[0]["id"] == "1"


# --- usage and check requests ----------------------------------------------------------------


def test_usage_and_check_requests(tmp_path):
    ud, rq = tmp_path / "usage", tmp_path / "req"
    assert usage.read_use(ud, "instagram") is None
    with pytest.raises(ValueError):
        usage.record_use(ud, "instagram", "great")
    assert usage.record_use(ud, "instagram", "ok", now=NOW)["used_at"] == store.iso(NOW)
    (tmp_path / "ro").write_text("a file, not a folder")
    assert usage.record_use(tmp_path / "ro", "instagram", "ok") is None  # never raises
    assert usage.request_check(rq, "instagram", now=NOW) == (True, 0.0)
    accepted, wait = usage.request_check(rq, "instagram", now=NOW + 10)
    assert not accepted and wait == pytest.approx(50)
    assert usage.pending_check(rq, "instagram")["requested_at"] == store.iso(NOW)
    assert usage.take_requests(rq) == ["instagram"] and usage.take_requests(rq) == []
    assert usage.pending_check(rq, "instagram") is None
