import json

from lss.sessions import crypto, health, store
from lss.sessions.cookies import Cookie, extract_platform_cookies
from sessions_fixtures import NOW, X_AUTH, X_CT0, browser_jar


def resp(status, headers=None, body=b""):
    return status, {k.lower(): v for k, v in (headers or {}).items()}, body


def test_classify_x():
    assert health.classify("x", *resp(200)).state == "ok"
    assert health.classify("x", *resp(302, {"Location": "https://x.com/i/flow/login?x=1"})).state == "expired"
    assert health.classify("x", *resp(302, {"Location": "https://x.com/somewhere"})).state == "unknown"
    assert health.classify("x", *resp(401)).state == "expired"
    assert health.classify("x", *resp(503)).state == "unknown"


def test_classify_tiktok():
    ok = json.dumps({"message": "success", "data": {"username": "someone"}}).encode()
    bad = json.dumps({"message": "error", "data": {"name": "session_expired"}}).encode()
    assert health.classify("tiktok", *resp(200, body=ok)).state == "ok"
    assert health.classify("tiktok", *resp(200, body=bad)).state == "expired"
    assert health.classify("tiktok", *resp(200, body=b"<html>")).state == "unknown"
    assert health.classify("tiktok", *resp(500)).state == "unknown"


def test_check_offline_expiry_and_probe_errors():
    expired = [Cookie("auth_token", X_AUTH, ".x.com", expires=NOW - 1), Cookie("ct0", X_CT0, ".x.com")]
    r = health.check_platform("x", expired, http=None, now=NOW)
    assert r.state == "expired" and X_AUTH not in r.reason

    def boom(url, headers):
        raise OSError(f"connect failed for {headers['Cookie']}")

    good = extract_platform_cookies(browser_jar(), "x", now=NOW)
    r = health.check_platform("x", good, http=boom, now=NOW)
    assert r.state == "unknown" and X_AUTH not in r.reason and "OSError" in r.reason
    assert health.check_platform("x", good, http=None, now=NOW).state == "unknown"  # offline only


def test_probe_sends_cookie_header_only_to_platform_url():
    seen = []

    def http(url, headers):
        seen.append((url, headers))
        return resp(200)

    good = extract_platform_cookies(browser_jar(), "x", now=NOW)
    assert health.check_platform("x", good, http=http, now=NOW).state == "ok"
    ((url, headers),) = seen
    assert url == "https://x.com/settings/account"
    assert f"auth_token={X_AUTH}" in headers["Cookie"]


def test_run_checks_writes_status_and_notifies_on_transition(tmp_path):
    priv, pub = crypto.generate_keypair()
    st, sd = tmp_path / "store", tmp_path / "status"
    store.SessionStore(st).write("x", extract_platform_cookies(browser_jar(), "x", now=NOW), pub, "browser", now=NOW)
    sent = []
    env = {"SESSION_ENCRYPTION_KEY": priv}
    redirect = lambda url, h: resp(302, {"Location": "/i/flow/login"})  # noqa: E731
    rows = health.run_checks(st, sd, env=env, http=redirect, notify=sent.append, now=NOW + 10)
    by = {r["platform"]: r for r in rows}
    assert by["x"]["state"] == "expired" and by["tiktok"]["state"] == "missing"
    assert {(n["platform"], n["state"]) for n in sent} == {
        ("x", "expired"),
        ("tiktok", "missing"),
        ("instagram", "missing"),
    }
    assert all(set(n) == {"platform", "state", "checked_at", "action"} for n in sent)
    assert all(n["action"] == store.RELOGIN_HINT for n in sent)
    sent.clear()
    health.run_checks(st, sd, env=env, http=redirect, notify=sent.append, now=NOW + 20)
    assert sent == []  # no change, no notification
    rows = health.run_checks(st, sd, env={}, http=redirect, notify=sent.append, now=NOW + 30)
    assert {r["platform"]: r for r in rows}["x"]["state"] == "error"
    for p in sd.iterdir():
        text = p.read_text()
        assert X_AUTH not in text and X_CT0 not in text


def test_run_checks_rereads_store_before_reporting_expired(tmp_path):
    """A Save that lands while the check runs must not end up reported (and notified) as expired."""
    priv, pub = crypto.generate_keypair()
    st, sd = tmp_path / "store", tmp_path / "status"
    s = store.SessionStore(st)
    cookies = extract_platform_cookies(browser_jar(), "x", now=NOW)
    s.write("x", cookies, pub, "browser", now=NOW)
    calls = []

    def http(url, headers):
        calls.append(url)
        if len(calls) == 1:  # the old session is rejected, and the owner saves a new one right then
            s.write("x", cookies, pub, "browser", now=NOW + 5)
            return resp(302, {"Location": "/i/flow/login"})
        return resp(200)

    sent = []
    rows = health.run_checks(
        st, sd, platforms=["x"], env={"SESSION_ENCRYPTION_KEY": priv}, http=http, notify=sent.append, now=NOW + 10
    )
    assert rows[0]["state"] == "ok" and len(calls) == 2 and sent == []


def test_run_checks_rechecks_at_most_once(tmp_path):
    priv, pub = crypto.generate_keypair()
    st, sd = tmp_path / "store", tmp_path / "status"
    s = store.SessionStore(st)
    cookies = extract_platform_cookies(browser_jar(), "x", now=NOW)
    s.write("x", cookies, pub, "browser", now=NOW)
    calls = []

    def http(url, headers):  # a new save lands during every probe, and each is rejected
        calls.append(url)
        s.write("x", cookies, pub, "browser", now=NOW + len(calls))
        return resp(302, {"Location": "/i/flow/login"})

    rows = health.run_checks(st, sd, platforms=["x"], env={"SESSION_ENCRYPTION_KEY": priv}, http=http, now=NOW + 10)
    assert rows[0]["state"] == "expired" and len(calls) == 2


def test_classify_instagram():
    login = {"Location": "https://www.instagram.com/accounts/login/?next=%2Faccounts%2Fedit%2F"}
    assert health.classify("instagram", *resp(200)).state == "ok"
    assert health.classify("instagram", *resp(302, login)).state == "expired"
    assert health.classify("instagram", *resp(302, {"Location": "https://www.instagram.com/"})).state == "unknown"
    assert health.classify("instagram", *resp(429)).state == "unknown"
    assert health.get_platform("instagram").probe_url == "https://www.instagram.com/accounts/edit/"


def test_watch_runs_all_then_requested_platforms(tmp_path):
    from lss.sessions import usage

    st, sd, rq = tmp_path / "store", tmp_path / "status", tmp_path / "req"
    t = [0.0]
    seen = []

    def sleep(sec):
        t[0] += sec
        if len(seen) == 1 and t[0] >= 10:
            usage.request_check(rq, "instagram", now=1.0)
            usage.request_check(rq, "x", now=1.0)

    health.watch(
        st, sd, rq, env={}, http=None, interval=100, poll=5, sleep=sleep, clock=lambda: t[0], rounds=30,
        on_rows=lambda rows: seen.append([r["platform"] for r in rows]),
    )  # fmt: skip
    # t=0 all; t=10 the two requests; t=100 all again (rounds 30 * 5 s = 150 s)
    assert seen[0] == ["x", "tiktok", "instagram"]
    assert seen[1] == ["x", "instagram"]
    assert seen[2] == ["x", "tiktok", "instagram"] and len(seen) == 3
