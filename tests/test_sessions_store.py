import json
import os
import stat

import pytest

from lss.sessions import crypto, store
from lss.sessions.cookies import extract_platform_cookies
from sessions_fixtures import NOW, X_AUTH, X_CT0, browser_jar


@pytest.fixture
def keys():
    return crypto.generate_keypair()


@pytest.fixture
def x_cookies():
    return extract_platform_cookies(browser_jar(), "x", now=NOW)


def test_write_read_one_file_per_platform(tmp_path, keys, x_cookies):
    priv, pub = keys
    s = store.SessionStore(tmp_path)
    saved = s.write("x", x_cookies, pub, source="browser", now=NOW)
    assert saved.cookie_count == 3
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert files == ["x/meta.json", "x/session.enc"]
    raw = (tmp_path / "x" / "session.enc").read_bytes()
    assert X_AUTH.encode() not in raw and X_CT0.encode() not in raw
    meta = json.loads((tmp_path / "x" / "meta.json").read_text())
    assert meta == {"platform": "x", "saved_at": store.iso(NOW), "source": "browser", "cookies": 3, "format": 1}
    assert X_AUTH not in json.dumps(meta) and "auth_token" not in json.dumps(meta)
    assert stat.S_IMODE(os.stat(tmp_path / "x" / "session.enc").st_mode) == 0o640
    back = s.read("x", priv)
    assert sorted(c.name for c in back) == ["auth_token", "ct0", "guest_id"]
    assert next(c for c in back if c.name == "auth_token").value == X_AUTH


def test_file_moved_to_other_platform_does_not_decrypt(tmp_path, keys, x_cookies):
    priv, pub = keys
    s = store.SessionStore(tmp_path)
    s.write("x", x_cookies, pub, source="browser", now=NOW)
    (tmp_path / "tiktok").mkdir()
    (tmp_path / "tiktok" / "session.enc").write_bytes((tmp_path / "x" / "session.enc").read_bytes())
    with pytest.raises(crypto.CryptoError):
        s.read("tiktok", priv)


def test_overwrite_is_atomic_and_leaves_no_temp(tmp_path, keys, x_cookies):
    _, pub = keys
    s = store.SessionStore(tmp_path)
    s.write("x", x_cookies, pub, source="browser", now=NOW)
    s.write("x", x_cookies[:2], pub, source="upload", now=NOW + 5)
    assert sorted(p.name for p in (tmp_path / "x").iterdir()) == ["meta.json", "session.enc"]
    assert s.meta("x")["source"] == "upload"


def test_audit_log_has_only_allowed_fields(tmp_path):
    store.audit(tmp_path, "x", "save", True, now=NOW)
    store.audit(tmp_path, "tiktok", "upload", False, now=NOW)
    lines = [json.loads(line) for line in (tmp_path / "audit.log").read_text().splitlines()]
    assert lines[0] == {"ts": store.iso(NOW), "platform": "x", "action": "save", "ok": True}
    assert all(set(d) == {"ts", "platform", "action", "ok"} for d in lines)


def test_status_merge(tmp_path, keys, x_cookies):
    _, pub = keys
    st, sd = tmp_path / "store", tmp_path / "status"
    s = store.SessionStore(st)
    rows = {r["platform"]: r for r in store.combined_status(st, sd)}
    assert rows["x"]["state"] == "missing" and rows["tiktok"]["state"] == "missing"
    s.write("x", x_cookies, pub, source="browser", now=NOW)
    assert {r["platform"]: r for r in store.combined_status(st, sd)}["x"]["state"] == "saved"
    store.write_status(sd, "x", "ok", None, now=NOW + 10)
    assert {r["platform"]: r for r in store.combined_status(st, sd)}["x"]["state"] == "ok"
    store.write_status(sd, "x", "expired", "redirected to login", now=NOW + 20)
    row = {r["platform"]: r for r in store.combined_status(st, sd)}["x"]
    assert row["state"] == "expired" and row["reason"] == "redirected to login"
    s.write("x", x_cookies, pub, source="browser", now=NOW + 30)  # a fresh save beats an older check
    assert {r["platform"]: r for r in store.combined_status(st, sd)}["x"]["state"] == "saved"
    with pytest.raises(ValueError):
        store.write_status(sd, "x", "great", None)


def test_load_for_consumer_never_raises(tmp_path, keys, x_cookies):
    priv, pub = keys
    st, sd = tmp_path / "store", tmp_path / "status"
    env = {"SESSION_ENCRYPTION_KEY": priv}
    r = store.load_for_consumer("x", st, sd, env=env)
    assert r.cookies is None and r.reason == "session_missing"
    store.SessionStore(st).write("x", x_cookies, pub, source="browser", now=NOW)
    assert store.load_for_consumer("x", st, sd, env={}).reason == "session_key_missing"
    other, _ = crypto.generate_keypair()
    assert store.load_for_consumer("x", st, sd, env={"SESSION_ENCRYPTION_KEY": other}).reason == "session_unreadable"
    ok = store.load_for_consumer("x", st, sd, env=env)
    assert ok.reason is None and {c.name for c in ok.cookies} >= {"auth_token", "ct0"}
    store.write_status(sd, "x", "expired", "redirected to login", now=NOW + 60)
    exp = store.load_for_consumer("x", st, sd, env=env)
    assert exp.cookies is None and exp.reason == "session_expired"
    assert store.load_for_consumer("myspace", st, sd, env=env).reason == "unknown_platform"


def test_load_carries_saved_at_and_relogin_hint(tmp_path, keys, x_cookies):
    priv, pub = keys
    st, sd = tmp_path / "store", tmp_path / "status"
    env = {"SESSION_ENCRYPTION_KEY": priv}
    missing = store.load_for_consumer("x", st, sd, env=env)
    assert missing.saved_at is None and missing.hint == store.RELOGIN_HINT
    store.SessionStore(st).write("x", x_cookies, pub, source="browser", now=NOW)
    ok = store.load_for_consumer("x", st, sd, env=env)
    assert ok.saved_at == store.iso(NOW) and ok.hint is None
    assert X_AUTH not in repr(ok) and X_AUTH not in store.RELOGIN_HINT


def test_reload_after_auth_failure_rereads_the_store_first(tmp_path, keys, x_cookies):
    """rclone pattern: before declaring a session dead, re-read the store (someone may have saved a new one)."""
    priv, pub = keys
    st, sd = tmp_path / "store", tmp_path / "status"
    env = {"SESSION_ENCRYPTION_KEY": priv}
    s = store.SessionStore(st)
    s.write("x", x_cookies, pub, source="browser", now=NOW)
    first = store.load_for_consumer("x", st, sd, env=env)
    assert first

    # The platform rejected these cookies and nobody saved since: expired, with the next step.
    again = store.reload_after_auth_failure("x", first, st, sd, env=env)
    assert again.cookies is None and again.reason == "session_expired" and again.hint == store.RELOGIN_HINT

    # The owner saved a new session meanwhile (even after a check marked the old one expired): use it.
    store.write_status(sd, "x", "expired", "redirected to login", now=NOW + 10)
    s.write("x", x_cookies, pub, source="browser", now=NOW + 20)
    fresh = store.reload_after_auth_failure("x", first, st, sd, env=env)
    assert fresh and fresh.reason is None and fresh.saved_at == store.iso(NOW + 20)

    # Never raises, whatever it is given.
    assert store.reload_after_auth_failure("myspace", first, st, sd, env=env).reason == "unknown_platform"
    assert store.reload_after_auth_failure("x", store.SessionLoad(None, "session_missing"), st, sd, env={}).reason
