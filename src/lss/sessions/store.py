"""Encrypted session store (one directory per platform), audit log, and health status.

Layout (docs/security/session-login.md section 3.4):
  <store>/<platform>/session.enc   sealed JSON list of cookies
  <store>/<platform>/meta.json     saved_at, source, cookie count (no names, no values)
  <store>/audit.log                {"ts", "platform", "action", "ok"} per line
  <status>/<platform>.json         {"platform", "state", "checked_at", "reason"}
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from lss.sessions import crypto
from lss.sessions.cookies import Cookie
from lss.sessions.platforms import PLATFORMS, get_platform

DEFAULT_STORE = "/sessions"
DEFAULT_STATUS = "/status"
STATES = ("ok", "expired", "missing", "unknown", "error")
SESSION_FILE = "session.enc"
META_FILE = "meta.json"
FORMAT = 1


def iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, UTC).isoformat(timespec="seconds")


def _parse_iso(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def store_root(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("LSS_SESSION_STORE") or DEFAULT_STORE)


def status_root(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("LSS_SESSION_STATUS") or DEFAULT_STATUS)


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o750)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class SavedSession:
    platform: str
    saved_at: str
    cookie_count: int


class SessionStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, platform: str) -> Path:
        return self.root / get_platform(platform).name

    def write(
        self, platform: str, cookies: list[Cookie], public_key: str, source: str, now: float | None = None
    ) -> SavedSession:
        p = get_platform(platform)
        plaintext = json.dumps([c.to_dict() for c in cookies], separators=(",", ":")).encode("utf-8")
        blob = crypto.seal(public_key, plaintext, p.name.encode("ascii"))
        d = self._dir(p.name)
        _atomic_write(d / SESSION_FILE, blob, 0o640)
        meta = {"platform": p.name, "saved_at": iso(now), "source": source, "cookies": len(cookies), "format": FORMAT}
        _atomic_write(d / META_FILE, (json.dumps(meta) + "\n").encode("utf-8"), 0o640)
        return SavedSession(p.name, meta["saved_at"], len(cookies))

    def read(self, platform: str, private_key: str) -> list[Cookie]:
        p = get_platform(platform)
        blob = (self._dir(p.name) / SESSION_FILE).read_bytes()
        data = json.loads(crypto.open_sealed(private_key, blob, p.name.encode("ascii")))
        return [Cookie.from_dict(d) for d in data]

    def meta(self, platform: str) -> dict | None:
        try:
            return json.loads((self._dir(platform) / META_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def exists(self, platform: str) -> bool:
        return (self._dir(platform) / SESSION_FILE).is_file()


def audit(root: str | Path, platform: str, action: str, ok: bool, now: float | None = None) -> None:
    """Append one audit line. Only platform, action, time and success: never names or values."""
    line = json.dumps({"ts": iso(now), "platform": platform, "action": action, "ok": bool(ok)})
    path = Path(root) / "audit.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o640)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_status(root: str | Path, platform: str, state: str, reason: str | None, now: float | None = None) -> dict:
    if state not in STATES:
        raise ValueError(f"unknown state {state!r}")
    p = get_platform(platform)
    row = {"platform": p.name, "state": state, "checked_at": iso(now), "reason": reason}
    _atomic_write(Path(root) / f"{p.name}.json", (json.dumps(row) + "\n").encode("utf-8"), 0o644)
    return row


def read_status(root: str | Path, platform: str) -> dict | None:
    try:
        return json.loads((Path(root) / f"{get_platform(platform).name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def combined_status(store: str | Path, status: str | Path, platforms: list[str] | None = None) -> list[dict]:
    """One row per platform: state is the last check, or `saved` if a save happened after it."""
    s = SessionStore(store)
    rows = []
    for name in platforms or list(PLATFORMS):
        meta = s.meta(name) if s.exists(name) else None
        st = read_status(status, name)
        row = {
            "platform": name,
            "label": get_platform(name).label,
            "saved_at": meta.get("saved_at") if meta else None,
            "source": meta.get("source") if meta else None,
            "checked_at": st.get("checked_at") if st else None,
            "reason": st.get("reason") if st else None,
        }
        if meta is None:
            row["state"] = "missing"
        elif st is None or (_parse_iso(meta.get("saved_at")) or 0) > (_parse_iso(st.get("checked_at")) or 0):
            row["state"] = "saved"
        else:
            row["state"] = st.get("state", "unknown")
        rows.append(row)
    return rows


# The one next step for a person when a session is missing or expired (notifications, CLI, consumers).
RELOGIN_HINT = "log in again on the session-login page and tap Save"


@dataclass(frozen=True)
class SessionLoad:
    cookies: list[Cookie] | None
    reason: str | None  # None when cookies are present
    saved_at: str | None = None  # when the stored session was saved; compare to spot a newer save

    def __bool__(self) -> bool:
        return self.cookies is not None

    @property
    def hint(self) -> str | None:
        return RELOGIN_HINT if self.reason in ("session_missing", "session_expired") else None


def load_for_consumer(
    platform: str,
    store: str | Path | None = None,
    status: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> SessionLoad:
    """Cookies for a consumer (comment sources, #21), or a reason. Never raises: jobs must not fail on this.

    Reasons: unknown_platform, session_missing, session_expired, session_key_missing, session_unreadable.
    """
    env = os.environ if env is None else env
    if platform not in PLATFORMS:
        return SessionLoad(None, "unknown_platform")
    s = SessionStore(store if store is not None else store_root(env))
    try:
        if not s.exists(platform):
            return SessionLoad(None, "session_missing")
        row = next(iter(combined_status(s.root, status if status is not None else status_root(env), [platform])))
        saved_at = row.get("saved_at")
        if row["state"] in ("expired", "missing"):
            reason = "session_expired" if row["state"] == "expired" else "session_missing"
            return SessionLoad(None, reason, saved_at)
        key = crypto.private_key_for(platform, env)
        if not key:
            return SessionLoad(None, "session_key_missing", saved_at)
        return SessionLoad(s.read(platform, key), None, saved_at)
    except Exception:  # noqa: BLE001 - any failure becomes a reason, never an exception or a value in a log
        return SessionLoad(None, "session_unreadable")


def reload_after_auth_failure(
    platform: str,
    previous: SessionLoad,
    store: str | Path | None = None,
    status: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> SessionLoad:
    """Call when the platform rejected `previous`'s cookies. Never raises.

    Re-reads the store first (the rclone pattern): if a newer session was saved since `previous` was loaded,
    returns it. Otherwise returns reason "session_expired" with `hint`, the person's next step.
    """
    if platform not in PLATFORMS:
        return SessionLoad(None, "unknown_platform")
    try:
        meta = SessionStore(store if store is not None else store_root(env)).meta(platform) or {}
        current = meta.get("saved_at")
        if current and (_parse_iso(current) or 0) > (_parse_iso(previous.saved_at) or 0):
            return load_for_consumer(platform, store, status, env)
        return SessionLoad(None, "session_expired", current or previous.saved_at)
    except Exception:  # noqa: BLE001
        return SessionLoad(None, "session_unreadable")
