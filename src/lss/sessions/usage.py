"""What consumers saw when they used a session, and "check now" requests from the session-login page.

Usage (written by consumers, e.g. the fetch service for Instagram comments; read by session-login and
`load_for_consumer`):
  <usage>/<platform>/last_use.json   {"platform", "used_at", "result", "reason", "consumer"}

`result` is one of RESULTS. A consumer never writes the store or the health status: it reports what the
platform answered, and `store.combined_status` shows `expired` when the newest event is a rejected use.
Each consumer mounts only its own platform's subfolder (read-write); nothing in it is secret.

Check requests (written by session-login, taken by `lss sessions check --watch`):
  <requests>/<platform>.json         {"platform", "requested_at", "ts"}
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from lss.sessions.platforms import PLATFORMS, get_platform

DEFAULT_USAGE = "/usage"
DEFAULT_REQUESTS = "/requests"
USE_FILE = "last_use.json"
# ok: the platform answered as logged in. expired: login wall or checkpoint (a person must log in again).
# rate_limited: HTTP 429 or "please wait" (the session may be fine). error: anything else (not the session's fault).
RESULTS = ("ok", "expired", "rate_limited", "error")
MIN_CHECK_INTERVAL = 60.0  # seconds between two "check now" requests for one platform


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def usage_root(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("LSS_SESSION_USAGE") or DEFAULT_USAGE)


def requests_root(env: Mapping[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("LSS_SESSION_REQUESTS") or DEFAULT_REQUESTS)


def _write_json(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict | None:
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return row if isinstance(row, dict) else None


def record_use(
    root: str | Path,
    platform: str,
    result: str,
    reason: str | None = None,
    consumer: str | None = None,
    now: float | None = None,
) -> dict | None:
    """Write the consumer's last use. Returns None instead of raising on a read-only or missing mount."""
    if result not in RESULTS:
        raise ValueError(f"unknown result {result!r}")
    p = get_platform(platform)
    row = {
        "platform": p.name,
        "used_at": _iso(time.time() if now is None else now),
        "result": result,
        "reason": str(reason)[:200] if reason else None,
        "consumer": consumer,
    }
    try:
        _write_json(Path(root) / p.name / USE_FILE, row)
    except OSError:
        return None
    return row


def read_use(root: str | Path | None, platform: str) -> dict | None:
    if root is None or platform not in PLATFORMS:
        return None
    row = _read_json(Path(root) / platform / USE_FILE)
    return row if row and row.get("result") in RESULTS else None


def request_check(root: str | Path, platform: str, now: float | None = None) -> tuple[bool, float]:
    """Ask the checker to test `platform` soon. Returns (accepted, seconds to wait before the next request)."""
    p = get_platform(platform)
    now = time.time() if now is None else now
    path = Path(root) / f"{p.name}.json"
    old = _read_json(path)
    if old and isinstance(old.get("ts"), int | float) and 0 <= now - old["ts"] < MIN_CHECK_INTERVAL:
        return False, MIN_CHECK_INTERVAL - (now - old["ts"])
    _write_json(path, {"platform": p.name, "requested_at": _iso(now), "ts": now})
    return True, 0.0


def pending_check(root: str | Path | None, platform: str) -> dict | None:
    if root is None or platform not in PLATFORMS:
        return None
    return _read_json(Path(root) / f"{platform}.json")


def take_requests(root: str | Path) -> list[str]:
    """Platforms with a pending check request; each request file is removed as it is taken."""
    out = []
    for name in PLATFORMS:
        path = Path(root) / f"{name}.json"
        if path.is_file():
            try:
                path.unlink()
            except OSError:
                continue
            out.append(name)
    return out
