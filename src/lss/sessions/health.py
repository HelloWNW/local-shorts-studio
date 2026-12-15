"""Session health check: does each saved platform session still work?

Run daily and on demand (`lss sessions check`, compose service `session-check`). Writes
<status>/<platform>.json; notifies on a change to expired/missing. Probe rules are unverified until a real
session exists (docs/security/session-login.md section 7). An unclear answer is `unknown`, never `expired`.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from lss.sessions import crypto, store, usage
from lss.sessions.cookies import Cookie, CookieError, check_required, cookie_header
from lss.sessions.platforms import PLATFORMS, get_platform

log = logging.getLogger(__name__)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
MAX_BODY = 64 * 1024
HttpFn = Callable[[str, dict], tuple[int, dict, bytes]]


@dataclass(frozen=True)
class ProbeResult:
    state: str  # ok | expired | unknown
    reason: str | None = None


def _classify_x(status: int, headers: dict, body: bytes) -> ProbeResult:
    if status in (301, 302, 303, 307, 308):
        loc = headers.get("location", "").lower()
        if "login" in loc or "/i/flow" in loc or "logout" in loc:
            return ProbeResult("expired", "redirected to the login page")
        return ProbeResult("unknown", f"unexpected redirect (HTTP {status})")
    if status == 200:
        return ProbeResult("ok")
    if status == 401:
        return ProbeResult("expired", "HTTP 401")
    return ProbeResult("unknown", f"HTTP {status}")


def _classify_tiktok(status: int, headers: dict, body: bytes) -> ProbeResult:
    if status != 200:
        return ProbeResult("unknown", f"HTTP {status}")
    try:
        j = json.loads(body)
    except ValueError:
        return ProbeResult("unknown", "response is not JSON")
    data = j.get("data") if isinstance(j, dict) else None
    data = data if isinstance(data, dict) else {}
    if j.get("message") == "success" and (data.get("username") or data.get("user_id_str") or data.get("user_id")):
        return ProbeResult("ok")
    if j.get("message") == "error" or "expired" in str(data.get("name", "")).lower():
        return ProbeResult("expired", "account info says the session is not valid")
    return ProbeResult("unknown", "unrecognised account info response")


def _classify_instagram(status: int, headers: dict, body: bytes) -> ProbeResult:
    if status in (301, 302, 303, 307, 308):
        loc = headers.get("location", "").lower()
        if "/accounts/login" in loc or "/challenge" in loc:
            return ProbeResult("expired", "redirected to the login page")
        return ProbeResult("unknown", f"unexpected redirect (HTTP {status})")
    if status == 200:
        return ProbeResult("ok")
    return ProbeResult("unknown", f"HTTP {status}")


_CLASSIFIERS = {"x": _classify_x, "tiktok": _classify_tiktok, "instagram": _classify_instagram}


def classify(platform: str, status: int, headers: dict, body: bytes) -> ProbeResult:
    return _CLASSIFIERS[get_platform(platform).name](status, headers, body)


def check_platform(platform: str, cookies: list[Cookie], http: HttpFn | None, now: float | None = None) -> ProbeResult:
    p = get_platform(platform)
    now = time.time() if now is None else now
    try:
        check_required(cookies, p, now)
    except CookieError as e:
        return ProbeResult("expired", str(e))  # names only
    if http is None:
        return ProbeResult("unknown", "offline check only: required cookies present and not expired")
    try:
        status, headers, body = http(p.probe_url, {"Cookie": cookie_header(cookies), "User-Agent": USER_AGENT})
    except Exception as e:  # noqa: BLE001 - the exception text may echo headers; report the type only
        return ProbeResult("unknown", f"probe failed ({type(e).__name__})")
    return classify(p.name, status, headers, body)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def urllib_http(proxy: str | None, timeout: float = 15.0) -> HttpFn:
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"https": proxy, "http": proxy} if proxy else {}), _NoRedirect()
    )

    def http(url: str, headers: dict) -> tuple[int, dict, bytes]:
        req = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(req, timeout=timeout) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read(MAX_BODY)
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, e.read(MAX_BODY) if e.fp else b""

    return http


def webhook_notifier(url: str, proxy: str | None) -> Callable[[dict], None]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": proxy, "http": proxy} if proxy else {}))

    def notify(payload: dict) -> None:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            opener.open(req, timeout=10).close()
        except Exception as e:  # noqa: BLE001
            log.warning("notification failed for %s (%s)", payload.get("platform"), type(e).__name__)

    return notify


def run_checks(
    store_dir: str | Path,
    status_dir: str | Path,
    platforms: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    http: HttpFn | None = None,
    notify: Callable[[dict], None] | None = None,
    now: float | None = None,
) -> list[dict]:
    env = os.environ if env is None else env
    s = store.SessionStore(store_dir)
    rows = []
    for name in platforms or list(PLATFORMS):
        before = store.read_status(status_dir, name)
        # Re-read the store before reporting a bad state (the rclone pattern): a Save that landed while this
        # check ran gets checked too, instead of being reported, and notified, as expired. At most one recheck.
        for _attempt in range(2):
            saved_at = (s.meta(name) or {}).get("saved_at") if s.exists(name) else None
            state, reason = _check_one(s, name, env, http, now)
            if state not in ("expired", "missing"):
                break
            if ((s.meta(name) or {}).get("saved_at") if s.exists(name) else None) == saved_at:
                break
        row = store.write_status(status_dir, name, state, reason, now)
        rows.append(row)
        store.audit(store_dir, name, "check", state == "ok", now) if s.root.is_dir() and _writable(s.root) else None
        if notify and state in ("expired", "missing") and (before or {}).get("state") != state:
            notify({"platform": name, "state": state, "checked_at": row["checked_at"], "action": store.RELOGIN_HINT})
    return rows


def _check_one(s: store.SessionStore, name: str, env: Mapping[str, str], http: HttpFn | None, now: float | None):
    if not s.exists(name):
        return "missing", "no saved session"
    key = crypto.private_key_for(name, env)
    if not key:
        return "error", "session_key_missing"
    try:
        cookies = s.read(name, key)
    except Exception as e:  # noqa: BLE001
        return "error", f"session_unreadable ({type(e).__name__})"
    r = check_platform(name, cookies, http, now)
    return r.state, r.reason


def _writable(path: Path) -> bool:
    return os.access(path, os.W_OK)


def watch(
    store_dir: str | Path,
    status_dir: str | Path,
    requests_dir: str | Path,
    env: Mapping[str, str] | None = None,
    http: HttpFn | None = None,
    notify: Callable[[dict], None] | None = None,
    interval: float = 86400.0,
    poll: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    rounds: int | None = None,
    on_rows: Callable[[list[dict]], None] | None = None,
) -> None:
    """Long-running checker: every platform at start and then every `interval` seconds, plus any platform
    the session-login page asked for ("check now"), polled every `poll` seconds. `rounds` limits the polls
    (tests); None runs forever. One platform is checked at most once per poll, whatever the number of requests.
    """
    next_all = clock()
    done = 0
    while rounds is None or done < rounds:
        wanted: list[str] = []
        if clock() >= next_all:
            wanted = list(PLATFORMS)
            next_all = clock() + interval
            usage.take_requests(requests_dir)  # a full round answers pending requests too
        else:
            try:
                wanted = usage.take_requests(requests_dir)
            except OSError as e:
                log.warning("cannot read check requests (%s)", type(e).__name__)
        if wanted:
            rows = run_checks(store_dir, status_dir, wanted, env=env, http=http, notify=notify)
            if on_rows:
                on_rows(rows)
        done += 1
        if rounds is None or done < rounds:
            sleep(poll)
