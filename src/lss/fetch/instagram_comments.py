"""Instagram comments with a logged-in session: like counts, reply counts, replies of the top comments.

Anonymous yt-dlp gets 3-12 top-level comments of a reel, without like counts. With the owner's saved
session (session-login, #26) this source reads the comment list the Instagram web client reads:

    GET https://www.instagram.com/api/v1/media/<pk>/comments/?can_support_threading=true&permalink_enabled=false
        [&min_id=<next_min_id>]                    -> {"comments": [...], "has_more_comments", "next_min_id"}
    GET https://www.instagram.com/api/v1/media/<pk>/comments/<comment pk>/child_comments/
        -> {"child_comments": [...], "has_more_tail_child_comments", "next_max_child_cursor"}

Each comment: pk, text, created_at, comment_like_count, child_comment_count, user.username. <pk> is the reel's
shortcode decoded from base64url (the same as yt-dlp's `_id_to_pk`).

Rules (owner, 2026-12-15): up to 150 top-level comments, then replies of the 5 most liked (<= 3 each, v4);
at most one request a second, stop early, never retry, never follow a login or challenge redirect, never
solve a challenge. Any refusal (login wall, checkpoint, 429) ends the session attempt: the bundle falls back
to anonymous yt-dlp and adds the job warning `comments_anonymous`. The session is used only for these
comment requests; the video download stays anonymous.

Cookie values never reach a log or an exception message: errors carry an HTTP status and a short code only.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from lss.fetch.comments import CommentOptions

API_BASE = "https://www.instagram.com/api/v1"
WEB_APP_ID = "936619743392459"  # the web client's app id (as in yt-dlp)
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
MAX_BODY = 4 * 1024 * 1024
_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_SHORTCODE_RE = re.compile(r"instagram\.com/(?:[A-Za-z0-9_.]+/)?(?:p|reels?|tv)/([A-Za-z0-9_-]+)")

WARNING = "comments_anonymous"  # job warning when the session could not be used
SOURCE_NAME = "instagram_session"
RATE_LIMIT_COOLDOWN = 3600.0  # after a 429, don't use the session for this long

HttpFn = Callable[[str, dict], tuple[int, dict, bytes]]


@dataclass(frozen=True)
class Limits:
    max_top_level: int = 150  # collected before ranking; comments.json keeps the request's `top`
    reply_threads: int = 5  # replies are fetched for this many of the most liked comments
    max_replies: int = 3  # per thread (script v4: was 10)
    max_requests: int = 20  # hard cap per reel
    min_interval: float = 1.0  # seconds between requests


class CommentSourceSkipped(Exception):
    """The source could not be used for this post; the bundle tries the next source and records `warning`."""

    def __init__(self, reason: str, warning: str | None = WARNING):
        super().__init__(reason)
        self.reason = reason
        self.warning = warning


class Refused(Exception):
    """Instagram refused a request. `result` is a usage result: expired | rate_limited | error."""

    def __init__(self, result: str, reason: str):
        super().__init__(reason)
        self.result = result
        self.reason = reason


# --- pure helpers ----------------------------------------------------------------------------


def shortcode_of(url: str, info: Mapping | None = None) -> str | None:
    m = _SHORTCODE_RE.search(url or "")
    if m:
        return m.group(1)
    sc = (info or {}).get("id")
    return sc if isinstance(sc, str) and re.fullmatch(r"[A-Za-z0-9_-]+", sc) else None


def media_pk(shortcode: str) -> str:
    """Shortcode -> numeric media id. Shortcodes of private posts carry a 28-character suffix, dropped here."""
    if len(shortcode) > 28:
        shortcode = shortcode[:-28]
    n = 0
    for ch in shortcode:
        n = n * 64 + _ALPHABET.index(ch)
    return str(n)


def _login_redirect(location: str) -> bool:
    path = urllib.parse.urlsplit(location).path or "/"
    return path == "/" or any(path.startswith(p) for p in ("/accounts/login", "/challenge", "/checkpoint"))


def classify(status: int, headers: Mapping[str, str], body: bytes) -> tuple[str, str | None, dict | None]:
    """(result, reason, json): result ok | expired | rate_limited | error. Never echoes the body."""
    if status in (301, 302, 303, 307, 308):
        if _login_redirect(headers.get("location") or ""):
            return "expired", "redirected to the login page", None
        return "error", f"unexpected redirect (HTTP {status})", None
    if status == 429:
        return "rate_limited", "HTTP 429", None
    try:
        data = json.loads(body) if body else None
    except ValueError:
        data = None
    data = data if isinstance(data, dict) else {}
    message = str(data.get("message") or "").lower()
    if data.get("require_login") or message == "login_required":
        return "expired", "login required", None
    if "checkpoint" in message or "challenge" in message or data.get("checkpoint_url"):
        return "expired", "checkpoint: log in on the session-login page and confirm it is you", None
    if data.get("spam") or "please wait" in message:
        return "rate_limited", "asked to wait", None
    if status in (401, 403):
        return "expired", f"HTTP {status}", None
    if status != 200:
        return "error", f"HTTP {status}", None
    if not data:
        return "error", "response is not a JSON object", None
    if data.get("status") not in (None, "ok"):
        return "error", "status is not ok", None
    return "ok", None, data


def _comment(c: Mapping) -> dict | None:
    pk = c.get("pk") or c.get("id")
    if pk is None:
        return None
    user = c.get("user") if isinstance(c.get("user"), Mapping) else {}
    like = c.get("comment_like_count")
    replies = c.get("child_comment_count")
    created = c.get("created_at")
    return {
        "id": str(pk),
        "author": user.get("username"),
        "text": c.get("text") or "",
        "like_count": int(like) if isinstance(like, int | float) else 0,
        "reply_count": int(replies) if isinstance(replies, int | float) else 0,
        "timestamp": created if isinstance(created, int | float) else None,
        "replies": [],
    }


def _by_likes(nodes: list[dict]) -> list[dict]:
    return sorted(nodes, key=lambda n: (-n["like_count"], n["timestamp"] or 0))


# --- HTTP ------------------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def urllib_http(timeout: float = 20.0, proxy: str | None = None) -> HttpFn:
    """GET without following redirects (a login redirect must be seen, not followed)."""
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


class Client:
    """Polite GETs with the session's cookies: >= min_interval apart, at most max_requests."""

    def __init__(
        self,
        cookies,
        http: HttpFn,
        referer: str,
        limits: Limits = Limits(),
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        jar = {c.name: c.value for c in cookies}
        self._headers = {
            "Cookie": "; ".join(f"{c.name}={c.value}" for c in cookies),
            "User-Agent": USER_AGENT,
            "Accept": "*/*",
            "X-IG-App-ID": WEB_APP_ID,
            "X-Requested-With": "XMLHttpRequest",
            "X-CSRFToken": jar.get("csrftoken", ""),
            "Referer": referer,
            "Origin": "https://www.instagram.com",
            # Without these the web API answers with the HTML app page instead of JSON (checked 2026-12-15).
            "X-ASBD-ID": "129477",
            "X-IG-WWW-Claim": "0",
            "Sec-Fetch-Site": "same-origin",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Dest": "empty",
            "Accept-Language": "en-US,en;q=0.9",
        }
        self.http = http
        self.limits = limits
        self.sleep = sleep
        self.clock = clock
        self.requests = 0
        self._last: float | None = None

    def __repr__(self) -> str:  # never show the headers
        return f"Client(requests={self.requests})"

    @property
    def budget_left(self) -> int:
        return self.limits.max_requests - self.requests

    def get(self, path: str, params: Mapping[str, str] | None = None) -> dict:
        if self.budget_left <= 0:
            raise Refused("error", "request budget used up")
        if self._last is not None:
            wait = self.limits.min_interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        url = API_BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
        self.requests += 1
        try:
            status, headers, body = self.http(url, dict(self._headers))
        except Exception as e:  # noqa: BLE001 - the text may echo the request; report the type only
            raise Refused("error", f"request failed ({type(e).__name__})") from None
        finally:
            self._last = self.clock()
        result, reason, data = classify(status, headers, body)
        if result != "ok":
            raise Refused(result, reason or result)
        return data


def _page_params(cursor_name: str | None = None, cursor: str | None = None) -> dict[str, str]:
    params = {"can_support_threading": "true", "permalink_enabled": "false"}
    if cursor_name and cursor:
        params[cursor_name] = cursor
    return params


def collect(client: Client, pk: str) -> tuple[list[dict], dict]:
    """Top-level comments (up to limits.max_top_level), then replies of the most liked threads.

    Returns (comments sorted by likes, each with its replies sorted by likes, stats). A refusal on the first
    page raises Refused; a refusal later keeps what was collected (stats["stopped"] says why it stopped).
    """
    lim = client.limits
    base = f"/media/{pk}/comments/"
    params = _page_params()
    seen: dict[str, dict] = {}
    pages = 0
    stopped = None
    # Keep requests for the reply threads in the budget.
    while len(seen) < lim.max_top_level and client.budget_left > lim.reply_threads:
        try:
            page = client.get(base, params)
        except Refused as e:
            if pages == 0:
                raise
            stopped = e.reason
            break
        pages += 1
        new = 0
        for raw in page.get("comments") or []:
            node = _comment(raw) if isinstance(raw, Mapping) else None
            if node is None or node["id"] in seen:
                continue
            for r in raw.get("preview_child_comments") or []:
                child = _comment(r) if isinstance(r, Mapping) else None
                if child is not None:
                    node["replies"].append(child)
            seen[node["id"]] = node
            new += 1
            if len(seen) >= lim.max_top_level:
                break
        more = page.get("has_more_comments") or page.get("has_more_headload_comments")
        cursor_min, cursor_max = page.get("next_min_id"), page.get("next_max_id")
        if not new or not more or not (cursor_min or cursor_max):
            break  # stop early: last page, or a page with nothing new
        params = _page_params("min_id", cursor_min) if cursor_min else _page_params("max_id", cursor_max)

    top = _by_likes(list(seen.values()))
    threads = 0
    for node in top[: lim.reply_threads]:
        if stopped or node["reply_count"] <= len(node["replies"]) or client.budget_left <= 0:
            continue
        try:
            page = client.get(f"{base}{node['id']}/child_comments/")
        except Refused as e:
            stopped = e.reason
            break
        threads += 1
        have = {r["id"] for r in node["replies"]}
        for raw in page.get("child_comments") or []:
            child = _comment(raw) if isinstance(raw, Mapping) else None
            if child is not None and child["id"] not in have:
                node["replies"].append(child)
                have.add(child["id"])
    for node in top:
        node["replies"] = _by_likes(node["replies"])[: lim.max_replies]
    stats = {"pages": pages, "reply_threads": threads, "requests": client.requests, "stopped": stopped}
    return top, stats


# --- the comment source ----------------------------------------------------------------------


def _parse_iso(s: str | None) -> float | None:
    try:
        return datetime.fromisoformat(s).timestamp() if s else None
    except ValueError:
        return None


class InstagramSessionComments:
    """CommentSource: Instagram comments read with the saved session; ranked by likes, replies of the top 5.

    Raises CommentSourceSkipped (-> anonymous yt-dlp fallback + warning `comments_anonymous`) when there is
    no usable session or Instagram refuses. Records each use in the session usage folder.
    """

    name = SOURCE_NAME
    platform_sorted = False
    max_depth = 1
    ranks_by_likes = True

    def __init__(
        self,
        limits: Limits = Limits(),
        *,
        http: HttpFn | None = None,
        loader: Callable[[], object] | None = None,
        reloader: Callable[[object], object] | None = None,
        usage_dir: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], float] = time.time,
    ):
        self.limits = limits
        self._http = http
        self._loader = loader
        self._reloader = reloader
        self._usage_dir = usage_dir
        self._env = env
        self.sleep, self.clock, self.now = sleep, clock, now

    # Session plumbing. lss.sessions needs `cryptography` (extra [sessions]) only when a session is read.
    def _usage_root(self) -> Path:
        if self._usage_dir is not None:
            return Path(self._usage_dir)
        from lss.sessions.usage import usage_root

        return usage_root(self._env)

    def _load(self):
        if self._loader is not None:
            return self._loader()
        from lss.sessions import load_for_consumer

        return load_for_consumer("instagram", env=self._env, usage_dir=self._usage_root())

    def _reload(self, previous):
        if self._reloader is not None:
            return self._reloader(previous)
        from lss.sessions import reload_after_auth_failure

        return reload_after_auth_failure("instagram", previous, env=self._env, usage_dir=self._usage_root())

    def _record(self, result: str, reason: str | None) -> None:
        try:
            from lss.sessions.usage import record_use

            record_use(self._usage_root(), "instagram", result, reason, consumer="fetch", now=self.now())
        except Exception:  # noqa: BLE001 - reporting must never fail the job
            pass

    def _cooling_down(self) -> bool:
        try:
            from lss.sessions.usage import read_use

            use = read_use(self._usage_root(), "instagram")
        except Exception:  # noqa: BLE001
            return False
        if not use or use.get("result") != "rate_limited":
            return False
        used = _parse_iso(use.get("used_at"))
        return used is not None and self.now() - used < RATE_LIMIT_COOLDOWN

    # CommentSource
    def ydl_params(self, platform: str, opts: CommentOptions) -> dict:
        return {}

    def fetch(self, url: str, info: dict, opts: CommentOptions) -> list[dict] | None:
        shortcode = shortcode_of(url, info)
        if not shortcode:
            raise CommentSourceSkipped("no Instagram shortcode in the URL", warning=None)
        loaded = self._load()
        if not loaded:
            raise CommentSourceSkipped(f"no usable Instagram session ({getattr(loaded, 'reason', None)})")
        if self._cooling_down():
            raise CommentSourceSkipped("Instagram asked to slow down within the last hour; session not used")
        http = self._http or urllib_http()
        referer = f"https://www.instagram.com/reel/{shortcode}/"
        tried_newer = False
        while True:
            client = Client(loaded.cookies, http, referer, self.limits, self.sleep, self.clock)
            try:
                comments, stats = collect(client, media_pk(shortcode))
            except Refused as e:
                # One more try only with a session saved since this one was loaded, never the same one again.
                if e.result == "expired" and not tried_newer:
                    tried_newer = True
                    newer = self._reload(loaded)
                    if newer:
                        loaded = newer
                        continue
                self._record(e.result, e.reason)
                raise CommentSourceSkipped(f"Instagram refused the session: {e.reason}") from None
            self._record("ok", stats.get("stopped"))
            return comments
