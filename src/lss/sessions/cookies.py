"""Cookie type, per-platform extraction from the browser, and Netscape cookies.txt parsing.

Values never appear in repr(), str(), or any error message: errors name cookies and line numbers only.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from lss.sessions.platforms import Platform, domain_matches, get_platform

MAX_COOKIES_TXT_BYTES = 256 * 1024
_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")  # RFC 6265 token
_BAD_VALUE_RE = re.compile(r"[\x00-\x20\x7f;\"\\]")


class CookieError(ValueError):
    """A cookie problem. `code` is stable; the message never contains a cookie value."""

    def __init__(self, code: str, message: str, missing: list[str] | None = None):
        super().__init__(message)
        self.code = code
        self.missing = missing or []


@dataclass(frozen=True)
class Cookie:
    name: str
    value: str = field(repr=False)
    domain: str
    path: str = "/"
    expires: float | None = None  # epoch seconds; None = session cookie
    secure: bool = True
    http_only: bool = False
    same_site: str | None = None

    def __str__(self) -> str:
        return f"Cookie({self.name} @ {self.domain})"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "domain": self.domain,
            "path": self.path,
            "expires": self.expires,
            "secure": self.secure,
            "httpOnly": self.http_only,
            "sameSite": self.same_site,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Cookie:
        exp = d.get("expires")
        return cls(
            name=str(d["name"]),
            value=str(d["value"]),
            domain=str(d["domain"]),
            path=str(d.get("path") or "/"),
            expires=None if exp is None or float(exp) <= 0 else float(exp),
            secure=bool(d.get("secure", True)),
            http_only=bool(d.get("httpOnly", False)),
            same_site=d.get("sameSite"),
        )

    def expired(self, now: float) -> bool:
        return self.expires is not None and self.expires <= now


def _dedupe(cookies: Iterable[Cookie]) -> list[Cookie]:
    out: dict[tuple[str, str, str], Cookie] = {}
    for c in cookies:
        out[(c.name, c.domain.lower(), c.path)] = c
    return list(out.values())


def check_required(cookies: list[Cookie], platform: Platform, now: float) -> None:
    present = {c.name: c for c in cookies}
    missing = [n for n in platform.required if n not in present]
    if missing:
        raise CookieError(
            "not_logged_in",
            f"{platform.label}: not logged in (missing {', '.join(missing)})",
            missing=missing,
        )
    expired = [n for n in platform.required if present[n].expired(now)]
    if expired:
        raise CookieError("expired", f"{platform.label}: session expired ({', '.join(expired)})", missing=expired)


def extract_platform_cookies(raw: Iterable[dict], platform: str | Platform, now: float | None = None) -> list[Cookie]:
    """Keep only `platform`'s cookies from a browser jar (CDP `Storage.getCookies` dicts)."""
    p = get_platform(platform) if isinstance(platform, str) else platform
    now = time.time() if now is None else now
    kept = [Cookie.from_dict(c) for c in raw if domain_matches(str(c.get("domain", "")), p.cookie_domains)]
    kept = _dedupe(c for c in kept if not c.expired(now) or c.name in p.required)
    check_required(kept, p, now)
    return kept


@dataclass
class ParseResult:
    cookies: list[Cookie]
    dropped_other_domains: int


def _bool_field(v: str, lineno: int, what: str) -> bool:
    if v.upper() == "TRUE":
        return True
    if v.upper() == "FALSE":
        return False
    raise CookieError("bad_format", f"line {lineno}: {what} must be TRUE or FALSE")


def parse_netscape(text: str, platform: str | Platform, now: float | None = None) -> ParseResult:
    """Parse and validate a Netscape cookies.txt; keep only `platform`'s cookies."""
    p = get_platform(platform) if isinstance(platform, str) else platform
    now = time.time() if now is None else now
    if len(text.encode("utf-8", "replace")) > MAX_COOKIES_TXT_BYTES:
        raise CookieError("too_large", f"cookies.txt is larger than {MAX_COOKIES_TXT_BYTES // 1024} KiB")
    kept: list[Cookie] = []
    dropped = 0
    seen = 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        line = line.rstrip("\r")
        http_only = False
        if line.startswith("#HttpOnly_"):
            http_only, line = True, line[len("#HttpOnly_") :]
        elif not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 7:
            raise CookieError("bad_format", f"line {lineno}: expected 7 tab-separated fields, got {len(fields)}")
        domain, _subdomains, path, secure, expires, name, value = fields
        _bool_field(_subdomains, lineno, "include-subdomains")
        is_secure = _bool_field(secure, lineno, "secure")
        try:
            exp = int(expires)
        except ValueError:
            raise CookieError("bad_format", f"line {lineno}: expiry must be an integer (epoch seconds)") from None
        if not domain or " " in domain:
            raise CookieError("bad_format", f"line {lineno}: bad domain")
        if not _NAME_RE.match(name):
            raise CookieError("bad_format", f"line {lineno}: bad cookie name")
        if _BAD_VALUE_RE.search(value):
            raise CookieError("bad_format", f"line {lineno}: cookie {name} has a character not allowed in a value")
        seen += 1
        if not domain_matches(domain, p.cookie_domains):
            dropped += 1
            continue
        c = Cookie(
            name=name,
            value=value,
            domain=domain,
            path=path or "/",
            expires=float(exp) if exp > 0 else None,
            secure=is_secure,
            http_only=http_only,
        )
        if c.expired(now) and c.name not in p.required:
            continue
        kept.append(c)
    if not seen:
        raise CookieError("empty", "cookies.txt has no cookies")
    if not kept:
        raise CookieError("no_platform_cookies", f"cookies.txt has no {p.label} cookies")
    kept = _dedupe(kept)
    check_required(kept, p, now)
    return ParseResult(kept, dropped)


def to_netscape(cookies: Iterable[Cookie]) -> str:
    lines = ["# Netscape HTTP Cookie File", "# written by lss sessions export"]
    for c in cookies:
        prefix = "#HttpOnly_" if c.http_only else ""
        sub = "TRUE" if c.domain.startswith(".") else "FALSE"
        exp = int(c.expires) if c.expires else 0
        lines.append(
            "\t".join([prefix + c.domain, sub, c.path, "TRUE" if c.secure else "FALSE", str(exp), c.name, c.value])
        )
    return "\n".join(lines) + "\n"


def cookie_header(cookies: Iterable[Cookie]) -> str:
    return "; ".join(f"{c.name}={c.value}" for c in cookies)
