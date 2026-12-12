"""Synthetic cookies for the session tests. Every value is made up; none comes from a real account."""

from __future__ import annotations

FAR_FUTURE = 4_102_444_800.0  # 2100-01-01
NOW = 1_800_000_000.0

X_AUTH = "synthetic-x-auth-token-0123456789abcdef"
X_CT0 = "synthetic-x-ct0-fedcba9876543210"
TT_SESSION = "synthetic-tiktok-sessionid-a1b2c3d4"
IG_SESSION = "synthetic-instagram-sessionid-9f8e7d6c"
OTHER_SECRET = "synthetic-google-sid-should-never-leave"


def cdp(name: str, value: str, domain: str, expires: float = FAR_FUTURE, **kw) -> dict:
    """A cookie as Chrome DevTools Protocol `Storage.getCookies` returns it."""
    return {
        "name": name,
        "value": value,
        "domain": domain,
        "path": kw.get("path", "/"),
        "expires": expires,
        "size": len(name) + len(value),
        "httpOnly": kw.get("httpOnly", True),
        "secure": kw.get("secure", True),
        "session": expires < 0,
        "sameSite": kw.get("sameSite", "None"),
    }


def browser_jar() -> list[dict]:
    """A browser jar after logging in to every platform, plus unrelated and lookalike cookies."""
    return [
        cdp("auth_token", X_AUTH, ".x.com"),
        cdp("ct0", X_CT0, ".x.com", httpOnly=False),
        cdp("guest_id", "v1%3Asynthetic", ".twitter.com"),
        cdp("sessionid", TT_SESSION, ".tiktok.com"),
        cdp("tt_csrf_token", "synthetic-csrf", "www.tiktok.com"),
        cdp("msToken", "synthetic-mstoken", ".tiktok.com", expires=-1),
        cdp("sessionid", IG_SESSION, ".instagram.com"),
        cdp("csrftoken", "synthetic-ig-csrf", ".instagram.com", httpOnly=False),
        cdp("ds_user_id", "1234567890", ".instagram.com", httpOnly=False),
        cdp("SID", OTHER_SECRET, ".google.com"),
        cdp("auth_token", "lookalike-should-not-match", ".notx.com"),
        cdp("sessionid", "lookalike-should-not-match", "tiktok.com.evil.example"),
        cdp("sessionid", "lookalike-should-not-match", ".notinstagram.com"),
    ]


NETSCAPE_X = (
    "# Netscape HTTP Cookie File\n"
    "# synthetic test data\n"
    "\n"
    f"#HttpOnly_.x.com\tTRUE\t/\tTRUE\t4102444800\tauth_token\t{X_AUTH}\n"
    f".x.com\tTRUE\t/\tTRUE\t4102444800\tct0\t{X_CT0}\n"
    ".x.com\tTRUE\t/\tFALSE\t0\tlang\ten\n"
    f".google.com\tTRUE\t/\tTRUE\t4102444800\tSID\t{OTHER_SECRET}\n"
)
