"""Which cookies belong to which platform, what proves a login, and where to check it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Platform:
    name: str
    label: str
    cookie_domains: tuple[str, ...]  # base domains; a cookie matches the base or any subdomain of it
    required: tuple[str, ...]  # cookies a logged-in session must have
    login_url: str
    probe_url: str  # health check (lss.sessions.health); unverified until a real session exists


PLATFORMS: dict[str, Platform] = {
    "x": Platform(
        name="x",
        label="X",
        cookie_domains=("x.com", "twitter.com"),
        required=("auth_token", "ct0"),  # what twscrape needs (docs/research/comments-x-tiktok.md)
        login_url="https://x.com/i/flow/login",
        probe_url="https://x.com/settings/account",
    ),
    "tiktok": Platform(
        name="tiktok",
        label="TikTok",
        cookie_domains=("tiktok.com",),
        required=("sessionid",),
        login_url="https://www.tiktok.com/login",
        probe_url="https://www.tiktok.com/passport/web/account/info/",
    ),
    "instagram": Platform(
        name="instagram",
        label="Instagram",
        cookie_domains=("instagram.com",),
        required=("sessionid", "csrftoken", "ds_user_id"),
        login_url="https://www.instagram.com/accounts/login/",
        probe_url="https://www.instagram.com/accounts/edit/",  # logged out: redirect to /accounts/login/
    ),
}

# Cookie names whose values are credentials. Values of *every* cookie are treated as secret anyway;
# this list feeds the log redactor's pattern for text that did not come through our own types.
SENSITIVE_COOKIE_NAMES = frozenset(
    {
        "auth_token",
        "ct0",
        "kdt",
        "twid",
        "att",
        "auth_multi",
        "sessionid",
        "sessionid_ss",
        "sid_tt",
        "sid_guard",
        "sid_ucp_v1",
        "ssid_ucp_v1",
        "uid_tt",
        "uid_tt_ss",
        "msToken",
        "ttwid",
        "odin_tt",
        "tt_chain_token",
        "tt_csrf_token",
        "passport_csrf_token",
        "multi_sids",
        "cmpl_token",
        "s_v_web_id",
        "csrftoken",
        "ds_user_id",
        "rur",
        "shbid",
        "shbts",
        "ig_did",
    }
)


def get_platform(name: str) -> Platform:
    try:
        return PLATFORMS[name]
    except KeyError:
        raise ValueError(f"unknown platform {name!r}; expected one of {', '.join(PLATFORMS)}") from None


def domain_matches(cookie_domain: str, bases: tuple[str, ...]) -> bool:
    d = cookie_domain.strip().lower().lstrip(".")
    if not d:
        return False
    return any(d == b or d.endswith("." + b) for b in bases)
