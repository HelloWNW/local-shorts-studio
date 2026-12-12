import pytest

from lss.sessions.cookies import (
    Cookie,
    CookieError,
    cookie_header,
    extract_platform_cookies,
    parse_netscape,
    to_netscape,
)
from lss.sessions.platforms import PLATFORMS, domain_matches, get_platform
from sessions_fixtures import IG_SESSION, NETSCAPE_X, NOW, OTHER_SECRET, TT_SESSION, X_AUTH, X_CT0, browser_jar, cdp


def test_domain_matching():
    assert domain_matches(".x.com", ("x.com",))
    assert domain_matches("api.x.com", ("x.com",))
    assert domain_matches("X.COM", ("x.com",))
    assert not domain_matches("notx.com", ("x.com",))
    assert not domain_matches("x.com.evil.example", ("x.com",))
    assert not domain_matches("", ("x.com",))


def test_unknown_platform():
    with pytest.raises(ValueError):
        get_platform("facebook")
    assert set(PLATFORMS) == {"x", "tiktok", "instagram"}


def test_extract_x_only_x_cookies():
    cookies = extract_platform_cookies(browser_jar(), "x", now=NOW)
    names = sorted(c.name for c in cookies)
    assert names == ["auth_token", "ct0", "guest_id"]
    assert {c.domain for c in cookies} <= {".x.com", ".twitter.com"}
    assert all(c.value != OTHER_SECRET for c in cookies)


def test_extract_tiktok_only_tiktok_cookies():
    cookies = extract_platform_cookies(browser_jar(), "tiktok", now=NOW)
    assert sorted(c.name for c in cookies) == ["msToken", "sessionid", "tt_csrf_token"]
    assert next(c for c in cookies if c.name == "sessionid").value == TT_SESSION
    assert next(c for c in cookies if c.name == "msToken").expires is None  # session cookie


def test_extract_not_logged_in_names_only():
    jar = [cdp("guest_id", "v1", ".x.com"), cdp("ct0", X_CT0, ".x.com")]
    with pytest.raises(CookieError) as e:
        extract_platform_cookies(jar, "x", now=NOW)
    assert e.value.code == "not_logged_in"
    assert e.value.missing == ["auth_token"]
    assert X_CT0 not in str(e.value)


def test_extract_expired_required_cookie():
    jar = [cdp("auth_token", X_AUTH, ".x.com", expires=NOW - 10), cdp("ct0", X_CT0, ".x.com")]
    with pytest.raises(CookieError) as e:
        extract_platform_cookies(jar, "x", now=NOW)
    assert e.value.code == "expired"
    assert X_AUTH not in str(e.value)


def test_cookie_repr_hides_value():
    c = Cookie(name="auth_token", value=X_AUTH, domain=".x.com")
    assert X_AUTH not in repr(c)
    assert X_AUTH not in str(c)
    assert Cookie.from_dict(c.to_dict()) == c


def test_parse_netscape_x():
    res = parse_netscape(NETSCAPE_X, "x", now=NOW)
    names = {c.name: c for c in res.cookies}
    assert set(names) == {"auth_token", "ct0", "lang"}
    assert names["auth_token"].http_only is True
    assert names["lang"].expires is None
    assert res.dropped_other_domains == 1
    assert all(c.value != OTHER_SECRET for c in res.cookies)


def test_parse_netscape_round_trip():
    res = parse_netscape(NETSCAPE_X, "x", now=NOW)
    again = parse_netscape(to_netscape(res.cookies), "x", now=NOW)
    assert sorted(again.cookies, key=lambda c: c.name) == sorted(res.cookies, key=lambda c: c.name)


@pytest.mark.parametrize(
    "text,code",
    [
        ("", "empty"),
        ("# only comments\n", "empty"),
        (".x.com\tTRUE\t/\tTRUE\n", "bad_format"),
        (".x.com\tMAYBE\t/\tTRUE\t0\tct0\tv\n", "bad_format"),
        (".x.com\tTRUE\t/\tTRUE\tsoon\tct0\tv\n", "bad_format"),
        (".x.com\tTRUE\t/\tTRUE\t0\tbad name\tv\n", "bad_format"),
        (".x.com\tTRUE\t/\tTRUE\t0\tct0\tbad;value\n", "bad_format"),
        (".google.com\tTRUE\t/\tTRUE\t0\tSID\tv\n", "no_platform_cookies"),
        (".x.com\tTRUE\t/\tTRUE\t0\tct0\tv\n", "not_logged_in"),
    ],
)
def test_parse_netscape_rejects(text, code):
    with pytest.raises(CookieError) as e:
        parse_netscape(text, "x", now=NOW)
    assert e.value.code == code


def test_parse_netscape_error_never_echoes_value():
    secret = "synthetic-secret-in-a-broken-line"
    with pytest.raises(CookieError) as e:
        parse_netscape(f".x.com\tTRUE\t/\tTRUE\tsoon\tauth_token\t{secret}\n", "x", now=NOW)
    assert secret not in str(e.value)
    assert "line 1" in str(e.value)


def test_parse_netscape_size_limit():
    with pytest.raises(CookieError) as e:
        parse_netscape("#" * (300 * 1024), "x", now=NOW)
    assert e.value.code == "too_large"


def test_cookie_header():
    cookies = [Cookie("a", "1", ".x.com"), Cookie("b", "2", ".x.com")]
    assert cookie_header(cookies) == "a=1; b=2"


def test_extract_instagram_only_instagram_cookies():
    cookies = extract_platform_cookies(browser_jar(), "instagram", now=NOW)
    assert sorted(c.name for c in cookies) == ["csrftoken", "ds_user_id", "sessionid"]
    assert {c.domain for c in cookies} == {".instagram.com"}
    # TikTok and Instagram both call their login cookie "sessionid": each platform gets only its own.
    assert next(c for c in cookies if c.name == "sessionid").value == IG_SESSION
    tiktok = extract_platform_cookies(browser_jar(), "tiktok", now=NOW)
    assert next(c for c in tiktok if c.name == "sessionid").value != IG_SESSION


def test_instagram_needs_all_three_cookies():
    jar = [cdp("sessionid", IG_SESSION, ".instagram.com"), cdp("csrftoken", "c", ".instagram.com")]
    with pytest.raises(CookieError) as e:
        extract_platform_cookies(jar, "instagram", now=NOW)
    assert e.value.code == "not_logged_in" and e.value.missing == ["ds_user_id"]
    assert IG_SESSION not in str(e.value)
