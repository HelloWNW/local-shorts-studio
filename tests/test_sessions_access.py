import pytest

from lss.sessions.access import AccessError, AccessVerifier, OneTimeTokens
from sessions_jwt import AUD, EMAIL, TEAM, Signer

NOW = 1_800_000_000.0


def make(signer, clock=None, **kw):
    calls = []
    clock = clock or [NOW]

    def fetch():
        calls.append(1)
        return {"keys": [signer.jwk()]}

    v = AccessVerifier(TEAM, AUD, fetch_jwks=fetch, clock=lambda: clock[0], **kw)
    return v, calls


def test_valid_token():
    s = Signer()
    v, calls = make(s)
    claims = v.verify(s.token(NOW))
    assert claims["email"] == EMAIL
    v.verify(s.token(NOW))
    assert len(calls) == 1  # keys cached


@pytest.mark.parametrize(
    "overrides",
    [
        {"aud": ["other-aud"]},
        {"iss": "https://evil.cloudflareaccess.com"},
        {"exp": int(NOW) - 120},
        {"nbf": int(NOW) + 600},
    ],
)
def test_rejects_bad_claims(overrides):
    s = Signer()
    v, _ = make(s)
    with pytest.raises(AccessError):
        v.verify(s.token(NOW, **overrides))


def test_rejects_wrong_signer_and_garbage():
    good, evil = Signer(), Signer()  # same kid, different key
    v, _ = make(good)
    with pytest.raises(AccessError):
        v.verify(evil.token(NOW))
    for junk in ("", "a.b", "a.b.c", "x" * 5000):
        with pytest.raises(AccessError):
            v.verify(junk)


def test_rejects_alg_none_and_hs256():
    s = Signer()
    v, _ = make(s)
    tok = s.token(NOW)
    h, p, _sig = tok.split(".")
    import base64
    import json

    for alg in ("none", "HS256"):
        hdr = base64.urlsafe_b64encode(json.dumps({"alg": alg, "kid": "kid-1"}).encode()).decode().rstrip("=")
        with pytest.raises(AccessError):
            v.verify(f"{hdr}.{p}.")


def test_email_allowlist():
    s = Signer()
    v, _ = make(s, allowed_emails=["someone-else@example.com"])
    with pytest.raises(AccessError):
        v.verify(s.token(NOW))
    v2, _ = make(s, allowed_emails=[EMAIL.upper()])
    assert v2.verify(s.token(NOW))["email"] == EMAIL


def test_unknown_kid_refetch_is_rate_limited():
    s = Signer()
    other = Signer(kid="kid-2")
    clock = [NOW]
    v, calls = make(s, clock=clock)
    v.verify(s.token(NOW))
    clock[0] += 61
    for _ in range(3):
        with pytest.raises(AccessError):
            v.verify(other.token(NOW))
    assert len(calls) == 2  # one refetch for the unknown kid, then rate-limited


def test_requires_config():
    with pytest.raises(ValueError):
        AccessVerifier("", AUD, fetch_jwks=lambda: {})
    with pytest.raises(ValueError):
        AccessVerifier(TEAM, "", fetch_jwks=lambda: {})


def test_one_time_tokens(tmp_path):
    t = [NOW]
    ott = OneTimeTokens(tmp_path / "login-token", session_ttl=60, clock=lambda: t[0])
    tok = ott.issue()
    assert (tmp_path / "login-token").read_text().strip() == tok
    assert (tmp_path / "login-token").stat().st_mode & 0o077 == 0
    assert ott.redeem("wrong") is None
    sid = ott.redeem(tok)
    assert sid and ott.valid(sid)
    assert ott.redeem(tok) is None  # one-time
    assert (tmp_path / "login-token").read_text().strip() != tok  # a new one was written
    t[0] += 61
    assert not ott.valid(sid)
    assert not ott.valid("") and not ott.valid(None)
