"""Defence in depth behind Cloudflare Access: verify the Access JWT, or a one-time token for local use.

Cloudflare Access signs a JWT (RS256) for each request and sends it as the `Cf-Access-Jwt-Assertion`
header (and the `CF_Authorization` cookie). Public keys: https://<team>.cloudflareaccess.com/cdn-cgi/access/certs
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import os
import secrets
import threading
import time
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

LEEWAY = 30
REFETCH_MIN_INTERVAL = 60.0
MAX_TOKEN_LEN = 4096


class AccessError(Exception):
    """Authentication failed. Messages are generic on purpose."""


def _b64d(s: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    except (binascii.Error, ValueError):
        raise AccessError("malformed token") from None


def jwks_fetcher(team_domain: str, proxy: str | None, timeout: float = 10.0) -> Callable[[], dict]:
    url = f"https://{team_domain}/cdn-cgi/access/certs"
    handlers = [urllib.request.ProxyHandler({"https": proxy, "http": proxy} if proxy else {})]
    opener = urllib.request.build_opener(*handlers)

    def fetch() -> dict:
        with opener.open(url, timeout=timeout) as r:
            return json.loads(r.read(1 << 20))

    return fetch


class AccessVerifier:
    def __init__(
        self,
        team_domain: str,
        aud: str,
        fetch_jwks: Callable[[], dict] | None = None,
        allowed_emails: Iterable[str] = (),
        proxy: str | None = None,
        clock: Callable[[], float] = time.time,
    ):
        if not team_domain or not aud:
            raise ValueError("Access mode needs ACCESS_TEAM_DOMAIN and ACCESS_AUD")
        self.team_domain = team_domain.strip().removeprefix("https://").rstrip("/")
        self.issuer = f"https://{self.team_domain}"
        self.aud = aud.strip()
        self.allowed = {e.strip().lower() for e in allowed_emails if e.strip()}
        self._fetch = fetch_jwks or jwks_fetcher(self.team_domain, proxy)
        self._clock = clock
        self._keys: dict[str, object] = {}
        self._last_fetch = float("-inf")
        self._lock = threading.Lock()

    def _refresh(self) -> None:
        from cryptography.hazmat.primitives.asymmetric import rsa

        now = self._clock()
        if now - self._last_fetch < REFETCH_MIN_INTERVAL:
            return
        self._last_fetch = now
        try:
            data = self._fetch()
        except Exception:  # noqa: BLE001 - network trouble means "no new keys", never "allow"
            return
        keys = {}
        for k in data.get("keys", []):
            if k.get("kty") != "RSA" or not k.get("kid"):
                continue
            n = int.from_bytes(_b64d(k["n"]), "big")
            e = int.from_bytes(_b64d(k["e"]), "big")
            keys[k["kid"]] = rsa.RSAPublicNumbers(e, n).public_key()
        if keys:
            self._keys = keys

    def _key(self, kid: str):
        with self._lock:
            if kid not in self._keys:
                self._refresh()
            return self._keys.get(kid)

    def verify(self, token: str | None) -> dict:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        if not token or len(token) > MAX_TOKEN_LEN or token.count(".") != 2:
            raise AccessError("missing or malformed Access token")
        h64, p64, s64 = token.split(".")
        try:
            header = json.loads(_b64d(h64))
            claims = json.loads(_b64d(p64))
        except ValueError:
            raise AccessError("malformed token") from None
        if not isinstance(header, dict) or not isinstance(claims, dict):
            raise AccessError("malformed token")
        if header.get("alg") != "RS256":
            raise AccessError("unexpected algorithm")
        key = self._key(str(header.get("kid", "")))
        if key is None:
            raise AccessError("unknown signing key")
        try:
            key.verify(_b64d(s64), f"{h64}.{p64}".encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
        except (InvalidSignature, ValueError):
            raise AccessError("bad signature") from None
        now = self._clock()
        aud = claims.get("aud")
        auds = aud if isinstance(aud, list) else [aud]
        if self.aud not in auds:
            raise AccessError("wrong audience")
        if claims.get("iss") != self.issuer:
            raise AccessError("wrong issuer")
        try:
            exp = float(claims["exp"])
            nbf = float(claims.get("nbf", 0))
        except (KeyError, TypeError, ValueError):
            raise AccessError("missing expiry") from None
        if exp + LEEWAY < now or nbf - LEEWAY > now:
            raise AccessError("token expired or not yet valid")
        if self.allowed and str(claims.get("email", "")).lower() not in self.allowed:
            raise AccessError("identity not allowed")
        return claims


class OneTimeTokens:
    """Local-dev auth: a one-time login token in a 0600 file, exchanged for a short-lived session id."""

    def __init__(self, path: str | Path, session_ttl: float, clock: Callable[[], float] = time.time):
        self.path = Path(path)
        self.ttl = session_ttl
        self._clock = clock
        self._token: str | None = None
        self._sessions: dict[str, float] = {}

    def issue(self) -> str:
        self._token = secrets.token_urlsafe(32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(self._token + "\n")
        os.replace(tmp, self.path)
        return self._token

    def redeem(self, token: str | None) -> str | None:
        if not token or not self._token or not hmac.compare_digest(token.encode(), self._token.encode()):
            return None
        sid = secrets.token_urlsafe(32)
        self._sessions[sid] = self._clock() + self.ttl
        self.issue()  # the old token is spent
        return sid

    def valid(self, sid: str | None) -> bool:
        if not sid:
            return False
        now = self._clock()
        self._sessions = {k: v for k, v in self._sessions.items() if v > now}
        return any(hmac.compare_digest(sid.encode(), k.encode()) for k in self._sessions)

    def revoke_all(self) -> None:
        self._sessions.clear()
