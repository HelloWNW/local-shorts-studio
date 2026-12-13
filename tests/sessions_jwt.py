"""Helpers to mint synthetic Cloudflare Access JWTs for tests."""

from __future__ import annotations

import base64
import json

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

TEAM = "lss-test.cloudflareaccess.com"
AUD = "synthetic-aud-tag-0123456789"
EMAIL = "owner@example.com"


def b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _int(i: int) -> str:
    return b64(i.to_bytes((i.bit_length() + 7) // 8, "big"))


class Signer:
    def __init__(self, kid: str = "kid-1"):
        self.kid = kid
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def jwk(self) -> dict:
        n = self.key.public_key().public_numbers()
        return {"kid": self.kid, "kty": "RSA", "alg": "RS256", "use": "sig", "n": _int(n.n), "e": _int(n.e)}

    def token(self, now: float, **overrides) -> str:
        claims = {
            "aud": [AUD],
            "iss": f"https://{TEAM}",
            "email": EMAIL,
            "exp": int(now) + 600,
            "iat": int(now) - 5,
            "nbf": int(now) - 5,
            "sub": "synthetic-user",
        }
        claims.update(overrides)
        header = {"alg": overrides.pop("_alg", "RS256"), "kid": self.kid, "typ": "JWT"}
        claims.pop("_alg", None)
        signing_input = f"{b64(json.dumps(header).encode())}.{b64(json.dumps(claims).encode())}"
        sig = self.key.sign(signing_input.encode(), padding.PKCS1v15(), hashes.SHA256())
        return f"{signing_input}.{b64(sig)}"
