"""Sealed-box encryption for the session store: X25519 + HKDF-SHA256 + AES-256-GCM.

Writers (session-login, `lss sessions import`) hold only the public key and cannot decrypt anything,
including what they wrote. Readers (consumers, session-check) hold the private key.
The associated data (the platform name) binds a file to its platform slot.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
from collections.abc import Mapping

ALG = "X25519-HKDF-SHA256-A256GCM"
INFO = b"lss-session-store-v1"
VERSION = 1


class CryptoError(Exception):
    """Encryption or key problem. Never carries key material or plaintext."""


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def _b64d(s: str) -> bytes:
    try:
        return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    except (binascii.Error, ValueError):
        raise CryptoError("bad base64") from None


def _key_bytes(key: str, what: str) -> bytes:
    if not isinstance(key, str) or not key:
        raise CryptoError(f"{what} is empty")
    raw = _b64d(key.strip())
    if len(raw) != 32:
        raise CryptoError(f"{what} must be 32 bytes, base64url (generate with `lss sessions keygen`)")
    return raw


def _lib():
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import x25519
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise CryptoError("the 'cryptography' package is required (pip install 'lss[sessions]')") from e
    return hashes, serialization, x25519, AESGCM, HKDF


def _raw_public(pub) -> bytes:
    _, serialization, *_ = _lib()
    return pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def generate_keypair() -> tuple[str, str]:
    """Return (private_key, public_key), both base64url without padding."""
    _, serialization, x25519, _, _ = _lib()
    priv = x25519.X25519PrivateKey.generate()
    raw = priv.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption())
    return _b64e(raw), _b64e(_raw_public(priv.public_key()))


def public_from_private(private_key: str) -> str:
    _, _, x25519, _, _ = _lib()
    priv = x25519.X25519PrivateKey.from_private_bytes(_key_bytes(private_key, "private key"))
    return _b64e(_raw_public(priv.public_key()))


def _derive(shared: bytes, epk: bytes, rpk: bytes) -> bytes:
    hashes, _, _, _, HKDF = _lib()
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=epk + rpk, info=INFO).derive(shared)


def seal(public_key: str, plaintext: bytes, aad: bytes) -> bytes:
    _, _, x25519, AESGCM, _ = _lib()
    rpk = _key_bytes(public_key, "public key")
    recipient = x25519.X25519PublicKey.from_public_bytes(rpk)
    eph = x25519.X25519PrivateKey.generate()
    epk = _raw_public(eph.public_key())
    key = _derive(eph.exchange(recipient), epk, rpk)
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad)
    env = {"v": VERSION, "alg": ALG, "epk": _b64e(epk), "nonce": _b64e(nonce), "ct": _b64e(ct)}
    return json.dumps(env, separators=(",", ":")).encode("ascii")


def open_sealed(private_key: str, blob: bytes, aad: bytes) -> bytes:
    _, _, x25519, AESGCM, _ = _lib()
    try:
        env = json.loads(blob)
        if env.get("v") != VERSION or env.get("alg") != ALG:
            raise CryptoError("unsupported envelope version")
        epk, nonce, ct = _b64d(env["epk"]), _b64d(env["nonce"]), _b64d(env["ct"])
    except (ValueError, KeyError, TypeError, AttributeError):
        raise CryptoError("not a session envelope") from None
    priv = x25519.X25519PrivateKey.from_private_bytes(_key_bytes(private_key, "private key"))
    rpk = _raw_public(priv.public_key())
    try:
        key = _derive(priv.exchange(x25519.X25519PublicKey.from_public_bytes(epk)), epk, rpk)
        return AESGCM(key).decrypt(nonce, ct, aad)
    except Exception:  # InvalidTag, bad point, ...: never say more
        raise CryptoError("decryption failed (wrong key, wrong platform, or tampered file)") from None


def _lookup(prefix: str, platform: str, env: Mapping[str, str]) -> str | None:
    return env.get(f"{prefix}_{platform.upper()}") or env.get(prefix) or None


def public_key_for(platform: str, env: Mapping[str, str] | None = None) -> str | None:
    """SESSION_PUBLIC_KEY_<PLATFORM>, then SESSION_PUBLIC_KEY, then derived from the private key."""
    env = os.environ if env is None else env
    pub = _lookup("SESSION_PUBLIC_KEY", platform, env)
    if pub:
        return pub
    priv = private_key_for(platform, env)
    return public_from_private(priv) if priv else None


def private_key_for(platform: str, env: Mapping[str, str] | None = None) -> str | None:
    """SESSION_ENCRYPTION_KEY_<PLATFORM>, then SESSION_ENCRYPTION_KEY."""
    env = os.environ if env is None else env
    return _lookup("SESSION_ENCRYPTION_KEY", platform, env)
