import json

import pytest

from lss.sessions import crypto


def test_round_trip_and_fresh_ciphertexts():
    priv, pub = crypto.generate_keypair()
    a = crypto.seal(pub, b"hello", b"x")
    b = crypto.seal(pub, b"hello", b"x")
    assert a != b  # fresh ephemeral key and nonce each time
    assert b"hello" not in a
    assert crypto.open_sealed(priv, a, b"x") == b"hello"


def test_public_key_derivation():
    priv, pub = crypto.generate_keypair()
    assert crypto.public_from_private(priv) == pub


def test_wrong_key_fails():
    _, pub = crypto.generate_keypair()
    other_priv, _ = crypto.generate_keypair()
    blob = crypto.seal(pub, b"secret", b"x")
    with pytest.raises(crypto.CryptoError):
        crypto.open_sealed(other_priv, blob, b"x")


def test_public_key_cannot_open():
    priv, pub = crypto.generate_keypair()
    blob = crypto.seal(pub, b"secret", b"x")
    with pytest.raises(crypto.CryptoError):
        crypto.open_sealed(pub, blob, b"x")  # the writer only has the public key


def test_aad_binds_platform():
    priv, pub = crypto.generate_keypair()
    blob = crypto.seal(pub, b"secret", b"x")
    with pytest.raises(crypto.CryptoError):
        crypto.open_sealed(priv, blob, b"tiktok")


def test_tampering_detected():
    priv, pub = crypto.generate_keypair()
    env = json.loads(crypto.seal(pub, b"secret", b"x"))
    ct = bytearray(crypto._b64d(env["ct"]))
    ct[0] ^= 1
    env["ct"] = crypto._b64e(bytes(ct))
    with pytest.raises(crypto.CryptoError):
        crypto.open_sealed(priv, json.dumps(env).encode(), b"x")
    with pytest.raises(crypto.CryptoError):
        crypto.open_sealed(priv, b"not json", b"x")


@pytest.mark.parametrize("bad", ["", "short", "!!!!", "A" * 80])
def test_bad_keys_rejected_without_echo(bad):
    with pytest.raises(crypto.CryptoError) as e:
        crypto.seal(bad, b"x", b"x")
    if bad:
        assert bad not in str(e.value)


def test_key_lookup_per_platform_first():
    p1, k1 = crypto.generate_keypair()
    p2, k2 = crypto.generate_keypair()
    env = {"SESSION_PUBLIC_KEY": k1, "SESSION_PUBLIC_KEY_TIKTOK": k2, "SESSION_ENCRYPTION_KEY": p1}
    assert crypto.public_key_for("x", env) == k1
    assert crypto.public_key_for("tiktok", env) == k2
    assert crypto.private_key_for("x", env) == p1
    assert crypto.private_key_for("tiktok", {}) is None
    # Owner's machine with only the private key: the public key is derived.
    assert crypto.public_key_for("x", {"SESSION_ENCRYPTION_KEY": p2}) == crypto.public_from_private(p2)
