#!/usr/bin/env python3
"""Rebuild seccomp-chromium.json: Docker's default seccomp profile plus one rule for Chromium's sandbox.

Docker's default profile allows `clone` with namespace flags, `unshare` and `chroot` only to containers that
hold CAP_SYS_ADMIN / CAP_SYS_CHROOT. session-login drops every capability, so Chromium could not build its
user-namespace sandbox. This adds exactly those three syscalls back, nothing else (docs/security/session-login.md
section 3.1). The kernel still confines them to an unprivileged user namespace.

Usage: python3 services/session-login/make_seccomp.py [path-to-default.json]
Without an argument it downloads the pinned upstream file.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

MOBY_PROFILES_COMMIT = "9ee3204f0d0cfa19ca2c6a7b0fcf5a2b353954ae"
UPSTREAM = f"https://raw.githubusercontent.com/moby/profiles/{MOBY_PROFILES_COMMIT}/seccomp/default.json"
SANDBOX_SYSCALLS = ["chroot", "clone", "unshare"]
SANDBOX_RULE = {
    "names": SANDBOX_SYSCALLS,
    "action": "SCMP_ACT_ALLOW",
    "comment": "lss session-login: Chromium user-namespace sandbox without CAP_SYS_ADMIN (see make_seccomp.py)",
}
OUT = Path(__file__).with_name("seccomp-chromium.json")


def build(default: dict) -> dict:
    profile = dict(default)
    profile["syscalls"] = [*default["syscalls"], SANDBOX_RULE]
    return profile


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        default = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    else:
        with urllib.request.urlopen(UPSTREAM, timeout=30) as r:
            default = json.load(r)
    OUT.write_text(json.dumps(build(default), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
