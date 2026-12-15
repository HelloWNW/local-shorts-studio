"""`lss sessions ...`: keygen, status, check, import, export. Also runnable as `python3 -m lss.sessions.cli`
(the session-check container has no pydantic/yaml, so this module must not import lss.cli)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from lss.sessions import crypto, store
from lss.sessions.platforms import PLATFORMS


def _dirs(args: argparse.Namespace) -> tuple[Path, Path]:
    return Path(args.store or store.store_root()), Path(args.status_dir or store.status_root())


def cmd_keygen(args: argparse.Namespace) -> int:
    priv, pub = crypto.generate_keypair()
    suffix = f"_{args.platform.upper()}" if args.platform else ""
    print(
        "# session-login and `lss sessions import` get only the public key; consumers and session-check the private one"
    )
    print(f"SESSION_PUBLIC_KEY{suffix}={pub}")
    print(f"SESSION_ENCRYPTION_KEY{suffix}={priv}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    st, sd = _dirs(args)
    rows = store.combined_status(st, sd)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    for r in rows:
        extra = f" ({r['reason']})" if r.get("reason") else ""
        print(f"{r['platform']:7} {r['state']:8} saved {r['saved_at'] or '-'}  checked {r['checked_at'] or '-'}{extra}")
        if r["state"] in ("expired", "missing"):
            print(f"        -> {store.RELOGIN_HINT}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    from lss.sessions import health, redact

    redact.install()
    st, sd = _dirs(args)
    proxy = os.environ.get("LSS_EGRESS_PROXY") or None
    http = None if args.offline else health.urllib_http(proxy)
    url = os.environ.get("SESSION_NOTIFY_URL")
    notify = health.webhook_notifier(url, proxy) if url else None

    def show(rows: list[dict]) -> None:
        for r in rows:
            extra = f" ({r['reason']})" if r.get("reason") else ""
            print(f"{r['platform']:7} {r['state']}{extra}", flush=True)
            if r["state"] in ("expired", "missing"):
                print(f"        -> {store.RELOGIN_HINT}", flush=True)

    if args.watch:
        from lss.sessions import usage

        rq = Path(args.requests_dir or usage.requests_root())
        print(f"watching: all every {args.interval:g} s, check-now requests every {args.poll:g} s", flush=True)
        health.watch(st, sd, rq, http=http, notify=notify, interval=args.interval, poll=args.poll, on_rows=show)
        return 0
    show(health.run_checks(st, sd, platforms=args.platform or None, http=http, notify=notify))
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    from lss.sessions.cookies import CookieError, parse_netscape

    pub = crypto.public_key_for(args.platform)
    if not pub:
        print("set SESSION_PUBLIC_KEY (or SESSION_ENCRYPTION_KEY) first; see `lss sessions keygen`", file=sys.stderr)
        return 2
    try:
        parsed = parse_netscape(Path(args.file).read_text(encoding="utf-8"), args.platform)
    except (OSError, UnicodeDecodeError) as e:
        print(f"cannot read {args.file}: {type(e).__name__}", file=sys.stderr)
        return 1
    except CookieError as e:
        print(f"rejected: {e}", file=sys.stderr)
        return 1
    st, _ = _dirs(args)
    saved = store.SessionStore(st).write(args.platform, parsed.cookies, pub, source="import")
    store.audit(st, args.platform, "import", True)
    note = f", dropped {parsed.dropped_other_domains} other-site cookies" if parsed.dropped_other_domains else ""
    print(f"saved {saved.platform}: {saved.cookie_count} cookies{note}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from lss.sessions.cookies import cookie_header, to_netscape

    st, sd = _dirs(args)
    loaded = store.load_for_consumer(args.platform, st, sd)
    if loaded.cookies is None:
        print(f"no usable {args.platform} session: {loaded.reason}", file=sys.stderr)
        if loaded.hint:
            print(f"-> {loaded.hint}", file=sys.stderr)
        return 1
    text = to_netscape(loaded.cookies) if args.format == "netscape" else cookie_header(loaded.cookies) + "\n"
    out = Path(args.out)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {out} ({len(loaded.cookies)} cookies, mode 0600)")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    s = sub.add_parser("sessions", help="platform login sessions (encrypted store, health check)")
    ssub = s.add_subparsers(dest="sessions_cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--store", help=f"session store (default $LSS_SESSION_STORE or {store.DEFAULT_STORE})")
        p.add_argument("--status-dir", help=f"status dir (default $LSS_SESSION_STATUS or {store.DEFAULT_STATUS})")

    k = ssub.add_parser("keygen", help="print a new key pair for .env")
    k.add_argument("--platform", choices=list(PLATFORMS), help="per-platform key pair instead of the shared one")
    k.set_defaults(func=cmd_keygen)

    st = ssub.add_parser("status", help="state of each platform's session")
    common(st)
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_status)

    c = ssub.add_parser("check", help="test each saved session (needs the private key)")
    common(c)
    c.add_argument("--platform", action="append", choices=list(PLATFORMS))
    c.add_argument("--offline", action="store_true", help="only check presence and expiry, no request")
    c.add_argument("--watch", action="store_true", help="keep running: daily checks plus 'check now' requests")
    c.add_argument("--interval", type=float, default=86400.0, help="--watch: seconds between full checks")
    c.add_argument("--poll", type=float, default=5.0, help="--watch: seconds between looks for requests")
    c.add_argument("--requests-dir", help="--watch: check-now requests (default $LSS_SESSION_REQUESTS or /requests)")
    c.set_defaults(func=cmd_check)

    i = ssub.add_parser("import", help="encrypt a Netscape cookies.txt into the store (needs the public key)")
    common(i)
    i.add_argument("platform", choices=list(PLATFORMS))
    i.add_argument("file")
    i.set_defaults(func=cmd_import)

    e = ssub.add_parser("export", help="decrypt one platform's session to a 0600 file for a consumer")
    common(e)
    e.add_argument("platform", choices=list(PLATFORMS))
    e.add_argument("--format", choices=["netscape", "header"], default="netscape")
    e.add_argument("--out", required=True, help="output file (never stdout)")
    e.set_defaults(func=cmd_export)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lss-sessions")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    args = parser.parse_args(["sessions", *(sys.argv[1:] if argv is None else argv)])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
