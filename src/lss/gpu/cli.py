"""`lss gpu status | acquire | release | run` (docs/gpu-broker.md)."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import signal
import subprocess
import sys
import time

from lss.gpu.client import BrokerClient, BrokerError, lease


def add_parser(sub: argparse._SubParsersAction) -> None:
    g = sub.add_parser("gpu", help="GPU leases from the GPU broker (LSS_GPU_BROKER_URL)")
    gs = g.add_subparsers(dest="gpu_command", required=True)
    s = gs.add_parser("status", help="leases, queue and VRAM per GPU")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)
    for name, func, text in (
        ("acquire", cmd_acquire, "take a lease and print it (you must release it)"),
        ("run", cmd_run, "run a command while holding a lease"),
    ):
        a = gs.add_parser(name, help=text)
        a.add_argument("--gpu", default="any", help="GPU name from config, UUID, or any")
        a.add_argument("--vram", type=int, required=True, metavar="MB")
        a.add_argument("--purpose", required=True)
        a.add_argument("--owner", default=None, help="default: LSS_GPU_OWNER or your user name")
        a.add_argument("--priority", type=int, default=0)
        a.add_argument("--ttl", type=int, default=60 if name == "run" else 3600, metavar="SEC", help="0 = resident")
        a.add_argument("--no-wait", action="store_true", help="fail instead of queueing")
        a.add_argument("--timeout", type=float, default=None, help="give up queueing after this many seconds")
        a.set_defaults(func=func)
        if name == "acquire":
            a.add_argument("--unload-url", help="register a resident model the broker may unload")
            a.add_argument("--unload-body", help="JSON sent to --unload-url")
            a.add_argument("--adopt", action="store_true", help="the memory is already in use (model loaded)")
        else:
            a.add_argument("argv", nargs=argparse.REMAINDER, metavar="-- command")
    b = gs.add_parser("busy", help="keep a resident from being unloaded (--off to allow it again)")
    b.add_argument("id")
    b.add_argument("--off", action="store_true")
    b.set_defaults(func=cmd_busy)
    r = gs.add_parser("release", help="release a lease")
    r.add_argument("id")
    r.set_defaults(func=cmd_release)


def _owner(args: argparse.Namespace) -> str:
    return args.owner or os.environ.get("LSS_GPU_OWNER") or getpass.getuser()


def _queued(entry: dict) -> None:
    print(f"waiting for a GPU (queue position {entry['position']})", file=sys.stderr, flush=True)


def _fail(e: Exception) -> int:
    print(f"lss gpu: {e}", file=sys.stderr)
    return 1


def format_status(status: dict) -> str:
    now = time.time()
    lines = []
    for name, g in status["gpus"].items():
        used = "?" if g["used_mb"] is None else g["used_mb"]
        flag = f"  UNKNOWN USAGE {g['unknown_mb']} MB (no lease)" if g["unknown_usage"] else ""
        lines.append(f"{name}: free {g['free_mb']} MB, leased {g['leased_mb']}, used {used} of {g['total_mb']}{flag}")
        for r in g["leases"]:
            since = int(now - r["granted"]) if r["granted"] else 0
            left = f"expires in {int(r['expires'] - now)}s" if r["expires"] else "until evicted"
            kind = " resident" + (" busy" if r["busy"] else "") if r["resident"] else ""
            lines.append(
                f"  {r['id'][:8]} {r['owner']}: {r['purpose']} ({r['vram_mb']} MB{kind}, {since}s ago, {left})"
            )
    for r in status["queue"]:
        lines.append(f"queued {r['position']}: {r['owner']}: {r['purpose']} ({r['vram_mb']} MB on {r['wanted']})")
    if status["smi_error"]:
        lines.append(f"warning: nvidia-smi failed: {status['smi_error']}")
    return "\n".join(lines)


def cmd_status(args: argparse.Namespace) -> int:
    try:
        status = BrokerClient().status()
    except BrokerError as e:
        return _fail(e)
    print(json.dumps(status, indent=2) if args.json else format_status(status))
    return 0


def cmd_acquire(args: argparse.Namespace) -> int:
    try:
        got = BrokerClient().acquire(
            wait=not args.no_wait,
            timeout=args.timeout,
            on_queued=_queued,
            gpu=args.gpu,
            vram_mb=args.vram,
            owner=_owner(args),
            purpose=args.purpose,
            priority=args.priority,
            ttl_sec=args.ttl,
            unload_url=args.unload_url,
            unload_body=json.loads(args.unload_body) if args.unload_body else None,
            adopt=args.adopt or None,
        )
    except (BrokerError, ValueError) as e:
        return _fail(e)
    print(json.dumps(got))
    return 0


def _full_id(client: BrokerClient, short: str) -> str:
    """status shows the first 8 characters of an id."""
    found = [r["id"] for g in client.status()["gpus"].values() for r in g["leases"] if r["id"].startswith(short)]
    return found[0] if len(found) == 1 else short


def cmd_busy(args: argparse.Namespace) -> int:
    try:
        client = BrokerClient()
        client.heartbeat(_full_id(client, args.id), busy=not args.off)
    except BrokerError as e:
        return _fail(e)
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    try:
        client = BrokerClient()
        client.release(_full_id(client, args.id))
    except BrokerError as e:
        return _fail(e)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if not command:
        return _fail(ValueError("give a command after --"))

    def stop(signum, frame):  # so that the lease is released when we are killed politely
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with lease(
            vram_mb=args.vram,
            owner=_owner(args),
            purpose=args.purpose,
            gpu=args.gpu,
            ttl_sec=args.ttl,
            priority=args.priority,
            wait=not args.no_wait,
            timeout=args.timeout,
            on_queued=_queued,
        ) as held:
            print(f"leased {held.gpu}", file=sys.stderr, flush=True)
            proc = subprocess.Popen(command, env={**os.environ, **held.env()})
            try:
                return proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return 130
    except (BrokerError, OSError) as e:
        return _fail(e)
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
