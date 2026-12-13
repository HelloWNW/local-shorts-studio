"""The on-demand browser stack inside session-login: Xvnc (loopback) + matchbox + Chromium (CDP over a pipe).

Chromium's sandbox stays on; FORBIDDEN_FLAGS must never appear (tests/test_sessions_browser.py).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import secrets
import shutil
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

FORBIDDEN_FLAGS = (
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-namespace-sandbox",
    "--disable-seccomp-filter-sandbox",
    "--no-zygote",
    "--single-process",
    "--disable-web-security",
    "--remote-debugging-port",
    "--remote-debugging-address",
    "--remote-allow-origins",
)


@dataclass
class BrowserConfig:
    proxy: str = "http://egress-proxy:3128"
    display: str = ":1"
    vnc_port: int = 5901
    geometry: str = "1280x900"
    lang: str = "ja"
    profile_root: Path = field(default_factory=lambda: Path(os.environ.get("LSS_RUN_DIR", "/run/lss")) / "browser")
    chromium: str = "chromium"
    xvnc: str = "Xvnc"
    window_manager: str = "matchbox-window-manager"
    debug: bool = False  # pass Chromium's stderr through (it can print URLs; keep off in normal use)


def xvnc_args(cfg: BrowserConfig) -> list[str]:
    w, h = cfg.geometry.split("x")
    return [
        cfg.xvnc,
        cfg.display,
        "-geometry",
        f"{int(w)}x{int(h)}",
        "-depth",
        "24",
        "-rfbport",
        str(cfg.vnc_port),
        "-localhost",
        "-interface",
        "127.0.0.1",
        "-nolisten",
        "tcp",
        "-SecurityTypes",
        "None",
        "-AlwaysShared",
        "-desktop",
        "lss-login",
    ]


def chromium_args(cfg: BrowserConfig, profile_dir: Path) -> list[str]:
    args = [
        cfg.chromium,
        f"--user-data-dir={profile_dir}",
        "--remote-debugging-pipe",
        f"--proxy-server={cfg.proxy}",
        "--proxy-bypass-list=<-loopback>",  # loopback goes to the proxy too, which refuses it
        "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-sync",
        "--disable-background-networking",
        "--disable-component-update",
        "--disable-default-apps",
        "--disable-extensions",
        "--disable-breakpad",
        "--disable-domain-reliability",
        "--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication",
        "--password-store=basic",
        "--disk-cache-size=33554432",
        "--disable-gpu",
        "--ozone-platform=x11",
        "--start-maximized",
        f"--lang={cfg.lang}",
        "about:blank",
    ]
    for a in args:
        if any(a == f or a.startswith(f + "=") for f in FORBIDDEN_FLAGS):
            raise AssertionError(f"forbidden Chromium flag {a}")
    return args


class CdpPipe:
    """Chrome DevTools Protocol over --remote-debugging-pipe (fd 3 = commands in, fd 4 = replies out)."""

    def __init__(self, write_fd: int, read_fd: int):
        self._w = write_fd
        self._r = read_fd
        self._next = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._reader: asyncio.Task | None = None

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        stream = asyncio.StreamReader(limit=64 * 1024 * 1024)
        await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stream), os.fdopen(self._r, "rb", 0))
        self._reader = asyncio.create_task(self._read_loop(stream))

    async def _read_loop(self, stream: asyncio.StreamReader) -> None:
        try:
            while True:
                chunk = await stream.readuntil(b"\0")
                msg = json.loads(chunk[:-1])
                fut = self._pending.pop(msg.get("id", -1), None)
                if fut and not fut.done():
                    fut.set_result(msg)
        except (asyncio.IncompleteReadError, asyncio.CancelledError, ValueError):
            pass
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("browser closed"))
            self._pending.clear()

    async def send(self, method: str, params: dict | None = None, timeout: float = 10.0) -> dict:
        self._next += 1
        mid = self._next
        fut = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        data = json.dumps({"id": mid, "method": method, "params": params or {}}).encode() + b"\0"
        await asyncio.get_running_loop().run_in_executor(None, os.write, self._w, data)
        msg = await asyncio.wait_for(fut, timeout)
        if "error" in msg:
            raise RuntimeError(f"CDP {method} failed: {msg['error'].get('message', 'error')}")
        return msg.get("result", {})

    def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        with contextlib.suppress(OSError):
            os.close(self._w)


class LocalBrowser:
    """Start/stop the browser stack; cookies and navigation through CDP. One browser at a time."""

    def __init__(self, cfg: BrowserConfig | None = None):
        self.cfg = cfg or BrowserConfig()
        self.profile: Path | None = None
        self.started_at: float | None = None
        self._procs: list[asyncio.subprocess.Process] = []
        self._chromium: asyncio.subprocess.Process | None = None
        self._cdp: CdpPipe | None = None
        self._lock = asyncio.Lock()

    @property
    def running(self) -> bool:
        return self._chromium is not None and self._chromium.returncode is None

    async def start(self) -> None:
        async with self._lock:
            if self.running:
                return
            await self._stop_locked()
            cfg = self.cfg
            cfg.profile_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.profile = cfg.profile_root / secrets.token_hex(8)
            self.profile.mkdir(mode=0o700)
            env = {**os.environ, "DISPLAY": cfg.display}
            xvnc = await asyncio.create_subprocess_exec(*xvnc_args(cfg), stdout=asyncio.subprocess.DEVNULL)
            self._procs.append(xvnc)
            sock = Path("/tmp/.X11-unix") / f"X{cfg.display.lstrip(':')}"
            for _ in range(100):
                if sock.exists() or xvnc.returncode is not None:
                    break
                await asyncio.sleep(0.1)
            if xvnc.returncode is not None or not sock.exists():
                await self._stop_locked()
                raise RuntimeError("Xvnc did not start")
            wm = await asyncio.create_subprocess_exec(
                cfg.window_manager, "-use_titlebar", "no", env=env, stdout=asyncio.subprocess.DEVNULL
            )
            self._procs.append(wm)
            cmd_r, cmd_w = os.pipe()  # we write commands -> Chromium reads fd 3
            out_r, out_w = os.pipe()  # Chromium writes fd 4 -> we read

            def _fds() -> None:  # runs in the child between fork and exec
                os.dup2(cmd_r, 3)
                os.dup2(out_w, 4)

            quiet = None if cfg.debug else asyncio.subprocess.DEVNULL
            self._chromium = await asyncio.create_subprocess_exec(
                *chromium_args(cfg, self.profile),
                env=env,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=quiet,
                preexec_fn=_fds,
                close_fds=False,  # our other fds are non-inheritable (PEP 446); only 3 and 4 are passed
                start_new_session=True,
            )
            self._procs.append(self._chromium)
            os.close(cmd_r)
            os.close(out_w)
            self._cdp = CdpPipe(cmd_w, out_r)
            await self._cdp.start()
            await self._cdp.send("Browser.getVersion", timeout=20)
            self.started_at = time.time()
            log.info("browser started")

    async def open_url(self, url: str) -> None:
        if not self.running or not self._cdp:
            raise RuntimeError("browser is not running")
        await self._cdp.send("Target.createTarget", {"url": url})

    async def get_cookies(self) -> list[dict]:
        if not self.running or not self._cdp:
            raise RuntimeError("browser is not running")
        return (await self._cdp.send("Storage.getCookies")).get("cookies", [])

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self._cdp and self.running:
            with contextlib.suppress(Exception):
                await self._cdp.send("Storage.clearCookies", timeout=3)
            with contextlib.suppress(Exception):
                await self._cdp.send("Browser.close", timeout=3)
        if self._cdp:
            self._cdp.close()
            self._cdp = None
        for p in reversed(self._procs):
            if p.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    if p is self._chromium:
                        os.killpg(p.pid, signal.SIGTERM)
                    else:
                        p.terminate()
                try:
                    await asyncio.wait_for(p.wait(), 5)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(p.pid, signal.SIGKILL) if p is self._chromium else p.kill()
                    await p.wait()
        self._procs.clear()
        self._chromium = None
        self.started_at = None
        wipe_profiles(self.cfg.profile_root)
        self.profile = None


def wipe_profiles(root: Path) -> None:
    """Delete every browser profile under root (tmpfs). Called on stop, idle, max age and shutdown."""
    if root.is_dir():
        for child in root.iterdir():
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    child.unlink()
