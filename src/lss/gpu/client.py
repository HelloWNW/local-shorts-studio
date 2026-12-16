"""Client of the GPU broker: `lease()` for services, `BrokerClient` for the raw API (stdlib only)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from lss import jobscope

URL_ENV = "LSS_GPU_BROKER_URL"
POLL_SEC = 2.0


class BrokerError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class BrokerClient:
    def __init__(self, url: str | None = None, *, timeout: float = 150.0):
        url = url or os.environ.get(URL_ENV)
        if not url:
            raise BrokerError(f"no GPU broker: set {URL_ENV} (e.g. http://gpu-broker:8098)")
        self.url = url.rstrip("/")
        self.timeout = timeout  # a request can wait for another model to unload

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                message = json.loads(e.read())["error"]
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {e.code}"
            raise BrokerError(message, e.code) from e
        except (OSError, ValueError) as e:
            raise BrokerError(f"GPU broker {self.url} unreachable: {e}") from e

    def status(self) -> dict:
        return self._call("GET", "/status")

    def request(self, **body) -> dict:
        return self._call("POST", "/leases", {k: v for k, v in body.items() if v is not None})

    def get(self, lease_id: str) -> dict:
        return self._call("GET", f"/leases/{lease_id}")

    def heartbeat(self, lease_id: str, **body) -> dict:
        return self._call("POST", f"/leases/{lease_id}/heartbeat", body)

    def release(self, lease_id: str) -> None:
        self._call("DELETE", f"/leases/{lease_id}")

    def acquire(
        self, *, wait: bool = True, timeout: float | None = None, poll: float = POLL_SEC, on_queued=None, **body
    ) -> dict:
        """Request a lease and, with `wait`, stay in the queue until it is granted."""
        deadline = None if timeout is None else time.monotonic() + timeout
        lease = self.request(wait=wait, **body)
        try:
            while lease["state"] == "queued":
                if on_queued:
                    on_queued(lease)
                    on_queued = None
                if deadline is not None and time.monotonic() >= deadline:
                    raise BrokerError(f"no GPU within {timeout:g}s (queue position {lease['position']})")
                jobscope.current().check()  # a cancelled job leaves the queue
                time.sleep(poll)
                lease = self.get(lease["id"])
        except BaseException:
            self._drop(lease["id"])
            raise
        return lease

    def _drop(self, lease_id: str) -> None:
        try:
            self.release(lease_id)
        except BrokerError:
            pass  # it expires on its own


@dataclass
class Lease:
    id: str
    gpu: str
    uuid: str
    client: BrokerClient
    lost: threading.Event = field(default_factory=threading.Event)  # the broker no longer knows the lease

    def env(self) -> dict[str, str]:
        """Environment that pins a child process to the leased GPU."""
        return {"CUDA_VISIBLE_DEVICES": self.uuid, "LSS_GPU_UUID": self.uuid}


def _beat(lease: Lease, every: float, stop: threading.Event) -> None:
    while not stop.wait(every):
        try:
            lease.client.heartbeat(lease.id)
        except BrokerError as e:
            if e.status == 404:
                lease.lost.set()
                print(f"gpu lease {lease.id} on {lease.gpu} is gone: {e}", file=sys.stderr, flush=True)
                return  # anything else (broker restarting): try again at the next beat


@contextmanager
def lease(
    *,
    vram_mb: int,
    owner: str,
    purpose: str,
    gpu: str = "any",
    ttl_sec: int = 60,
    priority: int = 0,
    wait: bool = True,
    timeout: float | None = None,
    url: str | None = None,
    on_queued=None,
) -> Iterator[Lease]:
    """Hold a GPU lease for the block: queue for it, keep it alive, release it on the way out."""
    client = BrokerClient(url)
    got = client.acquire(
        wait=wait,
        timeout=timeout,
        on_queued=on_queued,
        gpu=gpu,
        vram_mb=vram_mb,
        owner=owner,
        purpose=purpose,
        ttl_sec=ttl_sec,
        priority=priority,
    )
    held = Lease(got["id"], got["gpu"], got["uuid"], client)
    stop = threading.Event()
    beat = threading.Thread(target=_beat, args=(held, max(1.0, ttl_sec / 3), stop), daemon=True)
    beat.start()
    try:
        yield held
    finally:
        stop.set()
        beat.join(timeout=5)
        client._drop(held.id)
