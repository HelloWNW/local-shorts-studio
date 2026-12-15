"""Lease bookkeeping: who holds how much VRAM on which GPU, the queue, and eviction of resident models.

Admission on a GPU: free = capacity - max(leased, used), where capacity is the card's VRAM minus a reserve and
`used` comes from nvidia-smi. So memory taken without a lease is never handed out twice.

Queue order is priority (higher first), then age. A request that cannot be granted blocks its candidate GPUs for
everything behind it, so a large request is not starved by a stream of small ones.

A resident (a service keeping a model loaded) registers a lease with an `unload_url`. When a request does not fit,
the broker calls that URL on the least recently used idle residents and frees their leases.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid as uuidlib
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from lss.config import STRATA_SLOT, Config
from lss.slots.strata import API_KEY_ENV

SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=uuid,memory.total,memory.used,utilization.gpu",
    "--format=csv,noheader,nounits",
]
MAX_TTL_SEC = 86400
UNLOAD_TIMEOUT_SEC = 120.0
SETTLE_TRIES = 15

COLUMNS = (
    "id state gpu wanted vram_mb owner purpose priority ttl created granted expires last_used unload_url "
    "unload_body busy"
).split()


class LeaseError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Sample:
    total_mb: int
    used_mb: int
    util_pct: int | None = None  # for /status only


def read_smi() -> dict[str, Sample]:
    """uuid -> memory, from nvidia-smi."""
    out = subprocess.run(SMI_QUERY, capture_output=True, text=True, timeout=20, check=True).stdout
    return parse_smi(out)


def parse_smi(text: str) -> dict[str, Sample]:
    samples = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) in (3, 4) and parts[0].startswith("GPU-") and parts[1].isdigit() and parts[2].isdigit():
            util = parts[3] if len(parts) == 4 else ""  # "[N/A]" on some cards
            samples[parts[0]] = Sample(int(parts[1]), int(parts[2]), int(util) if util.isdigit() else None)
    return samples


def post_unload(url: str, body: dict | None) -> str:
    """Ask a resident to unload. "ok", "gone" (nothing is listening) or "refused"."""
    data = json.dumps(body or {}).encode()
    headers = {"Content-Type": "application/json"}
    key = os.environ.get(API_KEY_ENV, "")
    if key and urlsplit(url).hostname == STRATA_SLOT:  # a Strata-family server refuses a request without its key
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=UNLOAD_TIMEOUT_SEC):
            return "ok"
    except urllib.error.HTTPError as e:
        # llama.cpp router answers an error when the model is not loaded: then there is nothing to free
        return "ok" if b"not running" in e.read() else "refused"
    except urllib.error.URLError as e:
        # refused connection or unknown name: the service is not running, so it holds nothing
        return "gone" if isinstance(e.reason, ConnectionRefusedError | socket.gaierror) else "refused"
    except OSError:
        return "refused"


class Broker:
    def __init__(
        self,
        cfg: Config,
        db_path: str = ":memory:",
        *,
        smi: Callable[[], dict[str, Sample]] = read_smi,
        unload: Callable[[str, dict | None], str] = post_unload,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.cfg = cfg
        self.clock, self._sleep = clock, sleep
        self._smi, self._unload = smi, unload
        self.samples: dict[str, Sample] = {}
        self.sampled_at: float | None = None
        self.smi_error: str | None = None
        self._lock = threading.RLock()  # the database
        self._scheduling = threading.Lock()  # one scheduler pass at a time; held across unload calls
        self._db = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._db.execute(f"CREATE TABLE IF NOT EXISTS leases ({', '.join(COLUMNS)}, PRIMARY KEY (id))")
        self._reconcile = True  # residents from a previous run are checked at the first good reading
        self.sample()

    # --- GPUs -----------------------------------------------------------------------------------

    def sample(self) -> None:
        try:
            samples = {k.lower(): v for k, v in self._smi().items()}
            if not samples:
                raise RuntimeError("nvidia-smi listed no GPU")
        except Exception as e:  # keep serving on the last known totals, and say so in /status
            self.smi_error = f"{type(e).__name__}: {e}"
            return
        self.samples, self.sampled_at, self.smi_error = samples, self.clock(), None
        if self._reconcile:
            self._reconcile = False
            self._drop_lost_residents()

    def _drop_lost_residents(self) -> None:
        """Drop stored resident leases whose model is evidently not loaded any more (the machine restarted).

        Per GPU, most recently used first, a resident is kept while at least half of its size is in use.
        """
        rows = self._rows("WHERE state = 'active' AND unload_url IS NOT NULL ORDER BY last_used DESC")
        for gpu in self.cfg.gpus:
            sample = self._sample_of(gpu)
            if not sample:
                continue
            remaining = sample.used_mb
            for row in (r for r in rows if r["gpu"] == gpu):
                if remaining >= row["vram_mb"] / 2:
                    remaining -= row["vram_mb"]
                else:
                    self._delete(row["id"])
                    print(f"gpu-broker: dropped resident {row['owner']} on {gpu}: not loaded", flush=True)

    def _sample_of(self, gpu: str) -> Sample | None:
        return self.samples.get(self.cfg.gpus[gpu].uuid.lower())

    def capacity(self, gpu: str) -> int:
        s = self._sample_of(gpu)
        reserve = self.cfg.broker.gpu_reserve_mb.get(gpu, self.cfg.broker.reserve_mb)
        return max(0, s.total_mb - reserve) if s else 0

    def _leased(self, gpu: str, rows: list[dict]) -> int:
        return sum(r["vram_mb"] for r in rows if r["gpu"] == gpu and r["state"] == "active")

    def free(self, gpu: str, rows: list[dict] | None = None) -> int:
        rows = self._rows() if rows is None else rows
        s = self._sample_of(gpu)
        return self.capacity(gpu) - max(self._leased(gpu, rows), s.used_mb if s else 0)

    def candidates(self, wanted: str) -> list[str]:
        """GPU names for a request: a config name, a UUID, or "any"."""
        if wanted == "any":
            return list(self.cfg.broker.any_order) or list(self.cfg.gpus)
        if wanted in self.cfg.gpus:
            return [wanted]
        for name, g in self.cfg.gpus.items():
            if g.uuid.lower() == wanted.lower():
                return [name]
        raise LeaseError(400, f"unknown gpu {wanted!r}: use 'any', a UUID or one of {', '.join(self.cfg.gpus)}")

    # --- database -------------------------------------------------------------------------------

    def _rows(self, where: str = "", args: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._db.execute(f"SELECT {', '.join(COLUMNS)} FROM leases {where}", args)
            return [dict(zip(COLUMNS, row, strict=True)) for row in cur.fetchall()]

    def _update(self, lease_id: str, **values) -> None:
        with self._lock:
            sets = ", ".join(f"{k} = ?" for k in values)
            self._db.execute(f"UPDATE leases SET {sets} WHERE id = ?", (*values.values(), lease_id))

    def _delete(self, lease_id: str) -> bool:
        with self._lock:
            return self._db.execute("DELETE FROM leases WHERE id = ?", (lease_id,)).rowcount > 0

    def _get(self, lease_id: str) -> dict:
        rows = self._rows("WHERE id = ?", (lease_id,))
        if not rows:
            raise LeaseError(404, "no such lease (released, expired or evicted)")
        return rows[0]

    def _queue(self) -> list[dict]:
        return self._rows("WHERE state = 'queued' ORDER BY priority DESC, created, rowid")

    def expire(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM leases WHERE expires IS NOT NULL AND expires <= ?", (self.clock(),))

    # --- requests -------------------------------------------------------------------------------

    def request(self, body: dict) -> dict:
        """POST /leases. The returned lease is `active` or `queued`."""
        row = self._new_row(body)
        if body.get("adopt"):
            return self._adopt(row)
        with self._lock:
            self._db.execute(
                f"INSERT INTO leases VALUES ({', '.join('?' * len(COLUMNS))})", tuple(row[c] for c in COLUMNS)
            )
        self.schedule()
        lease = self.get(row["id"])
        if lease["state"] == "queued" and not body.get("wait", False):
            self._delete(row["id"])
            raise LeaseError(409, f"not enough free VRAM for {row['vram_mb']} MB on {row['wanted']} now")
        return lease

    def _adopt(self, row: dict) -> dict:
        """A lease for memory that is already in use (a model loaded before the broker could be asked).

        It is checked against other leases only, not against nvidia-smi, which already counts that memory.
        """
        with self._scheduling:
            self.expire()
            rows = self._rows()
            gpu = next(
                (
                    g
                    for g in self.candidates(row["wanted"])
                    if self.capacity(g) - self._leased(g, rows) >= row["vram_mb"]
                ),
                None,
            )
            if not gpu:
                raise LeaseError(409, f"the leases on {row['wanted']} leave no room for {row['vram_mb']} MB")
            row.update(state="active", gpu=gpu, granted=self.clock())
            with self._lock:
                self._db.execute(
                    f"INSERT INTO leases VALUES ({', '.join('?' * len(COLUMNS))})", tuple(row[c] for c in COLUMNS)
                )
        return self.get(row["id"])

    def _new_row(self, body: dict) -> dict:
        vram = _int(body, "vram_mb", 1, 1_000_000)
        owner, purpose = _text(body, "owner"), _text(body, "purpose")
        unload_url = body.get("unload_url") or None
        if unload_url:
            parts = urlsplit(str(unload_url))
            if parts.scheme != "http" or parts.hostname not in self.cfg.broker.unload_hosts:
                raise LeaseError(400, f"unload_url must be http://<{'|'.join(self.cfg.broker.unload_hosts)}>/...")
        # only a resident may stay until evicted or released (ttl 0)
        ttl = _int(body, "ttl_sec", 0 if unload_url else 1, MAX_TTL_SEC, default=120)
        unload_body = body.get("unload_body")
        if unload_body is not None and not isinstance(unload_body, dict):
            raise LeaseError(400, "unload_body must be an object")
        wanted = body.get("gpu", "any")
        if not isinstance(wanted, str):
            raise LeaseError(400, "gpu must be a string")
        names = self.candidates(wanted)
        if self.sampled_at is None:
            raise LeaseError(503, f"GPU sizes unknown: {self.smi_error}")
        biggest = max(self.capacity(g) for g in names)
        if vram > biggest:
            raise LeaseError(422, f"{vram} MB never fits on {wanted} (largest capacity {biggest} MB)")
        now = self.clock()
        return {
            "id": uuidlib.uuid4().hex,
            "state": "queued",
            "gpu": None,
            "wanted": wanted,
            "vram_mb": vram,
            "owner": owner,
            "purpose": purpose,
            "priority": _int(body, "priority", -100, 100, default=0),
            "ttl": ttl,
            "created": now,
            "granted": None,
            "expires": now + ttl if ttl else None,
            "last_used": now,
            "unload_url": unload_url,
            "unload_body": json.dumps(unload_body) if unload_body is not None else None,
            # a resident that asks to start busy is never evicted between its grant and its first heartbeat
            "busy": int(bool(unload_url and body.get("busy"))),
        }

    def get(self, lease_id: str) -> dict:
        """The lease or queue entry. Asking about a queued request keeps it in the queue."""
        self.expire()
        row = self._get(lease_id)
        if row["state"] == "queued" and row["ttl"]:
            self._update(lease_id, expires=self.clock() + row["ttl"])
            row = self._get(lease_id)
        return self._public(row)

    def heartbeat(self, lease_id: str, body: dict | None = None) -> dict:
        """Renew. A resident may also report `busy` (do not evict now) and `used` (it just served a request)."""
        body = body or {}
        self.expire()
        row = self._get(lease_id)
        values: dict = {"expires": self.clock() + row["ttl"] if row["ttl"] else None}
        if "busy" in body:
            values["busy"] = int(bool(body["busy"]))
        if body.get("used") or "busy" in body:
            values["last_used"] = self.clock()
        self._update(lease_id, **values)
        return self._public(self._get(lease_id))

    def release(self, lease_id: str) -> None:
        if not self._delete(lease_id):
            raise LeaseError(404, "no such lease (released, expired or evicted)")
        self.schedule()

    # --- scheduling -----------------------------------------------------------------------------

    def schedule(self) -> None:
        """Expire, grant what fits in queue order, and evict residents for what does not."""
        with self._scheduling:
            refused: set[str] = set()
            while True:
                self.expire()
                victim = self._grant_pass(refused)
                if victim is None:
                    return
                self._evict(victim, refused)

    def _grant_pass(self, refused: set[str]) -> dict | None:
        """Grant queued requests in order. Returns a resident to evict, if that would let one of them in."""
        blocked: set[str] = set()
        for req in self._queue():
            names = [g for g in self.candidates(req["wanted"]) if g not in blocked]
            rows = self._rows()
            gpu = next((g for g in names if self.free(g, rows) >= req["vram_mb"]), None)
            if gpu:
                now = self.clock()
                self._update(
                    req["id"],
                    state="active",
                    gpu=gpu,
                    granted=now,
                    last_used=now,
                    expires=now + req["ttl"] if req["ttl"] else None,
                )
                continue
            victim = self._victim(req, names, rows, refused)
            if victim:
                return victim
            blocked.update(names)
        return None

    def _victim(self, req: dict, names: list[str], rows: list[dict], refused: set[str]) -> dict | None:
        """The least recently used idle resident on a GPU where evicting idle residents makes `req` fit."""
        best = None
        for gpu in names:
            residents = [
                r
                for r in rows
                if r["gpu"] == gpu
                and r["state"] == "active"
                and r["unload_url"]
                and not r["busy"]
                and r["id"] not in refused
            ]
            if not residents:
                continue
            s = self._sample_of(gpu)
            leased, used = self._leased(gpu, rows), s.used_mb if s else 0
            freed = sum(r["vram_mb"] for r in residents)
            unknown = max(0, used - leased)
            if self.capacity(gpu) - (leased - freed + unknown) < req["vram_mb"]:
                continue
            oldest = min(residents, key=lambda r: r["last_used"])
            if best is None or oldest["last_used"] < best["last_used"]:
                best = oldest
        return best

    def _evict(self, row: dict, refused: set[str]) -> None:
        body = json.loads(row["unload_body"]) if row["unload_body"] else None
        self.sample()
        s = self._sample_of(row["gpu"])
        before = s.used_mb if s else 0
        outcome = self._unload(row["unload_url"], body)
        if outcome == "refused":
            refused.add(row["id"])
            return
        self._delete(row["id"])
        # The server may free the memory a moment after it answers. Wait, so that a second model is not
        # evicted for memory that is about to appear.
        for _ in range(SETTLE_TRIES if outcome == "ok" else 1):
            self.sample()
            s = self._sample_of(row["gpu"])
            if not s or s.used_mb <= before - row["vram_mb"] // 2:
                break
            self._sleep(1.0)
        # unloading can take longer than a queued request's time to live
        with self._lock:
            self._db.execute("UPDATE leases SET expires = ? + ttl WHERE state = 'queued'", (self.clock(),))

    # --- status ---------------------------------------------------------------------------------

    def _public(self, row: dict) -> dict:
        out = {
            k: row[k]
            for k in ("id", "state", "gpu", "wanted", "vram_mb", "owner", "purpose", "priority", "granted", "expires")
        }
        out["resident"] = bool(row["unload_url"])
        out["busy"] = bool(row["busy"])
        out["uuid"] = self.cfg.gpus[row["gpu"]].uuid if row["gpu"] else None
        if row["state"] == "queued":
            out["position"] = next(i for i, r in enumerate(self._queue(), 1) if r["id"] == row["id"])
        return out

    def status(self) -> dict:
        self.expire()
        rows = self._rows()
        gpus = {}
        for name, entry in self.cfg.gpus.items():
            s = self._sample_of(name)
            leased = self._leased(name, rows)
            unknown = max(0, s.used_mb - leased) if s else 0
            gpus[name] = {
                "uuid": entry.uuid,
                "total_mb": s.total_mb if s else None,
                "capacity_mb": self.capacity(name),
                "leased_mb": leased,
                "used_mb": s.used_mb if s else None,
                "util_pct": s.util_pct if s else None,
                "free_mb": max(0, self.free(name, rows)),
                "unknown_mb": unknown,
                "unknown_usage": unknown > self.cfg.broker.unknown_threshold_mb,
                "leases": [self._public(r) for r in rows if r["gpu"] == name],
            }
        return {
            "gpus": gpus,
            "queue": [self._public(r) for r in self._queue()],
            "sampled_at": self.sampled_at,
            "smi_error": self.smi_error,
        }


def _int(body: dict, key: str, low: int, high: int, *, default: int | None = None) -> int:
    value = body.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise LeaseError(400, f"{key} must be a whole number from {low} to {high}")
    return value


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise LeaseError(400, f"{key} is required (up to 200 characters)")
    return value.strip()
