"""A small queue and machine snapshot for the MCP gateway, from the monitor's readings. Cached, so polling is cheap."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from lss.config import Config
from lss.monitor import system
from lss.orchestrator import store as st
from lss.orchestrator.store import JobStore

CACHE_SEC = 5
STALE_SEC = 30


class SystemStatus:
    def __init__(self, store: JobStore, jobs_dir: str | Path, *, cfg: Config | None = None, broker_url: str = "",
                 host: system.Host | None = None, broker: Callable[[str], dict] = system.broker_status,
                 clock: Callable[[], float] = time.time):  # fmt: skip
        self.store, self.cfg, self.broker_url, self._broker, self.clock = store, cfg, broker_url, broker, clock
        self.host = host or system.Host(jobs_dir, 50)
        self._lock = threading.Lock()
        self._last: dict | None = None

    def read(self) -> dict:
        with self._lock:
            now = self.clock()
            if self._last is None or not 0 <= now - self._last["generated_at"] < CACHE_SEC:
                self._last = self._read(now)
            return self._last

    def _read(self, now: float) -> dict:
        gpus, sampled_at, errors = [], None, []
        if self.broker_url:
            try:
                status = self._broker(self.broker_url)
                sampled_at = status.get("sampled_at")
                gpus = [
                    {
                        "id": name,
                        "util_pct": g.get("util_pct"),
                        "vram_used_mb": g.get("used_mb"),
                        "vram_total_mb": g.get("total_mb"),
                    }
                    for name, g in sorted((status.get("gpus") or {}).items())
                ]  # never the UUID
                system.add_residents(gpus, status, self.cfg)
                for gpu in gpus:
                    gpu["models"] = [{k: m[k] for k in ("label", "role", "busy")} for m in gpu.pop("residents")]
            except (OSError, ValueError) as e:
                errors.append(f"GPU readings unavailable ({type(e).__name__})")
        else:
            errors.append("GPU readings unavailable (no GPU broker)")
        return {
            "generated_at": now,
            "gpu_sampled_at": sampled_at,
            "stale": sampled_at is None or now - sampled_at > STALE_SEC,
            "errors": errors,
            "queue": self.store.by_status(),
            "running": [
                {
                    "job_id": row["job_id"],
                    "class_id": row["class_id"],
                    "status": row["status"],
                    "stage": row["stage"],
                    "elapsed_sec": round(now - row["stage_started_at"], 1) if row["stage_started_at"] else None,
                }
                for row in self.store.with_status(*st.ACTIVE)
            ],
            "gpus": gpus,
            "host": self.host.read(),
        }
