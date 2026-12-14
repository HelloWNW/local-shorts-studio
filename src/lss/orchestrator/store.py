"""SQLite job store: the queue and the state of every job (README §6.4). One file on the jobs volume."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

QUEUED, RUNNING = "queued", "running"
WAITING_GPU, DEFERRED = "waiting_gpu", "deferred_gpu_busy"
SUCCEEDED, FAILED, CANCELLED = "succeeded", "failed", "cancelled"

ACTIVE = (RUNNING, WAITING_GPU)  # a runner owns the job
PARKED = (DEFERRED,)  # resumes by itself at next_run_at
FINAL = (SUCCEEDED, FAILED, CANCELLED)

_JSON = ("request", "done", "timings", "live", "warnings", "error")
_COLUMNS = {
    "job_id": "TEXT PRIMARY KEY",
    "status": "TEXT NOT NULL",
    "stage": "TEXT",
    "message": "TEXT NOT NULL DEFAULT ''",
    "request": "TEXT NOT NULL",
    "done": "TEXT NOT NULL DEFAULT '[]'",
    "timings": "TEXT NOT NULL DEFAULT '{}'",
    "live": "TEXT NOT NULL DEFAULT '{}'",  # stages that wait or run now: {stage: {"queued_at"[, "start", "lane"]}}
    "warnings": "TEXT NOT NULL DEFAULT '[]'",
    "error": "TEXT NOT NULL DEFAULT 'null'",
    "cancel_requested": "INTEGER NOT NULL DEFAULT 0",
    "deferrals": "INTEGER NOT NULL DEFAULT 0",
    "next_run_at": "REAL NOT NULL DEFAULT 0",
    "stage_started_at": "REAL",
    "created_at": "REAL NOT NULL",
    "updated_at": "REAL NOT NULL",
    "finished_at": "REAL",
}


def _marks(values: tuple[str, ...]) -> str:
    return ",".join("?" * len(values))


class JobStore:
    def __init__(self, path: str | Path, *, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False, timeout=30, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        cols = ", ".join(f"{name} {spec}" for name, spec in _COLUMNS.items())
        self._db.execute(f"CREATE TABLE IF NOT EXISTS jobs ({cols})")
        have = {r["name"] for r in self._db.execute("PRAGMA table_info(jobs)")}
        for name in _COLUMNS.keys() - have:  # a database written by an older version
            self._db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {_COLUMNS[name]}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in _JSON:
                d[k] = json.loads(d[k])
            out.append(d)
        return out

    def create(self, job_id: str, request: dict, *, status: str = QUEUED, done: list[str] | None = None) -> dict:
        now = self.clock()
        with self._lock:
            self._db.execute(
                "INSERT INTO jobs (job_id, status, request, done, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                (job_id, status, json.dumps(request, ensure_ascii=False), json.dumps(done or []), now, now),
            )
        return self.require(job_id)

    def get(self, job_id: str) -> dict | None:
        rows = self._rows("SELECT * FROM jobs WHERE job_id = ?", (job_id,))
        return rows[0] if rows else None

    def require(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))

    def update(self, job_id: str, **fields: Any) -> dict:
        unknown = set(fields) - set(_COLUMNS)
        if unknown:
            raise ValueError(f"unknown column(s): {', '.join(sorted(unknown))}")
        fields["updated_at"] = self.clock()
        values = [json.dumps(v, ensure_ascii=False) if k in _JSON else v for k, v in fields.items()]
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE jobs SET {sets} WHERE job_id = ?", (*values, job_id))
        return self.require(job_id)

    def finish_stage(self, job_id: str, stage: str, timing: dict, warnings: list[str]) -> None:
        """Checkpoint: a resumed job starts after its last finished stage."""
        with self._lock:  # scene and subs finish on two threads
            job = self.require(job_id)
            self.update(
                job_id,
                done=[*(s for s in job["done"] if s != stage), stage],
                timings={**job["timings"], stage: timing},
                live={k: v for k, v in job["live"].items() if k != stage},
                warnings=list(dict.fromkeys([*job["warnings"], *warnings])),
            )

    def set_live(self, job_id: str, stage: str, **fields: Any) -> None:
        with self._lock:
            live = self.require(job_id)["live"]
            self.update(job_id, live={**live, stage: {**live.get(stage, {}), **fields}})

    def claim_next(self) -> dict | None:
        """Take the oldest runnable job: queued, or parked and due."""
        with self._lock:
            rows = self._rows(
                f"SELECT * FROM jobs WHERE cancel_requested = 0 AND (status = ? OR "
                f"(status IN ({_marks(PARKED)}) AND next_run_at <= ?)) ORDER BY created_at, rowid LIMIT 1",
                (QUEUED, *PARKED, self.clock()),
            )
            return self.update(rows[0]["job_id"], status=RUNNING) if rows else None

    def recover(self) -> list[str]:
        """After a restart nobody runs the active jobs any more: queue them again (they resume by stage)."""
        with self._lock:
            ids = [r["job_id"] for r in self._rows(f"SELECT * FROM jobs WHERE status IN ({_marks(ACTIVE)})", ACTIVE)]
            for job_id in ids:
                cancelled = self.require(job_id)["cancel_requested"]
                self.update(job_id, status=CANCELLED if cancelled else QUEUED)
        return ids

    def request_cancel(self, job_id: str) -> dict:
        """Waiting jobs are cancelled at once; a running one stops at the runner's next check."""
        with self._lock:
            job = self.require(job_id)
            if job["status"] in (QUEUED, *PARKED):
                return self.update(job_id, status=CANCELLED, cancel_requested=1, finished_at=self.clock())
            if job["status"] in (RUNNING, WAITING_GPU):
                return self.update(job_id, cancel_requested=1)
            return job

    def count(self, *statuses: str) -> int:
        with self._lock:
            row = self._db.execute(f"SELECT COUNT(*) FROM jobs WHERE status IN ({_marks(statuses)})", statuses)
            return row.fetchone()[0]

    def ahead_of(self, job: dict) -> int:
        with self._lock:
            row = self._db.execute(
                f"SELECT COUNT(*) FROM jobs WHERE status IN ({_marks((QUEUED, *ACTIVE))}) AND created_at < ?",
                (QUEUED, *ACTIVE, job["created_at"]),
            )
            return row.fetchone()[0]

    def stage_averages(self, limit: int = 10) -> dict[str, float]:
        """Mean seconds per stage over the last finished jobs, for the ETA."""
        rows = self._rows("SELECT * FROM jobs WHERE status = ? ORDER BY finished_at DESC LIMIT ?", (SUCCEEDED, limit))
        seen: dict[str, list[float]] = {}
        for r in rows:
            for stage, t in r["timings"].items():
                if t.get("shared_from"):
                    continue  # copied from another job: says nothing about the stage
                seen.setdefault(stage, []).append(float(t.get("seconds", 0)))
        return {k: sum(v) / len(v) for k, v in seen.items()}
