"""One shared, cached reading for every viewer. Nothing runs while nobody asks."""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

from lss.config import Config
from lss.monitor import system
from lss.monitor.jobs import JOB_ID, Jobs

REFRESH_SEC = 5
BUSY_REFRESH_SEC = 12
BUSY_CPU_PCT = 80
VIDEOS = ("video.mp4", "video.webm", "video.mkv", "video.mov")


def make_thumbnail(video: Path, out: Path) -> None:
    """One small frame. One thread and lowest priority, so that it never gets in the way of the pipeline."""
    subprocess.run(
        ["nice", "-n", "19", "ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "1", "-ss", "1", "-i",
         f"file:{video}", "-frames:v", "1", "-vf", "scale=180:-2", "-threads", "1", "-q:v", "5", str(out)],
        check=True,
        timeout=60,
    )  # fmt: skip


class Thumbnails:
    def __init__(self, jobs_dir: str | Path, cache: str | Path, make: Callable[[Path, Path], None] = make_thumbnail):
        self.jobs_dir, self.cache, self.make = Path(jobs_dir), Path(cache), make
        self.cache.mkdir(parents=True, exist_ok=True)
        self._todo: queue.Queue[str] = queue.Queue()
        self._asked: set[str] = set()
        self._worker: threading.Thread | None = None

    def path(self, job_id: str) -> Path | None:
        file = self.cache / f"{job_id}.jpg"
        return file if JOB_ID.match(job_id) and file.is_file() else None

    def _video(self, job_id: str) -> Path | None:
        return next((p for n in VIDEOS if (p := self.jobs_dir / job_id / "src" / n).is_file()), None)

    def request(self, job_id: str) -> bool:
        """True if the picture is there; otherwise it is made in the background (once)."""
        if self.path(job_id):
            return True
        if job_id not in self._asked and self._video(job_id):
            self._asked.add(job_id)
            self._todo.put(job_id)
            if not self._worker:
                self._worker = threading.Thread(target=self._run, name="thumbs", daemon=True)
                self._worker.start()
        return False

    def _run(self) -> None:
        while True:
            job_id = self._todo.get()
            try:
                video = self._video(job_id)
                if video:
                    tmp = self.cache / f"{job_id}.part.jpg"
                    self.make(video, tmp)
                    tmp.replace(self.cache / f"{job_id}.jpg")
            except (OSError, subprocess.SubprocessError) as e:
                print(f"monitor: no thumbnail for {job_id}: {type(e).__name__}", flush=True)
            finally:
                self._todo.task_done()

    def wait(self) -> None:
        self._todo.join()


class Collector:
    def __init__(
        self,
        jobs: Jobs,
        host: system.Host,
        thumbs: Thumbnails,
        *,
        cfg: Config | None = None,
        broker_url: str = "",
        nicknames: dict[str, str] | None = None,
        smi: Callable[[], str] = system.read_smi,
        broker: Callable[[str], dict] = system.broker_status,
        clock: Callable[[], float] = time.time,
    ):
        self.jobs, self.host, self.thumbs, self.cfg = jobs, host, thumbs, cfg
        self.broker_url, self.nicknames = broker_url, nicknames or {}
        self._smi, self._broker, self.clock = smi, broker, clock
        self._lock = threading.Lock()
        self._state: dict | None = None

    def state(self) -> dict:
        """The answer of GET api/state, read again only when the last one is old. Ten viewers cost one."""
        with self._lock:
            now = self.clock()
            if self._state is None or now - self._state["read_at"] >= self._state["refresh_sec"] - 0.5:
                self._state = self._read(now)
            return self._state | {"now": now}

    def _read(self, now: float) -> dict:
        errors = []
        try:
            gpus = system.parse_smi(self._smi(), self.cfg, self.nicknames)
        except (OSError, subprocess.SubprocessError) as e:
            gpus, errors = [], [f"GPU readings unavailable ({type(e).__name__})"]
        if self.broker_url:
            try:
                system.add_residents(gpus, self._broker(self.broker_url), self.cfg)
            except (OSError, ValueError) as e:
                errors.append(f"GPU broker unreachable ({type(e).__name__})")
        jobs = self.jobs.snapshot(now)
        for job in jobs:
            if self.thumbs.request(job["job_id"]):
                job["thumb"] = f"thumbs/{job['job_id']}.jpg"
        host = self.host.read()
        busy = (host["cpu_pct"] or 0) > BUSY_CPU_PCT
        ids = [g["id"] for g in gpus] or (list(self.cfg.gpus) if self.cfg else [])
        return {
            "read_at": now,
            "refresh_sec": BUSY_REFRESH_SEC if busy else REFRESH_SEC,
            "errors": errors,
            "jobs": jobs,
            "lanes": system.lanes(self.cfg, ids),
            "system": {"gpus": gpus, "host": host},
        }
