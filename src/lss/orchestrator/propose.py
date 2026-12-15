"""Proposed classes: a draft class written for a held video, and the sample frames the class editor shows.

When a job ends `out_of_class` and its expected class X does not exist, the text model writes X with the status
`proposed` (lss.brain.propose). A second held job for X only adds its id to `proposed_from`. A class X that exists
as draft or active is left alone: the classify step missed it, and that is logged. A proposal never replaces a class.

This runs on the queue thread when no job is waiting (low priority), one job per turn. What has been done is in the
class files (`proposed_from`), so a restart neither repeats nor loses a proposal. A failure is only logged and tried
again later, a few times; the job stays out_of_class either way.

    GET /classes/<id>/sample.jpg[?job=<id>]   one frame of a job of that class, cropped to 9:16; 404 if none
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from lss.classes import ClassError, ClassStore
from lss.orchestrator import store as st
from lss.orchestrator.errors import BAD_INPUT
from lss.orchestrator.held import decision
from lss.orchestrator.http import FileReply, error
from lss.orchestrator.store import JobStore

SAMPLE_PATH = re.compile(r"^/classes/([a-z][a-z0-9-]{1,31})/sample\.jpg$")
JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
MAX_SAMPLES = 5
SAMPLE = "classify/sample.jpg"  # the cropped frame, made on first request
TRIES, RETRY_SEC = 3, 900.0
Log = Callable[..., None]


def frames(job_dir: Path) -> list[Path]:
    """The frames classify sampled, in order."""
    found = [p for p in (job_dir / "classify").glob("frame_*.jpg") if p.stem.partition("_")[2].isdigit()]
    return sorted(found, key=lambda p: int(p.stem.partition("_")[2]))


def crop_9x16(frame: Path, out: Path) -> Path:
    """Centre crop to 9:16 with ffmpeg (a 9:16 source stays as it is). The frame itself if that fails."""
    tmp = out.with_name(out.stem + ".tmp.jpg")
    crop = "crop='min(iw,trunc(ih*9/16/2)*2)':'min(ih,trunc(iw*16/9/2)*2)'"
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(frame), "-vf", crop, "-frames:v", "1", "-q:v", "3", str(tmp)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        tmp.replace(out)
        return out
    except (OSError, subprocess.SubprocessError):
        tmp.unlink(missing_ok=True)
        return frame


class Proposals:
    def __init__(
        self,
        store: JobStore,
        jobs_dir: str | Path,
        classes: ClassStore,
        propose: Callable[[Path], dict] | None,
        *,
        log: Log = lambda event, **fields: None,
    ):
        """`propose(job_dir)` returns the body of the new class (lss.brain.propose_class); None: no proposals."""
        self.store, self.jobs_dir, self.classes = store, Path(jobs_dir), classes
        self.propose, self.log = propose, log
        self._failed: dict[str, tuple[int, float]] = {}  # job id -> (tries, not before)
        self._noted: set[str] = set()  # jobs whose class exists already: logged once

    # ---------- proposing ----------
    def todo(self) -> list[dict]:
        """Held jobs, oldest first, whose expected class is missing, or proposed without them."""
        have = self.classes.all()
        now = self.store.clock()
        out = []
        for job in self.store.with_status(st.OUT_OF_CLASS):
            job_id = job["job_id"]
            want = (decision(self.jobs_dir / job_id).get("expected_class") or {}).get("id")
            if not want or job_id in self._noted:
                continue
            tries, after = self._failed.get(job_id, (0, 0.0))
            if tries >= TRIES or after > now:
                continue
            cls = have.get(want)
            if cls is not None and cls.status == "proposed" and job_id in cls.proposed_from:
                continue
            out.append(job)
        return out

    def step(self) -> bool:
        """Handle one held job. False when there was nothing to do."""
        if self.propose is None:
            return False
        jobs = self.todo()
        if not jobs:
            return False
        self.handle(jobs[0]["job_id"])
        return True

    def handle(self, job_id: str) -> str:
        """proposed | added | exists | skipped | failed"""
        want = (decision(self.jobs_dir / job_id).get("expected_class") or {}).get("id")
        if not want or self.propose is None:
            return "skipped"
        if self.classes.all().get(want) is not None:
            return self._existing(job_id, want)
        if (self.classes.dir / f"{want}.json").exists():  # a broken file: somebody's, never replaced
            self._noted.add(job_id)
            self.log("propose_skipped", job_id=job_id, class_id=want, why="unreadable class file")
            return "skipped"
        try:
            body = self.propose(self.jobs_dir / job_id)
            if body.get("id") != want:
                raise ValueError(f"the proposal is for {body.get('id')!r}, not {want!r}")
            new = self.classes.propose(body, job_id)
        except ClassError as e:
            if e.code == "exists":  # written meanwhile
                return self._existing(job_id, want)
            return self._fail(job_id, want, e)
        except Exception as e:  # noqa: BLE001  a proposal is a convenience: it never breaks the queue
            return self._fail(job_id, want, e)
        self._failed.pop(job_id, None)
        self.log("class_proposed", job_id=job_id, class_id=new.id)
        return "proposed"

    def _existing(self, job_id: str, class_id: str) -> str:
        cls = self.classes.all().get(class_id)
        if cls is not None and cls.status == "proposed":
            if self.classes.add_proposed_from(class_id, job_id):
                self.log("class_proposal_job_added", job_id=job_id, class_id=class_id)
            return "added"
        self._noted.add(job_id)
        status = cls.status if cls else "unreadable"
        self.log("propose_skipped", job_id=job_id, class_id=class_id, why=f"the class exists ({status})")
        return "exists"

    def _fail(self, job_id: str, class_id: str, e: BaseException) -> str:
        tries = self._failed.get(job_id, (0, 0.0))[0] + 1
        self._failed[job_id] = (tries, self.store.clock() + RETRY_SEC)
        self.log("propose_failed", job_id=job_id, class_id=class_id, tries=tries, error=f"{type(e).__name__}: {e}")
        return "failed"

    # ---------- samples ----------
    def samples(self, class_id: str) -> list[str]:
        """Up to five jobs with a frame for this class, best first: the jobs it was proposed for (newest first), held
        jobs that expect it, then jobs that were given it."""
        cls = self.classes.all().get(class_id)
        found = list(reversed(cls.proposed_from)) if cls else []
        held = sorted(self.store.with_status(st.OUT_OF_CLASS), key=lambda j: -(j["finished_at"] or 0))
        found += [
            j["job_id"]
            for j in held
            if (decision(self.jobs_dir / j["job_id"]).get("expected_class") or {}).get("id") == class_id
        ]
        found += [j["job_id"] for j in self.store.with_class(class_id, MAX_SAMPLES * 2)]
        out = []
        for job_id in dict.fromkeys(found):
            row = self.store.get(job_id)
            if row and not row["library_path"] and row["status"] != st.CANCELLED and frames(self.jobs_dir / job_id):
                out.append(job_id)
            if len(out) == MAX_SAMPLES:
                break
        return out

    def route(self, method: str, target: str) -> tuple[int, dict | FileReply] | None:
        """The sample frame; None if the path is something else."""
        url = urlsplit(target)
        m = SAMPLE_PATH.match(url.path)
        if not m or method != "GET":
            return None
        class_id, job_id = m.group(1), dict(parse_qsl(url.query)).get("job")
        if job_id is not None and not JOB_ID.match(job_id):
            return 400, error("bad_request", BAD_INPUT, "job is not a job id")
        allowed = self.samples(class_id)
        chosen = (job_id if job_id in allowed else None) if job_id else next(iter(allowed), None)
        if chosen is None:
            return 404, error("no_sample", BAD_INPUT, f"no frame of a job of class {class_id!r}")
        job_dir = self.jobs_dir / chosen
        sample = job_dir / SAMPLE
        if not sample.is_file():
            shots = frames(job_dir)
            sample = crop_9x16(shots[len(shots) // 2], sample)
        if not sample.resolve().is_relative_to(self.jobs_dir.resolve()):
            return 404, error("no_sample", BAD_INPUT, "no such file")
        return 200, FileReply(sample, "image/jpeg")
