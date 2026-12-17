"""Jobs that stopped because no class fits their video, and running a finished job again from the class decision on."""

from __future__ import annotations

import shutil
from pathlib import Path

from lss.classes import ClassStore
from lss.classes.store import UNUSED
from lss.orchestrator import store as st
from lss.orchestrator.errors import BAD_INPUT, StageError
from lss.orchestrator.result import read_json
from lss.orchestrator.store import JobStore

RECORD = "classify/classify.json"
KEPT = {"fetch": "src", "asr": "asr"}  # what does not depend on the class, and the proof that it is still there
AGAIN = ("classify", "highlight", "reframe", "scene", "subs", "narration", "out", "upload", "qa")  # written after that
UNCHANGED = object()  # rerun: keep the class the request asks for, if any


class NotPossible(Exception):
    """The job cannot run again; the text says why."""


def decision(job_dir: Path) -> dict:
    return read_json(job_dir / RECORD)


def rerun(
    store: JobStore,
    jobs_dir: Path,
    job_id: str,
    class_id: object = UNCHANGED,
    *,
    voiceover: object = UNCHANGED,
    captions: object = UNCHANGED,
) -> dict:
    """Queue a finished job again, starting with the class. `class_id` forces a class; None lets the model decide."""
    with store._lock:  # nobody may approve or cancel it in between
        job = store.require(job_id)
        if job["status"] not in st.FINAL:
            raise NotPossible(f"the job is {job['status']}")
        if job["status"] == st.CANCELLED:
            raise NotPossible("the job was cancelled and its files are deleted: submit the video again")
        if job["review"] == st.APPROVED:
            raise NotPossible("the video was approved and its job folder is gone")
        if job["review"] == st.APPROVING:
            raise NotPossible("the video is being copied to the library")
        job_dir = jobs_dir / job_id
        done = []
        for stage, folder in KEPT.items():
            if stage not in job["done"] or not (job_dir / folder).is_dir():
                break
            done.append(stage)
        if "fetch" not in done and not job["request"].get("url"):
            raise NotPossible("the source video is gone and the job has no URL")
        for name in AGAIN:
            shutil.rmtree(job_dir / name, ignore_errors=True)
        (job_dir / "result.json").unlink(missing_ok=True)
        request = job["request"] if class_id is UNCHANGED else {**job["request"], "class_id": class_id}
        if voiceover is not UNCHANGED:
            request = {**request, "voiceover": voiceover}
        if captions is not UNCHANGED:  # a patch: the other caption options stay, null clears the override
            request = {**request, "captions": {**(request.get("captions") or {}), **captions}}
        return store.update(
            job_id,
            status=st.QUEUED,
            stage=None,
            message="",
            request=request,
            done=done,
            timings={k: v for k, v in job["timings"].items() if k in done},
            live={},
            # A held job only has warnings of the stages that are kept.
            warnings=job["warnings"] if job["status"] == st.OUT_OF_CLASS else [],
            error=None,
            cancel_requested=0,
            deferrals=0,
            next_run_at=0,
            stage_started_at=None,
            finished_at=None,
            class_id=None,
            review=None,
            review_reason=None,
            reviewed_at=None,
            review_error=None,
        )


def recheck(store: JobStore, jobs_dir: Path, classes: ClassStore) -> list[str]:
    """Queue every held job that has not seen the classes as they are now. Comparing versions also catches a class
    that was added while the job was being classified, or while the service was down."""
    held = store.with_status(st.OUT_OF_CLASS)
    if not held:
        return []
    now = {c.id: c.version for c in classes.candidates()}
    queued = []
    for job in held:
        job_dir = jobs_dir / job["job_id"]
        seen = decision(job_dir).get("classes_version") or {}
        if not (job_dir / "src").is_dir() or all(seen.get(k) == v for k, v in now.items()):
            continue
        try:
            rerun(store, jobs_dir, job["job_id"])
        except (NotPossible, KeyError):  # somebody was faster
            continue
        queued.append(job["job_id"])
    return queued


def held_jobs(store: JobStore, jobs_dir: Path) -> list[dict]:
    """Newest first: what waits for a class, and which one."""
    out = []
    for job in store.with_status(st.OUT_OF_CLASS):
        job_dir = jobs_dir / job["job_id"]
        meta, found = read_json(job_dir / "src" / "meta.json"), decision(job_dir)
        out.append(
            {
                "job_id": job["job_id"],
                "url": job["request"].get("url"),
                "title": meta.get("title"),
                "uploader": meta.get("uploader"),
                "target_lang": job["request"].get("target_lang"),
                **{k: found.get(k) for k in ("reason", "expected_class", "confidence")},
                "candidates": found.get("candidates") or [],
                "created_at": job["created_at"],
                "held_since": job["finished_at"],
            }
        )
    return sorted(out, key=lambda x: -(x["held_since"] or 0))


def forced(classes: ClassStore, class_id: str) -> dict:
    """The record of a job whose request names the class. It may be a draft, but not a disabled class."""
    cls = classes.all().get(class_id)
    if cls is None or cls.status in UNUSED:
        raise StageError("unknown_class", BAD_INPUT, f"class {class_id!r} does not exist, is disabled or only proposed")
    return {
        "class_id": cls.id,
        "confidence": 1.0,
        "reason": "forced",
        "expected_class": None,
        "candidates": [],
        "classes_version": {cls.id: cls.version},
        "model": None,
        "warnings": [],
        "timings": {"total_sec": 0.0, "llm": []},
    }
