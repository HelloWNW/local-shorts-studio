"""Review decisions on finished jobs.

Approve answers at once with `approving`; the copy runs in the background, one at a time: copy to the library
(verified) -> record it in the store -> delete the job folder. A copy that fails puts the job back to `pending` with
`review_error`. A crash leaves a job that is still `approving` (its copy starts again at the next start), or an approved
job whose folder `recover` deletes at the next start.
"""

from __future__ import annotations

import re
import shutil
import threading
from collections import deque
from pathlib import Path

from lss.orchestrator import store as st
from lss.orchestrator.errors import BAD_INPUT, INTERNAL, StageError
from lss.orchestrator.result import fingerprint, read_json
from lss.orchestrator.store import JobStore
from lss.review.library import Library, LibraryError
from lss.review.youtube import MockYouTube

STATUSES = (st.PENDING, st.APPROVING, st.APPROVED, st.REJECTED)
MAX_PAGE = 50
MAX_REASON = 2000
TRASH = ".trash-"
CURSOR = re.compile(r"^(\d{1,12}(?:\.\d{1,9})?)~([A-Za-z0-9][A-Za-z0-9_-]{0,63})$")
JOB_MEDIA = {"final.mp4": "video/mp4", "thumb.jpg": "image/jpeg"}


class ReviewError(StageError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(code, BAD_INPUT if status < 500 else INTERNAL, message)
        self.status = status


def snapshot_summary(snapshot: dict) -> dict | None:
    """The class as it was when the job used it, without the long prompts."""
    if not snapshot:
        return None
    fit = snapshot.get("fit") or {}
    return {k: snapshot.get(k) for k in ("id", "name", "status", "version")} | {"description": fit.get("description")}


class Reviews:
    def __init__(self, store: JobStore, jobs_dir: str | Path, library: Library, *, uploader=None, log=None):
        self.store, self.jobs_dir, self.library = store, Path(jobs_dir), library
        self.uploader = uploader or MockYouTube()
        self.log = log or (lambda event, **fields: None)
        self._moving = threading.Lock()  # one copy at a time: the library disk is slow
        self._waiting: deque[str] = deque()  # approvals whose copy has not finished
        self._queue_lock = threading.Lock()
        self._worker: threading.Thread | None = None

    # ---------- decisions ----------
    def decide(self, job_id: str, decision: str, reason: str | None = None) -> dict:
        if decision == "approve":
            return self.begin_approve(job_id)
        reason = (reason or "").strip()
        if not reason:
            raise ReviewError(400, "reason_required", "a rejection needs a reason")
        return self.reject(job_id, reason[:MAX_REASON])

    def _reviewable(self, job_id: str) -> dict:
        row = self.store.get(job_id)
        if row is None:
            raise ReviewError(404, "job_not_found", f"no job {job_id}")
        if row["status"] != st.SUCCEEDED:
            raise ReviewError(409, "not_reviewable", f"job is {row['status']}")
        return row

    def reject(self, job_id: str, reason: str) -> dict:
        row = self._reviewable(job_id)
        if row["review"] == st.APPROVED:
            raise ReviewError(409, "already_approved", "the video is already in the library")
        if row["review"] == st.APPROVING:
            raise ReviewError(409, "approving", "the video is being copied to the library")
        row = self._settle(row, st.REJECTED, reason=reason)
        self._write_job(row)
        self.log("review", job_id=job_id, review=st.REJECTED)
        return self._answer(row)

    def deliver(self, job_id: str, sha256: str) -> dict:
        """The client has downloaded the video. Nothing is deleted: the copy here stays until the decision."""
        row = self._with_fingerprint(self._reviewable(job_id))
        if row["video_sha256"] is None:
            raise ReviewError(409, "video_missing", "the finished video is not in the job folder")
        new = self.store.deliver(job_id, sha256.lower())
        if new is None:
            raise ReviewError(409, "checksum_mismatch", "that is not the current video of this job: download it again")
        self._write_job(new)
        self.log("delivered", job_id=job_id)
        return {"job_id": job_id, "delivered": True, "delivered_at": new["delivered_at"], "review": new["review"]}

    def _with_fingerprint(self, row: dict) -> dict:
        """Jobs finished by an older version have no checksum yet."""
        if row["video_sha256"] or row["library_path"]:
            return row
        video = fingerprint(self.jobs_dir / row["job_id"] / "out" / "final.mp4")
        return self.store.update(row["job_id"], **video) if video["video_sha256"] else row

    def _write_job(self, row: dict) -> None:
        """Keep job.json in step with the row."""
        from lss.orchestrator.runner import write_json

        path = self.jobs_dir / row["job_id"] / "job.json"
        with self.store._lock:
            data = read_json(path)
            if data and self.store.require(row["job_id"])["reviewed_at"] == row["reviewed_at"]:
                keys = ("review", "review_reason", "reviewed_at", "delivered_at")
                write_json(path, data | {k: row[k] for k in keys})

    def begin_approve(self, job_id: str) -> dict:
        """Answers at once with `approving`; the copy runs in the background. Safe to repeat."""
        with self.store._lock:
            row = self._reviewable(job_id)
            if row["review"] in (st.APPROVED, st.APPROVING):
                return self._answer(row)
            if not (self.jobs_dir / job_id / "out" / "final.mp4").is_file():
                raise ReviewError(409, "video_missing", "the finished video is not in the job folder")
            row = self._settle(row, st.APPROVING, review_error=None)
        self._write_job(row)
        self.log("review", job_id=job_id, review=st.APPROVING)
        self._enqueue(job_id)
        return self._answer(row)

    def _enqueue(self, job_id: str) -> None:
        with self._queue_lock:
            if job_id not in self._waiting:
                self._waiting.append(job_id)
            if self._worker is None:
                self._worker = threading.Thread(target=self._copy_all, name="approve", daemon=True)
                self._worker.start()

    def _copy_all(self) -> None:
        while True:
            with self._queue_lock:
                if not self._waiting:
                    self._worker = None
                    return
                job_id = self._waiting[0]
            try:
                self._finish_approve(job_id)
            except Exception as e:  # noqa: BLE001  the next approval must still run
                self.log("approve_error", job_id=job_id, error=f"{type(e).__name__}: {e}")
            finally:
                with self._queue_lock:
                    self._waiting.popleft()

    def wait(self, timeout: float = 30.0) -> bool:
        """Block until every background copy has finished (tests, shutdown). False on timeout."""
        with self._queue_lock:
            worker = self._worker
        if worker:
            worker.join(timeout)
            return not worker.is_alive()
        return True

    def _finish_approve(self, job_id: str) -> None:
        with self._moving:
            row = self.store.get(job_id)
            if row is None or row["status"] != st.SUCCEEDED or row["review"] != st.APPROVING:
                return  # run again or cancelled meanwhile
            try:
                row = self._move(row)
            except Exception as e:  # noqa: BLE001  whatever it was, the video waits again and nothing is deleted
                why = str(e) if isinstance(e, ReviewError) else f"the copy failed ({type(e).__name__})"
                back = self.store.settle_review(row, st.PENDING, note={"error": why}, review_error=why)
                if back:
                    self._write_job(back)
                self.log("review", job_id=job_id, review=st.PENDING, error=why)
                return
            self._write_job(row)
            self.log("review", job_id=job_id, review=st.APPROVED)
            self._discard(row)

    def approve(self, job_id: str) -> dict:
        """The whole approval in this thread (`lss` tools, tests). Safe to repeat."""
        with self._moving:
            row = self._reviewable(job_id)
            if row["review"] != st.APPROVED:
                row = self._move(row)
                self.log("review", job_id=job_id, review=st.APPROVED)
            self._discard(row)
        return self._answer(row)

    def _move(self, row: dict) -> dict:
        job_id, job_dir = row["job_id"], self.jobs_dir / row["job_id"]
        media = {name: path for name in JOB_MEDIA if (path := job_dir / "out" / name).is_file()}
        if "final.mp4" not in media:
            raise ReviewError(409, "video_missing", "the finished video is not in the job folder")
        now = self.store.clock()
        try:
            held = self.uploader.upload(job_dir)
            metadata = self._metadata(row, now, held)
            srt = ((metadata.get("clips") or [{}])[0].get("subtitles") or "").strip()
            path = self.library.add(job_id, metadata["class_id"], media, {"subtitles.srt": srt}, metadata, now)
        except (OSError, LibraryError) as e:
            self.log("library_error", job_id=job_id, error=f"{type(e).__name__}: {e}")
            why = str(e) if isinstance(e, LibraryError) else "the library could not be written"
            raise ReviewError(500, "library_failed", f"{why}; nothing was deleted, the video still waits") from e
        try:
            return self._settle(row, st.APPROVED, library_path=path, review_error=None)
        except (ReviewError, KeyError):
            self.library.remove(job_id)  # run again or rejected while it was copied
            raise

    def _settle(self, row: dict, review: str, **fields) -> dict:
        new = self.store.settle_review(row, review, **fields)
        if new is None:
            raise ReviewError(409, "changed", "the job changed meanwhile, look at it again")
        return new

    def _answer(self, row: dict) -> dict:
        keys = ("job_id", "class_id", "review", "review_reason", "review_error", "reviewed_at", "library_path")
        return {k: row[k] for k in keys}

    def _metadata(self, row: dict, now: float, youtube: dict) -> dict:
        job_dir = self.jobs_dir / row["job_id"]
        result, meta = read_json(job_dir / "result.json"), read_json(job_dir / "src" / "meta.json")
        clips = [dict(c) for c in result.get("clips") or []]
        for clip in clips:
            clip["file"] = "final.mp4"
            clip["thumbnail"] = "thumb.jpg" if (job_dir / "out" / "thumb.jpg").is_file() else None
        return {
            **result,
            "clips": clips,
            "notes": "File paths are relative to this folder.",
            "job_id": row["job_id"],
            "class_id": row["class_id"] or result.get("class_id"),
            "class_snapshot": read_json(job_dir / "classify" / "class_snapshot.json") or None,
            "target_lang": row["request"].get("target_lang"),
            "source_url": meta.get("webpage_url") or meta.get("url") or row["request"].get("url"),
            "uploader": meta.get("uploader"),
            "platform": meta.get("platform"),
            "created_at": row["created_at"],
            "approved_at": now,
            "youtube": youtube,
        }

    # ---------- clean-up ----------
    def _discard(self, row: dict) -> None:
        """Delete the job folder of an approved job. Renamed first, so nobody sees half a folder."""
        job_id, folder = row["job_id"], self.jobs_dir / row["job_id"]
        class_id, _, name = (row["library_path"] or "").partition("/")
        if not folder.is_dir() or self.library.file(class_id, name, "final.mp4") is None:
            return
        trash = self.jobs_dir / f"{TRASH}{job_id}"
        try:
            shutil.rmtree(trash, ignore_errors=True)
            folder.rename(trash)
            shutil.rmtree(trash)
        except OSError as e:  # a file may be open; the next start tries again
            self.log("discard_failed", job_id=job_id, error=f"{type(e).__name__}: {e}")

    def recover(self) -> None:
        """After a restart: finish deletions that were interrupted and drop half-written copies."""
        with self._moving:
            self.library.sweep()
            for trash in self.jobs_dir.glob(f"{TRASH}*"):
                shutil.rmtree(trash, ignore_errors=True)
            for folder in self.jobs_dir.iterdir():
                row = self.store.get(folder.name) if folder.is_dir() else None
                if row and row["status"] == st.SUCCEEDED and row["review"] == st.APPROVED:
                    self._discard(row)
        for row in self.store.reviews(st.APPROVING, None, limit=10_000)[0]:  # copies a restart interrupted
            self._enqueue(row["job_id"])

    # ---------- reading ----------
    def result(self, row: dict) -> dict:
        """result.json, from the library once the job folder is gone, with the state of the review."""
        row = self._with_fingerprint(row)
        if row["library_path"]:
            data = self.library.metadata(row["library_path"])
            snapshot = data.pop("class_snapshot", None) or {}
            data.pop("files", None)
        else:
            folder = self.jobs_dir / row["job_id"]
            data, snapshot = read_json(folder / "result.json"), read_json(folder / "classify" / "class_snapshot.json")
        return {
            **data,
            "job_id": row["job_id"],
            "class_id": row["class_id"] or data.get("class_id"),
            "class_version": data.get("class_version") or snapshot.get("version"),
            "class_snapshot": snapshot_summary(snapshot),
            "sha256": row["video_sha256"],
            "size_bytes": row["video_size"],
            "delivered": row["delivered_at"] is not None,
            **{k: row[k] for k in ("review", "review_reason", "review_error", "reviewed_at", "history")},
        }

    def page(self, *, status: str | None = st.PENDING, class_id: str | None = None, limit: int = 20,
             cursor: str | None = None) -> dict:  # fmt: skip
        """One page of reviews, newest first, grouped by class. `count` and `total` cover all pages."""
        before = None
        if cursor:
            m = CURSOR.match(cursor)
            if not m:
                raise ReviewError(400, "bad_cursor", "cursor is not valid")
            before = float(m.group(1)), m.group(2)
        rows, counts = self.store.reviews(status, class_id, limit=limit + 1, before=before)
        more, rows = len(rows) > limit, rows[:limit]
        groups: dict[str | None, list[dict]] = {}
        for row in rows:
            groups.setdefault(row["class_id"], []).append(self._entry(row))
        return {
            "classes": [{"class_id": c, "count": counts.get(c, 0), "videos": v} for c, v in groups.items()],
            "total": sum(counts.values()),
            "next_cursor": f"{rows[-1]['created_at']:.9f}~{rows[-1]['job_id']}" if more else None,
        }

    def _entry(self, row: dict) -> dict:
        result = self.result(row)
        clip = (result.get("clips") or [{}])[0]
        source_url = result.get("source_url") or clip.get("source_url") or row["request"].get("url")
        uploader, platform = result.get("uploader"), result.get("platform")
        if not row["library_path"]:
            meta = read_json(self.jobs_dir / row["job_id"] / "src" / "meta.json")
            uploader, platform = meta.get("uploader"), meta.get("platform")
        return {
            **{
                k: result[k]
                for k in ("job_id", "class_id", "class_version", "class_snapshot", "sha256", "size_bytes", "delivered")
            },
            "title": result.get("title") or clip.get("title"),
            "description": result.get("description") or clip.get("description"),
            "hashtags": result.get("hashtags") or [],
            "duration_sec": clip.get("duration_sec"),
            "qa": result.get("qa"),
            "target_lang": row["request"].get("target_lang"),
            "source_url": source_url,
            "uploader": uploader,
            "platform": platform,
            "has_thumbnail": bool(clip.get("thumbnail")),
            **{k: row[k] for k in ("review", "review_reason", "review_error", "reviewed_at", "history")},
            **{k: row[k] for k in ("created_at", "updated_at")},
        }
