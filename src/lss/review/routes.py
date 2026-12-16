"""Review routes of the orchestrator's HTTP API (lss-internal only).

GET  /reviews?status=pending|approving|approved|rejected|all&class_id=&limit=&cursor=   newest first, by class
POST /jobs/<id>/review   {"decision": "approve"|"reject", "reason"}             a rejection needs a reason; approve
                         answers at once with "approving", the copy to the library runs in the background
POST /jobs/<id>/delivery {"sha256"}              the client holds the video; 409 checksum_mismatch if it is another one
GET  /jobs/<id>/media/<final.mp4|thumb.jpg>      Range and HEAD; once approved: 404 with "library", the new path
GET  /library/<class>/<folder>/<file>            final.mp4, thumb.jpg, subtitles.srt, metadata.json
GET  /system                                     queue, running jobs, GPUs, host
"""

from __future__ import annotations

import re
from typing import Literal
from urllib.parse import parse_qsl, urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lss.orchestrator import store as st
from lss.orchestrator.errors import BAD_INPUT
from lss.orchestrator.http import FileReply, error
from lss.review.library import FILES
from lss.review.service import JOB_MEDIA, MAX_PAGE, MAX_REASON, STATUSES, ReviewError, Reviews
from lss.review.system import SystemStatus

JOB = r"/jobs/([A-Za-z0-9][A-Za-z0-9_-]{0,63})"
REVIEW_PATH = re.compile(rf"{JOB}/review")
DELIVERY_PATH = re.compile(rf"{JOB}/delivery")
MEDIA_PATH = re.compile(rf"{JOB}/media/([a-z0-9.]{{1,20}})")
LIBRARY_PATH = re.compile(r"/library/([a-z0-9-]{1,32})/([A-Za-z0-9_-]{1,80})/([a-z0-9.]{1,20})")
Answer = tuple[int, dict | FileReply]


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]
    reason: str | None = Field(default=None, max_length=MAX_REASON)


class Delivery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")


class Page(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["pending", "approving", "approved", "rejected", "all"] = "pending"
    class_id: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9-]{1,31}$")
    limit: int = Field(default=20, ge=1, le=MAX_PAGE)
    cursor: str | None = Field(default=None, max_length=100)


class ReviewRoutes:
    def __init__(self, reviews: Reviews, system: SystemStatus):
        self.reviews, self.system = reviews, system

    def route(self, method: str, target: str, body: object) -> Answer | None:
        """None when the path is not one of these."""
        url = urlsplit(target)
        try:
            if method == "GET" and url.path == "/reviews":
                q = Page.model_validate(dict(parse_qsl(url.query)))
                status = q.status if q.status in STATUSES else None
                return 200, self.reviews.page(status=status, class_id=q.class_id, limit=q.limit, cursor=q.cursor)
            if method == "GET" and url.path == "/system":
                return 200, self.system.read()
            if method == "POST" and (m := REVIEW_PATH.fullmatch(url.path)):
                d = Decision.model_validate(body)
                return 200, self.reviews.decide(m.group(1), d.decision, d.reason)
            if method == "POST" and (m := DELIVERY_PATH.fullmatch(url.path)):
                return 200, self.reviews.deliver(m.group(1), Delivery.model_validate(body).sha256)
            if method == "GET" and (m := MEDIA_PATH.fullmatch(url.path)):
                return self.media(*m.groups())
            if method == "GET" and (m := LIBRARY_PATH.fullmatch(url.path)):
                path = self.reviews.library.file(*m.groups())
                return (200, FileReply(path, FILES[path.name])) if path else self._missing()
        except ValidationError as e:
            parts = [f"{'.'.join(map(str, x['loc'])) or 'request'}: {x['msg']}" for x in e.errors()[:5]]
            return 400, error("bad_request", BAD_INPUT, "; ".join(parts))
        except ReviewError as e:
            return e.status, error(e.code, e.error_class, str(e))
        return None

    @staticmethod
    def _missing() -> Answer:
        return 404, error("file_not_found", BAD_INPUT, "no such file")

    def media(self, job_id: str, name: str) -> Answer:
        row = self.reviews.store.get(job_id)
        # A job the quality check failed keeps its last video, so that it can be watched.
        watchable = row and (row["status"] == st.SUCCEEDED or (row["error"] or {}).get("code") == "qa_failed")
        if name not in JOB_MEDIA or not watchable:
            return self._missing()
        if row["library_path"]:
            moved = error("moved_to_library", BAD_INPUT, "the video was approved and is in the library")
            return 404, moved | {"library": f"/library/{row['library_path']}/{name}"}
        jobs_dir = self.reviews.jobs_dir
        path = jobs_dir / job_id / "out" / name
        if not path.is_file() or not path.resolve().is_relative_to(jobs_dir.resolve()):
            return self._missing()
        return 200, FileReply(path, JOB_MEDIA[name])
