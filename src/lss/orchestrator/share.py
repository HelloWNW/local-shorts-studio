"""Results shared between jobs on the same source: ja and en of one URL download, transcribe, crop and describe once.

Kept in memory only, so a restart (which every deployment is) never reuses what older code or models produced.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from lss.orchestrator.request import JobRequest
from lss.orchestrator.result import read_json

FOLDER = {
    "fetch": "src",
    "asr": "asr",
    "reframe": "reframe",
    "scene": "scene",
    "locate": "scene/scene.json",
    "ocr": "ocr",
}  # what can be shared, and where a job has it
MAX_AGE_SEC = 6 * 3600.0  # comments and view counts of the source change
TRACKING = ("utm_", "igsh", "igshid", "fbclid", "si")


def source_id(url: str) -> str:
    """The URL without fragment and tracking parameters."""
    p = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True)
             if k not in TRACKING and not k.startswith("utm_")]  # fmt: skip
    return urlunsplit((p.scheme, p.netloc.lower(), p.path.rstrip("/"), urlencode(query), ""))


def share_key(stage: str, job_dir: Path, req: JobRequest) -> tuple | None:
    """Two jobs with the same key get the same output from `stage`. None: the stage is not shared.

    Ask when the stage's inputs exist: the cut is read from the job folder.
    """
    if stage not in FOLDER or not req.url:
        return None
    key: tuple = (stage, source_id(req.url))
    if stage == "fetch":
        return key
    key += (req.source_lang,)
    if stage == "asr":
        return key
    segment = (read_json(job_dir / "highlight" / "segments.json").get("segments") or [None])[0]
    return (*key, segment["start"], segment["end"]) if segment else None


@dataclass
class _Entry:
    job_id: str
    done_at: float | None = None  # None: that job is working on it now


class Shared:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_age_sec: float = MAX_AGE_SEC):
        self.clock, self.max_age_sec = clock, max_age_sec
        self._entries: dict[tuple, _Entry] = {}

    def begin(self, key: tuple, job_id: str) -> None:
        now = self.clock()
        self._entries = {k: e for k, e in self._entries.items() if e.done_at is None or self._fresh(e, now)}
        self._entries[key] = _Entry(job_id)

    def end(self, key: tuple, job_id: str, *, ok: bool) -> None:
        entry = self._entries.get(key)
        if entry is None or entry.job_id != job_id:
            return
        if ok:
            entry.done_at = self.clock()
        else:
            del self._entries[key]

    def forget(self, key: tuple) -> None:
        self._entries.pop(key, None)

    def in_progress(self, key: tuple) -> bool:
        entry = self._entries.get(key)
        return entry is not None and entry.done_at is None

    def donor(self, key: tuple) -> str | None:
        entry = self._entries.get(key)
        return entry.job_id if entry and entry.done_at is not None and self._fresh(entry, self.clock()) else None

    def _fresh(self, entry: _Entry, now: float) -> bool:
        return now - entry.done_at < self.max_age_sec


def _link_or_copy(src: str, dst: str) -> None:
    """JSON is copied, because it is edited below; media are hard links where the file system has them."""
    if not src.endswith(".json"):
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copyfile(src, dst)


def _renamed(text: str, donor: Path, target: Path) -> str:
    """A JSON record with "<job id>" and "<job id>/file" of the donor turned into the target's."""
    return re.sub(rf'"{re.escape(donor.name)}(?=["/])', f'"{target.name}', text)


def copy_stage(stage: str, donor: Path, target: Path) -> None:
    """Put the donor job's output of `stage` into the target job's folder. OSError if it is gone."""
    name = FOLDER[stage]
    if name.endswith(".json"):  # an update of one file, which other stages may be reading
        part = target / f"{name}.copy"
        part.write_text(_renamed((donor / name).read_text(encoding="utf-8"), donor, target), encoding="utf-8")
        part.replace(target / name)
        return
    tmp = target / f".{name}.copy"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        shutil.copytree(donor / name, tmp, copy_function=_link_or_copy, ignore=shutil.ignore_patterns(".*", "*.tmp"))
        for path in tmp.rglob("*.json"):
            path.write_text(_renamed(path.read_text(encoding="utf-8"), donor, target), encoding="utf-8")
        shutil.rmtree(target / name, ignore_errors=True)
        tmp.replace(target / name)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
