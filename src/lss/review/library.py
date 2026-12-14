"""The library of approved videos: `<library>/<class>/<YYYY-MM-DD>_<job_id>/`, without the source video.

A folder is written under a temporary name, checked against the job folder (size and SHA-256) and then renamed, so a
folder with its final name is always complete.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

FILES = {
    "final.mp4": "video/mp4",
    "thumb.jpg": "image/jpeg",
    "subtitles.srt": "application/x-subrip; charset=utf-8",
    "metadata.json": "application/json; charset=utf-8",
}
NO_CLASS = "unclassified"  # jobs from before classes existed
CLASS_ID = re.compile(r"^[a-z][a-z0-9-]{1,31}$")
FOLDER = re.compile(r"^\d{4}-\d{2}-\d{2}_[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
TEMP = ".tmp-"


class LibraryError(Exception):
    pass


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sync_dir(path: Path) -> None:
    with contextlib.suppress(OSError):  # not every mounted file system can do this for a folder
        _sync(path)


class Library:
    def __init__(self, root: str | Path | None):
        self.root = Path(root) if root else None

    def ready(self) -> bool:
        """The root is never created here: a missing folder means that the disk is not mounted."""
        return self.root is not None and self.root.is_dir()

    def file(self, class_id: str, folder: str, name: str) -> Path | None:
        """One file of the library, or None. Only known names, and nothing outside the root."""
        if not self.ready() or not CLASS_ID.match(class_id) or not FOLDER.match(folder) or name not in FILES:
            return None
        path = self.root / class_id / folder / name
        if not path.is_file() or not path.resolve().is_relative_to(self.root.resolve()):
            return None
        return path

    def metadata(self, relative: str) -> dict:
        class_id, _, folder = relative.partition("/")
        path = self.file(class_id, folder, "metadata.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path else {}
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def add(self, job_id: str, class_id: str | None, media: dict[str, Path], texts: dict[str, str], metadata: dict,
            now: float) -> str:  # fmt: skip
        """Copy and verify one video; returns its path in the library. Raises LibraryError or OSError."""
        if not self.ready():
            raise LibraryError("the library folder is not available")
        class_id = class_id or NO_CLASS
        relative = f"{class_id}/{time.strftime('%Y-%m-%d', time.localtime(now))}_{job_id}"
        if not CLASS_ID.match(class_id) or not FOLDER.match(relative.partition("/")[2]):
            raise LibraryError("the class or job id cannot be a folder name")
        tmp = self.root / f"{TEMP}{job_id}"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            tmp.mkdir()
            sums = {}
            for name, source in media.items():
                shutil.copyfile(source, tmp / name)
                _sync(tmp / name)
                digest = _sha256(tmp / name)
                size = (tmp / name).stat().st_size
                if size != source.stat().st_size or digest != _sha256(source):
                    raise LibraryError(f"the copy of {name} differs from the original")
                sums[name] = {"size": size, "sha256": digest}
            texts = {**texts, "metadata.json": json.dumps({**metadata, "files": sums}, ensure_ascii=False, indent=2)}
            for name, text in texts.items():
                (tmp / name).write_text(text + "\n" if text else "", encoding="utf-8")
                _sync(tmp / name)
            _sync_dir(tmp)
            self.remove(job_id)  # left by an approve that stopped before it was recorded
            target = self.root / relative
            target.parent.mkdir(exist_ok=True)
            tmp.rename(target)
            _sync_dir(target.parent)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return relative

    def find(self, job_id: str) -> list[Path]:
        if not self.ready():
            return []
        return [p for p in self.root.glob(f"*/*_{job_id}") if FOLDER.match(p.name) and p.name[11:] == job_id]

    def remove(self, job_id: str) -> None:
        for path in self.find(job_id):
            shutil.rmtree(path)

    def sweep(self) -> None:
        """Remove half-written folders of an earlier process."""
        if self.ready():
            for path in self.root.glob(f"{TEMP}*"):
                shutil.rmtree(path, ignore_errors=True)
