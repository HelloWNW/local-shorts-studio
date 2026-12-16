"""The class files in $LSS_CLASSES_DIR, plus the built-in `cats`."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from lss.classes.model import BUILTIN, EFFECTIVE, MAX_PROPOSED_FROM, SOUNDS, Edit, Fit, Status, VideoClass
from lss.config import TtsSettings, TtsVoice
from lss.sounds.builtin import BUILTIN as BUILTIN_SOUNDS
from lss.sounds.library import SoundLibrary

DIR_ENV, DEFAULT_DIR = "LSS_CLASSES_DIR", "/data/classes"
MAX_CLASSES = 20  # they all go into one prompt
MAX_PROPOSED = 10  # automatic proposals waiting for the owner (not in the prompt)
UNUSED = ("disabled", "proposed")  # statuses a video is never given


class ClassError(Exception):
    """`code`: not_found, exists, limit or invalid (names sounds that are not in the library)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class NewClass(BaseModel):
    """What a client may set when it adds a class."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    status: Status = "draft"
    fit: Fit
    edit: Edit = Edit()


class ClassPatch(BaseModel):
    """What a client may change: a JSON merge patch, so the parts are checked after merging."""

    model_config = ConfigDict(extra="forbid")

    name: Any = None
    status: Any = None
    fit: Any = None
    edit: Any = None


def builtin_cats(voices: Mapping[str, TtsVoice] | None = None) -> VideoClass:
    """The look and sound every video had before there were classes. The voices are those of config.yaml. Null colours
    and prompts: the style files and our own prompts, unchanged."""
    voices = TtsSettings().voices if voices is None else voices
    return VideoClass.model_validate(
        {
            "id": BUILTIN,
            "name": "Cats",
            "status": "active",
            "fit": {
                "description": "Videos whose main subject is a cat or a kitten.",
                "include": [
                    "cats or kittens doing something funny, cute, clever or surprising",
                    "a cat together with people or other animals, when the cat is what the video is about",
                ],
                "exclude": [
                    "videos about dogs or other animals",
                    "videos in which a cat is only seen in passing",
                ],
            },
            "edit": {
                "voiceover": "full",
                "voice": {lang: v.model_dump() for lang, v in voices.items() if lang in ("ja", "en")},
                "subtitles": {"font": "Noto Sans CJK JP", "size_scale": 1.0},
                "sound": {
                    "sfx": {c.id: "all" for c in BUILTIN_SOUNDS if c.kind == "sfx"},
                    "sfx_max": 4,
                    "sfx_volume": 1.0,
                    "duck_db": -12,
                },
                "music": {"bgm": {}, "volume": 0.25, "duck_db": -10, "fade_sec": 1.0},
                "frame": {"background": "#000000", "corner_radius_pct": 0},
                "effects": {
                    "cut": "none",
                    "punch_in": {"on": False, "scale": 1.1, "at": "emphasis"},
                    "text": "none",
                    "keywords": "colour",
                    "title": "static",
                    "shake": False,
                },
            },
            "created_by": "builtin",
        }
    )


def merge_patch(target: Any, patch: Any) -> Any:
    """JSON merge patch (RFC 7386): objects are merged, null removes a key, everything else replaces."""
    if not isinstance(patch, dict):
        return patch
    out = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            out.pop(key, None)
        else:
            out[key] = merge_patch(out.get(key), value)
    return out


class ClassStore:
    def __init__(
        self,
        folder: str | Path | None = None,
        *,
        voices: Mapping[str, TtsVoice] | None = None,
        clock: Callable[[], float] = time.time,
        sounds: SoundLibrary | None = None,
    ):
        self.dir = Path(folder or os.environ.get(DIR_ENV) or DEFAULT_DIR)
        self.sounds = sounds or SoundLibrary()
        self.clock = clock
        self._cats = builtin_cats(voices)
        self._lock = threading.RLock()
        self._read: dict[Path, tuple[tuple[int, int], VideoClass | None]] = {}

    # ---------- reading ----------
    def all(self) -> dict[str, VideoClass]:
        """Every class by id, `cats` first. A file that cannot be read is reported once and left out."""
        with self._lock:
            found = {BUILTIN: self._cats}
            for path in sorted(self.dir.glob("*.json")):
                if cls := self._load(path):
                    found[cls.id] = cls
            return found

    def get(self, class_id: str) -> VideoClass:
        try:
            return self.all()[class_id]
        except KeyError:
            raise ClassError("not_found", f"no class {class_id!r}") from None

    def candidates(self) -> list[VideoClass]:
        """The classes a video may be given: active ones and drafts."""
        return [c for c in self.all().values() if c.status not in UNUSED]

    def snapshot(self, cls: VideoClass) -> dict:
        """The class as it is now, with `effective` (its edit after the fallback to `cats`) and `sounds` (the clips
        its selections stand for now, so a later change of the library does not change a job that has it)."""
        cats = self.all()[BUILTIN]
        base = cats.edit.over(self._cats.edit)
        edit = base if cls.id == BUILTIN else cls.edit.over(base)
        effective = edit.model_dump(exclude_none=True)
        if cls.id != BUILTIN and cls.edit.sound.sfx is None:  # a class without a choice gets every category
            effective["sound"].pop("sfx", None)
        sfx, sfx_warnings = self.sounds.resolve("sfx", effective["sound"].get("sfx"))
        bgm, bgm_warnings = self.sounds.resolve("bgm", effective["music"].get("bgm") or {})
        sounds = {"sfx": sfx, "bgm": bgm, "warnings": sfx_warnings + bgm_warnings}
        return {**_dump(cls), EFFECTIVE: effective, SOUNDS: sounds}

    def _check_sounds(self, cls: VideoClass) -> None:
        problems = self.sounds.check("sfx", cls.edit.sound.sfx) + self.sounds.check("bgm", cls.edit.music.bgm)
        if problems:
            raise ClassError("invalid", "; ".join(problems[:5]))

    def _load(self, path: Path) -> VideoClass | None:
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            if path in self._read and self._read[path][0] == stamp:
                return self._read[path][1]
            cls = None
            try:
                cls = VideoClass.model_validate_json(path.read_text(encoding="utf-8"))
                if cls.id != path.stem:
                    raise ValueError(f"the file name must be {cls.id}.json")
            except ValueError as e:
                print(f"classes: {path.name} ignored: {e}", file=sys.stderr, flush=True)
                cls = None
            self._read[path] = (stamp, cls)
            return cls
        except OSError as e:
            print(f"classes: {path.name} unreadable: {e}", file=sys.stderr, flush=True)
            return None

    # ---------- writing ----------
    def create(self, body: object) -> VideoClass:
        """ValidationError for a bad body, ClassError if the id is taken."""
        new = NewClass.model_validate(body)
        now = self.clock()
        cls = VideoClass.model_validate({**new.model_dump(), "created_at": now, "updated_at": now})
        self._add(cls)
        return cls

    def propose(self, body: object, job_id: str) -> VideoClass:
        """Save a class the model proposed for a held job, with the status `proposed`. Never replaces a class:
        ClassError `exists` if the id is taken (also by a broken file), `limit` if too many proposals wait."""
        new = NewClass.model_validate({**(body if isinstance(body, dict) else {}), "status": "proposed"})
        now = self.clock()
        cls = VideoClass.model_validate(
            {**new.model_dump(), "created_by": "auto", "proposed_from": [job_id], "created_at": now, "updated_at": now}
        )
        self._add(cls)
        return cls

    def add_proposed_from(self, class_id: str, job_id: str) -> VideoClass | None:
        """Note one more held job for a proposed class. Only that list changes: not the version, not what the
        owner may have edited. None if the class is not (or no longer) a proposal, or already has the job."""
        with self._lock:
            cls = self.all().get(class_id)
            if cls is None or cls.status != "proposed" or job_id in cls.proposed_from:
                return None
            jobs = [*cls.proposed_from, job_id][-MAX_PROPOSED_FROM:]
            cls = cls.model_copy(update={"proposed_from": jobs})
            self._write(cls)
            return cls

    def _add(self, cls: VideoClass) -> None:
        self._check_sounds(cls)
        with self._lock:
            have = self.all()
            # Also a file that is there but broken: never overwrite what somebody wrote.
            if cls.id in have or self._path(cls.id).exists():
                raise ClassError("exists", f"class {cls.id!r} exists already; change it instead")
            proposed = sum(c.status == "proposed" for c in have.values())
            if cls.status == "proposed" and proposed >= MAX_PROPOSED:
                raise ClassError("limit", f"at most {MAX_PROPOSED} proposed classes can wait")
            if cls.status != "proposed" and len(have) - proposed >= MAX_CLASSES:
                raise ClassError("limit", f"there can be at most {MAX_CLASSES} classes")
            self._write(cls)

    def patch(self, class_id: str, body: object) -> VideoClass:
        changes = ClassPatch.model_validate(body).model_dump(exclude_unset=True)
        with self._lock:
            old = self.get(class_id)
            merged = merge_patch(_dump(old), changes)
            merged |= {"version": old.version + 1, "updated_at": self.clock()}
            cls = VideoClass.model_validate(merged)
            self._check_sounds(cls)
            self._write(cls)
        return cls

    def _path(self, class_id: str) -> Path:
        return self.dir / f"{class_id}.json"

    def _write(self, cls: VideoClass) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(cls.id)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(cls.model_dump_json(indent=2, exclude_none=True) + "\n", encoding="utf-8")
        tmp.replace(path)
        self._read.pop(path, None)


def _dump(cls: VideoClass) -> dict:
    return cls.model_dump(exclude_none=True)
