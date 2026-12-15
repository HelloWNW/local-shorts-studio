"""The sound library: built-in clips that ship with the images, and the user's clips in $LSS_SOUNDS_DIR.

Two kinds, the same system: `sfx` (short effects) and `bgm` (background music). Clips are grouped in categories by
meaning ("surprise", "calm"); a class selects categories and clips, the language model picks a category, and the
render picks a random clip inside it (docs/sounds.md).

User files: <dir>/<kind>/<category>/<clip>.wav (48 kHz stereo PCM, made by lss.sounds.media) and <dir>/library.json
with the user's categories and clips. Writes take a file lock and replace library.json atomically.
"""

from __future__ import annotations

import contextlib
import csv
import fcntl
import hashlib
import json
import os
import re
import threading
import time
import unicodedata
import wave
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from lss.sounds.builtin import BUILTIN, KINDS, builtin_dir

DIR_ENV, DEFAULT_DIR = "LSS_SOUNDS_DIR", "/data/sounds"
STATE = "library.json"
ID_PATTERN = r"^[a-z][a-z0-9-]{1,31}$"
ID_RE = re.compile(ID_PATTERN)
RESERVED = {"categories", "clips"}  # path words of the HTTP API
MAX_CATEGORIES = 40  # per kind; they all go into one prompt
MAX_CLIPS = 30  # per category
MAX_TOTAL_BYTES = 2 * 1024**3  # every user clip together
MAX_DESCRIPTION = 300

Kind = Literal["sfx", "bgm"]
Selection = Mapping[str, "list[str] | str"]  # category -> clip ids, or "all"
Users = Callable[[str, str, str | None], list[str]]  # (kind, category, clip or None) -> class ids that name it
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_DESCRIPTION)]


class SoundError(Exception):
    """`code`: not_found, exists, builtin, limit, in_use, invalid or full. `classes`: who uses it (in_use)."""

    def __init__(self, code: str, message: str, classes: list[str] | None = None):
        super().__init__(message)
        self.code, self.classes = code, classes or []


class NewCategory(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=ID_PATTERN)
    name: Text
    description: Description


class CategoryPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Text | None = None
    description: Description | None = None


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / w.getframerate()


def slug(name: str, taken: set[str]) -> str:
    """A clip id from its name: ascii letters, digits and dashes, unique among `taken`."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    base = re.sub(r"[^a-z0-9]+", "-", ascii_name).strip("-")
    base = re.sub(r"^[^a-z]+", "", base)[:24].strip("-")
    if not ID_RE.match(base) or base in RESERVED:
        base = "clip"
    found, n = base, 1
    while found in taken:
        n += 1
        found = f"{base}-{n}"
    return found


class SoundLibrary:
    def __init__(
        self,
        folder: str | Path | None = None,
        *,
        builtin: str | Path | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.dir = Path(folder or os.environ.get(DIR_ENV) or DEFAULT_DIR)
        self.builtin_dir = Path(builtin) if builtin else builtin_dir()
        self.clock = clock
        self._lock = threading.RLock()
        self._builtin_cache: dict[Path, tuple[tuple[int, int], dict]] = {}

    # ---------- reading ----------
    def categories(self, kind: str) -> list[dict]:
        """Every category of `kind`, built-ins first, each with its clips."""
        _kind(kind)
        state = self._state()
        out = [
            {"id": c.id, "kind": kind, "name": c.name, "description": c.description, "builtin": True, "clips": []}
            for c in BUILTIN
            if c.kind == kind
        ]
        out += [
            {k: c[k] for k in ("id", "name", "description")} | {"kind": kind, "builtin": False, "clips": []}
            for c in state["categories"]
            if c["kind"] == kind
        ]
        by_id = {c["id"]: c for c in out}
        for clip in self._builtin_clips(kind):
            if clip["category"] in by_id:
                by_id[clip["category"]]["clips"].append(_public(clip))
        for clip in state["clips"]:
            if clip["kind"] == kind and clip["category"] in by_id:
                by_id[clip["category"]]["clips"].append(_public({**clip, "builtin": False}))
        return out

    def category(self, kind: str, category: str) -> dict:
        found = next((c for c in self.categories(kind) if c["id"] == category), None)
        if found is None:
            raise SoundError("not_found", f"no {kind} category {category!r}")
        return found

    def clip_path(self, kind: str, category: str, clip_id: str) -> Path:
        """The wav of a clip; SoundError not_found."""
        clip = next((c for c in self.category(kind, category)["clips"] if c["id"] == clip_id), None)
        if clip is None:
            raise SoundError("not_found", f"no clip {clip_id!r} in {kind} category {category!r}")
        return self._root(clip["builtin"]) / kind / category / f"{clip_id}.wav"

    def check(self, kind: str, selection: Selection | None) -> list[str]:
        """Problems of a class's selection: categories or clips that are not in the library."""
        if not selection:
            return []
        have = {c["id"]: {x["id"] for x in c["clips"]} for c in self.categories(kind)}
        problems = []
        for category, clips in selection.items():
            if category not in have:
                problems.append(f"{kind} category {category!r} is not in the library")
            elif clips != "all":
                problems += [
                    f"{kind} clip {category}/{c} is not in the library" for c in clips if c not in have[category]
                ]
        return problems

    def resolve(self, kind: str, selection: Selection | None) -> tuple[dict[str, dict], list[str]]:
        """The clips a selection stands for: {category: {name, description, clips: [{id, sha256, builtin, file}]}}.

        None selects every clip of every category. Categories without a clip are left out; names that are not in the
        library come back as warnings, so a class that names a deleted clip still works.
        """
        categories = {c["id"]: c for c in self.categories(kind)}
        wanted = {c: "all" for c in categories} if selection is None else selection
        out: dict[str, dict] = {}
        warnings = self.check(kind, wanted)
        for category, clips in wanted.items():
            if category not in categories:
                continue
            found = categories[category]
            chosen = [c for c in found["clips"] if clips == "all" or c["id"] in clips]
            if chosen:
                out[category] = {
                    "name": found["name"],
                    "description": found["description"],
                    "clips": [
                        {
                            "id": c["id"],
                            "sha256": c["sha256"],
                            "builtin": c["builtin"],
                            "file": f"{kind}/{category}/{c['id']}.wav",
                        }
                        for c in chosen
                    ],
                }
        return out, warnings

    def _root(self, builtin: bool) -> Path:
        return self.builtin_dir if builtin else self.dir

    def _builtin_clips(self, kind: str) -> list[dict]:
        """The built-in wavs of `kind` that LICENSES.csv lists (README §7.9: no license row, not used)."""
        table = self.builtin_dir / "LICENSES.csv"
        if not table.is_file():
            return []
        out = []
        with table.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                parts = Path(row.get("file") or "").parts
                if len(parts) != 3 or parts[0] != kind or not row.get("license") or not parts[2].endswith(".wav"):
                    continue
                path = self.builtin_dir.joinpath(*parts)
                if ID_RE.match(parts[1]) and ID_RE.match(path.stem) and path.is_file():
                    out.append(self._builtin_info(path, parts[1]))
        return out

    def _builtin_info(self, path: Path, category: str) -> dict:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        cached = self._builtin_cache.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        info = {
            "id": path.stem,
            "category": category,
            "name": path.stem.replace("-", " "),
            "duration_sec": round(wav_seconds(path), 3),
            "sha256": _digest(path),
            "builtin": True,
            "added_at": 0.0,
        }
        self._builtin_cache[path] = (stamp, info)
        return info

    def _state(self) -> dict:
        try:
            data = json.loads((self.dir / STATE).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"categories": [], "clips": []}
        if not isinstance(data, dict):
            raise ValueError(f"{STATE} is not an object")
        return {"categories": list(data.get("categories") or []), "clips": list(data.get("clips") or [])}

    # ---------- writing ----------
    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict]:
        """The state under the thread and file lock; what the block leaves in it is written back."""
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / ".lock", "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                state = self._state()
                before = json.dumps(state, sort_keys=True)
                yield state
                if json.dumps(state, sort_keys=True) != before:
                    path = self.dir / STATE
                    tmp = path.with_name(STATE + ".tmp")
                    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                    tmp.replace(path)

    def add_category(self, kind: str, body: object) -> dict:
        """ValidationError for a bad body; SoundError exists or limit."""
        _kind(kind)
        new = NewCategory.model_validate(body)
        if new.id in RESERVED:
            raise SoundError("invalid", f"{new.id!r} is a reserved word")
        with self._locked() as state:
            ids = [c["id"] for c in self.categories(kind)]
            if new.id in ids:
                raise SoundError("exists", f"{kind} category {new.id!r} exists already")
            if len(ids) >= MAX_CATEGORIES:
                raise SoundError("limit", f"there can be at most {MAX_CATEGORIES} {kind} categories")
            state["categories"].append({"kind": kind, **new.model_dump(), "created_at": self.clock()})
        return self.category(kind, new.id)

    def patch_category(self, kind: str, category: str, body: object) -> dict:
        changes = CategoryPatch.model_validate(body).model_dump(exclude_none=True)
        with self._locked() as state:
            if self.category(kind, category)["builtin"]:
                raise SoundError("builtin", f"the built-in category {category!r} cannot be changed")
            for c in state["categories"]:
                if (c["kind"], c["id"]) == (kind, category):
                    c.update(changes)
        return self.category(kind, category)

    def delete_category(self, kind: str, category: str, users: Users) -> None:
        with self._locked() as state:
            if self.category(kind, category)["builtin"]:
                raise SoundError("builtin", f"the built-in category {category!r} cannot be deleted; unselect it")
            if found := users(kind, category, None):
                raise SoundError("in_use", f"classes use {kind} category {category!r}: {', '.join(found)}", found)
            gone = [c for c in state["clips"] if (c["kind"], c["category"]) == (kind, category)]
            state["clips"] = [c for c in state["clips"] if c not in gone]
            state["categories"] = [c for c in state["categories"] if (c["kind"], c["id"]) != (kind, category)]
        for c in gone:
            (self.dir / kind / category / f"{c['id']}.wav").unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            (self.dir / kind / category).rmdir()

    def add_clip(self, kind: str, category: str, name: str, wav: Path) -> dict:
        """Move a finished wav (lss.sounds.media) into the library. SoundError not_found, limit or full."""
        name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()[:60] or "clip"
        with self._locked() as state:
            clips = self.category(kind, category)["clips"]
            if len(clips) >= MAX_CLIPS:
                raise SoundError("limit", f"a category holds at most {MAX_CLIPS} clips")
            if self.user_bytes() + wav.stat().st_size > MAX_TOTAL_BYTES:
                raise SoundError("full", "the sound library is full; delete clips first")
            clip = {
                "kind": kind,
                "category": category,
                "id": slug(name, {c["id"] for c in clips}),
                "name": name,
                "duration_sec": round(wav_seconds(wav), 3),
                "sha256": _digest(wav),
                "added_at": self.clock(),
            }
            target = self.dir / kind / category / f"{clip['id']}.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            wav.replace(target)
            state["clips"].append(clip)
        return {**_public({**clip, "builtin": False}), "category": category}

    def delete_clip(self, kind: str, category: str, clip_id: str, users: Users) -> None:
        with self._locked() as state:
            path = self.clip_path(kind, category, clip_id)
            if path.is_relative_to(self.builtin_dir) and self.builtin_dir != self.dir:
                raise SoundError("builtin", f"the built-in clip {clip_id!r} cannot be deleted; unselect it")
            if found := users(kind, category, clip_id):
                raise SoundError("in_use", f"classes use {kind} clip {category}/{clip_id}: {', '.join(found)}", found)
            state["clips"] = [
                c for c in state["clips"] if (c["kind"], c["category"], c["id"]) != (kind, category, clip_id)
            ]
        path.unlink(missing_ok=True)

    def user_bytes(self) -> int:
        return sum(p.stat().st_size for kind in KINDS for p in (self.dir / kind).glob("*/*.wav"))

    def incoming(self) -> Path:
        """Where uploads are written while they are checked: on the library's disk, not in memory."""
        path = self.dir / ".incoming"
        path.mkdir(parents=True, exist_ok=True)
        return path


def locate(entry: Mapping, *, builtin_root: Path, user_root: Path) -> Path | None:
    """The file of a resolved clip ({file, sha256, builtin}), or None if it is gone, changed or outside its root."""
    root = (builtin_root if entry.get("builtin") else user_root).resolve()
    path = (root / str(entry.get("file") or "")).resolve()
    if root not in path.parents or not path.is_file():
        return None
    return path if _digest(path) == entry.get("sha256") else None


def _kind(kind: str) -> None:
    if kind not in KINDS:
        raise SoundError("not_found", f"kind must be one of {', '.join(KINDS)}")


def _public(clip: dict) -> dict:
    return {k: clip[k] for k in ("id", "name", "duration_sec", "sha256", "builtin", "added_at")}
