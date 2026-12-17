"""Sound library and render-option routes of the orchestrator's HTTP API (lss-internal only; docs/sounds.md).

GET    /sounds?kind=sfx|bgm                              {"sfx": [category...], "bgm": [...]}
POST   /sounds/<kind>/categories   {id, name, description}   201 the category
PATCH  /sounds/<kind>/categories/<id>   {name?, description?}
DELETE /sounds/<kind>/categories/<id>                    409 in_use with "classes" when a class names it
POST   /sounds/<kind>/<category>/clips?name=             raw body (application/octet-stream): 201 the clip
DELETE /sounds/<kind>/<category>/clips/<clip_id>
GET    /sounds/<kind>/<category>/clips/<clip_id>.wav     audio/wav, Range and HEAD
GET    /render/options                                   fonts, voice references and limits for the editor
"""

from __future__ import annotations

import re
import typing
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pydantic import ValidationError

from lss.classes import ClassStore
from lss.classes.model import ColourLimits, Effects, FontName, Frame, Music, PunchIn, Sound, SubtitleLook, Voiceover
from lss.config import TtsVoice
from lss.orchestrator.errors import BAD_INPUT, INTERNAL
from lss.orchestrator.http import FileReply, RawBody, error
from lss.sounds.builtin import KINDS
from lss.sounds.library import MAX_CATEGORIES, MAX_CLIPS, MAX_DESCRIPTION, SoundError, SoundLibrary
from lss.sounds.media import LIMITS, UploadError, convert

SLUG = r"[a-z][a-z0-9-]{1,31}"
KIND = r"(sfx|bgm)"
CATEGORIES = re.compile(rf"^/sounds/{KIND}/categories$")
CATEGORY = re.compile(rf"^/sounds/{KIND}/categories/({SLUG})$")
CLIPS = re.compile(rf"^/sounds/{KIND}/({SLUG})/clips$")
CLIP = re.compile(rf"^/sounds/{KIND}/({SLUG})/clips/({SLUG})$")
CLIP_WAV = re.compile(rf"^/sounds/{KIND}/({SLUG})/clips/({SLUG})\.wav$")
STATUS = {"not_found": 404, "exists": 409, "builtin": 409, "in_use": 409, "limit": 409, "invalid": 400, "full": 507}
PREVIEW_TEXT = 200  # POST /tts/preview (worker `editor`)
Answer = tuple[int, dict | FileReply]


def _range(model: type, field: str) -> dict:
    """{min, max} of a numeric pydantic field."""
    out = {}
    for m in model.model_fields[field].metadata:
        for key, name in (("ge", "min"), ("le", "max")):
            if getattr(m, key, None) is not None:
                out[name] = getattr(m, key)
    return out


def _choices(annotation: object) -> list[str]:
    """The values of a Literal, also inside `Literal[...] | None`."""
    if typing.get_origin(annotation) is typing.Literal:
        return [a for a in typing.get_args(annotation) if a is not None]
    return [x for a in typing.get_args(annotation) for x in _choices(a)]


def render_options() -> dict:
    """Everything the class editor offers, so it never hard-codes a choice."""
    return {
        "fonts": _choices(FontName),
        "voiceover": _choices(Voiceover),
        "burned_in_mode": _choices(SubtitleLook.model_fields["burned_in_mode"].annotation),
        "voice_references": _choices(TtsVoice.model_fields["reference"].annotation),
        "effects": {
            **{k: _choices(Effects.model_fields[k].annotation) for k in ("cut", "text", "keywords", "title")},
            "punch_in": {"at": _choices(PunchIn.model_fields["at"].annotation), "scale": _range(PunchIn, "scale")},
            "shake": [False, True],
            "default": {
                "cut": "none",
                "punch_in": {"on": False, "scale": 1.1, "at": "emphasis"},
                "text": "none",
                "keywords": "colour",
                "title": "static",
                "shake": False,
            },
        },
        "limits": {
            "subtitles": {"size_scale": _range(SubtitleLook, "size_scale"), "colour": ColourLimits},
            "sound": {k: _range(Sound, k) for k in ("sfx_max", "sfx_volume", "duck_db")},
            "music": {k: _range(Music, k) for k in ("volume", "duck_db", "fade_sec")},
            "frame": {
                "layout": _choices(Frame.model_fields["layout"].annotation),
                "corner_radius_pct": _range(Frame, "corner_radius_pct"),
                "background": ColourLimits,
            },
            "voice": {"speed": _range(TtsVoice, "speed"), "preview_text": PREVIEW_TEXT},
            "prompts": {"max_chars": 2000},
            "uploads": {
                kind: {"max_bytes": x.max_bytes, "max_sec": x.max_sec, "formats": ["wav", "mp3", "ogg", "flac", "m4a"]}
                for kind, x in LIMITS.items()
            },
            "categories": {"max_per_kind": MAX_CATEGORIES, "max_clips": MAX_CLIPS, "description": MAX_DESCRIPTION},
        },
    }


class SoundRoutes:
    def __init__(self, library: SoundLibrary, classes: ClassStore, *, log=None):
        self.library, self.classes, self.log = library, classes, log or (lambda *a, **k: None)

    def users(self, kind: str, category: str, clip: str | None) -> list[str]:
        """Classes whose selection names the category (or, with `clip`, that clip by name)."""
        found = []
        for cls in self.classes.all().values():
            chosen = cls.edit.sound.sfx if kind == "sfx" else cls.edit.music.bgm
            if not chosen or category not in chosen:
                continue
            if clip is None or (chosen[category] != "all" and clip in chosen[category]):
                found.append(cls.id)
        return found

    def upload_target(self, method: str, target: str) -> tuple[int, Path] | None:
        """(max bytes, folder) when this request may carry a raw body; the HTTP layer streams it there."""
        m = CLIPS.match(urlsplit(target).path)
        if method != "POST" or not m:
            return None
        return LIMITS[m.group(1)].max_bytes, self.library.incoming()

    def route(self, method: str, target: str, body: object) -> Answer | None:
        """None when the path is not one of these."""
        url = urlsplit(target)
        path, query = url.path, parse_qs(url.query)
        if (method, path) == ("GET", "/render/options"):
            return 200, render_options()
        if path != "/sounds" and not path.startswith("/sounds/"):
            return None
        try:
            return self._sounds(method, path, query, body)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg']}" for x in e.errors()[:5])
            return 400, error("bad_request", BAD_INPUT, problems)
        except SoundError as e:
            payload = error(f"sound_{e.code}", BAD_INPUT, str(e))
            if e.classes:
                payload["error"]["classes"] = e.classes
            return STATUS.get(e.code, 400), payload
        except UploadError as e:
            return 415, error("sound_rejected", BAD_INPUT, str(e))
        except (OSError, ValueError) as e:
            return 500, error("sound_library", INTERNAL, f"{type(e).__name__}: {e}")

    def _sounds(self, method: str, path: str, query: dict, body: object) -> Answer:
        lib = self.library
        if path == "/sounds" and method == "GET":
            kinds = query.get("kind") or list(KINDS)
            if any(k not in KINDS for k in kinds):
                return 400, error("bad_request", BAD_INPUT, "kind must be sfx or bgm")
            return 200, {k: lib.categories(k) for k in KINDS if k in kinds}
        if (m := CATEGORIES.match(path)) and method == "POST":
            found = lib.add_category(m.group(1), body)
            self.log("sound_category_added", kind=m.group(1), category=found["id"])
            return 201, found
        if m := CATEGORY.match(path):
            kind, category = m.groups()
            if method == "PATCH":
                found = lib.patch_category(kind, category, body)
                self.log("sound_category_changed", kind=kind, category=category, fields=sorted(body or {}))
                return 200, found
            if method == "DELETE":
                lib.delete_category(kind, category, self.users)
                self.log("sound_category_deleted", kind=kind, category=category)
                return 200, {"deleted": category, "kind": kind}
        if (m := CLIPS.match(path)) and method == "POST":
            return self._upload(m.group(1), m.group(2), (query.get("name") or ["clip"])[0], body)
        if (m := CLIP.match(path)) and method == "DELETE":
            kind, category, clip = m.groups()
            lib.delete_clip(kind, category, clip, self.users)
            self.log("sound_clip_deleted", kind=kind, category=category, clip=clip)
            return 200, {"deleted": clip, "kind": kind, "category": category}
        if (m := CLIP_WAV.match(path)) and method == "GET":
            return 200, FileReply(lib.clip_path(*m.groups()), "audio/wav")
        return 404, error("not_found", BAD_INPUT, "unknown path")

    def _upload(self, kind: str, category: str, name: str, body: object) -> Answer:
        if not isinstance(body, RawBody):
            return 415, error(
                "bad_request", BAD_INPUT, "send the file as the body, Content-Type application/octet-stream"
            )
        self.library.category(kind, category)  # 404 before any work
        wav = body.path.with_name(body.path.name + ".wav")
        try:
            duration = convert(body.path, wav, kind)
            clip = self.library.add_clip(kind, category, name, wav)
        finally:
            wav.unlink(missing_ok=True)
            body.path.unlink(missing_ok=True)  # the original is never kept
        self.log("sound_clip_added", kind=kind, category=category, clip=clip["id"], bytes=body.size, sec=duration)
        return 201, clip
