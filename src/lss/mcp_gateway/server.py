"""The MCP tools (README §6.2). Each one is a thin call to the orchestrator's HTTP API on lss-internal."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Mapping
from typing import Annotated, Any, Literal
from urllib.parse import urlencode

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from lss.classes.model import Voiceover
from lss.mcp_gateway.media import MediaLinks
from lss.orchestrator.errors import StageError
from lss.orchestrator.http import call_json
from lss.orchestrator.request import Captions, ClipDuration, Narration, Sfx, TargetLang

# Same shape the orchestrator accepts; checked here too because the id goes into a URL path.
JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
CLASS_ID = re.compile(r"^[a-z][a-z0-9-]{1,31}$")
NO_UPLOAD = "YouTube upload is a mock: an approved video goes to the owner's library and nothing is published."
NO_LINKS = "Video links are off (MCP_MEDIA_KEY is not set)."
EDIT_HELP = (
    "optional edit setup; what is missing comes from the class 'cats'. Parts: voiceover (full or once), "
    "voice {ja, en}; subtitles {font, "
    "primary, outline, accent, size_scale, burned_in_mode (plain or blur behind translated burned-in text)}; "
    "sound {sfx: {category: 'all' or [clip ids]}, sfx_max, sfx_volume, "
    "duck_db}; music {bgm: {category: 'all' or [clip ids]}, volume, duck_db, fade_sec}; frame {layout: bands "
    "(title above the video) or full_bleed (no title), background, corner_radius_pct}; effects {cut, punch_in "
    "{on, scale, at}, text, keywords, title, shake}; prompts {writer, focus (what the channel is about), persona, "
    "highlight, script, metadata}. Sound categories, fonts, effect choices and limits: list_options "
    "(sounds, edit_options). See get_class for an example."
)
APPROVE_TIMEOUT = 90.0  # older orchestrators copied the video before answering
INSTRUCTIONS = (
    "Turns a video URL into a subtitled vertical short on the owner's own machine. Jobs take minutes: "
    "call submit_job, then poll get_status until it is succeeded, failed or out_of_class, then get_result. "
    "Each video belongs to a class (an edit preset); out_of_class means that no class fits yet (list_held). For such "
    "a video a class is proposed automatically (status proposed, not used until the owner sets it to draft or active). "
    "A finished video waits for the owner's review: show it, and call approve_video or reject_video only with the "
    "owner's own decision. "
    "Only submit videos the user has the right to use."
)

# (method, path, body) -> payload; raises StageError
Call = Callable[[str, str, dict | None], dict]


def orchestrator_client(base_url: str, timeout: float = 30.0) -> Call:
    base = base_url.rstrip("/")

    def call(method: str, path: str, body: dict | None) -> dict:
        return call_json(method, base + path, body, timeout=APPROVE_TIMEOUT if path.endswith("/review") else timeout)

    return call


def _checked(job_id: str) -> str:
    if not JOB_ID.match(job_id):
        raise ToolError("job_id is not valid")
    return job_id


def _class(class_id: str) -> str:
    if not CLASS_ID.match(class_id):
        raise ToolError("class_id is not valid: 2-32 characters a-z, 0-9 and '-', starting with a letter")
    return class_id


def _category(found: dict) -> dict:
    """A sound category without the clips' checksums and times: what a class selection needs."""
    keep = {k: found[k] for k in ("id", "name", "description", "builtin") if k in found}
    return keep | {"clips": [c["id"] for c in found.get("clips", [])]}


def build_server(call: Call, links: MediaLinks | None = None, pages: Mapping[str, str] | None = None) -> MCPServer:
    mcp = MCPServer("local-shorts-studio", instructions=INSTRUCTIONS, log_level="WARNING")

    def refused(e: StageError) -> ToolError:
        if e.code in ("unreachable", "timeout"):  # the message would name internal services
            print(f"mcp-gateway: orchestrator {e.code}: {e}", file=sys.stderr)
            return ToolError(f"{e.code}: the job service is not answering, try again later")
        return ToolError(f"{e.code}: {e}")

    def ask(method: str, path: str, body: dict | None = None) -> dict:
        try:
            return call(method, path, body)
        except StageError as e:
            raise refused(e) from e

    def media(job_id: str, thumbnail: bool) -> dict:
        if links is None:
            return {"video_url": None, "thumbnail_url": None, "media_expires_at": None}
        return links.urls(job_id, thumbnail=thumbnail)

    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    change = ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=False)

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, open_world_hint=True))
    def submit_job(
        url: Annotated[str, Field(description="video URL: YouTube, Shorts, TikTok, Reels or X")],
        rights_confirmed: Annotated[bool, Field(description="true only if the user confirmed they may use it")],
        target_lang: TargetLang = "ja",
        source_lang: Annotated[str, Field(description="'auto' or an ISO language code")] = "auto",
        mode: Literal["auto", "highlight", "whole"] = "auto",
        clip_count: Annotated[int, Field(description="only 1 for now")] = 1,
        clip_duration_sec: ClipDuration | None = None,
        focus: Annotated[str | None, Field(description="free-text hint, e.g. 'punchline'")] = None,
        captions: Captions | None = None,
        narration: Narration | None = None,
        voiceover: Voiceover | None = None,
        sfx: Sfx | None = None,
        priority: Literal["fast", "batch"] = "fast",
    ) -> dict[str, Any]:
        """Queue a video. Voiceover overrides the class (once for one hook or payoff, full for normal editing).
        Returns job_id and status 'queued', or status 'busy' with retry_after_sec."""
        if rights_confirmed is not True:
            raise ToolError("rights_confirmed must be true: ask the user whether they have the right to use this video")
        body: dict = {
            "url": url,
            "rights_confirmed": True,
            "target_lang": target_lang,
            "source_lang": source_lang,
            "mode": mode,
            "clip_count": clip_count,
            "priority": priority,
        }
        optional = {"clip_duration_sec": clip_duration_sec, "captions": captions, "narration": narration, "sfx": sfx}
        body |= {k: v.model_dump(exclude_unset=True) for k, v in optional.items() if v is not None}
        if voiceover is not None:
            body["voiceover"] = voiceover
        if focus is not None:
            body["focus"] = focus
        return ask("POST", "/jobs", body)

    @mcp.tool(annotations=read_only)
    def get_status(job_id: str) -> dict[str, Any]:
        """Status, stage, progress (0-1), message and eta_sec of a job. Poll every 20-60 seconds. `qa`, once the
        video was checked: result passed, warnings or failed, with the reasons."""
        status = ask("GET", f"/jobs/{_checked(job_id)}")
        if (status.get("error") or {}).get("code") == "qa_failed":
            status |= media(job_id, False)  # the last video, to watch what failed
        return status

    @mcp.tool(annotations=read_only)
    def get_result(job_id: str) -> dict[str, Any]:
        """Result of a succeeded job: class, title, description, hashtags, subtitles, narration, commentary, credits,
        review state, and video_url / thumbnail_url (signed links, good until media_expires_at)."""
        result = ask("GET", f"/jobs/{_checked(job_id)}/result")
        clip = (result.get("clips") or [{}])[0]
        result |= media(job_id, bool(clip.get("thumbnail")))
        result["notes"] = " ".join(x for x in (result.get("notes"), NO_UPLOAD, None if links else NO_LINKS) if x)
        return result

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False))
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Stop a job and delete its files. Ask the user first: this cannot be undone."""
        return ask("POST", f"/jobs/{_checked(job_id)}/cancel", {})

    @mcp.tool(annotations=read_only)
    def list_options() -> dict[str, Any]:
        """What a job request may contain (languages, limits, request schema), and what a class edit may choose:
        `sounds` = the sound categories ({sfx: [...], bgm: [...]}, each with id, name, description and clip ids) for
        edit.sound.sfx and edit.music.bgm; `edit_options` = fonts, voice references, effect choices and limits."""
        sounds = ask("GET", "/sounds")
        return {
            **ask("GET", "/options"),
            "sounds": {kind: [_category(c) for c in found] for kind, found in sounds.items()},
            "edit_options": ask("GET", "/render/options"),
            "upload": NO_UPLOAD,
        }

    # ---------- classes ----------
    @mcp.tool(annotations=read_only)
    def list_classes() -> dict[str, Any]:
        """All classes (edit presets) with what fits them, status, version and updated_at."""
        return ask("GET", "/classes")

    @mcp.tool(annotations=read_only)
    def get_class(class_id: str) -> dict[str, Any]:
        """One class in full: what fits, voice, subtitles, sound, music, frame, effects and prompts. `samples`: jobs
        whose frame shows what such a video looks like; a proposed class has `proposed_from`, the held jobs it was
        written for."""
        return ask("GET", f"/classes/{_class(class_id)}")

    @mcp.tool(annotations=change)
    def add_class(
        class_id: Annotated[str, Field(description="slug, e.g. 'dogs'")],
        name: str,
        description: Annotated[str, Field(description="what videos belong here")],
        include: Annotated[list[str] | None, Field(description="examples that fit")] = None,
        exclude: Annotated[list[str] | None, Field(description="examples that do not fit")] = None,
        edit: Annotated[dict[str, Any] | None, Field(description=EDIT_HELP)] = None,
    ) -> dict[str, Any]:
        """Add a class as a draft. Held videos are checked against it automatically."""
        fit = {"description": description, "include": include or [], "exclude": exclude or []}
        body = {"id": _class(class_id), "name": name, "status": "draft", "fit": fit}
        return ask("POST", "/classes", body | ({"edit": edit} if edit else {}))

    @mcp.tool(annotations=change)
    def update_class(
        class_id: str,
        name: str | None = None,
        status: Annotated[
            Literal["active", "draft", "disabled", "proposed"] | None,
            Field(description="a proposed class is not used until it is set to draft or active"),
        ] = None,
        description: str | None = None,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        edit: Annotated[dict[str, Any] | None, Field(description=EDIT_HELP + " Only the keys to change.")] = None,
    ) -> dict[str, Any]:
        """Change a class (its version goes up). Fields you leave out stay as they are."""
        fit = {"description": description, "include": include, "exclude": exclude}
        fit = {k: v for k, v in fit.items() if v is not None}
        body = {"name": name, "status": status, "fit": fit or None, "edit": edit or None}
        body = {k: v for k, v in body.items() if v is not None}
        if not body:
            raise ToolError("nothing to change")
        return ask("PATCH", f"/classes/{_class(class_id)}", body)

    # ---------- review ----------
    @mcp.tool(annotations=read_only)
    def list_reviews(
        class_id: str | None = None,
        status: Literal["pending", "approving", "approved", "rejected", "all"] = "pending",
        limit: Annotated[int, Field(ge=1, le=50)] = 20,
        cursor: Annotated[str | None, Field(description="next_cursor of the previous page")] = None,
    ) -> dict[str, Any]:
        """Finished videos by review status, newest first, grouped by class, with signed video and thumbnail links."""
        query: dict = {"status": status, "limit": limit}
        if class_id is not None:
            query["class_id"] = _class(class_id)
        if cursor is not None:
            query["cursor"] = cursor
        page = ask("GET", f"/reviews?{urlencode(query)}")
        for group in page.get("classes", []):
            for video in group["videos"]:
                video |= media(video["job_id"], bool(video.pop("has_thumbnail", False)))
        return page

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False))
    def approve_video(job_id: str) -> dict[str, Any]:
        """Approve a finished video. Only on the owner's explicit decision. Answers at once with review "approving";
        the server then copies the video to the library under its class in the background and deletes the job folder
        with the source video. Poll list_reviews or get_result: review becomes "approved", or goes back to "pending"
        with review_error if the copy failed (nothing is deleted then; approve again later). Nothing is uploaded:
        YouTube is a mock for now."""
        path = f"/jobs/{_checked(job_id)}/review"
        try:
            return {**call("POST", path, {"decision": "approve"}), "upload": NO_UPLOAD}
        except StageError as e:
            if e.code == "timeout":
                raise ToolError("still copying to the library: look at get_result or list_reviews in a minute") from e
            raise refused(e) from e

    @mcp.tool(annotations=change)
    def reject_video(
        job_id: str, reason: Annotated[str, Field(min_length=1, max_length=2000, description="the owner's own words")]
    ) -> dict[str, Any]:
        """Reject a finished video with the owner's reason. Its files stay, so that it can be edited again."""
        if not reason.strip():
            raise ToolError("reason is required: ask the owner what is wrong with the video")
        return ask("POST", f"/jobs/{_checked(job_id)}/review", {"decision": "reject", "reason": reason})

    @mcp.tool(annotations=change)
    def ack_delivery(
        job_id: str,
        sha256: Annotated[str, Field(pattern="^[0-9a-fA-F]{64}$", description="of the file you downloaded, in hex")],
    ) -> dict[str, Any]:
        """Confirm that you downloaded video_url and hold your own copy. Compute sha256 from the downloaded bytes, do
        not repeat the value of list_reviews. checksum_mismatch: download again. Deletes nothing on the server."""
        return ask("POST", f"/jobs/{_checked(job_id)}/delivery", {"sha256": sha256})

    @mcp.tool(annotations=read_only)
    def list_held() -> dict[str, Any]:
        """Videos that fit no class, with the reason and the class they would need (expected_class)."""
        return ask("GET", "/held")

    @mcp.tool(annotations=change)
    def rerun_job(
        job_id: str,
        class_id: Annotated[str | None, Field(description="force this class; else it is decided")] = None,
        voiceover: Voiceover | None = None,
        burned_in_mode: Annotated[
            Literal["inherit", "plain", "blur"] | None,
            Field(description="translation over burned-in text: plain, blur, or inherit (the class decides)"),
        ] = None,
    ) -> dict[str, Any]:
        """Edit a held, rejected or failed job again. Voiceover can switch between full and once; burned_in_mode
        picks plain or blur behind the translation of burned-in text. The new video replaces the old one and waits
        for review."""
        body = {} if class_id is None else {"class_id": _class(class_id)}
        if voiceover is not None:
            body["voiceover"] = voiceover
        if burned_in_mode is not None:
            body["captions"] = {"burned_in_mode": None if burned_in_mode == "inherit" else burned_in_mode}
        return ask("POST", f"/jobs/{_checked(job_id)}/rerun", body)

    @mcp.tool(annotations=read_only)
    def get_system_status() -> dict[str, Any]:
        """Queue depth by status, running jobs, GPU load and memory, host load. `stale` = GPU readings over 30 s old.
        `links` are the owner's monitor and session pages, which have their own sign-in."""
        return {**ask("GET", "/system"), "links": dict(pages or {})}

    return mcp
