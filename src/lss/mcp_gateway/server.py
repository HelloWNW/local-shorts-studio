"""The MCP tools (README §6.2). Each one is a thin call to the orchestrator's HTTP API on lss-internal."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from lss.brain.script import SFX_TAGS
from lss.orchestrator.errors import StageError
from lss.orchestrator.http import call_json
from lss.orchestrator.request import Captions, ClipDuration, Narration, Sfx, TargetLang

# Same shape the orchestrator accepts; checked here too because the id goes into a URL path.
JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
NO_UPLOAD = "YouTube upload is not built yet: the video stays on the owner's host and is not downloadable over MCP."
INSTRUCTIONS = (
    "Turns a video URL into a subtitled vertical short on the owner's own machine. Jobs take minutes: "
    "call submit_job, then poll get_status until it is succeeded or failed, then get_result. "
    "Only submit videos the user has the right to use."
)

# (method, path, body) -> payload; raises StageError
Call = Callable[[str, str, dict | None], dict]


def orchestrator_client(base_url: str, timeout: float = 30.0) -> Call:
    base = base_url.rstrip("/")
    return lambda method, path, body: call_json(method, base + path, body, timeout=timeout)


def _checked(job_id: str) -> str:
    if not JOB_ID.match(job_id):
        raise ToolError("job_id is not valid")
    return job_id


def build_server(call: Call) -> MCPServer:
    mcp = MCPServer("local-shorts-studio", instructions=INSTRUCTIONS, log_level="WARNING")

    def ask(method: str, path: str, body: dict | None = None) -> dict:
        try:
            return call(method, path, body)
        except StageError as e:
            if e.code in ("unreachable", "timeout"):  # the message would name internal services
                print(f"mcp-gateway: orchestrator {e.code}: {e}", file=sys.stderr)
                raise ToolError(f"{e.code}: the job service is not answering, try again later") from e
            raise ToolError(f"{e.code}: {e}") from e

    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)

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
        sfx: Sfx | None = None,
        priority: Literal["fast", "batch"] = "fast",
    ) -> dict[str, Any]:
        """Queue a video. Returns job_id and status 'queued', or status 'busy' with retry_after_sec."""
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
        if focus is not None:
            body["focus"] = focus
        return ask("POST", "/jobs", body)

    @mcp.tool(annotations=read_only)
    def get_status(job_id: str) -> dict[str, Any]:
        """Status, stage, progress (0-1), message and eta_sec of a job. Poll every 20-60 seconds."""
        return ask("GET", f"/jobs/{_checked(job_id)}")

    @mcp.tool(annotations=read_only)
    def get_result(job_id: str) -> dict[str, Any]:
        """Result of a succeeded job: title, subtitles, narration script, commentary and credits."""
        result = ask("GET", f"/jobs/{_checked(job_id)}/result")
        result["notes"] = " ".join(x for x in (result.get("notes"), NO_UPLOAD) if x)
        return result

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=False))
    def cancel_job(job_id: str) -> dict[str, Any]:
        """Stop a job and delete its files. Ask the user first: this cannot be undone."""
        return ask("POST", f"/jobs/{_checked(job_id)}/cancel", {})

    @mcp.tool(annotations=read_only)
    def list_options() -> dict[str, Any]:
        """What a job request may contain: languages, limits, request schema and sound effect tags."""
        return {**ask("GET", "/options"), "sfx_tags": list(SFX_TAGS), "upload": NO_UPLOAD}

    return mcp
