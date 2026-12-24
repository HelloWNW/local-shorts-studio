"""Effective commentary mode shared by resumed pipeline stages."""

from collections.abc import Mapping


def commentary_off(request: object, script: Mapping | None = None) -> bool:
    if hasattr(request, "model_dump"):
        request = request.model_dump()
    request = request if isinstance(request, Mapping) else {}
    narration = request.get("narration") or {}
    return (
        narration.get("enabled") is False
        or narration.get("voiceover") == "none"
        or (script or {}).get("voiceover") == "none"
    )
