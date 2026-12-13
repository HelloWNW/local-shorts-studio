"""Which compose files to stack for a given GPU count (written into .env by `lss init`)."""

from __future__ import annotations

from lss.config import MAX_SLOTS

BASE = "compose/compose.yaml"
OVERLAYS = ("compose/gpu2.yaml", "compose/gpu3.yaml")
# Docker Compose splits COMPOSE_FILE on the OS path separator unless this is set; pin it so the same
# .env works from Linux, WSL and Windows shells.
PATH_SEPARATOR = ":"


def compose_file_for(gpu_count: int) -> str:
    """`COMPOSE_FILE` value: the base file plus one overlay per extra GPU (capped at MAX_SLOTS)."""
    n = max(1, min(gpu_count, MAX_SLOTS))
    return PATH_SEPARATOR.join([BASE, *OVERLAYS[: n - 1]])


STRATA_TEXT_OVERLAY = "compose/strata-text.yaml"  # last in COMPOSE_FILE; goes with slots.text_backend: strata

HOST_PORT_BASE = 18080  # compose/host-ports*.yaml publish llm-a on 18080, llm-b on 18081, ...


def default_host_url(slot: str) -> str:
    """URL of a slot published on the host by the compose/host-ports*.yaml debug overlays."""
    return f"http://127.0.0.1:{HOST_PORT_BASE + ord(slot.removeprefix('llm-')[:1]) - ord('a')}"
