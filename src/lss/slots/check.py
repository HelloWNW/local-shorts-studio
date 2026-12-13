"""`lss slots check`: JSON-schema and image smoke test against running slots.

For each LLM task it makes the task's model resident (the swap path, on one GPU), asks for
schema-constrained JSON (text_llm) or describes a generated test image (vlm), and reports pass/fail
with the server's timings. Wall time includes model load, so it doubles as a swap-time measurement.
"""

from __future__ import annotations

import json
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

from lss.slots.client import SlotError, user_message
from lss.slots.manager import SlotManager
from lss.slots.schema import validate

DEMO_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "score": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "score", "tags"],
    "additionalProperties": False,
}
JSON_PROMPT = (
    "A short video shows a cat knocking a glass off a table. Return a JSON object with a catchy title, "
    "a virality score from 1 to 10 and up to three tags."
)
IMAGE_PROMPT = "What colour is the square in the middle of this image? Answer with one word."
CUSTOM_IMAGE_PROMPT = "Describe this image in one sentence."
EXPECTED_COLOUR = "red"


def make_test_png(size: int = 64) -> bytes:
    """A blue square image with a red square in the middle, as PNG (stdlib only)."""
    lo, hi = size // 4, size - size // 4
    rows = []
    for y in range(size):
        row = bytearray(b"\x00")  # filter type: none
        for x in range(size):
            row += b"\xdc\x14\x14" if lo <= x < hi and lo <= y < hi else b"\x14\x3c\xc8"
        rows.append(bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )


@dataclass
class CheckResult:
    task: str
    slot: str | None
    model: str
    ok: bool
    detail: str
    seconds: float = 0.0
    timings: dict[str, Any] = field(default_factory=dict)


def _check_json(manager: SlotManager) -> CheckResult:
    task, model = "text_llm", manager.model_for("text_llm")
    start = time.monotonic()
    try:
        lease = manager.acquire(task)
    except SlotError as e:
        return CheckResult(task, None, model, False, str(e))
    try:
        r = lease.chat([user_message(JSON_PROMPT)], json_schema=DEMO_SCHEMA, max_tokens=256)
    except SlotError as e:
        return CheckResult(task, lease.slot, lease.model, False, str(e), time.monotonic() - start)
    elapsed = time.monotonic() - start
    try:
        errors = validate(r.json(), DEMO_SCHEMA)
    except json.JSONDecodeError:
        errors = [f"not JSON: {r.content[:120]!r}"]
    detail = "; ".join(errors) if errors else r.content[:120]
    return CheckResult(task, lease.slot, lease.model, not errors, detail, elapsed, r.timings)


def _check_image(manager: SlotManager, image: bytes | None) -> CheckResult:
    task, model = "vlm", manager.model_for("vlm")
    start = time.monotonic()
    try:
        lease = manager.acquire(task)
    except SlotError as e:
        return CheckResult(task, None, model, False, str(e))
    prompt = IMAGE_PROMPT if image is None else CUSTOM_IMAGE_PROMPT
    try:
        r = lease.chat([user_message(prompt, images=[image or make_test_png()])], max_tokens=128)
    except SlotError as e:
        return CheckResult(task, lease.slot, lease.model, False, str(e), time.monotonic() - start)
    elapsed = time.monotonic() - start
    answer = r.content.strip()
    if image is None:
        ok = EXPECTED_COLOUR in answer.lower()
        detail = answer[:120] if ok else f"expected {EXPECTED_COLOUR!r} in the answer, got {answer[:120]!r}"
    else:
        ok = bool(answer)
        detail = answer[:120] or "empty description"
    return CheckResult(task, lease.slot, lease.model, ok, detail, elapsed, r.timings)


def run_check(manager: SlotManager, *, image: bytes | None = None) -> list[CheckResult]:
    """JSON check on text_llm, then image check on vlm (in this order, so one GPU swaps once)."""
    return [_check_json(manager), _check_image(manager, image)]
