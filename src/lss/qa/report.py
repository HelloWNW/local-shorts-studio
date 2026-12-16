"""Read <job>/out/qa.json for the job status, the monitor and the review list."""

from __future__ import annotations

import json
from pathlib import Path

PATH = "out/qa.json"
MAX_REASONS = 6


def summary(job_dir: str | Path) -> dict | None:
    """{result, attempts, retrying, reasons}; None before the first check. `reasons`: the failed checks, or with a
    result of `warnings` the warnings."""
    try:
        data = json.loads((Path(job_dir) / PATH).read_text(encoding="utf-8"))
        level = "fail" if data["result"] == "failed" else "warn"
        found = [f for f in data["findings"] if f["severity"] == level]
        reasons = [
            f"{f['check']}: {f['detail']}" + (" (pipeline bug)" if level == "fail" and f["cause"] == "code" else "")
            for f in found
        ]
        return {
            "result": data["result"],
            "attempts": data["attempts"],
            "retrying": data.get("retrying"),
            "reasons": [x[:200] for x in dict.fromkeys(reasons)][:MAX_REASONS],
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None
