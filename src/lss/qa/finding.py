"""One thing the quality check found."""

from __future__ import annotations

FAIL, WARN = "fail", "warn"
LLM, CODE = "llm", "code"  # who can fix it: a text stage that runs again, or only a change of the pipeline


def finding(
    check: str,
    detail: str,
    *,
    severity: str = FAIL,
    cause: str = CODE,
    stage: str = "render",
    time: float | None = None,
) -> dict:
    """`check`: the reason, retries are counted by it. `stage`: the stage that made what is wrong."""
    return {
        "check": check,
        "severity": severity,
        "cause": cause,
        "stage": stage,
        "detail": " ".join(str(detail).split())[:300],
        "time": None if time is None else round(float(time), 2),
    }
