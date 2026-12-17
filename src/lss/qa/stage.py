"""qa stage: check <job>/out/final.mp4 and its texts, write out/qa.json and decide what runs again.

A failed check that a language model caused sends the job back to the stage that wrote the text (subs for
translations, script for our own words) with the findings as feedback, at most MAX_RETRIES times per check. A failed
check that only the pipeline can have caused ends the job at once: a new text would not change it.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from lss.commentary import commentary_off
from lss.qa import feedback
from lss.qa.content import check_overlay, check_schedule, check_shown, check_story, check_translation, check_voices
from lss.qa.finding import CODE, FAIL, LLM, finding
from lss.qa.media import check_media
from lss.qa.report import PATH

MAX_RETRIES = 5
STATE = "qa/state.json"
ORDER = ("subs", "script")  # the earlier one first: everything after it runs again too


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def check_job(job_dir: Path, *, media: Callable[[Path, dict], list[dict]] = check_media) -> list[dict]:
    render = _read(job_dir / "out" / "render.json")
    script = _read(job_dir / "narration" / "script.json")
    cues = _read(job_dir / "subs" / "cues.json")
    request = _read(job_dir / "job.json").get("request") or {}
    off = commentary_off(request, script) or render.get("voiceover") == "none"
    if off:
        script = {
            **script,
            "checks": {**(script.get("checks") or {}), "joke": "not_needed"},
            "lines": [],
            "captions": [],
            "hook_title": [],
        }
    unexpected = bool(
        render.get("voice")
        or render.get("narration_inputs")
        or render.get("end_hold_sec")
        or render.get("hook_title")
        or render.get("voiceover_at")
        or any(c.get("kind") in ("narration", "reaction", "inner_voice", "emphasis") for c in render.get("shown") or [])
    )
    return [
        *(
            [finding("commentary_off", "commentary or header appeared while commentary was off")]
            if off and unexpected
            else []
        ),
        *media(job_dir / "out" / "final.mp4", render),
        *check_story(script),
        *check_voices(script),
        *check_translation(cues),
        *check_shown(render, cues),
        *check_schedule(render, cues),
        *check_overlay(render),
    ]


def run_qa(job_dir: str | Path, *, media: Callable[[Path, dict], list[dict]] = check_media) -> dict:
    """{result: passed|warnings|failed, attempts, findings, retries, retrying: stage|None, message}.

    `retrying` set: run that stage and everything after it again. `failed` without it: the job has failed, `message`
    says why."""
    job_dir = Path(job_dir)
    findings = check_job(job_dir, media=media)
    state = _read(job_dir / STATE)
    attempts, retries = int(state.get("attempts") or 0) + 1, dict(state.get("retries") or {})
    fails = [f for f in findings if f["severity"] == FAIL]
    bugs = [f for f in fails if f["cause"] == CODE]
    reasons = sorted({f["check"] for f in fails if f["cause"] == LLM})
    spent = [r for r in reasons if retries.get(r, 0) >= MAX_RETRIES]
    retrying, message = None, ""
    if fails and not bugs and not spent:
        for r in reasons:
            retries[r] = retries.get(r, 0) + 1
        feedback.save(job_dir, fails)
        retrying = next(s for s in ORDER if any(f["stage"] == s for f in fails))
    elif fails:
        named = bugs or [f for f in fails if f["check"] in spent]
        first = {f["check"]: f["detail"] for f in reversed(named)}
        parts = [f"{check}: {detail}" for check, detail in sorted(first.items())]
        kind = "pipeline bug" if bugs else f"still failing after {MAX_RETRIES} retries"
        message = f"quality check failed ({kind}): {'; '.join(parts)}"
    result = "failed" if fails else "warnings" if findings else "passed"
    report = {
        "result": result,
        "attempts": attempts,
        "retries": retries,
        "retrying": retrying,
        "message": message,
        "findings": findings,
    }
    if retrying:
        _write(job_dir / STATE, {"attempts": attempts, "retries": retries})
    else:  # the count and the notes belong to this run: a later run of the job folder starts anew
        (job_dir / STATE).unlink(missing_ok=True)
        (job_dir / feedback.PATH).unlink(missing_ok=True)
    _write(job_dir / PATH, report)
    return report
