"""A stand-in orchestrator for the gateway: same paths and payload shapes, nothing runs.

python tests/mcp_fake_orchestrator.py    # serves 0.0.0.0:8095, for the Docker smoke test
"""

from __future__ import annotations

import re

from lss.orchestrator.http import error, make_server

JOB_ID = "0123456789abcdef"


class FakeOrchestrator:
    def __init__(self):
        self.calls: list[tuple[str, str, object]] = []
        self.done = True
        self.error: dict | None = None  # the error of the job in GET /jobs/<id>

    def route(self, method: str, path: str, body: object) -> tuple[int, dict]:
        self.calls.append((method, path, body))
        if (method, path) == ("GET", "/health"):
            return 200, {"status": "ok"}
        if (method, path) == ("GET", "/options"):
            return 200, {"target_langs": ["ja", "en"], "limits": {"clip_count": 1}}
        if (method, path) == ("GET", "/sounds"):
            clip = {"id": "pop", "name": "pop", "duration_sec": 0.2, "sha256": "0" * 64, "builtin": True, "added_at": 0}
            pop = {
                "id": "pop",
                "kind": "sfx",
                "name": "Pop",
                "description": "appears",
                "builtin": True,
                "clips": [clip],
            }
            return 200, {"sfx": [pop], "bgm": []}
        if (method, path) == ("GET", "/render/options"):
            return 200, {"fonts": ["Noto Sans CJK JP"], "effects": {"cut": ["none", "flash"]}, "limits": {}}
        if (method, path) == ("POST", "/jobs"):
            return 202, {"job_id": JOB_ID, "status": "queued"}
        m = re.match(r"^/jobs/([^/]+)(?:/(result|cancel))?$", path)
        if not m or m.group(1) != JOB_ID:
            return 404, error("job_not_found", "bad_input", "no such job")
        if m.group(2) == "cancel":
            return 200, {"job_id": JOB_ID, "status": "cancelled"}
        if m.group(2) == "result":
            if not self.done:
                return 409, error("not_ready", "bad_input", "job is running")
            clip = {"title": "fake", "file": "out/final.mp4", "subtitles": "", "subtitles_lang": "ja"}
            return 200, {"job_id": JOB_ID, "clips": [clip], "notes": "Paths are relative.", "warnings": []}
        if self.error:
            return 200, {"job_id": JOB_ID, "status": "failed", "stage": "qa", "error": self.error}
        return 200, {"job_id": JOB_ID, "status": "running", "stage": "asr", "progress": 0.1}


if __name__ == "__main__":
    make_server("fake-orchestrator", FakeOrchestrator().route, "0.0.0.0", 8095).serve_forever()
