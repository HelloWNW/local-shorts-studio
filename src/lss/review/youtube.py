"""YouTube upload, as a mock: it records that the video is held. Nothing leaves the machine."""

from __future__ import annotations

from pathlib import Path

HELD = {"status": "mock_held", "privacy": "private", "note": "upload is a mock in the dev phase"}


class MockYouTube:
    def upload(self, job_dir: Path) -> dict:
        from lss.orchestrator.runner import write_json

        write_json(job_dir / "upload" / "youtube.json", HELD)
        return dict(HELD)
