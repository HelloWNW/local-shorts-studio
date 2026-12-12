"""Reframe stage: cut a clip and make it 9:16, with OpenShorts' TRACK code (third_party/openshorts) for landscape video.

devices.py (placement.reframe -> candidates), runner.py (one worker process per device, with fallback),
worker.py + engine.py (cut, trim / pad / track), service.py (HTTP API).
The face-tracking parts need the `reframe` extra.
"""
