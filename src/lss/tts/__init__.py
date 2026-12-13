"""Narration voice-over: Irodori-TTS v5 service (service.py, engine.py) and its client (client.py)."""

from lss.tts.client import TtsClient, TtsError, narrate

__all__ = ["TtsClient", "TtsError", "narrate"]
