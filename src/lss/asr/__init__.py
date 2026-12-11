"""ASR stage: faster-whisper transcription with device fallback, VAD-based language detection and SRT output.

Pure logic (device selection, SRT, speech ratio, language windows) imports without faster-whisper;
the transcription itself needs the `asr` extra (`pip install 'lss[asr]'`).
"""
