"""Target-language subtitles (README §7.7): translate ASR text, apply line rules, write cues.json, SRT and ASS."""

from lss.subs.stage import SubsError, make_subs, run_subs

__all__ = ["SubsError", "make_subs", "run_subs"]
