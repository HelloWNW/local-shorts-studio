"""LLM stages of the pipeline (README §7.5, §7.8): highlight selection, scene description, narration script.

Each stage reads a job folder, talks to the inference slots through `lss.slots`, and writes one JSON file:

    classify_video   -> classify/classify.json
    select_highlight -> highlight/segments.json    describe_scene -> scene/scene.json
    write_script     -> narration/script.json      shorten        -> shorter text for the TTS fit loop
    recheck_script   -> the same checks again on the lines that are really spoken, after the fit
    propose_class    -> a new class for a held video (not a stage: runs after the job ends out_of_class)
"""

from lss.brain.classify import classify_video
from lss.brain.highlight import HighlightRequest, select_highlight
from lss.brain.lang import narration_captions
from lss.brain.layers import one_layer
from lss.brain.llm import BrainError, open_slots
from lss.brain.propose import propose_class
from lss.brain.scene import describe_scene, locate_burned_in, locate_subjects
from lss.brain.script import recheck_script, shorten, write_script

__all__ = [
    "BrainError",
    "HighlightRequest",
    "classify_video",
    "describe_scene",
    "locate_burned_in",
    "locate_subjects",
    "narration_captions",
    "one_layer",
    "open_slots",
    "propose_class",
    "recheck_script",
    "select_highlight",
    "shorten",
    "write_script",
]
