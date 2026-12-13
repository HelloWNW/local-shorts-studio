"""Final render (README §7.10): clip + subtitles + commentary + sound effects -> out/final.mp4, CPU ffmpeg only."""

from lss.render.ffmpeg import stretch
from lss.render.stage import RenderError, run_render

__all__ = ["RenderError", "run_render", "stretch"]
