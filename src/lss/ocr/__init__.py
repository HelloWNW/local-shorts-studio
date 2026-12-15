"""Text in the picture (burned-in subtitles, titles, signs): place and time from OCR. docs/ocr.md."""

from lss.ocr.engine import OcrError, Reader
from lss.ocr.stage import run_ocr

__all__ = ["OcrError", "Reader", "run_ocr"]
