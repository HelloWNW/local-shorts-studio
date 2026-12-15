"""The OCR models: RapidOCR (Apache-2.0) on ONNX Runtime with PP-OCR models (Apache-2.0), CPU only. docs/ocr.md.

Detection: PP-OCRv6 det tiny (multilingual), run on the frame scaled to at most DET_SIDE px. Recognition: PP-OCRv6 rec
small (Chinese, Japanese, English, Latin scripts); a line it cannot read is tried again with PP-OCRv5 Korean rec.
The model files are in the image (LSS_OCR_MODELS_DIR); nothing is downloaded at run time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DET_MODEL = "PP-OCRv6_det_tiny.onnx"
REC_MODEL = "PP-OCRv6_rec_small.onnx"  # inside the rapidocr wheel; looked for in LSS_OCR_MODELS_DIR first
KOREAN_MODEL = "korean_PP-OCRv5_rec_mobile.onnx"
DET_SIDE = 480  # px, the longer side of what the detector sees: subtitles are large; 640 found the same lines, slower
MIN_SCORE = 0.6  # a recognised line with a lower confidence is not text (or not readable)
THREADS = 2  # CPU budget of the orchestrator container


class OcrError(RuntimeError):
    retryable = False


@dataclass(frozen=True)
class Reading:
    text: str
    score: float


def models_dir() -> Path:
    found = os.environ.get("LSS_OCR_MODELS_DIR")
    if found:
        return Path(found)
    import rapidocr

    return Path(rapidocr.__file__).with_name("models")


def _model(name: str) -> str:
    for folder in (models_dir(), _wheel_models()):
        if folder and (folder / name).is_file():
            return str(folder / name)
    raise OcrError(f"OCR model {name} not found in {models_dir()} (see docs/ocr.md)")


def _wheel_models() -> Path | None:
    try:
        import rapidocr
    except ImportError:
        return None
    return Path(rapidocr.__file__).with_name("models")


class Reader:
    """Text boxes in a frame (`detect`) and the text of one line (`read`). Frames are RGB uint8 arrays."""

    def __init__(self, threads: int = THREADS):
        try:
            from rapidocr import RapidOCR
            from rapidocr.utils.typings import LangRec, ModelType, OCRVersion
        except ImportError as e:
            raise OcrError(f"OCR is not installed (pip install '.[ocr]'): {e}") from e
        common: dict[str, Any] = {
            "Global.log_level": "error",
            "Global.use_cls": False,
            "Global.text_score": 0.0,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.model_path": _model(DET_MODEL),
            "Det.limit_type": "max",
            "Det.limit_side_len": DET_SIDE,
        }
        self._main = RapidOCR(params={**common, "Rec.model_path": _model(REC_MODEL)})
        self._korean_params = {
            **common,
            "Rec.model_path": _model(KOREAN_MODEL),
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.lang_type": LangRec.KOREAN,
            "Rec.model_type": ModelType.MOBILE,
        }
        self._RapidOCR = RapidOCR
        self._korean: Any = None

    def detect(self, frame: Any) -> list[tuple[int, int, int, int]]:
        """Pixel boxes (left, top, right, bottom) of the text lines."""
        out = self._main(frame, use_det=True, use_cls=False, use_rec=False)
        boxes = getattr(out, "boxes", None)
        if boxes is None:
            return []
        found = []
        for quad in boxes:
            xs, ys = [p[0] for p in quad], [p[1] for p in quad]
            found.append((int(min(xs)), int(min(ys)), int(round(max(xs))), int(round(max(ys)))))
        return found

    def _read(self, engine: Any, crop: Any) -> Reading:
        out = engine(crop, use_det=False, use_cls=False, use_rec=True)
        texts, scores = getattr(out, "txts", None) or (), getattr(out, "scores", None) or ()
        if not texts:
            return Reading("", 0.0)
        return Reading(str(texts[0]).strip(), float(scores[0]))

    def read(self, crop: Any) -> Reading:
        """The text of one line; Korean is tried when the main model is not sure."""
        got = self._read(self._main, crop)
        if got.score >= MIN_SCORE and got.text:
            return got
        if self._korean is None:
            self._korean = self._RapidOCR(params=self._korean_params)
        korean = self._read(self._korean, crop)
        return korean if korean.score > got.score else got
