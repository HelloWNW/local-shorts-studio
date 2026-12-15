"""Image build step: the PP-OCR models of the ocr stage that are not in the rapidocr wheel, checked by sha256.

Usage: python fetch_ocr_models.py <out dir>. Models: Apache-2.0 (PaddleOCR), ONNX exports by RapidAI (docs/ocr.md).
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx"
MODELS = {
    "PP-OCRv6_det_tiny.onnx": (
        "PP-OCRv6/det/PP-OCRv6_det_tiny.onnx",
        "f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5",
    ),
    "korean_PP-OCRv5_rec_mobile.onnx": (
        "PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx",
        "cd6e2ea50f6943ca7271eb8c56a877a5a90720b7047fe9c41a2e541a25773c9b",
    ),
}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (path, sha) in MODELS.items():
        with urllib.request.urlopen(f"{BASE}/{path}", timeout=300) as r:  # noqa: S310  fixed https URL
            data = r.read()
        got = hashlib.sha256(data).hexdigest()
        if got != sha:
            raise SystemExit(f"{name}: sha256 {got}, expected {sha}")
        (out / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes, sha256 ok")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
