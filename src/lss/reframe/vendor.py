"""Locate the vendored OpenShorts modules and set the environment they read at import time."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

# Upstream features that are out of scope (Gemini) or not wanted here, switched off whatever the caller's environment
# says. Loudness is set once, in the render stage, so the cut must not normalise it.
FORCED_ENV = {
    "SCREENCAST_LAYOUT": "0",
    "SPLIT_LAYOUT": "0",
    "PUNCH_IN": "0",
    "GPU_RENDER": "0",  # needs upstream's osrender binary, which we do not build
    "AUDIO_NORMALIZE": "0",
    "TRANSNETV2_FP16": "0",  # fp16 is very slow on Pascal; the network is tiny either way
}


def vendor_dir() -> Path:
    """$LSS_OPENSHORTS_DIR (set in the image), else third_party/openshorts of this checkout."""
    default = Path(__file__).resolve().parents[3] / "third_party" / "openshorts"
    return Path(os.environ.get("LSS_OPENSHORTS_DIR") or default)


def vendor_env(base: Mapping[str, str], *, yolo: bool) -> dict[str, str]:
    return {**base, **FORCED_ENV, "LSS_REFRAME_YOLO": "1" if yolo else "0"}


def add_to_path() -> None:
    """Upstream modules import each other by bare name (`import main`), so their folder goes on sys.path.
    Only the worker process does this."""
    d = vendor_dir()
    if not (d / "reframe_v2.py").is_file():
        raise RuntimeError(f"OpenShorts modules not found in {d} (set LSS_OPENSHORTS_DIR)")
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
