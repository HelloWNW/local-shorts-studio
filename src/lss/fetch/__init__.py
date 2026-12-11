"""Fetch stage: metadata probe, preflight limits, capped download (README §7.1-7.3, §9).

Needs the optional extra: pip install 'lss[fetch]'.
"""

from lss.fetch.errors import ERROR_CLASSES, FetchError, classify_error
from lss.fetch.fetcher import (
    FetchLimits,
    FetchResult,
    Metadata,
    download,
    format_selector,
    orientation_of,
    platform_of,
    preflight,
    probe,
)

__all__ = [
    "ERROR_CLASSES",
    "FetchError",
    "FetchLimits",
    "FetchResult",
    "Metadata",
    "classify_error",
    "download",
    "format_selector",
    "orientation_of",
    "platform_of",
    "preflight",
    "probe",
]
