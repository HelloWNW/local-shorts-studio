"""Fetch error codes and mapping of yt-dlp failures onto them."""

from __future__ import annotations

# code -> README §11 error class. disk_full is reported as `busy` at submit time (§6.4, §9).
ERROR_CLASSES = {
    "needs_login": "non_retryable_input",
    "geo_blocked": "non_retryable_input",
    "unavailable": "non_retryable_input",
    "unsupported": "non_retryable_input",
    "too_long": "non_retryable_input",
    "too_large": "non_retryable_input",
    "bad_cookies": "non_retryable_input",
    "network": "retryable_network",
    "disk_full": "busy",
    "missing_dependency": "non_retryable_internal",
    "internal": "non_retryable_internal",
}


class FetchError(Exception):
    """A fetch failure with a stable `code` (see ERROR_CLASSES) and a human-readable message."""

    def __init__(self, code: str, message: str):
        if code not in ERROR_CLASSES:
            raise ValueError(f"unknown fetch error code {code!r}")
        super().__init__(message)
        self.code = code
        self.message = message

    @property
    def error_class(self) -> str:
        return ERROR_CLASSES[self.code]

    @property
    def retryable(self) -> bool:
        return self.error_class.startswith("retryable") or self.error_class == "busy"

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


# Checked in order; the first match wins. Matched against the lowercased message chain.
_PATTERNS: list[tuple[str, tuple[str, ...]]] = [
    (
        "geo_blocked",
        (
            "geo restrict",
            "geo-restrict",
            "in your country",
            "from your location",
            "in your region",
            "blocked from accessing",
        ),
    ),
    (
        "needs_login",
        (
            "sign in",
            "log in",
            "login required",
            "logged-in",
            "logged in",
            "--cookies",
            "use cookies",
            "private video",
            "registered users",
            "age-restricted",
            "confirm your age",
            "members-only",
            "join this channel",
            "authentication",
            "nsfw tweet",
        ),
    ),
    ("unsupported", ("unsupported url", "is not a valid url", "no suitable extractor")),
    (
        "unavailable",
        (
            "video unavailable",
            "is unavailable",
            "not available",
            "has been removed",
            "been deleted",
            "does not exist",
            "no longer available",
            "no video could be found",
            "no video formats found",
            "requested format is not available",
            "http error 404",
            "http error 410",
            "not found",
        ),
    ),
    (
        "network",
        (
            "timed out",
            "timeout",
            "connection",
            "temporary failure",
            "name resolution",
            "network",
            "http error 429",
            "http error 5",
            "unable to download webpage",
            "unable to download video data",
            "incomplete read",
        ),
    ),
]

_TYPE_CODES = {"GeoRestrictedError": "geo_blocked", "UnsupportedError": "unsupported"}


def _chain(exc: BaseException) -> list[BaseException]:
    """The exception plus anything it wraps (yt-dlp DownloadError.exc_info, __cause__, __context__)."""
    seen: list[BaseException] = []
    todo: list[BaseException | None] = [exc]
    while todo:
        e = todo.pop(0)
        if e is None or any(e is s for s in seen):
            continue
        seen.append(e)
        info = getattr(e, "exc_info", None)
        if isinstance(info, tuple) and len(info) >= 2 and isinstance(info[1], BaseException):
            todo.append(info[1])
        todo.extend([e.__cause__, e.__context__])
    return seen


def classify_error(exc: BaseException) -> FetchError:
    """Map any exception raised by yt-dlp to a FetchError."""
    chain = _chain(exc)
    for e in chain:
        if isinstance(e, FetchError):
            return e
        for cls in type(e).__mro__:
            if cls.__name__ in _TYPE_CODES:
                return FetchError(_TYPE_CODES[cls.__name__], _clean(exc))
    text = " | ".join(str(e) for e in chain).lower()
    for code, needles in _PATTERNS:
        if any(n in text for n in needles):
            return FetchError(code, _clean(exc))
    return FetchError("internal", _clean(exc))


def _clean(exc: BaseException) -> str:
    msg = str(exc).strip()
    if msg.startswith("ERROR: "):
        msg = msg[len("ERROR: ") :]
    return msg or type(exc).__name__
