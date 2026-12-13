"""Keep cookie values out of logs.

The code never formats a cookie value into a message in the first place (see `cookies.Cookie`); this filter
is the second line of defence for text from libraries, subprocesses and exceptions.
"""

from __future__ import annotations

import logging
import re

from lss.sessions.platforms import SENSITIVE_COOKIE_NAMES

MASK = "[redacted]"
_HEADER_RE = re.compile(r"(?im)\b((?:set-)?cookie\s*:\s*)[^\r\n]*")
_NAMES = "|".join(re.escape(n) for n in sorted(SENSITIVE_COOKIE_NAMES, key=len, reverse=True))
_ASSIGN_RE = re.compile(r"(?i)\b(" + _NAMES + r")=([^;\s,&\"']+)")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]+")
_MIN_SECRET_LEN = 6


def redact_text(text: str) -> str:
    text = _HEADER_RE.sub(lambda m: m.group(1) + MASK, text)
    text = _ASSIGN_RE.sub(lambda m: m.group(1) + "=" + MASK, text)
    return _JWT_RE.sub(MASK, text)


class Redactor:
    """Pattern redaction plus exact values registered at runtime (e.g. the cookies just saved)."""

    def __init__(self) -> None:
        self._values: set[str] = set()

    def add(self, value: str) -> None:
        if isinstance(value, str) and len(value) >= _MIN_SECRET_LEN:
            self._values.add(value)

    def redact(self, text: str) -> str:
        for v in sorted(self._values, key=len, reverse=True):
            if v in text:
                text = text.replace(v, MASK)
        return redact_text(text)


class RedactingFilter(logging.Filter):
    """Attach to handlers. Formats the record (message, args, exception) and redacts the result."""

    def __init__(self, redactor: Redactor | None = None):
        super().__init__()
        self.redactor = redactor or Redactor()

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if record.exc_info:
            msg = msg + "\n" + logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
            record.exc_text = None
        if record.stack_info:
            msg = msg + "\n" + record.stack_info
            record.stack_info = None
        record.msg = self.redactor.redact(msg)
        record.args = None
        return True


def install(redactor: Redactor | None = None, level: int = logging.INFO) -> Redactor:
    """Configure root logging to stderr with redaction. Returns the redactor for runtime registration."""
    redactor = redactor or Redactor()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter(redactor))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    return redactor
