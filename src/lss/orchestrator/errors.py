"""Stage errors and their classes (README §11)."""

from __future__ import annotations

# The stage never started because its service is serving another request: wait, don't count an attempt.
BUSY = "busy"
RETRYABLE_GPU = "retryable_gpu"
RETRYABLE_NETWORK = "retryable_network"
BAD_INPUT = "non_retryable_input"
INTERNAL = "non_retryable_internal"

RETRYABLE = frozenset({RETRYABLE_GPU, RETRYABLE_NETWORK})
# Names the services use for the same thing.
ALIASES = {"retryable_device": RETRYABLE_GPU}
KNOWN = frozenset({BUSY, RETRYABLE_GPU, RETRYABLE_NETWORK, BAD_INPUT, INTERNAL})


def normalize_class(cls: object) -> str:
    cls = ALIASES.get(str(cls), str(cls))
    return cls if cls in KNOWN else INTERNAL


class StageError(RuntimeError):
    def __init__(self, code: str, error_class: str, message: str):
        super().__init__(message)
        self.code = code
        self.error_class = normalize_class(error_class)
        self.stage: str | None = None  # set by the runner

    def to_dict(self) -> dict:
        return {"stage": self.stage, "code": self.code, "class": self.error_class, "message": str(self)[:1000]}


class OutOfClass(Exception):
    """No class fits the video: the job stops and is held. Not a failure."""


class Cancelled(Exception):
    """The job was cancelled while a stage was pending or running."""
