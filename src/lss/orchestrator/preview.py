"""POST /tts/preview: one line in a voice from the class editor, as WAV (docs/monitor.md, "Class editor").

    POST /tts/preview  {"lang": "ja"|"en", "voice": {ClassVoice fields}, "text"?: <= 200 chars}  -> audio/wav

A preview takes the next turn on the tts model: on the GPU broker its lease asks with priority 100 (the highest), and
the tts service serves it before the job lines that wait (header X-LSS-Priority: preview). The request in progress is
never stopped. One preview at a time: another one while it runs gets 429. Answers are kept by a hash of
(lang, voice, text), so pressing Preview again costs nothing. The log has the language and the hash, never the text.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from lss.classes.model import ClassVoice
from lss.orchestrator.errors import BAD_INPUT, INTERNAL, RETRYABLE_GPU, RETRYABLE_NETWORK, StageError
from lss.orchestrator.http import FileReply, error

PATH = "/tts/preview"
PRIORITY = 100  # the broker's maximum
MAX_TEXT = 200
CACHE_FILES = 200
SAMPLES = {
    "ja": "えっ、ちょっと待って！この子、今ドア開けたよね？天才すぎるでしょ！",
    "en": "Wait, did that cat just open the door by itself? That is way too clever!",
}
LEASE_WAIT_SEC = 600.0

Speak = Callable[[str, ClassVoice], bytes]  # (text, voice) -> WAV, sent with the preview priority
Turn = Callable[[], contextlib.AbstractContextManager[None]]  # the GPU lease around one preview


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lang: Literal["ja", "en"]
    voice: ClassVoice
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_TEXT)] | None = None


def cache_key(req: PreviewRequest, text: str) -> str:
    voice = req.voice.model_dump(mode="json", exclude_none=True)
    blob = json.dumps({"lang": req.lang, "voice": voice, "text": text}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class TtsPreview:
    def __init__(
        self,
        cache_dir: str | Path,
        speak: Speak,
        *,
        turn: Turn | None = None,
        log: Callable[..., None] = lambda event, **kw: None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.dir = Path(cache_dir)
        self.speak, self.turn, self.log, self.clock = speak, turn or contextlib.nullcontext, log, clock
        self._one = threading.Lock()

    def route(self, method: str, path: str, body: object) -> tuple[int, dict | FileReply] | None:
        if path != PATH:
            return None
        if method != "POST":
            return 405, error("method_not_allowed", BAD_INPUT, "use POST")
        try:
            req = PreviewRequest.model_validate(body)
        except ValidationError as e:
            where = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'body'}: {x['msg']}" for x in e.errors()[:5])
            return 400, error("bad_request", BAD_INPUT, where)
        return self.preview(req)

    def preview(self, req: PreviewRequest) -> tuple[int, dict | FileReply]:
        text = req.text or SAMPLES[req.lang]
        key = cache_key(req, text)
        path = self.dir / f"{key}.wav"
        if path.is_file():
            with contextlib.suppress(OSError):
                os.utime(path)  # recently used: kept longest
            self.log("tts_preview", lang=req.lang, key=key[:12], cached=True)
            return 200, FileReply(path, "audio/wav")
        if not self._one.acquire(blocking=False):
            self.log("tts_preview_refused", lang=req.lang, reason="one_running")
            busy = error("preview_busy", RETRYABLE_GPU, "a preview is being made; try again in a moment")
            return 429, {**busy, "retry_after_sec": 5}
        t0 = self.clock()
        try:
            with self.turn():
                data = self.speak(text, req.voice)
            self._store(path, data)
        except StageError as e:
            self.log("tts_preview_failed", lang=req.lang, key=key[:12], code=e.code)
            return 503, error(e.code, e.error_class, str(e))
        except Exception as e:  # noqa: BLE001  the tts client's own errors; their messages never hold the text
            retryable = bool(getattr(e, "retryable", False))
            self.log("tts_preview_failed", lang=req.lang, key=key[:12], code=type(e).__name__)
            cls = RETRYABLE_NETWORK if retryable else INTERNAL
            return 503 if retryable else 502, error("tts_failed", cls, f"{type(e).__name__}: {e}")
        finally:
            self._one.release()
        self.log("tts_preview", lang=req.lang, key=key[:12], cached=False, sec=round(self.clock() - t0, 3))
        return 200, FileReply(path, "audio/wav")

    def _store(self, path: Path, data: bytes) -> None:
        if not data.startswith(b"RIFF"):
            raise StageError("bad_audio", INTERNAL, "the tts service answered with something that is not WAV")
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
        files = sorted(self.dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[CACHE_FILES:]:
            with contextlib.suppress(OSError):
                old.unlink()


@contextlib.contextmanager
def broker_turn(
    client: Any,
    gpu: str,
    *,
    unload_url: str,
    vram_mb: int,
    loaded: Callable[[], bool],
    wait_sec: float = LEASE_WAIT_SEC,
    poll: float = 1.0,
) -> Iterator[None]:
    """The tts model on `gpu`, with a lease. An existing resident is used as it is (the tts service puts the preview
    first); without one, the request queues at priority 100, ahead of every other request that waits for the GPU."""
    ours = False
    try:
        leases = client.status()["gpus"][gpu]["leases"]
        found = next((x for x in leases if x.get("resident") and x.get("owner") == "tts"), None)
        if found is None:
            ours = True
            found = client.request(
                gpu=gpu,
                vram_mb=vram_mb,
                owner="tts",
                purpose="tts",
                ttl_sec=0,
                unload_url=unload_url,
                adopt=loaded() or None,
                priority=PRIORITY,
                wait=True,
                busy=True,  # never evicted for the requests behind it before it has spoken
            )
            deadline = time.monotonic() + wait_sec
            while found["state"] == "queued":
                if time.monotonic() > deadline:
                    with contextlib.suppress(OSError, RuntimeError):
                        client.release(found["id"])
                    raise StageError("no_gpu_lease", RETRYABLE_GPU, f"no room for the voice model on {gpu}")
                time.sleep(poll)
                found = client.get(found["id"])
    except StageError:
        raise
    except (OSError, RuntimeError, KeyError) as e:
        raise StageError("no_gpu_lease", RETRYABLE_GPU, f"GPU broker: {e}") from e
    # Ours is busy from the start. A job lane that marked a resident clears its own mark: leave it alone.
    mark = ours or not found.get("busy")
    if mark and not ours:
        with contextlib.suppress(OSError, RuntimeError):
            client.heartbeat(found["id"], busy=True)
    try:
        yield
    finally:
        if mark:
            with contextlib.suppress(OSError, RuntimeError):
                client.heartbeat(found["id"], busy=False)
