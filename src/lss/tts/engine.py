"""Runs Irodori-TTS-Server as a child process on the first device that works (config `placement.tts`).

The child is pinned to one GPU by UUID and loads the model at startup, so "the child answers /health" means
"the model is loaded". A device without enough free VRAM is skipped before loading, so a neighbour on the same
GPU (the vision model, ASR) never sees an out-of-memory error caused by us.
"""

from __future__ import annotations

import contextlib
import http.client
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field

from lss.asr.devices import Candidate
from lss.config import TTS_BASE_CHECKPOINT

CHILD_PORT = 8193
CHILD_COMMAND = (sys.executable, "-m", "irodori_openai_tts", "--host", "127.0.0.1", "--port", "{port}")
# A 500 that mentions one of these means "this device is unusable", not "this request is bad".
DEVICE_ERROR_MARKS = (b"out of memory", b"cuda error", b"cudnn error", b"cublas error")


class EngineError(RuntimeError):
    """No device could serve the request."""

    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


@dataclass
class Reply:
    status: int
    body: bytes
    content_type: str
    device: str
    headers: dict[str, str] = field(default_factory=dict)


def free_vram_mb(uuid: str) -> int | None:
    """Free VRAM of one GPU, or None when nvidia-smi can't tell."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={uuid}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class TurnLock:
    """A lock where an urgent waiter (an editor's voice preview) gets the next turn, ahead of ordinary waiters
    (job lines). The holder is never interrupted: the urgent one waits until the request in progress is done."""

    def __init__(self):
        self._cond = threading.Condition()
        self._held = False
        self._urgent = 0  # urgent waiters

    def acquire(self, blocking: bool = True, *, urgent: bool = False) -> bool:
        with self._cond:
            if not blocking:
                if self._held or self._urgent:
                    return False
                self._held = True
                return True
            if urgent:
                self._urgent += 1
            try:
                while self._held or (not urgent and self._urgent):
                    self._cond.wait()
                self._held = True
            finally:
                if urgent:
                    self._urgent -= 1
            return True

    def release(self) -> None:
        with self._cond:
            self._held = False
            self._cond.notify_all()

    @contextlib.contextmanager
    def turn(self, *, urgent: bool = False) -> Iterator[None]:
        self.acquire(urgent=urgent)
        try:
            yield
        finally:
            self.release()

    def __enter__(self) -> TurnLock:
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()

    def locked(self) -> bool:
        return self._held

    @property
    def urgent_waiting(self) -> int:
        return self._urgent


class Engine:
    """One child server at a time. `request()` starts it when needed and moves down the list when a device fails."""

    def __init__(
        self,
        candidates: list[Candidate],
        *,
        checkpoint: str,
        min_free_vram_mb: int = 0,
        command: tuple[str, ...] = CHILD_COMMAND,
        port: int = CHILD_PORT,
        load_timeout: float = 600.0,
        request_timeout: float = 900.0,
        free_vram: Callable[[str], int | None] = free_vram_mb,
        env: Mapping[str, str] | None = None,
    ):
        self.candidates = candidates
        self.checkpoint = checkpoint
        self.min_free_vram_mb = min_free_vram_mb
        self.command = [a.format(port=port) for a in command]
        self.port = port
        self.load_timeout = load_timeout
        self.request_timeout = request_timeout
        self._free_vram = free_vram
        self._env = dict(os.environ if env is None else env)
        self._lock = TurnLock()  # one synthesis (or load, or unload) at a time; previews go first
        self._proc: subprocess.Popen | None = None
        self._index = 0  # candidate the child runs on
        self.device: str | None = None
        self.load_sec: float | None = None
        self.last_used = time.monotonic()
        self.attempts: list[dict] = []  # from the latest load

    # ---------- child process ----------
    def _child_env(self, cand: Candidate) -> dict[str, str]:
        kind = cand.kind
        env = cand.child_env(self._env)
        # Quantized checkpoints are GPU only (not validated on CPU upstream): the CPU fallback runs the fp32 base model.
        checkpoint = self.checkpoint
        quantized = "Quantized" in checkpoint
        if quantized and kind == "cpu":
            checkpoint, quantized = TTS_BASE_CHECKPOINT, False
        env.pop("LSS_TTS_API_KEY", None)  # the supervisor checks it; the child only listens on loopback
        env |= {
            "IRODORI_HF_CHECKPOINT": checkpoint,
            "IRODORI_MODEL_DEVICE": kind,
            "IRODORI_CODEC_DEVICE": kind,
            # fp32, except the quantized checkpoints, which compute in bf16 (works on Pascal too).
            "IRODORI_MODEL_PRECISION": "bf16" if quantized else "fp32",
            "IRODORI_CODEC_PRECISION": "fp32",
            "IRODORI_PRELOAD": "true",
            "IRODORI_VOICES_DIR": "/tmp/voices",  # stays empty: the service passes its own clips by path
            "IRODORI_SDPA_CUDNN": "0",  # upstream advice for inputs of varying length
            "IRODORI_EMPTY_CACHE_INTERVAL": "1",  # the GPU is shared: give cached VRAM back after every line
        }
        return env

    def _http(self, method: str, path: str, body: bytes | None = None, timeout: float = 5.0):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request(method, path, body, {"Content-Type": "application/json"} if body else {})
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        finally:
            conn.close()

    def _start(self, cand: Candidate) -> None:
        if cand.kind == "cuda" and cand.uuid and self.min_free_vram_mb:
            free = self._free_vram(cand.uuid)
            if free is not None and free < self.min_free_vram_mb:
                raise RuntimeError(f"only {free} MiB VRAM free, needs {self.min_free_vram_mb}")
        t = time.monotonic()
        self._proc = subprocess.Popen(self.command, env=self._child_env(cand), stdin=subprocess.DEVNULL)
        while time.monotonic() - t < self.load_timeout:
            if self._proc.poll() is not None:
                raise RuntimeError(f"tts server exited with code {self._proc.returncode} while loading (see the log)")
            try:
                if self._http("GET", "/health")[0] == 200:
                    self.device = cand.name
                    self.load_sec = round(time.monotonic() - t, 3)
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.2)
        raise RuntimeError(f"model not loaded after {self.load_timeout:.0f} s")

    def _stop(self) -> None:
        proc, self._proc, self.device = self._proc, None, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)

    def _ensure(self, first: int, attempts: list[dict]) -> None:
        """A loaded child on candidate `first` or later; appends what was tried to `attempts`."""
        if self._proc is not None and self._proc.poll() is None and self.device and self._index >= first:
            return
        self._stop()
        for i in range(first, len(self.candidates)):
            cand = self.candidates[i]
            t = time.monotonic()
            try:
                self._start(cand)
            except (RuntimeError, OSError) as e:
                self._stop()
                attempts.append({"device": cand.name, "ok": False, "error": str(e), "seconds": _since(t)})
                continue
            attempts.append({"device": cand.name, "ok": True, "error": None, "seconds": _since(t)})
            self._index = i
            return
        last = attempts[-1]["error"] if attempts else "no candidate devices"
        raise EngineError(f"tts failed on every device: {last}", attempts)

    # ---------- public ----------
    def request(self, path: str, body: bytes, *, urgent: bool = False) -> Reply:
        """POST to the child. On a device failure (crash, out of memory) retry on the next device in the list.

        `urgent` (a voice preview): served right after the request in progress, before the others that wait."""
        with self._lock.turn(urgent=urgent):
            attempts: list[dict] = []
            first = 0
            try:
                while True:
                    self._ensure(first, attempts)
                    t = time.monotonic()
                    device = self.device or ""
                    try:
                        status, headers, data = self._http("POST", path, body, timeout=self.request_timeout)
                    except (OSError, http.client.HTTPException) as e:
                        error = f"request failed: {type(e).__name__}: {e}"
                    else:
                        if status < 500 or not any(m in data.lower() for m in DEVICE_ERROR_MARKS):
                            ctype = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
                            keep = {k: v for k, v in headers.items() if k.lower() == "x-irodori-seed"}
                            return Reply(status, data, ctype or "application/octet-stream", device, keep)
                        error = data[:300].decode("utf-8", "replace")
                    attempts.append({"device": device, "ok": False, "error": error, "seconds": _since(t)})
                    first = self._index + 1
                    self._stop()
                    if first >= len(self.candidates):
                        raise EngineError(f"tts failed on every device: {error}", attempts)
            finally:
                self.last_used = time.monotonic()
                if attempts:
                    self.attempts = attempts

    def unload(self) -> bool:
        """Stop the child and free its VRAM. Waits for a running synthesis. True if a model was loaded."""
        with self._lock:
            loaded = self._proc is not None
            self._stop()
            return loaded

    def unload_if_idle(self, idle_sec: float) -> bool:
        if not self._lock.acquire(blocking=False):
            return False  # busy
        try:
            if self._proc is None or time.monotonic() - self.last_used < idle_sec:
                return False
            self._stop()
            return True
        finally:
            self._lock.release()

    @property
    def busy(self) -> bool:
        return self._lock.locked()


def _since(t: float) -> float:
    return round(time.monotonic() - t, 3)
