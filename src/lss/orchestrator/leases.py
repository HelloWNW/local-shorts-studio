"""GPU leases for the scheduler's lanes (docs/gpu-broker.md). Without a broker URL nothing is asked.

asr, reframe and tts get a lease for as long as their lane runs a batch of them; tts is told to unload before the
lease is given back. The LLM slots are residents: the lane registers one if there is none, and marks it busy so
that the broker does not unload it under a request.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any

from lss.orchestrator.errors import RETRYABLE_GPU, StageError

# Peak VRAM in MB (docs/benchmarks.md, services/tts/README.md).
VRAM_MB = {"asr": 3000, "reframe": 2000, "tts": 6000, "text_llm": 11000, "vlm": 9500}
RESIDENT = ("text_llm", "vlm")
TTL_SEC = 90
OWNER = "orchestrator"


class NoLeases:
    def hold(self, lane: str, model: str, *, timeout: float, waiting: Callable[[], None]) -> None:
        pass

    def release(self, lane: str) -> None:
        pass


class BrokerLeases:
    def __init__(self, client: Any, *, slots: Callable[[], Any], unload_tts: Callable[[], None], poll: float = 2.0):
        self.client, self.slots, self.unload_tts, self.poll = client, slots, unload_tts, poll
        self._held: dict[str, tuple[str, Callable[[], None]]] = {}  # lane -> (model, give it back)

    def hold(self, lane: str, model: str, *, timeout: float, waiting: Callable[[], None]) -> None:
        if model not in VRAM_MB or lane == "cpu" or self._held.get(lane, ("",))[0] == model:
            return
        self.release(lane)
        try:
            if model in RESIDENT:
                back = self._resident(lane, model)
            else:
                back = self._transient(lane, model, timeout, waiting)
        except StageError:
            raise
        except (OSError, RuntimeError) as e:  # broker unreachable or refusing
            raise StageError("no_gpu_lease", RETRYABLE_GPU, f"{model} on {lane}: {e}") from e
        self._held[lane] = (model, back)

    def release(self, lane: str) -> None:
        held = self._held.pop(lane, None)
        if held:
            with contextlib.suppress(OSError, RuntimeError, StageError):  # an unrenewed lease expires by itself
                held[1]()

    def _transient(self, lane: str, model: str, timeout: float, waiting: Callable[[], None]) -> Callable[[], None]:
        lease = self.client.request(
            gpu=lane, vram_mb=VRAM_MB[model], owner=OWNER, purpose=model, ttl_sec=TTL_SEC, wait=True
        )
        deadline = time.monotonic() + timeout
        try:
            while lease["state"] == "queued":
                waiting()
                if time.monotonic() > deadline:
                    raise StageError("no_gpu_lease", RETRYABLE_GPU, f"no room for {model} on {lane}")
                time.sleep(self.poll)
                lease = self.client.get(lease["id"])
        except BaseException:
            with contextlib.suppress(OSError, RuntimeError):
                self.client.release(lease["id"])
            raise
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(TTL_SEC / 3):
                with contextlib.suppress(OSError, RuntimeError):
                    self.client.heartbeat(lease["id"])

        threading.Thread(target=beat, name=f"lease-{lane}", daemon=True).start()

        def back() -> None:
            stop.set()
            try:
                if model == "tts":
                    self.unload_tts()
            finally:
                self.client.release(lease["id"])

        return back

    def _resident(self, lane: str, model: str) -> Callable[[], None]:
        slots = self.slots()
        slot = slots.cfg.gpus[lane].slot
        found = next(
            (
                x
                for x in self.client.status()["gpus"][lane]["leases"]
                if x.get("unload_url") and f"//{slot}:" in x["unload_url"]
            ),
            None,
        )
        if found is None:
            name = slots.model_for(model)
            found = self.client.request(
                gpu=lane,
                vram_mb=VRAM_MB[model],
                owner=slot,
                purpose=name,
                ttl_sec=0,
                unload_url=f"http://{slot}:8080/models/unload",
                unload_body={"model": name},
                adopt=name in slots.client(slot).loaded() or None,
                wait=False,
            )
        if found.get("busy"):  # somebody else is using it and will clear their own mark
            return lambda: None
        self.client.heartbeat(found["id"], busy=True)
        return lambda: self.client.heartbeat(found["id"], busy=False)
