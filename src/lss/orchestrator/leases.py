"""GPU leases for the scheduler's lanes (docs/gpu-broker.md). Without a broker URL nothing is asked.

asr and reframe get a lease for as long as their lane runs a batch of them. tts and the LLM slots are residents:
the lane registers one if there is none, and marks it busy so that the broker does not unload it under a request.
Loading the tts model takes far longer than a job's narration, so it stays loaded until the broker needs the room.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from typing import Any

from lss.orchestrator.errors import RETRYABLE_GPU, StageError

# Peak VRAM in MB (docs/benchmarks.md, services/tts/README.md).
VRAM_MB = {"asr": 3000, "reframe": 2000, "tts": 7500, "text_llm": 11000, "vlm": 9500}
RESIDENT = ("text_llm", "vlm")
TTL_SEC = 90
OWNER = "orchestrator"


class NoLeases:
    def hold(self, lane: str, model: str, *, timeout: float, waiting: Callable[[], None]) -> None:
        pass

    def release(self, lane: str) -> None:
        pass


class BrokerLeases:
    def __init__(
        self, client: Any, *, slots: Callable[[], Any], tts_url: str, tts_loaded: Callable[[], bool], poll: float = 2.0
    ):
        self.client, self.slots, self.poll = client, slots, poll
        self.tts_url, self.tts_loaded = tts_url.rstrip("/"), tts_loaded
        self._held: dict[str, tuple[str, Callable[[], None]]] = {}  # lane -> (model, give it back)

    def hold(self, lane: str, model: str, *, timeout: float, waiting: Callable[[], None]) -> None:
        if model not in VRAM_MB or lane == "cpu" or self._held.get(lane, ("",))[0] == model:
            return
        self.release(lane)
        try:
            if model == "tts":
                back = self._tts(lane, timeout, waiting)
            elif model in RESIDENT:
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
            self.client.release(lease["id"])

        return back

    def _find_resident(self, lane: str, owner: str) -> dict | None:
        # the broker's status shows residents by owner, never their unload URL
        leases = self.client.status()["gpus"][lane]["leases"]
        return next((x for x in leases if x.get("resident") and x.get("owner") == owner), None)

    def _tts(self, lane: str, timeout: float, waiting: Callable[[], None]) -> Callable[[], None]:
        found = self._find_resident(lane, "tts")
        deadline = time.monotonic() + timeout
        while found is None:
            try:  # asking makes the broker unload idle residents, if that makes room
                found = self.client.request(
                    gpu=lane,
                    vram_mb=VRAM_MB["tts"],
                    owner="tts",
                    purpose="tts",
                    ttl_sec=0,
                    unload_url=f"{self.tts_url}/unload",
                    adopt=self.tts_loaded() or None,
                    wait=False,
                )
            except RuntimeError as e:  # no room now
                if time.monotonic() > deadline:
                    raise StageError("no_gpu_lease", RETRYABLE_GPU, f"no room for tts on {lane}: {e}") from e
                waiting()
                time.sleep(self.poll)
        self.client.heartbeat(found["id"], busy=True)
        return lambda: self.client.heartbeat(found["id"], busy=False)

    def _resident(self, lane: str, model: str) -> Callable[[], None]:
        slots = self.slots()
        slot = slots.cfg.gpus[lane].slot
        found = self._find_resident(lane, slot)
        if found is None:
            name = slots.model_on(slot, model)
            unload = "/v1/unload" if slots.is_strata(slot) else "/models/unload"
            found = self.client.request(
                gpu=lane,
                vram_mb=VRAM_MB[model],
                owner=slot,
                purpose=name,
                ttl_sec=0,
                unload_url=f"http://{slot}:8080{unload}",
                unload_body={"model": name},
                adopt=name in slots.client(slot).loaded() or None,
                wait=False,
            )
        if found.get("busy"):  # somebody else is using it and will clear their own mark
            return lambda: None
        self.client.heartbeat(found["id"], busy=True)
        return lambda: self.client.heartbeat(found["id"], busy=False)
