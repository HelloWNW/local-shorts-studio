"""GPU leases for the scheduler's lanes (docs/gpu-broker.md). Without a broker URL nothing is asked.

reframe gets a lease for as long as its lane runs a batch of them. asr, tts and the LLM slots are residents: the lane
registers one if there is none, and marks it busy so that the broker does not unload it under a request. Loading a
model takes far longer than a short clip needs it, so it stays loaded until the broker needs the room.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from lss.orchestrator.errors import RETRYABLE_GPU, StageError

# Peak VRAM in MB (docs/benchmarks.md, services/tts/README.md).
VRAM_MB = {"asr": 1900, "reframe": 700, "tts": 7500, "text_llm": 11000, "vlm": 8900}
SLOTS = ("text_llm", "vlm")
SERVICES = ("asr", "tts")  # keep their model loaded, and free it on POST /unload
TTL_SEC = 90
OWNER = "orchestrator"


class NoLeases:
    def hold(self, lane: str, model: str, *, timeout: float, waiting: Callable[[], None]) -> None:
        pass

    def release(self, lane: str) -> None:
        pass

    def fits(self, gpu: str, models: Iterable[str]) -> bool:
        return False  # unknown: run them one after the other


class BrokerLeases:
    """A lane is a GPU name, or "<gpu>/<model>" when the models of that GPU fit next to each other."""

    def __init__(
        self,
        client: Any,
        *,
        slots: Callable[[], Any],
        urls: Mapping[str, str],
        loaded: Callable[[str], bool],
        poll: float = 2.0,
    ):
        self.client, self.slots, self.poll = client, slots, poll
        self.urls, self.loaded = urls, loaded  # of the SERVICES
        self._held: dict[str, tuple[str, Callable[[], None]]] = {}  # lane -> (model, give it back)

    def fits(self, gpu: str, models: Iterable[str]) -> bool:
        """Is the card large enough for all these models at once? Asked of the broker, which knows its reserve."""
        try:
            return sum(VRAM_MB[m] for m in models) <= self.client.status()["gpus"][gpu]["capacity_mb"]
        except (OSError, RuntimeError, KeyError):
            return False

    def hold(self, lane: str, model: str, *, timeout: float, waiting: Callable[[], None]) -> None:
        gpu = lane.split("/")[0]
        if model not in VRAM_MB or gpu == "cpu" or self._held.get(lane, ("",))[0] == model:
            return
        self.release(lane)
        try:
            if model in SERVICES:
                back = self._service(gpu, model, timeout, waiting)
            elif model in SLOTS:
                back = self._resident(gpu, model)
            else:
                back = self._transient(gpu, model, timeout, waiting)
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

    def _service(self, lane: str, model: str, timeout: float, waiting: Callable[[], None]) -> Callable[[], None]:
        found = self._find_resident(lane, model)
        deadline = time.monotonic() + timeout
        while found is None:
            try:  # asking makes the broker unload idle residents, if that makes room
                found = self.client.request(
                    gpu=lane,
                    vram_mb=VRAM_MB[model],
                    owner=model,
                    purpose=model,
                    ttl_sec=0,
                    unload_url=f"{self.urls[model].rstrip('/')}/unload",
                    adopt=self.loaded(model) or None,
                    wait=False,
                )
            except RuntimeError as e:
                if getattr(e, "status", 409) != 409:  # 409 = no room now; anything else does not change by waiting
                    raise
                if time.monotonic() > deadline:
                    raise StageError("no_gpu_lease", RETRYABLE_GPU, f"no room for {model} on {lane}: {e}") from e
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
