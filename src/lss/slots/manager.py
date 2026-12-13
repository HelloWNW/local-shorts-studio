"""Slot manager: which `llm-<slot>` serves `text_llm` / `vlm`, and keeping the right model resident.

Placement comes from config.yaml (README §5.1): each task walks its GPU priority list and takes the
first slot that is reachable and can load the model. A slot keeps one model resident (README §5.5):
asking a slot for a different model unloads the current one first, which is the single-GPU swap
path. In `combined` mode the text model also serves vision, so no swap happens.

Admission (free VRAM, outside workloads, locks across jobs) belongs to the orchestrator (phase 9);
it passes GPUs that failed admission as `skip`.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from lss.config import STRATA_SLOT, Config
from lss.slots.client import ChatResult, LlamaClient, SlotError
from lss.slots.strata import API_KEY_ENV, StrataClient

LLM_TASKS = ("text_llm", "vlm")
DEFAULT_KEEP_ALIVE_S = 120.0  # README §5.5: idle models unload after 2 min


def model_id(file: str) -> str:
    """Router-mode model id for a file under the models dir.

    llama-server names a model in a subdirectory (model + mmproj*.gguf) after the directory, and a
    single .gguf at the top level after its file name without the extension.
    """
    p = PurePosixPath(file.replace("\\", "/"))
    return p.parent.name if p.parent.name else p.stem


@dataclass(frozen=True)
class Lease:
    """A slot with the task's model resident. Use `chat` to talk to that model."""

    task: str
    slot: str
    model: str
    client: LlamaClient

    def chat(self, messages: list[dict], **kwargs: Any) -> ChatResult:
        return self.client.chat(messages, model=self.model, **kwargs)


class SlotManager:
    def __init__(
        self,
        cfg: Config,
        urls: dict[str, str],
        *,
        keep_alive_s: float | None = DEFAULT_KEEP_ALIVE_S,
        dedicated_keep_alive_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        timeout: float = 600.0,
        load_timeout: float = 600.0,
        poll: float = 1.0,
    ):
        """`urls` maps slot name (`llm-a`) to its base URL. Slots without a URL are not used.

        `keep_alive_s` is how long an idle model stays loaded (None = forever);
        `dedicated_keep_alive_s` applies instead on a slot that only ever leads one model.
        """
        self.cfg = cfg
        self.urls = dict(urls)
        self.keep_alive_s = keep_alive_s
        self.dedicated_keep_alive_s = dedicated_keep_alive_s
        self.clock = clock
        self.load_timeout = load_timeout
        self.poll = poll
        self._clients = {
            slot: StrataClient(url, timeout=timeout, load_timeout=load_timeout, api_key=os.environ.get(API_KEY_ENV))
            if self.is_strata(slot)
            else LlamaClient(url, timeout=timeout)
            for slot, url in self.urls.items()
        }
        self._gpu_of_slot = {g.slot: name for name, g in cfg.gpus.items()}
        self._locks = {slot: threading.Lock() for slot in set(self._gpu_of_slot) | set(self.urls)}
        self._last_used: dict[tuple[str, str], float] = {}

    # --- placement ------------------------------------------------------------------------------

    def model_for(self, task: str) -> str:
        _check_task(task)
        models = self.cfg.models
        if task == "vlm" and not models.combined:
            assert models.vlm is not None  # guaranteed by the config validator
            return model_id(models.vlm.file)
        return model_id(models.text_llm.file)

    def is_strata(self, slot: str) -> bool:
        """True if this slot runs the Strata server (slots.text_backend), which serves text only."""
        return slot == STRATA_SLOT and self.cfg.slots.text_backend == "strata"

    def model_on(self, slot: str, task: str) -> str:
        """Id of the task's model as that slot's server names it."""
        return self.cfg.slots.strata_model if self.is_strata(slot) else self.model_for(task)

    def candidates(self, task: str, *, skip: Iterable[str] = ()) -> list[str]:
        """Slots for `task` in priority order. `skip` takes GPU names (gpu0) or slot names (llm-a)."""
        _check_task(task)
        skip = set(skip)
        out = []
        for gpu in getattr(self.cfg.placement, task):
            if gpu == "cpu" or gpu in skip:
                continue
            slot = self.cfg.gpus[gpu].slot
            if task == "vlm" and self.is_strata(slot):
                continue
            if slot not in skip and slot in self.urls:
                out.append(slot)
        return out

    def slot_for(self, task: str, *, skip: Iterable[str] = ()) -> str:
        """First slot in the task's priority list (no health check; see `acquire`)."""
        slots = self.candidates(task, skip=skip)
        if not slots:
            raise SlotError(f"no slot for {task}: every GPU in placement.{task} is skipped or has no URL")
        return slots[0]

    def plan(self) -> dict[str, tuple[str, str]]:
        """task -> (first-choice slot, model id), without touching the servers."""
        slots = {t: self.slot_for(t) for t in LLM_TASKS}
        return {t: (slot, self.model_on(slot, t)) for t, slot in slots.items()}

    def dedicated(self, slot: str) -> bool:
        """True if this slot's GPU is first choice for exactly one model and nothing else (not asr)."""
        gpu = self._gpu_of_slot.get(slot)
        leads = set()
        for task in ("text_llm", "vlm", "asr"):
            if getattr(self.cfg.placement, task)[0] == gpu:
                leads.add(self.model_for(task) if task in LLM_TASKS else "asr")
        return len(leads) == 1 and "asr" not in leads

    def client(self, slot: str) -> LlamaClient:
        return self._clients[slot]

    # --- residency ------------------------------------------------------------------------------

    def acquire(self, task: str, *, skip: Iterable[str] = ()) -> Lease:
        """Make the task's model resident on the first slot that can take it and return a lease.

        Unreachable slots and failed loads move on to the next slot in the priority list.
        """
        errors = []
        for slot in self.candidates(task, skip=skip):
            model = self.model_on(slot, task)
            client = self._clients[slot]
            if not client.health():
                errors.append(f"{slot}: not healthy")
                continue
            try:
                with self._locks[slot]:
                    self._make_resident(slot, client, model)
                    self._last_used[(slot, model)] = self.clock()
            except SlotError as e:
                errors.append(f"{slot}: {e}")
                continue
            return Lease(task, slot, model, client)
        detail = "; ".join(errors) or "no candidate slots"
        raise SlotError(f"no healthy slot could serve {task} ({self.model_for(task)}): {detail}")

    def _make_resident(self, slot: str, client: LlamaClient, model: str) -> None:
        resident = client.loaded()
        for other in resident:
            if other != model:  # one model per slot: swap
                client.unload(other)
                client.wait_unloaded(other, timeout=self.load_timeout, poll=self.poll)
                self._last_used.pop((slot, other), None)
        if model not in resident:
            client.load(model)
        client.wait_loaded(model, timeout=self.load_timeout, poll=self.poll)

    def release_idle(self) -> list[tuple[str, str]]:
        """Unload models idle longer than their keep-alive. Returns the (slot, model) pairs unloaded."""
        now = self.clock()
        freed = []
        for (slot, model), last in list(self._last_used.items()):
            keep = self.dedicated_keep_alive_s if self.dedicated(slot) else self.keep_alive_s
            if keep is None or now - last <= keep:
                continue
            with self._locks[slot]:
                try:
                    self._clients[slot].unload(model)
                except SlotError:
                    continue  # unreachable now; try again next sweep
                self._last_used.pop((slot, model), None)
            freed.append((slot, model))
        return freed

    def unload_all(self) -> list[tuple[str, str]]:
        """Unload every model on every reachable slot (frees all slot VRAM)."""
        freed = []
        for slot, client in self._clients.items():
            with self._locks[slot]:
                try:
                    for model in client.loaded():
                        client.unload(model)
                        self._last_used.pop((slot, model), None)
                        freed.append((slot, model))
                except SlotError:
                    continue
        return freed


def _check_task(task: str) -> None:
    if task not in LLM_TASKS:
        raise ValueError(f"{task!r} is not served by an llm slot (expected one of {', '.join(LLM_TASKS)})")
