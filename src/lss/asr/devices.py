"""Which devices ASR (and tts) may run on, in order, from config `placement.<task>`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from lss.config import Config

# Tried in order; the first one the device supports is used. int8_float16 needs a GPU with
# fast fp16 (Volta+); Pascal and older fall back to plain int8.
CUDA_COMPUTE_TYPES = ("int8_float16", "int8")
CPU_COMPUTE_TYPES = ("int8",)


@dataclass(frozen=True)
class Candidate:
    name: str  # config GPU name (e.g. "gpu2") or "cpu"
    kind: str  # "cuda" | "cpu"
    uuid: str | None
    compute_types: tuple[str, ...]

    def child_env(self, base: Mapping[str, str]) -> dict[str, str]:
        """Environment for the worker process: the GPU is selected by UUID, never by index.

        Inside the worker the single visible GPU is always CUDA device 0.
        """
        env = dict(base)
        env["CUDA_VISIBLE_DEVICES"] = self.uuid if self.kind == "cuda" and self.uuid else ""
        return env


CPU = Candidate("cpu", "cpu", None, CPU_COMPUTE_TYPES)


def _gpu(cfg: Config, name: str) -> Candidate:
    return Candidate(name, "cuda", cfg.gpus[name].uuid, CUDA_COMPUTE_TYPES)


def candidates_for(cfg: Config | None, device: str | None = None, *, task: str = "asr") -> list[Candidate]:
    """Devices to try, in order.

    device=None walks `placement.<task>` (CPU last, only with `allow_cpu_fallback`); "cpu" forces CPU;
    a GPU name from `gpus` uses only that GPU.
    """
    if device == "cpu":
        return [CPU]
    if cfg is None:
        if device is not None:
            raise ValueError(f"device '{device}' needs a config with a 'gpus' section")
        return [CPU]
    if device is not None:
        if device not in cfg.gpus:
            raise ValueError(f"unknown device '{device}' (choose cpu or one of: {', '.join(cfg.gpus)})")
        return [_gpu(cfg, device)]
    out = [CPU if name == "cpu" else _gpu(cfg, name) for name in getattr(cfg.placement, task)]
    if not cfg.allow_cpu_fallback:  # wait for a GPU rather than load the CPU; `[cpu]` alone still means CPU
        return [c for c in out if c.kind != "cpu"] or out
    if not any(c.kind == "cpu" for c in out):
        out.append(CPU)
    return out
