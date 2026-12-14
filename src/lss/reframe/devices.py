"""Which devices reframe may run on, in order, from config `placement.reframe`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from lss.config import Config


@dataclass(frozen=True)
class Candidate:
    name: str  # config GPU name (e.g. "gpu2") or "cpu"
    kind: str  # "cuda" | "cpu"
    uuid: str | None

    def child_env(self, base: Mapping[str, str]) -> dict[str, str]:
        """Environment for the worker process: the GPU is selected by UUID, never by index.

        CUDA_VISIBLE_DEVICES covers torch and ffmpeg's NVDEC/NVENC (both go through CUDA).
        """
        gpu = self.kind == "cuda" and bool(self.uuid)
        env = dict(base)
        env["CUDA_VISIBLE_DEVICES"] = self.uuid if gpu else ""
        env["TRANSNETV2_DEVICE"] = "cuda" if gpu else "cpu"
        env["FFMPEG_ENCODER"] = "auto" if gpu else "x264"  # auto: h264_nvenc if it works, else libx264
        env["GPU_DECODE"] = "1" if gpu else "0"
        return env


CPU = Candidate("cpu", "cpu", None)


def candidates_for(cfg: Config | None, device: str | None = None) -> list[Candidate]:
    """Devices to try, in order.

    device=None walks `placement.reframe` (CPU last, only with `allow_cpu_fallback`); "cpu" forces CPU;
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
        return [Candidate(device, "cuda", cfg.gpus[device].uuid)]
    out = [CPU if n == "cpu" else Candidate(n, "cuda", cfg.gpus[n].uuid) for n in cfg.placement.reframe]
    if not cfg.allow_cpu_fallback:  # wait for a GPU rather than load the CPU; `[cpu]` alone still means CPU
        return [c for c in out if c != CPU] or out
    if CPU not in out:
        out.append(CPU)
    return out
