"""Video encoder for the final file: NVENC + NVDEC on a gpu-broker lease; libx264 only when CPU fallback is allowed.

The frames are still filtered on the CPU (scale, pad, libass), so only decoding and encoding move to the GPU.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from lss.config import Config, RenderSettings
from lss.gpu import BrokerError, lease

CPU_ARGS = ("-c:v", "libx264", "-preset", "medium", "-crf", "20", "-profile:v", "high")
# Chosen on a GTX 1080 Ti against the libx264 settings above: see services/render/README.md.
NVENC_ARGS = (
    *("-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-profile:v", "high"),
    *("-rc", "vbr", "-cq", "23", "-b:v", "0", "-maxrate", "20M", "-bufsize", "40M"),
    *("-spatial-aq", "1", "-rc-lookahead", "20", "-bf", "3"),
)
FALLBACK_WAIT_SEC = 5.0  # with CPU fallback allowed, do not sit in the GPU queue


class GpuUnavailable(RuntimeError):
    """No lease (no broker, or no GPU became free in time) and CPU fallback is off."""


@dataclass(frozen=True)
class Encoder:
    name: str  # h264_nvenc | libx264
    output_args: tuple[str, ...]
    input_args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    gpu: str | None = None
    wait_sec: float = 0.0


def cpu() -> Encoder:
    return Encoder("libx264", CPU_ARGS)


def settings_from(cfg: Config | None) -> RenderSettings:
    settings = cfg.render if cfg else RenderSettings()
    if os.environ.get("LSS_RENDER_ALLOW_CPU_FALLBACK", "").lower() in ("1", "true", "yes"):
        settings = settings.model_copy(update={"allow_cpu_fallback": True})
    return settings


@contextmanager
def pick(cfg: Config | None, warnings: list[str]) -> Iterator[Encoder]:
    """Hold a GPU lease for the block and yield the NVENC encoder, or libx264 when allowed."""
    settings = settings_from(cfg)
    gpus = (cfg.placement.render if cfg else []) or ["any"]
    wait = FALLBACK_WAIT_SEC if settings.allow_cpu_fallback else settings.gpu_wait_sec
    started = time.monotonic()
    held = None
    try:
        # Take whichever listed card has room now; otherwise queue on the first one.
        for name, block in [*((g, False) for g in gpus), (gpus[0], True)]:
            try:
                held = lease(
                    vram_mb=settings.vram_mb, owner="render", purpose="nvenc", gpu=name, wait=block, timeout=wait
                )
                got = held.__enter__()
                break
            except BrokerError as e:
                held = None
                if block or e.status != 409:  # 409 = not now; anything else will not change by trying another card
                    raise
    except BrokerError as e:
        if not settings.allow_cpu_fallback:
            raise GpuUnavailable(f"no GPU for NVENC: {e}") from e
        warnings.append(f"encoded on the CPU: {e}")
        yield cpu()
        return
    try:
        yield Encoder(
            "h264_nvenc",
            NVENC_ARGS,
            ("-hwaccel", "cuda"),
            got.env(),
            got.gpu,
            round(time.monotonic() - started, 3),
        )
    finally:
        held.__exit__(None, None, None)
