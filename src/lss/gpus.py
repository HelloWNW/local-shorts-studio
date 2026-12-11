"""GPU discovery (nvidia-smi) and per-GPU container isolation checks."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

NVIDIA_SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,name,uuid,memory.total",
    "--format=csv,noheader,nounits",
]
DEFAULT_LLAMA_IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1"
_UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]{36}$")
_DEVICE_RE = re.compile(r"^\s*CUDA\d+:\s*(.+?)\s*\(")

Runner = Callable[[list[str]], tuple[int, str]]


@dataclass(frozen=True)
class DetectedGpu:
    index: int
    uuid: str
    name: str
    memory_mb: int


def parse_nvidia_smi_csv(text: str) -> list[DetectedGpu]:
    """Parse `nvidia-smi --query-gpu=index,name,uuid,memory.total` CSV; skip lines that don't fit."""
    gpus = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4 or not _UUID_RE.match(parts[2]):
            continue
        try:
            index = int(parts[0])
            memory = int(parts[3].split()[0])
        except (ValueError, IndexError):
            continue
        gpus.append(DetectedGpu(index, parts[2], parts[1], memory))
    return gpus


def _run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc.returncode, proc.stdout + proc.stderr


def detect_gpus(runner: Runner = _run) -> list[DetectedGpu]:
    """Return the host's NVIDIA GPUs, or [] when nvidia-smi is missing or fails."""
    if runner is _run and shutil.which("nvidia-smi") is None:
        return []
    rc, out = runner(NVIDIA_SMI_QUERY)
    return parse_nvidia_smi_csv(out) if rc == 0 else []


def check_container_isolation(
    uuid: str, expected_name: str, image: str = DEFAULT_LLAMA_IMAGE, runner: Runner = _run
) -> tuple[bool, str]:
    """Start the inference image with CUDA_VISIBLE_DEVICES=<uuid> and confirm CUDA sees exactly that GPU.

    Uses CUDA (llama-server --list-devices), not nvidia-smi: nvidia-smi ignores CUDA_VISIBLE_DEVICES.
    """
    cmd = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "-e",
        f"CUDA_VISIBLE_DEVICES={uuid}",
        "--entrypoint",
        "/app/llama-server",
        image,
        "--list-devices",
    ]
    rc, out = runner(cmd)
    if rc != 0:
        return False, f"docker run failed (exit {rc}): {out.strip()[-300:]}"
    names = [m.group(1) for line in out.splitlines() if (m := _DEVICE_RE.match(line))]
    if len(names) != 1:
        return False, f"{len(names)} CUDA devices visible, expected 1: {names}"
    if names[0] != expected_name:
        return False, f"container sees {names[0]!r}, expected {expected_name!r}"
    return True, f"only {names[0]} visible"
