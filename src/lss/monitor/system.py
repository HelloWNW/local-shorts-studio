"""GPU, CPU, memory, disk and model readings for the monitor page. All cheap: one nvidia-smi query, a few lines of
/proc and one request to the GPU broker."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from lss.config import Config

SMI = [
    "nvidia-smi",
    "--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,"
    "pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.current",
    "--format=csv,noheader,nounits",
]
ROLES = {"text_llm": "text", "vlm": "vision", "asr": "speech", "reframe": "crop", "tts": "voice"}
STAGE_TASK = {
    "asr": "asr", "classify": "vlm", "highlight": "text_llm", "subs": "text_llm", "reframe": "reframe", "scene": "vlm",
    "locate": "vlm", "script": "text_llm", "tts": "tts", "fit": "tts",
}  # fmt: skip


def stage_lanes(cfg: Config | None) -> dict[str, str]:
    """The GPU or queue a stage will run on, before it has run."""
    out = {"fetch": "net", "render": "render", "ocr": "ocr"}
    if cfg:
        out |= {stage: getattr(cfg.placement, task)[0] for stage, task in STAGE_TASK.items()}
    return out


def gpu_label(gpu: str) -> str:
    return f"GPU {gpu[3:]}" if gpu.startswith("gpu") else gpu


def lanes(cfg: Config | None, gpu_ids: list[str]) -> list[dict]:
    """The rows of the timeline."""
    out = [{"id": "net", "label": "Download"}]
    roles: dict[str, list[str]] = {}
    for task, role in ROLES.items():
        if cfg:
            roles.setdefault(getattr(cfg.placement, task)[0], []).append(role)
    render = cfg.placement.render[0] if cfg and cfg.placement.render else None
    for gpu in gpu_ids:
        out.append({"id": gpu, "label": gpu_label(gpu), "role": ", ".join(roles.get(gpu, []))})
        if gpu == render:
            out.append({"id": "render", "label": f"{gpu_label(gpu)} encoder", "role": "final video", "gpu": gpu})
    if not any(lane["id"] == "render" for lane in out):
        out.append({"id": "render", "label": "Encoder", "role": "final video"})
    return out


def _int(text: str) -> int | None:
    try:
        return round(float(text))
    except ValueError:
        return None  # "[N/A]"


def read_smi() -> str:
    return subprocess.run(SMI, capture_output=True, text=True, timeout=10, check=True).stdout


def parse_smi(text: str, cfg: Config | None, nicknames: dict[str, str]) -> list[dict]:
    """One entry per card. The UUID only picks the config name and is never passed on."""
    names = {g.uuid.lower(): name for name, g in cfg.gpus.items()} if cfg else {}
    out = []
    for index, line in enumerate(text.strip().splitlines(), 1):
        f = [p.strip() for p in line.split(",")]
        if len(f) != 11:
            continue
        gpu = names.get(f[0].lower(), f"gpu{index}")
        out.append(
            {
                "id": gpu,
                "name": f[1].removeprefix("NVIDIA ").removeprefix("GeForce "),
                "nickname": nicknames.get(gpu),
                "util_pct": _int(f[2]),
                "mem_used_mb": _int(f[3]),
                "mem_total_mb": _int(f[4]),
                "temp_c": _int(f[5]),
                "power_w": _int(f[6]),
                "power_limit_w": _int(f[7]),
                "pcie": {"gen_max": _int(f[8]), "gen_current": _int(f[9]), "width_current": _int(f[10])},
                "residents": [],
            }
        )
    return sorted(out, key=lambda g: g["id"])


def broker_status(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/status", timeout=3) as r:
        return json.loads(r.read(1 << 20))


def _model(lease: dict, cfg: Config | None) -> dict:
    """A broker lease as the page shows it: icon, name, role and the engine that serves it."""
    owner, purpose = str(lease.get("owner") or ""), str(lease.get("purpose") or "")
    text = f"{owner} {purpose}".lower()
    out = {"label": owner or "model", "icon": "model", "role": "", "engine": None, "engine_icon": None}
    if "gemma" in text:
        out |= {"label": "Gemma 4 26B" if "26b" in text else "Gemma", "icon": "gemma", "role": "text"}
    elif "vlm" in text:
        file = (cfg.models.vlm.file if cfg else "").lower().replace("-", "")
        out |= {"label": "Qwen3-VL 8B" if "qwen3vl8b" in file else "Vision model", "icon": "qwen-vl", "role": "vision"}
    elif "text" in text or "llm-a" in text:
        out |= {"label": "Text model", "role": "text"}
    elif "tts" in text:
        out |= {"label": "Irodori-TTS", "icon": "irodori-tts", "role": "voice"}
    elif "asr" in text or "whisper" in text:
        out |= {"label": "Whisper", "icon": "whisper", "role": "speech"}
    elif "nvenc" in text or "render" in text:
        out |= {"label": "NVENC", "icon": "encoder", "role": "final video"}
    elif "reframe" in text:
        out |= {"label": "Crop", "role": "crop"}
    if owner == "llm-a" and cfg and cfg.slots.text_backend == "strata":
        out |= {"engine": "PolyStrata", "engine_icon": "polystrata"}
    elif owner.startswith("llm-"):
        out |= {"engine": "llama.cpp", "engine_icon": "llama-cpp"}
    return out | {"busy": bool(lease.get("busy"))}


def add_residents(gpus: list[dict], status: dict, cfg: Config | None) -> None:
    for gpu in gpus:
        seen = {}
        for lease in ((status.get("gpus") or {}).get(gpu["id"]) or {}).get("leases", []):
            if lease.get("state") == "active":
                item = _model(lease, cfg)
                seen[item["label"]] = item
        gpu["residents"] = list(seen.values())


class Host:
    """CPU, memory and disk of the machine the containers run on."""

    def __init__(self, disk_path: str | Path, floor_gb: int, *, proc: str | Path = "/proc",
                 sleep: Callable[[float], None] = time.sleep):  # fmt: skip
        self.disk_path, self.floor_gb, self.proc, self._sleep = Path(disk_path), floor_gb, Path(proc), sleep
        self._last: tuple[int, int] | None = None

    def _cpu_times(self) -> tuple[int, int]:
        fields = [int(x) for x in (self.proc / "stat").read_text().split("\n", 1)[0].split()[1:]]
        return sum(fields[:8]), fields[3] + fields[4]  # total, idle + iowait

    def cpu_pct(self) -> int:
        """Since the last reading (a short wait for the very first one)."""
        if self._last is None:
            self._last = self._cpu_times()
            self._sleep(0.2)
        total, idle = self._cpu_times()
        dt, di = total - self._last[0], idle - self._last[1]
        self._last = (total, idle)
        return max(0, min(100, round(100 * (dt - di) / dt))) if dt > 0 else 0

    def read(self) -> dict:
        out: dict = {"cpu_pct": None, "mem_used_mb": None, "mem_total_mb": None, "disk_floor_gb": self.floor_gb}
        try:
            out["cpu_pct"] = self.cpu_pct()
            mem = dict(line.split(":", 1) for line in (self.proc / "meminfo").read_text().splitlines())
            total, free = (int(mem[k].split()[0]) // 1024 for k in ("MemTotal", "MemAvailable"))
            out |= {"mem_used_mb": total - free, "mem_total_mb": total}
        except (OSError, ValueError, KeyError, IndexError):
            pass
        try:
            disk = shutil.disk_usage(self.disk_path)
            out |= {"disk_free_gb": disk.free // 10**9, "disk_total_gb": disk.total // 10**9}
        except OSError:
            out |= {"disk_free_gb": None, "disk_total_gb": None}
        return out
