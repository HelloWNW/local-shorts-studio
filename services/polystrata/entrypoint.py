"""Start the PolyStrata server: pick the GPU, write the tokenizer and the run config, then exec the server.

Everything written goes under /tmp, so the container can run read-only with the model files mounted read-only.
Settings come from the environment (compose/polystrata-text.yaml).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

ROOT = Path("/opt/poly")
STATE = Path("/tmp/polystrata")


def smi_gpus() -> list[tuple[str, str]]:
    """(index, uuid) of every GPU the container can see."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True, text=True, check=True
    ).stdout
    return [tuple(part.strip() for part in line.split(",")) for line in out.splitlines() if line.strip()]


def gpu_index(wanted: str, gpus: Callable[[], list[tuple[str, str]]] = smi_gpus) -> int:
    """The nvidia-smi index of `wanted` (a UUID or an index).

    The server reads GPU numbers, not UUIDs: given a UUID it picks a card by itself, which can be the wrong one.
    A container may also see more cards than the one reserved for it, so the index is looked up, not assumed.
    """
    wanted = wanted.strip()
    if wanted.isdigit():
        return int(wanted)
    found = gpus()
    if not wanted:
        if len(found) != 1:
            raise SystemExit(f"{len(found)} GPUs are visible: set CUDA_VISIBLE_DEVICES to one GPU's UUID")
        return int(found[0][0])
    for index, uuid in found:
        if uuid.lower() == wanted.lower():
            return int(index)
    raise SystemExit("the GPU named by CUDA_VISIBLE_DEVICES is not visible in this container")


def run_config(env: Mapping[str, str], gpu: int) -> dict:
    """The server's run config. File names are relative to the model directory."""
    folder = Path(env.get("POLY_MODEL_DIR", "/models"))
    model = folder / env["POLY_MODEL"]
    args = [
        "--model", str(model),
        "--max-context", env.get("POLY_CONTEXT", "16384"),
        "--expert-profile", str(STATE / "pack" / "expert-profile.txt"),
        "--threads", env.get("POLY_THREADS", "4"),
    ]  # fmt: skip
    draft = env.get("POLY_DRAFT_MODEL", "")
    args += ["--draft-model", str(folder / draft)] if draft else ["--no-draft"]
    return {
        "exe": str(ROOT / "bin" / "strata-poly"),
        "args": args,
        "cwd": str(STATE),
        "tokenizer": str(STATE / "pack" / "tokenizer"),
        "model_name": env["POLY_MODEL_NAME"],
        "log": str(STATE / "engine.log"),
        "lib_dirs": [],
        "port": 8080,
        "gpu": gpu,
        "parallel": 1,
    }


def missing_files(config: dict) -> list[str]:
    args = config["args"]
    named = [args[args.index(flag) + 1] for flag in ("--model", "--draft-model") if flag in args]
    return [path for path in named if not Path(path).is_file()]


def main() -> None:
    if not os.environ.get("STRATA_API_KEY", "").strip():
        raise SystemExit("STRATA_API_KEY is empty")
    config = run_config(os.environ, gpu_index(os.environ.get("CUDA_VISIBLE_DEVICES", "")))
    if missing := missing_files(config):
        raise SystemExit(f"model files not found: {', '.join(missing)}")
    STATE.mkdir(parents=True, exist_ok=True)
    terminal = ROOT / "terminal"
    if not (STATE / "pack" / "tokenizer" / "vocab.json").exists():
        model = config["args"][config["args"].index("--model") + 1]
        subprocess.run(
            [sys.executable, str(terminal / "tools" / "strata_tokenizer.py"), "--gguf", model,
             "--out", str(STATE / "pack")],
            cwd=terminal, check=True,
        )  # fmt: skip
    path = STATE / "run.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    os.chdir(terminal)
    os.execv(
        sys.executable,
        [sys.executable, "serve/server.py", "--engine", "strata", "--config", str(path),
         "--host", "0.0.0.0", "--port", "8080", "--offline"],
    )  # fmt: skip


if __name__ == "__main__":
    main()
