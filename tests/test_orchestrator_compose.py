from pathlib import Path

import yaml

COMPOSE = Path(__file__).parent.parent / "compose" / "compose.yaml"


def test_orchestrator_is_internal_and_hardened():
    svc = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["orchestrator"]
    assert svc["networks"] == ["lss-internal"] and "ports" not in svc
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"]
    assert svc["security_opt"] == ["no-new-privileges:true"]
    assert {"pids_limit", "mem_limit", "cpus"} <= set(svc)
    writable = [v for v in svc["volumes"] if not v.endswith(":ro")]
    assert writable == ["${LSS_DATA_DIR:-../data}:/data"]
