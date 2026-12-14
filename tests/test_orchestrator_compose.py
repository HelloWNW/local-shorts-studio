from pathlib import Path

import yaml

from lss.slots.strata import API_KEY_ENV

COMPOSE = Path(__file__).parent.parent / "compose" / "compose.yaml"


def test_orchestrator_is_internal_and_hardened():
    svc = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["orchestrator"]
    assert svc["networks"] == ["lss-internal"] and "ports" not in svc
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"]
    assert svc["security_opt"] == ["no-new-privileges:true"]
    assert {"pids_limit", "mem_limit", "cpus"} <= set(svc)
    writable = [v for v in svc["volumes"] if not v.endswith(":ro")]
    assert writable == ["${LSS_DATA_DIR:-../data}:/data", "${LSS_LIBRARY_DIR:-lss-library}:/library"]


def test_only_the_orchestrator_mounts_the_library():
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    assert [n for n, s in services.items() if any(":/library" in str(v) for v in s.get("volumes", []))] == [
        "orchestrator"
    ]
    for file in COMPOSE.parent.glob("*.yaml"):  # some overlays use tags that safe_load does not know
        assert file == COMPOSE or ":/library" not in file.read_text(encoding="utf-8"), file.name


def test_orchestrator_gets_the_key_it_needs_to_call_the_optional_text_backend():
    compose = yaml.safe_load((Path(__file__).resolve().parents[1] / "compose" / "compose.yaml").read_text())
    assert API_KEY_ENV in compose["services"]["orchestrator"]["environment"]


def test_every_service_has_a_cpu_limit():
    folder = Path(__file__).resolve().parents[1] / "compose"
    for name in ("compose.yaml", "session-login.yaml"):
        for service, spec in yaml.safe_load((folder / name).read_text())["services"].items():
            if "extends" in spec:  # llm-a: the limit is in llm-common.yaml
                spec = yaml.safe_load((folder / "llm-common.yaml").read_text())["services"]["llm"]
            if service != "session-ui-local":
                assert spec.get("cpus"), f"{name}: {service} has no cpus limit"
