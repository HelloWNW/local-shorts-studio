"""Static checks on compose/mcp.yaml: the isolation docs/mcp.md describes is what is declared."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def doc():
    return yaml.safe_load((ROOT / "compose" / "mcp.yaml").read_text(encoding="utf-8"))


def test_every_service_is_hardened_and_publishes_nothing(doc):
    for name, svc in doc["services"].items():
        assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"], name
        assert svc["security_opt"] == ["no-new-privileges:true"], name
        assert {"pids_limit", "mem_limit", "cpus"} <= set(svc), name
        assert not {"ports", "volumes", "cap_add", "deploy", "privileged", "env_file"} & set(svc), name


def test_networks(doc):
    nets = {name: set(svc["networks"]) for name, svc in doc["services"].items()}
    assert nets["mcp-gateway"] == {"lss-internal", "lss-mcp", "lss-mcp-keys"}
    assert nets["cloudflared-mcp"] == {"lss-mcp", "lss-mcp-tunnel"}
    assert nets["mcp-egress-proxy"] == {"lss-mcp-keys", "lss-mcp-egress"}
    for name in ("lss-internal", "lss-mcp", "lss-mcp-keys"):
        assert doc["networks"][name]["internal"] is True


def test_proxy_only_allows_the_access_keys():
    lines = (ROOT / "services" / "mcp-gateway" / "egress" / "allowlist.txt").read_text().splitlines()
    assert [x for x in lines if x and not x.startswith("#")] == [".cloudflareaccess.com"]


def test_image_pins_the_sdk():
    assert "mcp==2.3.0" in (ROOT / "services" / "mcp-gateway" / "requirements.txt").read_text().splitlines()
