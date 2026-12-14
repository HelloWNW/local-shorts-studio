"""Static checks on compose/monitor.yaml: what docs/monitor.md says about isolation and cost is what is declared."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def doc():
    return yaml.safe_load((ROOT / "compose" / "monitor.yaml").read_text(encoding="utf-8"))


def test_hardened_and_capped(doc):
    for name, svc in doc["services"].items():
        assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"], name
        assert svc["security_opt"] == ["no-new-privileges:true"], name
        assert {"pids_limit", "mem_limit", "cpus"} <= set(svc), name
        assert not {"cap_add", "privileged", "env_file"} & set(svc), name
    monitor = doc["services"]["monitor"]
    assert monitor["mem_limit"] == "${LSS_MONITOR_MEM_LIMIT:-128m}" and monitor["cpus"] == "${LSS_MONITOR_CPUS:-0.25}"
    assert monitor["environment"]["NVIDIA_DRIVER_CAPABILITIES"] == "utility"
    assert all(v.endswith(":ro") for v in monitor["volumes"])
    assert "ports" not in monitor


def test_only_the_local_profile_publishes_and_only_on_loopback(doc):
    assert [n for n, s in doc["services"].items() if "ports" in s] == ["monitor-local"]
    local = doc["services"]["monitor-local"]
    assert local["profiles"] == ["monitor-local"] and local["ports"][0].startswith("127.0.0.1:")


def test_no_way_out_but_the_key_proxy(doc):
    assert set(doc["services"]["monitor"]["networks"]) == {"lss-internal", "lss-monitor-keys", "lss-monitor-ui"}
    for name in ("lss-internal", "lss-monitor-keys", "lss-monitor-ui"):
        assert doc["networks"][name]["internal"] is True


def test_tunnel_overlay_adds_only_the_monitor_network():
    doc = yaml.safe_load((ROOT / "compose" / "monitor-route.yaml").read_text(encoding="utf-8"))
    assert list(doc["services"]) == ["cloudflared-login"]
    assert "lss-internal" not in doc["services"]["cloudflared-login"]["networks"]


def test_page_has_no_remote_assets():
    static = ROOT / "src" / "lss" / "monitor" / "static"
    for path in static.rglob("*"):
        if path.suffix in (".html", ".js", ".css"):
            text = path.read_text(encoding="utf-8")
            assert "http://" not in text and "https://" not in text, path.name
