"""Static checks on compose/session-login.yaml and the image files: isolation is declared as documented."""

import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "compose" / "session-login.yaml"
SVC = ROOT / "services" / "session-login"
SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.I)


@pytest.fixture(scope="module")
def doc():
    return yaml.safe_load(COMPOSE.read_text())


def hardened(svc: dict):
    assert svc.get("read_only") is True
    assert svc.get("cap_drop") == ["ALL"]
    assert not svc.get("cap_add")
    assert svc.get("privileged") is False
    assert "no-new-privileges:true" in svc.get("security_opt", [])
    assert not any("unconfined" in o for o in svc.get("security_opt", []))
    assert "env_file" not in svc
    assert "devices" not in svc and "deploy" not in svc  # no GPU, no devices
    assert "mem_limit" in svc and "pids_limit" in svc
    for v in svc.get("volumes", []):
        src = v.split(":")[0] if isinstance(v, str) else v.get("source", "")
        assert not src.startswith(("/", ".", "~")), f"host mount {v}"
        assert "docker.sock" not in str(v)


def test_session_login_hardening(doc):
    s = doc["services"]["session-login"]
    hardened(s)
    assert s["user"] == "10001:10001"
    assert "ports" not in s and "expose" not in s
    assert s["cpus"] and s["shm_size"]
    seccomp = [o for o in s["security_opt"] if o.startswith("seccomp")]
    assert seccomp == ["seccomp=../services/session-login/seccomp-chromium.json"]
    assert set(s["networks"]) == {"lss-session-ui", "lss-session-proxy"}
    assert any(t.startswith("/run/lss:") and "uid=10001" in t for t in s["tmpfs"])
    assert s["volumes"] == [
        "lss-sessions:/sessions",
        "lss-session-status:/status:ro",
        "lss-session-usage:/usage:ro",
        "lss-session-requests:/requests",
    ]


def test_session_login_holds_only_the_public_key(doc):
    env = doc["services"]["session-login"]["environment"]
    secretish = {k for k in env if SECRET_NAME.search(k)}
    assert secretish == {
        "SESSION_PUBLIC_KEY",
        "SESSION_PUBLIC_KEY_X",
        "SESSION_PUBLIC_KEY_TIKTOK",
        "SESSION_PUBLIC_KEY_INSTAGRAM",
    }
    for name, svc in doc["services"].items():
        if name not in ("session-check", "session-checker"):
            assert not any("ENCRYPTION_KEY" in k for k in svc.get("environment", {})), name


def test_networks(doc):
    nets = doc["networks"]
    assert nets["lss-session-ui"]["internal"] is True
    assert nets["lss-session-proxy"]["internal"] is True
    assert "lss-internal" not in nets
    for name, svc in doc["services"].items():
        assert "lss-internal" not in svc.get("networks", []), name
        assert svc.get("network_mode") is None, name
    # Only the proxy reaches the internet from the session side.
    assert set(doc["services"]["egress-proxy"]["networks"]) == {"lss-session-proxy", "lss-session-egress"}
    assert set(doc["services"]["session-check"]["networks"]) == {"lss-session-proxy"}
    assert set(doc["services"]["session-checker"]["networks"]) == {"lss-session-proxy"}
    assert set(doc["services"]["cloudflared-login"]["networks"]) == {"lss-session-ui", "lss-login-tunnel"}


def test_every_service_hardened_and_only_local_forwarder_publishes(doc):
    for name, svc in doc["services"].items():
        hardened(svc)
        if name == "session-ui-local":
            assert svc["profiles"] == ["local"]
            assert all(p.startswith("127.0.0.1:") for p in svc["ports"])
        else:
            assert "ports" not in svc, name


def test_images_pinned_by_digest(doc):
    for name, svc in doc["services"].items():
        if "build" not in svc and not svc["image"].startswith("lss/"):
            assert re.search(r":[\w.-]+@sha256:[0-9a-f]{64}$", svc["image"]), name
    for df in (SVC / "Dockerfile", SVC / "egress" / "Dockerfile"):
        froms = [line for line in df.read_text().splitlines() if line.startswith("FROM ")]
        assert froms and all(re.search(r"@sha256:[0-9a-f]{64}$", f) for f in froms), df


def test_seccomp_is_default_plus_sandbox_rule():
    prof = json.loads((SVC / "seccomp-chromium.json").read_text())
    assert prof["defaultAction"] == "SCMP_ACT_ERRNO"
    ours = [r for r in prof["syscalls"] if "lss session-login" in r.get("comment", "")]
    assert len(ours) == 1 and ours[0] == {
        "names": ["chroot", "clone", "unshare"],
        "action": "SCMP_ACT_ALLOW",
        "comment": ours[0]["comment"],
    }
    # Everything dangerous stays gated behind capabilities that the container drops.
    for rule in prof["syscalls"]:
        if rule is ours[0] or rule["action"] != "SCMP_ACT_ALLOW":
            continue
        gated = bool(rule.get("includes", {}).get("caps"))
        for danger in ("mount", "umount2", "pivot_root", "bpf", "kexec_load", "init_module", "reboot", "setns"):
            if danger in rule["names"]:
                assert gated, f"{danger} allowed without a capability"


def test_chromium_policy():
    pol = json.loads((SVC / "chromium-policy.json").read_text())
    assert "file://*" in pol["URLBlocklist"]
    assert pol["DeveloperToolsAvailability"] == 2
    assert pol["DownloadRestrictions"] == 3
    assert pol["IncognitoModeAvailability"] == 1
    assert pol["ProxySettings"]["ProxyBypassList"] == "<-loopback>"


def test_squid_allows_only_connect_443_to_allowlist():
    conf = (SVC / "egress" / "squid.conf").read_text()
    rules = [line.split(None, 1)[1] for line in conf.splitlines() if line.startswith("http_access")]
    assert rules[-1] == "deny all"
    allows = [r for r in rules if r.startswith("allow")]
    assert allows == ["allow CONNECT allowed_domains"]
    assert rules.index("deny private_dst") < rules.index(allows[0])
    assert rules.index("deny !https_port") < rules.index(allows[0])
    lines = (SVC / "egress" / "allowlist.txt").read_text().splitlines()
    domains = [d.strip() for d in lines if d.strip() and not d.lstrip().startswith("#")]
    assert domains and all(d.startswith(".") for d in domains)
    assert not any(d in (".com", ".net", ".org", ".") for d in domains)


def test_session_check_gets_every_platform_private_key(doc):
    env = doc["services"]["session-check"]["environment"]
    assert {k for k in env if "ENCRYPTION_KEY" in k} == {
        "SESSION_ENCRYPTION_KEY",
        "SESSION_ENCRYPTION_KEY_X",
        "SESSION_ENCRYPTION_KEY_TIKTOK",
        "SESSION_ENCRYPTION_KEY_INSTAGRAM",
    }


def test_allowlist_covers_every_platform_login_domain():
    from lss.sessions.platforms import PLATFORMS

    allow = (ROOT / "services/session-login/egress/allowlist.txt").read_text().split()
    for p in PLATFORMS.values():
        for base in p.cookie_domains:
            assert "." + base in allow, base


def test_checker_reads_sessions_read_only(doc):
    c = doc["services"]["session-checker"]
    assert c["entrypoint"][-2:] == ["check", "--watch"]
    assert "lss-sessions:/sessions:ro" in c["volumes"] and "lss-session-requests:/requests" in c["volumes"]
    assert not any(v.startswith("lss-session-usage") for v in c["volumes"])


def test_fetch_overlay_mounts_only_instagram():
    ov = yaml.safe_load((ROOT / "compose" / "fetch-sessions.yaml").read_text())
    f = ov["services"]["fetch"]
    env = f["environment"]
    assert {k for k in env if "ENCRYPTION_KEY" in k} == {"SESSION_ENCRYPTION_KEY_INSTAGRAM"}
    mounts = {m["target"]: m for m in f["volumes"]}
    sess = mounts["/sessions/instagram"]
    assert sess["read_only"] is True and sess["volume"]["subpath"] == "instagram"
    assert mounts["/session-status"]["read_only"] is True
    assert mounts["/session-usage"].get("read_only") is not True  # last-use reports only, nothing secret
    assert all(v.get("external") is True for v in ov["volumes"].values())
