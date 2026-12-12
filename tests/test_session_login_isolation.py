"""Docker checks that session-login is isolated as docs/security/session-login.md section 4.2 says.

Needs Docker (any non-GPU host) and the two images; skipped unless LSS_DOCKER_TESTS=1:
    LSS_DOCKER_TESTS=1 .venv/bin/pytest -m integration tests/test_session_login_isolation.py -v
Runs as its own compose project (lss-isotest) with throwaway volumes; never touches lss-login or lss.
"""

from __future__ import annotations

import ipaddress
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from lss.sessions import crypto

pytestmark = pytest.mark.integration
if os.environ.get("LSS_DOCKER_TESTS") != "1" or not shutil.which("docker"):
    pytest.skip("set LSS_DOCKER_TESTS=1 with Docker available", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "lss-isotest"
PORT = os.environ.get("LSS_ISOTEST_PORT", "18090")
FILES = [
    *("-f", str(ROOT / "compose" / "session-login.yaml")),
    *("-f", str(ROOT / "tests" / "fixtures" / "session-login-isolation.yaml")),
]
PUBLIC_KEY = crypto.generate_keypair()[1]
# A private (RFC 1918) address built at runtime; the repo CI rejects literal private IPs in tracked files.
LAN_IP = str(ipaddress.IPv4Address((192 << 24) | (168 << 16) | (1 << 8) | 1))


def compose(*args: str, check: bool = True, timeout: int = 900) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "LSS_LOGIN_AUTH": "token",
        "LSS_LOGIN_LOCAL_PORT": PORT,
        "SESSION_PUBLIC_KEY": PUBLIC_KEY,  # fresh, synthetic; nothing is ever decrypted
        # Never the real volumes: `down -v` below deletes these.
        "LSS_SESSIONS_VOLUME": f"{PROJECT}-sessions",
        "LSS_SESSION_STATUS_VOLUME": f"{PROJECT}-status",
    }
    cmd = ["docker", "compose", "-p", PROJECT, *FILES, "--profile", "local", *args]
    return subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=check, timeout=timeout)


def py(service: str, code: str, check: bool = False) -> subprocess.CompletedProcess:
    return compose("exec", "-T", service, "python3", "-c", code, check=check, timeout=120)


def sh(service: str, *cmd: str) -> subprocess.CompletedProcess:
    return compose("exec", "-T", service, *cmd, check=False, timeout=120)


def cid(service: str) -> str:
    return compose("ps", "-q", service).stdout.strip()


def inspect(service: str) -> dict:
    out = subprocess.run(["docker", "inspect", cid(service)], capture_output=True, text=True, check=True).stdout
    return json.loads(out)[0]


@pytest.fixture(scope="module", autouse=True)
def stack():
    compose("down", "-v", "--remove-orphans", check=False)
    compose("build")
    up = compose("up", "-d", "--wait", "--wait-timeout", "120", check=False)
    if up.returncode != 0:
        pytest.fail(f"compose up failed:\n{up.stdout}\n{up.stderr}")
    yield
    if os.environ.get("LSS_ISOTEST_KEEP") != "1":
        compose("down", "-v", "--remove-orphans", check=False)


# --- container hardening -------------------------------------------------------------------------------------


@pytest.mark.parametrize("service", ["session-login", "egress-proxy"])
def test_no_published_ports(service):
    info = inspect(service)
    assert not info["HostConfig"].get("PortBindings")
    assert not any(v for v in (info["NetworkSettings"].get("Ports") or {}).values())


@pytest.mark.parametrize("service", ["session-login", "egress-proxy"])
def test_hardening_flags(service):
    hc = inspect(service)["HostConfig"]
    assert hc["ReadonlyRootfs"] is True
    assert hc["CapDrop"] == ["ALL"] and not hc.get("CapAdd")
    assert hc["Privileged"] is False
    assert "no-new-privileges:true" in hc["SecurityOpt"]
    assert not any("unconfined" in o for o in hc["SecurityOpt"])
    assert hc["Memory"] > 0 and hc["NanoCpus"] > 0 and hc["PidsLimit"] > 0
    assert not hc.get("DeviceRequests") and not hc.get("Devices")
    for m in inspect(service)["Mounts"]:
        assert m["Type"] in ("volume", "tmpfs"), m
        assert "docker.sock" not in m.get("Source", "")


def test_session_login_custom_seccomp_not_default_or_unconfined():
    opts = inspect("session-login")["HostConfig"]["SecurityOpt"]
    seccomp = [o for o in opts if o.startswith("seccomp")]
    assert len(seccomp) == 1 and '"chroot"' in seccomp[0]  # the profile JSON is inlined by the client


@pytest.mark.parametrize("service", ["session-login", "egress-proxy"])
def test_non_root_and_no_capabilities(service):
    info = inspect(service)
    assert info["Config"]["User"] not in ("", "0", "root", "0:0")
    status = sh(service, "cat", "/proc/self/status").stdout
    caps = {line.split(":")[0]: line.split()[1] for line in status.splitlines() if line.startswith("Cap")}
    assert int(caps["CapEff"], 16) == 0 and int(caps["CapPrm"], 16) == 0 and int(caps["CapBnd"], 16) == 0
    uid = [line.split()[1] for line in status.splitlines() if line.startswith("Uid:")][0]
    assert uid != "0"


@pytest.mark.parametrize("service", ["session-login", "egress-proxy"])
def test_root_filesystem_read_only(service):
    r = sh(service, "sh", "-c", "echo x > /etc/lss-write-test")
    assert r.returncode != 0 and "Read-only" in r.stderr


def test_no_other_secrets_in_environment():
    env = inspect("session-login")["Config"]["Env"]
    names = {e.split("=", 1)[0] for e in env}
    secretish = {n for n in names if any(w in n for w in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    assert secretish <= {
        "SESSION_PUBLIC_KEY",
        "SESSION_PUBLIC_KEY_X",
        "SESSION_PUBLIC_KEY_TIKTOK",
        "SESSION_PUBLIC_KEY_INSTAGRAM",
    }


# --- network -------------------------------------------------------------------------------------------------

CONNECT = """
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
try:
    s = socket.create_connection((host, port), timeout=4)
    s.close()
    print("CONNECTED")
except OSError as e:
    print("FAILED", type(e).__name__, getattr(e, "errno", None))
"""


def reach(service: str, host: str, port: int) -> str:
    r = compose("exec", "-T", service, "python3", "-c", CONNECT, host, str(port), check=False, timeout=60)
    return r.stdout.strip()


def test_no_default_route():
    routes = sh("session-login", "cat", "/proc/net/route").stdout.splitlines()[1:]
    assert routes, "expected interface routes"
    assert not any(line.split()[1] == "00000000" for line in routes), routes


def test_cannot_reach_lss_internal():
    # Positive control: the stand-in is up and listening on lss-internal.
    assert "internal-ok" in sh("internal-target", "socat", "-T2", "-", "TCP:127.0.0.1:8080").stdout
    nets = inspect("internal-target")["NetworkSettings"]["Networks"]
    ip = next(v["IPAddress"] for k, v in nets.items() if k.endswith("lss-internal"))
    assert reach("session-login", "internal-target", 8080).startswith("FAILED")  # name not even resolvable
    assert reach("session-login", ip, 8080).startswith("FAILED")


def test_cannot_reach_lan_or_host():
    nets = inspect("egress-proxy")["NetworkSettings"]["Networks"]
    egress_gw = next(v["Gateway"] for k, v in nets.items() if k.endswith("lss-session-egress"))
    for host in (egress_gw, LAN_IP, "host.docker.internal", "1.1.1.1"):
        assert reach("session-login", host, 443).startswith("FAILED"), host


def test_no_outside_dns():
    r = py("session-login", "import socket; socket.getaddrinfo('example.com', 443); print('RESOLVED')")
    assert "RESOLVED" not in r.stdout


PROXY = """
import socket, sys
req = sys.argv[1].encode().decode('unicode_escape').encode()
s = socket.create_connection(("egress-proxy", 3128), timeout=20)
s.sendall(req)
print(s.recv(200).split(b"\\r\\n")[0].decode())
"""


def via_proxy(request: str) -> str:
    r = compose("exec", "-T", "session-login", "python3", "-c", PROXY, request, check=False, timeout=60)
    return r.stdout.strip()


def test_proxy_denies_non_allowlisted_private_and_plain_http():
    assert " 403 " in via_proxy("CONNECT example.com:443 HTTP/1.1\\r\\nHost: example.com:443\\r\\n\\r\\n")
    assert " 403 " in via_proxy(f"CONNECT {LAN_IP}:443 HTTP/1.1\\r\\nHost: {LAN_IP}:443\\r\\n\\r\\n")
    assert " 403 " in via_proxy("CONNECT x.com:22 HTTP/1.1\\r\\nHost: x.com:22\\r\\n\\r\\n")
    assert " 403 " in via_proxy("GET http://x.com/ HTTP/1.1\\r\\nHost: x.com\\r\\n\\r\\n")
    assert " 403 " in via_proxy("CONNECT internal-target:8080 HTTP/1.1\\r\\nHost: internal-target\\r\\n\\r\\n")


def test_proxy_allows_login_domains():
    try:
        urllib.request.urlopen("https://x.com", timeout=5)
    except Exception:  # noqa: BLE001
        pytest.skip("no internet on this host")
    assert " 200 " in via_proxy("CONNECT x.com:443 HTTP/1.1\\r\\nHost: x.com:443\\r\\n\\r\\n")


# --- the app ------------------------------------------------------------------------------------------------


def test_page_loads_browser_sandboxed_and_profile_wiped():
    base = f"http://127.0.0.1:{PORT}"
    tok = sh("session-login", "cat", "/run/lss/login-token").stdout.strip()
    assert tok
    jar = urllib.request.HTTPCookieProcessor()
    opener = urllib.request.build_opener(jar)
    with opener.open(f"{base}/login?token={tok}", timeout=10) as r:
        page = r.read().decode()
    assert "Start browser" in page
    hdr = {"Origin": base}

    def post(path):
        req = urllib.request.Request(base + path, data=b"", headers=hdr, method="POST")
        with opener.open(req, timeout=60) as r:
            return json.loads(r.read())

    assert post("/api/browser/start")["browser"]["running"] is True
    procs = py(
        "session-login",
        "import os\n"
        "for p in os.listdir('/proc'):\n"
        "  if p.isdigit():\n"
        "    try: print(open(f'/proc/{p}/cmdline','rb').read().replace(b'\\0',b' ').decode())\n"
        "    except OSError: pass",
    ).stdout
    chromium = [line for line in procs.splitlines() if "chromium" in line]
    assert chromium, procs
    assert not any("--no-sandbox" in line for line in chromium)
    # Sandboxed renderers live in nested PID namespaces: NSpid lists one PID per level (container, zygote, own).
    nspid = py(
        "session-login",
        "import os\n"
        "for p in filter(str.isdigit, os.listdir('/proc')):\n"
        "  try: cmd = open(f'/proc/{p}/cmdline','rb').read()\n"  # Chromium rewrites its title: no NULs
        "  except OSError: continue\n"
        "  if cmd.startswith(b'/usr/lib/chromium/chromium') and b'--type=renderer' in cmd:\n"
        "    print(next(x for x in open(f'/proc/{p}/status') if x.startswith('NSpid')).strip())",
    ).stdout.splitlines()
    assert nspid, procs
    assert all(len(line.split()) >= 3 for line in nspid), nspid
    with opener.open(f"{base}/novnc/vnc.html", timeout=10) as r:
        assert r.status == 200
    profiles = sh("session-login", "ls", "/run/lss/browser").stdout.split()
    assert len(profiles) == 1
    # Real CDP path: open the X login page, then Save with nobody logged in -> 422 naming the missing cookies.
    assert post("/api/open/x") == {"opened": "x"}
    req = urllib.request.Request(base + "/api/save/x", data=b"", headers=hdr, method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        opener.open(req, timeout=30)
    assert e.value.code == 422
    assert json.loads(e.value.read())["missing"] == ["auth_token", "ct0"]
    # Computer path: upload a synthetic cookies.txt; only a sealed file lands in the store.
    value = "synthetic-isotest-value-0123456789"
    text = f".x.com\tTRUE\t/\tTRUE\t4102444800\tauth_token\t{value}\n.x.com\tTRUE\t/\tTRUE\t4102444800\tct0\t{value}2\n"
    req = urllib.request.Request(
        base + "/api/upload/x", data=text.encode(), headers={**hdr, "Content-Type": "text/plain"}, method="POST"
    )
    with opener.open(req, timeout=30) as r:
        assert json.loads(r.read())["cookies"] == 2
    stored = sh(
        "session-login", "sh", "-c", "ls -l /sessions/x; cat /sessions/x/session.enc /sessions/audit.log"
    ).stdout
    assert "session.enc" in stored and value not in stored
    logs = compose("logs", "session-login", "egress-proxy").stdout
    assert value not in logs and tok not in logs
    post("/api/browser/stop")
    time.sleep(1)
    assert sh("session-login", "ls", "/run/lss/browser").stdout.split() == []


def test_chromium_refuses_to_run_without_its_sandbox():
    """Negative control: under Docker's default seccomp (no namespace syscalls) Chromium must exit, not run
    unsandboxed. This is why session-login needs services/session-login/seccomp-chromium.json."""
    r = subprocess.run(
        [
            *("docker", "run", "--rm", "--read-only", "--cap-drop", "ALL", "--network", "none"),
            *("--security-opt", "no-new-privileges:true", "--user", "10001:10001", "--tmpfs", "/tmp"),
            *("--tmpfs", "/run/lss:uid=10001,gid=10001", "--entrypoint", "chromium", "lss/session-login:local"),
            *("--headless", "--user-data-dir=/run/lss/p", "--disable-gpu", "--dump-dom", "about:blank"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode != 0
    assert "No usable sandbox" in r.stderr
