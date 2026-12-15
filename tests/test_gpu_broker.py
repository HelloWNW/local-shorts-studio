"""GPU broker: admission, queue, expiry, eviction and unknown usage, with a fake nvidia-smi and fake services."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from lss.cli import main
from lss.config import Config
from lss.gpu import BrokerClient, BrokerError, lease
from lss.gpu.broker import Broker, LeaseError, Sample, parse_smi, post_unload
from lss.gpu.forward import make_forwarder
from lss.gpu.server import make_server

A, B = "GPU-00000000-0000-0000-0000-00000000000a", "GPU-00000000-0000-0000-0000-00000000000b"


def make_config(**broker) -> Config:
    base = yaml.safe_load((Path(__file__).resolve().parents[1] / "config/config.example.yaml").read_text())
    return Config.model_validate(
        {
            "models": base["models"],
            "gpus": {"gpu1": {"uuid": A, "slot": "llm-a"}, "gpu2": {"uuid": B, "slot": "llm-b"}},
            "placement": {"text_llm": ["gpu1"], "vlm": ["gpu2"], "asr": ["gpu2", "cpu"]},
            "broker": {"reserve_mb": 1000, **broker},
        }
    )


class World:
    """Fake GPUs, resident services and clock."""

    def __init__(self, cfg: Config | None = None):
        self.used = {A: 0, B: 0}
        self.holds: dict[str, tuple[str, int]] = {}  # unload url -> (gpu uuid, MB it frees)
        self.unloaded: list[str] = []
        self.answer = "ok"
        self.now = 1000.0
        self.broker = Broker(
            cfg or make_config(),
            smi=lambda: {u: Sample(12000, m) for u, m in self.used.items()},
            unload=self.unload,
            clock=lambda: self.now,
            sleep=lambda s: None,
        )

    def unload(self, url: str, body: dict | None) -> str:
        self.unloaded.append(url)
        if self.answer == "ok" and url in self.holds:
            uuid, mb = self.holds.pop(url)
            self.used[uuid] -= mb
        return self.answer

    def ask(self, vram: int, gpu: str = "gpu1", wait: bool = True, **more) -> dict:
        self.now += 1
        body = {"gpu": gpu, "vram_mb": vram, "owner": "t", "purpose": "p", "wait": wait, "ttl_sec": 60, **more}
        return self.broker.request(body)

    def resident(self, name: str, mb: int, gpu: str = "gpu1", **more) -> dict:
        url = f"http://llm-a:8080/{name}"
        got = self.ask(mb, gpu, unload_url=url, ttl_sec=0, **more)
        uuid = self.broker.cfg.gpus[gpu].uuid
        self.used[uuid] += mb
        self.holds[url] = (uuid, mb)
        return got


def test_grant_and_refuse():
    w = World()
    got = w.ask(8000)
    assert (got["state"], got["gpu"], got["uuid"]) == ("active", "gpu1", A)
    with pytest.raises(LeaseError) as e:
        w.ask(4000, wait=False)  # 12000 - 1000 reserve - 8000 leaves 3000
    assert e.value.status == 409
    assert w.broker.status()["queue"] == []
    with pytest.raises(LeaseError) as e:
        w.ask(11500)
    assert e.value.status == 422


def test_any_takes_the_next_gpu_and_respects_order_and_reserve():
    w = World(make_config(any_order=["gpu2", "gpu1"], gpu_reserve_mb={"gpu2": 4000}))
    assert w.ask(7000, "any")["gpu"] == "gpu2"
    assert w.ask(7000, "any")["gpu"] == "gpu1"
    assert w.ask(5000, "any")["state"] == "queued"


def test_queue_is_fifo_with_priority_and_a_big_request_is_not_starved():
    w = World()
    held = w.ask(9000)
    big, small = w.ask(8000), w.ask(1000)
    urgent = w.ask(9500, priority=5)
    assert [big["state"], small["state"]] == ["queued", "queued"]  # small would fit, but waits behind big
    assert urgent["position"] == 1
    w.broker.release(held["id"])
    assert w.broker.get(urgent["id"])["state"] == "active"
    w.broker.release(urgent["id"])
    assert w.broker.get(big["id"])["state"] == "active"
    assert w.broker.get(small["id"])["state"] == "active"


def test_expiry_frees_and_heartbeat_keeps():
    w = World()
    held = w.ask(9000)
    w.now += 50
    w.broker.heartbeat(held["id"])
    w.now += 50
    waiting = w.ask(9000)
    assert waiting["state"] == "queued"
    w.now += 11
    w.broker.schedule()
    assert w.broker.get(waiting["id"])["state"] == "active"
    with pytest.raises(LeaseError) as e:
        w.broker.heartbeat(held["id"])
    assert e.value.status == 404


def test_abandoned_queue_entry_expires():
    w = World()
    w.ask(9000, ttl_sec=600)
    gone = w.ask(9000, ttl_sec=10)
    w.now += 11
    w.broker.expire()
    with pytest.raises(LeaseError):
        w.broker.get(gone["id"])


def test_evicts_the_least_recently_used_resident_only_as_needed():
    w = World()
    old, new = w.resident("old", 4000), w.resident("new", 4000)
    got = w.ask(6000)
    assert got["state"] == "active"
    assert w.unloaded == ["http://llm-a:8080/old"]
    with pytest.raises(LeaseError):
        w.broker.get(old["id"])
    assert w.broker.get(new["id"])["state"] == "active"


def test_heartbeat_marks_a_resident_as_used_or_busy():
    w = World()
    first, _ = w.resident("first", 5000), w.resident("second", 5000)
    w.now += 5
    w.broker.heartbeat(first["id"], {"used": True})
    w.ask(3000)
    assert w.unloaded == ["http://llm-a:8080/second"]
    w.broker.heartbeat(first["id"], {"busy": True})
    assert w.ask(5000)["state"] == "queued"
    assert len(w.unloaded) == 1


def test_a_resident_may_start_busy_and_is_not_evicted_before_its_first_heartbeat():
    w = World()
    held = w.ask(6000)
    waiting = w.resident("preview", 4000, busy=True, priority=100)  # granted, model not loaded yet
    assert waiting["busy"] and waiting["state"] == "active"
    assert w.ask(6000)["state"] == "queued"  # the request behind it waits instead of evicting it
    assert w.unloaded == []
    assert not w.ask(100, busy=True)["busy"]  # only a resident can be busy
    w.broker.release(held["id"])
    w.broker.heartbeat(waiting["id"], {"busy": False})


def test_no_eviction_when_it_would_not_help():
    w = World()
    w.resident("small", 2000)
    w.ask(8000, ttl_sec=600)
    assert w.ask(5000)["state"] == "queued"
    assert w.unloaded == []


def test_refused_unload_keeps_the_lease():
    w = World()
    held = w.resident("stuck", 9000)
    w.answer = "refused"
    assert w.ask(6000)["state"] == "queued"
    assert w.unloaded == ["http://llm-a:8080/stuck"]  # asked once per pass, not in a loop
    assert w.broker.get(held["id"])["state"] == "active"


def test_unknown_usage_is_flagged_and_not_handed_out():
    w = World()
    w.used[A] = 6000
    w.broker.sample()
    gpu = w.broker.status()["gpus"]["gpu1"]
    assert gpu["unknown_usage"] and gpu["unknown_mb"] == 6000 and gpu["free_mb"] == 5000
    assert w.ask(6000)["state"] == "queued"


def test_nvidia_smi_failure_is_reported():
    def broken():
        raise RuntimeError("no driver")

    broker = Broker(make_config(), smi=broken)
    assert "no driver" in broker.status()["smi_error"]
    with pytest.raises(LeaseError) as e:
        broker.request({"vram_mb": 1, "owner": "o", "purpose": "p"})
    assert e.value.status == 503


def test_state_survives_a_restart(tmp_path: Path):
    smi = lambda: {A: Sample(12000, 0), B: Sample(12000, 0)}  # noqa: E731
    db = str(tmp_path / "leases.db")
    body = {"gpu": "gpu1", "vram_mb": 9000, "owner": "o", "purpose": "p"}
    first = Broker(make_config(), db, smi=smi).request(body)
    assert Broker(make_config(), db, smi=smi).get(first["id"])["state"] == "active"


@pytest.mark.parametrize(
    "bad",
    [
        {"vram_mb": 0},
        {"vram_mb": "1"},
        {"owner": ""},
        {"gpu": "gpu9"},
        {"ttl_sec": 0},
        {"unload_url": "http://elsewhere.example/x"},
        {"unload_url": "file:///etc/passwd"},
    ],
)
def test_bad_requests(bad):
    with pytest.raises(LeaseError) as e:
        World().broker.request({"vram_mb": 10, "owner": "o", "purpose": "p", **bad})
    assert e.value.status == 400


def test_parse_smi_and_config_checks():
    assert parse_smi(f"{A}, 12288, 345\nnoise\n") == {A: Sample(12288, 345)}
    assert parse_smi(f"{A}, 12288, 345, 40\n{B}, 1, 2, [N/A]\n") == {A: Sample(12288, 345, 40), B: Sample(1, 2)}
    with pytest.raises(ValueError, match="unknown GPU"):
        make_config(any_order=["gpu9"])


def serve(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_post_unload_outcomes():
    class Service(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            code = {"ok": 200, "gone": 400, "fail": 500}[body.get("case", "ok")]
            text = b"model is not running" if code == 400 else b"{}"
            self.send_response(code)
            self.send_header("Content-Length", str(len(text)))
            self.end_headers()
            self.wfile.write(text)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    url = serve(server)
    assert post_unload(url, None) == "ok"
    assert post_unload(url, {"case": "gone"}) == "ok"
    assert post_unload(url, {"case": "fail"}) == "refused"
    server.shutdown()
    server.server_close()
    assert post_unload(url, None) == "gone"


@pytest.fixture
def served(monkeypatch):
    w = World()
    server = make_server(w.broker, "127.0.0.1", 0)
    url = serve(server)
    monkeypatch.setenv("LSS_GPU_BROKER_URL", url)
    yield w, url
    server.shutdown()
    server.server_close()


def test_lease_context_queues_heartbeats_and_releases(served):
    w, url = served
    with lease(vram_mb=9000, owner="o", purpose="p") as first:
        assert first.env() == {"CUDA_VISIBLE_DEVICES": A, "LSS_GPU_UUID": A}
        with pytest.raises(BrokerError, match="queue position"):
            BrokerClient().acquire(vram_mb=12000 - 1000, owner="o", purpose="p", gpu="gpu1", timeout=0, poll=0.01)
        assert w.broker.status()["queue"] == []  # giving up leaves the queue
    assert w.broker.status()["gpus"]["gpu1"]["leases"] == []
    with pytest.raises(BrokerError) as e:
        BrokerClient(url).heartbeat(first.id)
    assert e.value.status == 404


def test_cli_run_pins_the_gpu_and_releases_on_failure(served, tmp_path: Path, capfd):
    w, _ = served
    out = tmp_path / "env"
    code = f"import os,sys;open({str(out)!r},'w').write(os.environ['LSS_GPU_UUID']);sys.exit(3)"
    assert main(["gpu", "run", "--vram", "100", "--purpose", "p", "--", sys.executable, "-c", code]) == 3
    assert out.read_text() == A
    assert w.broker.status()["gpus"]["gpu1"]["leases"] == []


def test_cli_acquire_status_release(served, capsys):
    w, _ = served
    args = ["--vram", "100", "--purpose", "resident", "--owner", "me", "--ttl", "0"]
    assert main(["gpu", "acquire", *args, "--unload-url", "http://tts:8093/unload"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert main(["gpu", "status"]) == 0
    text = capsys.readouterr().out
    assert "me: resident (100 MB resident" in text and "until evicted" in text
    assert main(["gpu", "release", got["id"][:8]]) == 0
    assert w.broker.status()["gpus"]["gpu1"]["leases"] == []


def test_web_pages_are_refused(served):
    import urllib.error
    import urllib.request

    _, url = served
    for headers, code in (({"Origin": "http://evil.example"}, 403), ({"Content-Type": "text/plain"}, 415)):
        req = urllib.request.Request(url + "/leases", data=b"{}", headers=headers, method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == code


def test_compose_service_is_hardened():
    root = Path(__file__).resolve().parents[1]
    services = yaml.safe_load((root / "compose/compose.yaml").read_text())["services"]
    svc, port = services["gpu-broker"], services["gpu-broker-port"]
    assert all(s["read_only"] and s["cap_drop"] == ["ALL"] for s in (svc, port))
    assert svc["networks"] == ["lss-internal"] and "ports" not in svc
    assert port["ports"] == ["127.0.0.1:${LSS_GPU_BROKER_PORT:-18098}:8098"]
    assert svc["environment"]["NVIDIA_DRIVER_CAPABILITIES"] == "utility"


def test_forwarder_reaches_the_broker(served):
    _, url = served
    forwarder = make_forwarder(("127.0.0.1", 0), ("127.0.0.1", int(url.rsplit(":", 1)[1])))
    assert "gpus" in BrokerClient(serve(forwarder)).status()
    forwarder.shutdown()
    forwarder.server_close()


def test_adopt_registers_memory_already_in_use():
    w = World()
    w.used[A] = 10500
    w.broker.sample()
    got = w.ask(10500, adopt=True, unload_url="http://llm-a:8080/x", ttl_sec=0)
    assert got["state"] == "active"
    assert not w.broker.status()["gpus"]["gpu1"]["unknown_usage"]
    with pytest.raises(LeaseError) as e:
        w.ask(1000, adopt=True)
    assert e.value.status == 409


def test_cli_busy(served, capsys):
    w, _ = served
    got = w.resident("m", 100)
    for extra, busy in (([], True), (["--off"], False)):
        assert main(["gpu", "busy", got["id"][:8], *extra]) == 0
        assert w.broker.get(got["id"])["busy"] is busy


@pytest.mark.parametrize(("used", "kept"), [(0, []), (6200, ["new"]), (9800, ["new", "old"])])
def test_restart_drops_residents_that_are_not_loaded(tmp_path: Path, used, kept):
    db, memory = str(tmp_path / "leases.db"), {"mb": 0}
    now = {"t": 0.0}

    def start() -> Broker:
        smi = lambda: {A: Sample(12000, memory["mb"]), B: Sample(12000, 0)}  # noqa: E731
        return Broker(make_config(), db, smi=smi, clock=lambda: now["t"])

    broker = start()
    for owner, mb in (("old", 4000), ("new", 6000)):
        now["t"] += 1
        broker.request(
            {
                "gpu": "gpu1",
                "vram_mb": mb,
                "owner": owner,
                "purpose": "p",
                "ttl_sec": 0,
                "unload_url": "http://tts:8093/unload",
            }
        )
    memory["mb"] = used
    leases = start().status()["gpus"]["gpu1"]["leases"]
    assert sorted(r["owner"] for r in leases) == kept


def test_restart_waits_for_a_reading_before_dropping(tmp_path: Path):
    db = str(tmp_path / "leases.db")
    good = lambda: {A: Sample(12000, 0), B: Sample(12000, 0)}  # noqa: E731
    Broker(make_config(), db, smi=good).request(
        {"gpu": "gpu1", "vram_mb": 4000, "owner": "o", "purpose": "p", "unload_url": "http://tts:8093/u"}
    )
    readings = iter([{}, good()])
    broker = Broker(make_config(), db, smi=lambda: next(readings))
    assert broker.status()["gpus"]["gpu1"]["leases"]
    broker.sample()
    assert broker.status()["gpus"]["gpu1"]["leases"] == []
