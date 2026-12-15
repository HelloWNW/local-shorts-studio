"""The voice preview's turn on the tts model: after the request in progress, before the job lines that wait."""

import http.client
import json
import threading
import time
from http.server import ThreadingHTTPServer

from lss.config import TtsVoice
from lss.tts.client import TtsClient
from lss.tts.engine import Reply, TurnLock
from lss.tts.service import TtsService, make_handler


def wait_until(check, timeout=5.0):
    end = time.monotonic() + timeout
    while not check():
        if time.monotonic() > end:
            raise AssertionError("timed out")
        time.sleep(0.005)


def test_an_urgent_waiter_goes_before_ordinary_ones_but_never_interrupts():
    lock, order = TurnLock(), []
    running = threading.Event()
    done = threading.Event()

    def holder():
        with lock.turn():
            running.set()
            done.wait(5)  # the line in progress
            order.append("running")

    def worker(name, urgent):
        with lock.turn(urgent=urgent):
            order.append(name)

    t0 = threading.Thread(target=holder)
    t0.start()
    running.wait(5)
    lines = [threading.Thread(target=worker, args=(f"line{i}", False)) for i in range(3)]
    for t in lines:
        t.start()
    time.sleep(0.05)  # the job lines wait first
    preview = threading.Thread(target=worker, args=("preview", True))
    preview.start()
    wait_until(lambda: lock.urgent_waiting == 1)
    assert order == []  # the running request was not stopped
    done.set()
    for t in (t0, preview, *lines):
        t.join(5)
    assert order[:2] == ["running", "preview"]
    assert sorted(order[2:]) == ["line0", "line1", "line2"]


def test_a_free_lock_is_taken_at_once_and_non_blocking_respects_urgent_waiters():
    lock = TurnLock()
    with lock.turn(urgent=True):
        assert lock.locked()
        assert not lock.acquire(blocking=False)
    assert not lock.locked()
    assert lock.acquire(blocking=False)
    lock.release()


class FakeEngine:
    def __init__(self):
        self.calls = []

    def request(self, path, body, *, urgent=False):
        self.calls.append((path, urgent))
        return Reply(200, b"RIFF", "audio/wav", "gpu0")


def test_the_priority_header_reaches_the_engine_and_the_client_sends_it():
    engine = FakeEngine()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(TtsService(engine)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}"
        voice = TtsVoice(voice_caption="v")
        TtsClient(url).speech("hi", voice)
        TtsClient(url).speech("hi", voice, preview=True)
        conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
        conn.request("POST", "/v1/audio/speech", json.dumps({"input": "x"}), {"X-LSS-Priority": "high"})
        assert conn.getresponse().status == 200
    finally:
        srv.shutdown()
        srv.server_close()
    assert [u for _, u in engine.calls] == [False, True, False]  # only "preview" counts
