"""In-process fake of llama-server in router mode, for slot tests (no GPU, no network)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TIMINGS = {"prompt_n": 20, "prompt_per_second": 400.0, "predicted_n": 10, "predicted_per_second": 50.0}


def default_reply(body: dict) -> str:
    fmt = body.get("response_format") or {}
    if fmt.get("type") == "json_schema":
        return json.dumps({"title": "ok", "score": 7, "tags": ["a", "b"]})
    has_image = any(
        isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
        for m in body.get("messages", [])
    )
    return "A red square on a blue background." if has_image else "hello"


class FakeLlama:
    """Router-mode llama-server: /health, /models, /models/load, /models/unload, /v1/chat/completions.

    `models` maps model id -> status ("loaded" | "loading" | "unloaded"). A load stays "loading"
    for `load_polls` GET /models calls before it turns "loaded".
    """

    def __init__(self, models: list[str] | None = None, *, router: bool = True):
        self.models: dict[str, str] = {m: "unloaded" for m in (models or [])}
        self.router = router
        self.health_status = 200
        self.load_polls = 0
        self.fail_load: set[str] = set()
        self.reply: Callable[[dict], str] = default_reply
        self.requests: list[tuple[str, str, dict | None]] = []
        self._pending: dict[str, int] = {}
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.02,), daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def loaded(self) -> list[str]:
        return [m for m, s in self.models.items() if s == "loaded"]

    def calls(self, path: str) -> list[dict | None]:
        return [b for _, p, b in self.requests if p == path]

    def __enter__(self) -> FakeLlama:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _handler(self):
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep pytest output clean
                pass

            def _send(self, code: int, obj: dict) -> None:
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with fake._lock:
                    fake.requests.append(("GET", self.path, None))
                    if self.path == "/health":
                        return self._send(fake.health_status, {"status": "ok" if fake.health_status == 200 else "x"})
                    if self.path == "/models" and fake.router:
                        for m in list(fake._pending):
                            fake._pending[m] -= 1
                            if fake._pending[m] <= 0:
                                fake.models[m] = "loaded"
                                del fake._pending[m]
                        data = [{"id": m, "object": "model", "status": {"value": s}} for m, s in fake.models.items()]
                        return self._send(200, {"data": data})
                    return self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with fake._lock:
                    fake.requests.append(("POST", self.path, body))
                    model = body.get("model")
                    if self.path == "/models/load" and fake.router:
                        if model not in fake.models:
                            return self._send(400, {"error": {"message": f"model {model} not found"}})
                        if model in fake.fail_load:
                            fake.models[model] = "failed"
                            return self._send(500, {"error": {"message": "load failed"}})
                        if fake.load_polls:
                            fake.models[model] = "loading"
                            fake._pending[model] = fake.load_polls
                        else:
                            fake.models[model] = "loaded"
                        return self._send(200, {"success": True})
                    if self.path == "/models/unload" and fake.router:
                        if model not in fake.models:
                            return self._send(400, {"error": {"message": f"model {model} not found"}})
                        fake.models[model] = "unloaded"
                        return self._send(200, {"success": True})
                    if self.path == "/v1/chat/completions":
                        if fake.router and fake.models.get(model) != "loaded":
                            return self._send(400, {"error": {"message": f"model {model} is not loaded"}})
                        content = fake.reply(body)
                        return self._send(
                            200,
                            {
                                "model": model,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": content},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                                "timings": TIMINGS,
                            },
                        )
                    return self._send(404, {"error": {"message": "not found"}})

        return H


STRATA_MODEL = "qwen4-35b-a3b-compact"


class FakeStrata(FakeLlama):
    """Strata's server: one model, /v1/load + /v1/unload, API key on everything but /health, and no grammar.

    `replies` is a queue of replies for /v1/chat/completions: a string, or an (HTTP status, message) error.
    """

    def __init__(self, *, key: str = "k" * 24, loaded: bool = True):
        super().__init__([STRATA_MODEL])
        self.key = key
        self.replies: list[str | tuple[int, str]] = []
        if loaded:
            self.models[STRATA_MODEL] = "loaded"

    def _handler(self):
        fake, base = self, super()._handler()

        class H(base):
            def _authorized(self) -> bool:
                if self.headers.get("Authorization") == f"Bearer {fake.key}":
                    return True
                self._send(401, {"error": {"message": "missing or wrong API key"}})
                return False

            def do_GET(self):
                if self.path == "/health" or self._authorized():
                    super().do_GET()

            def do_POST(self):
                if not self._authorized():
                    return None
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                fake.requests.append(("POST", self.path, body))
                if body.get("model") not in (None, STRATA_MODEL):
                    return self._send(404, {"error": {"message": "model not found"}})
                if self.path in ("/v1/load", "/v1/unload"):
                    fake.models[STRATA_MODEL] = "loaded" if self.path == "/v1/load" else "unloaded"
                    return self._send(200, {"status": fake.models[STRATA_MODEL]})
                if self.path != "/v1/chat/completions":
                    return self._send(404, {"error": {"message": "not found"}})
                reply = fake.replies.pop(0) if fake.replies else default_reply(body)
                if isinstance(reply, tuple):
                    return self._send(reply[0], {"error": {"message": reply[1]}})
                choice = {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                return self._send(200, {"model": STRATA_MODEL, "choices": [choice], "timings": TIMINGS})

        return H
