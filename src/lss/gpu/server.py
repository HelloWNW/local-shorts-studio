"""HTTP API of the GPU broker on port 8098 (`python -m lss.gpu.server`). Routes: docs/gpu-broker.md.

There is no authentication: it listens on the internal network, and on the host only via a loopback port.
Requests from web pages are refused (any `Origin` header, or a body that is not declared JSON).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from lss.config import load_config
from lss.gpu.broker import Broker, LeaseError

PORT = 8098
MAX_BODY = 64 * 1024
TICK_SEC = 5.0


def make_server(broker: Broker, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # one line per change; reads are too chatty
            if self.command != "GET":
                sys.stderr.write(f"gpu-broker: {fmt % args}\n")

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise LeaseError(413, "request too large")
            if not length:
                return {}
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                raise LeaseError(415, "send application/json")
            try:
                body = json.loads(self.rfile.read(length))
            except ValueError as e:
                raise LeaseError(400, f"not JSON: {e}") from e
            if not isinstance(body, dict):
                raise LeaseError(400, "send a JSON object")
            return body

        def _handle(self) -> None:
            parts = [p for p in self.path.split("?")[0].split("/") if p]
            route = (self.command, len(parts), parts[0] if parts else "")
            try:
                if self.headers.get("Origin"):
                    raise LeaseError(403, "not for web pages")
                if route == ("GET", 1, "health"):
                    return self._send(200 if broker.sampled_at else 503, {"ok": broker.sampled_at is not None})
                if route == ("GET", 1, "status"):
                    return self._send(200, broker.status())
                if route == ("POST", 1, "leases"):
                    lease = broker.request(self._body())
                    return self._send(201 if lease["state"] == "active" else 202, lease)
                if route == ("GET", 2, "leases"):
                    return self._send(200, broker.get(parts[1]))
                if route == ("DELETE", 2, "leases"):
                    broker.release(parts[1])
                    return self._send(200, {"released": True})
                if route == ("POST", 3, "leases") and parts[2] == "heartbeat":
                    return self._send(200, broker.heartbeat(parts[1], self._body()))
                return self._send(404, {"error": "not found"})
            except LeaseError as e:
                return self._send(e.status, {"error": str(e)})

        do_GET = do_POST = do_DELETE = _handle

    return ThreadingHTTPServer((host, port), Handler)


def run_ticks(broker: Broker, stop: threading.Event, every: float = TICK_SEC) -> None:
    """Periodic truth check: read nvidia-smi, drop expired leases, grant what now fits."""
    while not stop.wait(every):
        try:
            broker.sample()
            broker.schedule()
        except Exception as e:  # the loop must survive
            print(f"gpu-broker: tick failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def main() -> None:
    cfg = load_config(os.environ.get("LSS_CONFIG", "/config/config.yaml"))
    broker = Broker(cfg, os.environ.get("LSS_BROKER_DB", "/var/lib/lss-broker/leases.db"))
    threading.Thread(target=run_ticks, args=(broker, threading.Event()), daemon=True).start()
    server = make_server(broker, "0.0.0.0", int(os.environ.get("LSS_BROKER_PORT", PORT)))
    print(f"gpu-broker: listening on {server.server_address[1]}, {len(cfg.gpus)} GPU(s)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
