"""Stand-in for `python -m irodori_openai_tts` in engine tests: behaves per device, chosen by FAKE_TTS_<env>.

FAKE_TTS_PLAN is JSON: {"<CUDA_VISIBLE_DEVICES or cpu>": "ok" | "exit" | "oom" | "crash" | "bug"}.
"""

import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer  # not HTTPServer: it looks up the host name, which can take seconds

mode = json.loads(os.environ["FAKE_TTS_PLAN"]).get(os.environ["CUDA_VISIBLE_DEVICES"] or "cpu", "ok")
if mode == "exit":
    sys.exit(3)


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, data, ctype="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Irodori-Seed", "7")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self._send(200, b"{}")

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if mode == "crash":
            os._exit(9)
        if mode == "oom":
            self._send(500, b'{"error": {"message": "CUDA out of memory. Tried to allocate"}}')
        elif mode == "bug":
            self._send(500, b'{"error": {"message": "index out of range"}}')
        else:
            env = {
                k: os.environ.get(k)
                for k in (
                    "IRODORI_MODEL_DEVICE",
                    "IRODORI_MODEL_PRECISION",
                    "IRODORI_HF_CHECKPOINT",
                    "LSS_TTS_API_KEY",
                )
            }
            self._send(200, json.dumps({"path": self.path, "body": body, "env": env}).encode())

    def log_message(self, *args):
        pass


TCPServer.allow_reuse_address = True
TCPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
