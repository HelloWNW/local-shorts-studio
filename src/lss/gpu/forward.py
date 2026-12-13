"""TCP forwarder that gives the host a loopback port to the broker (`python -m lss.gpu.forward`).

A port can't be published from an internal network, and any network that allows it also has a way out. So the
broker stays internal-only and this process, which holds nothing, takes the published port.
"""

from __future__ import annotations

import os
import socket
import socketserver
import threading


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while data := src.recv(65536):
            dst.sendall(data)
        dst.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def make_forwarder(listen: tuple[str, int], target: tuple[str, int]) -> socketserver.ThreadingTCPServer:
    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            try:
                upstream = socket.create_connection(target, timeout=10)
            except OSError:
                return
            with upstream:
                upstream.settimeout(None)
                back = threading.Thread(target=_pipe, args=(upstream, self.request), daemon=True)
                back.start()
                _pipe(self.request, upstream)
                back.join()

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = True

    return Server(listen, Handler)


def main() -> None:
    host, _, port = os.environ.get("LSS_FORWARD_TO", "gpu-broker:8098").partition(":")
    make_forwarder(("0.0.0.0", 8098), (host, int(port))).serve_forever()


if __name__ == "__main__":
    main()
