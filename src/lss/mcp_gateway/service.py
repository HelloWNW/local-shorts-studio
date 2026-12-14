"""mcp-gateway service (README §4, §6): MCP over Streamable HTTP at /mcp, port 8096. Setup: docs/mcp.md.

    python -m lss.mcp_gateway.service [--host 0.0.0.0] [--port 8096]

Environment: LSS_ORCHESTRATOR_URL, LSS_MCP_PUBLIC_HOST (the public hostname, for the Host/Origin check),
and the authentication variables of auth.py. GET /health is the only path that needs no authentication.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping

from mcp.server.transport_security import TransportSecuritySettings
from starlette.types import ASGIApp

from lss.mcp_gateway.auth import Authenticator, AuthMiddleware, ConfigError
from lss.mcp_gateway.server import Call, build_server, orchestrator_client

MAX_BODY = 64 * 1024
INTERNAL_HOSTS = ("mcp-gateway:*", "localhost:*", "127.0.0.1:*")


def transport_security(public_host: str | None) -> TransportSecuritySettings:
    hosts = list(INTERNAL_HOSTS)
    origins = [f"http://{h}" for h in INTERNAL_HOSTS] + ["https://claude.ai"]
    if public_host:
        hosts += [public_host, f"{public_host}:443"]
        origins.append(f"https://{public_host}")
    return TransportSecuritySettings(allowed_hosts=hosts, allowed_origins=origins)


def build_app(auth: Authenticator, call: Call, public_host: str | None = None) -> ASGIApp:
    # Stateless + JSON: no sessions to lose on a restart, and nothing long-lived through the tunnel.
    app = build_server(call).streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=MAX_BODY,
        transport_security=transport_security(public_host),
    )
    return AuthMiddleware(app, auth)


def from_env(env: Mapping[str, str]) -> ASGIApp:
    call = orchestrator_client(env.get("LSS_ORCHESTRATOR_URL") or "http://orchestrator:8095")
    return build_app(Authenticator.from_env(env), call, env.get("LSS_MCP_PUBLIC_HOST", "").strip() or None)


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    p = argparse.ArgumentParser(prog="python -m lss.mcp_gateway.service", description="lss MCP gateway")
    p.add_argument("--host", default=os.environ.get("LSS_MCP_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("LSS_MCP_PORT", "8096")))
    args = p.parse_args(argv)
    try:
        app = from_env(os.environ)
    except (ConfigError, ValueError) as e:
        print(f"mcp-gateway: {e}", file=sys.stderr)
        return 2
    print(f"mcp-gateway: listening on {args.port}, auth: {', '.join(app.auth.modes)}", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, server_header=False, limit_concurrency=32)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
