"""Authentication in front of every request, in addition to Cloudflare Access (docs/mcp.md).

Two modes, at least one of which must be configured (the gateway refuses to start otherwise):
  access  the `Cf-Access-Jwt-Assertion` header Cloudflare Access adds: RS256 signature, `aud`, `iss`, `exp`
          and an allowlist of emails (required, so a too-broad Access policy alone does not open the server)
  bearer  a long static token (README §6.1 fallback), for local clients; off unless MCP_BEARER_TOKEN is set
"""

from __future__ import annotations

import hmac
import json
import sys
from collections.abc import Mapping

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from lss.mcp_gateway.media import PREFIX
from lss.sessions.access import AccessError, AccessVerifier

MIN_BEARER_LEN = 32
HEALTH_PATH = "/health"


class ConfigError(Exception):
    pass


class Authenticator:
    def __init__(self, access: AccessVerifier | None = None, bearer_token: str | None = None):
        if bearer_token and len(bearer_token) < MIN_BEARER_LEN:
            raise ConfigError(f"MCP_BEARER_TOKEN must be at least {MIN_BEARER_LEN} characters")
        if access is None and not bearer_token:
            raise ConfigError("no authentication configured: set the Cloudflare Access variables or MCP_BEARER_TOKEN")
        self.access, self.bearer = access, bearer_token or None

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Authenticator:
        team = env.get("ACCESS_TEAM_DOMAIN", "").strip()
        aud = env.get("MCP_ACCESS_AUD", "").strip()
        emails = [e for e in env.get("MCP_ALLOWED_EMAILS", "").split(",") if e.strip()]
        access = None
        # MCP_* switch Access on: ACCESS_TEAM_DOMAIN alone may be there for session-login.
        if aud or emails:
            if not (team and aud and emails):
                raise ConfigError("Access mode needs ACCESS_TEAM_DOMAIN, MCP_ACCESS_AUD and MCP_ALLOWED_EMAILS")
            access = AccessVerifier(team, aud, allowed_emails=emails, proxy=env.get("LSS_EGRESS_PROXY") or None)
        return cls(access, env.get("MCP_BEARER_TOKEN", "").strip())

    @property
    def modes(self) -> list[str]:
        return [m for m, on in (("access", self.access), ("bearer", self.bearer)) if on]

    def check(self, headers: Headers) -> str | None:
        """None when the request may pass, else why not (for the log, never for the client)."""
        if self.bearer:
            scheme, _, value = headers.get("authorization", "").partition(" ")
            if scheme.lower() == "bearer" and hmac.compare_digest(value.strip().encode(), self.bearer.encode()):
                return None
        if self.access is None:
            return "bad or missing bearer token"
        try:
            self.access.verify(headers.get("cf-access-jwt-assertion"))
        except AccessError as e:
            return str(e)
        return None


class AuthMiddleware:
    """Pure ASGI, so it covers every path and method of the app behind it, streaming included.

    `media` serves /m/... and checks the signature of each link itself (media.py)."""

    def __init__(self, app: ASGIApp, auth: Authenticator, media: ASGIApp | None = None):
        self.app, self.auth, self.media = app, auth, media

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            return  # no websocket endpoint: the connection is never accepted
        if scope["path"] == HEALTH_PATH and scope["method"] == "GET":
            await _reply(send, 200, {"status": "ok"})
            return
        if self.media and scope["path"].startswith(PREFIX):
            await self.media(scope, receive, send)
            return
        # JWKS refresh can block, so the check runs off the event loop.
        reason = await run_in_threadpool(self.auth.check, Headers(scope=scope))
        if reason:
            print(f"mcp-gateway: rejected {scope['method']}: {reason}", file=sys.stderr)
            await _reply(send, 401, {"error": "unauthorized"}, [(b"www-authenticate", b"Bearer")])
            return
        await self.app(scope, receive, send)


async def _reply(send: Send, status: int, payload: dict, extra: list | None = None) -> None:
    data = json.dumps(payload).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode()), *(extra or [])]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": data})
