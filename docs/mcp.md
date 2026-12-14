# MCP gateway: connect an AI client to your machine

`mcp-gateway` is the MCP endpoint of Local Shorts Studio (README §6): **Streamable HTTP at `/mcp`**, port 8096, never published on the host. It runs on your machine behind a Cloudflare Tunnel. Sign-in is OAuth at Cloudflare Access.

```
Claude (web, mobile, desktop, Code)
   │ HTTPS + OAuth
   ▼
Cloudflare Access (OAuth server, your identity only)
   │ tunnel; adds Cf-Access-Jwt-Assertion
   ▼
cloudflared-mcp ──► mcp-gateway (checks the JWT again) ──► orchestrator
```

## Tools

| Tool | What it does |
|---|---|
| `submit_job` | Queue a URL. Input as README §6.3; `rights_confirmed` must be `true`. Returns `job_id`, or `busy` with `retry_after_sec` |
| `get_status` | `status`, `stage`, `progress`, `message`, `eta_sec` |
| `get_result` | Title, subtitles, narration, commentary, credits. File paths are relative to the job folder |
| `cancel_job` | Stop a job and delete its files (marked destructive, so clients ask first) |
| `list_options` | Languages, limits, request schema, SFX tags |

There is no YouTube upload yet, and the gateway serves no files: the finished video stays in `data/jobs/<job_id>/out/final.mp4`.

## How authentication works

1. A client that calls `https://mcp.example.com/mcp` without a token gets `401` from Access, with a `WWW-Authenticate` header that points to its OAuth discovery metadata.
2. The client registers itself (dynamic client registration), you sign in to Access in a browser, and the client gets an opaque token (PKCE).
3. Access validates that token on each request and forwards a signed JWT to the origin.
4. The gateway verifies the JWT itself: RS256 signature (keys from `https://<team>.cloudflareaccess.com/cdn-cgi/access/certs`), `aud`, `iss`, `exp`, and your email in `MCP_ALLOWED_EMAILS`. The allowlist is required, so a too-broad Access policy alone does not open the server.

The gateway refuses to start without a complete authentication setup. `GET /health` is the only path that needs none.

## Cloudflare setup (dashboard)

Replace `mcp.example.com` and `your-team` with your own values. Use a hostname and a tunnel of its own, separate from the login page of `session-login`.

1. **Tunnel.** Zero Trust → Networks → Tunnels → create a `cloudflared` tunnel. Copy the token into `.env` as `CLOUDFLARE_TUNNEL_TOKEN`. Add a public hostname `mcp.example.com` with service `http://mcp-gateway:8096`.
2. **Access application.** Zero Trust → Access controls → Applications → add a **self-hosted** application for `mcp.example.com` (the whole host, no path).
   - Policy: *Allow*, *Include → Emails* → your address only.
   - Login method: only the identity provider you use (for example GitHub, with a passkey on the account).
3. **Managed OAuth.** Edit the application → **Advanced settings** → turn on **Managed OAuth**, then:
   - **Allowed redirect URIs:** `https://claude.ai/api/mcp/auth_callback`
   - **Allow localhost clients** and **Allow loopback clients:** on only if you use Claude Code or another local client
   - **Access token lifetime:** 15 minutes. **Grant session duration:** 1 to 2 weeks (how often you sign in again)
4. **AUD tag.** Copy the application's *Application Audience (AUD) Tag*.
5. **Protect with Access.** In the tunnel's public hostname, under its additional settings, require Access for this application, so `cloudflared` drops requests without a valid token.
6. **Bot protection.** Claude connects from Anthropic's servers. If Bot Fight Mode or a WAF challenge is on for the zone, exempt this hostname, or sign-in fails without a login page.

Do not turn on a second OAuth server for this hostname: Managed OAuth replaces the origin's `401` behavior.

## Run

`.env`:

```bash
COMPOSE_FILE=compose/compose.yaml:compose/gpu2.yaml:compose/gpu3.yaml:compose/mcp.yaml   # append compose/mcp.yaml to yours
PUBLIC_DOMAIN=mcp.example.com
CLOUDFLARE_TUNNEL_TOKEN=...
ACCESS_TEAM_DOMAIN=your-team.cloudflareaccess.com
MCP_ACCESS_AUD=...
MCP_ALLOWED_EMAILS=you@example.com
# MCP_ALLOWED_ORIGINS=https://agent.meta.ai   # extra Origin headers to accept (claude.ai is built in); a client
#   whose Origin is not listed gets 403 "Invalid Origin header" even with a valid token
```

```bash
docker compose --profile mcp-tunnel up -d --build mcp-gateway cloudflared-mcp
docker compose logs mcp-gateway          # "listening on 8096, auth: access"
curl -si https://mcp.example.com/mcp     # 401 with WWW-Authenticate
```

## Connect a client

- **Claude web, mobile, desktop:** Settings → Connectors → add a custom connector with the URL `https://mcp.example.com/mcp`, then sign in.
- **Claude Code:** `claude mcp add --transport http shorts https://mcp.example.com/mcp`, then `/mcp` to sign in.

**Not yet verified against a live Access application.** There is a report that the claude.ai connector failed against Managed OAuth while Claude Code worked with the same URL ([anthropics/claude-ai-mcp#410](https://github.com/anthropics/claude-ai-mcp/issues/410), closed without a confirmed cause). Test web or mobile first after the deploy.

## Static bearer token (fallback, off by default)

For a client that can only send a fixed header: set `MCP_BEARER_TOKEN` (at least 32 characters, `openssl rand -hex 32`) and send `Authorization: Bearer <token>`. Behind Access such a request is stopped at Cloudflare, so this is for clients on the same Docker network, or for a setup without Access.

## Isolation

| Container | Networks | Reaches |
|---|---|---|
| `mcp-gateway` | `lss-internal`, `lss-mcp`, `lss-mcp-keys` (all internal) | orchestrator; the key proxy. No direct internet |
| `mcp-egress-proxy` | `lss-mcp-keys`, `lss-mcp-egress` | only `*.cloudflareaccess.com:443` |
| `cloudflared-mcp` | `lss-mcp`, `lss-mcp-tunnel` | the gateway and Cloudflare. Never `lss-internal` |

All three: read-only root, no capabilities, `no-new-privileges`, memory, CPU and process limits, no volumes, no published ports, no GPU. The gateway also checks the `Host` and `Origin` headers, limits request bodies to 64 KiB and keeps no sessions.

## Why this option

| Option | Verdict |
|---|---|
| **Access Managed OAuth on the tunnel hostname** | chosen: no OAuth code to run, one identity policy, the server stays on your machine |
| Access MCP server portals | an extra hop in front of one server; private upstreams also need Gateway routing |
| `workers-oauth-provider` | OAuth server code to deploy and maintain on Cloudflare Workers |
| OAuth server inside the gateway | the largest attack surface for a single user |
