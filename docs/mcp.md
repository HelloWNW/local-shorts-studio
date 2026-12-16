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
| `submit_job` | Queue a URL. Input as README §6.3; `rights_confirmed` must be `true`. `voiceover`: `full` or `once` (one hook or payoff), else what the class says. Returns `job_id`, or `busy` with `retry_after_sec` |
| `get_status` | `status`, `stage`, `progress`, `message`, `eta_sec`, `class_id`; `out_of_class` (no class fits, [classes.md](classes.md)) comes with `reason` and `expected_class` |
| `get_result` | Class, title, description, hashtags, subtitles, narration, commentary, credits, review state and history; `video_url`, `thumbnail_url`, `media_expires_at` |
| `cancel_job` | Stop a job and delete its files (marked destructive, so clients ask first) |
| `list_options` | Languages, limits, request schema; `sounds`: the sound categories (`{sfx: [...], bgm: [...]}`, each `{id, name, description, builtin, clips: [clip ids]}`, [sounds.md](sounds.md)); `edit_options`: fonts, voice references, effect choices and limits (the orchestrator's `/render/options`) |
| `list_classes`, `get_class` | Classes (edit presets): what fits, edit setup, `version`, `updated_at` |
| `add_class`, `update_class` | Add a class (always as `draft`) or change one. Held videos are checked again automatically. `edit` takes the parts of [classes.md](classes.md): `voice`, `subtitles`, `sound` (`sfx`: category → `"all"` or clip ids), `music` (`bgm`), `frame`, `effects`, `prompts` (incl. `writer`) |
| `list_reviews` | Finished videos by review status (`pending` by default), newest first, grouped by class, with links. `limit` up to 50, `cursor` |
| `approve_video` | Answers at once with `review: "approving"`; the server then moves the video to the library and deletes the job folder, source video included (marked destructive). Poll `list_reviews`/`get_result` |
| `reject_video` | Keep the files and record the `reason` (required) |
| `ack_delivery` | Confirm a downloaded video by its `sha256`; sets `delivered`. Nothing is deleted |
| `list_held` | Videos that fit no class: `reason` and `expected_class` |
| `rerun_job` | Edit a held, rejected or failed job again, optionally with a forced `class_id` and `voiceover` (`full`, `once`) |
| `get_system_status` | Queue depth, running jobs, GPU load and memory, `stale`, links to the owner's pages |

YouTube upload is a mock: `youtube.status` is `mock_held` and nothing leaves the machine.

## Dashboard integration

For an agent (for example Muse) that shows the videos in its own dashboard and asks the owner about each one.

1. **List.** Call `list_reviews()`. The answer has one group per class: `{"classes": [{"class_id", "count", "videos": [...]}], "total", "next_cursor"}`. `count` and `total` cover all pages; a group holds only the videos of this page, so merge groups by `class_id` when you load the next page with `cursor`.
   Each video has `job_id`, `title`, `description`, `hashtags`, `duration_sec`, `source_url`, `uploader`, `class_version`, `class_snapshot` (the class as it was used), `created_at`, `updated_at`, `review` (`pending`, `approving`, `approved`, `rejected`), `review_reason`, `review_error`, `sha256` and `size_bytes` of the video, `delivered` and `history` (`[{status, at, reason?, error?}]`; `delivered` is one of the statuses). Times are Unix seconds.
2. **Download and confirm.** For every video with `delivered: false`, download `video_url` to your own storage, compute the SHA-256 of the file and call `ack_delivery(job_id, sha256)`. On `checksum_mismatch` (a broken download, or the video was edited again) get a fresh link and download again. The server keeps its copy until the decision. After a rerun `delivered` is `false` again and `sha256` is new.
3. **Play.** Play your own copy, or put `video_url` in `<video src>` and `thumbnail_url` in `<img src>`. The links are signed, need no token, work with seeking (Range) and stop working at `media_expires_at` (1 hour). Do not store them: call `list_reviews` or `get_result` again for fresh ones. Anyone who has a link can watch that one video until it expires.
4. **Decide.** Two buttons per video, used only by the owner:
   - **Okay** → `approve_video(job_id)`. It answers at once with `review: "approving"` while the server copies the video to the library (about a minute; one copy at a time). Poll `list_reviews(status="approving")` or `get_result` every 10-30 seconds: `review` becomes `approved`, or goes back to `pending` with `review_error` if the copy failed (nothing is deleted then; approve again later). Repeating it is safe. A video that is `approving` cannot be rejected.
   - **Not okay** → a text field, then `reject_video(job_id, reason)` with the owner's own words.
   If a call answers `changed`, the video was edited again meanwhile: reload it before deciding.
5. **Held videos.** `list_held()` shows what fits no class yet. The server proposes a class for each new `expected_class` by itself (`status: "proposed"`, `created_by: "auto"`, `proposed_from`: the held jobs); a proposal is not used until the owner sets it to `draft` or `active` (`update_class(class_id, status="draft")`), and then the held videos are checked again without further calls. Without a proposal, and with the owner's consent, `add_class(...)` based on `expected_class`. `rerun_job(job_id, class_id)` forces a class.
6. **Status.** Poll `get_system_status()` every 10-30 seconds at most. Show GPU numbers as outdated when `stale` is true. `links.monitor` and `links.sessions`, if set, are pages to open in a new tab; they have their own sign-in.

After approval the same job still answers `get_result`, with working links: the files now come from the library.

### Library

`LSS_LIBRARY_DIR` is the host folder for approved videos (default: a Docker volume). Only the orchestrator mounts it.

```
<library>/<class_id>/<YYYY-MM-DD>_<job_id>/
  final.mp4  thumb.jpg  subtitles.srt
  metadata.json      result.json fields, source_url, uploader, platform, class snapshot, approved_at, youtube, checksums
```

The copy is checked (size and SHA-256) before the job folder is deleted. If the copy fails, nothing is deleted and the video stays `pending`. The folder has to exist: a missing one means that the disk is not mounted.

### Signed links: Cloudflare side

Set `MCP_MEDIA_KEY` (`openssl rand -hex 32`); changing it ends all links. Browsers send no token for `<video>`, so the path `/m/*` must reach the gateway without Access: add a second self-hosted Access application for `mcp.example.com/m/*` with a *Bypass* policy for everyone. Step 5 above ("Protect with Access" in the tunnel) would drop these requests: it must accept this application too, or be off; the gateway checks the JWT on every other path itself. The gateway refuses every `/m/` request without a valid, unexpired signature and serves only `final.mp4` and `thumb.jpg` there.

## How authentication works

1. A client that calls `https://mcp.example.com/mcp` without a token gets `401` from Access, with a `WWW-Authenticate` header that points to its OAuth discovery metadata.
2. The client registers itself (dynamic client registration), you sign in to Access in a browser, and the client gets an opaque token (PKCE).
3. Access validates that token on each request and forwards a signed JWT to the origin.
4. The gateway verifies the JWT itself: RS256 signature (keys from `https://<team>.cloudflareaccess.com/cdn-cgi/access/certs`), `aud`, `iss`, `exp`, and your email in `MCP_ALLOWED_EMAILS`. The allowlist is required, so a too-broad Access policy alone does not open the server.

The gateway refuses to start without a complete authentication setup. `GET /health` needs none, and `/m/...` needs a valid link signature instead.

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
