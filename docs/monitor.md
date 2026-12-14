# Pipeline monitor

A read-only web page that shows the video queue, what each GPU is doing and the state of the server. It takes no
URLs and has no buttons that change anything. It is served under `/monitor/` next to the session login page.

```
phone ── Cloudflare Access ── cloudflared-login ──┬── session-login   (/)
                                                  └── monitor         (/monitor/)
monitor ── job folders (read-only) · nvidia-smi · GPU broker
```

`monitor` is its own small container, not part of `session-login`: the login browser runs on pages that may be
hostile, so it stays off the internal network. The monitor has no way to the internet except a proxy that only
allows `*.cloudflareaccess.com`, where the public keys for sign-in are.

## What it shows

- **Videos:** each job with its source (platform, account, ID, date and one frame), the ten steps, and for each step
  the time it waited and worked. Jobs have no titles.
- **GPUs and server:** `Busy` (share of the last sample in which the GPU was computing), memory, power, temperature,
  PCIe link, loaded models, and the CPU, memory and disk of the machine the containers run on.
- **Timeline:** what ran on each GPU over the last 5, 15 or 60 minutes.

## Run

Add `compose/monitor.yaml` to `COMPOSE_FILE`. To use it on the machine itself, without Cloudflare:

```bash
LSS_MONITOR_AUTH=token docker compose --profile monitor-local up -d --build monitor monitor-local
docker compose exec monitor cat /tmp/monitor-token
# open http://127.0.0.1:8097/monitor/login?token=<the token>   (works once; the sign-in lasts 12 hours)
```

A new token is written after each use. Without `LSS_MONITOR_AUTH=token` the service checks Cloudflare Access
and refuses to start until `ACCESS_TEAM_DOMAIN` and `ACCESS_AUD` are set.

## Behind Cloudflare Access

The monitor uses the **same hostname and Access application** as `session-login`
([security/session-login.md](security/session-login.md) section 6). Below, `login.example.com` stands for your own.

1. In `.env`: `ACCESS_TEAM_DOMAIN`, `ACCESS_AUD`, `ACCESS_ALLOWED_EMAILS` as for `session-login`, and
   `LSS_MONITOR_AUTH=access`.
2. `docker compose up -d --build monitor` (this creates the network `lss-monitor-ui`).
3. Start the tunnel with the extra network:
   `docker compose -f compose/session-login.yaml -f compose/monitor-route.yaml --profile tunnel up -d`
4. Zero Trust → Networks → Tunnels → the login tunnel → *Public hostname* → **add** a hostname:
   subdomain `login`, domain `example.com`, **path** `^/monitor`, service `HTTP` → `monitor:8097`.
   Turn on *Protect with Access* and pick the same application.
5. Move that entry **above** the one without a path (`session-login:8080`), or it is never reached.
6. Open `https://login.example.com/monitor/`.

The monitor checks the Access JWT itself on every request (signature, audience, issuer, expiry and, if set, the
email), so a wrong tunnel rule does not open it.

## Own logo files

The repository ships its own drawings, MIT like the rest; none is an official logo. To show other pictures on your
own machine, put files in the folder named by `LSS_MONITOR_ICONS_DIR` (default `icons-override/` in the repository
folder, git-ignored). A file there replaces the drawing with the same name; `.svg`, `.png`, `.webp` and `.jpg`
work. No restart is needed; browsers keep an icon for an hour.

| File name | Used for |
|---|---|
| `instagram`, `youtube`, `tiktok`, `x`, `link` | where a video came from (`link` = any other site) |
| `gemma`, `qwen-vl`, `irodori-tts`, `whisper`, `model` | loaded models (`model` = one it does not know) |
| `polystrata`, `llama-cpp`, `encoder` | engines and the video encoder |

Company logos are trademarks. Read the owner's brand terms before using one, and do not commit them or build them
into an image that you share.

## Cost

- One reading serves every viewer, and nothing is read while no page asks. A page in a background tab asks nothing.
- The page asks every 5 seconds, every 12 seconds when the CPU is above 80%.
- A reading is one `nvidia-smi` query, a few lines of `/proc`, the job files that changed, and one broker request.
  One frame per video is made once, with one thread at the lowest priority.
- The container is limited to 0.25 CPU and 128 MB.

## API

`GET /monitor/api/state` (signed in only): `now`, `refresh_sec`, `errors[]`, `lanes[]`,
`system.gpus[]` (with `pcie`: the label is the highest generation of the card and the width really connected),
`system.host`, and `jobs[]` with `number`, `source`, `thumb`, `status`, `eta_sec`, `warnings`, `error` and
`stages[]` (`name`, `lane`, `state`, `queued_at`, `start`, `end`, and `wait_sec`, `work_sec` when the orchestrator
records them). Source URLs and GPU UUIDs are never sent.
