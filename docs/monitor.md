# Pipeline monitor

A web page that shows the video queue, what each GPU is doing and the state of the server. It is served under
`/monitor/` next to the session login page. It is read-only, except the **class editor** (`/monitor/editor`), which
changes the edit setup of video classes and the sound library through the orchestrator.

```
phone ── Cloudflare Access ── cloudflared-login ──┬── session-login   (/)
                                                  └── monitor         (/monitor/)
monitor ── job folders (read-only) · nvidia-smi · GPU broker
        └─ class editor writes ── orchestrator (lss-internal :8095)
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

## Class editor

`/monitor/editor`, same sign-in. Per class:

- **Which videos:** name, status, what fits, include and exclude lines. A class the pipeline **proposed** by itself
  (a video fitted no class) shows a banner with *Turn on as draft* and *Turn on*; until then videos are not sorted
  into it. Its preview uses a frame of such a video (`GET /classes/<id>/sample.jpg`).
- **Look:** font, text size, text, outline and accent colours, background colour and rounded corners, with a live 9:16
  preview (the corners are a share of the video area's shorter side, as in the render).
- **Effects:** cut transition (none, white flash, zoom, whip, freeze on reactions), how captions come in (pop, bounce,
  word by word, slide), key words (colour, or bigger), title entry, punch-in zoom (where and how much) and shake. The
  preview plays them once on every change and on *Play the effects* (CSS, the same timings as the render;
  [classes.md](classes.md#effects)).
- **Sound effects and music:** the categories of the library (for example *surprise*, *funny*; music *calm*,
  *upbeat*). Tick a category to let the script writer use it; *All clips* also takes clips added later, or pick
  clips one by one. Play buttons, upload (effects up to 2 MB and 6 s, music up to 25 MB and 240 s; wav, mp3, ogg,
  flac, m4a), new categories with a description the script writer reads. Library changes take effect at once for
  every class; the ticks are saved with the class.
- **Voice** per language: reference clip, captions, tag, speed, seed, and *Preview voice*. A preview goes next on the
  voice model: after the line being spoken now, before the lines of queued videos (it never stops the one in
  progress). One preview at a time; the same voice and text again comes from a cache.
- **Prompts:** persona, highlight, script, title and description texts added to our prompts.

*Save* sends only what changed (a JSON merge patch) and shows the new version and the changed fields. Leaving with
unsaved changes asks first.

### Security of the editor

- Every request, reads and writes, checks the Cloudflare Access JWT (signature, audience, issuer, expiry) and the
  email against `ACCESS_ALLOWED_EMAILS`. Set that list: without it any identity your Access policy lets in can edit.
- Writes are `POST`, `PATCH` and `DELETE` under `/monitor/api/editor/` only, and only for a fixed list of routes;
  everything else answers 404 or 405 and never reaches the orchestrator. Each write needs `Origin` equal to the page's
  own (`LSS_MONITOR_ORIGIN`, e.g. `https://login.example.com`; empty: the host the request came to), no cross-site
  `Sec-Fetch-Site`, the header `X-LSS-Editor: 1` and the right content type (JSON; `application/octet-stream` for an
  upload). The server never answers a CORS preflight, so another site's script cannot send that header.
- Bodies have a `Content-Length` within the cap (64 KB JSON, 2 MB effect, 25 MB music), checked before the body is
  read. Uploads are passed on in 64 KB pieces, so the 128 MB container never holds a whole file. The orchestrator
  checks the file again (ffmpeg probe, allowed formats, no network protocols) and keeps only its own WAV.
- Each write is one log line: the email, method, path (ids only), the names of the changed fields and the status.
  Values, voice texts and prompt texts are never logged; the preview's text is not logged by the orchestrator either.
- The page's CSP allows media from the page itself and `blob:` (the preview is fetched, then played); nothing else
  changed: no inline script, no other origin.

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
- The container is limited to 0.25 CPU and 128 MB. The editor's uploads stream through it.

## API

`GET /monitor/api/state` (signed in only): `now`, `refresh_sec`, `errors[]`, `lanes[]`,
`system.gpus[]` (with `pcie`: the label is the highest generation of the card and the width really connected),
`system.host`, and `jobs[]` with `number`, `source`, `thumb`, `status`, `eta_sec`, `warnings`, `error` and
`stages[]` (`name`, `lane`, `state`, `queued_at`, `start`, `end`, and `wait_sec`, `work_sec` when the orchestrator
records them). Source URLs and GPU UUIDs are never sent.

Class editor calls (signed in; writes with the checks above), passed to the orchestrator unchanged:
`GET classes`, `GET|PATCH classes/<id>`, `POST classes`, `GET classes/<id>/sample.jpg?job=`, `GET sounds?kind=`,
`POST sounds/<kind>/categories`, `PATCH|DELETE sounds/<kind>/categories/<id>`, `POST sounds/<kind>/<category>/clips?name=`
(raw body), `DELETE sounds/<kind>/<category>/clips/<clip>`, `GET sounds/<kind>/<category>/clips/<clip>.wav` (Range),
`GET render/options`, `POST tts/preview` (all under `/monitor/api/editor/`).
