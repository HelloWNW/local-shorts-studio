# Fetch: platform results (Phase 2)

Results of `lss fetch` (yt-dlp Python API) against public sample URLs. This is the README §14 Phase 2 acceptance table.

- **Date:** 2026-12-11
- **Setup:** the `fetch` extra (`yt-dlp[default]`) with default options: no cookies, no proxy, no JS runtime, no impersonation library
- **How:** `lss fetch <url> --meta-only` for every URL. One real download per platform (`lss fetch <url> --job-dir <tmp>`) went into a temp dir, was checked with ffprobe, and was then deleted. Nothing was downloaded into the repo.
- **Sample URLs:** public test URLs from yt-dlp's own extractor test suites, plus two Shorts from YouTube's official channel.

## Summary

| Platform | Result | Metadata | Download | Cookies needed? |
|---|---|---|---|---|
| YouTube | ✅ works | title, uploader, duration, size, dimensions | ✅ | No (only for age-gated, private and members-only videos) |
| YouTube Shorts | ✅ works | same as YouTube; detected as `youtube_shorts`, portrait | ✅ 1080x1920 h264 | No |
| TikTok | ✅ works (1 of 3 samples IP-blocked → `geo_blocked`) | title, uploader, duration, size, dimensions | ✅ | No |
| Instagram Reels | ✅ works | title ("Video by …"), uploader, dimensions; **no duration, no size** | ✅ | No for these public reels; expect it for many others (README §7.1) |
| X | ✅ works | post text as title, author, duration, dimensions; **no size** | ✅ | No for these public posts; NSFW and protected posts need it |

No platform failed outright, and the public samples never needed cookies. Age-gated YouTube videos do need them (confirmed: `needs_login`). The login-wall messages of the other platforms also map to `needs_login`, but that mapping has only been unit-tested.

## Ingest bundle (issue #21)

`lss fetch <url>` (and `POST /fetch` on the fetch service) writes a bundle to `<job>/src/`: `video.<ext>`, `subtitles/<lang>.<manual|auto>.<vtt|srt>`, `meta.json` and `comments.json`. Only the video is required. Anything the platform can't provide is left empty, with a reason under `meta.json` → `missing`, and the job still succeeds.

One public sample per platform, fetched live on 2026-12-11 with `--comments-top 5 --comments-depth 2` and no cookies. Files went to a temp folder and were deleted.

| Platform | Sample | Video | Title | Description | Subtitles | Comments (top-level / total / max depth reached) | Needs cookies |
|---|---|---|---|---|---|---|---|
| YouTube | `watch?v=jNQXAC9IVRw` | ✅ 320x240 | ✅ | ✅ | ✅ `en`, `de` uploaded + `en` auto | ✅ 5 / 81 / 2 (real threads go 3 deep) | No |
| YouTube Shorts | `shorts/XOjSScwwN78` | ✅ 1080x1920 | ✅ (the Short's caption) | — empty on this Short | — none offered | ✅ 5 / 29 / 2 | No |
| TikTok | `@hankgreen1/video/…4758` | ✅ 576x1024 | `null`: TikTok has no titles | — this post has no caption | — none offered | — `not supported by yt-dlp; see #22` | No |
| Instagram Reels | `reel/Chunk8-jurw` | ✅ 720x1280 | `null`: Instagram has no titles | ✅ caption | — none offered | ✅ 5 / 5 / 0 (top-level only; 12 returned) | No for this public reel |
| X | `historyinmemes/status/…3991` | ✅ 728x720 | `null`: X has no titles | ✅ post text | — none offered | — `not supported by yt-dlp; see #22` | No for this public post |

Details:

- **Title.** TikTok, Instagram and X posts have no title of their own; yt-dlp invents one ("Video by …", "TikTok video #…", "<author> - <text>"). The bundle sets `title: null` and keeps the post text in `description`.
- **Subtitles.** Every uploaded track is kept (preferred languages first). Auto-generated tracks are kept in the source language and in `fetch.subtitle_langs` (default `ja`, `en`). `.vtt` is preferred, then `.srt`. Each entry in `meta.json` → `subtitles[]` records `lang`, `kind` (`manual` or `auto`), `source_language` and `file`; a failed track gets a `reason` instead. `subtitle_languages_available` lists every track the platform offered.
- **Comments.**
  - Comments come from pluggable **comment sources** (`lss.fetch.comment_sources`). The pipeline is source → raw comments (flat with `parent` ids, or nested with `replies`) → `to_tree` → top-X / depth-Y trim → `comments.json`.
  - Default sources: yt-dlp for YouTube and Shorts; for Instagram, the saved session first (next section), then yt-dlp. For YouTube we ask for "top" order with a capped count (`max_comments` derived from top / depth / max_replies); other sources are ranked by likes.
  - yt-dlp returns no comments for X or TikTok (only `comment_count`), so they have no default source: comments stay empty with the reason `not supported by yt-dlp; see #22`.
  - The cut to top-X / depth-Y and the per-comment reply cap (`max_replies`) happen in our own code (`lss.fetch.comments`), whatever the platform returned.
  - `comments_summary` records the request, `source`, `sort`, `ranked_by` (`likes` when `comments.json` is ordered by real like counts, else `none`), `skipped` (sources that stepped aside, with why), how many the platform returned, and what was kept.
  - A follow-up adds sources by implementing `CommentSource` (`name`, `platform_sorted`, `max_depth`, `ydl_params()`, `fetch()`) and registering them per platform, e.g. twscrape for X and a client for the Evil0ctal TikTok sidecar (research: #22). Sources are tried in order; a failing source is recorded in `missing.comments` and the job still succeeds.
- **Supported sites only.** yt-dlp runs with only the YouTube, TikTok, Instagram and X extractors enabled. Any other URL, including internal hosts like `http://llm-a:8080/`, is refused as `unsupported` before any request is made. Playlists and channel pages are refused too. `lss fetch --any-site` lifts this for local experiments.

### Instagram comments with a session

Anonymous yt-dlp returns 3 to 12 top-level comments of a reel, with no like counts, in no useful order. The script stage needs the comments viewers liked most ("what viewers found funny"), so the fetch service can read them with the owner's saved Instagram session (session-login, `docs/security/session-login.md`).

> ⚠️ **Use a secondary Instagram account.** Reading comments automatically may be against Instagram's terms, and Instagram can limit or lock an account that does it. The fetch service is slow on purpose (below), but there is no guarantee.

- **Source** `instagram_session` (`lss.fetch.instagram_comments`), tried before yt-dlp. It asks for what the Instagram web client asks for: `GET /api/v1/media/<id>/comments/?can_support_threading=true&permalink_enabled=false`, then the next pages (`min_id`), then `…/comments/<comment id>/child_comments/`. Headers: the session cookies, `X-CSRFToken` from the `csrftoken` cookie, the web app id. `<id>` is the reel's shortcode decoded (as yt-dlp does).
- **What it collects:** up to 150 top-level comments, each with `like_count`, `reply_count`, author handle and time; then the replies of the 5 most liked comments (at most 10 each, most liked first). `comments.json` keeps the request's top-X / depth-Y cut, sorted by likes. Nodes keep the usual fields (`likes` is the like count) plus `reply_count`.
- **Polite:** at most one request a second, at most 20 requests per reel, stop at the last page or a page with nothing new. About 10 to 15 s for a busy reel.
- **Only for comments:** the video download and the metadata pass stay anonymous.
- **No session, or Instagram refuses** (redirect to login, `login_required`, a checkpoint or challenge, HTTP 429, "please wait"):
  - the source steps aside, the bundle uses anonymous yt-dlp, and the job gets the warning `comments_anonymous` (`manifest.warnings` → `job.json`); `comments_summary.skipped` says why;
  - no retry with the same session, no challenge solving, no captcha handling. If the owner saved a newer session since this one was loaded, that one is tried once;
  - the fetch service records the use (`ok`, `expired`, `rate_limited`, `error`; times and reasons only) in the `lss-session-usage` volume. A rejected session then shows as **expired** on the session-login page and is not sent again until a new Save or a successful check. After a 429 the session rests for an hour.
- **Setup:** save the Instagram session on the session-login page, put `SESSION_ENCRYPTION_KEY_INSTAGRAM` (or the shared `SESSION_ENCRYPTION_KEY`) in the main `.env`, and add `compose/fetch-sessions.yaml` to `COMPOSE_FILE`. The overlay mounts only the `instagram` folder of the store, read-only. Without the overlay, everything works as before (anonymous yt-dlp, warning `comments_anonymous`).
- ⚠️ **Unverified until a real session is used:** the endpoints, the pagination cursor and the refusal answers come from the yt-dlp and instagrapi code and public write-ups. The tests use recorded-shape synthetic responses only. Record the first real run here.

### Fetch service

| Check | Result |
|---|---|
| `docker compose up fetch` | Image builds (yt-dlp pinned in `docker/fetch/requirements.txt`, plus deno and ffmpeg); container becomes `healthy`; joins `lss-internal` and `lss-egress`; publishes no ports |
| `GET /health` from another container on `lss-internal` | `200 {"status": "ok", "yt_dlp": "<pinned version>", "busy": false}` |
| `POST /fetch {"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw", "comments": {"top": 3, "depth": 1}}` | `200`: bundle with the video, 3 subtitle tracks and 33 comments (3 top-level + 10 replies each); nothing missing; no yt-dlp warnings (deno in the image covers YouTube's JS challenge) |
| `POST /fetch {"url": "http://llm-a:8080/health"}` | `422 unsupported`; no request made |

API errors are `{"error": {"code", "class", "message"}}`, with status by class:

| Class | Status |
|---|---|
| `non_retryable_input` | 422 |
| `retryable_network` | 502 |
| `busy` | 503 (also returned when the concurrency limit is reached) |
| `non_retryable_internal` | 500 |
| Bad request | 400 |
| Existing `job_id` | 409 |

### Container hardening

`compose/compose.yaml` runs `fetch` with strong isolation. The service still has to reach the internet, so the network is the one thing it keeps; everything else is locked down.

| Setting | Value | Override (.env) |
|---|---|---|
| Root filesystem | `read_only: true` | — |
| Scratch space | tmpfs `/tmp` (512 MB, mode 1777) for `HOME`, `XDG_CACHE_HOME` (yt-dlp cache) and `DENO_DIR` | `LSS_FETCH_TMP_SIZE` |
| Writable mounts | `/data` only (job bundles) | `LSS_DATA_DIR` |
| Secrets | `/secrets` read-only | `LSS_SECRETS_DIR` |
| Capabilities | `cap_drop: [ALL]` | — |
| Privilege escalation | `no-new-privileges:true` | — |
| Process limit | `pids_limit: 256` | `LSS_FETCH_PIDS_LIMIT` |
| Memory | `mem_limit: 2g` | `LSS_FETCH_MEM_LIMIT` |
| CPU | `cpus: 2` | `LSS_FETCH_CPUS` |
| User | non-root `lss` (uid 10001, set in the image) | — |
| Ports | none published; reachable only as `http://fetch:8090` on `lss-internal` | — |
| URLs | only the YouTube, TikTok, Instagram and X extractors (no `generic`) | `lss fetch --any-site` (CLI only) |

Verified with `docker compose up fetch` (2026-12-11):

- **Applied:** `docker inspect` shows `ReadonlyRootfs=true`, `CapDrop=[ALL]`, `no-new-privileges`, `PidsLimit=256`, a 2 GiB memory limit and 2 CPUs.
- **Inside the container:**
  - Writes to `/app`, `/home` and `/secrets` fail with "Read-only file system"; `/tmp` and `/data` are writable.
  - The effective capability set is empty (`CapEff 0`) and `NoNewPrivs` is 1.
- **Still works:**
  - `/health` returns 200.
  - `POST /fetch` for a public YouTube URL returns a full bundle with no warnings: deno, the yt-dlp cache and ffmpeg's merge all run within these limits.
  - Memory at rest is about 70 MiB.

If long sources fail while merging, raise `LSS_FETCH_MEM_LIMIT`: the merged file is written to `/data`, but ffmpeg and yt-dlp buffer in memory. `/tmp` only holds caches.

## Per URL (metadata probe)

| Platform | URL | Status | Dimensions | Orientation | Duration (s) | Size before download |
|---|---|---|---|---|---|---|
| YouTube | https://www.youtube.com/watch?v=jNQXAC9IVRw | ok | 320x240 | landscape | 19 | 0.5 MB |
| YouTube | https://www.youtube.com/watch?v=aqz-KE-bpKQ | ok | 1920x1080 (4K source, capped) | landscape | 635 | 279 MB |
| YouTube Shorts | https://www.youtube.com/shorts/UB_C4pfsoUw | ok | 1080x1920 | portrait | 77 | 25.5 MB |
| YouTube Shorts | https://www.youtube.com/shorts/XOjSScwwN78 | ok | 1080x1920 | portrait | 45 | 16.8 MB |
| TikTok | https://www.tiktok.com/@patroxofficial/video/6742501081818877190 | ok | 576x1024 | portrait | 27 | 2.6 MB |
| TikTok | https://www.tiktok.com/@hankgreen1/video/7047596209028074758 | ok | 576x1024 | portrait | 21 | 1.7 MB |
| TikTok | https://www.tiktok.com/@moxypatch/video/7206382937372134662 | `geo_blocked` | | | | "Your IP address is blocked from accessing this post" |
| Instagram Reels | https://www.instagram.com/reel/Chunk8-jurw/ | ok | 720x1280 | portrait | unknown | unknown |
| Instagram Reels | https://www.instagram.com/reels/Cop84x6u7CP/ | ok | 720x1280 | portrait | unknown | unknown |
| Instagram Reels | https://www.instagram.com/reel/CDUMkliABpa/ | ok | 720x1280 | portrait | unknown | unknown |
| X | https://x.com/historyinmemes/status/1790637656616943991 | ok | 728x720 | square | 15.5 | unknown |
| X | https://twitter.com/captainamerica/status/719944021058060289 | ok | 1280x720 | landscape | 3.2 | unknown |
| X | https://x.com/TopHeroes_/status/2001950365332455490 | ok | 720x720 | square | 30.3 | unknown |

Each probe took 0.5–2.2 s. YouTube sizes are for the final format choice (h264 preferred, see below).

## Downloads (temp dir, deleted afterwards)

| Platform | URL | Time | File | Video stream |
|---|---|---|---|---|
| YouTube | `jNQXAC9IVRw` | 5 s | 0.5 MB | 320x240 |
| YouTube Shorts | `XOjSScwwN78` | 13 s | 17–23 MB | 1080x1920 (VP9 before the h264 preference, h264 after) |
| TikTok | `hankgreen1/…4758` | 4 s | 1.8 MB | HEVC 576x1024 |
| Instagram Reels | `Chunk8-jurw` | 4 s | 1.9 MB | h264 720x1280 |
| X | `captainamerica/…0289` | 3 s | 0.5 MB | h264 1280x720 |

## Error cases (real yt-dlp messages)

| Case | URL | Code | Class |
|---|---|---|---|
| Age-gated video | https://www.youtube.com/watch?v=HtVdAasjOgU | `needs_login` (hint: set `COOKIES_FILE`) | `non_retryable_input` |
| Removed or bad ID | https://www.youtube.com/watch?v=aaaaaaaaaaa | `unavailable` | `non_retryable_input` |
| Non-video page | https://example.com/page | `unavailable` | `non_retryable_input` |
| Playlist | a YouTube playlist URL | `unsupported` | `non_retryable_input` |
| IP or region block | TikTok sample above | `geo_blocked` | `non_retryable_input` |
| Over the size cap, size known | Big Buck Bunny / a Short with a low `--max-filesize-mb` | `too_large` in preflight; nothing downloaded | `non_retryable_input` |
| Over the size cap, size unknown | Instagram reel with `--max-filesize-mb 1` | `too_large` at download; no files left | `non_retryable_input` |

`lss fetch` exits 0 on success, 75 for retryable codes (`network`, `disk_full`), and 1 otherwise.

## Findings that shaped the code

1. **Cap the shorter side, not the height.** A `height<=1080` filter picked 608x1080 for Shorts. The selector is now `bv*[res<=1080]+ba/b[res<=1080]/bv*+ba/b`, sorted `res:1080,vcodec:h264,ext:mp4:m4a`; yt-dlp's `res` is min(width, height). Vertical sources stay 1080x1920, and 4K landscape drops to 1920x1080.
2. **Prefer h264 at equal resolution.** Without it, YouTube returns AV1 or VP9. Pascal NVDEC can't decode AV1, while h264 decodes everywhere, and on YouTube it also makes the size known before download.
3. **Shorts detection uses the input URL**, because yt-dlp rewrites `webpage_url` to `watch?v=`.
4. **Instagram and X report no size up front, and Instagram reports no duration either.** Preflight warns. The download is capped by yt-dlp's `max_filesize` plus a progress-hook guard. For Instagram the duration limit can only be enforced after the download (follow-up: ffprobe the file).
5. **The fetch container needs a JS runtime for YouTube.** yt-dlp warns: "No supported JavaScript runtime could be found … some formats may be missing". The `fetch` image (`docker/fetch/Dockerfile`) ships **deno**, yt-dlp's default runtime, and `yt-dlp[default]` brings in `yt-dlp-ejs`; inside the container the warning is gone. Outside it (plain `lss fetch`), formats were still found without one, but that may not last.
6. **TikTok impersonation.** yt-dlp warns that no impersonate target is available. The image installs `yt-dlp[curl-cffi]` as cheap insurance against TikTok blocking.
7. **Keep yt-dlp current** (README §7.3). Extractors for TikTok, Instagram and X break periodically. The image pins yt-dlp in `docker/fetch/requirements.txt`: bump it there, `docker compose build fetch`, and re-run the samples in this file.

## Re-running

```bash
uv pip install -p .venv -e '.[fetch]'
.venv/bin/lss fetch '<url>' --meta-only                               # metadata + limit check, JSON on stdout
.venv/bin/lss fetch '<url>' --out "$(mktemp -d)" --comments-top 5 --comments-depth 2   # full bundle in <out>/src/
COOKIES_FILE=/path/to/cookies.txt .venv/bin/lss fetch '<url>' --meta-only   # Netscape-format cookies file

docker compose up -d fetch            # service on lss-internal (needs .env from `lss init`)
docker compose exec fetch python -c "import urllib.request; print(urllib.request.urlopen('http://localhost:8090/health').read())"
```
