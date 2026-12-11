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
5. **The fetch container needs a JS runtime for YouTube.** yt-dlp warns: "No supported JavaScript runtime could be found … some formats may be missing". Install **deno** in the `fetch` image; it is yt-dlp's default runtime, and `yt-dlp[default]` brings in `yt-dlp-ejs`. Formats were still found without one in these runs, but that may not last.
6. **TikTok impersonation.** yt-dlp warns that no impersonate target is available. Installing `curl_cffi` in the image is cheap insurance against TikTok blocking.
7. **Keep yt-dlp current** (README §7.3). Extractors for TikTok, Instagram and X break periodically. Re-run this table after upgrades.

## Re-running

```bash
uv pip install -p .venv -e '.[fetch]'
.venv/bin/lss fetch '<url>' --meta-only                               # metadata + limit check, JSON on stdout
.venv/bin/lss fetch '<url>' --job-dir "$(mktemp -d)"                  # capped download to <dir>/src/source.<ext>
COOKIES_FILE=/path/to/cookies.txt .venv/bin/lss fetch '<url>' --meta-only   # Netscape-format cookies file
```
