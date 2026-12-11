# Research: X and TikTok comments with reply trees (#22)

Question: how do we fill #21's `comments.json` (top-X top-level comments, reply depth Y) for **X** and **TikTok**?

- **Date:** 2026-12-11
- **Use:** research and test cases for this personal project; not business use (owner).
- **Base:** yt-dlp 2026.12.06 (the `fetch` extra), as for the rest of the fetch stage.
- **Samples:** the public test posts already used in [`docs/fetch-platforms.md`](../fetch-platforms.md). No account, no cookies, no API key was used. Comment text was never printed or saved; scripts only counted comments, measured depth and listed field names. Nothing fetched is in the repo.

## Decisions and recommendation

| Platform | Use | Fallback | Login? | Status |
|---|---|---|---|---|
| **X** | **`twscrape`** (MIT): GraphQL `TweetDetail`, "Relevance" (= top) order, with a logged-in account's cookies (`auth_token` + `ct0`) | Official X API, pay-per-use | **Yes** | twscrape **decided by the owner** |
| **TikTok** | **[Evil0ctal/Douyin_TikTok_Download_API](https://github.com/Evil0ctal/Douyin_TikTok_Download_API) v5** as a self-hosted sidecar (REST), with an identity imported from the owner's TikTok cookies | **[davidteather/TikTok-Api](https://github.com/davidteather/TikTok-Api)** (MIT library) with an `ms_token` from the owner's cookies | Cookies recommended | Owner asked for a well-maintained repo instead of our own client; the choice of repo is open (decision 1) |

The owner also decided (2026-12-11):

- Giving X and TikTok cookies is fine when needed. They go into the `COOKIES_FILE` path (or the sidecar's identity store), never into the repo.
- yt-dlp stays the base for video and metadata.
- No in-house TikTok client. An earlier prototype that called TikTok's web endpoints directly was dropped from this PR.

yt-dlp itself returns **no comments** for either platform, so comments always need a second tool.

## Comparison: TikTok

| Method | Result here | Maintenance (Dec 2026) | Replies / depth | Requirements | Terms | Integration |
|---|---|---|---|---|---|---|
| yt-dlp `--write-comments` | ❌ **fails**: 0 comments | very active | — | none | — | the extractor has no comment code (`_get_comments` is absent from `tiktok.py`) |
| **Evil0ctal/Douyin_TikTok_Download_API v5** | ⚠️ **not run** (see "Not run") | **very active**: 21.8k stars; v5.2.0 released 2026-12-06; near-daily commits; maintains its own TikTok request signing (a_bogus, X-Bogus, X-Gnarly) with a browser fallback; per-endpoint health and diagnostics | ✅ "Comments" and "Comment replies" for TikTok (README capability table); fixtures `comments_with_replies.json`, `comment_replies_page1.json` | Docker Compose: Postgres 17 + TimescaleDB, Redis, API + worker (~2–4 GiB RAM, ~4.5 GB of images). Guest identities need the optional `browser` profile (~8 GiB RAM, a fingerprinting browser image you build yourself); **imported cookies need no browser** | scraping | **Apache-2.0** (MIT-compatible). Separate service called over REST (`POST` → `202` + `task_id`, or `?wait=` up to 30 s); also MCP and CLI; its own API keys |
| **davidteather/TikTok-Api 7.3.6** | ❌ **fails without `ms_token`**: `EmptyResponseException` ("TikTok … detecting you're a bot") on both samples, headless Chromium | moderate: 6.8k stars; releases in Nov 2026, but 2026 commits are mostly version and sponsor bumps (last feature release v7.3.0, Feb 2026); comment bugs open (e.g. "Comment extraction is not working", Aug 2025) | ✅ `video.comments()`, `comment.replies()` | Playwright + Chromium; an `ms_token` from a tiktok.com browser session; the README suggests a residential proxy when blocked | scraping | **MIT**, pip library; adds a browser to the `fetch` image (~400 MB) |
| MEOMcGill/pytok | ⚠️ **not run** | active (academic research group; commits Nov 2026) | comments via `info()` dicts; replies not stated in the README | Firefox profiles; logged-in accounts pool (interactive login once) | scraping | **PolyForm Noncommercial**: allowed for this non-business use; keep it an optional external dependency, never vendored into the MIT repo |
| Web endpoints called directly (`/api/comment/list/`, `/api/comment/list/reply/`) | ✅ **works** logged out (findings below) | — (our own code) | ✅ full threads; `reply_to_reply_id` rebuilds the tree | none | scraping | **rejected by the owner** (no in-house client); kept here as evidence of what the tools above call |
| Research API (video comment list) | ⛔ **not usable** (docs read) | official | ✅ (`parent_comment_id`) | an approved project at an eligible academic / non-profit organisation, plus ethics approval. Personal research is not eligible, and neither are creators or commercial users | official | — |
| Display API / Login Kit | ⛔ **no comment endpoint** (docs read) | — | — | app review | — | — |
| Headless browser with the owner's cookies (own code) | ⚠️ **not run** | — | the app shows 2 levels | Playwright + cookies | scraping | most fragile; last resort |

**Why Evil0ctal first:**

- It is the best-maintained option by a wide margin: weekly releases, signing kept current in-house, and health checks that show when an endpoint breaks.
- Its license is Apache-2.0, which is compatible with MIT.
- As a separate container it fits README §4.2: update it alone, and the core never imports it.
- Importing the owner's TikTok cookies as an identity avoids the heavy browser profile.

The cost is size: two extra stateful containers (Postgres and Redis). They run on any non-GPU Docker host.

**Why TikTok-Api as fallback:** it's a light, MIT, pure-pip library. Its comment code is maintained less often, though, and it failed logged out here, so it depends on the owner's `ms_token`.

## Comparison: X

| Method | Result here | Top-level | Replies / depth | Requirements | Reliability | Terms | Integration |
|---|---|---|---|---|---|---|---|
| yt-dlp `--write-comments` | ❌ **fails**: 0 comments | — | — | none | — | — | no comment code in `twitter.py` |
| Embed JSON (`cdn.syndication.twimg.com/tweet-result`) | ❌ **fails** for replies | — | — | none | stable | embed use | counts only (`conversation_count`, `favorite_count`) |
| GraphQL `TweetDetail` without login | ⚠️ **not run** | — | — | — | X has not shown replies to logged-out visitors since 2023 (README §7.1) | scraping | — |
| **`twscrape` 0.21.1** (chosen) | ⚠️ **installed, not run** (needs an account) | ✅ `tweet_replies()`, "Relevance" order | conversation entries; deeper levels via more cursor calls | an account's `auth_token` + `ct0` cookies ("twscrape requires authorized X/Twitter accounts") | active; tracks X's query-ID changes; rotates accounts on rate limits | scraping, against X's terms; account-lock risk | **MIT**, async pip library, fits `fetch` with a pinned version |
| `twikit` 2.3.3 | ⚠️ **installed, not run** | ✅ | `tweet.replies` + more-replies cursor | login or a saved cookies file | less active than twscrape | scraping | MIT |
| Official X API v2, pay-per-use | ⚠️ **not run** (no sign-up) | recent search `conversation_id:<id>` | rebuilt from `referenced_tweets`; sort by `like_count` ourselves | developer account + billing. Per third-party pricing pages (Dec 2026): about $0.005 per post read; Free tier closed to new sign-ups; recent search covers 7 days | official | **allowed** | simple REST |

The X prices come from third-party summaries. Check [docs.x.com](https://docs.x.com) before paying.

## What was run

All commands ran against the public samples. Output went to a temp directory and was deleted.

**1. yt-dlp comment extraction** (no cookies; TikTok also retried with `curl_cffi` impersonation):

```bash
yt-dlp --skip-download --write-comments -J '<url>' > info.json
python3 -c 'import json; d = json.load(open("info.json")); print(d.get("comment_count"), len(d.get("comments") or []))'
grep -c _get_comments yt_dlp/extractor/{tiktok,twitter,instagram,youtube/_video}.py
```

| URL | `comment_count` | comments extracted |
|---|---|---|
| tiktok.com/@hankgreen1/video/7047596209028074758 | 4396 | 0 |
| tiktok.com/@patroxofficial/video/6742501081818877190 | 4896 | 0 |
| x.com/historyinmemes/status/1790637656616943991 | 823 | 0 |
| twitter.com/captainamerica/status/719944021058060289 | 1 | 0 |

`_get_comments` exists only in the YouTube and Instagram extractors.

**2. TikTok-Api 7.3.6** (scratch venv, headless Chromium, no `ms_token`):

```python
async with TikTokApi() as api:
    await api.create_sessions(num_sessions=1, sleep_after=3, headless=True, browser="chromium")
    async for c in api.video(id=VIDEO_ID).comments(count=20): ...
```

Both samples raised `EmptyResponseException` ("TikTok returned an empty response. They are detecting you're a bot"). The library's documented answer is an `ms_token` from a logged-in browser and/or a proxy.

**3. TikTok web endpoints, called directly** (no cookies). These are the same endpoints Evil0ctal and TikTok-Api use:

| Check | Result |
|---|---|
| First page | `status_code 0`, `total` = 4396 (matches yt-dlp's `comment_count`), 19–20 comments |
| Paging | 60–79 top-level comments in 3–4 calls, under 2 s |
| Order | TikTok's ranking: high-like comments first, not strictly sorted; varies slightly between calls |
| Replies | full threads; `reply_to_reply_id` rebuilds chains up to 3 and 6 levels deep on the two samples; reply pages overlap, so dedupe by `cid` |
| Fields | `cid`, `text`, `digg_count`, `create_time` (epoch seconds), `reply_comment_total`, `user.unique_id` |

This shows the data is reachable today and what #21 can expect from any of the tools. An in-house client was **not adopted** (owner decision).

**4. X embed JSON:** `GET https://cdn.syndication.twimg.com/tweet-result?id=<id>&token=a` → HTTP 200 with the post and counts, but no replies.

**5. Not run, and why:**

- **The agent's safety check blocked these, and they were not attempted another way:**
  - X's logged-out GraphQL call;
  - twscrape and twikit without an account;
  - TikTok-Api with a different browser to get past bot detection.
- **Evil0ctal v5:** its guest mode depends on a fingerprint-spoofing browser to create identities, which falls under the same bot-evasion concern. Its recommended mode here (imported cookies) needs the owner's TikTok cookies. Its facts above come from its README and docs (`documents/en/02`, `06`, `11`).
- **Everything with cookies** (twscrape, TikTok-Api with `ms_token`, Evil0ctal with an imported identity): no cookies here. The owner can run the commands in the next section.
- **Official APIs:** need a sign-up. Docs only.

## Next steps (with the owner's cookies, outside the repo)

1. **X:** `pip install twscrape==0.21.1`.
   - Add the account from cookies: `twscrape add_cookie <name>`, then paste `auth_token=…; ct0=…`.
   - Run `twscrape tweet_replies 1790637656616943991 --limit=20`.
   - Record: count, depth reached, order, and time taken.
2. **TikTok:**
   - Bring up Evil0ctal v5 with `docker compose up` (core stack, no `browser` profile) on a non-GPU Docker host.
   - Import the TikTok cookies as an identity in its console.
   - Request comments and comment replies for the two TikTok samples.
   - Record: count, reply depth, and whether replies come back for every thread.
3. **TikTok fallback:** if Evil0ctal is too heavy or fails, run TikTok-Api with `ms_tokens=[<ms_token>]` on the same samples.
4. Update this doc's tables with the results, then wire the winner into #21. #21 keeps the X/Y trim and the `{id, author, text, likes, timestamp, replies}` shape.

## Terms and README §12

- **X:** the Terms of Service forbid crawling or scraping without prior written consent. Only the official API is allowed. twscrape with cookies carries terms risk and account-lock risk: use a separate account, and keep volume low (one post per job, `top` ≤ 50).
- **TikTok:** the Terms forbid automated extraction of data. The Research API excludes personal and commercial use. All the tools above scrape, the same kind of risk as the existing video download.
- §12 accepts that "downloading may itself break some platforms' terms" for this private research and test project. Comments are other people's text:
  - keep them inside the job directory;
  - use them only as highlight context;
  - never publish them;
  - delete them with the job (README §9).

## Owner decisions

Decided (2026-12-11):

- X uses twscrape.
- No in-house TikTok client; use a maintained repo.
- Cookies are allowed.
- yt-dlp stays the base.
- The use is research and test, not business.

Open:

1. **TikTok repo:**
   - Evil0ctal v5: best maintained, Apache-2.0, but adds Postgres and Redis containers.
   - TikTok-Api: lighter, MIT, but its comment code is maintained less often and it failed without `ms_token`.

   Recommended: Evil0ctal.
2. **X account:** a separate, throwaway account is recommended over the main one, because of the account-lock risk.
3. **Comment retention:** keep comments only for the life of the job, and use them only as highlight context?

## Open questions

- Evil0ctal and TikTok-Api with real cookies: comment count, depth and stability are unmeasured until step 2 above runs.
- **Evil0ctal without a browser:** with imported cookies, its default `signing.mode = native` signs TikTok requests in pure Python, and the `browser` profile is only for minting guest identities and an optional fallback signer. Open risk: upstream issue #852 (2026-12-11) reports stale TikTok signer constants in v5.2.0 (`SIGNING_BUILD_DRIFT`). If comments fail for that reason, wait for the fix or enable the browser fallback.
- Rate limits under sustained use are unknown for both platforms. Phase 2 saw a per-IP block on one TikTok video.
- Re-check after every twscrape or Evil0ctal upgrade, as for `docs/fetch-platforms.md`.
