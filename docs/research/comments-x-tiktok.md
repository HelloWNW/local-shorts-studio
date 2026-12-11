# Research: X and TikTok comments with reply trees (#22)

Question: how do we fill #21's `comments.json` (top-X top-level comments, reply depth Y) for **X** and **TikTok**?

- **Date:** 2026-12-11
- **Base:** yt-dlp 2026.12.06 (the `fetch` extra), as for the rest of the fetch stage.
- **Samples:** the public test posts already used in [`docs/fetch-platforms.md`](../fetch-platforms.md). No account, no cookies, no API key was used. Comment text was never printed or saved; the scripts only counted comments, measured depth and listed field names. Nothing fetched is in the repo.

## Summary

| Platform | Recommended | Fallback | Login? | Owner decision needed |
|---|---|---|---|---|
| **TikTok** | TikTok's public web comment endpoints, called through yt-dlp's networking stack. Prototype in `src/lss/fetch/comments_sources/tiktok_web.py`, off by default | Same endpoints with the owner's cookies (`COOKIES_FILE`) if they start to require login | **No** (works logged out) | Accept the terms risk of the unofficial endpoint (see below) |
| **X** | GraphQL `TweetDetail` (the call x.com makes for a post page) with the owner's cookies (`auth_token` + `ct0`), via `twscrape` (MIT) or a small client of ours | Official X API, pay-per-use (search by `conversation_id`) | **Yes**: replies need a logged-in session or a paid API | Which account's cookies, or paying for the API; terms risk |

yt-dlp itself returns **no comments** for either platform (see below). "yt-dlp as base" therefore means: keep yt-dlp for video and metadata, and reuse its networking (cookie file, proxy) for the comment calls.

## Comparison: TikTok

| Method | Result | Top-level | Replies / depth | Ranking, likes, time, author | Requirements | Reliability | Terms | Integration |
|---|---|---|---|---|---|---|---|---|
| yt-dlp `--write-comments` | ❌ **fails**: 0 comments | — | — | `comment_count` only | none | — | — | the extractor has no comment code (`_get_comments` is absent from `tiktok.py`) |
| Web endpoints `/api/comment/list/` + `/api/comment/list/reply/` | ✅ **works** | ✅ paged, 20 per call | ✅ full thread; `reply_to_reply_id` gives the real tree; depths 3–6 seen on the samples | TikTok's own "top" order; `digg_count`, `create_time`, `user.unique_id` | none (also worked with plain `urllib`, no impersonation) | undocumented; can change or start to need signing/cookies; Phase 2 saw a per-IP block on one video | scraping, outside TikTok's official APIs | stdlib or yt-dlp opener; ~150 lines; MIT |
| Research API (video comment list) | ⛔ **not usable** (requirements read, not run) | ✅ | ✅ (`parent_comment_id`) | likes, reply count, time | an approved research project at an eligible (academic / non-profit) organisation in an eligible region, plus ethics approval. The FAQ says creators, advertisers and commercial users are **not eligible** | official | official | easy, but we can't get access |
| Display API / Login Kit | ⛔ **no comment endpoint** (docs read) | — | — | — | app review | — | — | — |
| `TikTokApi` (davidteather, MIT) | ⚠️ **not run** | ✅ | replies via `comment.replies()` | likes, time | Playwright + Chromium, an `ms_token` cookie from a TikTok browser session | breaks with TikTok web changes; heavy | scraping | Python, but adds a browser to `fetch`; no gain over the direct endpoints today |
| Headless browser with the owner's cookies | ⚠️ **not run** | ✅ (as the page shows) | the app shows 2 levels | as shown | Playwright/Chromium + cookies | most fragile (DOM changes, bot checks), slow, adds ~400 MB to the image | scraping | last resort only |

## Comparison: X

| Method | Result | Top-level | Replies / depth | Ranking, likes, time, author | Requirements | Reliability | Terms | Integration |
|---|---|---|---|---|---|---|---|---|
| yt-dlp `--write-comments` | ❌ **fails**: 0 comments | — | — | `comment_count` only | none | — | — | no comment code in `twitter.py` |
| Embed JSON (`cdn.syndication.twimg.com/tweet-result`) | ❌ **fails** for replies | — | — | the post only: `conversation_count`, `favorite_count` | none | stable (powers embeds) | embed use | useful for counts only |
| GraphQL `TweetDetail` without login (guest token) | ⚠️ **not run** (see "What was run") | — | — | — | — | X has not shown replies to logged-out visitors since 2023; README §7.1 already says "replies generally not available" | scraping | — |
| GraphQL `TweetDetail` **with the owner's cookies** | ⚠️ **not run** (no cookies here) | ✅ "Relevance" (= top) order | ✅ conversation modules; deeper levels need extra cursor calls | likes, time, author | `auth_token` + `ct0` cookies of a logged-in account | query IDs and feature flags change every few weeks; per-account rate limits; account-lock risk | scraping, against X's terms | moderate: `twscrape` or our own small client |
| `twscrape` 0.21.1 (MIT) | ⚠️ **installed, not run** | ✅ `tweet_replies()` | conversation entries | likes, time, author | needs accounts ("twscrape requires authorized X/Twitter accounts"); set up from `auth_token` + `ct0` cookies | active; tracks query-ID changes; rotates accounts on rate limits | scraping; its README notes X discourages multiple accounts | async Python library, pure pip, fits `fetch` |
| `twikit` 2.3.3 (MIT) | ⚠️ **installed, not run** | ✅ | `tweet.replies` + more-replies cursor | likes, time, author | `client.login(...)` or a saved cookies file | less active than twscrape | scraping | async Python library |
| Official X API v2, pay-per-use | ⚠️ **not run** (no sign-up allowed) | via recent search `conversation_id:<id>` | `referenced_tweets` rebuilds the tree; no "top" order (sort by `like_count` ourselves) | likes, time, author | developer account + billing. Third-party pricing pages (Dec 2026): about $0.005 per post read; Free tier closed to new sign-ups; Basic/Pro only for existing subscribers. Recent search covers 7 days | official, stable | **allowed** | simple REST; the key would live in `.env` |
| Headless browser with the owner's cookies | ⚠️ **not run** | ✅ | as the page shows | as shown | Playwright/Chromium + cookies | most fragile; slow | scraping | last resort only |

The X prices and tiers come from third-party summaries, not X's own docs. Check [docs.x.com](https://docs.x.com) before paying.

## What was run

All commands ran against the public samples. Output went to a temp directory and was deleted.

**1. yt-dlp comment extraction, both platforms** (no cookies; TikTok also retried with `curl_cffi` impersonation):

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

`_get_comments` exists only in the YouTube and Instagram extractors. The verbose log confirms that the TikTok extractor never calls a comment endpoint.

**2. TikTok web endpoints** (no cookies):

```text
GET https://www.tiktok.com/api/comment/list/?aid=1988&aweme_id=<video>&count=20&cursor=<c>
GET https://www.tiktok.com/api/comment/list/reply/?aid=1988&item_id=<video>&comment_id=<cid>&count=20&cursor=<c>
Header: Referer: https://www.tiktok.com/
```

| Check | Result |
|---|---|
| First page | `status_code 0`, `total` = 4396 (matches yt-dlp's `comment_count`), 19–20 comments, `has_more 1` |
| Paging | 60–79 top-level comments in 3–4 calls, 1.3–1.8 s |
| Order | TikTok's ranking: high-like comments first but not strictly sorted (e.g. 28462, 28260, 17156, 13413, 11558, 7185, 7896 …); varies slightly between calls |
| Replies | every thread fully fetchable; `reply_id` = top-level `cid`; `reply_to_reply_id` = the reply being answered (`"0"` = direct). 10 of 12 targets resolved within one page; the rest fall back to the top-level comment |
| Depth (rebuilt) | reply-to-reply chains up to 3 levels on one sample, 6 on the other |
| Duplicates | reply pages overlap (48 rows for a 20-reply thread): dedupe by `cid` |
| Fields | `cid`, `text`, `digg_count`, `create_time` (epoch seconds), `reply_comment_total`, `user.unique_id` / `nickname`, `comment_language`, `is_author_digged`, `stick_position` |
| Without impersonation | same results with stdlib `urllib` and a browser User-Agent |
| Prototype end to end | `fetch_comments(id, top=20, depth=2)`: 20 top-level, 17–20 with replies, ~180 direct replies, depth 3 / 5, ~9 s per video |

**3. X embed JSON:** `GET https://cdn.syndication.twimg.com/tweet-result?id=<id>&token=a` → HTTP 200 with `conversation_count`, `favorite_count`, `text`, `user`, `mediaDetails`, `video` …, but no replies.

**4. Not run, and why:**

- **X guest-token GraphQL (`TweetDetail` without login):** it calls X's internal API with the web client's built-in token. The agent's safety check blocked it as unauthorized access, so it was not run. It is expected to return the post without replies: X has hidden replies from logged-out visitors since mid-2023, and README §7.1 says the same.
- **twscrape / twikit:** installed in a scratch venv; versions and licenses checked from package metadata. Both need an account by design, and the task rules forbid sign-ups and cookies here. A no-account run was also blocked by the same safety check. The requirements above come from their READMEs and source (`TweetDetail` with `rankingMode: "Relevance"`).
- **X with cookies, TikTok with cookies, TikTokApi, browser automation:** these need the owner's cookies or session. Not run.
- **Official APIs:** need a sign-up (X: developer account + billing; TikTok Research: an approved research project). Documented from official docs and pricing pages only.

## Recommendation

### TikTok: web endpoints, no login (prototype included)

- Use `lss.fetch.comments_sources.tiktok_web.fetch_comments(video_id, top, depth)`. Enable it with `LSS_COMMENTS_TIKTOK_WEB=1`.
- It returns #21's node shape `{id, author, text, likes, timestamp, replies}`. #21 still does the final X/Y trim and any re-sort by likes.
- It requests only what it needs: `top` comments, reply threads only when `depth >= 1`, and at most `max_replies_per_comment` per thread.
- When yt-dlp is installed, HTTP goes through its opener, so `COOKIES_FILE` and proxy settings apply. Without yt-dlp it falls back to stdlib `urllib`.
- On failure (non-zero `status_code`, HTTP 403, empty body), #21 should leave `comments.json` empty with a reason, as for other platforms.
- **Fallback:** the same calls with the owner's TikTok cookies (`default_get_json(cookies_file=...)`). If TikTok later requires signed URLs (`X-Bogus` / `msToken`), the next step is `TikTokApi` or a headless browser. Both add a browser to the `fetch` image.

### X: logged-in GraphQL with the owner's cookies; official API as fallback

- Nothing works without login. Replies come either from x.com's own `TweetDetail` call with a logged-in session, or from the paid official API.
- **Recommended:** `TweetDetail` with the owner's cookies and ranking "Relevance" (= top), through `twscrape`:
  - It's MIT and maintained.
  - It tracks X's query-ID changes and handles rate limits.
  - It is pinned in the `fetch` image and set up from a cookie string read from `COOKIES_FILE`.
- Use a **separate, throwaway account**, not the owner's main account. Logged-in scraping can get an account locked.
- Keep volume low: one post per job, `top` ≤ 50, a few cursor calls.
- **Fallback:** the official X API, pay-per-use. Search `conversation_id:<id>`, rebuild the tree from `referenced_tweets` and sort by `like_count`. It costs money per post read and only covers the last 7 days without full-archive search. It is the only option within X's terms.
- **Prototype:** none for X, because both paths need an owner decision first.

## Terms and README §12

- **X:** the Terms of Service forbid crawling or scraping without prior written consent. Only the official API is allowed. The cookie path carries both terms risk and account-lock risk.
- **TikTok:** the Terms forbid automated extraction of data from the platform. The official comment API (Research API) is closed to commercial and personal use. The web-endpoint path carries terms risk, the same kind as the existing video download.
- §12 already accepts that "downloading may itself break some platforms' terms" for this private experiment. Comments add a privacy point: they are other people's text. Keep them inside the job directory, use them only as context for highlight selection, never publish them, and delete them with the job (README §9).

## Owner decisions

During this task (2026-12-11) the owner said that giving X and TikTok cookies is fine if needed, and that building on yt-dlp is a good idea. Still open:

1. **TikTok:** turn on the web-endpoint source by default (`LSS_COMMENTS_TIKTOK_WEB=1`) despite the terms risk? Recommended: yes, for this private use.
2. **X, path:** cookies of a throwaway account, or the official API?
   - Cookies: free, but against X's terms; may break or get the account locked.
   - API: paid per read, allowed, 7-day search window.

   Recommended: cookies first; move to the API only if the cookie path breaks often.
3. **X, account:** which account's cookies? A throwaway is recommended. They go into `COOKIES_FILE`, mounted read-only into `fetch`, and are never committed.
4. **X, client:** `twscrape` as a pinned dependency, or our own small client? Recommended: `twscrape`.
5. **Comment retention:** OK to keep comments only for the life of the job and use them only as highlight context (never in uploads)?

## Open questions

- How often do X query IDs and TikTok's comment endpoints change? Re-run these checks after every yt-dlp or twscrape upgrade, as for `docs/fetch-platforms.md`.
- No TikTok rate limit was hit at this volume (a few dozen calls). The limit under sustained use is unknown. The Phase 2 per-IP block on one video suggests IP-level blocking exists.
- Would yt-dlp upstream accept a TikTok `_get_comments` built on these endpoints? That would let us drop our module later.
