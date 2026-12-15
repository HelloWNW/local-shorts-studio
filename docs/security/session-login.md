# Security: session-login (remote-browser login, #26)

`session-login` lets the owner refresh the X, TikTok and Instagram sessions that the comment sources need (#22, #21) **from a phone**. A real Chromium runs in an isolated container and is shown in a web page behind Cloudflare Access. The owner logs in normally, then taps **Save session**. The service keeps only that platform's cookies and writes them **encrypted** to the session store. Nobody copies cookies by hand.

Isolation is the primary requirement. This document covers:

- the threat model;
- every control, and the check that proves it;
- local and phone use;
- the Cloudflare setup.

Code: `services/session-login/` (images, egress proxy, page), `src/lss/sessions/` (store, crypto, cookies, controller), `compose/session-login.yaml`.

## 1. Components

```mermaid
flowchart LR
  phone["Owner's phone<br/>(browser)"]
  cf[("Cloudflare Access<br/>login.example.com")]
  sites[("x.com / tiktok.com / instagram.com<br/>+ their CDNs")]

  subgraph tunnel_net["lss-login-tunnel (internet)"]
    cfd["cloudflared-login<br/>(own tunnel)"]
  end
  subgraph ui["lss-session-ui (internal)"]
    sl["session-login<br/>controller + Xvnc + Chromium"]
  end
  subgraph px["lss-session-proxy (internal)"]
    check["session-check<br/>(one-shot)"]
  end
  subgraph eg["lss-session-proxy + lss-session-egress"]
    proxy["egress-proxy<br/>squid allowlist"]
  end

  store[("lss-sessions volume<br/>&lt;platform&gt;/session.enc")]
  status[("lss-session-status volume<br/>&lt;platform&gt;.json")]

  phone -- "HTTPS (Access login)" --> cf --> cfd -- "HTTP :8080" --> sl
  sl -- "CONNECT :443 only" --> proxy --> sites
  check -- "CONNECT :443" --> proxy
  sl -- "write (public key only)" --> store
  check -- "read (private key)" --> store
  check -- write --> status
  status -. "read-only" .-> sl
```

| Container | Image | Networks | Holds |
|---|---|---|---|
| `session-login` | `services/session-login/Dockerfile` (Debian trixie-slim, digest-pinned) | `lss-session-ui`, `lss-session-proxy`. **Both are `internal: true`**, so there is no default route | `SESSION_PUBLIC_KEY` (public), Access team domain and AUD tag (not secret) |
| `egress-proxy` | `services/session-login/egress/Dockerfile` (Alpine, digest-pinned, squid) | `lss-session-proxy`, `lss-session-egress` | nothing |
| `cloudflared-login` (profile `tunnel`) | `cloudflare/cloudflared` (tag + digest) | `lss-session-ui`, `lss-login-tunnel` | `CLOUDFLARE_LOGIN_TUNNEL_TOKEN` |
| `session-check` (one-shot, profile `check`) | same image as `session-login` | `lss-session-proxy` | `SESSION_ENCRYPTION_KEY` (private) |
| `session-ui-local` (dev only, profile `local`) | same image as `egress-proxy` (socat) | `lss-session-ui`, `lss-session-local` | nothing; publishes `127.0.0.1:8090` |

None of these containers joins `lss-internal`. `session-login` shares no network with the inference slots, the orchestrator, the fetch container or the host.

Inside `session-login`, one Python process (the controller) serves the page, the API and the WebSocket. It starts the browser **on demand**, when the owner opens the page and taps **Start browser**. The browser stack is:

- TigerVNC `Xvnc`, bound to `127.0.0.1:5901`;
- `matchbox-window-manager`;
- Chromium.

The controller talks to Chromium over `--remote-debugging-pipe`, so there is no DevTools TCP port. The page embeds noVNC, which connects to the controller's `/websockify`, and the controller bridges that to `127.0.0.1:5901`.

The container itself stays up. It is only the small controller until the browser starts. "Starts on demand" applies to the browser stack, because starting containers from a web request would need the Docker socket, which is forbidden.

### 1.1 Why this stack

| Option | Isolation fit | Mobile | Through Cloudflare Tunnel | License | Size (approx.) | Maintenance |
|---|---|---|---|---|---|---|
| **Own image: Debian + TigerVNC + noVNC + Chromium (chosen)** | ✅ non-root from PID 1, read-only rootfs, `cap_drop: ALL`; Chromium's own sandbox on (seccomp note in §3.1) | noVNC: touch, on-screen keyboard, `resize=remote` | ✅ one HTTP + WebSocket port | noVNC MPL-2.0, TigerVNC GPL-2.0, Chromium BSD; all used unmodified as separate programs | ~1.7 GB (CJK fonts included) | Debian security updates for Chromium; we own one Dockerfile |
| linuxserver/chromium (KasmVNC / Selkies base) | ❌ s6 init starts as root and drops privileges; its docs ask for `seccomp=unconfined` for the Chromium sandbox | good | ✅ | GPL-3.0 | ~1.5 GB | very active |
| kasmweb/chromium | ⚠️ made for the Kasm Workspaces platform; standalone use is secondary | good | ✅ | mixed (KasmVNC GPL-2.0) | 2–3 GB | active |
| m1k1o/neko | ❌ its Chromium images document `cap_add: SYS_ADMIN`; media is WebRTC over a UDP port range, which a Cloudflare Tunnel does not carry (needs TURN or open ports) | best | ❌ without TURN | Apache-2.0 | ~1 GB | active |

The three ready-made images each break at least one must-have item: root init, a disabled or unconfined sandbox, or extra open ports. Our own image is small to maintain: one Dockerfile on Debian packages. No owner decision was needed.

## 2. Threat model

### 2.1 Assets

1. **Platform sessions**: X `auth_token` + `ct0`, TikTok `sessionid`, Instagram `sessionid` + `csrftoken` + `ds_user_id`, and related cookies. Whoever holds them *is* the owner on that platform.
2. **Other project secrets**: the YouTube refresh token, `TOKEN_ENCRYPTION_KEY`, DeepL key, the MCP tunnel token, models and job data on `lss-internal`.
3. **The home network**: LAN devices, the host, the GPU server.

### 2.2 Actors

| Actor | Can reach | Wants |
|---|---|---|
| Anyone on the internet | `login.example.com` at Cloudflare only | a remote browser, the sessions |
| The owner, after Cloudflare Access | the page and API, through `cloudflared-login` | log in, save sessions |
| A hostile or compromised web page loaded in Chromium (ads, a phishing redirect, an exploit) | the renderer sandbox; network only through the allowlist proxy | escape to the container, the LAN or other services; steal cookies |
| A compromised `session-login` container (browser sandbox escape plus code execution) | `egress-proxy:3128` (allowlist), `cloudflared-login` on `lss-session-ui`, the store volume (write), the status volume (read) | pivot to LAN or `lss-internal`; read stored sessions; read other secrets |
| A compromised consumer (fetch / TikTok sidecar) | its own platform's subdirectory of the store, read-only; the status volume, read-only; the usage volume, read-write | other platforms' sessions |

### 2.3 Who can reach what

| From \ To | Internet | Allowlisted login domains | LAN / host | `lss-internal` | `session-login` UI | Session store |
|---|---|---|---|---|---|---|
| Internet | — | — | ❌ (no open ports) | ❌ | only through Cloudflare Access | ❌ |
| `cloudflared-login` | Cloudflare edge | (not used) | not needed; its tunnel network is a normal bridge | ❌ not attached | ✅ | ❌ |
| `session-login` | ❌ no route | ✅ via proxy, `CONNECT :443` only | ❌ no route; proxy denies private addresses | ❌ not attached | (itself) | write only (public key) |
| Chromium page JS | ❌ | ✅ via proxy | ❌ | ❌ | ❌ loopback goes to the proxy (`<-loopback>`), which denies it | ❌ |
| `egress-proxy` | ✅ (needed to forward) | ✅ | ❌ denied by squid `dst` ACL | ❌ not attached | ❌ not attached | ❌ |
| `session-check` | ❌ | ✅ via proxy | ❌ | ❌ | ❌ | read (private key) |

### 2.4 Threats and controls

| Threat | Control |
|---|---|
| Unauthenticated use of the browser | Cloudflare Access (owner's identity only, short session) **and** the controller checks the Access JWT on every request and WebSocket (signature, `aud`, `iss`, `exp`, optional email allowlist). Local dev uses a one-time token instead |
| Cross-site requests / WebSocket hijacking | `Origin` must match `Host` on every POST and on the WebSocket upgrade; the dev session cookie is `HttpOnly`, `SameSite=Strict` |
| Page JS reaching the controller or Xvnc on loopback | Chromium runs with `--proxy-bypass-list=<-loopback>`, so loopback requests go to the proxy, which refuses them; DevTools uses a pipe, not a port |
| Renderer exploit | Chromium's own sandbox (user and PID namespaces plus seccomp-bpf) stays on; never `--no-sandbox` |
| Sandbox escape → container | non-root uid 10001, `cap_drop: ALL`, `no-new-privileges`, read-only rootfs, tmpfs `noexec`, pids/memory/CPU limits, no Docker socket, no GPU, no host mounts |
| Container → LAN / host / `lss-internal` | both of its networks are `internal: true` (no default route); it is not attached to `lss-internal`; the proxy is the only way out, and the proxy denies RFC 1918, loopback, link-local, CGNAT and IPv6 ULA destinations |
| Data exfiltration to arbitrary hosts | domain allowlist, `CONNECT` to port 443 only, no plain HTTP. Residual: the allowlisted platforms themselves can carry data (for example, a post) |
| DNS exfiltration | Chromium resolves nothing itself (the proxy resolves). The integration check also proves that Docker's resolver on the internal networks does not resolve outside names |
| Stored sessions read by a compromised `session-login` | sealed-box encryption: `session-login` holds only the **public** key and cannot decrypt the store, including what it wrote itself |
| Session of platform A read by the platform B consumer | one directory per platform; consumers mount only their subdirectory, read-only; optional per-platform key pairs |
| Cookie values leaking | values never enter logs, errors, API responses or the audit log (only platform, action, time, success); a redacting log filter as a second line; synthetic cookies only in tests |
| A browser profile that outlives the session | the profile lives in tmpfs, is wiped on **Stop**, on idle timeout, on the maximum session age and on shutdown; incognito is disabled so that nothing hides from the wipe |
| Other secrets visible to `session-login` | no `env_file`; the compose file lists its environment variables explicitly; no secret volumes; checked by the tests |
| Supply chain | base images pinned by digest; Debian/Alpine packages from the distribution; CI builds the images and scans them with Trivy |

## 3. Controls in detail

### 3.1 Container hardening (`compose/session-login.yaml`)

- `user: "10001:10001"`, `read_only: true`, `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true, seccomp=…]`, `privileged: false`.
- tmpfs: `/tmp` (X socket), `/run/lss` (home, profile, one-time token; `uid=10001`, mode 0700). Docker's tmpfs default is `noexec,nosuid,nodev`. `/dev/shm` is sized by `shm_size`.
- `mem_limit`, `cpus`, `pids_limit`. Chromium needs a few hundred threads, so `pids_limit` is 1024.
- No `devices`, no GPU reservation, no `/var/run/docker.sock`, no bind mounts. The only volumes are `lss-sessions` (rw) and `lss-session-status` (ro).
- Chromium policies (`services/session-login/chromium-policy.json`): no `file://`, no DevTools, no downloads, no password manager or sign-in/sync, no incognito, no camera, microphone or geolocation.
- **Seccomp, and why it is custom.** Docker's default seccomp profile allows `clone`/`unshare` with namespace flags, and `chroot`, only for containers that hold `CAP_SYS_ADMIN` or `CAP_SYS_CHROOT`. With `cap_drop: ALL`, Chromium cannot create its sandbox and refuses to start ("No usable sandbox!"). The usual workarounds are worse: `--no-sandbox`, `seccomp=unconfined`, or `SYS_ADMIN`.
  - `services/session-login/seccomp-chromium.json` is Docker's default profile plus one rule. The rule allows `clone`, `unshare` and `chroot` without those capabilities.
  - The kernel still limits these calls to *unprivileged user namespaces*. Inside the user namespace, Chromium gets capabilities that are not real on the host.
  - `services/session-login/make_seccomp.py` rebuilds the file from a pinned moby revision. The test suite checks that the file differs from the default only by that rule.
  - The host kernel must allow unprivileged user namespaces. Docker Desktop and WSL2 do.
  - On Ubuntu 23.10 or later with AppArmor, `kernel.apparmor_restrict_unprivileged_userns=1` can block this. Either set it to 0 on the Docker host, or give the container an AppArmor profile that allows `userns` (CI does the former).

### 3.2 Network

Networks are defined in `compose/session-login.yaml`:

| Network | `internal` | Members |
|---|---|---|
| `lss-session-ui` | yes | `session-login`, `cloudflared-login`, `session-ui-local` (dev) |
| `lss-session-proxy` | yes | `session-login`, `egress-proxy`, `session-check` |
| `lss-session-egress` | no | `egress-proxy` |
| `lss-login-tunnel` | no | `cloudflared-login` |
| `lss-session-local` | no | `session-ui-local` (dev, publishes `127.0.0.1:8090` only) |

`egress-proxy` runs squid as non-root with a read-only rootfs. `services/session-login/egress/squid.conf`:

- allows only `CONNECT` to port 443;
- allows only domains listed in `allowlist.txt`;
- denies destinations in private, loopback, link-local, CGNAT and ULA ranges **after** DNS resolution, which blocks DNS rebinding;
- caches nothing and logs host:port only, never paths or headers.

The allowlist covers:

- X: `x.com`, `twitter.com`, `twimg.com`, `t.co`;
- X's captcha provider: `arkoselabs.com`;
- TikTok: `tiktok.com`, `tiktokv.com`, `tiktokcdn.com`, `tiktokcdn-us.com`, `ttwstatic.com`, `ibytedtos.com`, `ibyteimg.com`, `byteoversea.com`, `tiktokw.us`;
- Instagram: `instagram.com`, `cdninstagram.com`. Loading the login page (nothing typed) used only `www.instagram.com` and `static.cdninstagram.com`. The proxy refused `www.facebook.com` and `accounts.meta.com`; they serve "Log in with Facebook" and Meta's account features, which a password login does not need, so they stay off the list;
- `cloudflareaccess.com`, for the Access public keys.

⚠️ The login CDN list is unverified, because nobody may log in during development. If a login page breaks, run `docker compose -f compose/session-login.yaml logs egress-proxy | grep DENIED`, add the missing domain, and record the change here.

### 3.3 Access

- Cloudflare Access on a **separate hostname** (`login.example.com`) from the MCP endpoint, with its **own tunnel**, so that `cloudflared-login` never joins `lss-internal`.
- Identity: GitHub (an OAuth app) is the only login method; the GitHub account is protected with a passkey. The policy allows only the owner's email. The Access session lasts 1 hour and uses an HttpOnly, `SameSite=Strict` cookie with a binding cookie. The browser's own limits (10 minutes idle, 30 minutes max, below) are shorter, so a still-valid Access session never keeps a browser alive.
- The tunnel ingress also enforces Access (*Protect with Access*): `cloudflared-login` drops requests without a valid Access token before they reach `session-login`.
- In the controller (`LSS_LOGIN_AUTH=access`): every request needs a valid `Cf-Access-Jwt-Assertion` header or `CF_Authorization` cookie. The controller checks:
  - the RS256 signature against the team's published keys;
  - `aud` = `ACCESS_AUD`;
  - `iss` = `https://<team>.cloudflareaccess.com`;
  - `exp` / `nbf`;
  - the email, if `ACCESS_ALLOWED_EMAILS` is set (recommended: a second, independent check, so a too-broad Access policy alone does not open the page).
- The page's CSP allows no inline script. noVNC's `vnc.html` has one inline module; the controller hashes it at startup and allows exactly that hash, not `'unsafe-inline'`.
- Local dev (`LSS_LOGIN_AUTH=token`): a random one-time token is written to `/run/lss/login-token` (tmpfs, 0600). `/login?token=…` exchanges it for an `HttpOnly; SameSite=Strict` cookie, and a new token is written.
- The browser stops and its profile is wiped after `LSS_LOGIN_IDLE_SECONDS` (default 600) without user input on the page, and after `LSS_LOGIN_MAX_SECONDS` (default 1800) in any case.

### 3.4 Secrets and the session store

- **Encryption:** X25519 sealed box. For each write:
  - a fresh ephemeral key pair is made;
  - ECDH with the recipient's public key;
  - the shared secret goes through HKDF-SHA256 (info `lss-session-store-v1`);
  - the payload is encrypted with AES-256-GCM, with the platform name as associated data, so a file moved to another platform's slot does not decrypt.
- **Why not reuse `TOKEN_ENCRYPTION_KEY`:** it is symmetric. A container that can write with it can also read with it. That breaks "`session-login` can write sessions but cannot read other secrets", and it would let a compromised `session-login` decrypt the YouTube token if it ever saw the file.
- **Keys:** `lss sessions keygen` prints a key pair.
  - `SESSION_ENCRYPTION_KEY` (private) goes only to consumers and `session-check`.
  - `SESSION_PUBLIC_KEY` goes to `session-login` and to `lss sessions import`.
  - Optional per-platform pairs (`SESSION_PUBLIC_KEY_X`, `SESSION_ENCRYPTION_KEY_X`, ...) take precedence over the shared pair. Use them if each consumer should hold only its own key.
- **Layout:** one directory per platform:

  ```
  lss-sessions/
    x/session.enc        sealed cookies (JSON list), 0640
    x/meta.json          saved_at, source (browser|upload|import), cookie count; no names, no values
    tiktok/...
    instagram/...
    audit.log            ts, platform, action, ok
  lss-session-status/
    x.json               state (ok|expired|missing|unknown|error), checked_at, reason
  lss-session-usage/     written by consumers, read by session-login (nothing secret)
    instagram/last_use.json   used_at, result (ok|expired|rate_limited|error), reason, consumer
  lss-session-requests/  "Check now" requests: <platform>.json with requested_at (session-login writes,
                         session-checker takes)
  ```
- **Consumers** mount only their platform, read-only, with compose `volume.subpath` (Docker Engine 26 or later):

  ```yaml
  volumes:
    - type: volume
      source: lss-sessions
      target: /sessions/x
      read_only: true
      volume: { subpath: x }
  ```
- **Consumer: fetch (Instagram comments, `compose/fetch-sessions.yaml`).** The fetch service is the first consumer. It gets:
  - `lss-sessions` subpath `instagram`, read-only, and only `SESSION_ENCRYPTION_KEY_INSTAGRAM`. Use a per-platform key pair (`lss sessions keygen --platform instagram`) so this key opens nothing else; with the shared pair, the subpath mount is what keeps the other platforms away;
  - `lss-session-status`, read-only (a session the checker found expired is not used);
  - `lss-session-usage`, read-write: one `last_use.json` per platform with a time, a result and a short reason. A compromised fetch could write a false "expired" there: that only stops its own use of a session and shows on the page; it cannot read or change a session.
  - The cookies are used only for the comment requests to `www.instagram.com` (`docs/fetch-platforms.md`). The fetch service's egress is the main stack's, not this proxy. Cookie values stay in memory: errors carry an HTTP status or an exception type, never a header.
- **Never logged:** cookie values never appear in logs, exceptions, API responses or the MCP output.
  - `CookieError` messages name cookies by name only.
  - The controller's responses list missing cookie *names*.
  - `lss.sessions.redact.RedactingFilter` masks `Cookie:` / `Set-Cookie:` headers, known session cookie assignments and any registered secret value.
  - The audit log holds only `ts`, `platform`, `action`, `ok`.
- **Upload path for a computer:** `POST /api/upload/<platform>` takes a Netscape `cookies.txt` (at most 256 KiB), behind the same auth. A local alternative is `lss sessions import <platform> cookies.txt`.
  - Validation: every line must be well formed.
  - Only that platform's domains are kept; other domains are dropped and counted.
  - The required cookies must be present and not expired.
  - The result is sealed exactly like a browser save.

### 3.5 Images

- `debian:trixie-slim` and `alpine` are pinned by tag **and** digest in the Dockerfiles. `cloudflare/cloudflared` is pinned the same way in the compose file.
- Packages come from Debian/Alpine and are rebuilt on each image build to pick up security fixes (Chromium is updated often).
- CI (`.github/workflows/session-login.yml`) builds both images, runs the isolation checks and scans the images with Trivy (fails on fixable CRITICAL findings).

## 4. Verification

### 4.1 Automated (unit, CI)

`pytest` (no Docker needed):

| File | Proves |
|---|---|
| `tests/test_sessions_crypto.py` | seal/open round-trip, wrong key fails, platform binding, tampering detected, public key cannot open |
| `tests/test_sessions_cookies.py` | per-platform extraction from synthetic browser cookies (lookalike domains like `notx.com` rejected), Netscape parsing and validation |
| `tests/test_sessions_store.py` | one file per platform, atomic write, status merge, consumer load never raises |
| `tests/test_sessions_redact.py` | no cookie value in logs, errors, audit lines or API responses |
| `tests/test_sessions_access.py` | Access JWT: good token, wrong `aud`/`iss`, expired, bad signature, email allowlist |
| `tests/test_sessions_web.py` | controller API with a fake browser: auth on every route and the WebSocket, origin check, save, upload, status, idle wipe |
| `tests/test_session_login_compose.py` | static checks on `compose/session-login.yaml`: hardening keys, no ports, networks internal, no `env_file`, digests pinned, seccomp = default + namespace rule |
| `tests/test_sessions_browser.py` | Chromium flags: never `--no-sandbox`, proxy and `<-loopback>` set, pipe not port |

### 4.2 Automated (Docker, `integration`)

`tests/test_session_login_isolation.py`, marked `integration`. It is skipped unless `LSS_DOCKER_TESTS=1` and Docker is available. It runs on any non-GPU Docker host:

```bash
LSS_DOCKER_TESTS=1 .venv/bin/pytest -m integration tests/test_session_login_isolation.py -v
```

It brings up `compose/session-login.yaml` with the `local` profile, plus a stand-in for an `lss-internal` service (`tests/fixtures/session-login-isolation.yaml`), and checks:

| Check | How |
|---|---|
| no host ports on `session-login` / `egress-proxy` | `docker inspect` `PortBindings` and `NetworkSettings.Ports` |
| read-only rootfs | `HostConfig.ReadonlyRootfs` and a failed write to `/` |
| non-root | `Config.User` = 10001, `id -u` ≠ 0 |
| all capabilities dropped | `CapDrop` = `ALL`, `CapAdd` empty, `CapEff` = 0 in `/proc/self/status` |
| `no-new-privileges`, custom seccomp, not privileged | `HostConfig.SecurityOpt`, `Privileged` |
| limits, no GPU, no Docker socket, no bind mounts | `Memory`, `NanoCpus`, `PidsLimit`, `DeviceRequests`, `Mounts` |
| no other secrets | the container's environment holds no `*_KEY`/`*_TOKEN`/`*_SECRET` except `SESSION_PUBLIC_KEY` |
| cannot reach `lss-internal` | TCP connect to the stand-in on `lss-internal` fails (its name does not resolve, and its IP has no route) |
| cannot reach LAN / host | no default route; TCP to the egress network gateway, a private address and `host.docker.internal` fails |
| proxy denies non-allowlisted and private targets | `CONNECT example.com:443` → 403; `CONNECT` to a private IP → 403; plain `GET http://x.com/` → 403 |
| proxy allows the login domains | `CONNECT x.com:443` → 200 (skipped without internet) |
| no outside DNS | resolving `example.com` inside `session-login` fails |
| Chromium sandbox on | after **Start browser**, Chromium is running and its command line has no `--no-sandbox` (Chromium refuses to run without a usable sandbox) |
| page loads | `GET /` through `session-ui-local` returns the control page after the one-time-token login |
| profile wiped | after **Stop**, the profile directory under `/run/lss` is gone |

### 4.3 Manual checks

```bash
docker compose -f compose/session-login.yaml config | grep -nE 'ports:|privileged: true|docker.sock|env_file'  # only session-ui-local's 127.0.0.1 port
docker compose -f compose/session-login.yaml exec session-login sh -c 'cat /proc/net/route; grep Cap /proc/self/status'  # no default route, Cap* 0
```

### 4.4 Results (2026-12-12, non-GPU dev machine, Docker Desktop)

- `pytest`: all unit and static tests pass (no Docker needed).
- `LSS_DOCKER_TESTS=1 pytest -m integration tests/test_session_login_isolation.py`: **18 passed**. That covers every row of the table in 4.2, plus:
  - the negative control: under Docker's default seccomp profile, Chromium exits with "No usable sandbox!";
  - each renderer showed three `NSpid` levels (container, sandbox zygote, renderer), so the namespace sandbox is active;
  - Save with nobody logged in returns 422 with the missing cookie names only;
  - a synthetic `cookies.txt` upload lands only as a sealed file, and its values are in no log.
- Manual, phone-sized viewport (390×844, touch):
  - one-time-token login → **Start browser** → the noVNC view resized to the phone width → **Open X login** showed X's login page through the proxy;
  - the proxy log showed `abs.twimg.com` tunnelled and `accounts.google.com`, `update.googleapis.com` and a `sentry.io` endpoint refused;
  - nothing was typed into the page, and no account was used.
- Found and fixed during these runs:
  - squid stores IPv4 as mapped IPv6, so a `::ffff:0:0/96` entry in the private-range list meant "deny everything". The proxy failed closed, and the test that expects `CONNECT x.com:443` → 200 caught it;
  - noVNC requests `/novnc/websockify`, which is now a guarded alias of `/websockify`.

## 5. Running it

### 5.1 Keys and `.env`

```bash
.venv/bin/lss sessions keygen     # prints SESSION_PUBLIC_KEY=... and SESSION_ENCRYPTION_KEY=...
```

Put both lines in `.env`. The compose file gives `session-login` only the public key.

### 5.2 Local (no Cloudflare)

```bash
docker compose -f compose/session-login.yaml --profile local up -d --build
docker compose -f compose/session-login.yaml exec session-login cat /run/lss/login-token
# open http://127.0.0.1:8090/login?token=<token>
```

The `local` profile starts `session-ui-local`, a socat forwarder that stands where `cloudflared-login` stands. `session-login` itself publishes nothing. Set `LSS_LOGIN_AUTH=token` in `.env` for local use; the default is `access`.

### 5.3 Phone walkthrough (after §6)

1. Open `https://login.example.com` on the phone. Cloudflare Access sends you to GitHub; sign in there with your passkey (and approve the OAuth app the first time).
2. The control page opens. Tap **Start browser**. After a few seconds Chromium appears in the page.
3. Tap **Open X login** (or **Open TikTok login**, **Open Instagram login**). Log in with username or phone and password, including 2FA. "Continue with Google/Apple" and Instagram's "Log in with Facebook" do not work: those identity providers are not on the allowlist, on purpose. Tap the keyboard button in the noVNC side bar to open the phone keyboard. Pinch-zoom works, and the remote screen follows the phone's screen size.
4. When the platform's home feed shows, tap **Save X session**. The page shows "saved" and the number of cookies. It never shows the values.
5. Repeat for the other platform if needed.
6. Tap **Stop and wipe**. Otherwise the browser stops by itself after 10 minutes without touches, and after 30 minutes in any case.
7. The status line shows each platform's state. `session-check` updates it daily.

## 6. Cloudflare setup (step by step)

Account-specific values (domain, team name, AUD tag, tunnel token, email, OAuth client secret) go in `.env` or the Cloudflare and GitHub dashboards only, never in the repo. Below, `login.example.com` and `<team>.cloudflareaccess.com` stand for your own values. Names in the Zero Trust dashboard change from time to time. ⚠️ Verify the labels in Phase 10.

1. **GitHub account.** Turn on a passkey for the GitHub account you will log in with (GitHub → Settings → Password and authentication → Passkeys). That account and its passkey are now the key to the login page, so keep 2FA on as well and store the recovery codes offline.
2. **GitHub OAuth app.** GitHub → Settings → Developer settings → OAuth Apps → *New OAuth App*:
   - Homepage URL: `https://<team>.cloudflareaccess.com`;
   - Authorization callback URL: `https://<team>.cloudflareaccess.com/cdn-cgi/access/callback`;
   - copy the *Client ID* and generate a *Client secret*. They go only into Cloudflare (next step), not into `.env`.
3. **Identity provider.** Zero Trust → Settings → Authentication → Login methods → *Add new* → GitHub. Paste the Client ID and secret, save, and use *Test*. Cloudflare reads the account's verified email from GitHub, and the policy below matches on it.
4. **Tunnel.** Zero Trust → Networks → Tunnels → *Create a tunnel* → Cloudflared. Name it, for example, `lss-login`. Use a separate tunnel from the MCP one. Copy the token into `.env` as `CLOUDFLARE_LOGIN_TUNNEL_TOKEN`.
5. **Public hostname.** In that tunnel: *Public hostname* → subdomain `login`, domain `example.com`, service `HTTP` → `session-login:8080`. Under *Additional application settings → Access*, turn on **Protect with Access** (enforce JWT validation) and pick the application from step 6, so that `cloudflared` also drops requests without a valid token.
6. **Access application.** Zero Trust → Access → Applications → *Add* → Self-hosted:
   - application domain `login.example.com`;
   - login methods: **GitHub only** (turn off One-time PIN and any other method); turn on *Instant Auth* so users go straight to GitHub;
   - session duration: **1 hour**;
   - cookie settings: HTTP-only on, **binding cookie** on, SameSite **Strict**.
7. **Policy.** Action *Allow*. Include → *Emails* → your own address only. Add no other rules (no *Everyone*, no email domain, no bypass).
8. **AUD tag, team domain, email.** In `.env`:
   - `ACCESS_AUD` = the application's *Application Audience (AUD) Tag*;
   - `ACCESS_TEAM_DOMAIN` = `<team>.cloudflareaccess.com`;
   - `ACCESS_ALLOWED_EMAILS` = your address (the same as in the policy). **Recommended**: the controller then rejects any other identity even if the Access policy is widened by mistake;
   - `LSS_LOGIN_PUBLIC_HOST` = `login.example.com`.
9. **Start it:**

   ```bash
   docker compose -f compose/session-login.yaml --profile tunnel up -d --build
   ```

10. **Check it:**
    - in a private window, `https://login.example.com` must go to GitHub's sign-in (no email/PIN form);
    - after login, the control page appears;
    - a request to the hostname without the Access cookie (for example `curl -sI https://login.example.com`) must get a redirect to the Access login, never the control page;
    - logging in with a different GitHub account must be refused by Access.

## 7. Maintenance

- **Health check:** `session-checker` (always on, `lss sessions check --watch`) checks every saved session when it starts and then once a day. The page's **Check now** button asks it for one platform: session-login writes a request file in `lss-session-requests` (it holds no private key, so it cannot check by itself); the checker looks every 5 s. One request a minute per platform at most, and not within a minute of the last check. One-off: `docker compose -f compose/session-login.yaml --profile check run --rm session-check`, or `lss sessions check`.
  - It decrypts each platform's session and checks expiry offline.
  - Then it makes one request through the proxy: for X, `GET https://x.com/settings/account` without following redirects; for TikTok, `GET https://www.tiktok.com/passport/web/account/info/`; for Instagram, `GET https://www.instagram.com/accounts/edit/` without following redirects (a redirect to `/accounts/login` or `/challenge` means expired).
  - Before it reports `expired` or `missing`, it re-reads the store. If a new session was saved while the check ran, it checks that one instead (once), so a fresh Save is never reported or notified as expired.
  - It writes `lss-session-status/<platform>.json`. A redirect to a login page, or an "expired" answer, sets `expired`. An unclear answer sets `unknown`. Nothing is ever deleted.
  - ⚠️ The probe rules are unverified until the owner saves a real session on each platform.
- **Status:** `GET /api/status` on the control page, `lss sessions status [--json]`, and later the MCP status tool. A session saved after the last check shows as `saved` until the next check.
  - The page shows a small panel per platform: saved at, last used (and what the platform answered), last check (and its result), a pending "Check now", and the reason when expired. Times and results only; no cookie names or values.
  - A consumer's rejected use (login wall or checkpoint) newer than the last save and the last check makes the state `expired`, with the reason "rejected when used by fetch (…)". `load_for_consumer` then returns `session_expired`, so no consumer sends the dead session again. A new Save, or a check that says `ok`, clears it. A 429 is shown as "rate limited" and does not expire the session.
- **Notification:** if `SESSION_NOTIFY_URL` is set, `session-check` POSTs `{"platform", "state", "checked_at", "action"}` when a platform changes to `expired` or `missing`. `action` is the one next step: log in again on the session-login page and tap Save (`lss sessions status` and `check` print the same line). Its domain must be added to the proxy allowlist.
- **Jobs never fail on sessions:** consumers call `lss.sessions.load_for_consumer(platform)`. It returns the cookies, or no cookies plus a reason (`session_missing`, `session_expired`, `session_key_missing`, `session_unreadable`). The comment source then returns empty comments with that reason, as in #21.
- **Re-read before giving up (for consumers, #21):** a consumer that keeps cookies in memory and gets a login error from the platform calls `lss.sessions.reload_after_auth_failure(platform, previous)`. It reads the store again first, the way rclone re-reads its config before refreshing a token. If the owner saved a newer session since `previous.saved_at`, it returns that one. Otherwise it returns `session_expired` with `hint`, the next step for the owner. Consumers never write to the store or the status. They record what the platform answered in the usage volume (above); only `session-check` / `session-checker` write the status.

## 8. Residual risks and open items

- The allowlisted platforms can themselves carry data out (a post, a DM). This is inherent to a logged-in browser.
- `cloudflared-login` shares `lss-session-ui` with `session-login`. A compromised `session-login` can open TCP connections to `cloudflared-login`. Its metrics server is not exposed on that network (`--metrics 127.0.0.1:…`).
- Chromium's sandbox relies on unprivileged user namespaces (§3.1). Kernel bugs in user namespaces are a known class of risk, but they are still a smaller risk than `--no-sandbox`.
- Debian package versions are not pinned (only the base digest is). Rebuild regularly.
- ⚠️ Unverified until real use: the login CDN allowlist (X's first page loads; the full login, its captcha, TikTok and Instagram are untested; Instagram's checkpoint or captcha may need a Meta domain), the health-probe rules, and phone usability on a real device (keyboard, 2FA). Record the results here.
