// session-login control page. Talks only to this origin. Never handles cookie values.
const $ = (s) => document.querySelector(s);
const VNC = "/novnc/vnc.html?autoconnect=true&resize=remote&reconnect=true&reconnect_delay=1000&path=websockify&show_dot=true";
let platforms = [];
let running = false;
let lastPing = 0;

function say(text, bad = false) {
  const m = $("#msg");
  m.textContent = text;
  m.style.color = bad ? "#dc2626" : "";
}

async function api(path, options = {}) {
  const r = await fetch(path, { method: "POST", credentials: "same-origin", ...options });
  let j = {};
  try { j = await r.json(); } catch { /* not JSON */ }
  return { ok: r.ok, status: r.status, j };
}

function ping() {
  const now = Date.now();
  if (!running || now - lastPing < 20000) return;
  lastPing = now;
  api("/api/activity");
}

function watch(target) {
  for (const ev of ["pointerdown", "keydown", "touchstart", "wheel"]) {
    target.addEventListener(ev, ping, { capture: true, passive: true });
  }
}

function fmt(ts) {
  return ts ? new Date(ts).toLocaleString() : "never";
}

function render(data) {
  running = data.browser.running;
  $("#start").disabled = running;
  $("#stop").disabled = !running;
  $("#timer").textContent = running
    ? `idle stop in ${Math.ceil(data.browser.idle_left / 60)} min, ends in ${Math.ceil(data.browser.max_left / 60)} min`
    : "";
  const screen = $("#screen");
  if (running && screen.hidden) {
    screen.src = VNC;
    screen.hidden = false;
    $("#idle").hidden = true;
  } else if (!running && !screen.hidden) {
    screen.src = "about:blank";
    screen.hidden = true;
    $("#idle").hidden = false;
  }
  const box = $("#platforms");
  if (!platforms.length) {
    platforms = data.platforms.map((p) => p.platform);
    for (const p of data.platforms) {
      const el = document.createElement("div");
      el.className = "platform";
      el.innerHTML = `<b></b><span class="badge"></span><button data-open>Open login</button><button data-save>Save session</button>`;
      el.querySelector("b").textContent = p.label;
      el.querySelector("[data-open]").textContent = `Open ${p.label} login`;
      el.querySelector("[data-save]").textContent = `Save ${p.label} session`;
      el.querySelector("[data-open]").addEventListener("click", () => openLogin(p.platform));
      el.querySelector("[data-save]").addEventListener("click", () => save(p.platform, p.label));
      el.dataset.platform = p.platform;
      box.appendChild(el);
      const opt = document.createElement("option");
      opt.value = p.platform;
      opt.textContent = p.label;
      $("#up-platform").appendChild(opt);
    }
  }
  for (const p of data.platforms) {
    const el = box.querySelector(`[data-platform="${p.platform}"]`);
    const badge = el.querySelector(".badge");
    badge.className = `badge ${p.state}`;
    badge.textContent = p.state;
    badge.title = `saved: ${fmt(p.saved_at)}; checked: ${fmt(p.checked_at)}${p.reason ? "; " + p.reason : ""}`;
    for (const b of el.querySelectorAll("button")) b.disabled = !running;
  }
}

async function refresh() {
  const r = await fetch("/api/status", { credentials: "same-origin" });
  if (r.ok) render(await r.json());
  else say(r.status === 401 || r.status === 403 ? "Signed out. Reload to sign in again." : `Status failed (${r.status})`, true);
}

async function start() {
  say("Starting the browser…");
  $("#start").disabled = true;
  const r = await api("/api/browser/start");
  say(r.ok ? "Browser started." : `Could not start the browser (${r.j.error || r.status}).`, !r.ok);
  await refresh();
}

async function stop() {
  const r = await api("/api/browser/stop");
  say(r.ok ? "Browser stopped and profile wiped." : `Stop failed (${r.status}).`, !r.ok);
  await refresh();
}

async function openLogin(platform) {
  const r = await api(`/api/open/${platform}`);
  if (!r.ok) say(`Could not open the login page (${r.j.error || r.status}).`, true);
}

async function save(platform, label) {
  const r = await api(`/api/save/${platform}`);
  if (r.ok) say(`${label} session saved (${r.j.cookies} cookies).`);
  else if (r.j.error === "not_logged_in") say(`${label}: not logged in yet (missing ${r.j.missing.join(", ")}).`, true);
  else say(`${label}: save failed (${r.j.message || r.j.error || r.status}).`, true);
  await refresh();
}

async function upload() {
  const file = $("#up-file").files[0];
  const platform = $("#up-platform").value;
  if (!file) return say("Choose a cookies.txt file first.", true);
  const r = await api(`/api/upload/${platform}`, { body: await file.text(), headers: { "Content-Type": "text/plain" } });
  $("#up-file").value = "";
  say(r.ok ? `Uploaded: ${r.j.cookies} cookies saved.` : `Upload rejected: ${r.j.message || r.j.error || r.status}`, !r.ok);
  await refresh();
}

$("#start").addEventListener("click", start);
$("#stop").addEventListener("click", stop);
$("#up-send").addEventListener("click", upload);
$("#screen").addEventListener("load", () => {
  try { watch($("#screen").contentWindow.document); } catch { /* not loaded yet */ }
});
watch(document);
refresh();
setInterval(refresh, 5000);
