// Pipeline monitor. Read-only: it only ever asks for GET api/state (docs/monitor.md) and draws it.
const $ = (s) => document.querySelector(s);
const STAGE = {
  fetch: "Download", asr: "Transcribe", classify: "Find class", highlight: "Highlight", subs: "Subtitles", reframe: "Crop",
  scene: "Scene", ocr: "Read text", locate: "Find subject", script: "Script", tts: "Voice", fit: "Fit", render: "Render", qa: "Check",
};
const LANG = { ja: "Japanese", en: "English" };
const PLATFORM = { instagram: "Instagram", youtube: "YouTube", youtube_shorts: "YouTube", tiktok: "TikTok", x: "X" };
const GROUPS = {
  active: { label: "Active", has: (j) => !FINAL.has(j.status), none: "No video is being made right now." },
  done: { label: "Done", has: (j) => j.status === "succeeded", none: "No finished videos yet." },
  held: { label: "No class", has: (j) => j.status === "out_of_class", none: "No video is waiting for a class." },
  failed: { label: "Failed", has: (j) => j.status === "failed" || j.status === "cancelled", none: "Nothing has failed." },
};
const WINDOWS = { 300: "5 min", 900: "15 min", 3600: "1 hour" };
const FINAL = new Set(["succeeded", "failed", "cancelled", "out_of_class"]);
const HOT_C = 83;

let state = null;
let receivedAt = 0; // performance.now() of the last answer
let group = "active";
let windowSec = 300;
let picked = null; // timeline block shown in the readout
const open = new Set();
let timer = 0;

// ---------- helpers ----------
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  e.append(...kids.filter((k) => k != null));
  return e;
}
const text = (el, value) => { if (el.textContent !== value) el.textContent = value; };
const attr = (el, name, value) => { if (el.getAttribute(name) !== String(value)) el.setAttribute(name, value); };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const now = () => state.now + (performance.now() - receivedAt) / 1000;

/** Keep one child per item, in order, without rebuilding it: focus and open rows survive an update. */
function sync(parent, items, key, make, update) {
  const old = new Map([...parent.children].map((c) => [c.dataset.key, c]));
  let at = parent.firstElementChild;
  for (const item of items) {
    const k = String(key(item));
    let el = old.get(k);
    if (el) old.delete(k);
    else { el = make(item); el.dataset.key = k; }
    if (el === at) at = at.nextElementSibling;
    else parent.insertBefore(el, at);
    update(el, item);
  }
  for (const el of old.values()) el.remove();
}

function dur(sec) {
  if (sec == null) return "";
  if (sec < 9.95) return `${Math.max(0, sec).toFixed(1)} s`;
  const s = Math.round(sec);
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
  return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
}
const short = (sec) => dur(sec).replace(" min ", "m ").replace(/(m \d+) s/, "$1s");
const whole = (sec) => dur(Math.max(10, sec)).replace("10 s", sec < 10 ? `${Math.max(0, Math.floor(sec))} s` : "10 s");
const ago = (sec) => (sec < 60 ? "just now" : sec < 3600 ? `${Math.floor(sec / 60)} min ago` : `${Math.floor(sec / 3600)} h ago`);
const gb = (mb) => (mb / 1024).toFixed(1);

const slot = (job) => job.number % 8; // stays with the video; the number is always shown beside the colour
const inkDark = (job) => slot(job) >= 1 && slot(job) <= 4; // light hues need dark text
function paint(el, job) {
  el.style.setProperty("--job", `var(--j${slot(job)})`);
}
const tag = (job) => {
  const t = h("span", { class: inkDark(job) ? "tag dark" : "tag" }, `#${job.number}`);
  paint(t, job);
  return t;
};

// ---------- which video is it: where it came from, never a title ----------
const icon = (name, label = "") => h("img", { class: "icon", src: `icons/${name}.svg`, alt: label, title: label || null, width: 20, height: 20 });
const platformIcon = (job) => {
  const p = job.source.platform;
  return icon(PLATFORM[p] ? p.replace("youtube_shorts", "youtube") : "link", PLATFORM[p] ?? job.source.host);
};
const shortId = (job) => (job.source.id.length > 12 ? `…${job.source.id.slice(-8)}` : job.source.id);
const sourceName = (job) => job.source.account ?? shortId(job); // the account is known after the download
const posted = (job) => job.source.upload_date &&
  `posted ${new Date(`${job.source.upload_date}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" })}`;
/** The thumbnail, or the platform icon until the download is finished. Rebuilt only when that changes. */
function setThumb(box, job) {
  const want = job.thumb ?? `icon:${job.source.platform}`;
  if (box.dataset.src === want) return;
  box.dataset.src = want;
  box.classList.toggle("none", !job.thumb);
  box.replaceChildren(job.thumb ? h("img", { src: job.thumb, alt: "" }) : platformIcon(job));
}
const thumb = (job, size) => {
  const box = h("span", { class: `thumb ${size}` });
  setThumb(box, job);
  return box;
};
const laneName = (id) => state.lanes.find((l) => l.id === id)?.label ?? (id === "shared" ? "Shared" : id);

// ---------- derived numbers ----------
const work = (s, t) => s.work_sec ?? (s.start == null ? null : (s.end ?? t) - s.start);
const wait = (s, t) => s.wait_sec ?? (s.queued_at == null ? null : (s.start ?? t) - s.queued_at);

/** Stages overlap, so working time is the union of their intervals; the rest of the total is waiting. */
function totals(job, t) {
  const total = (job.finished_at ?? t) - job.created_at;
  const spans = job.stages.filter((s) => s.start != null).map((s) => [s.start, s.end ?? t]).sort((a, b) => a[0] - b[0]);
  let worked = 0, edge = -Infinity;
  for (const [a, b] of spans) {
    worked += Math.max(0, b - Math.max(a, edge));
    edge = Math.max(edge, b);
  }
  return { total, worked, waited: Math.max(0, total - worked) };
}

function nowLine(job, t) {
  if (job.status === "succeeded") return ["✓", `Done in ${whole(totals(job, t).total)}`];
  if (job.status === "out_of_class") return ["?", job.note || "No class fits this video"];
  if (job.status === "cancelled") return ["–", "Cancelled"];
  if (job.status === "failed") return ["✕", `${STAGE[job.error?.stage] ?? "Job"} failed. ${job.error?.message ?? ""}`];
  if (job.status === "queued") return ["", job.note || "In the queue, not started"];
  const running = job.stages.filter((s) => s.state === "running");
  if (running.length) return ["", running.map((s) => `${STAGE[s.name]} on ${laneName(s.lane)}, ${whole(work(s, t))}`).join(" + ")];
  const waiting = job.stages.filter((s) => s.state === "waiting");
  if (waiting.length) {
    const s = waiting[0];
    return ["", `${STAGE[s.name]} waits for ${laneName(s.lane)}, ${whole(wait(s, t))}`];
  }
  return ["", "Starting the next step"];
}

function subLine(job, t) {
  const age = ago(t - (job.finished_at ?? job.created_at));
  if (job.finished_at) return `Finished ${age}`;
  const left = job.eta_sec ? `, about ${Math.max(1, Math.round(job.eta_sec / 60))} min left` : "";
  return `Added ${age}${left}`;
}

// ---------- videos ----------
function makeJob(job) {
  const chain = h("div", { class: "chain", role: "img" }, ...job.stages.map(() => h("i", {}, h("b"))));
  const button = h("button", { type: "button", class: "job-top", "aria-expanded": "false", onclick: () => {
    open.has(job.job_id) ? open.delete(job.job_id) : open.add(job.job_id);
    draw();
  } },
    thumb(job, "big"),
    h("div", {},
      h("div", { class: "job-name" }, tag(job), platformIcon(job), h("h3"), h("span", { class: "lang" }, LANG[job.target_lang] ?? job.target_lang)),
      chain,
      h("p", { class: "now num" }),
      h("p", { class: "sub num id" }),
      h("p", { class: "sub num age" })),
    h("span", { class: "chev" }));
  const el = h("article", { class: "job" }, button, h("div", { class: "detail", hidden: "" }));
  paint(el, job);
  return el;
}

function updateJob(el, job) {
  const t = now();
  setThumb(el.querySelector(".thumb"), job);
  text(el.querySelector("h3"), sourceName(job));
  text(el.querySelector(".id"), job.source.account
    ? [shortId(job), posted(job)].filter(Boolean).join(", ")
    : job.source.host.replace(/^www\./, ""));
  job.stages.forEach((s, i) => { attr(el.querySelector(".chain").children[i], "class", s.state); });
  for (const [i, s] of job.stages.entries()) {
    // no stage reports its own percentage, so a running one is filled by its usual time, never to the end
    const part = s.state === "running" ? clamp(work(s, t) / (s.typical_sec || 30), 0.08, 0.95) : null;
    el.querySelector(".chain").children[i].firstChild.style.width = part == null ? "" : `${part * 100}%`;
  }
  const finished = job.stages.filter((s) => s.state === "done").length;
  attr(el.querySelector(".chain"), "aria-label", `${finished} of ${job.stages.length} steps done`);
  const [icon, line] = nowLine(job, t);
  const p = el.querySelector(".now");
  const full = icon ? `${icon} ${line}` : line;
  text(p, full);
  text(el.querySelector(".age"), subLine(job, t));
  const isOpen = open.has(job.job_id);
  attr(el.querySelector(".job-top"), "aria-expanded", isOpen);
  const detail = el.querySelector(".detail");
  detail.hidden = !isOpen;
  if (isOpen) detail.replaceChildren(...details(job, t));
}

function details(job, t) {
  const from = job.created_at, span = Math.max(1, (job.finished_at ?? t) - from);
  const pct = (a, b) => ({ left: `${((a - from) / span) * 100}%`, width: `${((b - a) / span) * 100}%` });
  const rows = job.stages.map((s) => {
    const bar = h("div", { class: "gantt" });
    if (s.queued_at != null) {
      const w = h("s"), b = h("b");
      Object.assign(w.style, pct(s.queued_at, s.start ?? t));
      bar.append(w);
      if (s.start != null) { Object.assign(b.style, pct(s.start, s.end ?? t)); bar.append(b); }
    }
    return h("tr", { class: s.state },
      h("td", {}, STAGE[s.name]),
      h("td", { class: "lane-c" }, s.lane === "net" ? "Net" : laneName(s.lane).replace(" encoder", "")),
      h("td", { class: "bar" }, bar),
      h("td", { class: "r" }, s.queued_at == null ? "–" : short(wait(s, t))),
      h("td", { class: "r" }, s.start == null ? "–" : short(work(s, t))));
  });
  const sum = totals(job, t);
  return [
    ...(job.qa ? qaLines(job.qa) : []),
    ...job.warnings.map((w) => h("p", { class: "note sub" }, `Note: ${w}`)),
    h("table", { class: "stages" },
      h("thead", {}, h("tr", {}, ...["Step", "Where", "When", "Waited", "Worked"].map((x, i) => h("th", { class: i > 2 ? "r" : i === 1 ? "lane-c" : i === 2 ? "bar" : "", scope: "col" }, x)))),
      h("tbody", {}, ...rows),
      h("tfoot", {}, h("tr", {}, h("td", { colspan: 3 }, `Total ${short(sum.total)}`), h("td", { class: "r" }, short(sum.waited)), h("td", { class: "r" }, short(sum.worked))))),
    h("div", { class: "key" }, h("span", {}, h("i", { class: "w" }), "waiting"), h("span", {}, h("i", { class: "k" }), "working")),
  ];
}

const QA = { passed: "passed", warnings: "passed with warnings", failed: "failed" };
function qaLines(qa) {
  const what = qa.retrying ? `failed, writing the ${qa.retrying === "subs" ? "translation" : "script"} again` : QA[qa.result] ?? qa.result;
  return [
    h("p", { class: "note sub" }, `Quality check ${qa.attempts}: ${what}`),
    ...qa.reasons.map((r) => h("p", { class: "note sub" }, `– ${r}`)),
  ];
}

// active: the running ones first, then the queue in order; finished: newest first
const rank = (j) => (j.status === "queued" ? 1 : 0);
function shown() {
  const list = state.jobs.filter(GROUPS[group].has);
  return group === "active"
    ? list.sort((a, b) => rank(a) - rank(b) || a.number - b.number)
    : list.sort((a, b) => b.finished_at - a.finished_at);
}

// ---------- machine ----------
const BUSY_HELP = "Share of the last moment in which the GPU was computing. 0% means it had nothing to do.";
const MEMORY_HELP = "GPU memory in use. A loaded model keeps its memory while it waits for work.";
const meter = (label, help) => h("div", { class: "meter", title: help }, h("span", { class: "sub" }, label), h("div", { class: "t" }, h("b")), h("span", { class: "v" }));
function setMeter(el, pct, value) {
  el.querySelector("b").style.width = `${clamp(pct, 0, 100)}%`;
  text(el.querySelector(".v"), value);
}

function makeGpu(g) {
  return h("div", { class: "panel" },
    h("div", { class: "gpu-name" }, h("h3", {}, laneName(g.id)), h("span", { class: "sub" }, g.nickname ? `${g.name}, ${g.nickname}` : g.name), h("span", { class: "pcie num" })),
    h("div", { class: "gpu-now" }),
    meter("Busy", BUSY_HELP), meter("Memory", MEMORY_HELP), meter("Power"),
    h("ul", { class: "models", "aria-label": "Loaded models" }), h("p", { class: "loaded" }, h("span", { class: "alert" }, "⚠ Hot")));
}

function updateGpu(el, g) {
  const lanes = [g.id, ...state.lanes.filter((l) => l.gpu === g.id).map((l) => l.id)];
  const busy = state.jobs.flatMap((j) => j.stages.filter((s) => s.state === "running" && lanes.includes(s.lane)).map((s) => ({ j, s })));
  const line = el.querySelector(".gpu-now");
  const sig = busy.map(({ j, s }) => `${j.number}${s.name}${j.thumb}`).join();
  if (line.dataset.sig !== sig) {
    line.dataset.sig = sig;
    line.classList.toggle("idle", !busy.length);
    line.replaceChildren(...(busy.length ? busy.map(({ j, s }) => h("span", {}, tag(j), thumb(j, "small"), STAGE[s.name])) : ["Idle"]));
  }
  // the generation drops while a GPU is idle, so the label has the highest one; the width is the one really connected
  const pcie = el.querySelector(".pcie");
  text(pcie, g.pcie.gen_max && g.pcie.width_current ? `PCIe ${g.pcie.gen_max}.0 x${g.pcie.width_current}` : "");
  attr(pcie, "title", `Link to the mainboard. Right now it runs at PCIe ${g.pcie.gen_current}.0; it slows down when idle.`);
  const [load, mem, power] = el.querySelectorAll(".meter");
  setMeter(load, g.util_pct ?? 0, g.util_pct == null ? "–" : `${g.util_pct}%`);
  setMeter(mem, (g.mem_used_mb / g.mem_total_mb) * 100, `${gb(g.mem_used_mb)} / ${gb(g.mem_total_mb)} GB`);
  setMeter(power, (g.power_w / g.power_limit_w) * 100 || 0, `${g.power_w ?? "–"} W, ${g.temp_c ?? "–"} °C`);
  sync(el.querySelector(".models"), g.residents, (m) => m.label, (m) => h("li", {},
    icon(m.icon), h("span", {}, m.label), h("span", { class: "sub" }, m.role),
    m.engine ? h("span", { class: "sub engine" }, icon(m.engine_icon), m.engine) : null), () => {});
  el.querySelector(".loaded").hidden = g.temp_c < HOT_C;
}

function drawHost() {
  const el = $("#host"), x = state.system.host;
  if (!el.children.length) el.append(h("h3", {}, "Server"), meter("CPU"), meter("Memory"), meter("Disk"), h("p", { class: "sub loaded" }));
  const [cpu, mem, disk] = el.querySelectorAll(".meter");
  setMeter(cpu, x.cpu_pct ?? 0, x.cpu_pct == null ? "–" : `${x.cpu_pct}%`);
  setMeter(mem, (x.mem_used_mb / x.mem_total_mb) * 100 || 0, x.mem_total_mb ? `${gb(x.mem_used_mb)} / ${gb(x.mem_total_mb)} GB` : "–");
  setMeter(disk, (1 - x.disk_free_gb / x.disk_total_gb) * 100 || 0, x.disk_total_gb ? `${x.disk_free_gb} GB free` : "–");
  const low = x.disk_free_gb != null && x.disk_free_gb < x.disk_floor_gb;
  el.querySelector(".loaded").hidden = !low;
  if (low) el.querySelector(".loaded").replaceChildren(h("span", { class: "alert" }, "⚠ Disk is low"));
}

// ---------- timeline ----------
function drawTimeline(t) {
  const from = t - windowSec;
  const blocks = state.jobs.flatMap((j) => j.stages
    .filter((s) => s.start != null && (s.end ?? t) > from)
    .map((s) => ({ j, s, a: Math.max(s.start, from), b: s.end ?? t })));
  const seen = state.jobs.filter((j) => blocks.some((x) => x.j === j));
  sync($("#legend"), seen, (j) => j.job_id,
    (j) => h("span", {}, tag(j), thumb(j, "small"), platformIcon(j), h("b"), `(${j.target_lang})`),
    (el, j) => { setThumb(el.querySelector(".thumb"), j); text(el.querySelector("b"), sourceName(j)); });

  sync($("#lanes"), state.lanes, (l) => l.id,
    () => h("div", { class: "lane" }, h("div", { class: "lane-h" }, h("span"), h("span", { class: "sub num" })), h("div", { class: "trackbar" })),
    (el, lane) => {
      const mine = blocks.filter((x) => x.s.lane === lane.id);
      const [name, use] = el.querySelector(".lane-h").children;
      text(name, lane.role ? `${lane.label}: ${lane.role}` : lane.label);
      text(use, `in use ${Math.round((mine.reduce((n, x) => n + x.b - x.a, 0) / windowSec) * 100)}%`);
      const bar = el.querySelector(".trackbar"), width = bar.clientWidth;
      sync(bar, mine, (x) => `${x.j.job_id}/${x.s.name}`, (x) => {
        const id = `${x.j.job_id}/${x.s.name}`;
        const pick = () => { picked = id; draw(); };
        const b = h("button", { type: "button", class: "blk", onclick: pick, onpointerenter: pick, onfocus: pick }, thumb(x.j, "crop"), h("span"));
        paint(b, x.j);
        return b;
      }, (b, x) => {
        b.style.left = `${((x.a - from) / windowSec) * 100}%`;
        b.style.width = `${((x.b - x.a) / windowSec) * 100}%`;
        const px = ((x.b - x.a) / windowSec) * width, long = `#${x.j.number} ${STAGE[x.s.name]}`;
        // the colour edge always shows; then the picture, then the words, as the width allows
        const [pic, label] = b.children;
        setThumb(pic, x.j);
        pic.hidden = px < 12;
        const room = px - 4 - Math.min(px, 34);
        text(label, room > long.length * 7 + 10 ? long : room > 28 ? `#${x.j.number}` : "");
        attr(b, "aria-label", blockText(x, t));
        b.classList.toggle("on", picked === b.dataset.key);
      });
    });

  const steps = windowSec === 300 ? 5 : windowSec === 900 ? 3 : 4;
  sync($("#axis"), Array.from({ length: steps + 1 }, (_, i) => i), (i) => `${windowSec}/${i}`, () => h("span"), (el, i) => {
    el.style.left = `${(i / steps) * 100}%`;
    const min = Math.round((windowSec / 60) * (1 - i / steps));
    text(el, min ? `${min} min ago` : "now");
    if (min && i && matchMedia("(max-width: 600px)").matches) text(el, `${min}`);
  });
  const hit = blocks.find((x) => `${x.j.job_id}/${x.s.name}` === picked);
  text($("#readout"), hit ? blockText(hit, t) : "Tap a block to see which video and step it is.");
}

function blockText({ j, s }, t) {
  const model = s.model ? ` Model: ${s.model}.` : "";
  return `#${j.number} ${sourceName(j)} (${j.target_lang}): ${STAGE[s.name]} on ${laneName(s.lane)}. ` +
    `Waited ${dur(wait(s, t))}, ${s.end == null ? "working for" : "worked"} ${dur(work(s, t))}.${model}`;
}

// ---------- page ----------
function segments(parent, options, get, set) {
  sync(parent, Object.entries(options), ([k]) => k,
    ([k]) => h("button", { type: "button", onclick: () => { set(k); draw(); } }),
    (b, [k, label]) => { text(b, label); attr(b, "aria-pressed", String(get()) === k); });
}

function draw() {
  if (!state) return;
  const t = now();
  const counts = Object.fromEntries(Object.entries(GROUPS).map(([k, g]) => [k, `${g.label} ${state.jobs.filter(g.has).length}`]));
  segments($("#filters"), counts, () => group, (k) => { group = k; });
  const jobs = shown();
  sync($("#jobs"), jobs, (j) => j.job_id, makeJob, updateJob);
  $("#empty").hidden = jobs.length > 0;
  text($("#empty"), GROUPS[group].none);
  sync($("#gpus"), state.system.gpus, (g) => g.id, makeGpu, updateGpu);
  drawHost();
  $("#errors").hidden = !state.errors?.length;
  text($("#errors"), (state.errors ?? []).join(". "));
  segments($("#windows"), WINDOWS, () => windowSec, (k) => { windowSec = Number(k); });
  drawTimeline(t);
}

function drawFresh() {
  if (!state) return;
  const age = (performance.now() - receivedAt) / 1000;
  const late = age > state.refresh_sec * 3;
  text($("#fresh"), late ? "Not live" : `Live, every ${state.refresh_sec} s`);
  $("#lost").hidden = !late;
  if (late) text($("#lost"), `No answer from the server for ${whole(age)}. The numbers below are old. Trying again.`);
}

async function getState() {
  const r = await fetch("api/state", { credentials: "same-origin", cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

async function poll() {
  clearTimeout(timer);
  if (document.hidden) return; // a page nobody looks at asks for nothing
  try {
    state = await getState();
    receivedAt = performance.now();
    draw();
  } catch (e) {
    if (!state) { $("#lost").hidden = false; text($("#lost"), "The server does not answer. Trying again."); }
  }
  drawFresh();
  timer = setTimeout(poll, (state?.refresh_sec ?? 5) * 1000);
}

// ---------- theme ----------
const THEMES = ["auto", "light", "dark"];
function setTheme(name) {
  if (name === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = name;
  text($("#theme"), `Theme: ${name}`);
  try { localStorage.setItem("lss-theme", name); } catch { /* private mode */ }
}
let theme = "auto";
try { theme = localStorage.getItem("lss-theme") ?? "auto"; } catch { /* private mode */ }
setTheme(THEMES.includes(theme) ? theme : "auto");
$("#theme").addEventListener("click", () => {
  theme = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
  setTheme(theme);
});

document.addEventListener("visibilitychange", () => { if (!document.hidden) poll(); });
addEventListener("resize", draw);
// clocks move between two answers without asking the server
setInterval(() => {
  if (document.hidden) return;
  drawFresh();
  if ($("#lost").hidden) draw();
}, 1000);
poll();
