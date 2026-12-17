// Class editor (docs/monitor.md, "Class editor"). Every call goes to api/editor/..., which the monitor passes to the
// orchestrator after checking the sign-in, the origin and the X-LSS-Editor header.
const $ = (s) => document.querySelector(s);
const API = "api/editor/";
const LANGS = { ja: "Japanese", en: "English" };
const STATUS = { proposed: "Proposed", draft: "Draft", active: "Active", disabled: "Off" };
const ATOMIC = new Set(["edit.voice.ja", "edit.voice.en", "edit.sound.sfx", "edit.music.bgm"]); // sent whole
const DEFAULT_FONTS = ["Noto Sans CJK JP", "Noto Serif CJK JP"];
const DEFAULT_LIMITS = { sfx: { max_bytes: 2 * 1024 * 1024, max_sec: 6 }, bgm: { max_bytes: 25 * 1024 * 1024, max_sec: 240 } };
const FX_DEFAULT = {
  cut: "none", punch_in: { on: false, scale: 1.1, at: "emphasis" }, text: "none", keywords: "colour", title: "static", shake: false,
};
const FX_CHOICES = {
  cut: ["none", "flash", "zoom", "whip", "freeze"], text: ["none", "pop", "bounce", "karaoke", "slide"],
  keywords: ["colour", "colour_scale"], title: ["static", "slide", "pop"], at: ["emphasis", "keywords", "sfx"],
};
const FX_LABELS = {
  cut: { none: "None (hard cut)", flash: "White flash", zoom: "Zoom settles", whip: "Whip (blurred slide)", freeze: "Freeze on reactions" },
  text: { none: "Just appear", pop: "Pop", bounce: "Bounce", karaoke: "Word by word", slide: "Slide up" },
  keywords: { colour: "In colour", colour_scale: "In colour, bigger" },
  title: { static: "Still", slide: "Slide in", pop: "Pop" },
  at: { emphasis: "Emphasis captions", keywords: "Lines with key words", sfx: "Sound effects" },
};
// The sample subtitle in words, and which word is a key word (the render colours key words of the narration).
const SAMPLE_WORDS = {
  ja: [["この子、", false], ["天才", true], ["すぎる", false], ["でしょ", false]],
  en: [["This ", false], ["cat ", false], ["is ", false], ["way ", false], ["too ", false], ["clever", true]],
};
const SAMPLE_TEXT = {
  ja: ["えっ、ドア開けた！？", "この子、天才すぎるでしょ"],
  en: ["Wait, it opened the door?!", "This cat is way too clever"],
};

let options = { fonts: DEFAULT_FONTS, references: [], limits: DEFAULT_LIMITS, effects: null };
let played = ""; // the effects the preview last played
let library = { sfx: [], bgm: [] };
let classes = [];
let cur = null; // {id, isNew, own, base, form, samples}
let lang = "ja";
const player = new Audio();

// ---------- helpers ----------
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "checked" || k === "value" || k === "disabled") e[k] = v;
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  e.append(...kids.filter((k) => k != null));
  return e;
}
const clone = (x) => (x === undefined ? undefined : JSON.parse(JSON.stringify(x)));
const isObj = (x) => x != null && typeof x === "object" && !Array.isArray(x);
const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
const get = (obj, path) => path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);
function put(obj, path, value) {
  const keys = path.split(".");
  let o = obj;
  for (const k of keys.slice(0, -1)) o = isObj(o[k]) ? o[k] : (o[k] = {});
  o[keys.at(-1)] = value;
}
const lines = (text) => text.split("\n").map((s) => s.trim()).filter(Boolean);
const hex = (c, fallback) => (/^#[0-9a-f]{6}$/i.test(c || "") ? c.toUpperCase() : fallback);
const name = (x) => (typeof x === "string" ? x : x?.name ?? x?.id ?? "");
const ident = (x) => (typeof x === "string" ? x : x?.id ?? x?.name ?? "");
const defined = (o) => Object.fromEntries(Object.entries(isObj(o) ? o : {}).filter(([, v]) => v != null));

async function api(method, path, body, raw = false) {
  const init = { method, credentials: "same-origin", headers: {} };
  if (method !== "GET") {
    init.headers["X-LSS-Editor"] = "1";
    init.headers["Content-Type"] = raw ? "application/octet-stream" : "application/json";
    if (body !== undefined) init.body = raw ? body : JSON.stringify(body);
  }
  let r;
  try {
    r = await fetch(API + path, init);
  } catch {
    throw new Error("No connection to the server.");
  }
  if (r.status === 401 || r.status === 403) {
    const lost = $("#lost");
    lost.textContent = "Not signed in, or this change was refused. Reload the page to sign in again.";
    lost.hidden = false;
  }
  if (!r.ok) throw new Error(await problem(r));
  return r;
}
async function problem(r) {
  try {
    const e = (await r.json()).error;
    return typeof e === "string" ? e : e?.message ?? `HTTP ${r.status}`;
  } catch {
    return `HTTP ${r.status}`;
  }
}
const json = async (method, path, body) => (await api(method, path, body)).json();

// ---------- the form's model ----------
/** What the form shows: the class's effective edit, with the defaults of fields it does not set. */
function baseOf(snap) {
  const e = clone(snap.effective ?? snap.edit ?? {});
  const sub = (e.subtitles ??= {});
  sub.font ??= name(options.fonts[0]) || DEFAULT_FONTS[0];
  sub.size_scale ??= 1;
  sub.burned_in_mode ??= ""; // "" = inherit: sent as null
  sub.primary = hex(sub.primary, "#FFFFFF");
  sub.outline = hex(sub.outline, "#000000");
  sub.accent = hex(sub.accent, "#FFD400");
  e.frame = { layout: "bands", background: "#000000", corner_radius_pct: 0, ...(e.frame ?? {}) };
  e.frame.layout ??= "bands";
  e.frame.background = hex(e.frame.background, "#000000");
  const s = (e.sound ??= {});
  s.sfx_max ??= 4; s.sfx_volume ??= 1; s.duck_db ??= -12;
  if (!isObj(s.sfx)) s.sfx = Object.fromEntries(library.sfx.map((c) => [c.id, "all"])); // the cats default
  delete s.sfx_tags;
  e.music = { bgm: {}, volume: 0.25, duck_db: -10, fade_sec: 1, ...(e.music ?? {}) };
  const fx = defined(e.effects);
  const fxDefault = options.effects?.default ?? FX_DEFAULT;
  e.effects = { ...clone(fxDefault), ...fx, punch_in: { ...fxDefault.punch_in, ...defined(fx.punch_in) } };
  e.voice ??= {};
  e.voiceover ??= "full";
  e.prompts = { focus: "", persona: "", highlight: "", script: "", metadata: "", ...(e.prompts ?? {}) };
  for (const k of Object.keys(e.prompts)) e.prompts[k] ??= "";
  return {
    id: snap.id ?? "",
    name: snap.name ?? "",
    status: snap.status ?? "draft",
    fit: { description: "", include: [], exclude: [], ...(snap.fit ?? {}) },
    edit: e,
  };
}

/** A part sent whole: the new object, and null for every key the stored class has that it lacks. */
function whole(own, value) {
  const out = {};
  for (const [k, v] of Object.entries(value ?? {})) if (v !== "" && v != null) out[k] = v;
  for (const k of Object.keys(isObj(own) ? own : {})) if (!(k in out)) out[k] = null;
  return out;
}

/** JSON merge patch from the form's start to what it holds now; `own` is what the class file stores. */
function diff(base, form, own, path = "") {
  if (ATOMIC.has(path)) return same(base, form) ? undefined : whole(own, form);
  if (isObj(base) || isObj(form)) {
    const out = {};
    for (const k of new Set([...Object.keys(base ?? {}), ...Object.keys(form ?? {})])) {
      const p = diff(base?.[k], form?.[k], own?.[k], path ? `${path}.${k}` : k);
      if (p !== undefined) out[k] = p;
    }
    return Object.keys(out).length ? out : undefined;
  }
  if (same(base, form)) return undefined;
  return form === "" || form === undefined ? null : form;
}
function leaves(obj, path = "") {
  if (!isObj(obj) || ATOMIC.has(path)) return path ? [path] : [];
  return Object.entries(obj).flatMap(([k, v]) => leaves(v, path ? `${path}.${k}` : k));
}
const changes = () => (cur ? diff(cur.base, cur.form, cur.own) : undefined);
const dirty = () => !!cur && (cur.isNew || changes() !== undefined);

// ---------- loading ----------
async function loadOptions() {
  try {
    const o = await json("GET", "render/options");
    options = {
      fonts: o.fonts?.length ? o.fonts : DEFAULT_FONTS,
      references: o.voice_references ?? [],
      limits: { ...DEFAULT_LIMITS, ...(o.limits ?? {}) },
      effects: o.effects ?? null,
    };
  } catch { /* older orchestrator: the defaults */ }
}
async function loadLibrary() {
  try {
    const lib = await json("GET", "sounds");
    library = { sfx: lib.sfx ?? [], bgm: lib.bgm ?? [] };
  } catch (e) {
    library = { sfx: [], bgm: [] };
    $("#sfx").replaceChildren(h("p", { class: "sub" }, `Sound library not available: ${e.message}`));
  }
}
async function loadClasses() {
  classes = (await json("GET", "classes")).classes ?? [];
  drawList();
}

function drawList() {
  const list = $("#class-list");
  list.replaceChildren(
    ...classes.map((c) =>
      h("li", {},
        h("button", { type: "button", "aria-current": String(cur?.id === c.id && !cur.isNew), onclick: () => pick(c.id) },
          h("span", {}, c.name || c.id),
          h("span", { class: `badge ${c.status}` }, STATUS[c.status] ?? c.status))),
    ),
  );
}

async function pick(id) {
  if (dirty() && !confirm("Leave without saving your changes?")) return;
  try {
    const snap = await json("GET", `classes/${id}`);
    cur = { id, isNew: false, own: snap, base: baseOf(snap), samples: snap.samples ?? [] };
    cur.form = clone(cur.base);
    show();
  } catch (e) {
    say(e.message, true);
  }
}

async function newClass() {
  if (dirty() && !confirm("Leave without saving your changes?")) return;
  const cats = await json("GET", "classes/cats").catch(() => ({}));
  const base = baseOf({ ...cats, id: "", name: "", status: "draft", fit: { description: "", include: [], exclude: [] } });
  cur = { id: "", isNew: true, own: {}, base, form: clone(base), samples: [] };
  show();
}

// ---------- drawing the form ----------
const BIND = {
  "#f-voiceover": "edit.voiceover",
  "#f-id": "id", "#f-name": "name", "#f-desc": "fit.description",
  "#f-font": "edit.subtitles.font", "#f-primary": "edit.subtitles.primary", "#f-outline": "edit.subtitles.outline",
  "#f-burned": "edit.subtitles.burned_in_mode", "#f-accent": "edit.subtitles.accent", "#f-background": "edit.frame.background", "#f-layout": "edit.frame.layout",
  "#p-focus": "edit.prompts.focus", "#p-persona": "edit.prompts.persona", "#p-highlight": "edit.prompts.highlight",
  "#p-script": "edit.prompts.script", "#p-metadata": "edit.prompts.metadata",
};
const NUMBERS = {
  "#f-size": ["edit.subtitles.size_scale", (v) => `×${v.toFixed(2)}`, "#o-size"],
  "#f-radius": ["edit.frame.corner_radius_pct", (v) => `${v}%`, "#o-radius"],
  "#f-sfx-max": ["edit.sound.sfx_max", (v) => `${v}`, "#o-sfx-max"],
  "#f-sfx-vol": ["edit.sound.sfx_volume", (v) => `×${v.toFixed(2)}`, "#o-sfx-vol"],
  "#f-duck": ["edit.sound.duck_db", (v) => `${v} dB`, "#o-duck"],
  "#f-bgm-vol": ["edit.music.volume", (v) => `×${v.toFixed(2)}`, "#o-bgm-vol"],
  "#f-bgm-duck": ["edit.music.duck_db", (v) => `${v} dB`, "#o-bgm-duck"],
  "#f-fade": ["edit.music.fade_sec", (v) => `${v.toFixed(1)} s`, "#o-fade"],
};

function show() {
  $("#form").hidden = false;
  $("#pick").hidden = true;
  const f = cur.form;
  $("#h-class").textContent = cur.isNew ? "New class" : f.name || cur.id;
  $("#version").textContent = cur.isNew ? "not saved yet" : `version ${cur.own.version ?? "?"}`;
  $("#id-row").hidden = !cur.isNew;
  $("#proposed").hidden = cur.own.status !== "proposed";
  $("#proposed-count").textContent = String((cur.own.proposed_from ?? cur.samples).length || 1);
  const statuses = Object.keys(STATUS).filter((s) => s !== "proposed" || cur.own.status === "proposed");
  $("#f-status").replaceChildren(...statuses.map((s) => h("option", { value: s }, STATUS[s])));
  const fonts = options.fonts.map(name);
  if (!fonts.includes(f.edit.subtitles.font)) fonts.push(f.edit.subtitles.font);
  $("#f-font").replaceChildren(...fonts.map((n) => h("option", { value: n }, n)));
  for (const [sel, path] of Object.entries(BIND)) $(sel).value = get(f, path) ?? "";
  $("#f-status").value = f.status;
  $("#f-include").value = f.fit.include.join("\n");
  $("#f-exclude").value = f.fit.exclude.join("\n");
  for (const [sel, [path]] of Object.entries(NUMBERS)) $(sel).value = get(f, path);
  drawEffects();
  drawVoice();
  drawSounds("sfx");
  drawSounds("bgm");
  loadSample();
  update();
  drawList();
}

function drawVoice() {
  $("#voice-langs").replaceChildren(
    ...Object.entries(LANGS).map(([k, label]) =>
      h("button", { type: "button", "aria-pressed": String(k === lang), onclick: () => { lang = k; drawVoice(); update(); } }, label)),
  );
  const v = cur.form.edit.voice[lang] ?? {};
  const refs = options.references.map(ident);
  if (v.reference && !refs.includes(v.reference)) refs.push(v.reference);
  $("#v-reference").replaceChildren(
    h("option", { value: "" }, "None: described in words"),
    ...refs.map((r) => h("option", { value: r }, r)),
  );
  $("#v-reference").value = v.reference ?? "";
  $("#v-voice").value = v.voice_caption ?? "";
  $("#v-style").value = v.style_caption ?? "";
  $("#v-tag").value = v.tag ?? "";
  $("#v-seed").value = v.seed ?? 20251213;
  $("#v-speed").value = v.speed ?? 1;
  $("#o-speed").textContent = `×${Number(v.speed ?? 1).toFixed(2)}`;
}

function readVoice() {
  const v = { ...(cur.form.edit.voice[lang] ?? {}) };
  v.voice_caption = $("#v-voice").value.trim();
  v.style_caption = $("#v-style").value.trim();
  v.tag = $("#v-tag").value.trim();
  v.reference = $("#v-reference").value;
  v.seed = Math.max(0, parseInt($("#v-seed").value, 10) || 0);
  v.speed = Number($("#v-speed").value);
  for (const k of ["style_caption", "tag", "reference"]) if (!v[k]) delete v[k];
  cur.form.edit.voice[lang] = v;
  $("#o-speed").textContent = `×${v.speed.toFixed(2)}`;
}

// ---------- effects ----------
function choices(key) {
  const o = options.effects;
  const found = key === "at" ? o?.punch_in?.at : o?.[key];
  return Array.isArray(found) && found.length ? found : FX_CHOICES[key];
}
function drawEffects() {
  const fx = cur.form.edit.effects;
  const fill = (sel, key, value) => {
    const list = [...choices(key)];
    if (value && !list.includes(value)) list.push(value);
    $(sel).replaceChildren(...list.map((v) => h("option", { value: v }, FX_LABELS[key]?.[v] ?? v)));
    $(sel).value = value;
  };
  fill("#x-cut", "cut", fx.cut);
  fill("#x-text", "text", fx.text);
  fill("#x-keywords", "keywords", fx.keywords);
  fill("#x-title", "title", fx.title);
  fill("#x-punch-at", "at", fx.punch_in.at);
  $("#x-punch").checked = !!fx.punch_in.on;
  $("#x-punch-at").disabled = $("#x-punch-scale").disabled = !fx.punch_in.on;
  $("#x-punch-scale").value = fx.punch_in.scale;
  $("#x-shake").checked = !!fx.shake;
}
function readEffects() {
  const fx = cur.form.edit.effects;
  fx.cut = $("#x-cut").value;
  fx.text = $("#x-text").value;
  fx.keywords = $("#x-keywords").value;
  fx.title = $("#x-title").value;
  fx.shake = $("#x-shake").checked;
  fx.punch_in = { ...fx.punch_in, on: $("#x-punch").checked, at: $("#x-punch-at").value, scale: Number($("#x-punch-scale").value) };
  $("#x-punch-at").disabled = $("#x-punch-scale").disabled = !fx.punch_in.on;
}

/** The sample subtitle as words, and the classes and timings that animate the preview like the render would. */
function previewEffects(force = false) {
  const fx = cur.form.edit.effects;
  const key = JSON.stringify([fx, lang]);
  const sub = $("#pv-sub");
  const words = SAMPLE_WORDS[lang];
  sub.replaceChildren(...words.map(([w, kw], i) => {
    const span = h("span", { class: `w${kw ? " kw" : ""}${kw && fx.keywords === "colour_scale" ? " scale" : ""}` }, w);
    if (fx.text === "karaoke") span.style.animationDelay = `${0.4 + (i * 1.2) / words.length}s`;
    return span;
  }));
  $("#o-punch").textContent = `×${Number(fx.punch_in.scale).toFixed(2)}`;
  const notes = [];
  if (fx.cut === "freeze") notes.push("Freeze: the picture stops for half a second on reactions; the sound goes on.");
  if (fx.punch_in.on && fx.punch_in.at === "sfx") notes.push("Punch-ins follow the sound effects the script picks.");
  $("#x-note").textContent = notes.join(" ");
  if (!force && key === played) return;
  played = key;
  const canvas = $("#canvas"), video = $("#video");
  canvas.style.setProperty("--title-at", "0s");
  canvas.style.setProperty("--cut-at", "0.2s");
  canvas.style.setProperty("--text-at", "0.4s");
  canvas.style.setProperty("--punch-at", "1.4s");
  canvas.style.setProperty("--shake-at", "2.2s");
  canvas.style.setProperty("--punch", String(fx.punch_in.scale));
  canvas.classList.remove("fx-run");
  video.className = "video";
  sub.className = `pv-sub t-${fx.text}`;
  $("#pv-top").className = `pv-top ti-${fx.title}`;
  $("#pv-flash").className = `pv-flash${fx.cut === "flash" ? " on" : ""}`;
  // One animation per element at a time: the cut, then the punch-in, then the shake.
  const moves = [];
  if (["zoom", "whip", "freeze"].includes(fx.cut)) moves.push(`cut-${fx.cut}`);
  if (fx.punch_in.on) moves.push("punch");
  if (fx.shake) moves.push("shake");
  void canvas.offsetWidth; // restart the animations
  canvas.classList.add("fx-run");
  let n = 0;
  const next = () => {
    video.className = "video";
    if (n < moves.length) {
      void video.offsetWidth;
      video.classList.add(moves[n++]);
    }
  };
  video.onanimationend = next;
  next();
}

// ---------- sounds ----------
function selection(kind) {
  return kind === "sfx" ? cur.form.edit.sound.sfx : cur.form.edit.music.bgm;
}
function choose(kind, cat, value) {
  const sel = selection(kind);
  if (value == null || (Array.isArray(value) && !value.length)) delete sel[cat];
  else sel[cat] = value;
  drawSounds(kind);
  update();
}

function drawSounds(kind) {
  const box = $(`#${kind}`);
  const sel = selection(kind);
  const lim = options.limits[kind] ?? DEFAULT_LIMITS[kind];
  const cats = library[kind].map((cat) => {
    const chosen = sel[cat.id];
    const all = chosen === "all";
    const ids = all ? cat.clips.map((c) => c.id) : Array.isArray(chosen) ? chosen : [];
    const head = h("div", { class: "cat-head" },
      h("label", {}, h("input", { type: "checkbox", checked: chosen != null, onchange: (e) => choose(kind, cat.id, e.target.checked ? "all" : null) }), cat.name || cat.id),
      chosen != null ? h("label", { class: "sub" }, h("input", { type: "checkbox", checked: all, onchange: (e) => choose(kind, cat.id, e.target.checked ? "all" : cat.clips.map((c) => c.id)) }), "All clips, also new ones") : null,
      cat.builtin ? null : h("button", { type: "button", class: "btn small", onclick: () => removeCategory(kind, cat) }, "Delete category"),
      cat.description ? h("span", { class: "sub" }, cat.description) : null,
    );
    const clips = h("ul", { class: "clips" },
      ...cat.clips.map((clip) => h("li", {},
        h("button", { type: "button", class: "play", "aria-label": `Play ${clip.name || clip.id}`, onclick: (e) => play(e.currentTarget, kind, cat.id, clip.id) }),
        h("label", {},
          h("input", {
            type: "checkbox", checked: ids.includes(clip.id), disabled: chosen == null || all,
            onchange: (e) => choose(kind, cat.id, e.target.checked ? [...ids, clip.id] : ids.filter((x) => x !== clip.id)),
          }),
          h("span", {}, clip.name || clip.id),
          h("span", { class: "sub num" }, clip.duration_sec != null ? `${Number(clip.duration_sec).toFixed(1)} s` : "")),
        clip.builtin ? null : h("button", { type: "button", class: "btn small", onclick: () => removeClip(kind, cat, clip) }, "Delete"))),
    );
    const file = h("input", { type: "file", accept: "audio/wav,audio/mpeg,audio/ogg,audio/flac,audio/mp4,.wav,.mp3,.ogg,.flac,.m4a" });
    const upload = h("div", { class: "row" }, file,
      h("button", { type: "button", class: "btn small", onclick: (e) => uploadClip(e.currentTarget, kind, cat, file) }, "Upload"),
      h("span", { class: "sub" }, `up to ${Math.round((lim.max_bytes ?? 0) / 1048576)} MB, ${lim.max_sec ?? "?"} s`));
    return h("div", { class: "cat" }, head, clips, upload);
  });
  const add = addCategoryForm(kind);
  const note = h("p", { class: "sub" }, "Uploads, new and deleted categories take effect at once, for every class. Ticks are saved with Save.");
  box.replaceChildren(...cats, note, add);
}

function addCategoryForm(kind) {
  const id = h("input", { placeholder: "id, e.g. cute", maxlength: "32", autocapitalize: "off", spellcheck: "false" });
  const label = h("input", { placeholder: "Name", maxlength: "60" });
  const desc = h("textarea", { rows: "2", maxlength: "300", placeholder: "When it fits (the script writer reads this)" });
  const go = async (e) => {
    e.currentTarget.disabled = true;
    try {
      await json("POST", `sounds/${kind}/categories`, { id: id.value.trim(), name: label.value.trim(), description: desc.value.trim() });
      await loadLibrary();
      drawSounds(kind);
      say("Category added.");
    } catch (err) {
      say(err.message, true);
    }
    e.currentTarget.disabled = false;
  };
  return h("div", { class: "add-cat" }, id, label, desc, h("div", { class: "row" }, h("button", { type: "button", class: "btn small", onclick: go }, "Add category")));
}

function play(btn, kind, cat, clip) {
  const src = `${API}sounds/${kind}/${cat}/clips/${clip}.wav`;
  document.querySelectorAll(".play.on").forEach((b) => b.classList.remove("on"));
  if (player.dataset.src === src && !player.paused) {
    player.pause();
    return;
  }
  player.dataset.src = src;
  player.src = src;
  btn.classList.add("on");
  player.onended = player.onpause = () => btn.classList.remove("on");
  player.play().catch(() => { btn.classList.remove("on"); say("This clip cannot be played.", true); });
}

async function uploadClip(btn, kind, cat, input) {
  const file = input.files?.[0];
  const lim = options.limits[kind] ?? DEFAULT_LIMITS[kind];
  if (!file) return say("Choose a file first.", true);
  if (lim.max_bytes && file.size > lim.max_bytes) return say(`The file is larger than ${Math.round(lim.max_bytes / 1048576)} MB.`, true);
  const clipName = file.name.replace(/\.[^.]+$/, "").slice(0, 60) || "clip";
  btn.disabled = true;
  say("Uploading…");
  try {
    const clip = await (await api("POST", `sounds/${kind}/${cat.id}/clips?name=${encodeURIComponent(clipName)}`, file, true)).json();
    await loadLibrary();
    const sel = selection(kind);
    if (Array.isArray(sel[cat.id]) && clip.id) sel[cat.id] = [...sel[cat.id], clip.id];
    drawSounds(kind);
    update();
    say(`Uploaded “${clip.name ?? clipName}”.`);
  } catch (e) {
    say(e.message, true);
  }
  btn.disabled = false;
}

async function removeClip(kind, cat, clip) {
  if (!confirm(`Delete “${clip.name || clip.id}” from the library?`)) return;
  try {
    await api("DELETE", `sounds/${kind}/${cat.id}/clips/${clip.id}`);
    await loadLibrary();
    const sel = selection(kind);
    if (Array.isArray(sel[cat.id])) choose(kind, cat.id, sel[cat.id].filter((x) => x !== clip.id));
    else drawSounds(kind);
    say("Clip deleted.");
  } catch (e) {
    say(e.message, true);
  }
}

async function removeCategory(kind, cat) {
  if (!confirm(`Delete the category “${cat.name || cat.id}” and its clips?`)) return;
  try {
    await api("DELETE", `sounds/${kind}/categories/${cat.id}`);
    await loadLibrary();
    choose(kind, cat.id, null);
    say("Category deleted.");
  } catch (e) {
    say(e.message, true);
  }
}

// ---------- preview ----------
function loadSample() {
  const img = $("#sample");
  const stand = document.querySelector(".video .stand-in") ?? h("div", { class: "stand-in" });
  if (!stand.isConnected) $("#video").append(stand);
  img.hidden = true;
  stand.hidden = false;
  if (cur.isNew) return;
  const job = cur.samples[0];
  img.onload = () => { img.hidden = false; stand.hidden = true; fitVideo(); };
  img.onerror = () => { img.hidden = true; stand.hidden = false; fitVideo(); };
  img.src = `${API}classes/${cur.id}/sample.jpg${job ? `?job=${encodeURIComponent(job)}` : ""}`;
}

/** Size the video inside the 9:16 frame as the render does, so the rounded corners are where they will be. */
function fitVideo() {
  const canvas = $("#canvas");
  const W = canvas.clientWidth, H = canvas.clientHeight;
  const img = $("#sample");
  const box = img.hidden ? document.querySelector(".video .stand-in") : img;
  if (!box || !W) return;
  const aspect = !img.hidden && img.naturalWidth ? img.naturalWidth / img.naturalHeight : 9 / 16;
  const [w, h2] = aspect < W / H ? [H * aspect, H] : [W, W / aspect];
  box.style.width = `${w}px`;
  box.style.height = `${h2}px`;
  const pct = Number(cur?.form.edit.frame.corner_radius_pct ?? 0);
  canvas.style.setProperty("--radius", `${(Math.min(w, h2) * pct) / 100}px`);
}

function update() {
  if (!cur) return;
  const e = cur.form.edit, s = e.subtitles;
  const canvas = $("#canvas");
  canvas.style.setProperty("--bg", e.frame.background);
  canvas.style.setProperty("--primary", s.primary);
  canvas.style.setProperty("--outline", s.outline);
  canvas.style.setProperty("--accent", s.accent);
  canvas.style.setProperty("--scale", String(s.size_scale));
  canvas.style.fontFamily = `"${s.font}", ${/serif/i.test(s.font) && !/sans/i.test(s.font) ? "serif" : "sans-serif"}`;
  const [top] = SAMPLE_TEXT[lang];
  $("#pv-top").textContent = top;
  $("#pv-top").hidden = e.frame.layout === "full_bleed";
  previewEffects();
  for (const [sel, [path, fmt, out]] of Object.entries(NUMBERS)) $(out).textContent = fmt(Number(get(cur.form, path)));
  fitVideo();
  const patch = changes();
  for (const el of document.querySelectorAll("details")) el.classList.remove("dirty");
  const sections = { fit: 0, name: 0, status: 0, subtitles: 1, frame: 1, effects: 2, sound: 3, music: 4, voice: 5, voiceover: 5, prompts: 6 };
  const all = document.querySelectorAll(".fields > details");
  for (const p of leaves(patch ?? {})) {
    const key = p.startsWith("edit.") ? p.split(".")[1] : p.split(".")[0];
    all[sections[key]]?.classList.add("dirty");
  }
  $("#save").disabled = !dirty();
  $("#discard").disabled = !dirty() || cur.isNew;
  if (dirty()) say(cur.isNew ? "New class, not saved yet." : `Unsaved: ${leaves(patch).length} change(s).`);
}

// ---------- saving ----------
async function save() {
  const patch = changes() ?? {};
  $("#save").disabled = true;
  try {
    let snap;
    if (cur.isNew) {
      const f = cur.form;
      const body = { id: f.id.trim(), name: f.name.trim(), status: f.status, fit: f.fit };
      if (patch.edit) body.edit = strip(patch.edit);
      snap = await json("POST", "classes", body);
    } else {
      snap = await json("PATCH", `classes/${cur.id}`, patch);
    }
    const what = leaves(patch).map((p) => p.replace(/^edit\./, "")).join(", ");
    cur = { id: snap.id, isNew: false, own: snap, base: baseOf(snap), samples: snap.samples ?? cur.samples };
    cur.form = clone(cur.base);
    await loadClasses();
    show();
    const again = snap.rechecking?.length ? ` ${snap.rechecking.length} waiting video(s) get another try.` : "";
    say(`Saved, version ${snap.version}. Changed: ${what || "nothing"}.${again}`);
  } catch (e) {
    say(e.message, true);
    $("#save").disabled = false;
  }
}
/** A new class has nothing to remove: drop the nulls of the patch. */
function strip(x) {
  if (!isObj(x)) return x;
  return Object.fromEntries(Object.entries(x).filter(([, v]) => v !== null).map(([k, v]) => [k, strip(v)]));
}

async function activate(status) {
  try {
    const snap = await json("PATCH", `classes/${cur.id}`, { status });
    cur.own = snap;
    cur.base.status = cur.form.status = snap.status;
    await loadClasses();
    show();
    say(status === "active" ? "The class is on." : "The class is on as a draft.");
  } catch (e) {
    say(e.message, true);
  }
}

async function previewVoice() {
  readVoice();
  const v = cur.form.edit.voice[lang];
  if (!v?.voice_caption) return voiceSays("Describe who speaks first.");
  const btn = $("#v-preview");
  btn.disabled = true;
  voiceSays("Making the preview. It goes next on the voice model, after the line in progress…");
  try {
    const body = { lang, voice: v };
    const text = $("#v-text").value.trim();
    if (text) body.text = text;
    const blob = await (await api("POST", "tts/preview", body)).blob();
    const audio = $("#v-audio");
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(blob);
    audio.hidden = false;
    audio.play().catch(() => {});
    voiceSays("");
  } catch (e) {
    voiceSays(e.message.includes("being made") ? "Another preview is being made. Try again in a moment." : e.message);
  }
  btn.disabled = false;
}
const voiceSays = (msg) => { $("#v-status").textContent = msg; };

function say(msg, bad = false) {
  const p = $("#save-status");
  p.textContent = msg;
  p.classList.toggle("bad", bad);
}

// ---------- events ----------
function wire() {
  for (const [sel, path] of Object.entries(BIND)) {
    $(sel).addEventListener("input", (e) => { put(cur.form, path, sel.startsWith("#f-") && e.target.type === "color" ? e.target.value.toUpperCase() : e.target.value); update(); });
  }
  $("#f-status").addEventListener("change", (e) => { cur.form.status = e.target.value; update(); });
  $("#f-include").addEventListener("input", (e) => { cur.form.fit.include = lines(e.target.value); update(); });
  $("#f-exclude").addEventListener("input", (e) => { cur.form.fit.exclude = lines(e.target.value); update(); });
  for (const [sel, [path]] of Object.entries(NUMBERS)) {
    $(sel).addEventListener("input", (e) => { put(cur.form, path, Number(e.target.value)); update(); });
  }
  for (const sel of ["#v-reference", "#v-voice", "#v-style", "#v-tag", "#v-seed", "#v-speed"]) {
    $(sel).addEventListener("input", () => { readVoice(); update(); });
  }
  for (const sel of ["#x-cut", "#x-text", "#x-keywords", "#x-title", "#x-punch", "#x-punch-at", "#x-punch-scale", "#x-shake"]) {
    $(sel).addEventListener("input", () => { readEffects(); update(); });
  }
  $("#x-play").addEventListener("click", () => previewEffects(true));
  $("#v-preview").addEventListener("click", previewVoice);
  $("#save").addEventListener("click", save);
  $("#discard").addEventListener("click", () => { cur.form = clone(cur.base); show(); say("Changes discarded."); });
  $("#new-class").addEventListener("click", newClass);
  for (const b of document.querySelectorAll("[data-activate]")) b.addEventListener("click", () => activate(b.dataset.activate));
  addEventListener("beforeunload", (e) => { if (dirty()) e.preventDefault(); });
  addEventListener("resize", fitVideo);
  const THEMES = ["auto", "light", "dark"];
  let theme = "auto";
  try { theme = localStorage.getItem("lss-theme") ?? "auto"; } catch { /* private mode */ }
  const setTheme = (t) => {
    theme = THEMES.includes(t) ? t : "auto";
    if (theme === "auto") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = theme;
    $("#theme").textContent = `Theme: ${theme}`;
    try { localStorage.setItem("lss-theme", theme); } catch { /* private mode */ }
  };
  setTheme(theme);
  $("#theme").addEventListener("click", () => setTheme(THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]));
}

async function start() {
  wire();
  try {
    await Promise.all([loadOptions(), loadLibrary()]);
    await loadClasses();
    const want = new URLSearchParams(location.search).get("class");
    const first = classes.find((c) => c.id === want) ?? classes.find((c) => c.status === "proposed") ?? classes[0];
    if (first) await pick(first.id);
  } catch (e) {
    const lost = $("#lost");
    lost.textContent = `Cannot load the classes: ${e.message}`;
    lost.hidden = false;
  }
}
start();
