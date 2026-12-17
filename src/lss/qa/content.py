"""The texts of the video, from the records the stages left: out/render.json (what is shown and when, the voice),
narration/script.json (the story and fact checks) and subs/cues.json (the translation)."""

from __future__ import annotations

from lss.brain.lang import generic_words
from lss.qa.finding import CODE, LLM, WARN, finding
from lss.subs.lines import clean_text, rules_for, text_size
from lss.subs.schedule import FAST_CPS

OUT_TOL = 0.05  # s
VOICE_TOL = 0.15  # s, a narration caption against its voice line
MIN_CUT_CHARS = 8  # a shorter text has nothing to cut: showing it briefly is not the writer's fault
SOURCE_WORDS = 2  # a text of this many words has a meaning that must be translated; one word may be a plate or a name


def _key(text: object) -> str:
    return "".join(c for c in str(text or "").casefold() if c.isalnum())


def check_story(script: dict) -> list[dict]:
    """The script's own checks, after its rewrites: a check that failed or could not run fails here."""
    checks = script.get("checks") or {}
    found = []
    last = (script.get("rechecked") or {}).get("joke_check") or script.get("joke_check") or {}
    last = last.get("after_fix") or last
    records = [*(script.get("fact_check") or []), *((script.get("rechecked") or {}).get("fact_check") or [])]
    if checks.get("joke") == "failed":
        why = "; ".join(map(str, last.get("problems") or [])) or "problems were left"
        found.append(finding("story", f"the story check failed: {why}", cause=LLM, stage="script"))
    elif checks.get("joke") == "unverified":
        found.append(finding("story", "the story check could not run", cause=LLM, stage="script"))
    lang = script.get("lang") or "ja"
    final = [x.get("text") for x in [*(script.get("lines") or []), *(script.get("captions") or [])]]
    final += [*(script.get("hook_title") or []), script.get("title")]
    final = {_key(x) for x in final if x}
    weak = [r for r in records if (fix := r.get("fix")) and _key(fix) in final and generic_words(fix, lang)]
    if checks.get("fact") == "failed":
        claims = "; ".join(f"{r.get('text')} ({r.get('problem')})" for r in records[-3:])
        found.append(finding("facts", f"claims the fact check rejects: {claims}", cause=LLM, stage="script"))
    elif checks.get("fact") == "unverified":
        found.append(finding("facts", "the fact check could not run", cause=LLM, stage="script"))
    elif weak:
        found.append(finding("facts", f"a fact fix became generic praise: {weak[0]['fix']}", cause=LLM, stage="script"))
    return found


def check_voices(script: dict) -> list[dict]:
    """Doubt about who speaks (lss.brain.speakers): voices kept apart, or none detected. In older scripts, two
    voices under one speaker label. A warning only."""
    if "people" in script:
        status = script.get("speaker_check")
        if status not in ("uncertain", "fallback", "undetected") or not script["people"]:
            return []
        detail = f"speakers: {script['people'][0].get('reason') or status}"
        cause = CODE if status == "undetected" else LLM
        return [finding("speakers", detail, severity=WARN, cause=cause, stage="script")]
    names = [v.get("label") for v in script.get("voices") or [] if v.get("label")]
    twice = sorted({x for x in names if names.count(x) > 1})
    if not twice:
        return []
    detail = f"two voices have the same speaker label: {', '.join(twice)}"
    return [finding("speakers", detail, severity=WARN, stage="script")]


def check_translation(cues: dict) -> list[dict]:
    """Text that should have been translated and has no translation."""
    found = []
    if cues.get("backend") != "local_llm":  # nothing was translated, or by a backend that takes no feedback
        return found
    for c in cues.get("cues") or []:
        if c.get("source_text") and not clean_text(str(c.get("text") or "")):
            found.append(
                finding(
                    "translation",
                    f"no translation for {c['source_text']!r}",
                    cause=LLM,
                    stage="subs",
                    time=c.get("start"),
                )
            )
    for b in cues.get("burned_in") or []:
        if b.get("reason") != "no_usable_translation":
            continue
        source = str(b.get("source_text") or "")
        sentence = len(source.split()) >= SOURCE_WORDS
        found.append(
            finding(
                "translation",
                f"text in the picture was not translated: {source!r}",
                severity="fail" if sentence else WARN,
                cause=LLM,
                stage="subs",
                time=b.get("start"),
            )
        )
    return found


def check_shown(render: dict, cues: dict) -> list[dict]:
    """The texts as the render placed them (`render.json` `shown`)."""
    if "shown" not in render:
        return [finding("texts", "render.json does not list the texts shown: not checked", severity=WARN)]
    lang = render.get("lang") or "ja"
    rules = rules_for(lang)
    fast = FAST_CPS.get(lang, rules.chars_per_sec * 1.5)
    duration = float(render.get("duration_sec") or 0.0)
    voice = {v["i"]: v for v in render.get("voice") or []}
    by_llm = cues.get("backend") == "local_llm"
    found = []
    for v in voice.values():
        if duration and v["end"] > duration + OUT_TOL:
            found.append(finding("voice_outside", f"voice line {v['i']} ends after the video", time=v["start"]))
    for c in render["shown"]:
        a, b = float(c.get("start") or 0.0), float(c.get("end") or 0.0)
        text, kind = str(c.get("text") or ""), str(c.get("kind") or "caption")
        translated = kind in ("dialogue", "overlay") and by_llm and _key(c.get("source_text")) != _key(text)
        stage = "subs" if kind in ("dialogue", "overlay") else "script"
        if not clean_text(text):
            found.append(finding("translation", f"a {kind} without text", cause=LLM, stage=stage, time=a))
            continue
        if a < -OUT_TOL or (duration and b > duration + OUT_TOL) or b <= a:
            found.append(finding("text_outside", f"{kind} {text!r} is shown from {a:.2f} to {b:.2f} s", time=a))
        if kind == "narration" and (v := voice.get(c.get("line"))):
            if a < v["start"] - VOICE_TOL or b > v["end"] + VOICE_TOL:
                detail = f"caption {a:.2f}-{b:.2f} s, its voice line {v['start']:.2f}-{v['end']:.2f} s: {text!r}"
                found.append(finding("caption_sync", detail, time=a))
        # A dialogue line in the video's own language is shown as it was said: nothing to rewrite.
        writable = translated or kind not in ("dialogue", "overlay")
        cause = LLM if writable else CODE
        if any(len(x) > rules.max_chars for x in text.split("\n")):
            found.append(
                finding(
                    "line_length",
                    f"{kind} has a line over {rules.max_chars} characters: {text!r}",
                    severity="fail" if writable else WARN,
                    cause=cause,
                    stage=stage,
                    time=a,
                )
            )
        if kind != "narration" and b > a:
            speed = text_size(text) / (b - a)
            if speed > fast or b - a < rules.min_sec - 0.05:
                serious = writable and speed > fast and text_size(text) > MIN_CUT_CHARS
                detail = f"{kind} too long to read in {b - a:.1f} s ({speed:.0f} characters/s): {text!r}"
                found.append(
                    finding(
                        "reading_speed", detail, severity="fail" if serious else WARN, cause=cause, stage=stage, time=a
                    )
                )
    return found


def check_schedule(render: dict, cues: dict) -> list[dict]:
    """What had no room on screen, and texts in the middle of the picture."""
    record = render.get("schedule") or {}
    found = []
    for x in record.get("left_out") or []:
        why, kind = str(x.get("why") or ""), str(x.get("kind") or "caption")
        if why in ("duplicate", "after the end of the video"):
            continue
        lost = kind == "dialogue" and cues.get("backend") == "local_llm"
        found.append(
            finding(
                "left_out",
                f"{kind} {x.get('text')!r} is not shown ({why})",
                severity="fail" if lost else WARN,
                cause=LLM,
                stage="subs" if kind in ("dialogue", "overlay") else "script",
                time=x.get("start"),
            )
        )
    for x in record.get("narration_hidden") or []:
        found.append(
            finding(
                "narration_hidden",
                f"our caption {x.get('text')!r} gave way to what is said",
                severity=WARN,
                time=x.get("start"),
            )
        )
    for w in map(str, render.get("warnings") or []):  # lss.render.audio: a line that did not fit the video
        if "is cut at the end of the video" in w or "dropped (no time left" in w:
            found.append(finding("line_length", w, cause=LLM, stage="script"))
    for x in render.get("centred_text") or []:
        found.append(finding("centred_text", f"text in the middle of the picture: {x}"))
    return found


def _covered(line: dict, regions: list[dict]) -> bool:
    """Every frame of the line is inside a softened rectangle that holds its (padded) box."""
    x, y, w, h = line["region"]
    need = [(line["first"], line["stop"])]
    for r in regions:
        rx, ry, rw, rh = r["region"]
        if not (rx <= x and ry <= y and rx + rw >= x + w and ry + rh >= y + h):
            continue
        left = []
        for a, b in need:
            for c, d in r["spans"]:
                if c < b and d > a:
                    if a < c:
                        left.append((a, c))
                    if d < b:
                        left.append((d, b))
                    break
            else:
                left.append((a, b))
        need = left
        if not need:
            return True
    return not need


def _check_blur_plan(mode: str | None, plan: dict | None) -> list[dict]:
    """Blur mode softens every stored line for its whole time (no exceptions); plain mode softens nothing."""
    if plan is None:
        return []
    if mode != "blur":
        return [finding("overlay_blur", f"blur plan in {mode} mode", cause=CODE)] if plan.get("regions") else []
    return [
        finding(
            "overlay_blur",
            f"line {x['id']} is not softened in frames {x['first']}-{x['stop']}",
            time=None,
            cause=CODE,
        )
        for x in plan.get("lines") or []
        if not _covered(x, plan.get("regions") or [])
    ]


def check_overlay(render: dict) -> list[dict]:
    """The draws of translations over burned-in text (render.json `overlay`, absent in older records): each is
    inside the picture, the picture's own texts do not touch, blur agrees with the draw, and a text that could not be
    placed is reported. These are faults of the pipeline's geometry, not of a model: no retry of a text stage."""
    record = render.get("overlay")
    if not record:
        return []
    found = []
    draws = record.get("draws") or []
    mode = record.get("mode")
    plan = record.get("blur_plan")
    found += _check_blur_plan(mode, plan)
    left, top, right, bottom = record.get("picture") or [0, 0, 1080, 1920]
    for d in draws:
        x1, y1, x2, y2 = d.get("text_bounds") or d.get("projected")
        if x1 < left or x2 > right or y1 < top or y2 > bottom:
            found.append(
                finding("overlay_geometry", f"translation {d['id']} reaches outside the picture", time=d["start"])
            )
        blur = d.get("blur")
        if plan is not None:  # the blur plan softens every stored line: the draws carry no blur of their own
            pass
        elif (mode == "blur") != bool(blur):
            found.append(finding("overlay_blur", f"{d['id']}: blur does not match mode {mode}", time=d["start"]))
        elif blur and blur.get("frames") != [d["first_frame"], d["stop_frame"]]:
            found.append(
                finding("overlay_blur", f"{d['id']}: blur and text are not on the same frames", time=d["start"])
            )
        rows = d.get("source_rows") or []
        if plan is None and mode == "blur" and len(rows) > 1 and len(d.get("blurs") or []) != len(rows):
            found.append(
                finding(
                    "overlay_blur", f"{d['id']}: a softened rectangle for each printed row is missing", time=d["start"]
                )
            )
        if plan is None and any(x.get("frames") != [d["first_frame"], d["stop_frame"]] for x in d.get("blurs") or []):
            found.append(
                finding("overlay_blur", f"{d['id']}: blur and text are not on the same frames", time=d["start"])
            )
    for p in render.get("placements") or []:  # speech on its printed subtitle: drawn there, or at the bottom
        mine = [d for d in draws if d.get("placement") == p.get("id")]
        if p.get("status") == "in_place" and not mine:
            found.append(finding("overlay_placement", f"speech {p.get('id')} is said to be in place but not drawn"))
        if p.get("status") == "bottom" and mine:
            found.append(
                finding("overlay_placement", f"speech {p.get('id')} is drawn twice: in place and at the bottom")
            )
    for i, a in enumerate(draws):
        for b in draws[i + 1 :]:
            if a["first_frame"] < b["stop_frame"] and b["first_frame"] < a["stop_frame"]:
                p, q = a["text_bounds"], b["text_bounds"]
                if p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]:
                    found.append(
                        finding("overlay_geometry", f"translations {a['id']} and {b['id']} overlap", time=a["start"])
                    )
    for s in record.get("skipped") or []:
        if s.get("reason") in ("no_fit", "too_many_regions", "cropped"):
            found.append(
                finding(
                    "overlay_omitted",
                    f"{s['id']} got no translation ({s['reason']})",
                    severity=WARN,
                    time=s.get("start"),
                )
            )
    return found
