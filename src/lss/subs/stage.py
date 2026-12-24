"""subs stage: <job>/asr/transcript.json + highlight/segments.json -> <job>/subs/{cues.json, subs.srt, subs.ass}."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import replace
from pathlib import Path

from lss.asr.srt import to_srt
from lss.classes.model import job_edit
from lss.config import Config
from lss.qa.feedback import note as qa_note
from lss.subs.anchor import DEFAULT_SPEECH_Y, UNPAIRED_MIN_SEC, Placed, mark_shifted, place_sentences
from lss.subs.ass import Layout, build_ass
from lss.subs.burned import (
    _beside,
    active_boxes,
    box_slices,
    eligible,
    live,
    match_speech,
    on_screen,
    placements,
    plan,
    readable_starts,
    run_min_sec,
    speech_matches,
    state_runs,
    translated,
    versions,
    zones,
)
from lss.subs.burned import units as overlay_units
from lss.subs.cues import Unit, build_cues, units_in_clip
from lss.subs.lines import LineRules, rules_for
from lss.subs.pieces import cut_all
from lss.subs.place import attach_speech, group_captions
from lss.subs.print_language import decide, profile_of, row_langs
from lss.subs.restore import (
    Restored,
    Sentence,
    merge_restored,
    mixed_digest,
    pair,
    restore,
    restored_from_record,
    sentences_in_clip,
    speech_restore,
    views_of,
)
from lss.subs.situation import Situation, situation_from
from lss.subs.translate import (
    Chat,
    DeeplTranslator,
    LocalLlmTranslator,
    TranslateError,
    Translator,
    env_chat,
    load_glossary,
)


class SubsError(RuntimeError):
    retryable = False


def _claimed_keys(claims: dict[int, list]) -> set[tuple]:
    return {(c.view.key[0], round(c.view.start, 3)) for rows in claims.values() for c in rows}


def _skipped(entries: list[dict], claims: dict[int, list], lang: str) -> dict[int, set]:
    """Per entry, the start times of the states that need no translation of their own: spoken, or readable."""
    claimed = _claimed_keys(claims)
    return {
        i: {start for ident, start in claimed if ident == e.get("id")} | readable_starts(e, lang)
        for i, e in enumerate(entries)
    }


def print_run_plan(
    entries: list[dict], claims: dict[int, list], min_sec: float, clip_end: float, lang: str = ""
) -> list[dict]:
    """Freeze independent OCR claims, then describe the remaining print runs (burned.state_runs, the rule of
    burned.live), clipped to the clip. The records are additive: the entries and their box slices remain the source of
    blur geometry, while a run only owns translation.
    """
    translate = [e for e in entries if e.get("reason") not in ("cut_off_or_mark", "false_read")]
    runs: list[dict] = []
    for run in state_runs(translate, _skipped(translate, claims, lang), clip_end):
        keys, raw = [], []
        for i, n in run["members"]:
            entry = translate[i]
            entry["min_sec"], entry["clip_end"] = min_sec, clip_end
            a, _, source, _ = versions(entry)[n]
            if not entry.get("states") and entry.get("provenance"):
                keys += [f"{p.get('id')}@{round(float(p['start']) * 1000)}" for p in entry["provenance"]]
                raw += [str(p.get("text") or "") for p in entry["provenance"]]
            else:
                for t, read in (entry.get("_raw_states") or {}).get(a, [(a, source)]):
                    keys.append(f"{entry.get('id')}@{round(t * 1000)}")
                    raw.append(str(read))
        i, n = run["members"][0]
        run_id = f"print-{translate[i].get('id')}-{round(versions(translate[i])[n][0] * 1000)}"
        shown = eligible(run, run_min_sec(translate[i], run, min_sec))
        runs.append(
            {
                "run_id": run_id,
                "member_state_keys": keys,
                "raw_readings": raw,
                "selected_text": str(run["text"]),
                "reason": "eligible" if shown else "unpaired_too_short",
                "start": round(run["start"], 3),
                "end": round(run["end"], 3),
                "covered_ms": round((run["end"] - run["start"]) * 1000),
                "eligible": shown,
                "translation_id": run_id if shown else None,
                "rejected_boundaries": list(run.get("rejected_boundaries") or []),
            }
        )
    for entry in entries:
        entry.pop("_raw_states", None)
    return runs


def _piece(entry: dict, states: list[tuple], text: str) -> dict:
    """The part [start, end) of a stateful text as a text of its own, with the boxes it had then."""
    start, end = states[0][0], states[-1][1]
    piece = {**entry, "start": start, "end": end, "source_text": text}
    piece.pop("states", None)
    box = list(entry["box"])
    piece["frames"] = [f for f in entry.get("frames") or [] if start <= f["t"] < end] or [{"t": start, "box": box}]
    piece["slices"] = [
        {"start": max(a, start), "end": min(b, end), "boxes": [b_box]}
        for a, b, b_box in active_boxes(entry)
        if a < end and b > start
    ]
    piece["provenance"] = [
        {"id": entry.get("id"), "start": a, "end": b, "text": src, "box": box, "frames": []} for a, b, src, _ in states
    ]
    return piece


def _reconcile_unclaimed(entries: list[dict], claims: dict[int, list], lang: str = "") -> list[dict]:
    """Join the printed states of one reading left after speech ownership is fixed, so it is one translation.

    Matching must see every original OCR state, so this runs after it. States of one reading become one state; a
    reading that runs across texts becomes one text of its own, keeping the boxes and times of its parts.
    """
    runs = state_runs(entries, _skipped(entries, claims, lang))
    run_of = {member: r for r, run in enumerate(runs) for member in run["members"]}
    entries_in = [{i for i, _ in run["members"]} for run in runs]

    parts: list[tuple[int | None, dict]] = []  # (run shared with another text, entry)
    for i, entry in enumerate(entries):
        vs = versions(entry)
        groups: list[tuple[int | None, list[int]]] = []
        for n in range(len(vs)):
            r = run_of.get((i, n))
            if groups and r is not None and groups[-1][0] == r:
                groups[-1][1].append(n)
            else:
                groups.append((r, [n]))
        shared = [r if r is not None and len(entries_in[r]) > 1 else None for r, _ in groups]
        if all(r is None for r in shared):
            if len(groups) == len(vs):
                parts.append((None, entry))
            elif len(groups) == 1:
                run = runs[groups[0][0]]
                merged = {**entry, "start": vs[0][0], "end": vs[-1][1], "source_text": run["text"]}
                merged.pop("states", None)
                merged["provenance"] = [
                    {"id": entry.get("id"), "start": a, "end": b, "text": src, "box": list(entry["box"]), "frames": []}
                    for a, b, src, _ in vs
                ]
                parts.append((None, merged))
            else:
                states = [
                    {"t": vs[ns[0]][0], "source_text": runs[r]["text"] if r is not None else vs[ns[0]][2]}
                    for r, ns in groups
                ]
                raw = {vs[ns[0]][0]: [(vs[n][0], vs[n][2]) for n in ns] for _, ns in groups}
                parts.append((None, {**entry, "states": states, "_raw_states": raw}))
        elif len(vs) == 1:
            parts.append((shared[0], entry))
        else:
            for r, (own, ns) in zip(shared, groups, strict=True):
                text = runs[own]["text"] if own is not None else vs[ns[0]][2]
                parts.append((r, _piece(entry, [vs[n] for n in ns], text)))

    out: list[dict] = []
    done: set[int] = set()
    for r, entry in parts:
        if r is None:
            out.append(entry)
        elif r not in done:
            done.add(r)
            members = sorted((e for k, e in parts if k == r), key=lambda e: float(e["start"]))
            merged = {**entry, "start": runs[r]["start"], "end": runs[r]["end"], "source_text": runs[r]["text"]}
            merged.pop("states", None)
            merged["frames"] = [f for m in members for f in m.get("frames") or []]
            merged["slices"] = [
                {"start": a, "end": b, "boxes": rows} for m in members for a, b, _, rows in box_slices(m)
            ]
            merged["provenance"] = [p for m in members for p in m.get("provenance") or []]
            out.append(merged)
    return out


def _visible_entry(e: dict, lang: str, min_sec: float, clip_sec: float) -> dict:
    """An entry to translate with what `burned.live` needs; kept (blurred only) when none of it is to be translated."""
    if e["action"] == "translate":
        e["readable_states"] = sorted(readable_starts(e, lang))
        e["min_sec"], e["clip_end"] = min_sec, clip_sec
        if not any(live(e)):
            e.update(action="keep", reason="unpaired_too_short", text=None)
    return e


def _print_entries(base: list[dict], print_lang: str) -> list[dict]:
    """The entries of a clip whose print replaces the speech, with their source languages: what the OCR states, else
    the print language for subtitles and what a title's own words say for titles."""
    explicit = row_langs(base)
    entries = group_captions(base)
    for e in entries:
        ids = [r.get("id") for r in e.get("rows") or []] or [e.get("id")]
        stated = next((explicit[i] for i in ids if i in explicit), None)
        if e["kind"] == "subtitle":
            e["source_lang"] = stated or print_lang
        elif e["kind"] == "title":
            e["source_lang"] = stated or profile_of(str(e["source_text"]))
        e["print_mode"] = True
    return entries


def _run_print(
    job_dir: Path,
    lang: str,
    cfg: Config | None,
    chat: Chat | None,
    translator: Translator | None,
    style: str,
    position: str,
    t0: float,
    transcript: dict,
    clip_sec: float,
    ocr: dict,
    decision: dict,
    translation_thinking: bool,
) -> dict:
    """The print is in another language than the speech (lss.subs.print_language): each printed caption is translated
    where and when it is shown. Nothing of the speech is restored, translated or drawn; `cues` stays empty, which
    script and render take as final."""
    rules = rules_for(lang)
    min_sec = cfg.translate.unpaired_min_sec if cfg else UNPAIRED_MIN_SEC
    base = plan(ocr, "", None)
    for n, e in enumerate(base):
        if e.get("id") is None:
            e["id"] = f"x{n}"
    entries = _reconcile_unclaimed(_print_entries(base, decision["lang"]), {}, lang)
    print_runs = print_run_plan(entries, {}, min_sec, clip_sec, lang)
    burned = [_visible_entry(dict(e), lang, min_sec, clip_sec) for e in entries]

    read_units = overlay_units(burned)
    translate_sec, backend = 0.0, "none"
    if read_units:
        situation = job_situation(job_dir)
        translator = translator or make_translator(
            cfg,
            lang,
            chat=chat,
            topic=situation.title,
            situation=situation,
            translation_thinking=translation_thinking,
            trace_callback=translation_trace(job_dir, translation_thinking),
        )
        if isinstance(translator, LocalLlmTranslator):
            translator.feedback = qa_note(job_dir, "subs")
        t1 = time.monotonic()
        _, got = translate_lines(translator, [], read_units, lang, rules)
        translate_sec = time.monotonic() - t1
        backend = translator.name
        burned = translated(burned, got, lang)
    record = {**Restored({}, "none", print_runs=print_runs).record(), "print_decision": decision}
    ass = _ass(job_dir, lang, on_screen(burned, lang, clip_sec), clip_sec, style, position, burned)
    result = {
        "lang": lang,
        "source_lang": transcript.get("language"),
        "cues": [],
        "burned_in": burned,
        "matched_blocks": [],
        "placements": [],
        "restore": record,
        "print_decision": decision,
        "backend": backend,
        "checked": getattr(translator, "checked", []) if read_units else [],
        "localized": True,
        "style": style,
        "position": position,
        "timings": {
            "restore_sec": 0.0,
            "translate_sec": round(translate_sec, 3),
            "total_sec": round(time.monotonic() - t0, 3),
        },
    }
    _write_restored(job_dir / "subs", record, [], ass, result)
    return result


def _ass(
    job_dir: Path,
    lang: str,
    shown: list[dict],
    clip_sec: float,
    style: str,
    position: str,
    burned: list[dict],
    records: list[dict] | None = None,
) -> str:
    layout = Layout()
    scene = read_json(job_dir / "scene" / "scene.json")
    try:
        look = job_edit(job_dir).subtitles
    except ValueError as e:
        raise SubsError(f"unusable class of the job: {e}") from e
    return build_ass(
        shown,
        lang,
        clip_sec,
        style=style,
        position=position,
        layout=layout,
        zones=[*zones(burned, scene, layout), *placed_zones(records or [], layout)],
        look=look,
    )


def _write_restored(out: Path, record: dict, cues: list[dict], ass: str, result: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "restore.json", json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    write_atomic(out / "subs.srt", to_srt(cues))
    write_atomic(out / "subs.ass", ass)
    write_atomic(out / "cues.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")


def _ja_parts(text: str) -> list[str]:
    """Japanese display parts, retaining the punctuation which ends each part."""
    return [p.strip() for p in re.findall(r"[^、。]*[、。]|[^、。]+$", text) if p.strip()]


def _ja_groups(parts: list[str], cuts: list[float], minimum: float) -> list[tuple[int, int]]:
    """Group short punctuation parts forward, folding a short tail backward."""
    if len(parts) == 3 and cuts[3] - cuts[2] < minimum:
        return [(0, 3)]
    groups = [(i, i + 1) for i in range(len(parts))]
    changed = True
    while changed and len(groups) > 1:
        changed = False
        for i, (first, last) in enumerate(groups[:-1]):
            if cuts[last] - cuts[first] < minimum:
                groups[i : i + 2] = [(first, groups[i + 1][1])]
                changed = True
                break
        if changed:
            continue
        first, last = groups[-1]
        if cuts[last] - cuts[first] < minimum:
            prev_first, _ = groups[-2]
            groups[-2:] = [(prev_first, last)]
            changed = True
    return groups


def _expand_ja(pieces, rows, assigned, texts, target):
    """Allocate each translated Japanese answer over its source piece clock."""
    if not pieces:
        return pieces, rows, assigned, texts
    out, out_rows, out_claims, out_texts = [], {}, {}, {}
    for p in pieces:
        answer = texts.get(p.id, "")
        parts = _ja_parts(answer) if target == "ja" else []
        if len(parts) <= 1:
            ident = len(out)
            q = Sentence(ident, p.start, p.end, p.text, p.lang, p.voice, p.words, p.parent, 0, p.word_span, p.estimated)
            out.append(q)
            out_rows[ident] = rows[p.id]
            out_claims[ident] = assigned.get(p.id, [])
            out_texts[ident] = answer
            continue
        # Separators stay in the displayed text, but do not make one phrase
        # receive extra source time merely because it ends in punctuation.
        weights = [len(x.rstrip("、。")) for x in parts]
        total = sum(weights)
        cuts = [p.start]
        acc = 0
        for weight in weights[:-1]:
            acc += weight
            cuts.append(p.start + (p.end - p.start) * acc / total)
        cuts.append(p.end)
        minimum = min(p.end - p.start, 1.0)
        groups = _ja_groups(parts, cuts, minimum)
        base = len(out)
        for ordinal, (first, last) in enumerate(groups):
            a, b = cuts[first], cuts[last]
            ident = len(out)
            q = Sentence(
                ident,
                a,
                b,
                p.text,
                p.lang,
                p.voice,
                [w for w in p.words if min(w["end"], b) > max(w["start"], a)],
                p.parent,
                ordinal,
                p.word_span,
                p.estimated,
            )
            out.append(q)
            out_rows[ident] = rows[p.id]
            out_texts[ident] = "".join(parts[first:last])
            out_claims[ident] = [c for c in assigned.get(p.id, []) if min(c.end, b) > max(c.start, a)]
        # A printed block may straddle a proportional Japanese boundary. Keep
        # it claimed by the nearest part rather than dropping it at the strict
        # overlap check above.
        linked = {id(c) for group in out_claims.values() if group for c in group}
        for claim in assigned.get(p.id, []):
            if id(claim) in linked:
                continue
            target_id = min(
                (q for q in out[base:] if q.parent == p.parent),
                key=lambda q: max(q.start - claim.end, claim.start - q.end, 0.0),
            ).id
            out_claims[target_id].append(claim)
    return out, out_rows, out_claims, out_texts


def read_json(path: Path, *, required: bool = False) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if required:
            raise SubsError(f"missing input: {path.parent.name}/{path.name}") from None
        return None
    except (OSError, ValueError) as e:
        raise SubsError(f"unreadable {path.parent.name}/{path.name}: {e}") from e
    if not isinstance(data, dict):
        raise SubsError(f"{path.parent.name}/{path.name} is not a JSON object")
    return data


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def translation_trace(job_dir: Path, thinking: bool):
    """Return a local-only callback for model responses; absent reasoning stays explicitly unavailable."""
    path = job_dir / "subs" / "translation-trace.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    def record(result) -> None:
        row = {
            "phase": "translation",
            "mode": "thinking" if thinking else "standard",
            "model": getattr(result, "model", None),
            "request_id": getattr(result, "trace_id", None),  # digest of messages (speaker tags) + thinking mode
            "usage": getattr(result, "usage", {}) or {},
            "finish_reason": getattr(result, "finish_reason", None),
            "content": getattr(result, "content", ""),
            "reasoning": getattr(result, "reasoning", None),
            "reasoning_status": "returned" if getattr(result, "reasoning", None) else "unavailable",
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return record


def clip_range(job_dir: Path, transcript: dict) -> tuple[float, float]:
    """Source-time range of the clip: the chosen highlight, or everything when there is no highlight stage output."""
    segments = (read_json(job_dir / "highlight" / "segments.json") or {}).get("segments") or []
    if segments:
        return float(segments[0]["start"]), float(segments[0]["end"])
    ends = [c["end"] for c in transcript.get("cues") or transcript.get("segments") or []]
    return 0.0, float(transcript.get("duration_sec") or max(ends, default=0.0))


def job_situation(job_dir: Path) -> Situation:
    """What the translation needs to know about the video (issue #50): the scene stage's brief and frames, the title
    and the most liked comments. Without scene/scene.json (the scene stage failed) only the post."""
    from lss.brain.job import top_comments  # the brain package loads the LLM stages: only when needed

    meta = read_json(job_dir / "src" / "meta.json") or {}
    comments = [c["text"] for c in top_comments(job_dir, limit=5)]
    return situation_from(read_json(job_dir / "scene" / "scene.json"), meta, comments)


def make_translator(
    cfg: Config | None,
    target: str,
    *,
    chat: Chat | None,
    topic: str | None,
    situation: Situation | None = None,
    translation_thinking: bool = False,
    trace_callback=None,
) -> Translator:
    settings = cfg.translate if cfg else None
    if settings and settings.backend == "deepl":
        return DeeplTranslator(os.environ.get("DEEPL_API_KEY", ""))
    if chat is None:
        found = env_chat()
        if found is None:
            raise TranslateError("no text LLM: pass `chat` or set LSS_LLM_TEXT_URL")
        chat = found[0]
    glossary = load_glossary(settings.glossary_file if settings else None, target)
    return LocalLlmTranslator(
        chat, glossary, topic, situation, translation_thinking=translation_thinking, trace_callback=trace_callback
    )


def translate_lines(
    translator: Translator, speech: list[Unit], on_screen: list[Unit], lang: str, rules: LineRules
) -> tuple[list[str], list[str]]:
    """(speech, text in the picture) translated in one call, in clip-time order, so each line is localized with its
    neighbours whichever kind they are. The one place the subs stage translates: the localized path of issue #50
    (LocalLlmTranslator with the situation, or DeepL when configured)."""
    lines = sorted([*((u, 0, i) for i, u in enumerate(speech)), *((u, 1, i) for i, u in enumerate(on_screen))],
                   key=lambda x: (x[0].start, x[1]))  # fmt: skip
    if not lines:
        return [], []
    done = translator.translate([u for u, _, _ in lines], lang, rules)
    out: tuple[list[str], list[str]] = ([""] * len(speech), [""] * len(on_screen))
    for (_, kind, i), text in zip(lines, done, strict=True):
        out[kind][i] = text
    return out


def matched_cues(burned: list[dict] | None, rules: LineRules, clip_sec: float) -> list[dict]:
    """The cues of the speech that sits on its printed subtitle (`placements`): the translated, completed message cut by
    the line rules and timed inside the moment the subtitle is there. Each cue names its placement."""
    out = []
    for p in placements(burned):
        unit = Unit(p["start"], p["end"], p["source_text"], None, voice=p.get("voice"))
        for c in build_cues([unit], [p["text"]], rules, clip_sec):
            out.append({**c, "source_text": p["source_text"], "placement": p["id"]})
    return out


def run_subs(
    job_dir: str | Path,
    lang: str,
    *,
    cfg: Config | None = None,
    chat: Chat | None = None,
    translator: Translator | None = None,
    style: str = "standard",
    position: str = "auto",
    translation_thinking: bool = False,
) -> dict:
    """Write <job>/subs/ and return the content of cues.json.

    `chat` is a text-LLM call with the signature of `lss.slots.manager.Lease.chat`; without it `LSS_LLM_TEXT_URL` is
    used. The LLM is only contacted when something has to be translated: speech, or overlay text in the picture
    (ocr/ocr.json) that the viewer of `lang` cannot read, shown as a caption while it is on screen. subs.ass uses
    scene/scene.json when it already exists; render places the subtitles again with the final scene.
    """
    t0 = time.monotonic()
    job_dir = Path(job_dir)
    rules = rules_for(lang)
    transcript = read_json(job_dir / "asr" / "transcript.json", required=True)
    start, end = clip_range(job_dir, transcript)
    ocr = read_json(job_dir / "ocr" / "ocr.json")
    if ocr is not None:
        return _run_restored(
            job_dir,
            lang,
            cfg,
            chat,
            translator,
            style,
            position,
            t0,
            transcript,
            (start, end),
            ocr,
            translation_thinking,
        )
    # Sentence-based ASR is still eligible for the speech-only restoration
    # pass when OCR is absent.  Legacy cue-only transcripts retain the old
    # translation path and therefore do not synthesize a restore artifact.
    if transcript.get("sentences") and not transcript.get("speechless"):
        return _run_restored(
            job_dir,
            lang,
            cfg,
            chat,
            translator,
            style,
            position,
            t0,
            transcript,
            (start, end),
            {"blocks": []},
            translation_thinking,
        )
    units = units_in_clip(transcript, start, end)
    burned = None
    if ocr is not None:
        # The rows of one caption become one text; a printed subtitle that says what the speech says is completed with
        # the words it left out and becomes one speech message (the words it consumes leave the units).
        burned = group_captions(plan(ocr, lang, transcript.get("language")))
        burned, units = attach_speech(match_speech(burned, units), units)
    foreign = [i for i, u in enumerate(units) if u.lang != lang]
    to_translate = [e for e in burned or [] if e["action"] == "translate"]
    texts, backend = [u.text for u in units], "none"
    translate_sec = 0.0
    read_units = overlay_units(burned or [])
    # Speech already in the target language needs no translation: the completed text is used as it is.
    asked = [k for k, u in enumerate(read_units) if not (u.kind == "matched_speech" and u.lang == lang)]
    if foreign or asked:
        situation = job_situation(job_dir)
        translator = translator or make_translator(
            cfg,
            lang,
            chat=chat,
            topic=situation.title,
            situation=situation,
            translation_thinking=translation_thinking,
            trace_callback=translation_trace(job_dir, translation_thinking),
        )
        if isinstance(translator, LocalLlmTranslator):
            translator.feedback = qa_note(job_dir, "subs")
        t1 = time.monotonic()
        said, got = translate_lines(
            translator, [units[i] for i in foreign], [read_units[k] for k in asked], lang, rules
        )
        for i, text in zip(foreign, said, strict=True):
            texts[i] = text
        read = [u.text for u in read_units]
        for k, text in zip(asked, got, strict=True):
            read[k] = text
        translate_sec = time.monotonic() - t1
        backend = translator.name
    else:
        read = [u.text for u in read_units]
    if to_translate:
        burned = translated(burned or [], read, lang)
    cues = build_cues(units, texts, rules, end - start)
    cues = sorted([*cues, *matched_cues(burned, rules, end - start)], key=lambda c: c["start"])
    layout = Layout()
    scene = read_json(job_dir / "scene" / "scene.json")
    try:
        look = job_edit(job_dir).subtitles
    except ValueError as e:
        raise SubsError(f"unusable class of the job: {e}") from e
    shown = sorted([*cues, *on_screen(burned, lang, end - start)], key=lambda c: c["start"])
    ass = build_ass(
        shown,
        lang,
        end - start,
        style=style,
        position=position,
        layout=layout,
        zones=zones(burned, scene, layout),
        look=look,
    )
    result = {
        "lang": lang,
        "source_lang": transcript.get("language"),
        "cues": cues,
        "burned_in": burned,  # overlay text in the picture (ocr stage); None: no ocr.json
        "matched_blocks": speech_matches(burned),
        "placements": placements(burned),  # subtitles completed with the speech: where they are, what they say
        "backend": backend,
        # The localization check (lss.subs.translate): what it changed, so a reader can see literal translations go.
        "checked": getattr(translator, "checked", []) if foreign or asked else [],
        # True: `text` is the shared localization with the situation; the script reuses it for the dialogue as it is.
        "localized": isinstance(translator, LocalLlmTranslator) if foreign else True,
        "style": style,
        "position": position,
        "timings": {"translate_sec": round(translate_sec, 3), "total_sec": round(time.monotonic() - t0, 3)},
    }
    out = job_dir / "subs"
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "subs.srt", to_srt(cues))
    write_atomic(out / "subs.ass", ass)
    write_atomic(out / "cues.json", json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    return result


def placed_cues(p: Placed, text: str, source: str, rules: LineRules) -> list[dict]:
    """The cues of one placed sentence: its translation cut by the line rules, the pieces sharing the chosen window by
    length. The window is locked: no neighbour borrows from it and nothing is stretched (rule a-c, docs/restore.md)."""
    return [
        {
            "start": round(p.start, 3),
            "end": round(p.end, 3),
            "text": text,
            "source_text": source,
            "placement": p.id,
            "locked": True,
        }
        | ({"voice": p.sentence.voice} if p.sentence.voice else {})
    ]


def placed_zones(records: list[dict], layout: Layout, pad: float = 0.03) -> list[tuple]:
    """Where our translations of the speech are, for the other texts to keep clear of (commentary moves away, owner
    decision 8)."""
    return [
        (r["start"], r["end"], (layout.y(max(0.0, box[1] - pad)), layout.y(min(1.0, box[3] + pad))))
        for r in records
        for _, _, box, _ in r["boxes"]
    ]


def placement_records(placed: list[Placed], rows, texts: dict[int, str], beside_of) -> list[dict]:
    out = []
    for p in placed:
        if p.anchor is None:
            continue
        s, row = p.sentence, rows[p.sentence.id]
        lo = min((c.start for c in p.claims), default=p.start)
        hi = max((c.end for c in p.claims), default=p.end)
        out.append(
            {
                "id": p.id,
                "kind": "matched_speech",
                "sentence_id": s.id,
                "parent_id": s.parent if s.parent is not None else s.id,
                "piece_ordinal": s.ordinal,
                "word_span": list(s.word_span) if s.word_span is not None else None,
                "estimated_timing": s.estimated,
                "case14": any(c.case14 for c in p.claims),
                "case": p.case,
                "line": p.members[0] if p.members else p.id,
                "members": p.members,
                "groups": [list(k) for k in p.groups],
                "voice": s.voice,
                "voice_interval": [round(s.start, 3), round(s.end, 3)],
                "source_interval": [round(lo, 3), round(hi, 3)],
                "start": round(p.start, 3),
                "end": round(p.end, 3),
                "anchor_uv": [round(p.anchor[0], 6), round(p.anchor[1], 6)],
                "anchor_source": p.anchor_source,
                "shifted": p.shifted,  # an estimate; the render measures the real one
                "donors": p.donors,
                "heard": row.heard,
                "printed": " / ".join(c.text for c in p.claims if not c.weak),
                "source_text": row.text,
                "fixes": row.fixes,
                "added": [],
                "ignored": [],
                "text": texts[s.id],
                "boxes": [[a, b, box, rows_] for a, b, box, rows_ in p.boxes],
                "beside": [list(x) for x in beside_of(p.start, p.end)],
                "stats": p.stats,
            }
        )
    return out


def _cap_ja_source_windows(placed: list[Placed]) -> None:
    """Keep Japanese pieces on their allocated source clock.

    The general placement rules may extend a window for readability or until
    its printed caption disappears.  Japanese punctuation parts are already
    allocated source pieces, so that extension would change their timing.
    """
    for p in placed:
        p.end = max(p.start, min(p.end, p.sentence.end))
        p.boxes = [
            [max(start, p.start), min(end, p.end), box, rows_]
            for start, end, box, rows_ in p.boxes
            if max(start, p.start) < min(end, p.end)
        ]


def _run_restored(
    job_dir: Path,
    lang: str,
    cfg: Config | None,
    chat: Chat | None,
    translator: Translator | None,
    style: str,
    position: str,
    t0: float,
    transcript: dict,
    clip: tuple[float, float],
    ocr: dict,
    translation_thinking: bool = False,
) -> dict:
    """The subs stage for a job with OCR (docs/restore.md): the spoken sentences are restored once (the speech says the
    words, the printed subtitle fixes misheard ones), each is translated once and placed by rules a-d; printed text
    with no sentence is translated only if it is shown longer than `translate.unpaired_min_sec`."""
    start, end = clip
    rules = rules_for(lang)
    out = job_dir / "subs"
    min_sec = cfg.translate.unpaired_min_sec if cfg else UNPAIRED_MIN_SEC
    sents = sentences_in_clip(transcript, start, end)
    if decision := decide(transcript, sents, ocr, end - start):
        return _run_print(
            job_dir,
            lang,
            cfg,
            chat,
            translator,
            style,
            position,
            t0,
            transcript,
            end - start,
            ocr,
            decision,
            translation_thinking,
        )
    base = plan(ocr, "", transcript.get("language"))
    for n, e in enumerate(base):
        if e.get("id") is None:  # lines are told apart by id all the way to the render
            e["id"] = f"x{n}"
    entries = group_captions(base)
    views = views_of(entries)
    claims = pair(sents, views)
    entries = _reconcile_unclaimed(entries, claims, lang)
    print_runs = print_run_plan(entries, claims, min_sec, end - start, lang)

    use_chat = chat
    if use_chat is None:
        found = env_chat()
        use_chat = found[0] if found else None
    try:
        cached = read_json(out / "restore.json")
    except SubsError:
        cached = None
    claimed_sents = [s for s in sents if claims.get(s.id)]
    unclaimed_sents = [s for s in sents if not claims.get(s.id)]
    if not transcript.get("sentences"):  # cue-only transcript: the cue text stays, no speech pass
        restored = restore(sents, claims, use_chat, clip=(start, end), cached=cached)
    elif claimed_sents and unclaimed_sents:
        digest = mixed_digest(sents, claims, (start, end), use_chat)
        restored = restored_from_record(cached, sents, digest, claims, use_chat)
        if restored is None:
            # The paired pass keeps every sentence as context; only the claimed ones take its rows.
            paired = restore(sents, claims, use_chat, clip=(start, end))
            paired = replace(paired, rows={s.id: paired.rows[s.id] for s in claimed_sents})
            speech = speech_restore(unclaimed_sents, use_chat, clip=(start, end))
            restored = merge_restored((paired, speech), sents, digest)
    elif claimed_sents:
        restored = restore(sents, claims, use_chat, clip=(start, end), cached=cached)
    else:
        restored = speech_restore(sents, use_chat, clip=(start, end), cached=cached)
    restored.print_runs = print_runs
    pieces, prows, piece_claims = cut_all(sents, restored.rows, claims)
    claimed = {c.view.key for cl in claims.values() for c in cl}
    whole = {s.id: restored.rows[s.id].text for s in sents}
    placed = place_sentences(
        pieces, piece_claims, prows, end - start, cfg.translate.speech_default_y if cfg else DEFAULT_SPEECH_Y
    )
    # The placement engine keeps a bottom preference as an anchor tuple even
    # for an unclaimed sentence.  It is not a printed anchor: preserve that
    # distinction for same-language cues and placement records.
    for placed_piece in placed:
        if not placed_piece.claims:
            placed_piece.anchor = None

    burned = []
    for e in entries:
        e = dict(e)
        owned = [round(a, 3) for a, _, _, _ in versions(e) if (e.get("id"), round(a, 3)) in claimed]
        if owned:
            e["claimed_states"] = owned
        if owned and len(owned) == len(versions(e)):
            e.update(action="keep", reason="speech", text=None)
        else:
            _visible_entry(e, lang, min_sec, end - start)
        burned.append(e)

    texts: dict[int, str] = {}
    ask = []
    for p in placed:
        row = prows[p.sentence.id]
        if p.sentence.lang == lang:  # already in the output language: blur only, nothing is drawn (owner decision 12)
            # An unpaired sentence has no printed subtitle to carry it, so a
            # valid same-language cue still belongs in the normal output.
            if not (ocr.get("blocks") or []) and p.anchor is None:
                texts[p.sentence.id] = row.text
            continue
        else:
            kind = "matched_speech" if p.case in ("a", "b") else "speech"
            context = whole.get(p.sentence.parent) if p.sentence.parent is not None else whole.get(p.sentence.id)
            ask.append(
                (p, Unit(p.start, p.end, row.text, p.sentence.lang, voice=p.sentence.voice, kind=kind, context=context))
            )
    read_units = overlay_units(burned)
    translate_sec, backend = 0.0, "none"
    if ask or read_units:
        situation = job_situation(job_dir)
        translator = translator or make_translator(
            cfg,
            lang,
            chat=chat,
            topic=situation.title,
            situation=situation,
            translation_thinking=translation_thinking,
            trace_callback=translation_trace(job_dir, translation_thinking),
        )
        if isinstance(translator, LocalLlmTranslator):
            translator.feedback = qa_note(job_dir, "subs")
        t1 = time.monotonic()
        said, got = translate_lines(translator, [u for _, u in ask], read_units, lang, rules)
        for (p, _), text in zip(ask, said, strict=True):
            texts[p.sentence.id] = text
        translate_sec = time.monotonic() - t1
        backend = translator.name
        if any(e["action"] == "translate" for e in burned):
            burned = translated(burned, got, lang)
    # Translation punctuation is a display boundary, not a source timing boundary.
    if lang == "ja" and texts:
        pieces, prows, piece_claims, texts = _expand_ja(pieces, prows, piece_claims, texts, lang)
        placed = place_sentences(
            pieces, piece_claims, prows, end - start, cfg.translate.speech_default_y if cfg else DEFAULT_SPEECH_Y
        )
    if lang == "ja":
        _cap_ja_source_windows(placed)
    clip_sec = end - start
    placed = [p for p in placed if p.sentence.id in texts]  # speech in the output language is not drawn
    mark_shifted(placed, texts)
    cues: list[dict] = []
    for p in placed:
        row = prows[p.sentence.id]
        if p.anchor is None:  # no printed text anywhere to borrow a place from: the bottom, at the voice time
            unit = Unit(p.start, p.end, row.text, p.sentence.lang, voice=p.sentence.voice)
            made = build_cues([unit], [texts[p.sentence.id]], rules, clip_sec)
            cues += made
            for cue in made:
                cue["end"] = min(cue["end"], p.end)
        else:
            cues += placed_cues(p, texts[p.sentence.id], row.text, rules)
    cues.sort(key=lambda c: c["start"])
    visible = [e for e in burned if e.get("reason") not in ("speech", "unpaired_too_short")]
    records = placement_records(placed, prows, texts, lambda a, b: _beside(visible, set(), a, b))
    shown = sorted([*cues, *on_screen(burned, lang, clip_sec)], key=lambda c: c["start"])
    ass = _ass(job_dir, lang, shown, clip_sec, style, position, burned, records)
    result = {
        "lang": lang,
        "source_lang": transcript.get("language"),
        "cues": cues,
        "burned_in": burned,
        "matched_blocks": speech_matches(burned),
        "placements": records,
        "restore": restored.record(),
        "backend": backend,
        "checked": getattr(translator, "checked", []) if ask or read_units else [],
        "localized": isinstance(translator, LocalLlmTranslator) if ask else True,
        "style": style,
        "position": position,
        "timings": {
            "restore_sec": round(restored.seconds, 3),
            "translate_sec": round(translate_sec, 3),
            "total_sec": round(time.monotonic() - t0, 3),
        },
    }
    _write_restored(out, restored.record(), cues, ass, result)
    return result


def make_subs(job_dir: str | Path, slots, *, lang: str, cfg: Config | None = None, **options) -> dict:
    """`run_subs` with a `lss.slots.manager.SlotManager`. The text model is only loaded when needed."""

    def chat(messages: list[dict], **kwargs):
        return slots.acquire("text_llm").chat(messages, **kwargs)

    return run_subs(job_dir, lang, cfg=cfg, chat=chat, **options)
