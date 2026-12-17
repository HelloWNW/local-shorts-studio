#!/usr/bin/env python3
"""Replay the restore + placement of the subs stage on saved samples and write the tables for review.

For each sample folder `<root>/<n>/` (ocr.json, and a transcript.json or `<speakers>/<n>-*.transcript.json`; none = no
speech) the real `lss.subs.stage.run_subs` runs in a scratch job with a stand-in translator (a marker around the
source text, no translation) and the real text model for the restore step when LSS_LLM_TEXT_URL (and
LSS_STRATA_API_KEY) are set. Writes `<root>/<n>/restore-table.md` and `<root>/restored-sentences.md`.

    LSS_LLM_TEXT_URL=http://127.0.0.1:18080 python3 bench/restore/replay.py --root test_data/blur-check
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from lss.config import Config  # noqa: F401  (settings come from the defaults)
from lss.subs.restore import real_changes
from lss.subs.stage import run_subs
from lss.subs.translate import env_chat

DEFAULT = ["03", "06", "15", "19", "21", "tw"]


class Marker:
    """Stands in for the translator: the restored sentence in brackets, so the tables show what would be translated."""

    name = "marker"

    def translate(self, units, target, rules):
        return [f"«{u.text}»" for u in units]


def transcript_of(root: Path, speakers: Path | None, n: str, duration: float) -> dict:
    own = root / n / "transcript.json"
    if own.exists():
        return json.loads(own.read_text())
    found = sorted(speakers.glob(f"{n}-*.transcript.json")) if speakers else []
    if found:
        return json.loads(found[0].read_text())
    return {"language": None, "speechless": True, "cues": [], "duration_sec": duration}


def run_sample(root: Path, speakers: Path | None, n: str, lang: str, chat) -> tuple[dict, dict]:
    ocr = json.loads((root / n / "ocr.json").read_text())
    job = Path(tempfile.mkdtemp(prefix=f"restore-{n}-"))
    try:
        (job / "asr").mkdir()
        (job / "ocr").mkdir()
        (job / "ocr" / "ocr.json").write_text(json.dumps(ocr))
        t = transcript_of(root, speakers, n, float(ocr.get("duration_sec") or 0))
        (job / "asr" / "transcript.json").write_text(json.dumps(t))
        res = run_subs(job, lang, translator=Marker(), chat=chat)
        return res, ocr
    finally:
        shutil.rmtree(job, ignore_errors=True)


def cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def table(rows: list[list[str]], head: list[str]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def sample_report(n: str, res: dict, ocr: dict, lang: str) -> tuple[str, str]:
    lines = {b["id"]: b for b in ocr.get("blocks") or []}
    rest = {r["id"]: r for r in res["restore"]["rows"]}
    count: dict[int, int] = {}
    rows = []
    for p in res["placements"]:
        parent = p["parent_id"]
        r = rest[parent]
        k = count[parent] = count.get(parent, 0) + 1
        printed = "; ".join(f"{i}: {lines[i]['text']}" for i in p["members"] if i in lines) or "–"
        rows.append([
            f"{parent}.{k}", p["voice"] or "–", f"{p['voice_interval'][0]:.3f}–{p['voice_interval'][1]:.3f}",
            p["heard"], printed, p["source_text"], f"{p['start']:.3f}–{p['end']:.3f}",
            f"({p['anchor_uv'][0]:.4f}, {p['anchor_uv'][1]:.4f})", p["case"],
        ])  # fmt: skip
    head = [
        "#.piece",
        "voice",
        "voice time",
        "heard",
        "OCR lines",
        "restored piece",
        "translation time",
        "anchor (u, v)",
        "rule",
    ]
    d_rows, ignored = [], []
    for e in res["burned_in"]:
        if e.get("reason") in ("speech", "group_tail", "part_of_other"):
            continue
        ids = [r.get("id") for r in e.get("rows") or []] or [e.get("id")]
        shown = e["end"] - e["start"]
        what = (
            "translated (> 3 s)" if e["action"] == "translate" or e.get("reason") == "no_usable_translation"
            else "blur only (≤ 3 s)" if e.get("reason") == "unpaired_too_short"
            else f"kept ({e.get('reason') or 'readable'})"
        )  # fmt: skip
        cx, cy = (e["box"][0] + e["box"][2]) / 2, (e["box"][1] + e["box"][3]) / 2
        d_rows.append([
            ",".join(map(str, ids)), e["kind"], e["source_text"], f"{e['start']:.3f}–{e['end']:.3f}", f"{shown:.3f}",
            f"({cx:.4f}, {cy:.4f})", what, "d",
        ])  # fmt: skip
        ignored.append((e["kind"], e["source_text"], e["start"], e["end"], what))
    out = [f"# {n}: spoken sentences and printed text (target {lang})", ""]
    out += [f"Restore: {res['restore']['status']}, {res['restore']['attempts']} model call(s), "
            f"{res['restore']['seconds']} s. Warnings: {'; '.join(res['restore']['warnings']) or 'none'}.", ""]  # fmt: skip
    out += ["## Spoken sentences", ""]
    out += table(rows, head) if rows else ["No spoken sentence."]
    out += ["", "## Printed text with no sentence (rule d)", ""]
    out += (
        table(d_rows, ["lines", "kind", "text", "time", "shown s", "anchor (u, v)", "result", "rule"])
        if d_rows
        else ["None."]
    )
    out += [""]
    short = [f"## {n}", ""]
    parents = sorted({p["parent_id"] for p in res["placements"]} | set(rest))
    pieces_of = {k: [p for p in res["placements"] if p["parent_id"] == k] for k in parents}
    short += table(
        [[str(k), rest[k]["voice"] if "voice" in rest[k] else "–", rest[k]["heard"], rest[k]["text"],
          "; ".join(f"{f['asr'] or '∅'} → {f['ocr'] or '∅'} ({f['winner']})" for f in real_changes(rest[k]["fixes"])) or "–",
          " | ".join(f"{p['start']:.2f}–{p['end']:.2f} {p['source_text']}" for p in pieces_of[k]) or "–"]
         for k in parents],
        ["#", "voice", "heard (speech)", "restored", "what changed", "display pieces (time, text)"],
    ) if rest else ["No spoken sentence."]  # fmt: skip
    short += ["", "Ignored as non-speech (printed text with no sentence):", ""]
    short += [f"- {k} {a:.2f}–{b:.2f} s: `{t}` ({w})" for k, t, a, b, w in ignored] or ["- none"]
    short += [""]
    return "\n".join(out), "\n".join(short)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, type=Path, help="folder with one sub-folder per sample")
    ap.add_argument(
        "--speakers", type=Path, help="folder with <n>-*.transcript.json for samples without transcript.json"
    )
    ap.add_argument("--samples", nargs="*", default=DEFAULT)
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--tries", type=int, default=3, help="runs per sample while the restore did not fully succeed")
    ap.add_argument("--summary", default="restored-sentences.md")
    a = ap.parse_args()
    found = env_chat()
    chat = found[0] if found else None
    if chat is None:
        print("LSS_LLM_TEXT_URL is not set: the heard text is used (no restoration)")
    summary = ["# Restored sentences", "", "Speech sentence → restored sentence (speech wins; print fixes misheard words, "
               "fills what the speech missed).", ""]  # fmt: skip
    for n in a.samples:
        for _ in range(a.tries):  # the text slot sometimes returns a cut-off answer: ask the whole sample again
            res, ocr = run_sample(a.root, a.speakers, n, a.lang, chat)
            if res["restore"]["status"] in ("ok", "none", "cached") or chat is None:
                break
        full, short = sample_report(n, res, ocr, a.lang)
        (a.root / n / "restore-table.md").write_text(full)
        summary.append(short)
        print(n, res["restore"]["status"], len(res["placements"]), "sentences")
    (a.root / a.summary).write_text("\n".join(summary))


if __name__ == "__main__":
    main()
