"""Jobs for the monitor page, read from the job folders (`job.json`, `src/meta.json`). Read-only."""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from lss.orchestrator import store as st
from lss.orchestrator.runner import PLAN, STAGES
from lss.orchestrator.scheduler import NEEDS
from lss.qa.report import summary as qa_summary

JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ORDER = tuple(s for group in PLAN for s in group)
RECENT = 30  # finished jobs sent to the page
MAX_JSON = 1 << 20

HOSTS = (
    ("instagram.com", "instagram"),
    ("youtube.com", "youtube"),
    ("youtu.be", "youtube"),
    ("tiktok.com", "tiktok"),
    ("x.com", "x"),
    ("twitter.com", "x"),
)


def read_json(path: Path) -> dict:
    try:
        if path.stat().st_size > MAX_JSON:
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def source_from_url(url: str) -> dict:
    """What is known before the download: platform, host and the last part of the path. No query string."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        parts, host = None, ""
    platform = next((p for d, p in HOSTS if host == d or host.endswith(f".{d}")), "link")
    last = [p for p in (parts.path if parts else "").split("/") if p]
    if platform == "youtube" and parts and parts.path == "/watch":
        last = [q[2:] for q in parts.query.split("&") if q.startswith("v=")]
    ident = (last[-1] if last else "")[:64]
    return {"platform": platform, "host": host, "id": ident, "account": None, "upload_date": None}


def _source(job_dir: Path, url: str) -> dict:
    out = source_from_url(url)
    meta = read_json(job_dir / "src" / "meta.json")
    if meta:
        platform = str(meta.get("platform") or "")
        out["platform"] = "youtube" if platform.startswith("youtube") else platform or out["platform"]
        out["id"] = str(meta.get("id") or out["id"])[:64]
        out["account"] = str(meta["uploader"])[:80] if meta.get("uploader") else None
        out["upload_date"] = str(meta["upload_date"]) if meta.get("upload_date") else None
    return out


def _num(value) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _plan(request: dict) -> list[str]:
    off = () if (request.get("narration") or {}).get("scene_description", True) else ("scene", "locate")
    if not (request.get("captions") or {}).get("enabled", True):
        off = (*off, "ocr")
    return [s for s in ORDER if s not in off]


class Jobs:
    """Turns job folders into the `jobs` of GET api/state. Keeps the parsed files until they change."""

    def __init__(self, jobs_dir: str | Path, lanes: dict[str, str], *, recent: int = RECENT):
        self.dir, self.lanes, self.recent = Path(jobs_dir), lanes, recent
        self._files: dict[str, tuple[int, dict]] = {}
        self._seen: dict[tuple[str, str], float] = {}  # running stage -> when it was first seen as running

    def _load(self) -> list[dict]:
        rows, keep = [], {}
        try:
            entries = list(self.dir.iterdir())
        except OSError:
            entries = []
        for d in entries:
            if not JOB_ID.match(d.name):
                continue
            try:
                mtime = (d / "job.json").stat().st_mtime_ns
            except OSError:
                continue
            cached = self._files.get(d.name)
            row = cached[1] if cached and cached[0] == mtime else read_json(d / "job.json")
            if _num(row.get("created_at")) is None:
                continue
            keep[d.name] = (mtime, row)
            rows.append(row | {"job_id": d.name})
        self._files = keep
        return sorted(rows, key=lambda r: (r["created_at"], r["job_id"]))

    def typical(self, rows: list[dict]) -> dict[str, float]:
        """Seconds per stage, from the last finished jobs; a fixed guess until there are any."""
        seen: dict[str, list[float]] = {}
        for row in [r for r in rows if r.get("status") == st.SUCCEEDED][-10:]:
            for name, t in (row.get("timings") or {}).items():
                if not t.get("shared_from") and _num(t.get("seconds")) is not None:
                    seen.setdefault(name, []).append(t["seconds"])
        return {s: (sum(seen[s]) / len(seen[s]) if seen.get(s) else STAGES[s].typical) for s in ORDER}

    def snapshot(self, now: float) -> list[dict]:
        rows = self._load()
        typical = self.typical(rows)
        finished = [r for r in rows if r.get("status") in st.FINAL]
        shown = {r["job_id"] for r in finished[-self.recent :]} if self.recent else set()
        out = [
            self._job(number, row, typical, now)
            for number, row in enumerate(rows, 1)
            if row.get("status") not in st.FINAL or row["job_id"] in shown
        ]
        running = {(j["job_id"], s["name"]) for j in out for s in j["stages"] if s["state"] == "running"}
        self._seen = {k: v for k, v in self._seen.items() if k in running}
        return out

    def _job(self, number: int, row: dict, typical: dict[str, float], now: float) -> dict:
        job_id, status = row["job_id"], row.get("status") or st.QUEUED
        request = row.get("request") or {}
        stages = self._stages(row, request, typical)
        ui = {st.WAITING_GPU: "running", st.DEFERRED: "queued"}.get(status, status)
        remaining = 0.0
        for s in stages:
            if s["state"] in ("running", "waiting", "pending"):
                spent = now - s["start"] if s["start"] else 0
                remaining += max(typical[s["name"]] - spent, 1.0)
        error = row.get("error")
        failure = None
        if isinstance(error, dict) and status == st.FAILED:
            failure = {"stage": error.get("stage"), "message": str(error.get("message") or "")[:200]}
        return {
            "job_id": job_id,
            "number": number,
            "source": _source(self.dir / job_id, str(request.get("url") or "")),
            "thumb": None,  # filled in by the collector once there is a picture
            "target_lang": request.get("target_lang") or "",
            "status": ui,
            "note": str(row.get("message") or "")[:200] if status in (st.DEFERRED, st.OUT_OF_CLASS) else None,
            "created_at": row["created_at"],
            "finished_at": _num(row.get("finished_at")) if status in st.FINAL else None,
            "eta_sec": 0 if status in st.FINAL else round(remaining),
            "warnings": [str(w)[:200] for w in (row.get("warnings") or [])[:4]],
            "error": failure,
            "qa": qa_summary(self.dir / job_id),
            "stages": stages,
        }

    def _stages(self, row: dict, request: dict, typical: dict[str, float]) -> list[dict]:
        status = row.get("status")
        timings, live = row.get("timings") or {}, row.get("live") or {}
        done = set(row.get("done") or [])
        current = set(str(row.get("stage") or "").split("+")) - {""}
        failed = (row.get("error") or {}).get("stage") if status == st.FAILED else None
        plan = _plan(request)
        out, ends = [], {}
        for name in plan:
            t, at = timings.get(name) or {}, live.get(name) or {}
            needs = [n for n in NEEDS[name] if n in plan]
            queued = _num(t.get("queued_at")) or _num(at.get("queued_at"))
            if queued is None and all(n in done for n in needs):
                queued = max((ends[n] for n in needs if n in ends), default=row["created_at"])
            item = {
                "name": name,
                "lane": t.get("lane") or at.get("lane") or self.lanes.get(name, name),
                "model": t.get("model") or t.get("engine"),
                "state": "pending",
                "queued_at": None,
                "start": None,
                "end": None,
                "typical_sec": round(typical[name], 1),
            }
            if name in done:
                end = _num(t.get("end"))
                ends[name] = end or row["created_at"]
                item |= {"state": "done", "start": _num(t.get("start")), "end": end, "queued_at": queued}
                for key in ("wait_sec", "work_sec"):
                    if _num(t.get(key)) is not None:
                        item[key] = t[key]
                if t.get("shared_from"):
                    item["lane"] = "shared"
            elif name == failed:
                item |= {"state": "failed", "queued_at": queued}
            elif status in (st.CANCELLED, st.FAILED, st.OUT_OF_CLASS):
                pass
            elif _num(at.get("start")) is not None:
                item |= {"state": "running", "queued_at": queued, "start": at["start"]}
            elif status == st.RUNNING and name in current and "live" not in row:
                # an orchestrator that does not write `live`: it last wrote the job when the stage started
                first = self._seen.setdefault((row["job_id"], name), _num(row.get("updated_at")) or row["created_at"])
                item |= {"state": "running", "queued_at": queued, "start": max(first, queued or first)}
            elif status != st.QUEUED and queued is not None:
                item |= {"state": "waiting", "queued_at": queued}
            out.append(item)
        return out
