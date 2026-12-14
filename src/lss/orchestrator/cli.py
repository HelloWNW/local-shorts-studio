"""`lss run <url-or-job_dir>`: the whole pipeline in this process, with the same runner as the service."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import yaml
from pydantic import ValidationError

from lss.orchestrator import store as st
from lss.orchestrator.request import TARGET_LANGS, JobRequest
from lss.orchestrator.result import read_json
from lss.orchestrator.runner import STAGES, write_json
from lss.orchestrator.service import JOB_PATH, build, explain, one_job_at_a_time

EX_TEMPFAIL = 75


def register(sub) -> None:
    r = sub.add_parser("run", help="video URL (or a job folder with src/) -> out/final.mp4; needs the stage services")
    r.add_argument("source", help="video URL, or a job folder that already has src/video.*")
    r.add_argument("--lang", choices=TARGET_LANGS, default="ja", help="language of subtitles and narration")
    r.add_argument("--jobs-dir", help="jobs folder shared with the services (default: $LSS_JOBS_DIR or /data/jobs)")
    r.add_argument("--config", help="config.yaml (default: $LSS_CONFIG, then ./config.yaml if present)")
    r.add_argument("--mode", choices=("auto", "highlight", "whole"), default="auto")
    r.add_argument("--focus", help="hint for choosing the highlight, e.g. 'punchline'")
    r.add_argument("--class", dest="class_id", help="use this class instead of finding the one that fits")
    r.add_argument("--voiceover", choices=("auto", "none", "minimal", "full"), default="auto")
    r.add_argument("--from", dest="from_stage", choices=tuple(STAGES), help="job folder only: keep earlier stages")
    r.set_defaults(func=cmd_run)


def cmd_run(args: argparse.Namespace) -> int:
    import os

    is_url = args.source.startswith(("http://", "https://"))
    if is_url:
        job_id, url, done = uuid.uuid4().hex[:16], args.source, []
        jobs_dir = Path(args.jobs_dir or os.environ.get("LSS_JOBS_DIR") or "/data/jobs")
        if args.from_stage:
            print("lss run: --from needs a job folder, not a URL", file=sys.stderr)
            return 2
    else:
        job_dir = Path(args.source).resolve()
        if not any((job_dir / "src").glob("video.*")):
            print(f"lss run: no video in {job_dir}/src/", file=sys.stderr)
            return 2
        job_id, jobs_dir = job_dir.name, job_dir.parent
        if not JOB_PATH.match(f"/jobs/{job_id}"):
            print("lss run: the folder name must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}", file=sys.stderr)
            return 2
        meta = read_json(job_dir / "src" / "meta.json")
        url = meta.get("webpage_url") or meta.get("url")
        stages = list(STAGES)
        done = stages[: stages.index(args.from_stage)] if args.from_stage else ["fetch"]
    config = args.config or os.environ.get("LSS_CONFIG") or ("config.yaml" if Path("config.yaml").is_file() else None)
    try:
        req = JobRequest(
            url=url,
            mode=args.mode,
            focus=args.focus,
            target_lang=args.lang,
            class_id=args.class_id,
            narration={"voiceover": args.voiceover},
        )
        store, runner = build(jobs_dir, config)
    except ValidationError as e:
        print(f"lss run: {explain(e)}", file=sys.stderr)
        return 2
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(f"lss run: {e}", file=sys.stderr)
        return 2

    with one_job_at_a_time(jobs_dir):
        # We hold the lock, so a job still marked active was left behind by a killed run: replace it.
        old = store.get(job_id)
        if old and old["status"] in (st.QUEUED, *st.PARKED):
            print(f"lss run: job {job_id} is {old['status']} in the orchestrator's queue", file=sys.stderr)
            return 2
        if old:
            store.delete(job_id)
        job = store.create(job_id, req.model_dump(), status=st.RUNNING, done=done)
        print(f"job {job_id}: {jobs_dir / job_id}", file=sys.stderr)
        try:
            job = runner.run(job)
        except KeyboardInterrupt:
            # Keep the files: the folder may be the user's own bundle.
            store.update(job_id, status=st.CANCELLED, message="Interrupted", finished_at=store.clock())
            print("interrupted", file=sys.stderr)
            return 130
    if job["status"] == st.SUCCEEDED:
        timings = {k: v["seconds"] for k, v in job["timings"].items()}
        video = str(jobs_dir / job_id / "out" / "final.mp4")
        print(json.dumps({"job_id": job_id, "video": video, "timings": timings, "warnings": job["warnings"]}, indent=2,
                         ensure_ascii=False))  # fmt: skip
        return 0
    print(f"{job['status']}: {job['message']}", file=sys.stderr)
    if job["status"] == st.DEFERRED:
        # Nobody comes back to a CLI job, and the service must not pick it up by surprise.
        job = store.update(job_id, status=st.FAILED)
        write_json(jobs_dir / job_id / "job.json", job)
        return EX_TEMPFAIL
    return 1
