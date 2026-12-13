"""`lss highlight | scene | script <job_dir>`: run one LLM stage on a job folder."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from lss.brain.lang import LANGUAGES
from lss.brain.llm import BrainError, open_slots
from lss.config import load_config
from lss.slots.compose import default_host_url

EX_TEMPFAIL = 75


def _run(args: argparse.Namespace) -> int:
    from lss.brain import HighlightRequest, describe_scene, select_highlight, write_script

    try:
        path = Path(args.config or "config.yaml")
        cfg = load_config(path) if args.config or path.exists() else None
        slots = open_slots(cfg, default_url=default_host_url, timeout=args.timeout, load_timeout=args.timeout)
        job = Path(args.job_dir)
        if not job.is_dir():
            raise ValueError(f"not a job folder: {job}")
        if args.command == "highlight":
            request = HighlightRequest(args.mode, args.clip_count, args.min_sec, args.max_sec, args.focus, args.lang)
    except (OSError, yaml.YAMLError, ValidationError, ValueError) as e:
        print(f"lss {args.command}: {e}", file=sys.stderr)
        return 2
    try:
        if args.command == "highlight":
            r, out = select_highlight(job, slots, request), "highlight/segments.json"
            for s in r["segments"]:
                print(f"{r['mode']}  {s['start']:g}-{s['end']:g} s  score {s['score']:g}  {s['title']}")
        elif args.command == "scene":
            r, out = describe_scene(job, slots), "scene/scene.json"
            b = r["burned_in_text"]
            print(r["action"])
            print(f"burned-in text: {b['region'] + ': ' + b['text'] if b['present'] else 'none'}")
        else:
            r = write_script(job, slots, args.lang, settings=cfg.narration if cfg else None)
            out = "narration/script.json"
            print(" / ".join(r["hook_title"]) + f"  (voice-over: {r['voiceover']})")
            for x in r["lines"]:
                print(f"  {x['start']:5.1f}-{x['end']:5.1f}  {x['kind']:8}  {x['text']}")
    except BrainError as e:
        print(f"lss {args.command}: {e}", file=sys.stderr)
        return EX_TEMPFAIL if e.retryable else 1
    for w in r.get("warnings", []):
        print(f"warning: {w}", file=sys.stderr)
    print(f"wrote {job / out} in {r['timings']['total_sec']:.1f} s")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    langs = sorted(LANGUAGES)
    h = sub.add_parser("highlight", help="choose the clip from a job's transcript (LLM)")
    h.add_argument("--mode", choices=["auto", "highlight", "whole"], default="auto")
    h.add_argument("--clip-count", type=int, default=1)
    h.add_argument("--min-sec", type=float, default=20.0)
    h.add_argument("--max-sec", type=float, default=60.0)
    h.add_argument("--focus", default="", help="what to look for, e.g. 'the punchline'")
    h.add_argument("--lang", choices=langs, default="en", help="language of the title and hook")
    s = sub.add_parser("scene", help="describe a job's clip from a few frames (vision model)")
    n = sub.add_parser("script", help="write a job's commentary script (LLM)")
    n.add_argument("--lang", choices=langs, required=True)
    for p in (h, s, n):
        p.add_argument("job_dir")
        p.add_argument("--config", help="config.yaml (default: ./config.yaml if present)")
        p.add_argument("--timeout", type=float, default=900.0, help="seconds for a model load or request")
        p.set_defaults(func=_run)
