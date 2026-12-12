"""Reframe worker process: `python -m lss.reframe.worker <request.json> <result.json>`.

Started by the runner with CUDA_VISIBLE_DEVICES set to one GPU UUID (or empty for CPU). Exit 0 = done,
EXIT_INPUT = the request or file is wrong (do not try another device), 1 = this device failed.
"""

from __future__ import annotations

import json
import sys

from lss.reframe.engine import InputError, reframe

EXIT_INPUT = 3


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: python -m lss.reframe.worker <request.json> <result.json>", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as f:
        req = json.load(f)
    try:
        out = reframe(
            req["input"], req["output"], req["work_dir"], start=req["start"], end=req["end"], device=req["device"]
        )
    except InputError as e:
        print(e, file=sys.stderr)
        return EXIT_INPUT
    except Exception as e:  # one line for the runner's attempt log; the runner tries the next device
        print(f"{type(e).__name__}: {' '.join(str(e).split())}", file=sys.stderr)
        return 1
    with open(argv[1], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
