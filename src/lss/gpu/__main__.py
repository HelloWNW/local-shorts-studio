"""`python -m lss.gpu run ...`: the `lss gpu` commands alone, standard library only (for a GPU host)."""

from __future__ import annotations

import argparse
import sys

from lss.gpu.cli import add_parser


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lss")
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["gpu", *(sys.argv[1:] if argv is None else argv)])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
