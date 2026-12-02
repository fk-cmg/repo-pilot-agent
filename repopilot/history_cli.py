"""Inspect persisted RepoPilot investigation runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .store import RunStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="repopilot-history")
    parser.add_argument("--db", default=".repopilot/runs.sqlite3")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List recent runs.")
    action.add_argument("--run", help="Print one full run as JSON.")
    parser.add_argument("--limit", type=int, default=20)
    return parser


def _configure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    _configure_console()
    args = build_parser().parse_args(argv)
    try:
        store = RunStore(Path(args.db))
        if args.list:
            runs = store.list_runs(args.limit)
            if not runs:
                print("No persisted runs.")
                return 0
            print(
                f"{'RUN ID':32}  {'STATUS':9}  {'TOOLS':5}  "
                f"{'MODEL':5}  {'RETRY':5}  {'TOKENS':7}  ISSUE"
            )
            for run in runs:
                print(
                    f"{run['run_id']:32}  {run['status']:9}  {run['tool_calls']:>5}  "
                    f"{run['model_requests']:>5}  {run['retries']:>5}  "
                    f"{run['total_tokens']:>7}  {run['issue']}"
                )
            return 0
        run = store.get_run(args.run)
        if run is None:
            print(f"Run not found: {args.run}", file=sys.stderr)
            return 1
        print(json.dumps(run, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
