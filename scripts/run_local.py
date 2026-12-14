#!/usr/bin/env python3
"""Single-node entrypoint for the supplementary EvoMAPF LC-MAPF pipeline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys

from run_local_core import (
    ReleaseError,
    command_check,
    command_resume,
    command_start,
    dirty_boundary_reasons,
    process_alive,
    read_state,
)


def command_status(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    state = read_state(run_dir)
    print(json.dumps(state, indent=2, sort_keys=True))
    pids = state.get("pids", {})
    if isinstance(pids, dict) and pids:
        print("\nProcess status:")
        for name, pid in sorted(pids.items()):
            print(f"  {name}: pid={pid} alive={process_alive(int(pid))}")
    reasons = dirty_boundary_reasons(run_dir)
    if reasons:
        print("\nIncomplete boundary:")
        for reason in reasons:
            print(f"  - {reason}")
    return 0


def command_stop(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir).expanduser().resolve()
    state = read_state(run_dir)
    pid = state.get("supervisor_pid")
    if not process_alive(pid):
        raise ReleaseError("No live supervisor is recorded for this run")
    os.kill(int(pid), signal.SIGTERM)
    print(f"Requested graceful stop from supervisor pid {pid}")
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser("check", help="validate dependencies and configuration")
    check.add_argument("--config", default="configs/paper.yaml")
    check.add_argument("--skip-api-check", action="store_true")
    check.add_argument("--skip-gpu-check", action="store_true")
    check.add_argument("--skip-data-check", action="store_true")
    check.set_defaults(function=command_check)
    start = subparsers.add_parser("start", help="create and run a new experiment")
    start.add_argument("--config", default="configs/paper.yaml")
    start.set_defaults(function=command_start)
    for name, function in (("resume", command_resume), ("status", command_status), ("stop", command_stop)):
        child = subparsers.add_parser(name)
        child.add_argument("--run-dir", required=True)
        child.set_defaults(function=function)
    return root


def main() -> int:
    args = parser().parse_args()
    try:
        return int(args.function(args))
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
