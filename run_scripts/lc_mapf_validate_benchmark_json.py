"""Validate that an LC-MAPF benchmark JSON has finite aggregate SoC."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any


def _finite_soc_values(payload: Any) -> list[float]:
    if not isinstance(payload, list):
        raise ValueError("Expected benchmark JSON to contain a list of episode records")

    values: list[float] = []
    invalid_count = 0
    for record in payload:
        if not isinstance(record, dict):
            invalid_count += 1
            continue
        metrics = record.get("metrics")
        if not isinstance(metrics, dict):
            invalid_count += 1
            continue
        soc_raw = metrics.get("SoC")
        try:
            soc = float(soc_raw)
        except (TypeError, ValueError):
            invalid_count += 1
            continue
        if not math.isfinite(soc):
            invalid_count += 1
            continue
        values.append(soc)

    if not values:
        raise ValueError(
            f"No finite SoC values found in {len(payload)} episode records "
            f"({invalid_count} invalid or missing)"
        )
    return values


def validate_benchmark_json(path: Path) -> float:
    with path.open("r") as handle:
        payload = json.load(handle)
    values = _finite_soc_values(payload)
    return sum(values) / len(values)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate finite SoC in an LC-MAPF benchmark JSON")
    parser.add_argument("benchmark_json", type=Path, help="Path to LC-MAPF.json")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        mean_soc = validate_benchmark_json(args.benchmark_json)
    except Exception as exc:
        print(f"Invalid benchmark JSON {args.benchmark_json}: {exc}", file=sys.stderr)
        return 1

    print(f"Valid benchmark JSON with finite SoC: {args.benchmark_json} mean_soc={mean_soc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
