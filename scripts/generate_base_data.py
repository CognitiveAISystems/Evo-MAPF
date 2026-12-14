#!/usr/bin/env python3
"""Generate the three LC-MAPF replay corpora used by base_candidate training."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LC_MAPF = ROOT / "LC-MAPF"


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=LC_MAPF, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--families", nargs="+", choices=("mazes", "house", "random"), default=("mazes", "house", "random"))
    parser.add_argument("--data-per-file", type=int, default=1024)
    parser.add_argument("--total-files", type=int, default=512)
    parser.add_argument("--num-agents", type=int, default=32)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--samples-per-file", type=int, default=8192)
    parser.add_argument("--max-retry", type=int, default=5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    gt_root = output / "_ground_truth"
    if not (LC_MAPF / "lacam" / "liblacam.so").is_file():
        raise SystemExit("Build LaCAM3 first with: bash scripts/build_lacam.sh")

    for family in args.families:
        final_dir = output / family
        gt_dir = gt_root / family
        if final_dir.exists():
            if not args.force:
                raise SystemExit(f"Output already exists: {final_dir}; pass --force to replace it")
            shutil.rmtree(final_dir)
        if gt_dir.exists() and args.force:
            shutil.rmtree(gt_dir)
        gt_root.mkdir(parents=True, exist_ok=True)
        run([
            "uv", "run", "python", "dataset/gt_data_generator.py",
            "--instance_type", family,
            "--data_per_file", str(args.data_per_file),
            "--total_files", str(args.total_files),
            "--num_agents", str(args.num_agents),
            "--path", str(gt_root),
            "--workers", str(args.workers),
            "--max_retry", str(args.max_retry),
            "--verbose", "default",
        ])
        run([
            "uv", "run", "python", "dataset/dataset_generator.py",
            "--log_path", str(gt_dir),
            "--dataset_path", str(final_dir),
            "--samples_per_file", str(args.samples_per_file),
            "--workers", str(args.workers),
        ])
        print(f"Prepared {family}: {final_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
