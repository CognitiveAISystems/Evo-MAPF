#!/usr/bin/env python3
"""Run LC-MAPF benchmark sweeps over saved checkpoints and select the best one."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any


METRIC_FIELDS = [
    "checkpoint_step",
    "checkpoint_path",
    "metrics_eval_root",
    "source",
    "avg_soc",
    "avg_isr",
    "avg_csr",
    "avg_a_collisions",
    "avg_o_collisions",
    "is_selected",
]
BEST_FIELDS = [
    "selected_checkpoint_step",
    "selected_checkpoint_path",
    "selected_eval_root",
    "official_eval_root",
    "metric",
    "mode",
    "best_avg_soc",
    "final_checkpoint_step",
    "final_avg_soc",
    "selected_minus_final_soc",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected boolean-like value, got {value!r}")


def checkpoint_step(path: Path) -> int:
    match = re.search(r"ckpt_(\d+)\.pt$", path.name)
    if not match:
        raise ValueError(f"Cannot parse checkpoint step from {path}")
    return int(match.group(1))


def metric_jsons_exist(eval_root: Path, folders: tuple[str, ...]) -> bool:
    return all((eval_root / folder / "LC-MAPF.json").exists() for folder in folders)


def cached_eval_status(eval_root: Path, folders: tuple[str, ...]) -> tuple[bool, str]:
    missing = [folder for folder in folders if not (eval_root / folder / "LC-MAPF.json").exists()]
    if missing:
        return False, "missing benchmark JSONs for folders: " + ",".join(missing)
    try:
        for folder in folders:
            folder_stats(eval_root, folder)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return False, str(exc)
    return True, "valid"


def read_checkpoint_rows(
    checkpoint_dir: Path,
    *,
    selection_root: Path,
    stride_steps: int,
    include_final: bool,
    benchmark_all: bool,
) -> list[dict[str, Any]]:
    checkpoints = sorted(checkpoint_dir.glob("ckpt_*.pt"), key=checkpoint_step)
    if not checkpoints:
        raise FileNotFoundError(f"No ckpt_*.pt files found in {checkpoint_dir}")

    final_step = checkpoint_step(checkpoints[-1])
    rows: list[dict[str, Any]] = []
    for index, ckpt in enumerate(checkpoints):
        step = checkpoint_step(ckpt)
        selected = benchmark_all or step % stride_steps == 0 or (include_final and step == final_step)
        if not selected:
            continue
        rows.append(
            {
                "checkpoint_index": index,
                "checkpoint_step": step,
                "checkpoint_path": ckpt,
                "eval_root": selection_root / "eval_results" / f"ckpt_{step}",
                "final_checkpoint_step": final_step,
            }
        )

    if not rows:
        raise RuntimeError(
            f"No checkpoints selected from {checkpoint_dir}; "
            f"stride_steps={stride_steps}, include_final={include_final}, benchmark_all={benchmark_all}"
        )
    return rows


def status_event(selection_root: Path, row: dict[str, Any] | None, status: str, **extra: Any) -> None:
    event: dict[str, Any] = {"time": now_iso(), "status": status}
    if row is not None:
        event.update(
            {
                "checkpoint_step": row["checkpoint_step"],
                "checkpoint_path": str(row["checkpoint_path"]),
            }
        )
    event.update(extra)
    selection_root.mkdir(parents=True, exist_ok=True)
    with (selection_root / "status.jsonl").open("a") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")


def finite_metric(metrics: dict[str, Any], name: str, data_path: Path) -> float:
    if name not in metrics:
        raise ValueError(f"Missing {name} metric in {data_path}")
    try:
        value = float(metrics[name])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name} metric in {data_path}: {metrics[name]!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {name} metric in {data_path}: {metrics[name]!r}")
    return value


def folder_stats(eval_root: Path, folder: str) -> dict[str, float | int]:
    data_path = eval_root / folder / "LC-MAPF.json"
    data = json.loads(data_path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"Expected benchmark JSON to contain a list of episode records: {data_path}")

    valid_metrics: list[dict[str, Any]] = []
    invalid_soc_count = 0
    for entry in data:
        if not isinstance(entry, dict) or not isinstance(entry.get("metrics"), dict):
            invalid_soc_count += 1
            continue
        metrics = entry["metrics"]
        try:
            finite_metric(metrics, "SoC", data_path)
        except ValueError:
            invalid_soc_count += 1
            continue
        valid_metrics.append(metrics)

    if not valid_metrics:
        raise ValueError(
            f"No finite SoC values found in {data_path} "
            f"({invalid_soc_count} invalid or missing of {len(data)} episode records)"
        )

    def metric_mean(name: str) -> float:
        values: list[float] = []
        for item in valid_metrics:
            try:
                values.append(finite_metric(item, name, data_path))
            except ValueError:
                continue
        if not values:
            return math.nan
        return mean(values)

    return {
        "count": len(valid_metrics),
        "invalid_soc_count": invalid_soc_count,
        "soc": metric_mean("SoC"),
        "isr": metric_mean("ISR"),
        "csr": metric_mean("CSR"),
        "a_collisions": metric_mean("a_collisions"),
        "o_collisions": metric_mean("o_collisions"),
    }


def make_metric_row(row: dict[str, Any], folders: tuple[str, ...], source: str) -> dict[str, Any]:
    folder_rows = {folder: folder_stats(row["eval_root"], folder) for folder in folders}
    return {
        "checkpoint_step": row["checkpoint_step"],
        "checkpoint_path": str(row["checkpoint_path"]),
        "metrics_eval_root": str(row["eval_root"]),
        "source": source,
        "avg_soc": mean(float(item["soc"]) for item in folder_rows.values()),
        "avg_isr": mean(float(item["isr"]) for item in folder_rows.values()),
        "avg_csr": mean(float(item["csr"]) for item in folder_rows.values()),
        "avg_a_collisions": mean(float(item["a_collisions"]) for item in folder_rows.values()),
        "avg_o_collisions": mean(float(item["o_collisions"]) for item in folder_rows.values()),
        "folders": folder_rows,
        "is_selected": False,
    }


def run_benchmark(
    row: dict[str, Any],
    *,
    project_root: Path,
    base_path: str,
    folders: tuple[str, ...],
    use_cs_pibt: str,
    devices: str,
    workers_per_device: int,
    timeout_seconds: int,
    selection_root: Path,
) -> None:
    eval_root = row["eval_root"]
    eval_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv",
        "run",
        "benchmark.py",
        f"--weights_path={row['checkpoint_path']}",
        f"--base_path={base_path}",
        f"--folders={','.join(folders)}",
        f"--use_cs_pibt={use_cs_pibt}",
        f"--eval_root={eval_root}",
        "--eval_name=",
        "--save_animations=False",
        f"--workers_per_device={workers_per_device}",
    ]
    normalized_devices = devices.strip()
    if normalized_devices and normalized_devices.lower() != "legacy":
        cmd.append(f"--devices={normalized_devices}")

    log_path = selection_root / "logs" / f"ckpt_{row['checkpoint_step']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    status_event(selection_root, row, "START", command=" ".join(cmd), log_path=str(log_path))
    start = time.time()
    with log_path.open("w") as log:
        log.write(f"[{now_iso()}] START ckpt_{row['checkpoint_step']}\n")
        log.write("COMMAND " + " ".join(cmd) + "\n")
        log.flush()
        try:
            proc = subprocess.run(
                cmd,
                cwd=project_root / "LC-MAPF",
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            duration = time.time() - start
            log.write(f"[{now_iso()}] TIMEOUT after {duration:.1f}s\n")
            status_event(selection_root, row, "TIMEOUT", duration_seconds=round(duration, 3), log_path=str(log_path))
            raise
    duration = time.time() - start
    if proc.returncode != 0:
        status_event(
            selection_root,
            row,
            "FAILED",
            exit_code=proc.returncode,
            duration_seconds=round(duration, 3),
            log_path=str(log_path),
        )
        raise RuntimeError(f"Benchmark failed for checkpoint {row['checkpoint_path']} with exit code {proc.returncode}")
    if not metric_jsons_exist(eval_root, folders):
        status_event(selection_root, row, "MISSING_OUTPUT", duration_seconds=round(duration, 3), log_path=str(log_path))
        raise RuntimeError(f"Benchmark did not produce all expected JSON outputs in {eval_root}")
    status_event(selection_root, row, "DONE", duration_seconds=round(duration, 3), log_path=str(log_path))


def write_manifest(selection_root: Path, rows: list[dict[str, Any]]) -> None:
    manifest_path = selection_root / "manifest.tsv"
    with manifest_path.open("w", newline="") as f:
        fieldnames = ["checkpoint_index", "checkpoint_step", "checkpoint_path", "eval_root", "final_checkpoint_step"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: str(row[key]) for key in fieldnames})


def write_metric_table(selection_root: Path, metrics: list[dict[str, Any]]) -> None:
    path = selection_root / "checkpoint_metrics.tsv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in metrics:
            writer.writerow(
                {
                    **row,
                    "avg_soc": f"{row['avg_soc']:.6f}",
                    "avg_isr": f"{row['avg_isr']:.6f}",
                    "avg_csr": f"{row['avg_csr']:.6f}",
                    "avg_a_collisions": f"{row['avg_a_collisions']:.6f}",
                    "avg_o_collisions": f"{row['avg_o_collisions']:.6f}",
                    "is_selected": "1" if row["is_selected"] else "0",
                }
            )


def run_relative_path(path: str, run_dir: Path) -> str:
    candidate = Path(path)
    try:
        return str(candidate.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return path


def write_best(selection_root: Path, best: dict[str, Any], final: dict[str, Any] | None, official_eval_root: Path, metric: str, mode: str) -> None:
    selected_minus_final = None
    if final is not None:
        selected_minus_final = float(best["avg_soc"]) - float(final["avg_soc"])
    run_dir = selection_root.parent
    selected_checkpoint_path = run_relative_path(best["checkpoint_path"], run_dir)
    payload = {
        "created_at": now_iso(),
        "selected_checkpoint_step": best["checkpoint_step"],
        "selected_checkpoint_path": selected_checkpoint_path,
        "selected_eval_root": best["metrics_eval_root"],
        "official_eval_root": str(official_eval_root),
        "metric": metric,
        "mode": mode,
        "best_avg_soc": best["avg_soc"],
        "final_checkpoint_step": final["checkpoint_step"] if final else None,
        "final_avg_soc": final["avg_soc"] if final else None,
        "selected_minus_final_soc": selected_minus_final,
        "folders": best["folders"],
    }
    (selection_root / "best_checkpoint.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with (selection_root / "best_checkpoint.tsv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerow(
            {
                "selected_checkpoint_step": best["checkpoint_step"],
                "selected_checkpoint_path": selected_checkpoint_path,
                "selected_eval_root": best["metrics_eval_root"],
                "official_eval_root": str(official_eval_root),
                "metric": metric,
                "mode": mode,
                "best_avg_soc": f"{best['avg_soc']:.6f}",
                "final_checkpoint_step": final["checkpoint_step"] if final else "",
                "final_avg_soc": f"{final['avg_soc']:.6f}" if final else "",
                "selected_minus_final_soc": f"{selected_minus_final:.6f}" if selected_minus_final is not None else "",
            }
        )


def copy_selected_eval(best: dict[str, Any], official_eval_root: Path) -> None:
    source = Path(best["metrics_eval_root"])
    if official_eval_root.exists():
        shutil.rmtree(official_eval_root)
    official_eval_root.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, official_eval_root)


def select_best(metrics: list[dict[str, Any]], metric: str, mode: str) -> dict[str, Any]:
    if metric != "avg_soc":
        raise ValueError(f"Unsupported selection metric: {metric}")
    reverse = mode == "max"
    return sorted(metrics, key=lambda item: float(item[metric]), reverse=reverse)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--official-eval-root", type=Path, required=True)
    parser.add_argument("--selection-root", type=Path, required=True)
    parser.add_argument("--base-path", required=True)
    parser.add_argument("--folders", required=True)
    parser.add_argument("--use-cs-pibt", required=True)
    parser.add_argument("--devices", default=os.environ.get("LC_MAPF_BENCHMARK_DEVICES", "auto"))
    parser.add_argument("--workers-per-device", type=int, default=1)
    parser.add_argument("--stride-steps", type=int, default=2000)
    parser.add_argument("--include-final", type=parse_bool, default=True)
    parser.add_argument("--benchmark-all", type=parse_bool, default=False)
    parser.add_argument("--metric", default="avg_soc", choices=["avg_soc"])
    parser.add_argument("--mode", default="min", choices=["min", "max"])
    parser.add_argument("--timeout-seconds", type=int, default=7200)
    args = parser.parse_args()

    if args.stride_steps <= 0:
        raise ValueError("--stride-steps must be positive")
    if args.workers_per_device <= 0:
        raise ValueError("--workers-per-device must be positive")
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be positive")

    folders = tuple(part.strip() for part in args.folders.split(",") if part.strip())
    if not folders:
        raise ValueError("--folders must contain at least one benchmark folder")

    args.selection_root.mkdir(parents=True, exist_ok=True)
    rows = read_checkpoint_rows(
        args.checkpoint_dir,
        selection_root=args.selection_root,
        stride_steps=args.stride_steps,
        include_final=args.include_final,
        benchmark_all=args.benchmark_all,
    )
    write_manifest(args.selection_root, rows)
    status_event(
        args.selection_root,
        None,
        "SELECTION_START",
        rows=len(rows),
        stride_steps=args.stride_steps,
        include_final=args.include_final,
        benchmark_all=args.benchmark_all,
        folders=folders,
    )

    metrics: list[dict[str, Any]] = []
    for row in rows:
        source = "existing"
        cache_valid, cache_reason = cached_eval_status(row["eval_root"], folders)
        if not cache_valid:
            if row["eval_root"].exists():
                status_event(
                    args.selection_root,
                    row,
                    "CACHE_INVALID",
                    reason=cache_reason,
                    eval_root=str(row["eval_root"]),
                )
                shutil.rmtree(row["eval_root"], ignore_errors=True)
            run_benchmark(
                row,
                project_root=args.project_root,
                base_path=args.base_path,
                folders=folders,
                use_cs_pibt=args.use_cs_pibt,
                devices=args.devices,
                workers_per_device=args.workers_per_device,
                timeout_seconds=args.timeout_seconds,
                selection_root=args.selection_root,
            )
            source = "benchmark"
        metrics.append(make_metric_row(row, folders, source))

    best = select_best(metrics, args.metric, args.mode)
    best["is_selected"] = True
    final = next((item for item in metrics if item["checkpoint_step"] == rows[-1]["final_checkpoint_step"]), None)
    write_metric_table(args.selection_root, metrics)
    copy_selected_eval(best, args.official_eval_root)
    write_best(args.selection_root, best, final, args.official_eval_root, args.metric, args.mode)
    status_event(
        args.selection_root,
        None,
        "SELECTION_DONE",
        selected_checkpoint_step=best["checkpoint_step"],
        selected_checkpoint_path=best["checkpoint_path"],
        official_eval_root=str(args.official_eval_root),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
