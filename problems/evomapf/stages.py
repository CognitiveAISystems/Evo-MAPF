"""
Pipeline stages for LC-MAPF map-evolution validation.

Stages are *the* operations that can fail independently and should be wrapped
with consistent logging, signals, retries, and remote waiting.

General utilities live in `utils.py`.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any, Dict, List

import numpy as np

try:
    from .problem_utils import (  # type: ignore
        aggregate_benchmark_results,
        aggregate_results_from_json,
        count_connected_regions,
        generate_maps,
        get_logger,
        log_stage,
        lacam_failed_dir,
        remote_wait,
        results_dir,
        retry_subprocess,
        validate_map_format,
        with_stage_signals,
    )
except ImportError:
    from problem_utils import (  # type: ignore
        aggregate_benchmark_results,
        aggregate_results_from_json,
        count_connected_regions,
        generate_maps,
        get_logger,
        log_stage,
        lacam_failed_dir,
        remote_wait,
        results_dir,
        retry_subprocess,
        validate_map_format,
        with_stage_signals,
    )

try:
    from .runtime_config import load_runtime_config  # type: ignore
except ImportError:
    from runtime_config import load_runtime_config  # type: ignore


@log_stage("map_format_and_solvability")
@with_stage_signals("MAP_FORMAT_AND_SOLVABILITY", write_error=False)
def validate_map_format_and_solvability(
    code_id: str,
    root_path: Path,
    map_configs: List[Dict[str, Any]],
    stage_timeout: int | None = None,
) -> float:
    import time

    start_time = time.time()
    raw_maps = generate_maps(code_id, root_path, map_configs=map_configs)

    logger = get_logger(code_id, root_path)
    valid_maps: List[str] = []
    for m in raw_maps:
        if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
            raise TimeoutError(f"map_format_and_solvability timed out after {stage_timeout} seconds")
        ok, msg = validate_map_format(m)
        if not ok:
            logger.warning("Invalid map discarded: %s", msg)
            continue
        valid_maps.append(m)

    if not valid_maps:
        return 0.0

    region_metrics = []
    for m in valid_maps:
        if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
            raise TimeoutError(f"map_format_and_solvability timed out after {stage_timeout} seconds")
        region_metrics.append(count_connected_regions(m))
    return float(np.mean([s["connectivity_score"] for s in region_metrics])) if region_metrics else 0.0


@log_stage("lacam_validate")
@with_stage_signals("LACAM_VALIDATE", write_error=True)
@retry_subprocess()
def validate_with_lacam(
    code_id: str,
    root_path: Path,
    size_start: int,
    size_end: int,
    size_step: int,
    num_map_seeds: int,
    num_scenario_seeds: int,
    subprocess_timeout: int | None = None,
) -> Dict[str, float]:
    runtime_config = load_runtime_config()
    command = [
        "uv",
        "run",
        "evaluate_custom_maps_lacam.py",
        "--code_id",
        code_id,
        "--source_dir",
        str(results_dir(root_path)),
        "--eval_root",
        str(results_dir(root_path) / code_id / "validate_results"),
        "--prefix",
        "lacam",
        "--num_process",
        str(runtime_config.lacam_workers),
        "--size_start",
        str(size_start),
        "--size_end",
        str(size_end),
        "--size_step",
        str(size_step),
        "--num_map_seeds",
        str(num_map_seeds),
        "--num_scenario_seeds",
        str(num_scenario_seeds),
    ]

    subprocess.run(command, cwd=root_path / "LC-MAPF", check=True, timeout=subprocess_timeout,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    results_path = results_dir(root_path) / code_id / "validate_results" / "lacam" / "LaCAM.json"
    return aggregate_results_from_json(results_path, success_query="CSR > 0")


@log_stage("lc_mapf_validate")
@remote_wait("LC_MAPF_VALIDATE", default_wait_step=20, default_timeout=1200)
def validate_with_lc_mapf(
    code_id: str,
    root_path: Path,
    wait_step: int = 20, # acquired by remote_wait decorator
    timeout: int = 1200, # acquired by remote_wait decorator
) -> Dict[str, float]:
    results_path = results_dir(root_path) / code_id / "validate_results" / "lc_mapf" / "LC-MAPF.json"
    return aggregate_results_from_json(results_path, success_query=None)


@log_stage("gt_data_generator")
@with_stage_signals("GT_DATA", write_error=True)
@retry_subprocess()
def run_gt_data_generator(
    code_id: str,
    root_path: Path,
    subprocess_timeout: int | None = None,
) -> bool:
    runtime_config = load_runtime_config()
    gt_data_dir = results_dir(root_path) / code_id / "gt_data_mapf" / "custom_map"
    effective_workers = min(runtime_config.gt_workers, runtime_config.gt_total_files)
    command_gt_data = [
        "uv",
        "run",
        "dataset/gt_data_generator.py",
        "--instance_type",
        "custom",
        "--data_per_file",
        str(runtime_config.gt_data_per_file),
        "--total_files",
        str(runtime_config.gt_total_files),
        "--num_agents",
        str(runtime_config.gt_num_agents),
        "--path",
        str(results_dir(root_path) / code_id / "gt_data_mapf"),
        "--workers",
        str(effective_workers),
        "--code_id",
        code_id,
        "--source_dir",
        str(results_dir(root_path)),
        "--max_retry",
        str(runtime_config.gt_max_retry),
        "--verbose",
        "default",
        "--save_failed",
        "--failed_folder",
        str(lacam_failed_dir(root_path) / code_id),
    ]
    subprocess.run(command_gt_data, cwd=root_path / "LC-MAPF", check=True, timeout=subprocess_timeout,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not any(gt_data_dir.glob("*.arrow")):
        raise RuntimeError(
            f"GT data generator produced no .arrow files in {gt_data_dir}; "
            f"gt_total_files={runtime_config.gt_total_files}, "
            f"gt_workers={runtime_config.gt_workers}, effective_workers={effective_workers}"
        )
    return True


@log_stage("dataset_generator")
@with_stage_signals("DATASET", write_error=True)
@retry_subprocess()
def run_dataset_generator(
    code_id: str,
    root_path: Path,
    subprocess_timeout: int | None = None,
) -> bool:
    runtime_config = load_runtime_config()
    gt_data_dir = results_dir(root_path) / code_id / "gt_data_mapf" / "custom_map"
    dataset_dir = results_dir(root_path) / code_id / "dataset"
    gt_files = sorted(gt_data_dir.glob("*.arrow"))
    if not gt_files:
        raise FileNotFoundError(f"No GT data .arrow files found in {gt_data_dir}")
    effective_workers = min(runtime_config.dataset_workers, len(gt_files))
    command_dataset = [
        "uv",
        "run",
        "dataset/dataset_generator.py",
        "--log_path",
        str(gt_data_dir),
        "--dataset_path",
        str(dataset_dir),
        "--samples_per_file",
        str(runtime_config.dataset_samples_per_file),
        "--workers",
        str(effective_workers),
    ]
    subprocess.run(command_dataset, cwd=root_path / "LC-MAPF", check=True, timeout=subprocess_timeout,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not any(dataset_dir.glob("*.arrow")):
        raise RuntimeError(
            f"Dataset generator produced no .arrow files in {dataset_dir}; "
            f"gt_files={len(gt_files)}, dataset_workers={runtime_config.dataset_workers}, "
            f"effective_workers={effective_workers}"
        )
    return True


@log_stage("train_and_benchmark")
@remote_wait("TRAIN_AND_BENCHMARK", default_wait_step=600, default_timeout=86_400)
def train_and_benchmark_model(
    code_id: str,
    root_path: Path,
    wait_step: int = 600,
    timeout: int = 86_400,
) -> dict:
    runtime_config = load_runtime_config()
    return aggregate_benchmark_results(
        results_dir(root_path) / code_id / "eval_results",
        runtime_config.benchmark_folders,
    )


@log_stage("accumulate_best_dataset")
def accumulate_best_dataset(code_id: str, root_path: Path, stage_timeout: int | None = None) -> bool:
    """Copy arrow dataset files into results/best_dataset (no signals)."""
    import re
    import shutil
    import time

    logger = get_logger(code_id, root_path)
    start_time = time.time()

    src_dir = results_dir(root_path) / code_id / "dataset"
    dst_dir = results_dir(root_path) / "best_dataset"
    dst_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.exists():
        logger.info("No dataset dir to accumulate: %s", src_dir)
        return True

    logger.info("Accumulating dataset from %s to %s", src_dir, dst_dir)
    src_files = sorted(src_dir.glob("*.arrow"))
    if not src_files:
        logger.info("No .arrow files in %s", src_dir)
        return True

    logger.info("Found %d .arrow files in %s", len(src_files), src_dir)

    pattern = re.compile(r"^part_(\d+)_(\d+)\.arrow$")
    max_a = -1
    for f in dst_dir.glob("*.arrow"):
        if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
            raise TimeoutError(f"accumulate_best_dataset timed out after {stage_timeout} seconds")
        m = pattern.match(f.name)
        if m:
            max_a = max(max_a, int(m.group(1)))

    next_a = max_a + 1
    logger.info("Next first index (A): %s", next_a)

    for src_file in src_files:
        if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
            raise TimeoutError(f"accumulate_best_dataset timed out after {stage_timeout} seconds")
        m = pattern.match(src_file.name)
        if m:
            b = m.group(2)
            dst_name = f"part_{next_a}_{b}.arrow"
            next_a += 1
        else:
            dst_name = src_file.name

        dst_path = dst_dir / dst_name
        shutil.copy2(src_file, dst_path)
        logger.info("Accumulated dataset: %s -> %s", src_file.name, dst_name)

    logger.info("Accumulated %d files into %s", len(src_files), dst_dir)

    MAX_SAMPLES = 12_492_800
    try:
        import pyarrow as pa

        all_dst_files = []
        for f in dst_dir.glob("*.arrow"):
            if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
                raise TimeoutError(f"accumulate_best_dataset timed out after {stage_timeout} seconds")
            m = pattern.match(f.name)
            idx = int(m.group(1)) if m else -1
            all_dst_files.append((idx, f))

        all_dst_files.sort(key=lambda x: x[0])

        file_sizes = []
        total_samples = 0
        for _, f in all_dst_files:
            if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
                raise TimeoutError(f"accumulate_best_dataset timed out after {stage_timeout} seconds")
            try:
                with pa.memory_map(str(f)) as source:
                    table = pa.ipc.open_file(source).read_all()
                    rows = table.num_rows
                    file_sizes.append((f, rows))
                    total_samples += rows
            except Exception as e:
                logger.warning("Could not read mapping of %s: %s", f.name, e)

        while total_samples > MAX_SAMPLES and file_sizes:
            if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
                raise TimeoutError(f"accumulate_best_dataset timed out after {stage_timeout} seconds")
            oldest_file, rows = file_sizes.pop(0)
            if oldest_file.exists():
                logger.info(
                    "Cap exceeded (%s > %s). Removing %s (%s samples)",
                    f"{total_samples:,}",
                    f"{MAX_SAMPLES:,}",
                    oldest_file.name,
                    f"{rows:,}",
                )
                oldest_file.unlink()
                total_samples -= rows

    except ImportError:
        logger.warning("pyarrow not available to apply dataset size cap.")

    return True


@log_stage("accumulate_best_dataset_from_dir")
def accumulate_best_dataset_from_dir(
    code_id: str,
    root_path: Path,
    *,
    src_dir: Path,
    stage_timeout: int | None = None,
) -> bool:
    """Copy arrow dataset files from an explicit directory into results/best_dataset.

    Used for replaying best-side effects from cached seeds materialized under
    results_all/ (no results/<code_id> tree exists in that path).
    """
    import re
    import shutil
    import time

    logger = get_logger(code_id, root_path)
    start_time = time.time()

    dst_dir = results_dir(root_path) / "best_dataset"
    dst_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.exists():
        logger.info("No dataset dir to accumulate: %s", src_dir)
        return True

    logger.info("Accumulating dataset from %s to %s", src_dir, dst_dir)
    src_files = sorted(src_dir.glob("*.arrow"))
    if not src_files:
        logger.info("No .arrow files in %s", src_dir)
        return True

    logger.info("Found %d .arrow files in %s", len(src_files), src_dir)

    pattern = re.compile(r"^part_(\d+)_(\d+)\.arrow$")
    max_a = -1
    for f in dst_dir.glob("*.arrow"):
        if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
            raise TimeoutError(f"accumulate_best_dataset_from_dir timed out after {stage_timeout} seconds")
        m = pattern.match(f.name)
        if m:
            max_a = max(max_a, int(m.group(1)))

    next_a = max_a + 1
    logger.info("Next first index (A): %s", next_a)

    for src_file in src_files:
        if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
            raise TimeoutError(f"accumulate_best_dataset_from_dir timed out after {stage_timeout} seconds")
        m = pattern.match(src_file.name)
        if m:
            b = m.group(2)
            dst_name = f"part_{next_a}_{b}.arrow"
            next_a += 1
        else:
            dst_name = src_file.name

        dst_path = dst_dir / dst_name
        shutil.copy2(src_file, dst_path)
        logger.info("Accumulated dataset: %s -> %s", src_file.name, dst_name)

    logger.info("Accumulated %d files into %s", len(src_files), dst_dir)

    MAX_SAMPLES = 12_492_800
    try:
        import pyarrow as pa

        all_dst_files = []
        for f in dst_dir.glob("*.arrow"):
            if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
                raise TimeoutError(f"accumulate_best_dataset_from_dir timed out after {stage_timeout} seconds")
            m = pattern.match(f.name)
            idx = int(m.group(1)) if m else -1
            all_dst_files.append((idx, f))

        all_dst_files.sort(key=lambda x: x[0])

        file_sizes = []
        total_samples = 0
        for _, f in all_dst_files:
            if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
                raise TimeoutError(f"accumulate_best_dataset_from_dir timed out after {stage_timeout} seconds")
            try:
                with pa.memory_map(str(f)) as source:
                    table = pa.ipc.open_file(source).read_all()
                    rows = table.num_rows
                    file_sizes.append((f, rows))
                    total_samples += rows
            except Exception as e:
                logger.warning("Could not read mapping of %s: %s", f.name, e)

        while total_samples > MAX_SAMPLES and file_sizes:
            if stage_timeout is not None and (time.time() - start_time) > stage_timeout:
                raise TimeoutError(f"accumulate_best_dataset_from_dir timed out after {stage_timeout} seconds")
            oldest_file, rows = file_sizes.pop(0)
            if oldest_file.exists():
                logger.info(
                    "Cap exceeded (%s > %s). Removing %s (%s samples)",
                    f"{total_samples:,}",
                    f"{MAX_SAMPLES:,}",
                    oldest_file.name,
                    f"{rows:,}",
                )
                oldest_file.unlink()
                total_samples -= rows

    except ImportError:
        logger.warning("pyarrow not available to apply dataset size cap.")

    return True
