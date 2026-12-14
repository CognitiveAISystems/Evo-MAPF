"""
Utilities for LC-MAPF map-evolution orchestration.

This module contains reusable primitives (logging, decorators, signal waiting,
JSON aggregation, map validation helpers, and dataset accumulation).
"""

from __future__ import annotations

from datetime import datetime
import functools
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Tuple

import cloudpickle
import numpy as np
import pandas as pd
from pogema_toolbox.views.view_utils import eval_logs_to_pandas


def results_dir(root_path: Path) -> Path:
    path = os.environ.get("RESULTS_DIR") or os.environ.get("LC_MAPF_RESULTS_DIR")
    return Path(path).expanduser() if path else root_path / "results"


def results_all_dir(root_path: Path) -> Path:
    path = os.environ.get("LC_MAPF_RESULTS_ALL_DIR")
    return Path(path).expanduser() if path else root_path / "results_all"


def lacam_failed_dir(root_path: Path) -> Path:
    path = os.environ.get("LC_MAPF_LACAM_FAILED_DIR")
    return Path(path).expanduser() if path else root_path / "lacam_failed"


def get_logger(code_id: str, root_path: Path) -> logging.Logger:
    logger = logging.getLogger(code_id)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter(f"[%(asctime)s] [{code_id}] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    global_log_path = results_dir(root_path) / "evolution.log"
    global_handler = logging.FileHandler(global_log_path)
    global_handler.setFormatter(formatter)
    logger.addHandler(global_handler)

    local_log_path = results_dir(root_path) / code_id / "evolution.log"
    if local_log_path.parent.exists():
        local_handler = logging.FileHandler(local_log_path)
        local_handler.setFormatter(formatter)
        logger.addHandler(local_handler)

    return logger


def human_duration(seconds: int) -> str:
    """Return human-readable duration string like '1h 2m 3s'."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours}h {minutes}m {secs}s"


def _get_stage_logger(code_id: str, root_path: Path, stage: str) -> logging.Logger:
    """Return a logger with stage name included in the logger name."""
    logger_name = f"{code_id}.{stage}"
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    base_logger = get_logger(code_id, root_path)
    logger.setLevel(base_logger.level)
    logger.propagate = False

    for handler in base_logger.handlers:
        logger.addHandler(handler)

    return logger


def log_stage(stage_name: str):
    """Decorator to log start/end and duration of a stage."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(code_id: str, root_path: Path, *args, **kwargs):
            logger = _get_stage_logger(code_id, root_path, stage_name)
            start_time = time.time()
            logger.info("Stage '%s' started", stage_name)
            try:
                result = func(code_id, root_path, *args, **kwargs)
            except Exception:
                logger.exception("Stage '%s' failed", stage_name)
                raise
            duration = int(time.time() - start_time)
            logger.info("Stage '%s' completed. Duration: %s", stage_name, human_duration(duration))
            return result

        return wrapper

    return decorator


def with_stage_signals(signal_name: str, write_error: bool = True):
    """Decorator to manage START/END/ERROR signal files for a stage."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(code_id: str, root_path: Path, *args, **kwargs):
            signals_dir = results_dir(root_path) / code_id / "signals"
            signals_dir.mkdir(parents=True, exist_ok=True)

            start_path = signals_dir / f".{signal_name}_START"
            end_path = signals_dir / f".{signal_name}_END"
            error_path = signals_dir / f".{signal_name}_ERROR"

            with open(start_path, "w+") as f:
                f.write(datetime.now().isoformat() + "\n")

            start_time = time.time()
            try:
                result = func(code_id, root_path, *args, **kwargs)
            except Exception as exc:
                if write_error:
                    with open(error_path, "w+") as f:
                        f.write(datetime.now().isoformat() + "\n")
                        f.write(f"{exc}\n")
                raise

            duration = int(time.time() - start_time)
            with open(end_path, "w+") as f:
                f.write(datetime.now().isoformat() + "\n")
                f.write(f"Duration: {human_duration(duration)}\n")

            return result

        return wrapper

    return decorator


def retry_subprocess(max_retries: int = 3, sleep_seconds: int = 5):
    """Decorator to retry stages that raise subprocess.CalledProcessError."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(code_id: str, root_path: Path, *args, **kwargs):
            logger = get_logger(code_id, root_path)
            attempt = 0
            while True:
                try:
                    return func(code_id, root_path, *args, **kwargs)
                except subprocess.CalledProcessError as exc:
                    attempt += 1
                    if attempt > max_retries:
                        logger.exception("Subprocess stage '%s' failed after %d attempts", func.__name__, attempt)
                        raise
                    logger.warning(
                        "Subprocess stage '%s' failed (attempt %d/%d): %s. Retrying in %ds",
                        func.__name__,
                        attempt,
                        max_retries,
                        exc,
                        sleep_seconds,
                    )
                    time.sleep(sleep_seconds)

        return wrapper

    return decorator


def remote_wait(signal_name: str, default_wait_step: int, default_timeout: int):
    """Decorator to wait for a remote signal before executing the stage."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(
            code_id: str,
            root_path: Path,
            *args,
            wait_step: int | None = None,
            timeout: int | None = None,
            **kwargs,
        ):
            ws = wait_step if wait_step is not None else default_wait_step
            to = timeout if timeout is not None else default_timeout
            wait_for_signal(root_path, code_id, signal_name, wait_step=ws, timeout=to)
            return func(code_id, root_path, *args, **kwargs)

        return wrapper

    return decorator


def aggregate_results_from_json(json_path: Path, success_query: str | None = None) -> dict:
    current_try = 0
    max_tries = 3
    while current_try < max_tries:
        try:
            with open(json_path, "r") as f:
                results = json.load(f)
            break
        except (json.JSONDecodeError, TypeError, IOError):
            current_try += 1
            time.sleep(5)
    if current_try == max_tries:
        raise ValueError(f"Failed to load results from {json_path} after {max_tries} tries")

    df = eval_logs_to_pandas(results)

    for col in ["CSR", "ISR", "SoC"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "CSR" not in df.columns or "ISR" not in df.columns or "SoC" not in df.columns:
        raise ValueError("Expected columns 'CSR', 'ISR', 'SoC' not found in DataFrame.")

    csr_mean_all = float(df["CSR"].mean()) if len(df) else 0.0
    df_success = df.query(success_query) if success_query else df

    if len(df_success):
        isr_mean_success = float(df_success["ISR"].mean())
        soc_mean_success = float(df_success["SoC"].mean())
    else:
        isr_mean_success = None
        soc_mean_success = None

    return {
        "CSR": csr_mean_all,
        "ISR": isr_mean_success,
        "SoC": soc_mean_success,
        "num_episodes_total": int(len(df)),
        "num_episodes_success": int(len(df_success)),
    }


def benchmark_result_key(folder: str) -> str:
    if folder == "04-movingai":
        return "movingai"
    if folder == "07-warehouse":
        return "warehouse"
    return folder


def aggregate_benchmark_results(
    base_dir: Path,
    benchmark_folders: Tuple[str, ...],
) -> Dict[str, Dict[str, float]]:
    return {
        benchmark_result_key(folder): aggregate_results_from_json(
            base_dir / folder / "LC-MAPF.json",
            success_query=None,
        )
        for folder in benchmark_folders
    }


def benchmark_soc_values(
    results: Dict[str, Dict[str, float]],
    *,
    context: str = "benchmark results",
) -> Dict[str, float]:
    """Return finite SoC values, requiring every benchmark entry to be valid."""
    if not results:
        raise ValueError(f"No valid benchmark SoC values found in {context}")

    values: Dict[str, float] = {}
    for benchmark_name, entry in results.items():
        if "SoC" not in entry or entry["SoC"] is None:
            raise ValueError(f"No valid benchmark SoC for {benchmark_name} in {context}: missing SoC")
        soc = float(entry["SoC"])
        if not math.isfinite(soc):
            raise ValueError(f"No valid benchmark SoC for {benchmark_name} in {context}: non-finite {entry['SoC']!r}")
        values[benchmark_name] = soc

    return values


def mean_benchmark_soc(results: Dict[str, Dict[str, float]]) -> float:
    valid_values = benchmark_soc_values(results)
    return sum(valid_values.values()) / len(valid_values)


def _read_signal_error(error_file: Path, max_chars: int = 2000) -> str:
    """Return a bounded error-flag snippet for logs and exceptions."""
    try:
        content = error_file.read_text(errors="replace").strip()
    except OSError as exc:
        return f"<failed to read error flag: {exc}>"
    if len(content) > max_chars:
        return content[:max_chars] + "..."
    return content


def wait_for_signal(
    root_path: Path,
    code_id: str,
    signal_name: str,
    wait_step: int = 20,
    timeout: int = 1200,
) -> bool:
    """Write a signal request and wait until corresponding _END file appears."""
    logger = get_logger(code_id, root_path)
    signals_dir = results_dir(root_path) / code_id / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)

    request_file = signals_dir / f".{signal_name}"
    if not request_file.exists():
        with open(request_file, "w+") as f:
            f.write(datetime.now().isoformat() + "\n")

    logger.info("Waiting for signal '%s' (wait_step=%ds, timeout=%ds)", signal_name, wait_step, timeout)

    wait_time = 0
    start_time = time.time()
    end_file = signals_dir / f".{signal_name}_END"
    error_file = signals_dir / f".{signal_name}_ERROR"

    while not end_file.exists():
        if error_file.exists():
            error_details = _read_signal_error(error_file)
            message = (
                f"Signal '{signal_name}' failed for code_id='{code_id}'. "
                f"Error flag: {error_file}. Details: {error_details}"
            )
            logger.error(message)
            raise RuntimeError(message)

        if wait_time >= timeout:
            with open(error_file, "w+") as f:
                f.write(datetime.now().isoformat() + "\n")
                f.write(f"{signal_name} timed out after {timeout} seconds\n")
            logger.error("Signal '%s' timed out after %ds", signal_name, timeout)
            raise TimeoutError(f"{signal_name} timed out after {timeout} seconds")

        time.sleep(wait_step)
        wait_time += wait_step

    duration = int(time.time() - start_time)
    logger.info("Signal '%s' completed. Duration: %s", signal_name, human_duration(duration))
    return True


def generate_maps(code_id: str, root_path: Path, map_configs: List[Dict[str, Any]]) -> List[str]:
    """Generate maps using the generator saved at results/<code_id>/custom_map.pickle."""
    with open(results_dir(root_path) / code_id / "custom_map.pickle", "rb") as file:
        generator = cloudpickle.load(file)

    maps: List[str] = []
    for config in map_configs:
        try:
            m = generator(config["seed"], width=config["width"], height=config["height"])
            maps.append(m)
        except Exception as exc:
            get_logger(code_id, root_path).warning("Generator failed for config %s: %s", config, exc)
            maps.append("")
    return maps


def validate_map_format(map_string: str) -> Tuple[bool, str]:
    """Validate POGEMA map format (rectangular grid of '.' and '#')."""
    if not map_string or not map_string.strip():
        return False, "Map string is empty"

    lines = map_string.strip().split("\n")
    if not lines:
        return False, "Map has no rows"

    row_lengths = [len(line) for line in lines]
    if len(set(row_lengths)) > 1:
        return False, f"Map rows have inconsistent lengths: {row_lengths}"

    valid_chars = {".", "#"}
    for i, line in enumerate(lines):
        for j, char in enumerate(line):
            if char not in valid_chars:
                return False, f"Invalid character '{char}' at row {i}, col {j}"

    height, width = len(lines), len(lines[0])
    if height < 5 or width < 5:
        return False, f"Map too small: {height}x{width} (minimum 5x5)"
    if height > 64 or width > 64:
        return False, f"Map too large: {height}x{width} (maximum 64x64, constrained by episode length 128)"

    return True, ""


def count_connected_regions(map_string: str) -> Dict[str, float]:
    """Count connected regions of free cells and score connectivity.

    Uses BFS flood-fill to find connected components, then computes
    connectivity_score as the geometric mean of region size fractions:
        score = (prod(size_i / total_free_cells))^(1/n)

    This naturally rewards:
      - Fewer regions (for k equal regions, score = 1/k)
      - Balanced region sizes (by AM-GM, unbalanced < balanced)

    Examples:
      1 region           → 1.0
      2 equal regions    → 0.5
      1 large + 1 tiny   → ~0.3  (worse than 2 equal)

    Returns:
        num_connected_regions: number of connected components of '.' cells.
        connectivity_score: geometric mean of region size fractions [0, 1].
    """
    from collections import deque
    import math

    lines = map_string.strip().split("\n")
    height = len(lines)
    width = len(lines[0]) if lines else 0

    visited = set()
    region_sizes: list[int] = []

    for r in range(height):
        for c in range(width):
            if lines[r][c] == "." and (r, c) not in visited:
                # BFS flood-fill from this unvisited free cell
                size = 0
                queue = deque([(r, c)])
                visited.add((r, c))
                while queue:
                    cr, cc = queue.popleft()
                    size += 1
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < height and 0 <= nc < width and (nr, nc) not in visited and lines[nr][nc] == ".":
                            visited.add((nr, nc))
                            queue.append((nr, nc))
                region_sizes.append(size)

    num_regions = len(region_sizes)
    total_free = sum(region_sizes)

    if num_regions == 0 or total_free == 0:
        connectivity_score = 0.0
    elif num_regions == 1:
        connectivity_score = 1.0
    else:
        # Geometric mean of region fractions: (prod(s_i/total))^(1/n)
        # Use log-space to avoid numerical underflow
        log_sum = sum(math.log(s / total_free) for s in region_sizes)
        connectivity_score = math.exp(log_sum / num_regions)

    return {
        "num_connected_regions": num_regions,
        "connectivity_score": float(connectivity_score),
    }


def load_best_results(
    root_path: Path,
    benchmark_folders: Tuple[str, ...] | None = None,
) -> Dict[str, Dict[str, float]]:
    if benchmark_folders is None:
        try:
            from .runtime_config import load_runtime_config  # type: ignore
        except ImportError:
            from runtime_config import load_runtime_config  # type: ignore

        benchmark_folders = load_runtime_config().benchmark_folders

    return aggregate_benchmark_results(
        results_dir(root_path) / "best_results",
        benchmark_folders,
    )

