"""
Validation function for LC-MAPF map evolution.

This problem searches for map generators that, when used to finetune
LC-MAPF, improve its sum-of-costs on standard benchmarks (movingai,
warehouse). Fitness = avg SoC improvement after finetuning (higher is better).
"""

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Dict, Optional
import uuid

import cloudpickle

try:
    from .helper import (  # type: ignore
        accumulate_best_dataset,
        accumulate_best_dataset_from_dir,
        get_logger,
        benchmark_soc_values,
        load_best_results,
        mean_benchmark_soc,
        results_all_dir,
        results_dir,
        run_dataset_generator,
        run_gt_data_generator,
        train_and_benchmark_model,
        validate_map_format_and_solvability,
        validate_with_lacam,
        validate_with_lc_mapf,
        wait_for_signal,
    )
except ImportError:
    from helper import (  # type: ignore
        accumulate_best_dataset,
        accumulate_best_dataset_from_dir,
        get_logger,
        benchmark_soc_values,
        load_best_results,
        mean_benchmark_soc,
        results_all_dir,
        results_dir,
        run_dataset_generator,
        run_gt_data_generator,
        train_and_benchmark_model,
        validate_map_format_and_solvability,
        validate_with_lacam,
        validate_with_lc_mapf,
        wait_for_signal,
    )

try:
    from .runtime_config import load_runtime_config  # type: ignore
except ImportError:
    from runtime_config import load_runtime_config  # type: ignore

# ----------------------------- Main API --------------------------------

SIZE_START_VALIDATE = 24
SIZE_END_VALIDATE = 33
SIZE_STEP_VALIDATE = 2
NUM_MAP_SEEDS_VALIDATE = 20
NUM_SCENARIO_SEEDS_VALIDATE = 2

LACAM_SUCCESS_THRESHOLD = 0.5
CONNECTIVITY_THRESHOLD = 0.1
GAP_THRESHOLD = 0.3

# Tiered fitness: coefficients derived from significant_change in metrics.yaml.
# Each significant_change step in the metric maps to ~50 fitness units.
# connectivity significant_change=0.05 → 50/0.05 = 1000
# lacam_csr    significant_change=0.05 → 50/0.05 = 1000
# adv_gap      significant_change=0.1  → 50/0.1  = 500
CONNECTIVITY_FITNESS_COEFF = 1000  # connectivity [0,1] → [0, 1000]
LACAM_CSR_FITNESS_COEFF = 1000     # lacam_csr   [0,1] → [0, 1000]
GAP_FITNESS_COEFF = 500            # adv_gap     [0,5] → [0, 2500]

# Tier base offsets (non-overlapping, all negative)
TIER_0_BASE = -5000.0  # connectivity tier: [-5000, -4000]
TIER_1_BASE = -4000.0  # lacam CSR tier:    [-4000, -3000]
TIER_2_BASE = -3000.0  # adversarial gap:   [-3000,  -500]


def calculate_gap(results_dict: Dict[str, float]) -> float:
    """Compute adversarial-gap fitness: higher when LaCAM does well and LC-MAPF does poorly.

    We want maps where LC-MAPF has significantly lower ISR/CSR than LaCAM and
    much higher sum-of-costs than LaCAM. Gap = success_gap + soc_bonus (capped).
    """
    if results_dict["lacam_soc"] is None:
        raise ValueError("Lacam soc is None - this cannot happen")

    # csr [0.0, 1.0]
    csr_gap = results_dict["lacam_csr"] - results_dict["lc_mapf_csr"]

    # isr [0.0, 1.0]
    if results_dict["lc_mapf_isr"] is None:
        isr_gap = 1.0
    else:
        isr_gap = results_dict["lacam_isr"] - results_dict["lc_mapf_isr"]

    # soc [0.0, 3.0]
    if results_dict["lc_mapf_soc"] is None:
        soc_bonus = 3.0
    else:
        soc_excess_ratio = (results_dict["lc_mapf_soc"] - results_dict["lacam_soc"]) / results_dict["lacam_soc"]  # lacam soc is always positive because we filter if lacam fails completely
        soc_bonus = min(max(soc_excess_ratio, 0.0), 3.0)

    return float(csr_gap + isr_gap + soc_bonus) # [0.0, 5.0]


def calculate_improvement(
    results_dict_before: Dict[str, Dict[str, float]],
    results_dict_after: Dict[str, Dict[str, float]],
    ) -> float:
    """Calculate SoC improvement between before and after benchmark results."""

    before_keys = set(results_dict_before)
    after_keys = set(results_dict_after)
    if before_keys != after_keys:
        missing_after = sorted(before_keys - after_keys)
        unexpected_after = sorted(after_keys - before_keys)
        parts = []
        if missing_after:
            parts.append(f"missing after results for {missing_after}")
        if unexpected_after:
            parts.append(f"unexpected after results for {unexpected_after}")
        raise ValueError("Benchmark result keys do not match: " + "; ".join(parts))

    before_values = benchmark_soc_values(results_dict_before, context="before benchmark results")
    after_values = benchmark_soc_values(results_dict_after, context="after benchmark results")

    soc_improvement = sum(before_values[name] - after_values[name] for name in before_values)
    return soc_improvement / len(before_values)

def _write_results(root_path: Path, code_id: str, results_dict: Dict[str, float]) -> None:
    with open(results_dir(root_path) / code_id / "results.json", "w") as file:
        json.dump(results_dict, file)


def _write_results_and_done(root_path: Path, code_id: str, results_dict: Dict[str, float]) -> None:
    _write_results(root_path, code_id, results_dict)
    with open(results_dir(root_path) / code_id / "signals" / ".DONE", "w") as f:
        f.write(datetime.now().isoformat() + "\n")


def _wait_for_done_end(
    root_path: Path,
    code_id: str,
    results_dict: Dict[str, float],
    *,
    wait_step: int = 10,
    timeout: int = 1200,
) -> Dict[str, float]:
    """Wait for DONE_END and update best flag in results_dict."""
    wait_for_signal(root_path, code_id, "DONE", wait_step=wait_step, timeout=timeout)

    done_end_path = results_dir(root_path) / code_id / "signals" / ".DONE_END"
    if done_end_path.exists():
        with open(done_end_path, "r") as file:
            best = file.readlines()[0].strip() == "True"
        results_dict["best_generator"] = 1 if best else 0

    return results_dict


def _archive_code_id(root_path: Path, code_id: str) -> None:
    """Move results/<code_id> into results_all/<code_id>."""
    shutil.move(results_dir(root_path) / code_id, results_all_dir(root_path) / code_id)


def _checkpoint_for_best_side_effects(root_path: Path, run_dir: Path) -> str:
    """Return selected checkpoint when present, otherwise the last training checkpoint."""
    selection_path = run_dir / "checkpoint_selection" / "best_checkpoint.json"
    if selection_path.exists():
        data = json.loads(selection_path.read_text())
        selected = str(data.get("selected_checkpoint_path", "")).strip()
        if not selected:
            raise ValueError(f"Missing selected_checkpoint_path in {selection_path}")
        selected_path = Path(selected)
        if selected_path.is_absolute():
            if selected_path.exists():
                return str(selected_path)
            parts = selected_path.parts
            if "train_dir" in parts:
                archived_path = run_dir.joinpath(*parts[parts.index("train_dir"):])
                if archived_path.exists():
                    return str(archived_path)
            raise FileNotFoundError(f"Selected checkpoint does not exist: {selected}")
        selected_path = run_dir / selected_path
        if not selected_path.exists():
            raise FileNotFoundError(f"Selected checkpoint does not exist: {selected_path}")
        return str(selected_path)

    exp_dir = run_dir / "train_dir" / "exp_dir"
    if not exp_dir.exists():
        return ""
    command = [
        "bash",
        str(root_path / "run_scripts" / "utils" / "get_last_ckpt.sh"),
        str(exp_dir),
    ]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


@dataclass(frozen=True)
class ValidationOutcome:
    """Per-call validation result used by SkyDiscover adapters."""

    metrics: Dict[str, float]
    code_id: Optional[str] = None


def apply_best_side_effects_from_results_all(root_path: Path, code_id: str) -> None:
    """Replay the 'best' side effects for an already-completed run in results_all/.

    This is used when SkyDiscover seeds are loaded from a metrics/artifacts cache
    (no live validate() run happens), but we still want the environment to match
    what would have happened if the seed had truly been evaluated and selected
    as best by the monitor:
      - update results/best_results (eval_results snapshot)
      - update results/best_results/best_checkpoint.pt (from the run's train_dir)
      - accumulate the run's dataset into results/best_dataset
    """
    logger = get_logger(code_id, root_path)
    run_dir = results_all_dir(root_path) / code_id
    if not run_dir.exists():
        logger.warning("Cannot replay best side effects: missing %s", run_dir)
        return

    best_results_dir = results_dir(root_path) / "best_results"
    best_results_dir.parent.mkdir(parents=True, exist_ok=True)

    if best_results_dir.exists():
        current_time = datetime.now().strftime("%y_%m_%d-%H_%M_%S")
        archive_best_dir = results_all_dir(root_path) / ("best_results-" + current_time)
        logger.info("Archiving best results to %s", archive_best_dir)
        shutil.move(best_results_dir, archive_best_dir)

    # 1) Best eval_results snapshot
    src_eval_results = run_dir / "eval_results"
    if src_eval_results.exists():
        logger.info("Copying eval_results to %s", best_results_dir)
        shutil.copytree(src_eval_results, best_results_dir)
    else:
        logger.info("No eval_results found in %s; skipping best_results snapshot", run_dir)

    # 2) Best checkpoint
    best_ckpt = _checkpoint_for_best_side_effects(root_path, run_dir)
    if best_ckpt:
        dst_ckpt = best_results_dir / "best_checkpoint.pt"
        logger.info("Copying best checkpoint %s to %s", best_ckpt, dst_ckpt)
        shutil.copy2(best_ckpt, dst_ckpt)
    else:
        logger.info("No train_dir/exp_dir found in %s; skipping best checkpoint update", run_dir)

    # 3) Accumulate dataset from this run
    src_dataset_dir = run_dir / "dataset"
    accumulate_best_dataset_from_dir(
        code_id,
        root_path,
        src_dir=src_dataset_dir,
        stage_timeout=600,
    )


def validate_init(root_path: Path, generator, code_str: str | None):
    """Create code_id, output directories, logger, and persist input artifacts."""
    code_id = str(uuid.uuid4())[:8] + "-" + datetime.now().strftime("%y_%m_%d-%H_%M_%S")

    output_dir = results_dir(root_path) / code_id
    output_dir.mkdir(parents=True, exist_ok=True)

    signals_dir = output_dir / "signals"
    signals_dir.mkdir(parents=True, exist_ok=True)

    logger = get_logger(code_id, root_path)
    logger.info("Saving custom_map.pickle")
    with open(output_dir / "custom_map.pickle", "wb") as file:
        cloudpickle.dump(generator, file)

    if code_str is not None:
        logger.info("Saving code.py")
        with open(output_dir / "code.py", "w") as file:
            file.write(code_str)
    else:
        logger.info("code_str is None, skipping code.py")

    return code_id, output_dir, signals_dir, logger


def _run_stage_with_fallback(
    stage_name: str,
    func,
    logger,
    root_path: Path,
    code_id: str,
    results_dict: Dict[str, float],
    *args,
    **kwargs,
):
    """Run a helper stage and on any exception log, mark DONE, and archive.

    Returns the function result on success, or None on failure (in which case
    results are already written, DONE/DONE_END handled, and archived).
    """
    done_wait_step = kwargs.pop("done_wait_step", 10)
    done_timeout = kwargs.pop("done_timeout", 1200)

    try:
        return func(*args, **kwargs)
    except Exception as exc:
        logger.error("%s failed: %s", stage_name, exc)
        _write_results_and_done(root_path, code_id, results_dict)
        _wait_for_done_end(root_path, code_id, results_dict, wait_step=done_wait_step, timeout=done_timeout)
        _archive_code_id(root_path, code_id)
        return None


def _validate_with_code_id(payload, code_str: Optional[str] = None) -> ValidationOutcome:
    """Run validation and keep the created code_id tied to this call."""

    # sentinel values:
    results_dict = {
        "fitness": -5001.0,
        "improvement": -5001.0,
        "lacam_isr": -1.0,
        "lacam_csr": -1.0,
        "lacam_soc": -1.0,
        "lc_mapf_isr": -1.0,
        "lc_mapf_csr": -1.0,
        "lc_mapf_soc": -1.0,
        "adversarial_gap_before": -1.0,
        "connectivity_score": -1.0,
        "lc_mapf_soc_before": -1.0,
        "lc_mapf_soc_after": -1.0,
        "connectivity_passed": 0,
        "lacam_passed": 0,
        "gap_passed": 0,
        "dataset_created": -1,
        "finetuned": -1,
        "best_generator": -1,
        "is_valid": -1,
    }

    # Clamping helpers to ensure values stay within metrics.yaml specified bounds
    def clamp_rate(v: float) -> float:
        return max(0.0, min(1.0, float(v)))
    def clamp_soc(v: float) -> float:
        return max(0.0, min(100000.0, float(v)))
    def clamp_gap(v: float) -> float:
        return max(0.0, min(5.0, float(v)))
    def clamp_fitness(v: float) -> float:
        return max(-5000.0, min(5000.0, float(v)))
    if not callable(payload):
        return ValidationOutcome(results_dict)

    generator = payload

    root_path = os.environ.get("PROJECT_ROOT")
    root_path = Path(root_path)
    runtime_config = load_runtime_config()

    code_id, output_dir, signals_dir, logger = validate_init(root_path, generator, code_str)

    map_configs = []
    for size in range(
        runtime_config.validate_size_start,
        runtime_config.validate_size_end,
        runtime_config.validate_size_step,
    ):
        height = width = size
        for map_seed in range(runtime_config.validate_num_map_seeds):
            map_configs.append({
                "width": width,
                "height": height,
                "seed": map_seed,
            })

    # validate map format and connectivity (max_time ~ 5 min)
    avg_connectivity = _run_stage_with_fallback(
        "Map format and connectivity",
        validate_map_format_and_solvability,
        logger,
        root_path,
        code_id,
        results_dict,
        code_id,
        root_path,
        map_configs,
        stage_timeout=600, # 10 minutes
        done_wait_step=300, # 5 minutes
        done_timeout=100_000, # ~27.7 hours
    )
    if avg_connectivity is None: # if error
        return ValidationOutcome(results_dict, code_id)
    results_dict["connectivity_score"] = clamp_rate(avg_connectivity)
    results_dict["is_valid"] = 1  # generator produced maps; let it enter the archive

    logger.info("connectivity_score=%s", avg_connectivity)

    if avg_connectivity < runtime_config.connectivity_threshold:
        logger.info("connectivity_score=%s < %s, skipping validation", avg_connectivity, runtime_config.connectivity_threshold)
        results_dict["fitness"] = clamp_fitness(TIER_0_BASE + avg_connectivity * CONNECTIVITY_FITNESS_COEFF)

        _write_results_and_done(root_path, code_id, results_dict)
        _wait_for_done_end(root_path, code_id, results_dict, wait_step=300, timeout=100_000) # ~27.7 hours
        _archive_code_id(root_path, code_id)
        return ValidationOutcome(results_dict, code_id)

    results_dict["connectivity_passed"] = 1

    # evaluate generator with LaCAM (max_time ~ 30 min)
    lacam_results = _run_stage_with_fallback(
        "LaCAM validation",
        validate_with_lacam,
        logger,
        root_path,
        code_id,
        results_dict,
        code_id,
        root_path,
        size_start=runtime_config.validate_size_start,
        size_end=runtime_config.validate_size_end,
        size_step=runtime_config.validate_size_step,
        num_map_seeds=runtime_config.validate_num_map_seeds,
        num_scenario_seeds=runtime_config.validate_num_scenario_seeds,
        subprocess_timeout=3600,  # 60 minutes
        done_wait_step=300, # 5 minutes
        done_timeout=98_000, # ~27.2 hours
    )
    if lacam_results is None: # if error
        return ValidationOutcome(results_dict, code_id)

    # CSR is always numeric; ISR/SoC may be None when CSR == 0 (no successful episodes)
    csr_mean = float(lacam_results["CSR"])
    results_dict["lacam_csr"] = clamp_rate(csr_mean)

    # Early exit on low LaCAM CSR before touching ISR/SoC
    if csr_mean < runtime_config.lacam_success_threshold:
        logger.info("LaCAM CSR is too low (%s < %s), skipping validation", csr_mean, runtime_config.lacam_success_threshold)
        results_dict["fitness"] = clamp_fitness(TIER_1_BASE + csr_mean * LACAM_CSR_FITNESS_COEFF)
        _write_results_and_done(root_path, code_id, results_dict)
        _wait_for_done_end(root_path, code_id, results_dict, wait_step=300, timeout=98_000) # ~27.2 hours
        _archive_code_id(root_path, code_id)
        return ValidationOutcome(results_dict, code_id)

    results_dict["lacam_passed"] = 1

    # Only clamp ISR/SoC when they are present (they are guaranteed non-None once CSR >= threshold)
    if lacam_results["ISR"] is not None:
        results_dict["lacam_isr"] = clamp_rate(lacam_results["ISR"])
    if lacam_results["SoC"] is not None:
        results_dict["lacam_soc"] = clamp_soc(lacam_results["SoC"])

    logger.info(
        "LaCAM results: ISR=%s, CSR=%s, SoC=%s",
        lacam_results["ISR"],
        lacam_results["CSR"],
        lacam_results["SoC"],
    )

    # evaluate with LC-MAPF (max_time ~ 20 min)
    lc_mapf_results = _run_stage_with_fallback(
        "LC-MAPF validation",
        validate_with_lc_mapf,
        logger,
        root_path,
        code_id,
        results_dict,
        code_id,
        root_path,
        wait_step=20, # 20 seconds
        timeout=3600, # 60 minutes
        done_wait_step=300, # 5 minutes
        done_timeout=96_000, # ~26.6 hours
    )
    if lc_mapf_results is None: # if error
        return ValidationOutcome(results_dict, code_id)

    logger.info("LC-MAPF results: ISR=%s, CSR=%s, SoC=%s", lc_mapf_results["ISR"], lc_mapf_results["CSR"], lc_mapf_results["SoC"])

    results_dict["lc_mapf_isr"] = clamp_rate(lc_mapf_results["ISR"])
    results_dict["lc_mapf_csr"] = clamp_rate(lc_mapf_results["CSR"])
    results_dict["lc_mapf_soc"] = clamp_soc(lc_mapf_results["SoC"])

    # calculate the gap
    gap = calculate_gap(results_dict=results_dict)

    logger.info("Adversarial gap before finetuning: %s", gap)
    results_dict["adversarial_gap_before"] = clamp_gap(gap)

    if gap < runtime_config.adversarial_gap_threshold:
        logger.info("Adversarial gap is too low (%s < %s), skipping finetuning", gap, runtime_config.adversarial_gap_threshold)
        results_dict["fitness"] = clamp_fitness(TIER_2_BASE + gap * GAP_FITNESS_COEFF)
        _write_results_and_done(root_path, code_id, results_dict)
        _wait_for_done_end(root_path, code_id, results_dict, wait_step=300, timeout=96_000) # ~26.6 hours
        _archive_code_id(root_path, code_id)
        return ValidationOutcome(results_dict, code_id)

    results_dict["gap_passed"] = 1

    # generate GT data (max_time ~ 1 hour)
    gt_data_result = _run_stage_with_fallback(
        "GT data generator",
        run_gt_data_generator,
        logger,
        root_path,
        code_id,
        results_dict,
        code_id,
        root_path,
        subprocess_timeout=3600, # 1 hour
        done_wait_step=300, # 5 minutes
        done_timeout=94_000, # ~26.1 hours
    )
    if gt_data_result is None: # if error
        return ValidationOutcome(results_dict, code_id)

    # generate dataset (max_time ~ 10 min)
    dataset_result = _run_stage_with_fallback(
        "Dataset generator",
        run_dataset_generator,
        logger,
        root_path,
        code_id,
        results_dict,
        code_id,
        root_path,
        subprocess_timeout=600, # 10 minutes
        done_wait_step=300, # 5 minutes
        done_timeout=90_000, # 25 hours
    )
    if dataset_result is None: # if error
        return ValidationOutcome(results_dict, code_id)

    results_dict["dataset_created"] = 1

    # train and benchmark model (max_time ~ 8 hours)
    lc_mapf_results_after = _run_stage_with_fallback(
        "Train and benchmark",
        train_and_benchmark_model,
        logger,
        root_path,
        code_id,
        results_dict,
        code_id,
        root_path,
        wait_step=runtime_config.train_benchmark_wait_step,
        timeout=runtime_config.train_benchmark_timeout,
        done_wait_step=120, # 2 minutes
        done_timeout=7200, # 2 hours
    )
    if lc_mapf_results_after is None: # if error
        return ValidationOutcome(results_dict, code_id)

    try:
        lc_mapf_soc_after = mean_benchmark_soc(lc_mapf_results_after)
        runtime_config = load_runtime_config()
        lc_mapf_results_before = load_best_results(root_path, runtime_config.benchmark_folders)
        lc_mapf_soc_before = mean_benchmark_soc(lc_mapf_results_before)
        improvement = calculate_improvement(lc_mapf_results_before, lc_mapf_results_after)
    except Exception as exc:
        logger.error("Train/benchmark metric aggregation failed: %s", exc)
        _write_results_and_done(root_path, code_id, results_dict)
        _wait_for_done_end(root_path, code_id, results_dict, wait_step=120, timeout=7200)
        _archive_code_id(root_path, code_id)
        return ValidationOutcome(results_dict, code_id)

    results_dict["lc_mapf_soc_after"] = clamp_soc(lc_mapf_soc_after)
    results_dict["finetuned"] = 1
    results_dict["lc_mapf_soc_before"] = clamp_soc(lc_mapf_soc_before)
    logger.info("Improvement: %s", improvement)

    # final results
    results_dict["improvement"] = clamp_fitness(improvement)
    results_dict["fitness"] = clamp_fitness(improvement)

    # Write final results, mark DONE, and wait for batch selection
    _write_results_and_done(root_path, code_id, results_dict)
    _wait_for_done_end(root_path, code_id, results_dict, wait_step=120, timeout=7200) # 2 hours

    best = results_dict.get("best_generator", 0) == 1

    # save all artifacts at the end
    if best:
        logger.info("Saving best generator")
        best_results_dir = results_dir(root_path) / "best_results"

        current_time = datetime.now().strftime("%y_%m_%d-%H_%M_%S")
        archive_best_dir = results_all_dir(root_path) / ("best_results-" + current_time)
        logger.info("Archiving best results to %s", archive_best_dir)
        shutil.move(best_results_dir, archive_best_dir)

        logger.info("Copy this code_id results to %s", results_dir(root_path) / "best_results")
        shutil.copytree(results_dir(root_path) / code_id / "eval_results", results_dir(root_path) / "best_results")

        best_ckpt = _checkpoint_for_best_side_effects(root_path, results_dir(root_path) / code_id)
        if not best_ckpt:
            raise FileNotFoundError(f"No checkpoint found for best code_id={code_id}")

        logger.info("Copying best checkpoint %s to %s", best_ckpt, results_dir(root_path) / "best_results" / "best_checkpoint.pt")
        shutil.copy2(best_ckpt, results_dir(root_path) / "best_results" / "best_checkpoint.pt")

        # accumulate best dataset as a stage with timeout
        accumulate_best_dataset(
            code_id,
            root_path,
            stage_timeout=600,  # 10 minutes
        )

    logger.info("Archiving this code_id results to results_all")
    _archive_code_id(root_path, code_id)

    return ValidationOutcome(results_dict, code_id)


def validate(payload, code_str: Optional[str] = None) -> Dict[str, float]:
    """Main validation function used by Evo-MAPF.

    Args:
        payload: callable returned by `entrypoint()` (seed -> map_string)

    Returns:
        Dict of scalar metrics. Primary metric is `fitness` = SoC improvement
        after finetuning (higher is better).
    """
    return _validate_with_code_id(payload, code_str).metrics

