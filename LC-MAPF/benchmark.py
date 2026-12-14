import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import re
import time
from typing import Optional, Sequence

import torch
import yaml

from lc_mapf.inference import LCMAPFInference, LCMAPFInferenceConfig, create_eval_env
from pogema_toolbox.create_env import Environment as BaseEnvironment
from pogema_toolbox.evaluator import (
    evaluation,
    generate_variants,
    get_balanced_buckets_indexes,
    join_metrics_and_configs,
    run_views,
    sequential_backend,
)
from pogema_toolbox.registry import ToolboxRegistry


DEFAULT_BENCHMARK_FOLDERS = ("04-movingai", "07-warehouse")


def str_to_bool(s):
    if isinstance(s, bool):
        return s
    lower = s.lower()
    if lower in ("true", "1", "yes"):
        return True
    if lower in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {s!r}")


def parse_folder_names(value: str) -> list[str]:
    folders = [part.strip() for part in value.split(",") if part.strip()]
    if not folders:
        raise argparse.ArgumentTypeError("At least one benchmark folder is required")
    for folder in folders:
        path = Path(folder)
        if path.is_absolute() or ".." in path.parts:
            raise argparse.ArgumentTypeError(f"Benchmark folder must be relative to --base_path: {folder!r}")
    return folders


def _normalize_cuda_device(device: str) -> str:
    if device == "cuda":
        return "cuda:0"
    return device


def parse_devices(value: str | None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    normalized = value.strip()
    if normalized.lower() == "auto":
        count = torch.cuda.device_count()
        if count <= 0:
            raise argparse.ArgumentTypeError("--devices=auto requires at least one visible CUDA device")
        return [f"cuda:{index}" for index in range(count)]

    devices = [_normalize_cuda_device(part.strip().lower()) for part in normalized.split(",") if part.strip()]
    if not devices:
        raise argparse.ArgumentTypeError("--devices must be a comma-separated list or 'auto'")

    cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    for device in devices:
        if device == "cpu" or device == "mps":
            continue
        if device.startswith("cuda:"):
            index_text = device.split(":", 1)[1]
            if not index_text.isdecimal():
                raise argparse.ArgumentTypeError(f"Invalid CUDA device: {device!r}")
            index = int(index_text)
            if cuda_count == 0:
                raise argparse.ArgumentTypeError(f"CUDA device requested but CUDA is not available: {device!r}")
            if index >= cuda_count:
                raise argparse.ArgumentTypeError(
                    f"CUDA device index {index} is not visible; torch reports {cuda_count} CUDA devices"
                )
            continue
        raise argparse.ArgumentTypeError(f"Unsupported benchmark device: {device!r}")
    return devices


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return parsed


class BenchmarkEnvironment(BaseEnvironment):
    """
    Environment config for benchmark runs that allows optional extra fields
    like 'animation_dir' so we can control where pogema saves animations.
    """

    class Config:
        extra = "allow"


def ensure_weights(eval_config):
    for algo_name, algo_cfg in eval_config['algorithms'].items():
        ToolboxRegistry.create_algorithm(algo_cfg['name'], **algo_cfg)


def _expand_string_map_name(evaluation_config: dict) -> None:
    env_config = evaluation_config.get("environment", {})
    map_name = env_config.get("map_name")
    if not isinstance(map_name, str) or not map_name:
        return

    maps = ToolboxRegistry.get_maps()
    matched = [name for name in sorted(maps) if re.match(f"^{map_name}$", name)]
    if not matched:
        raise KeyError(f"No map matching: {map_name}")
    env_config["map_name"] = {"grid_search": matched}


def _evaluation_envs(evaluation_config: dict) -> tuple[list[dict], list[dict]]:
    _expand_string_map_name(evaluation_config)
    if "scenarios" not in evaluation_config:
        pairs = list(generate_variants(evaluation_config["environment"]))
        if not pairs:
            return [], []
        configs_changes, env_configs = zip(*pairs)
        return list(configs_changes), list(env_configs)

    configs_changes = []
    env_configs = []
    maps = ToolboxRegistry.get_maps()

    modified_env_config = deepcopy(evaluation_config["environment"])
    for key in ["seed", "map_name"]:
        if key in modified_env_config and isinstance(modified_env_config[key], dict) and "grid_search" in modified_env_config[key]:
            modified_env_config.pop(key)

    for cfg_changes, env_cfg in generate_variants(modified_env_config):
        for scenario_name, scenario_value in evaluation_config["scenarios"].items():
            current_cfg_changes = deepcopy(cfg_changes)
            current_cfg_changes[("scenario",)] = scenario_name
            if "map_name" in scenario_value:
                current_cfg_changes[("map_name",)] = scenario_value["map_name"]
            if "seed" in scenario_value:
                current_cfg_changes[("seed",)] = scenario_value["seed"]

            current_cfg = deepcopy(env_cfg)
            scenario_copy = deepcopy(scenario_value)
            if "num_agents" in current_cfg:
                num_agents = current_cfg["num_agents"]
                if num_agents < len(scenario_copy["agents_xy"]):
                    scenario_copy["agents_xy"] = scenario_copy["agents_xy"][:num_agents]
                    scenario_copy["targets_xy"] = scenario_copy["targets_xy"][:num_agents]
            current_cfg["num_agents"] = len(scenario_copy["agents_xy"])

            if scenario_value["map_name"] in maps:
                current_cfg["map"] = maps[scenario_value["map_name"]]

            current_cfg.update(**scenario_copy)
            configs_changes.append(current_cfg_changes)
            env_configs.append(current_cfg)
    return configs_changes, env_configs


def _with_device(algo_cfg: dict, device: str) -> dict:
    configured = deepcopy(algo_cfg)
    configured["device"] = device
    configured["parallel_backend"] = "sequential"
    configured["num_process"] = 1
    return configured


def _run_device_bucket(
    algo_cfg: dict,
    env_configs: list[dict],
    full_algo_name: str,
    maps: dict,
    device: str,
) -> list[dict]:
    ToolboxRegistry.register_env("Environment", create_eval_env, BenchmarkEnvironment)
    ToolboxRegistry.register_algorithm("LC-MAPF", LCMAPFInference, LCMAPFInferenceConfig)
    ToolboxRegistry.register_maps(maps)
    return sequential_backend(_with_device(algo_cfg, device), env_configs, full_algo_name)


def _build_device_slots(devices: Sequence[str], workers_per_device: int, worker_count: int) -> list[str]:
    slots = [device for _ in range(workers_per_device) for device in devices]
    return slots[:worker_count]


def _multi_device_backend(
    algo_cfg: dict,
    env_configs: list[dict],
    full_algo_name: str,
    devices: Sequence[str],
    workers_per_device: int,
) -> list[dict]:
    if not env_configs:
        return []
    worker_count = min(len(env_configs), len(devices) * workers_per_device)
    device_slots = _build_device_slots(devices, workers_per_device, worker_count)
    buckets = get_balanced_buckets_indexes(env_configs, worker_count)

    ToolboxRegistry.info(
        f"Running {full_algo_name} benchmark on {len(buckets)} workers across devices: "
        + ",".join(device_slots[: len(buckets)])
    )
    maps = ToolboxRegistry.get_maps()

    ordered_results = [None for _ in range(len(env_configs))]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(buckets), mp_context=ctx) as executor:
        futures = []
        for bucket_index, bucket in enumerate(buckets):
            device = device_slots[bucket_index]
            bucket_configs = [env_configs[idx] for idx in bucket]
            futures.append(
                executor.submit(
                    _run_device_bucket,
                    algo_cfg,
                    bucket_configs,
                    full_algo_name,
                    maps,
                    device,
                )
            )

        for bucket, future in zip(buckets, futures):
            bucket_results = future.result()
            for result_index, env_index in enumerate(bucket):
                ordered_results[env_index] = bucket_results[result_index]

    missing = [index for index, result in enumerate(ordered_results) if result is None]
    if missing:
        raise RuntimeError(f"Multi-device benchmark did not produce results for env indexes: {missing}")
    return ordered_results


def _multi_device_evaluation(
    evaluation_config: dict,
    *,
    eval_dir: Path,
    devices: Sequence[str],
    workers_per_device: int,
) -> list[dict]:
    configs_changes, env_configs = _evaluation_envs(evaluation_config)
    results = []
    for key, algo_cfg in evaluation_config["algorithms"].items():
        ToolboxRegistry.create_algorithm_config(algo_cfg["name"], **algo_cfg)
        ToolboxRegistry.info(f"Starting: {key}, {algo_cfg}")
        start_time = time.monotonic()
        metrics = _multi_device_backend(algo_cfg, env_configs, key, devices, workers_per_device)
        algo_results = join_metrics_and_configs(metrics, env_configs, configs_changes, algo_cfg, key)
        save_path = eval_dir / f"{key}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(algo_results, f)
        results += algo_results
        ToolboxRegistry.success(f"Finished: {key}, runtime: {time.monotonic() - start_time}")

    run_views(results, evaluation_config, eval_dir=eval_dir)
    return results


def _apply_single_device(evaluation_config: dict, device: str) -> None:
    for algo_cfg in evaluation_config.get("algorithms", {}).values():
        if algo_cfg.get("name") == "LC-MAPF":
            algo_cfg["device"] = device


def main(
    base_path: Path = Path("eval_configs"),
    eval_root: Path = Path("eval_results"),
    eval_name: str = "exp_name",
    weights_path: Path = Path("weights/LC-MAPF-3M.pt"),
    save_animations: bool = True,
    folders: Optional[Sequence[str]] = None,
    use_cs_pibt: bool = True,
    devices: Optional[Sequence[str]] = None,
    workers_per_device: int = 1,
):
    env_cfg_name = "Environment"
    ToolboxRegistry.register_env(env_cfg_name, create_eval_env, BenchmarkEnvironment)
    ToolboxRegistry.register_algorithm("LC-MAPF", LCMAPFInference, LCMAPFInferenceConfig)

    folder_names = list(folders) if folders is not None else list(DEFAULT_BENCHMARK_FOLDERS)
    if not folder_names:
        raise ValueError("At least one benchmark folder is required")
    if workers_per_device <= 0:
        raise ValueError("workers_per_device must be positive")

    device_list = list(devices) if devices is not None else None
    evaluation_configs = {}

    for folder in folder_names:
        config_path = base_path / folder / f"{Path(folder).name}.yaml"
        with open(config_path) as f:
            evaluation_config = yaml.safe_load(f)

        # Override weights and CS-PIBT shielding from the launch/runtime config.
        for algo_name, algo_cfg in evaluation_config.get("algorithms", {}).items():
            if "path_to_weights" in algo_cfg:
                algo_cfg["path_to_weights"] = str(weights_path)
            if algo_cfg.get("name") == "LC-MAPF":
                algo_cfg["use_cs_pibt"] = use_cs_pibt
        if device_list is not None:
            _apply_single_device(evaluation_config, device_list[0])

        evaluation_configs[folder] = evaluation_config

    for folder in folder_names:
        maps_path = base_path / folder / "maps.yaml"
        with open(maps_path, "r") as f:
            maps = yaml.safe_load(f)
        ToolboxRegistry.register_maps(maps)

        evaluation_config = evaluation_configs[folder]

        # ensuring model weights are downloaded
        ensure_weights(evaluation_config)

        # eval_dir: per-folder results (JSON + PDFs)
        eval_dir = eval_root / folder / eval_name
        eval_dir.mkdir(parents=True, exist_ok=True)

        # Optional animations: eval_results/<folder>/animations
        env_cfg = evaluation_config.get("environment", {})
        if save_animations:
            anim_dir = eval_root / folder / "animations"
            anim_dir.mkdir(parents=True, exist_ok=True)
            # disable toolbox's built-in renders/, we will use our own AnimationMonitor
            env_cfg["with_animation"] = False
            env_cfg["animation_dir"] = str(anim_dir)
        else:
            env_cfg["with_animation"] = False
            env_cfg.pop("animation_dir", None)
        evaluation_config["environment"] = env_cfg

        if device_list is not None:
            _multi_device_evaluation(
                evaluation_config,
                eval_dir=eval_dir,
                devices=device_list,
                workers_per_device=workers_per_device,
            )
        else:
            evaluation(evaluation_config, eval_dir=eval_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run LC-MAPF benchmarks over predefined eval_configs.")
    parser.add_argument("--base_path", type=str, default="eval_configs", help="Root directory with benchmark eval configs.")
    parser.add_argument("--eval_root", type=str, default="eval_results", help="Root directory for benchmark results.")
    parser.add_argument("--eval_name", type=str, default="exp_name", help="Name of per-folder eval subdirectory.")
    parser.add_argument("--weights_path", type=str, default="weights/LC-MAPF-3M.pt", help="Path to LC-MAPF weights.")
    parser.add_argument("--save_animations", type=str_to_bool, default=True, help="Save animations (e.g. --save_animations=False).")
    parser.add_argument("--use_cs_pibt", type=str_to_bool, default=True, help="Enable CS-PIBT collision shielding (e.g. --use_cs_pibt=False).")
    parser.add_argument(
        "--folders",
        type=parse_folder_names,
        default=list(DEFAULT_BENCHMARK_FOLDERS),
        help="Comma-separated benchmark folders under --base_path. Defaults to 04-movingai,07-warehouse.",
    )
    parser.add_argument(
        "--devices",
        type=parse_devices,
        default=None,
        help="Optional benchmark devices, e.g. cuda:0,cuda:1 or auto. Omit to keep eval-config backend behavior.",
    )
    parser.add_argument(
        "--workers_per_device",
        type=_positive_int,
        default=1,
        help="Number of benchmark worker processes to place on each listed device.",
    )

    args = parser.parse_args()

    main(
        base_path=Path(args.base_path),
        eval_root=Path(args.eval_root),
        eval_name=args.eval_name,
        weights_path=Path(args.weights_path),
        save_animations=args.save_animations,
        folders=args.folders,
        use_cs_pibt=args.use_cs_pibt,
        devices=args.devices,
        workers_per_device=args.workers_per_device,
    )
