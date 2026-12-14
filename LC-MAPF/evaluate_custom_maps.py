"""
Evaluate LC-MAPF on custom map generator (no make_pogema_custom_instance).

Loads map_generator from code_id/custom_map.pickle, pre-generates all (size, map_seed,
scenario_seed, num_agents) configs, registers env with toolbox, runs evaluation with
parallel backend. Saves results via pogema_toolbox and animations to eval_results/animations/.

Usage:
    python evaluate_custom_maps.py --code_id results/generators/gap_n581
    python evaluate_custom_maps.py --code_id path/to/code --size_start 24 --size_end 33 --size_step 2
    python evaluate_custom_maps.py --code_id path/to/code --num_agents 16 32 48 --num_map_seeds 3 --num_scenario_seeds 3
"""

import argparse
import cloudpickle
import os
from pathlib import Path

from pogema import pogema_v0, AnimationMonitor, AnimationConfig
from pogema.wrappers.metrics import RuntimeMetricWrapper
from pogema_toolbox.create_env import Environment
from pogema_toolbox.evaluator import evaluation
from pogema_toolbox.registry import ToolboxRegistry

from lc_mapf.inference import LCMAPFInference, LCMAPFInferenceConfig, CollisionsWrapper

# Pre-generated configs: list of (map, num_agents, scenario_seed, size, map_seed)
# Populated in main(), read by CustomMapEnvironment and create_custom_map_eval_env.
CUSTOM_MAP_CONFIGS = []

# Default env settings (used in create_custom_map_eval_env, CustomMapEnvironment, and evaluation_config)
DEFAULT_ON_TARGET = "nothing"
DEFAULT_MAX_EPISODE_STEPS = 512
DEFAULT_OBSERVATION_TYPE = "MAPF"
DEFAULT_COLLISION_SYSTEM = "soft"


def str_to_bool(s):
    if isinstance(s, bool):
        return s
    lower = s.lower()
    if lower in ("true", "1", "yes"):
        return True
    if lower in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {s!r}")


def load_map_generator(code_id: str, source_dir: str = "../results"):
    """Load map generator from code_id/custom_map.pickle. Returns callable map_generator(map_seed, width, height)."""
    code_path = os.path.join(source_dir, code_id, "custom_map.pickle")
    if not os.path.exists(code_path):
        raise FileNotFoundError(f"Map generator not found: {code_path}")
    with open(code_path, "rb") as f:
        code = cloudpickle.load(f)
    return code


def create_custom_map_eval_env(config):
    """Create evaluation env for a pre-generated map config (no MultiMapWrapper)."""
    config_index = getattr(config, "config_index", None)
    if config_index is None:
        raise ValueError("config must have config_index for custom map evaluation")
    entry = CUSTOM_MAP_CONFIGS[config_index]
    map_grid, num_agents, scenario_seed, size, map_seed = entry

    # Use with_animation=False on config so pogema doesn't add a second monitor (e.g. to renders/)
    env_cfg = Environment(
        num_agents=num_agents,
        observation_type=DEFAULT_OBSERVATION_TYPE,
        max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
        map=map_grid,
        with_animation=False,
        on_target=DEFAULT_ON_TARGET,
        seed=scenario_seed,
        collision_system=DEFAULT_COLLISION_SYSTEM,
    )
    env_cfg.map_name = f"size{size}_ms{map_seed}_ss{scenario_seed}_na{num_agents}"

    env = pogema_v0(grid_config=env_cfg)
    env = CollisionsWrapper(env)
    # Single place for animations: eval_results/animations (animation_dir set in main; do not use with_animation so toolbox doesn't also save to renders/)
    animation_dir = getattr(config, "animation_dir", None)
    if animation_dir:
        os.makedirs(animation_dir, exist_ok=True)
        env = AnimationMonitor(
            env, AnimationConfig(directory=animation_dir, save_every_idx_episode=1)
        )
    env = RuntimeMetricWrapper(env)
    return env


class CustomMapEnvironment(Environment):
    """Environment config for one pre-generated map. config_index indexes into CUSTOM_MAP_CONFIGS."""

    class Config:
        extra = "allow"

    def __init__(self, config_index, animation_dir=None, with_animation=True, **kwargs):
        if not (0 <= config_index < len(CUSTOM_MAP_CONFIGS)):
            raise IndexError(f"config_index {config_index} out of range [0, {len(CUSTOM_MAP_CONFIGS)})")
        entry = CUSTOM_MAP_CONFIGS[config_index]
        map_grid, num_agents, scenario_seed, size, map_seed = entry

        # Pop all keys we pass explicitly (and custom keys) so BaseModel doesn't get duplicates
        kwargs.pop("config_index", None)
        kwargs.pop("animation_dir", None)
        kwargs.pop("animation_subdir", None)
        with_animation = kwargs.pop("with_animation", True)
        kwargs.pop("on_target", None)
        kwargs.pop("max_episode_steps", None)
        kwargs.pop("observation_type", None)
        kwargs.pop("collision_system", None)
        kwargs.pop("num_agents", None)
        kwargs.pop("map", None)
        kwargs.pop("seed", None)
        kwargs.pop("name", None)  # env name from evaluation config

        super().__init__(
            num_agents=num_agents,
            observation_type=DEFAULT_OBSERVATION_TYPE,
            max_episode_steps=DEFAULT_MAX_EPISODE_STEPS,
            map=map_grid,
            with_animation=with_animation,
            on_target=DEFAULT_ON_TARGET,
            seed=scenario_seed,
            collision_system=DEFAULT_COLLISION_SYSTEM,
            **kwargs,
        )
        self.map_name = f"size{size}_ms{map_seed}_ss{scenario_seed}_na{num_agents}"
        object.__setattr__(self, "config_index", config_index)
        object.__setattr__(self, "animation_dir", animation_dir or "")


def build_configs(
    map_generator,
    size_start: int,
    size_end: int,
    size_step: int,
    num_map_seeds: int,
    num_scenario_seeds: int,
    num_agents_list: list,
):
    """Build CUSTOM_MAP_CONFIGS from nested loops. No subdirs; filename uses map_name (size_ms_ss_na)."""
    global CUSTOM_MAP_CONFIGS
    CUSTOM_MAP_CONFIGS = []
    for size in range(size_start, size_end, size_step):
        height = width = size
        for map_seed in range(num_map_seeds):
            for scenario_seed in range(num_scenario_seeds):
                for num_agents in num_agents_list:
                    map_grid = map_generator(map_seed, width, height)
                    CUSTOM_MAP_CONFIGS.append(
                        (map_grid, num_agents, scenario_seed, size, map_seed)
                    )
    return len(CUSTOM_MAP_CONFIGS)


def main(
    code_id: str,
    weights_path: str = "weights/LC-MAPF-3M.pt",
    size_start: int = 24,
    size_end: int = 33,
    size_step: int = 2,
    num_map_seeds: int = 3,
    num_scenario_seeds: int = 3,
    num_agents_list: list = None,
    prefix: str = "",
    eval_root: Path | str = Path("eval_results"),
    source_dir: str = "../results",
    use_cs_pibt: bool = True,
):
    if num_agents_list is None:
        num_agents_list = [32]

    map_generator = load_map_generator(code_id, source_dir)
    n = build_configs(
        map_generator,
        size_start=size_start,
        size_end=size_end,
        size_step=size_step,
        num_map_seeds=num_map_seeds,
        num_scenario_seeds=num_scenario_seeds,
        num_agents_list=num_agents_list,
    )

    env_name = "CustomMapEnvironment"
    ToolboxRegistry.register_env(env_name, create_custom_map_eval_env, CustomMapEnvironment)
    ToolboxRegistry.register_algorithm("LC-MAPF", LCMAPFInference, LCMAPFInferenceConfig)

    base = Path(eval_root)
    if prefix:
        base = base / prefix

    eval_dir = base
    eval_dir.mkdir(parents=True, exist_ok=True)

    anim_dir = eval_dir / "animations"

    evaluation_config = {
        "environment": {
            "name": env_name,
            "config_index": {"grid_search": list(range(n))},
            # with_animation=False so toolbox evaluator does not call env.save_animation() -> renders/LC-MAPF
            "with_animation": False,
            "animation_dir": str(anim_dir),
            "on_target": DEFAULT_ON_TARGET,
            "max_episode_steps": DEFAULT_MAX_EPISODE_STEPS,
            "observation_type": DEFAULT_OBSERVATION_TYPE,
            "collision_system": DEFAULT_COLLISION_SYSTEM,
        },
        "algorithms": {
            "LC-MAPF": {
                "name": "LC-MAPF",
                "parallel_backend": "balanced_dask",
                "num_process": 4,
                "path_to_weights": weights_path,
                "use_cs_pibt": use_cs_pibt,
            }
        },
        "results_views": {
            "TabularView1": {"type": "tabular", "drop_keys": ["seed", "config_index"], "print_results": True},
            "CustomMaps-CSR": {
                "type": "plot",
                "x": "config_index",
                "y": "CSR",
                "width": 3.0,
                "height": 2.5,
                "line_width": 2,
                "legend_font_size": 8,
                "font_size": 8,
                "name": "Custom maps CSR",
                "show_mean_line": True,  # Draw horizontal line at mean value
            },
            "CustomMaps-ISR": {
                "type": "plot",
                "x": "config_index",
                "y": "ISR",
                "width": 3.0,
                "height": 2.5,
                "line_width": 2,
                "legend_font_size": 8,
                "font_size": 8,
                "name": "Custom maps ISR",
                "show_mean_line": True,  # Draw horizontal line at mean value
            },
            "CustomMaps-SoC": {
                "type": "plot",
                "x": "config_index",
                "y": "SoC",
                "width": 3.0,
                "height": 2.5,
                "line_width": 2,
                "legend_font_size": 8,
                "font_size": 8,
                "name": "Custom maps SoC",
                "show_mean_line": True,  # Draw horizontal line at mean value
            },
        },
    }

    for _name, algo_cfg in evaluation_config["algorithms"].items():
        ToolboxRegistry.create_algorithm(algo_cfg["name"], **algo_cfg)

    evaluation(evaluation_config, eval_dir=eval_dir)
    print(f"Evaluation completed. Results: {eval_dir}, Animations: {anim_dir}, PDF reports: {eval_dir}/*.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LC-MAPF on custom map generator")
    parser.add_argument("--code_id", type=str, required=True, help="Path to folder containing custom_map.pickle")
    parser.add_argument("--weights_path", type=str, default="weights/LC-MAPF-3M.pt", help="Path to model weights")
    parser.add_argument("--size_start", type=int, default=24, help="Size range start (inclusive)")
    parser.add_argument("--size_end", type=int, default=33, help="Size range end (exclusive)")
    parser.add_argument("--size_step", type=int, default=2, help="Size step")
    parser.add_argument("--num_map_seeds", type=int, default=4, help="Number of map seeds")
    parser.add_argument("--num_scenario_seeds", type=int, default=2, help="Number of scenario seeds")
    parser.add_argument("--num_agents", type=int, nargs="+", default=[32], help="List of agent counts")
    parser.add_argument("--prefix", type=str, default="", help="Prefix for eval_dir: results go to <eval_root>/<prefix>/custom_maps_...")
    parser.add_argument("--eval_root", type=str, default="eval_results", help="Root directory for evaluation results.")
    parser.add_argument("--source_dir", type=str, default="../results", help="Directory containing the code_id folders")
    parser.add_argument("--use_cs_pibt", type=str_to_bool, default=True, help="Enable CS-PIBT collision shielding (e.g. --use_cs_pibt=False).")
    args = parser.parse_args()

    main(
        code_id=args.code_id,
        weights_path=args.weights_path,
        size_start=args.size_start,
        size_end=args.size_end,
        size_step=args.size_step,
        num_map_seeds=args.num_map_seeds,
        num_scenario_seeds=args.num_scenario_seeds,
        num_agents_list=args.num_agents,
        prefix=args.prefix,
        eval_root=args.eval_root,
        source_dir=args.source_dir,
        use_cs_pibt=args.use_cs_pibt,
    )
