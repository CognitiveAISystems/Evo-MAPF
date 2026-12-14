import argparse
from pathlib import Path
from typing import Dict

from pogema_toolbox.generators.warehouse_generator import (
    WarehouseConfig,
    generate_wfi_warehouse,
)
import yaml


def get_presets() -> Dict[str, WarehouseConfig]:
    """
    Define a small, diverse set of warehouse layouts.

    Names are stable and will be used as map_name keys in maps.yaml.
    """
    # These presets are deliberately large so there are plenty of free
    # cells for up to 256 agents on each layout.
    bg = 1
    hg = 1
    presets = {}
    for w in [8, 12, 16]:
    # for w in [8, ]:
        for h in [1, ]:
            for (r, c) in [(6, 4), (7, 4), (6, 5), (7, 5)]:
            # for (r, c) in [(6, 4), ]:
                for vg in [2, 3]:
                    if (r, c) == (6, 4) and w == 8 and vg == 2:
                        continue
                    preset_name = f"warehouse_w{w}_h{h}_r{r}_c{c}_bg{bg}_hg{hg}_vg{vg}"
                    presets[preset_name] = WarehouseConfig(
                        wall_width=w,
                        wall_height=h,
                        walls_in_row=c,
                        walls_rows=r,
                        bottom_gap=bg,
                        horizontal_gap=hg,
                        vertical_gap=vg,
                    )
    return presets


class LiteralDumper(yaml.SafeDumper):
    """
    YAML dumper that uses literal style for multi-line strings.
    """


def _literal_representer(dumper: yaml.Dumper, data: str):
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


LiteralDumper.add_representer(str, _literal_representer)


def generate_maps() -> Dict[str, str]:
    presets = get_presets()
    maps: Dict[str, str] = {}
    for name, cfg in presets.items():
        grid_str = generate_wfi_warehouse(cfg)
        maps[name] = grid_str
    return maps


def write_maps_yaml(maps: Dict[str, str], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    maps_path = output_dir / "maps.yaml"
    with maps_path.open("w", encoding="utf-8") as f:
        yaml.dump(
            maps,
            f,
            Dumper=LiteralDumper,
            sort_keys=True,
            allow_unicode=True,
        )
    return maps_path


def build_eval_config(maps: Dict[str, str], folder_name: str) -> Dict:
    map_names = sorted(maps.keys())

    eval_config = {
        "environment": {
            "name": "Environment",
            "with_animation": False,
            "on_target": "nothing",
            "max_episode_steps": 512,
            "observation_type": "MAPF",
            "collision_system": "soft",
            "seed": 0,
            "num_agents": {
                "grid_search": [64, 128, 192, 256],
            },
            "map_name": {
                "grid_search": map_names,
            },
        },
        "algorithms": {
            "LC-MAPF": {
                "name": "LC-MAPF",
                "parallel_backend": "balanced_dask",
                "num_process": 4,
                # benchmark.py will override this path with a global argument anyway
                "path_to_weights": "weights/ckpt.pt",
            }
        },
        "results_views": {
            "TabularView1": {
                "type": "tabular",
                "drop_keys": ["seed", "map_name"],
                "print_results": True,
            },
            f"{folder_name}-mapf-soc": {
                "type": "plot",
                "x": "num_agents",
                "y": "SoC",
                "width": 3,
                "height": 2.5,
                "line_width": 2,
                "use_log_scale_x": False,
                "legend_font_size": 8,
                "font_size": 8,
                "name": "Warehouse",
                "ticks": [64, 128, 192, 256],
            },
            f"{folder_name}-mapf-csr": {
                "type": "plot",
                "x": "num_agents",
                "y": "CSR",
                "width": 3,
                "height": 2.5,
                "line_width": 2,
                "use_log_scale_x": False,
                "legend_font_size": 8,
                "font_size": 8,
                "name": "Warehouse",
                "ticks": [64, 128, 192, 256],
            },
        },
    }

    return eval_config


def write_eval_yaml(eval_config: Dict, output_dir: Path, folder_name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = output_dir / f"{folder_name}.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(eval_config, f, sort_keys=False, allow_unicode=True)
    return cfg_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate warehouse maps and eval config for LC-MAPF benchmarks."
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        default="eval_configs/07-warehouse",
        help="Output folder for maps.yaml and eval config.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_folder)
    folder_name = output_dir.name

    maps = generate_maps()
    write_maps_yaml(maps, output_dir)

    eval_config = build_eval_config(maps, folder_name=folder_name)
    write_eval_yaml(eval_config, output_dir, folder_name=folder_name)


if __name__ == "__main__":
    main()
