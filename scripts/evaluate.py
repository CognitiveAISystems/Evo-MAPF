#!/usr/bin/env python3
"""Evaluate Evo-MAPF or supplied LC-MAPF checkpoints on paired LaCAM3 scenarios."""
from __future__ import annotations

import argparse
import csv
import ctypes
import itertools
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
from pogema import GridConfig
from pogema_toolbox.run_episode import run_episode

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = Path(__file__).resolve().parent / "benchmark"
sys.path.insert(0, str(ROOT / "LC-MAPF"))
sys.path.insert(0, str(BENCHMARK))

from lc_mapf.inference import LCMAPFInference, LCMAPFInferenceConfig, create_eval_env
from metrics import path_to_actions, summarize_trajectory, validate_joint_path
from scenarios import (
    DEPENDENCIES, generate_map, ordered_min_dist_pairs, ordered_pogema_pairs,
    parse_movingai_map, scenario_seeds,
)


def scenarios(suite: str):
    """Use the submitted map recipes, placements, scenario seeds and horizons."""
    if suite == "smoke":
        import importlib.util
        path = ROOT / "problems/evomapf/initial_programs/random_generator.py"
        spec = importlib.util.spec_from_file_location("smoke_generator", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        generate = module.entrypoint()
        for index in range(2):
            text = generate(42 + index, width=16, height=16)
            grid = [[int(cell == "#") for cell in line] for line in text.splitlines()]
            starts, goals = ordered_pogema_pairs(grid, 42 + index, 4, 64)
            yield dict(family="smoke", agent_count=4, scenario_index=index,
                       scenario_seed=42 + index, map_grid=grid,
                       starts=starts, goals=goals, step_limit=64)
        return

    protocol = json.loads((BENCHMARK / "configs/protocol.json").read_text())
    points = json.loads((BENCHMARK / "configs/paper_points.json").read_text())
    calibration = json.loads((BENCHMARK / "configs/calibration.json").read_text())
    ost = parse_movingai_map(BENCHMARK / protocol["families"]["ost003d"]["map_path"])
    seeds = scenario_seeds(protocol)
    for family, schedule in points["families"].items():
        cfg = protocol["families"][family]
        samples = []
        # Placement uses the original maximum population before taking prefixes.
        for index in range(*points["selected_indices"]):
            seed = seeds[index]
            grid, _ = generate_map(family, cfg, seed, calibration, ost)
            requested = max(cfg["extension_agents"])
            if cfg["min_dist"] is None:
                starts, goals = ordered_pogema_pairs(grid, seed, requested, cfg["step_limit"])
            else:
                starts, goals = ordered_min_dist_pairs(grid, seed, requested, cfg["min_dist"])
            samples.append((index, seed, grid, starts, goals))
        for point in schedule["points"]:
            count = point["num_agents"]
            for index, seed, grid, starts, goals in samples:
                if len(starts) < count:
                    raise ValueError(f"Insufficient placement capacity: {family}, seed {index}")
                yield dict(family=family, agent_count=count, scenario_index=index,
                           scenario_seed=seed, map_grid=grid, starts=starts[:count],
                           goals=goals[:count], step_limit=point["episode_limit"])


def reference(row, library, seconds):
    """Use the pinned paper reference solver, seed zero and common horizon."""
    grid = row["map_grid"]
    height, width = len(grid), len(grid[0])
    map_text = f"type octile\nheight {height}\nwidth {width}\nmap\n"
    map_text += "\n".join("".join("@" if cell else "." for cell in line) for line in grid)
    scene = ["version 1"]
    for index, (start, goal) in enumerate(zip(row["starts"], row["goals"])):
        scene.append(f"{index}\ttmp.map\t{height}\t{width}\t"
                     f"{start[1]}\t{start[0]}\t{goal[1]}\t{goal[0]}\t1")
    raw = library.run_lacam(map_text.encode(), ("\n".join(scene) + "\n").encode(),
                            row["agent_count"], seconds)
    if raw is None:
        raise RuntimeError("LaCAM3 returned no result")
    text = raw.decode()
    if text == "ERROR_EMPTY":
        return dict(CSR=0.0, ISR=None, SoC=None, makespan=None)
    if text.startswith("ERROR"):
        raise RuntimeError(f"LaCAM3: {text}")
    path = [[[int(value) for value in item.split(",")][::-1]
             for item in line.split("|") if item] for line in text.strip().splitlines()]
    validate_joint_path(grid, row["starts"], row["goals"], path)
    actions = path_to_actions(path)
    summary = summarize_trajectory(path, actions, row["goals"], row["step_limit"])
    complete = summary["success"] and len(actions) <= row["step_limit"]
    return dict(CSR=float(complete), ISR=summary["individual_success_rate"],
                SoC=summary["soc_hmagat"] if complete else None, makespan=summary["makespan"])


def evaluate_policy(row, algorithm):
    config = GridConfig(
        map=row["map_grid"], agents_xy=row["starts"], targets_xy=row["goals"],
        num_agents=row["agent_count"], seed=row["scenario_seed"],
        max_episode_steps=row["step_limit"], obs_radius=5,
        observation_type="MAPF", collision_system="soft", on_target="nothing",
    )
    env = create_eval_env(config)
    try:
        with torch.inference_mode():
            return run_episode(env, algorithm)
    finally:
        env.close()
        algorithm.reset_states()


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["method"], row["family"], row["agents"])].append(row)
    points = []
    for (method, family, agents), rows in sorted(groups.items()):
        ratios = [row["relative_soc"] for row in rows if row["relative_soc"] is not None]
        costs = [row["SoC"] for row in rows if row["SoC"] is not None]
        collisions = [row["collision_proposals"] for row in rows
                      if row["collision_proposals"] is not None]
        points.append(dict(
            method=method, family=family, agents=agents, episodes=len(rows),
            csr=float(np.mean([row["CSR"] for row in rows])),
            mean_soc=float(np.mean(costs)) if costs else None,
            joint_successes=len(ratios),
            relative_soc=float(np.mean(ratios)) if ratios else None,
            # The paper uses >=1 for displayed points, >=16 for aggregates.
            relative_soc_aggregate=float(np.mean(ratios)) if len(ratios) >= 16 else None,
            collision_proposals=float(np.mean(collisions)) if collisions else None,
        ))
    return points


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("smoke", "paper"), default="smoke")
    parser.add_argument("--checkpoint", type=Path, action="append",
                        help="Repeat for multiple policies; defaults to weights/evomapf.pt.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N scenarios.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu for the small smoke evaluation.")
    checkpoints = args.checkpoint or [ROOT / "weights/evomapf.pt"]
    for path in checkpoints:
        if not path.is_file():
            parser.error(f"Missing checkpoint: {path}. See the checkpoint instructions in README.md.")
    methods = [path.stem for path in checkpoints]
    if len(methods) != len(set(methods)) or "LaCAM3" in methods:
        parser.error("Checkpoint filenames must have distinct stems, excluding LaCAM3")
    library_path = DEPENDENCIES / "liblacam.so"
    if not library_path.is_file() or (
        args.suite == "paper" and not (DEPENDENCIES / "grid_config_generator.py").is_file()
    ):
        parser.error("Missing evaluation dependencies. Run: bash scripts/build_lacam.sh")
    output = args.output or ROOT / "outputs" / f"{args.suite}-{datetime.now():%Y%m%d-%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    library = ctypes.CDLL(str(library_path))
    library.run_lacam.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_float]
    library.run_lacam.restype = ctypes.c_char_p
    torch.set_num_threads(1)
    policies = [(path.stem, LCMAPFInference(LCMAPFInferenceConfig(
        path_to_weights=str(path), device=args.device, use_cs_pibt=False,
    ))) for path in checkpoints]
    rows = []
    selected = itertools.islice(scenarios(args.suite), args.limit)
    for index, scenario in enumerate(selected, 1):
        expert = reference(scenario, library, 30.0 if args.suite == "paper" else 1.0)
        evaluations = [("LaCAM3", expert)]
        evaluations.extend((name, evaluate_policy(scenario, policy)) for name, policy in policies)
        for name, metrics in evaluations:
            ratio = None
            if name != "LaCAM3" and metrics["CSR"] == 1 and expert["CSR"] == 1 and expert["SoC"] > 0:
                ratio = float(metrics["SoC"]) / expert["SoC"]
            collisions = None if name == "LaCAM3" else (
                metrics["a_collisions"] + metrics["o_collisions"])
            rows.append(dict(
                method=name, family=scenario["family"], agents=scenario["agent_count"],
                scenario=scenario["scenario_index"], horizon=scenario["step_limit"],
                CSR=float(metrics["CSR"]), ISR=metrics["ISR"], SoC=metrics["SoC"],
                relative_soc=ratio, collision_proposals=collisions,
            ))
        print(f'{index}: {scenario["family"]}, {scenario["agent_count"]} agents', flush=True)
    write_csv(output / "episodes.csv", rows)
    points = summarize(rows)
    write_csv(output / "summary.csv", points)
    print(json.dumps(points, indent=2))
    print(f"Saved evaluation to {output}")


if __name__ == "__main__":
    main()
