#!/usr/bin/env python3
"""Compile deterministic H-MAGAT-derived source scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from pogema import GridConfig, pogema_v0

DEPENDENCIES = Path(__file__).resolve().parent / ".deps"
sys.path.insert(0, str(DEPENDENCIES))

def normalize_grid(grid):
    return [[int(cell) for cell in row] for row in grid]



def scenario_seeds(protocol: dict[str, Any]) -> list[int]:
    cfg = protocol["seed_generation"]
    rng = np.random.default_rng(cfg["seed"])
    return [int(v) for v in rng.integers(cfg["upper_exclusive"], size=cfg["count"])]


def parse_movingai_map(path: Path) -> list[list[int]]:
    lines = path.read_text(encoding="ascii").splitlines()
    try:
        start = lines.index("map") + 1
    except ValueError as exc:
        raise ValueError(f"Missing map marker in {path}") from exc
    header = {line.split()[0]: line.split()[1] for line in lines[:start - 1] if len(line.split()) == 2}
    height, width = int(header["height"]), int(header["width"])
    rows = lines[start:start + height]
    if len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError(f"Invalid MovingAI dimensions in {path}")
    return [[1 if cell in "@TO" else 0 for cell in row] for row in rows]


def generate_map(family: str, cfg: dict[str, Any], seed: int, calibration: dict[str, Any], ost_grid: list[list[int]]) -> tuple[list[list[int]], dict[str, Any]]:
    from grid_config_generator import (
        MazeRangeSettings,
        RoomRangeSettings,
        generate_maze,
        generate_room,
        generate_warehouse,
    )

    if cfg["generator"] == "hmagat_maze":
        selected = calibration["selections"][family]
        setting = MazeRangeSettings(
            size_min=cfg["size"][0],
            size_max=cfg["size"][0],
            obstacle_density_min=selected["density_min"],
            obstacle_density_max=selected["density_max"],
            wall_components_min=cfg["wall_components"][0],
            wall_components_max=cfg["wall_components"][1],
            go_straight_min=cfg["go_straight"][0],
            go_straight_max=cfg["go_straight"][1],
        ).sample(seed=seed)
        grid = generate_maze(**setting).tolist()
        args = setting
    elif cfg["generator"] == "hmagat_room":
        if family == "empty_room":
            density_min, density_max = cfg["density_params"]
        else:
            selected = calibration["selections"][family]
            density_min, density_max = selected["density_min"], selected["density_max"]
        setting = RoomRangeSettings(
            room_width_min=cfg["room_width"],
            room_width_max=cfg["room_width"],
            room_height_min=cfg["room_height"],
            room_height_max=cfg["room_height"],
            num_rows_min=cfg["num_rows"],
            num_rows_max=cfg["num_rows"],
            num_cols_min=cfg["num_cols"],
            num_cols_max=cfg["num_cols"],
            obstacle_density_min=density_min,
            obstacle_density_max=density_max,
            uniform=True,
            only_centre_obstacles=cfg["only_centre_obstacles"],
        ).sample(seed=seed)
        grid = generate_room(**setting).tolist()
        args = setting
    elif cfg["generator"] == "hmagat_warehouse":
        args = {
            "width": cfg["size"][1],
            "height": cfg["size"][0],
            "num_wall_rows": cfg["num_wall_rows"],
            "num_wall_cols": cfg["num_wall_cols"],
            "wall_width": cfg["wall_width"],
            "wall_height": cfg["wall_height"],
            "side_pad": cfg["side_pad"],
            "horizontal_gap": cfg["horizontal_gap"],
            "vertical_gap": cfg["vertical_gap"],
            "block_extra_space": cfg["block_extra_space"],
            "seed": seed,
        }
        grid = generate_warehouse(**args).tolist()
    elif cfg["generator"] == "movingai_pogema13":
        grid = ost_grid
        args = {"map_path": cfg["map_path"], "placement": "pogema-1.3", "min_dist": None}
    else:
        raise ValueError(f"Unknown generator for {family}")
    normalized = normalize_grid(grid)
    if [len(normalized), len(normalized[0])] != cfg["size"]:
        raise ValueError(f"{family} generated wrong dimensions")
    return normalized, args


def ordered_min_dist_pairs(grid: list[list[int]], seed: int, requested: int, min_dist: int, attempts: int = 5) -> tuple[list[list[int]], list[list[int]]]:
    from grid_config_generator import generate_start_target_pairs

    obstacles = np.asarray(grid, dtype=int)
    possible = generate_start_target_pairs(
        obstacles=obstacles,
        map_h=obstacles.shape[0],
        map_w=obstacles.shape[1],
        min_dist=min_dist,
        max_dist=None,
    )
    rng = np.random.default_rng(seed)
    best_starts: list[list[int]] = []
    best_goals: list[list[int]] = []
    for _ in range(attempts):
        possible = rng.permutation(possible, axis=0)
        starts: list[list[int]] = []
        goals: list[list[int]] = []
        used_starts: set[tuple[int, int]] = set()
        used_goals: set[tuple[int, int]] = set()
        for sx, sy, gx, gy in possible:
            start = (int(sx), int(sy))
            goal = (int(gx), int(gy))
            if start in used_starts or goal in used_goals:
                continue
            used_starts.add(start)
            used_goals.add(goal)
            starts.append(list(start))
            goals.append(list(goal))
            if len(starts) == requested:
                return starts, goals
        if len(starts) > len(best_starts):
            best_starts, best_goals = starts, goals
    return best_starts, best_goals


def ordered_pogema_pairs(grid: list[list[int]], seed: int, requested: int, step_limit: int) -> tuple[list[list[int]], list[list[int]]]:
    config = GridConfig(
        num_agents=requested,
        map=grid,
        seed=seed,
        max_episode_steps=step_limit,
        obs_radius=5,
        observation_type="MAPF",
        collision_system="soft",
        on_target="nothing",
    )
    env = pogema_v0(config)
    env.reset()
    starts = [[int(v) for v in point] for point in env.unwrapped.grid.get_agents_xy(ignore_borders=True)]
    goals = [[int(v) for v in point] for point in env.unwrapped.grid.get_targets_xy(ignore_borders=True)]
    env.close()
    return starts, goals
