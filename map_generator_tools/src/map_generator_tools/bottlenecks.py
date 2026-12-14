"""Bottleneck injection and corridor narrowing.

Patterns extracted from _add_bottlenecks (33 programs), _add_aggressive_bottlenecks (17),
_narrow_corridors (5), and add_corridor_obstacles (inline in many).
"""

from __future__ import annotations

import numpy as np

from map_generator_tools.grid_utils import DIRS4


def add_bottlenecks(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    prob_crossroad: float = 0.25,
    prob_junction: float = 0.12,
) -> None:
    """Add bottleneck obstacles at T-junctions and crossroads.

    Scans for free cells with 3+ free neighbors and probabilistically blocks
    one adjacent free cell, creating a narrowing. Verifies that the blocked
    cell retains at least 1 other free neighbor to avoid dead-end creation.

    Args:
        grid: 2-D numpy array (modified in-place).
        rng: Numpy random generator.
        prob_crossroad: Probability of blocking at 4-way crossroads.
        prob_junction: Probability of blocking at T-junctions (3-way).
    """
    height, width = grid.shape

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if grid[y, x] != 0:
                continue

            # Count free neighbors and collect positions
            neighbors: list[tuple[int, int]] = []
            for dy, dx in DIRS4:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                    neighbors.append((ny, nx))

            total_free = len(neighbors)
            prob = 0.0
            if total_free == 4:
                prob = prob_crossroad
            elif total_free == 3:
                prob = prob_junction

            if prob > 0 and rng.random() < prob and neighbors:
                idx = int(rng.integers(0, len(neighbors)))
                by, bx = neighbors[idx]
                # Verify blocking won't isolate the target
                target_adj = 0
                for ddy, ddx in DIRS4:
                    nny, nnx = by + ddy, bx + ddx
                    if (
                        0 <= nny < height
                        and 0 <= nnx < width
                        and grid[nny, nnx] == 0
                        and (nny, nnx) != (y, x)
                    ):
                        target_adj += 1
                if target_adj >= 1:
                    grid[by, bx] = 1


def add_corridor_obstacles(
    grid: np.ndarray,
    corridor_cells: list[tuple[int, int]],
    rng: np.random.Generator,
    *,
    ratio: float = 0.3,
    min_adj_free: int = 2,
) -> None:
    """Place obstacle walls adjacent to corridor cells to create bottlenecks.

    For each selected corridor cell, finds a random free neighbor and places
    a wall there (if it has enough other free neighbors to remain passable).

    Args:
        grid: 2-D numpy array (modified in-place).
        corridor_cells: List of (y, x) tuples of corridor positions.
        rng: Numpy random generator.
        ratio: Fraction of corridor cells to attempt blocking near.
        min_adj_free: Minimum free neighbors the target must retain.
    """
    if len(corridor_cells) < 5:
        return

    height, width = grid.shape
    num_obstacles = int(len(corridor_cells) * ratio)
    indices = rng.choice(
        len(corridor_cells),
        size=min(num_obstacles, len(corridor_cells)),
        replace=False,
    )

    for idx in indices:
        cor_y, cor_x = corridor_cells[idx]
        offsets = list(DIRS4)
        rng.shuffle(offsets)
        for dy, dx in offsets:
            obs_y, obs_x = cor_y + dy, cor_x + dx
            if (
                1 <= obs_x < width - 1
                and 1 <= obs_y < height - 1
                and grid[obs_y, obs_x] == 0
            ):
                adj_free = 0
                for ddy, ddx in DIRS4:
                    ny, nx = obs_y + ddy, obs_x + ddx
                    if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                        adj_free += 1
                if adj_free >= min_adj_free:
                    grid[obs_y, obs_x] = 1
                    break


def narrow_corridors(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    ratio: float = 0.12,
    min_adj_free: int = 3,
) -> None:
    """Find wide corridors (cells with 4 free neighbors) and narrow them.

    Identifies cells where all 4 cardinal neighbors are also free (indicating
    a wide passage) and converts a fraction of them to walls.

    Args:
        grid: 2-D numpy array (modified in-place).
        rng: Numpy random generator.
        ratio: Fraction of wide-corridor cells to block.
        min_adj_free: Minimum free neighbors required at blocking time.
    """
    height, width = grid.shape
    candidates: list[tuple[int, int]] = []

    for y in range(2, height - 2):
        for x in range(2, width - 2):
            if grid[y, x] == 0:
                if (
                    grid[y - 1, x] == 0
                    and grid[y + 1, x] == 0
                    and grid[y, x - 1] == 0
                    and grid[y, x + 1] == 0
                ):
                    candidates.append((y, x))

    num_narrow = int(len(candidates) * ratio)
    if candidates and num_narrow > 0:
        indices = rng.choice(
            len(candidates),
            size=min(num_narrow, len(candidates)),
            replace=False,
        )
        for idx in indices:
            y, x = candidates[idx]
            if grid[y, x] == 0:  # still free
                adj_free = 0
                for dy, dx in DIRS4:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                        adj_free += 1
                if adj_free >= min_adj_free:
                    grid[y, x] = 1
