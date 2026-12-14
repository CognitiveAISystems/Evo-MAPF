"""Obstacle density measurement and adjustment.

Extracted from _clamp_density (4 programs) and inline density patterns (68% of programs).
"""

from __future__ import annotations

import numpy as np

from map_generator_tools.grid_utils import DIRS4


def get_density(grid: np.ndarray) -> float:
    """Return the fraction of cells that are walls (value == 1).

    Args:
        grid: 2-D numpy array.

    Returns:
        Float in [0.0, 1.0].
    """
    total = grid.shape[0] * grid.shape[1]
    walls = int(np.sum(grid != 0))
    return walls / total if total > 0 else 0.0


def clamp_density(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    lo: float = 0.30,
    hi: float = 0.48,
    min_adj_free_for_add: int = 3,
) -> None:
    """Adjust obstacle density to fall within [lo, hi].

    If density is below *lo*, randomly adds obstacles on free cells that have
    enough free neighbors. If density is above *hi*, randomly removes walls.

    Args:
        grid: 2-D numpy array (modified in-place).
        rng: Numpy random generator.
        lo: Minimum desired wall density.
        hi: Maximum desired wall density.
        min_adj_free_for_add: When adding walls, only target cells with at
            least this many free neighbors (to avoid creating dead ends).
    """
    height, width = grid.shape
    total = height * width
    density = get_density(grid)

    if density < lo:
        deficit = int((lo - density) * total)
        free_cells = [
            (y, x)
            for y in range(1, height - 1)
            for x in range(1, width - 1)
            if grid[y, x] == 0
        ]
        if free_cells and deficit > 0:
            rng.shuffle(free_cells)
            added = 0
            for y, x in free_cells:
                if added >= deficit:
                    break
                adj_free = 0
                for dy, dx in DIRS4:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                        adj_free += 1
                if adj_free >= min_adj_free_for_add:
                    grid[y, x] = 1
                    added += 1

    elif density > hi:
        excess = int((density - hi) * total)
        wall_cells = [
            (y, x)
            for y in range(1, height - 1)
            for x in range(1, width - 1)
            if grid[y, x] == 1
        ]
        if wall_cells and excess > 0:
            rng.shuffle(wall_cells)
            for i in range(min(excess, len(wall_cells))):
                y, x = wall_cells[i]
                grid[y, x] = 0
