"""Warehouse / shelf-row layout generators.

Extracted from _build_warehouse (23 programs) and _build_dense_warehouse (19 programs).
"""

from __future__ import annotations

import numpy as np

from map_generator_tools.grid_utils import DIRS4


def build_warehouse(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    shelf_width: int | None = None,
    aisle_width: int = 1,
    horizontal: bool | None = None,
    gap_interval_range: tuple[int, int] = (4, 8),
    num_cross_aisles_range: tuple[int, int] = (2, 5),
) -> None:
    """Build a warehouse layout with parallel shelf rows and narrow aisles.

    Creates alternating shelf rows and 1-cell aisles, with periodic gaps
    in the shelves and perpendicular cross-aisles.

    Args:
        grid: 2-D numpy array (modified in-place, should start as all walls).
        rng: Numpy random generator.
        shelf_width: Width of shelf rows (default: random 2–3).
        aisle_width: Width of aisles between shelves.
        horizontal: If True, shelves run horizontally. If None, random.
        gap_interval_range: (min, max) cells between gaps punched in shelves.
        num_cross_aisles_range: (min, max) perpendicular aisles to carve.
    """
    height, width = grid.shape

    # Set borders
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1

    if shelf_width is None:
        shelf_width = int(rng.integers(2, 4))
    if horizontal is None:
        horizontal = rng.random() < 0.5

    period = shelf_width + aisle_width

    if horizontal:
        y = 2
        while y < height - 2:
            is_shelf = ((y - 2) % period) < shelf_width
            if is_shelf:
                for x in range(2, width - 2):
                    grid[y, x] = 1
                # Punch gaps
                gap_interval = int(rng.integers(*gap_interval_range))
                for x in range(2, width - 2, gap_interval):
                    grid[y, x] = 0
            else:
                for x in range(1, width - 1):
                    grid[y, x] = 0
            y += 1
        # Cross aisles
        num_cross = int(rng.integers(*num_cross_aisles_range))
        for _ in range(num_cross):
            cx = int(rng.integers(3, max(4, width - 3)))
            for y in range(1, height - 1):
                grid[y, cx] = 0
    else:
        x = 2
        while x < width - 2:
            is_shelf = ((x - 2) % period) < shelf_width
            if is_shelf:
                for y in range(2, height - 2):
                    grid[y, x] = 1
                gap_interval = int(rng.integers(*gap_interval_range))
                for y in range(2, height - 2, gap_interval):
                    grid[y, x] = 0
            else:
                for y in range(1, height - 1):
                    grid[y, x] = 0
            x += 1
        num_cross = int(rng.integers(*num_cross_aisles_range))
        for _ in range(num_cross):
            cy = int(rng.integers(3, max(4, height - 3)))
            for x in range(1, width - 1):
                grid[cy, x] = 0


def build_dense_warehouse(
    grid: np.ndarray,
    rng: np.random.Generator,
    seed: int,
    *,
    shelf_thickness: int | None = None,
    aisle_width: int = 1,
    gap_frequency: int | None = None,
    pillar_prob: float = 0.12,
) -> None:
    """Build a dense warehouse with thick shelves, few aisles, and sparse gaps.

    Starts by clearing the interior, then places thick horizontal shelf rows
    with few vertical aisles and sparse gaps. Optionally adds random pillar
    obstacles in the aisles.

    Args:
        grid: 2-D numpy array (modified in-place).
        rng: Numpy random generator.
        seed: Seed value (used for deterministic variation of shelf params).
        shelf_thickness: Thickness of shelf rows (default: 2 + seed%2).
        aisle_width: Width of aisles between shelves.
        gap_frequency: Gap interval in shelves (default: 5 + seed%3).
        pillar_prob: Probability of adding a pillar in an aisle cell.
    """
    height, width = grid.shape

    # Clear interior
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            grid[y, x] = 0

    if shelf_thickness is None:
        shelf_thickness = 2 + seed % 2
    if gap_frequency is None:
        gap_frequency = 5 + seed % 3

    shelf_spacing = shelf_thickness + aisle_width
    y = 2
    shelf_rows: list[int] = []
    while y < height - 3:
        shelf_rows.append(y)
        for sy in range(shelf_thickness):
            if y + sy < height - 1:
                for x in range(1, width - 1):
                    grid[y + sy, x] = 1
        y += shelf_spacing

    # Vertical aisles
    num_aisles = max(2, width // (7 + seed % 3))
    aisle_positions = sorted(
        rng.choice(range(2, width - 2), size=min(num_aisles, width - 4), replace=False)
    )
    for ax in aisle_positions:
        for y in range(1, height - 1):
            grid[y, ax] = 0

    # Sparse gaps in shelves
    for sy in shelf_rows:
        num_gaps = max(1, (width - 4) // gap_frequency)
        gap_positions = rng.choice(
            range(2, width - 2), size=min(num_gaps, width - 4), replace=False
        )
        for gx in gap_positions:
            for st in range(shelf_thickness):
                if sy + st < height:
                    grid[sy + st, gx] = 0

    # Pillar obstacles in aisles
    if pillar_prob > 0:
        for y in range(2, height - 2):
            for x in range(2, width - 2):
                if grid[y, x] == 0 and rng.random() < pillar_prob:
                    adj_free = 0
                    for dy, dx in DIRS4:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                            adj_free += 1
                    if adj_free >= 3:
                        grid[y, x] = 1
