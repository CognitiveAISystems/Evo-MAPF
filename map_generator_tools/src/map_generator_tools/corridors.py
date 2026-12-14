"""Corridor carving utilities: L-shaped, winding, and straight-line corridors.

These are the most commonly used building blocks for connecting rooms/regions.
"""

from __future__ import annotations

import numpy as np


def carve_l_corridor(
    grid: np.ndarray,
    y1: int,
    x1: int,
    y2: int,
    x2: int,
) -> list[tuple[int, int]]:
    """Carve an L-shaped 1-wide corridor from (y1, x1) to (y2, x2).

    Moves horizontally first, then vertically. All carved cells are set to 0.

    Args:
        grid: 2-D numpy array (modified in-place).
        y1, x1: Start position.
        y2, x2: End position.

    Returns:
        List of (y, x) tuples of all carved cells.
    """
    height, width = grid.shape
    cells: list[tuple[int, int]] = []
    cy, cx = y1, x1

    # Horizontal leg
    while cx != x2:
        if 0 <= cy < height and 0 <= cx < width:
            grid[cy, cx] = 0
            cells.append((cy, cx))
        cx += 1 if x2 > cx else -1

    # Vertical leg
    while cy != y2:
        if 0 <= cy < height and 0 <= cx < width:
            grid[cy, cx] = 0
            cells.append((cy, cx))
        cy += 1 if y2 > cy else -1

    # Final cell
    if 0 <= cy < height and 0 <= cx < width:
        grid[cy, cx] = 0
        cells.append((cy, cx))

    return cells


def carve_winding_corridor(
    grid: np.ndarray,
    y1: int,
    x1: int,
    y2: int,
    x2: int,
    rng: np.random.Generator,
    *,
    num_segments: int | None = None,
    jog_range: tuple[int, int] = (2, 6),
) -> list[tuple[int, int]]:
    """Carve a winding 1-wide corridor with multiple direction changes.

    Breaks the path into *num_segments* sub-segments with perpendicular jogs
    at each waypoint, then carves L-shaped corridors between consecutive
    waypoints.

    Args:
        grid: 2-D numpy array (modified in-place).
        y1, x1: Start position.
        y2, x2: End position.
        rng: Numpy random generator.
        num_segments: Number of segments (default: random 3–4).
        jog_range: (min, max) magnitude of perpendicular jogs.

    Returns:
        List of (y, x) tuples of all carved cells.
    """
    height, width = grid.shape
    if num_segments is None:
        num_segments = int(rng.integers(3, 5))

    points: list[tuple[int, int]] = [(x1, y1)]
    for s in range(1, num_segments):
        frac = s / num_segments
        mid_x = int(x1 + (x2 - x1) * frac)
        mid_y = int(y1 + (y2 - y1) * frac)
        # Perpendicular jog
        jog = int(rng.integers(jog_range[0], jog_range[1])) * (
            1 if rng.random() < 0.5 else -1
        )
        if s % 2 == 0:
            mid_x = max(1, min(width - 2, mid_x + jog))
        else:
            mid_y = max(1, min(height - 2, mid_y + jog))
        points.append((mid_x, mid_y))
    points.append((x2, y2))

    cells: list[tuple[int, int]] = []
    for i in range(len(points) - 1):
        px1, py1 = points[i]
        px2, py2 = points[i + 1]
        cells += carve_l_corridor(grid, py1, px1, py2, px2)
    return cells


def carve_straight_line(
    grid: np.ndarray,
    y: int,
    x: int,
    dy: int,
    dx: int,
    length: int,
) -> list[tuple[int, int]]:
    """Carve a straight 1-wide line starting at (y, x) in direction (dy, dx).

    Args:
        grid: 2-D numpy array (modified in-place).
        y, x: Start position.
        dy, dx: Direction. Exactly one of dy, dx should be ±1.
        length: Number of cells to carve (including the start cell).

    Returns:
        List of (y, x) tuples of all carved cells.
    """
    height, width = grid.shape
    cells: list[tuple[int, int]] = []
    for _ in range(length):
        if 0 <= y < height and 0 <= x < width:
            grid[y, x] = 0
            cells.append((y, x))
        y += dy
        x += dx
    return cells
