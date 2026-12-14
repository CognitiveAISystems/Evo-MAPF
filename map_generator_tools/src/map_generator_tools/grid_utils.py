"""Grid-level utilities: creation, conversion, neighbor counting, borders."""

from __future__ import annotations

import numpy as np

# Canonical 4-directional offsets (dy, dx)
DIRS4: list[tuple[int, int]] = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def create_grid(height: int, width: int, *, fill: int = 1, dtype=np.int8) -> np.ndarray:
    """Create a height×width grid filled with *fill* (default: all walls).

    Args:
        height: Number of rows.
        width: Number of columns.
        fill: Fill value (1 = wall, 0 = free).
        dtype: Numpy dtype for the grid.

    Returns:
        2-D numpy array of shape (height, width).
    """
    return np.full((height, width), fill, dtype=dtype)


def grid_to_string(
    grid: np.ndarray,
    *,
    wall: int = 1,
    wall_char: str = "#",
    free_char: str = ".",
) -> str:
    """Convert a numpy grid to a newline-separated map string.

    Args:
        grid: 2-D numpy array.
        wall: Value that represents a wall cell.
        wall_char: Character for wall cells.
        free_char: Character for free cells.

    Returns:
        Multi-line string suitable for POGEMA.
    """
    return "\n".join(
        "".join(wall_char if v == wall else free_char for v in row)
        for row in grid
    )


def set_borders(grid: np.ndarray, value: int = 1) -> None:
    """Set the outermost row/column of *grid* to *value* (in-place).

    Args:
        grid: 2-D numpy array.
        value: Value to write on the border cells.
    """
    grid[0, :] = value
    grid[-1, :] = value
    grid[:, 0] = value
    grid[:, -1] = value


def count_free_neighbors(grid: np.ndarray, y: int, x: int) -> int:
    """Count how many of the 4 cardinal neighbors of (y, x) are free (== 0).

    Args:
        grid: 2-D numpy array.
        y: Row index.
        x: Column index.

    Returns:
        Integer in [0, 4].
    """
    height, width = grid.shape
    count = 0
    for dy, dx in DIRS4:
        ny, nx = y + dy, x + dx
        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
            count += 1
    return count
