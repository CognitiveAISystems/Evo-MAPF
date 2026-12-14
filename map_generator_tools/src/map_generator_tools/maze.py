"""DFS backtracker maze generation.

Extracted from 17 programs (_build_tight_maze). Creates tight 1-cell-wide
corridors with configurable loop injection.
"""

from __future__ import annotations

import numpy as np


def build_dfs_maze(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    cell_size: int = 1,
    wall_size: int = 1,
    extra_loop_ratio: float = 0.05,
    max_extra_loop_ratio: float = 0.13,
) -> None:
    """Generate a DFS-backtracker maze on the grid.

    Creates a perfect maze (tree) and then adds a small percentage of extra
    connections to create loops (making the maze imperfect / more navigable).

    Args:
        grid: 2-D numpy array (modified in-place, should start as all walls).
        rng: Numpy random generator.
        cell_size: Size of each maze cell in grid cells.
        wall_size: Width of walls between cells.
        extra_loop_ratio: Base ratio of extra connections to add.
        max_extra_loop_ratio: Maximum ratio (actual = base + random up to this).
    """
    height, width = grid.shape
    step = cell_size + wall_size

    maze_rows = (height - 1) // step
    maze_cols = (width - 1) // step
    if maze_rows < 2:
        maze_rows = 2
    if maze_cols < 2:
        maze_cols = 2

    # Carve cell centers
    cell_pos: dict[tuple[int, int], tuple[int, int]] = {}
    for mr in range(maze_rows):
        for mc in range(maze_cols):
            cy = 1 + mr * step
            cx = 1 + mc * step
            cell_pos[(mr, mc)] = (cy, cx)
            for dy in range(cell_size):
                for dx in range(cell_size):
                    y, x = cy + dy, cx + dx
                    if 0 <= y < height and 0 <= x < width:
                        grid[y, x] = 0

    # DFS backtracker
    visited_cells: set[tuple[int, int]] = set()
    stack = [(0, 0)]
    visited_cells.add((0, 0))
    tree_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []

    while stack:
        cr, cc = stack[-1]
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < maze_rows and 0 <= nc < maze_cols and (nr, nc) not in visited_cells:
                neighbors.append((nr, nc))
        if neighbors:
            nr, nc = neighbors[int(rng.integers(0, len(neighbors)))]
            visited_cells.add((nr, nc))
            stack.append((nr, nc))
            tree_edges.append(((cr, cc), (nr, nc)))
            # Carve wall between
            cy1, cx1 = cell_pos[(cr, cc)]
            cy2, cx2 = cell_pos[(nr, nc)]
            wy = (cy1 + cy2) // 2
            wx = (cx1 + cx2) // 2
            if 0 <= wy < height and 0 <= wx < width:
                grid[wy, wx] = 0
        else:
            stack.pop()

    # Add extra connections for loops
    all_edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for mr in range(maze_rows):
        for mc in range(maze_cols):
            if mc + 1 < maze_cols:
                all_edges.append(((mr, mc), (mr, mc + 1)))
            if mr + 1 < maze_rows:
                all_edges.append(((mr, mc), (mr + 1, mc)))

    tree_set = set((tuple(a), tuple(b)) for a, b in tree_edges)
    non_tree = [
        e
        for e in all_edges
        if (tuple(e[0]), tuple(e[1])) not in tree_set
        and (tuple(e[1]), tuple(e[0])) not in tree_set
    ]

    actual_ratio = extra_loop_ratio + rng.random() * (max_extra_loop_ratio - extra_loop_ratio)
    num_extra = max(1, int(len(non_tree) * actual_ratio))
    if non_tree:
        rng.shuffle(non_tree)
        for e in non_tree[:num_extra]:
            (r1, c1), (r2, c2) = e
            cy1, cx1 = cell_pos[(r1, c1)]
            cy2, cx2 = cell_pos[(r2, c2)]
            wy = (cy1 + cy2) // 2
            wx = (cx1 + cx2) // 2
            if 0 <= wy < height and 0 <= wx < width:
                grid[wy, wx] = 0
