"""Connectivity analysis and repair via BFS.

The most commonly duplicated pattern across evolved generators (88% of programs).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from map_generator_tools.grid_utils import DIRS4


def find_connected_components(grid: np.ndarray) -> list[set[tuple[int, int]]]:
    """Find all connected components of free cells (value == 0) using BFS.

    Args:
        grid: 2-D numpy array (1=wall, 0=free).

    Returns:
        List of sets, where each set contains (y, x) tuples of one component.
    """
    height, width = grid.shape
    free_cells = set()
    for y in range(height):
        for x in range(width):
            if grid[y, x] == 0:
                free_cells.add((y, x))

    visited: set[tuple[int, int]] = set()
    components: list[set[tuple[int, int]]] = []
    for start in free_cells:
        if start in visited:
            continue
        comp: set[tuple[int, int]] = set()
        queue = deque([start])
        visited.add(start)
        while queue:
            y, x = queue.popleft()
            comp.add((y, x))
            for dy, dx in DIRS4:
                ny, nx = y + dy, x + dx
                if (ny, nx) in free_cells and (ny, nx) not in visited:
                    visited.add((ny, nx))
                    queue.append((ny, nx))
        components.append(comp)
    return components


def ensure_connectivity(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    min_component_size: int = 3,
    sample_size: int = 30,
) -> None:
    """Ensure the grid has a single connected component of free cells.

    Strategy (matches the most common evolved pattern):
    1. Find all connected components via BFS.
    2. Identify the largest component.
    3. For each smaller component:
       - If it has fewer than *min_component_size* cells, fill it with walls.
       - Otherwise, find the closest pair of cells between the component and
         the main component (using sampled centroids) and carve an L-shaped
         corridor to connect them.

    Args:
        grid: 2-D numpy array (modified in-place).
        rng: Numpy random generator.
        min_component_size: Components smaller than this are filled with walls.
        sample_size: Number of cells to sample when finding closest pairs.
    """
    height, width = grid.shape
    free_cells = set()
    for y in range(height):
        for x in range(width):
            if grid[y, x] == 0:
                free_cells.add((y, x))

    if not free_cells:
        # Emergency: carve a small open area in the center
        cy, cx = height // 2, width // 2
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < height and 0 <= nx < width:
                    grid[ny, nx] = 0
        return

    visited: set[tuple[int, int]] = set()
    components: list[set[tuple[int, int]]] = []
    for start in free_cells:
        if start in visited:
            continue
        comp: set[tuple[int, int]] = set()
        queue = deque([start])
        visited.add(start)
        while queue:
            y, x = queue.popleft()
            comp.add((y, x))
            for dy, dx in DIRS4:
                ny, nx = y + dy, x + dx
                if (ny, nx) in free_cells and (ny, nx) not in visited:
                    visited.add((ny, nx))
                    queue.append((ny, nx))
        components.append(comp)

    if len(components) <= 1:
        return

    largest_idx = max(range(len(components)), key=lambda i: len(components[i]))
    main_comp = components[largest_idx]

    for i, comp in enumerate(components):
        if i == largest_idx:
            continue
        if len(comp) < min_component_size:
            # Too small — fill with walls
            for y, x in comp:
                grid[y, x] = 1
            continue

        # Find closest pair between comp and main_comp via sampling
        comp_list = list(comp)
        main_list = list(main_comp)

        # Sample from component
        n_a = min(sample_size, len(comp_list))
        if len(comp_list) > n_a:
            sample_a = [comp_list[k] for k in rng.choice(len(comp_list), n_a, replace=False)]
        else:
            sample_a = comp_list

        # Sample from main component
        n_b = min(sample_size, len(main_list))
        if len(main_list) > n_b:
            sample_b = [main_list[k] for k in rng.choice(len(main_list), n_b, replace=False)]
        else:
            sample_b = main_list

        best_dist = float("inf")
        best_pair = None
        for ay, ax in sample_a:
            for by, bx in sample_b:
                d = abs(ay - by) + abs(ax - bx)
                if d < best_dist:
                    best_dist = d
                    best_pair = ((ay, ax), (by, bx))

        if best_pair:
            (y1, x1), (y2, x2) = best_pair
            # Carve L-shaped corridor (horizontal then vertical)
            for x in range(min(x1, x2), max(x1, x2) + 1):
                if 0 <= y1 < height and 0 <= x < width:
                    grid[y1, x] = 0
            for y in range(min(y1, y2), max(y1, y2) + 1):
                if 0 <= y < height and 0 <= x2 < width:
                    grid[y, x2] = 0
            main_comp.update(comp)


def label_connected_regions(grid: np.ndarray, *, background: int = -1) -> int:
    """Count the number of connected regions of non-background cells.

    Uses BFS flood-fill. Useful for house-map style generators.

    Args:
        grid: 2-D numpy array.
        background: Value treated as background (not a region).

    Returns:
        Number of distinct connected regions.
    """
    visited = np.zeros_like(grid, dtype=bool)
    height, width = grid.shape
    count = 0

    for i in range(height):
        for j in range(width):
            if grid[i, j] == background or visited[i, j]:
                continue
            queue = deque([(i, j)])
            visited[i, j] = True
            while queue:
                y, x = queue.popleft()
                for dy, dx in DIRS4:
                    ny, nx = y + dy, x + dx
                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and not visited[ny, nx]
                        and grid[ny, nx] != background
                    ):
                        visited[ny, nx] = True
                        queue.append((ny, nx))
            count += 1

    return count
