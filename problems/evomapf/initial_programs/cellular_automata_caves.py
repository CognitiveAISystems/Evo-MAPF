import numpy as np

from map_generator_tools import (
    clamp_density,
    ensure_connectivity,
    grid_to_string,
    set_borders,
)


def entrypoint():
    """
    Returns a roguelike cave system generator using cellular automata.
    Fills grid with random walls, runs B5678/S45678 automaton iterations,
    injects pillars in open areas, and clamps density.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Initial random fill ~45% walls
        init_density = 0.43 + (seed % 3) * 0.02  # 0.43-0.47
        grid = (rng.random((height, width)) < init_density).astype(np.int8)

        # Keep borders free to help connectivity
        set_borders(grid, value=0)

        # Run cellular automaton B5678/S45678
        num_iterations = 4 + seed % 3  # 4-6
        for _ in range(num_iterations):
            new_grid = np.zeros_like(grid)
            for y in range(height):
                for x in range(width):
                    # Count neighbors (including diagonals)
                    neighbors = 0
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                neighbors += grid[ny, nx]
                            else:
                                neighbors += 1  # Out of bounds counts as wall

                    if grid[y, x] == 1:
                        # Survival: S45678
                        new_grid[y, x] = 1 if neighbors >= 4 else 0
                    else:
                        # Birth: B5678
                        new_grid[y, x] = 1 if neighbors >= 5 else 0

            grid = new_grid

        # Inject scattered pillars in large open areas
        # Find cells with many free neighbors (open area indicator)
        for y in range(2, height - 2):
            for x in range(2, width - 2):
                if grid[y, x] == 0:
                    # Count free cells in 5x5 neighborhood
                    free_count = 0
                    for dy in range(-2, 3):
                        for dx in range(-2, 3):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                                free_count += 1
                    # If very open area, maybe place pillar
                    if free_count >= 20 and rng.random() < 0.15:
                        grid[y, x] = 1

        # Clamp density to 25-45%
        clamp_density(grid, rng, lo=0.25, hi=0.45)

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
