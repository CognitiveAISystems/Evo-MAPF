import numpy as np


def entrypoint():
    """
    Returns a random map generator function.
    """
    # Full implementation from pogema-toolbox/pogema_toolbox/generators/random_generator.py
    def generate_map(seed: int, width: int = 19, height: int = 19, obstacle_density: float = 0.2) -> str:
        """
        Generate a random map with obstacles placed randomly.

        Args:
            seed: Random seed for reproducibility
            width: Map width
            height: Map height
            obstacle_density: Fraction of cells that are obstacles (0.0 to 1.0)

        Returns:
            Map string with '.' (free) and '#' (obstacle)
        """
        rng = np.random.default_rng(seed)
        map_data = [['.' for _ in range(width)] for _ in range(height)]
        total_tiles = width * height
        total_obstacles = int(total_tiles * obstacle_density)

        obstacles_placed = 0
        while obstacles_placed < total_obstacles:
            x = rng.integers(0, width)
            y = rng.integers(0, height)
            if map_data[y][x] == '.':
                map_data[y][x] = '#'
                obstacles_placed += 1

        return '\n'.join(''.join(row) for row in map_data)

    return generate_map
