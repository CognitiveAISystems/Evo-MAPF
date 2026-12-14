import numpy as np

from map_generator_tools import grid_to_string


def entrypoint():
    """
    Returns a maze map generator function.
    """
    def generate_map(
        seed: int,
        width: int = 19,
        height: int = 19,
        obstacle_density: float = 0.3,
        wall_components: int = 6,
        go_straight: float = 0.8
    ) -> str:
        """
        Generate a maze-like map with wall components.

        Args:
            seed: Random seed
            width: Map width (should be odd)
            height: Map height (should be odd)
            obstacle_density: Overall obstacle density
            wall_components: Number of wall components to generate
            go_straight: Probability of continuing in same direction (0.0 to 1.0)

        Returns:
            Map string with '.' (free) and '#' (obstacle)
        """
        rng = np.random.default_rng(seed)

        # Ensure odd dimensions for maze
        maze_shape = ((height // 2) * 2 + 3, (width // 2) * 2 + 3)
        density = int(
            maze_shape[0] * maze_shape[1] * obstacle_density // wall_components) if wall_components != 0 else 0

        maze_grid = np.zeros(maze_shape, dtype='int')
        # Border walls
        maze_grid[0, :] = maze_grid[-1, :] = 1
        maze_grid[:, 0] = maze_grid[:, -1] = 1

        def select_random_neighbor(x, y, maze_grid, maze_shape, rng, last_direction, go_straight):
            neighbor_coords = []
            probabilities = []
            if x > 1:
                neighbor_coords.append((y, x - 2))
                prob = go_straight if (y, x - 2) == (y + last_direction[0], x + last_direction[1]) else (1 - go_straight)
                probabilities.append(prob)
            if x < maze_shape[1] - 2:
                neighbor_coords.append((y, x + 2))
                prob = go_straight if (y, x + 2) == (y + last_direction[0], x + last_direction[1]) else (1 - go_straight)
                probabilities.append(prob)
            if y > 1:
                neighbor_coords.append((y - 2, x))
                prob = go_straight if (y - 2, x) == (y + last_direction[0], x + last_direction[1]) else (1 - go_straight)
                probabilities.append(prob)
            if y < maze_shape[0] - 2:
                neighbor_coords.append((y + 2, x))
                prob = go_straight if (y + 2, x) == (y + last_direction[0], x + last_direction[1]) else (1 - go_straight)
                probabilities.append(prob)

            if not neighbor_coords:
                return None, None, last_direction

            if all(prob == go_straight for prob in probabilities):
                probabilities = [1 / len(probabilities)] * len(probabilities)
            else:
                total = sum(probabilities)
                probabilities = [prob / total for prob in probabilities]

            chosen_index = rng.choice(range(len(neighbor_coords)), p=probabilities)
            next_y, next_x = neighbor_coords[chosen_index]
            new_direction = (next_y - y, next_x - x)
            return next_x, next_y, new_direction

        for i in range(density):
            x = rng.integers(0, maze_shape[1] // 2) * 2
            y = rng.integers(0, maze_shape[0] // 2) * 2
            maze_grid[y, x] = 1
            last_direction = (0, 0)
            for j in range(wall_components):
                next_x, next_y, last_direction = select_random_neighbor(
                    x, y, maze_grid, maze_shape, rng, last_direction, go_straight
                )
                if next_x is not None and maze_grid[next_y, next_x] == 0:
                    maze_grid[next_y, next_x] = 1
                    maze_grid[next_y + (y - next_y) // 2, next_x + (x - next_x) // 2] = 1
                    x, y = next_x, next_y

        return grid_to_string(maze_grid[1:-1, 1:-1])

    return generate_map
