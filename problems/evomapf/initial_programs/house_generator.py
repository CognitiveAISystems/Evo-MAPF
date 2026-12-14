import numpy as np

from map_generator_tools import label_connected_regions


def entrypoint():
    """
    Returns a house map generator function.
    """
    def generate_map(
        seed: int,
        width: int = 15,
        height: int = 15,
        obstacle_ratio: int = 6,
        remove_edge_ratio: int = 7
    ) -> str:
        """
        Generate a house-like map with rooms and doors.

        Args:
            seed: Random seed
            width: Map width
            height: Map height
            obstacle_ratio: Controls number of obstacles
            remove_edge_ratio: Controls door placement

        Returns:
            Map string with '.' (free) and '#' (obstacle)
        """
        width += 2
        height += 2

        rng = np.random.default_rng(seed)
        house_grid = np.zeros((height, width))

        def generate_sparse_coordinates(valid_coordinates, count, rng):
            coordinates = []
            valid_coordinates = list(valid_coordinates)
            while len(coordinates) < count:
                candidate = rng.choice(valid_coordinates)
                if all(abs(candidate - existing) > 1 for existing in coordinates):
                    coordinates.append(candidate)
            return coordinates

        def build_edges(world, primary, secondary, is_row, edge_list):
            height, width = world.shape
            size = width if is_row else height

            for i in primary:
                edge = []
                for j in range(size):
                    x, y = (i, j) if is_row else (j, i)
                    world[x][y] = -1
                    if j not in secondary:
                        edge.append([x, y])
                    elif edge:
                        edge_list.append(edge)
                        edge = []
                if edge:
                    edge_list.append(edge)

        valid_x = range(2, height - 2)
        valid_y = range(2, width - 2)

        num_obstacles = min(width, height) // obstacle_ratio

        obs_corner_x = generate_sparse_coordinates(valid_x, num_obstacles, rng) + [0, height - 1]
        obs_corner_y = generate_sparse_coordinates(valid_y, num_obstacles, rng) + [0, width - 1]

        obs_edge = []
        build_edges(house_grid, obs_corner_x, obs_corner_y, is_row=True, edge_list=obs_edge)
        build_edges(house_grid, obs_corner_y, obs_corner_x, is_row=False, edge_list=obs_edge)

        removable = rng.choice(len(obs_edge), len(obs_edge) // remove_edge_ratio, replace=False)
        for idx in removable:
            for x, y in obs_edge[idx]:
                house_grid[x][y] = 0

        for edge in obs_edge:
            if len(edge) <= max(1, min(width, height) // 20):
                for x, y in edge:
                    house_grid[x][y] = 0

        count = label_connected_regions(house_grid, background=-1)

        while count != 1 and obs_edge:
            idx = rng.integers(len(obs_edge))
            edge = obs_edge[idx]

            door_idx = rng.integers(len(edge))
            door = edge[door_idx]

            house_grid[door[0]][door[1]] = 0
            count = label_connected_regions(house_grid, background=-1)
            obs_edge.remove(edge)

        house_grid[:, [0, -1]] = -1
        house_grid[[0, -1], :] = -1

        # Convert to string
        result = []
        for line in house_grid[1:-1, 1:-1]:
            result.append("".join(['#' if x == -1 else '.' for x in line]))

        return '\n'.join(result)

    return generate_map

