import numpy as np

from map_generator_tools import (
    UnionFind,
    create_grid,
    ensure_connectivity,
    grid_to_string,
)


def entrypoint():
    """
    Returns a maze-with-plazas map generator.
    Generates a perfect maze via randomized Kruskal's, then punches plazas,
    widens some corridors, and adds squeeze obstacles.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Cell size varies by seed: 2 or 3
        cell_size = 2 + seed % 2

        grid = create_grid(height, width)

        # Calculate maze dimensions in cells
        maze_cols = (width - 1) // (cell_size + 1)
        maze_rows = (height - 1) // (cell_size + 1)
        if maze_cols < 2:
            maze_cols = 2
        if maze_rows < 2:
            maze_rows = 2

        # Carve cells
        cell_centers = {}
        for mr in range(maze_rows):
            for mc in range(maze_cols):
                cy = 1 + mr * (cell_size + 1)
                cx = 1 + mc * (cell_size + 1)
                cell_centers[(mr, mc)] = (cy, cx)
                for dy in range(cell_size):
                    for dx in range(cell_size):
                        y, x = cy + dy, cx + dx
                        if 0 <= y < height and 0 <= x < width:
                            grid[y, x] = 0

        # Build edges for Kruskal's
        edges = []
        for mr in range(maze_rows):
            for mc in range(maze_cols):
                if mc + 1 < maze_cols:
                    edges.append(((mr, mc), (mr, mc + 1)))
                if mr + 1 < maze_rows:
                    edges.append(((mr, mc), (mr + 1, mc)))

        rng.shuffle(edges)

        # Union-Find via library
        cell_index = {
            (mr, mc): mr * maze_cols + mc
            for mr in range(maze_rows)
            for mc in range(maze_cols)
        }
        uf = UnionFind(maze_rows * maze_cols)

        tree_edges = []
        non_tree_edges = []
        for e in edges:
            if uf.union(cell_index[e[0]], cell_index[e[1]]):
                tree_edges.append(e)
            else:
                non_tree_edges.append(e)

        # Carve passages for tree edges
        for (r1, c1), (r2, c2) in tree_edges:
            cy1, cx1 = cell_centers[(r1, c1)]
            cy2, cx2 = cell_centers[(r2, c2)]

            if r1 == r2:  # horizontal
                # Carve the wall column between cells
                wall_x = cx1 + cell_size
                for dy in range(cell_size):
                    y = cy1 + dy
                    if 0 <= y < height and 0 <= wall_x < width:
                        grid[y, wall_x] = 0
            else:  # vertical
                wall_y = cy1 + cell_size
                for dx in range(cell_size):
                    x = cx1 + dx
                    if 0 <= wall_y < height and 0 <= x < width:
                        grid[wall_y, x] = 0

        # Punch 4-8 rectangular plazas at random positions
        num_plazas = int(rng.integers(4, 9))
        for _ in range(num_plazas):
            pw = int(rng.integers(3, 7))  # 3-6
            ph = int(rng.integers(3, 6))  # 3-5
            px = int(rng.integers(1, max(2, width - pw)))
            py = int(rng.integers(1, max(2, height - ph)))
            for dy in range(ph):
                for dx in range(pw):
                    y, x = py + dy, px + dx
                    if 0 <= y < height and 0 <= x < width:
                        grid[y, x] = 0

            # Add 1-3 small obstacles inside plazas
            num_obs = int(rng.integers(1, 4))
            for _ in range(num_obs):
                oy = int(rng.integers(py + 1, max(py + 2, py + ph - 1)))
                ox = int(rng.integers(px + 1, max(px + 2, px + pw - 1)))
                if 0 <= oy < height and 0 <= ox < width:
                    grid[oy, ox] = 1

        # Widen 20-30% of corridors to 2-cell (highways)
        widen_ratio = 0.2 + rng.random() * 0.1
        num_widen = int(len(tree_edges) * widen_ratio)
        if num_widen > 0:
            widen_indices = rng.choice(len(tree_edges), size=min(num_widen, len(tree_edges)), replace=False)
            for idx in widen_indices:
                (r1, c1), (r2, c2) = tree_edges[idx]
                cy1, cx1 = cell_centers[(r1, c1)]
                cy2, cx2 = cell_centers[(r2, c2)]

                if r1 == r2:  # horizontal passage
                    wall_x = cx1 + cell_size
                    # Widen by opening one more column
                    for extra in [wall_x - 1, wall_x + 1]:
                        if 0 <= extra < width:
                            for dy in range(cell_size):
                                y = cy1 + dy
                                if 0 <= y < height:
                                    grid[y, extra] = 0
                            break
                else:  # vertical passage
                    wall_y = cy1 + cell_size
                    for extra in [wall_y - 1, wall_y + 1]:
                        if 0 <= extra < height:
                            for dx in range(cell_size):
                                x = cx1 + dx
                                if 0 <= x < width:
                                    grid[extra, x] = 0
                            break

        # Narrow 10-20% of junctions with single-cell squeeze obstacles
        squeeze_ratio = 0.1 + rng.random() * 0.1
        num_squeeze = int(len(tree_edges) * squeeze_ratio)
        if num_squeeze > 0:
            squeeze_indices = rng.choice(len(tree_edges), size=min(num_squeeze, len(tree_edges)), replace=False)
            for idx in squeeze_indices:
                (r1, c1), (r2, c2) = tree_edges[idx]
                cy1, cx1 = cell_centers[(r1, c1)]
                # Place obstacle at edge of cell near the passage
                if r1 == r2:
                    oy = cy1 + int(rng.integers(0, cell_size))
                    ox = cx1 + cell_size - 1
                else:
                    oy = cy1 + cell_size - 1
                    ox = cx1 + int(rng.integers(0, cell_size))
                if 0 <= oy < height and 0 <= ox < width and grid[oy, ox] == 0:
                    grid[oy, ox] = 1

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
