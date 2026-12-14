import numpy as np

from map_generator_tools import (
    UnionFind,
    create_grid,
    ensure_connectivity,
    grid_to_string,
)


def entrypoint():
    """
    Returns a lattice-rooms map generator.
    Divides the map into a grid of cells, connects them via a random spanning tree,
    and fills rooms with mixed internal obstacles.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        grid = create_grid(height, width)

        # Cell size varies by seed
        cell_size = 5 + seed % 3  # 5, 6, or 7

        # Calculate grid dimensions
        cols = (width - 2) // cell_size
        rows = (height - 2) // cell_size
        if cols < 2:
            cols = 2
        if rows < 2:
            rows = 2

        # Carve rooms inside each cell with slight random shrinkage
        room_info = {}  # (gr, gc) -> (y0, x0, y1, x1) inclusive free area
        for gr in range(rows):
            for gc in range(cols):
                cy0 = 1 + gr * cell_size
                cx0 = 1 + gc * cell_size
                cy1 = min(cy0 + cell_size - 1, height - 2)
                cx1 = min(cx0 + cell_size - 1, width - 2)

                # Shrink by 0 or 1 on each side
                shrink_top = int(rng.integers(0, 2))
                shrink_left = int(rng.integers(0, 2))
                shrink_bot = int(rng.integers(0, 2))
                shrink_right = int(rng.integers(0, 2))

                ry0 = cy0 + shrink_top
                rx0 = cx0 + shrink_left
                ry1 = cy1 - shrink_bot
                rx1 = cx1 - shrink_right

                if ry1 <= ry0 or rx1 <= rx0:
                    ry0, rx0 = cy0, cx0
                    ry1, rx1 = cy1, cx1

                # Carve the room interior (leave walls between cells)
                for y in range(ry0, ry1 + 1):
                    for x in range(rx0, rx1 + 1):
                        if 0 <= y < height and 0 <= x < width:
                            grid[y, x] = 0

                room_info[(gr, gc)] = (ry0, rx0, ry1, rx1)

        # Build edges between adjacent cells
        edges = []
        for gr in range(rows):
            for gc in range(cols):
                if gc + 1 < cols:
                    edges.append(((gr, gc), (gr, gc + 1)))
                if gr + 1 < rows:
                    edges.append(((gr, gc), (gr + 1, gc)))

        # Kruskal's algorithm for random spanning tree via library UnionFind
        rng.shuffle(edges)
        cell_index = {(gr, gc): gr * cols + gc for gr in range(rows) for gc in range(cols)}
        uf = UnionFind(rows * cols)

        tree_edges = []
        remaining_edges = []
        for e in edges:
            if uf.union(cell_index[e[0]], cell_index[e[1]]):
                tree_edges.append(e)
            else:
                remaining_edges.append(e)

        # Add 0-3 extra edges for path redundancy
        num_extra = int(rng.integers(0, min(4, len(remaining_edges) + 1)))
        if num_extra > 0 and remaining_edges:
            extra_idx = rng.choice(len(remaining_edges), size=min(num_extra, len(remaining_edges)), replace=False)
            for idx in extra_idx:
                tree_edges.append(remaining_edges[idx])

        # Carve doors at tree edges
        for (gr1, gc1), (gr2, gc2) in tree_edges:
            r1 = room_info.get((gr1, gc1))
            r2 = room_info.get((gr2, gc2))
            if r1 is None or r2 is None:
                continue

            ry0_1, rx0_1, ry1_1, rx1_1 = r1
            ry0_2, rx0_2, ry1_2, rx1_2 = r2

            if gr1 == gr2:  # horizontal neighbor
                # Door between right wall of left room and left wall of right room
                wall_x_start = rx1_1 + 1
                wall_x_end = rx0_2 - 1
                # Find overlapping y range
                oy0 = max(ry0_1, ry0_2)
                oy1 = min(ry1_1, ry1_2)
                if oy0 <= oy1:
                    door_y = int(rng.integers(oy0, oy1 + 1))
                    for x in range(wall_x_start, wall_x_end + 1):
                        if 0 <= x < width and 0 <= door_y < height:
                            grid[door_y, x] = 0
            else:  # vertical neighbor
                wall_y_start = ry1_1 + 1
                wall_y_end = ry0_2 - 1
                ox0 = max(rx0_1, rx0_2)
                ox1 = min(rx1_1, rx1_2)
                if ox0 <= ox1:
                    door_x = int(rng.integers(ox0, ox1 + 1))
                    for y in range(wall_y_start, wall_y_end + 1):
                        if 0 <= y < height and 0 <= door_x < width:
                            grid[y, door_x] = 0

        # Compute degree of each room (number of connections)
        degree = {}
        for gr in range(rows):
            for gc in range(cols):
                degree[(gr, gc)] = 0
        for (a, b) in tree_edges:
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1

        # Place mixed internal obstacles per room
        obstacle_types = ['pillars', 'partial_wall', 'L_shape', 'cross', 'shelf_row']
        for gr in range(rows):
            for gc in range(cols):
                info = room_info.get((gr, gc))
                if info is None:
                    continue
                ry0, rx0, ry1, rx1 = info
                rw = rx1 - rx0 + 1
                rh = ry1 - ry0 + 1
                if rw < 3 or rh < 3:
                    continue

                # High-degree rooms get denser obstacles
                deg = degree.get((gr, gc), 0)
                num_obstacles = 1 + deg // 2 + int(rng.integers(0, 3))

                for _ in range(num_obstacles):
                    otype = obstacle_types[int(rng.integers(0, len(obstacle_types)))]

                    if otype == 'pillars':
                        px = int(rng.integers(rx0 + 1, rx1))
                        py = int(rng.integers(ry0 + 1, ry1))
                        grid[py, px] = 1
                        # Maybe add adjacent pillar
                        if rng.random() < 0.4 and px + 1 < rx1:
                            grid[py, px + 1] = 1

                    elif otype == 'partial_wall':
                        if rng.random() < 0.5 and rw >= 4:
                            # Horizontal partial wall
                            wy = int(rng.integers(ry0 + 1, ry1))
                            wlen = int(rng.integers(2, max(3, rw - 1)))
                            wstart = int(rng.integers(rx0 + 1, max(rx0 + 2, rx1 - wlen + 1)))
                            for wx in range(wstart, min(wstart + wlen, rx1)):
                                grid[wy, wx] = 1
                        elif rh >= 4:
                            # Vertical partial wall
                            wx = int(rng.integers(rx0 + 1, rx1))
                            wlen = int(rng.integers(2, max(3, rh - 1)))
                            wstart = int(rng.integers(ry0 + 1, max(ry0 + 2, ry1 - wlen + 1)))
                            for wy in range(wstart, min(wstart + wlen, ry1)):
                                grid[wy, wx] = 1

                    elif otype == 'L_shape':
                        cx = int(rng.integers(rx0 + 1, max(rx0 + 2, rx1 - 1)))
                        cy = int(rng.integers(ry0 + 1, max(ry0 + 2, ry1 - 1)))
                        arm = int(rng.integers(1, 3))
                        for dx in range(arm + 1):
                            if cx + dx < rx1:
                                grid[cy, cx + dx] = 1
                        for dy in range(1, arm + 1):
                            if cy + dy < ry1:
                                grid[cy + dy, cx] = 1

                    elif otype == 'cross':
                        cx = int(rng.integers(rx0 + 1, rx1))
                        cy = int(rng.integers(ry0 + 1, ry1))
                        grid[cy, cx] = 1
                        for d in [-1, 1]:
                            if rx0 < cx + d < rx1:
                                grid[cy, cx + d] = 1
                            if ry0 < cy + d < ry1:
                                grid[cy + d, cx] = 1

                    elif otype == 'shelf_row':
                        if rw >= 5:
                            sy = int(rng.integers(ry0 + 1, ry1))
                            for sx in range(rx0 + 1, rx1, 2):
                                grid[sy, sx] = 1

        # Ensure connectivity via BFS repair
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
