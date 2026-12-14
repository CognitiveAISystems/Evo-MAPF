import numpy as np
from collections import deque

from map_generator_tools import (
    clamp_density,
    create_grid,
    ensure_connectivity,
    grid_to_string,
)


def entrypoint():
    """
    Returns a worm-tunnel network map generator.
    Starts with all walls; launches biased random-walk worms that
    carve tunnels. Connects isolated tunnel segments and adds
    squeeze points.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Start with all walls
        grid = create_grid(height, width)

        num_worms = 4 + seed % 4  # 4-7
        momentum = 0.60 + (seed % 3) * 0.10  # 0.60-0.80

        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        tunnel_cells = set()

        for _ in range(num_worms):
            # Random starting position (avoid edges)
            wy = int(rng.integers(2, height - 2))
            wx = int(rng.integers(2, width - 2))
            d_idx = int(rng.integers(0, 4))
            cur_dir = directions[d_idx]

            # Each worm carves for a number of steps
            steps = int(rng.integers(width * 2, width * 4))

            for step in range(steps):
                # Carve current cell
                if 0 <= wy < height and 0 <= wx < width:
                    grid[wy, wx] = 0
                    tunnel_cells.add((wy, wx))

                # Decide next direction
                if rng.random() < momentum:
                    # Continue same direction
                    ndy, ndx = cur_dir
                else:
                    # Pick new random direction
                    d_idx = int(rng.integers(0, 4))
                    cur_dir = directions[d_idx]
                    ndy, ndx = cur_dir

                ny, nx = wy + ndy, wx + ndx

                # Bounce off walls
                if ny < 1 or ny >= height - 1 or nx < 1 or nx >= width - 1:
                    # Reverse direction
                    cur_dir = (-ndy, -ndx)
                    ny, nx = wy + cur_dir[0], wx + cur_dir[1]

                wy, wx = ny, nx
                wy = max(1, min(height - 2, wy))
                wx = max(1, min(width - 2, wx))

                # Occasional branching: start a mini side-tunnel
                if step % 30 == 0 and rng.random() < 0.3:
                    branch_dir = directions[int(rng.integers(0, 4))]
                    by, bx = wy, wx
                    for _ in range(int(rng.integers(3, 8))):
                        by += branch_dir[0]
                        bx += branch_dir[1]
                        if 1 <= by < height - 1 and 1 <= bx < width - 1:
                            grid[by, bx] = 0
                            tunnel_cells.add((by, bx))

        # Find connected components and connect them via L-corridors
        free_cells = set()
        for y in range(height):
            for x in range(width):
                if grid[y, x] == 0:
                    free_cells.add((y, x))

        visited = set()
        components = []
        for start in free_cells:
            if start in visited:
                continue
            comp = []
            queue = deque([start])
            visited.add(start)
            while queue:
                y, x = queue.popleft()
                comp.append((y, x))
                for dy, dx in directions:
                    ny, nx = y + dy, x + dx
                    if (ny, nx) in free_cells and (ny, nx) not in visited:
                        visited.add((ny, nx))
                        queue.append((ny, nx))
            components.append(comp)

        # Connect closest component pairs
        if len(components) > 1:
            # Connect all to largest component
            largest_idx = max(range(len(components)), key=lambda i: len(components[i]))
            for i in range(len(components)):
                if i == largest_idx:
                    continue
                # Find closest cell pair
                best_dist = float('inf')
                best_pair = None
                # Sample cells for efficiency
                sample_a = components[i] if len(components[i]) <= 20 else [components[i][k] for k in rng.choice(len(components[i]), 20, replace=False)]
                sample_b = components[largest_idx] if len(components[largest_idx]) <= 20 else [components[largest_idx][k] for k in rng.choice(len(components[largest_idx]), 20, replace=False)]
                for ay, ax in sample_a:
                    for by, bx in sample_b:
                        d = abs(ay - by) + abs(ax - bx)
                        if d < best_dist:
                            best_dist = d
                            best_pair = ((ay, ax), (by, bx))

                if best_pair:
                    (y1, x1), (y2, x2) = best_pair
                    # Carve L-corridor
                    for x in range(min(x1, x2), max(x1, x2) + 1):
                        if 0 <= y1 < height and 0 <= x < width:
                            grid[y1, x] = 0
                    for y in range(min(y1, y2), max(y1, y2) + 1):
                        if 0 <= y < height and 0 <= x2 < width:
                            grid[y, x2] = 0

        # Add squeeze points at 10-15% of corridor cells
        squeeze_rate = 0.10 + (seed % 2) * 0.05  # 0.10-0.15
        corridor_cells = []
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                if grid[y, x] == 0:
                    # Is this a corridor cell? (exactly 2 free cardinal neighbors in a line)
                    free_neighbors = []
                    for dy, dx in directions:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                            free_neighbors.append((dy, dx))
                    if len(free_neighbors) == 2:
                        corridor_cells.append((y, x))

        num_squeeze = int(len(corridor_cells) * squeeze_rate)
        if corridor_cells and num_squeeze > 0:
            squeeze_indices = rng.choice(len(corridor_cells), size=min(num_squeeze, len(corridor_cells)), replace=False)
            for idx in squeeze_indices:
                sy, sx = corridor_cells[idx]
                # Place wall adjacent to corridor (perpendicular)
                for dy, dx in directions:
                    ny, nx = sy + dy, sx + dx
                    if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                        # Check it won't block
                        adj_free = 0
                        for ddy, ddx in directions:
                            nny, nnx = ny + ddy, nx + ddx
                            if 0 <= nny < height and 0 <= nnx < width and grid[nny, nnx] == 0:
                                adj_free += 1
                        if adj_free >= 3:
                            grid[ny, nx] = 1
                            break

        # Adjust wall density into a healthy band before the final repair.
        clamp_density(grid, rng, lo=0.25, hi=0.45)

        # Final connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
