import numpy as np

from map_generator_tools import (
    UnionFind,
    create_grid,
    ensure_connectivity,
    grid_to_string,
)


def entrypoint():
    """
    Returns a diamond-grid lattice map generator.
    Places diamond-shaped rooms on a grid (rotated 45°), connects
    via staircase corridors through spanning tree, pinches corridor
    midpoints, and adds interior diamond pillars.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Start with all walls
        grid = create_grid(height, width)

        # Diamond room parameters
        diamond_radius = 3 + seed % 3  # 3-5
        # Spacing between diamond centers (need room for corridors)
        spacing = diamond_radius * 2 + 2

        # Place diamond rooms on a grid
        rooms = []
        for gy in range(diamond_radius + 1, height - diamond_radius, spacing):
            for gx in range(diamond_radius + 1, width - diamond_radius, spacing):
                rooms.append((gy, gx))

        if not rooms:
            # Fallback for very small maps
            rooms = [(height // 2, width // 2)]

        # Carve diamond rooms
        for cy, cx in rooms:
            for dy in range(-diamond_radius, diamond_radius + 1):
                for dx in range(-diamond_radius, diamond_radius + 1):
                    if abs(dy) + abs(dx) <= diamond_radius:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < height and 0 <= nx < width:
                            grid[ny, nx] = 0

        # Interior diamond pillars (50% probability per room)
        for cy, cx in rooms:
            if rng.random() < 0.5:
                # Place small diamond pillar at center
                pillar_r = max(1, diamond_radius // 3)
                for dy in range(-pillar_r, pillar_r + 1):
                    for dx in range(-pillar_r, pillar_r + 1):
                        if abs(dy) + abs(dx) <= pillar_r:
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < height and 0 <= nx < width:
                                grid[ny, nx] = 1

        # Build graph of adjacent rooms
        edges = []
        room_idx = {pos: i for i, pos in enumerate(rooms)}
        for i, (y1, x1) in enumerate(rooms):
            for j, (y2, x2) in enumerate(rooms):
                if j <= i:
                    continue
                # Adjacent if exactly one spacing apart (horizontally or vertically or diagonally)
                dy = abs(y1 - y2)
                dx = abs(x1 - x2)
                if (dy == spacing and dx == 0) or (dy == 0 and dx == spacing) or \
                   (dy == spacing and dx == spacing):
                    edges.append((i, j, rng.random()))  # random weight for spanning tree

        # Kruskal's spanning tree via library UnionFind
        edges.sort(key=lambda e: e[2])
        uf = UnionFind(len(rooms))

        tree_edges = []
        extra_edges = []
        for i, j, w in edges:
            if uf.union(i, j):
                tree_edges.append((i, j))
            else:
                extra_edges.append((i, j))

        # Add 0-2 extra non-tree connections
        num_extra = min(len(extra_edges), int(rng.integers(0, 3)))
        if extra_edges and num_extra > 0:
            extra_indices = rng.choice(len(extra_edges), size=num_extra, replace=False)
            for idx in extra_indices:
                tree_edges.append(extra_edges[idx])

        # Carve staircase corridors (alternating H/V steps)
        corridor_midpoints = []
        for ri, rj in tree_edges:
            y1, x1 = rooms[ri]
            y2, x2 = rooms[rj]

            # Staircase: alternate horizontal and vertical steps
            cy, cx = y1, x1
            step_count = 0
            while cy != y2 or cx != x2:
                step_count += 1
                if step_count % 2 == 0:
                    # Vertical step
                    if cy < y2:
                        cy += 1
                    elif cy > y2:
                        cy -= 1
                    elif cx < x2:
                        cx += 1
                    elif cx > x2:
                        cx -= 1
                else:
                    # Horizontal step
                    if cx < x2:
                        cx += 1
                    elif cx > x2:
                        cx -= 1
                    elif cy < y2:
                        cy += 1
                    elif cy > y2:
                        cy -= 1

                if 0 <= cy < height and 0 <= cx < width:
                    grid[cy, cx] = 0

                # Record midpoint
                total_dist = abs(y2 - y1) + abs(x2 - x1)
                cur_dist = abs(cy - y1) + abs(cx - x1)
                if total_dist > 0 and abs(cur_dist - total_dist // 2) <= 1:
                    corridor_midpoints.append((cy, cx))

                # Safety: prevent infinite loops
                if step_count > (height + width) * 2:
                    break

        # Pinch 20-30% of corridor midpoints to 1-cell width
        pinch_rate = 0.20 + (seed % 2) * 0.10  # 0.20-0.30
        num_pinch = int(len(corridor_midpoints) * pinch_rate)
        if corridor_midpoints and num_pinch > 0:
            pinch_indices = rng.choice(len(corridor_midpoints), size=min(num_pinch, len(corridor_midpoints)), replace=False)
            for idx in pinch_indices:
                py, px = corridor_midpoints[idx]
                # Add walls to neighbors that have many free cells around them
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                        # Count neighbors of neighbor
                        adj_free = 0
                        for ddy, ddx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nny, nnx = ny + ddy, nx + ddx
                            if 0 <= nny < height and 0 <= nnx < width and grid[nny, nnx] == 0:
                                adj_free += 1
                        if adj_free >= 3:
                            grid[ny, nx] = 1
                            break  # Only pinch one side

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
