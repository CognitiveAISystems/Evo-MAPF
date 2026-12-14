import numpy as np

from map_generator_tools import clamp_density, ensure_connectivity, grid_to_string


def entrypoint():
    """
    Returns a Voronoi territory map generator.
    Places random seed points, computes Manhattan-distance Voronoi,
    builds walls along borders, punches doors, and fills each territory
    with a unique obstacle pattern.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Start with all free
        grid = np.zeros((height, width), dtype=np.int8)

        # Place 6-11 random seed points
        num_seeds = 6 + seed % 6  # 6-11
        seed_points = []
        for _ in range(num_seeds):
            sy = int(rng.integers(2, height - 2))
            sx = int(rng.integers(2, width - 2))
            seed_points.append((sy, sx))

        # Compute Manhattan-distance Voronoi assignment
        assignment = np.full((height, width), -1, dtype=np.int32)
        for y in range(height):
            for x in range(width):
                best_dist = float('inf')
                best_id = 0
                for idx, (sy, sx) in enumerate(seed_points):
                    d = abs(y - sy) + abs(x - sx)
                    if d < best_dist:
                        best_dist = d
                        best_id = idx
                assignment[y, x] = best_id

        # Build walls along territory borders (thickness 1-2)
        border_thickness = 1 + seed % 2  # 1-2
        border_cells = set()
        for y in range(height):
            for x in range(width):
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if assignment[y, x] != assignment[ny, nx]:
                            border_cells.add((y, x))
                            if border_thickness == 2:
                                border_cells.add((ny, nx))
                            break

        for by, bx in border_cells:
            grid[by, bx] = 1

        # Find adjacency between territories and punch doors
        adjacency = {}  # (t1, t2) -> list of border cell pairs
        for y in range(height):
            for x in range(width):
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        t1, t2 = assignment[y, x], assignment[ny, nx]
                        if t1 != t2:
                            key = (min(t1, t2), max(t1, t2))
                            if key not in adjacency:
                                adjacency[key] = []
                            adjacency[key].append((y, x, ny, nx))

        # Punch 1-2 doors per border segment
        for key, cells in adjacency.items():
            num_doors = 1 + int(rng.integers(0, 2))  # 1-2
            if not cells:
                continue
            # Sample door positions from border cells
            door_indices = rng.choice(len(cells), size=min(num_doors, len(cells)), replace=False)
            for idx in door_indices:
                y1, x1, y2, x2 = cells[idx]
                # Clear a small door area
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if abs(dy) + abs(dx) <= 1:  # cross shape
                            for py, px in [(y1 + dy, x1 + dx), (y2 + dy, x2 + dx)]:
                                if 0 <= py < height and 0 <= px < width:
                                    grid[py, px] = 0

        # Interior obstacles per territory, cycled by territory + seed
        obstacle_types = ['pillars', 'cross_walls', 'diagonal_barriers', 'empty']
        for t_id in range(num_seeds):
            strategy = obstacle_types[(t_id + seed) % len(obstacle_types)]

            # Get interior cells of this territory
            territory_cells = []
            for y in range(height):
                for x in range(width):
                    if assignment[y, x] == t_id and grid[y, x] == 0 and (y, x) not in border_cells:
                        territory_cells.append((y, x))

            if not territory_cells:
                continue

            if strategy == 'pillars':
                # Scatter pillars
                for ty, tx in territory_cells:
                    if (ty + tx) % 4 == 0 and rng.random() < 0.3:
                        grid[ty, tx] = 1

            elif strategy == 'cross_walls':
                # Short cross walls from territory center
                tcy = sum(c[0] for c in territory_cells) // len(territory_cells)
                tcx = sum(c[1] for c in territory_cells) // len(territory_cells)
                wall_len = 2 + int(rng.integers(0, 3))
                for d in range(wall_len):
                    for py, px in [(tcy + d, tcx), (tcy - d, tcx),
                                   (tcy, tcx + d), (tcy, tcx - d)]:
                        if 0 <= py < height and 0 <= px < width and (py, px) in set(territory_cells):
                            if rng.random() < 0.6:
                                grid[py, px] = 1

            elif strategy == 'diagonal_barriers':
                # Place diagonal line of obstacles
                tcy = sum(c[0] for c in territory_cells) // len(territory_cells)
                tcx = sum(c[1] for c in territory_cells) // len(territory_cells)
                diag_len = 3 + int(rng.integers(0, 4))
                # Pick one of 4 diagonal directions
                diag_dir = int(rng.integers(0, 4))
                ddy = 1 if diag_dir < 2 else -1
                ddx = 1 if diag_dir % 2 == 0 else -1
                territory_set = set(territory_cells)
                for d in range(diag_len):
                    py = tcy + ddy * d
                    px = tcx + ddx * d
                    if 0 <= py < height and 0 <= px < width and (py, px) in territory_set:
                        grid[py, px] = 1
                    # Also try a parallel diagonal
                    py2 = tcy + ddy * d + ddx
                    px2 = tcx + ddx * d + ddy
                    if 0 <= py2 < height and 0 <= px2 < width and (py2, px2) in territory_set:
                        if rng.random() < 0.4:
                            grid[py2, px2] = 1

            # 'empty' — leave territory clear

        # Clamp density to [0.25, 0.45]
        clamp_density(grid, rng, lo=0.25, hi=0.45)

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
