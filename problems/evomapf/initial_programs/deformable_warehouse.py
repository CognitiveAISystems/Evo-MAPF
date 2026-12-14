import numpy as np

from map_generator_tools import ensure_connectivity, grid_to_string


def entrypoint():
    """
    Returns a deformable-warehouse map generator.
    Lays horizontal shelf bands with aisles, adds cross-aisles,
    deforms shelf segments, and punches asymmetric doors.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        grid = np.zeros((height, width), dtype=np.int8)

        # Seed-dependent parameters
        shelf_thickness = 1 + seed % 2          # 1-2
        aisle_width = 2 + (seed // 2) % 2       # 2-3
        cross_aisle_interval = 7 + seed % 4     # 7-10
        door_prob = 0.10 + (seed % 3) * 0.05    # 0.10-0.20
        stagger_range = 1                        # stagger up/down by 0-1

        # Lay horizontal shelf bands
        shelf_bands = []  # list of (y_start, y_end) for each band
        y = aisle_width
        while y + shelf_thickness <= height - 1:
            shelf_bands.append((y, y + shelf_thickness))
            # Place shelf across the width
            for sy in range(y, min(y + shelf_thickness, height)):
                for x in range(1, width - 1):
                    grid[sy, x] = 1
            y += shelf_thickness + aisle_width

        # Add vertical cross-aisles at semi-regular intervals with jitter
        cross_aisle_positions = []
        x = cross_aisle_interval
        while x < width - 2:
            jitter = int(rng.integers(-2, 3))
            cx = max(1, min(width - 2, x + jitter))
            cross_aisle_positions.append(cx)
            # Carve vertical cross-aisle (2 cells wide)
            for ca_dx in range(2):
                ax = cx + ca_dx
                if 0 <= ax < width:
                    grid[:, ax] = 0
            x += cross_aisle_interval

        # Deform: stagger shelf segments up/down by 0-1 cells
        for (sy_start, sy_end) in shelf_bands:
            # Split shelf into segments between cross-aisles
            boundaries = [1] + sorted(cross_aisle_positions) + [width - 1]
            for seg_i in range(len(boundaries) - 1):
                x0 = boundaries[seg_i]
                x1 = boundaries[seg_i + 1]
                if x1 - x0 < 2:
                    continue

                stagger = int(rng.integers(-stagger_range, stagger_range + 1))
                if stagger == 0:
                    continue

                # Remove original segment
                for sy in range(sy_start, sy_end):
                    for x in range(x0, x1):
                        if 0 <= sy < height and 0 <= x < width:
                            grid[sy, x] = 0

                # Place staggered segment
                new_sy = sy_start + stagger
                new_ey = sy_end + stagger
                for sy in range(new_sy, new_ey):
                    for x in range(x0, x1):
                        if 0 <= sy < height and 0 <= x < width:
                            grid[sy, x] = 1

        # Punch asymmetric 1-cell doors in shelves
        for y in range(height):
            for x in range(1, width - 1):
                if grid[y, x] == 1 and rng.random() < door_prob:
                    grid[y, x] = 0

        # Place 1-2 cell aisle blockages near cross-aisle intersections
        for cx in cross_aisle_positions:
            for (sy_start, sy_end) in shelf_bands:
                if rng.random() < 0.3:
                    # Place blockage in aisle just above or below shelf
                    by = sy_start - 1 if rng.random() < 0.5 else sy_end
                    bx = cx + int(rng.integers(-1, 2))
                    if 0 <= by < height and 0 <= bx < width and grid[by, bx] == 0:
                        # Check it won't completely block the aisle
                        neighbors_free = 0
                        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            ny, nx = by + dy, bx + dx
                            if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                                neighbors_free += 1
                        if neighbors_free >= 2:
                            grid[by, bx] = 1

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
