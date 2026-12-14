import numpy as np

from map_generator_tools import ensure_connectivity, grid_to_string


def entrypoint():
    """
    Returns a river-crossings map generator.
    Places horizontal and vertical wall bands with narrow bridges,
    fills zones with different obstacle patterns.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Start with all free
        grid = np.zeros((height, width), dtype=np.int8)

        # Number of wall bands varies by seed
        num_h_bands = 2 + seed % 2        # 2-3
        num_v_bands = 1 + (seed // 2) % 2  # 1-2
        band_thickness = 2

        # Place horizontal wall bands evenly spaced
        h_band_positions = []
        h_spacing = height // (num_h_bands + 1)
        for i in range(num_h_bands):
            by = h_spacing * (i + 1)
            by = max(2, min(height - 3, by))
            h_band_positions.append(by)
            for dy in range(band_thickness):
                y = by + dy
                if 0 <= y < height:
                    grid[y, :] = 1

        # Place vertical wall bands evenly spaced
        v_band_positions = []
        v_spacing = width // (num_v_bands + 1)
        for i in range(num_v_bands):
            bx = v_spacing * (i + 1)
            bx = max(2, min(width - 3, bx))
            v_band_positions.append(bx)
            for dx in range(band_thickness):
                x = bx + dx
                if 0 <= x < width:
                    grid[:, x] = 1

        # Open plazas (3x3) at wall band intersections
        for by in h_band_positions:
            for bx in v_band_positions:
                for dy in range(-1, band_thickness + 1):
                    for dx in range(-1, band_thickness + 1):
                        y, x = by + dy, bx + dx
                        if 0 <= y < height and 0 <= x < width:
                            grid[y, x] = 0

        # Punch bridges in horizontal bands
        num_bridges_per_h = 1 + (seed % 3 > 0)  # 1-2
        for by in h_band_positions:
            for _ in range(num_bridges_per_h):
                bx = int(rng.integers(2, width - 2))
                bridge_w = 1 + int(rng.integers(0, 2))  # 1-2 cells wide
                for dy in range(band_thickness):
                    y = by + dy
                    for dx in range(bridge_w):
                        x = bx + dx
                        if 0 <= y < height and 0 <= x < width:
                            grid[y, x] = 0

        # Punch bridges in vertical bands
        num_bridges_per_v = 1 + (seed % 2)  # 1-2
        for bx in v_band_positions:
            for _ in range(num_bridges_per_v):
                by = int(rng.integers(2, height - 2))
                bridge_h = 1 + int(rng.integers(0, 2))
                for dx in range(band_thickness):
                    x = bx + dx
                    for dy in range(bridge_h):
                        y = by + dy
                        if 0 <= y < height and 0 <= x < width:
                            grid[y, x] = 0

        # Identify zones (rectangular regions between bands)
        h_boundaries = [0] + sorted(h_band_positions) + [height]
        v_boundaries = [0] + sorted(v_band_positions) + [width]

        zone_strategies = ['pillars', 'partial_walls', 'mini_shelves', 'empty']
        zone_idx = 0

        for hi in range(len(h_boundaries) - 1):
            for vi in range(len(v_boundaries) - 1):
                zy0 = h_boundaries[hi]
                zy1 = h_boundaries[hi + 1]
                zx0 = v_boundaries[vi]
                zx1 = v_boundaries[vi + 1]

                # Skip if zone is too small
                if zy1 - zy0 < 3 or zx1 - zx0 < 3:
                    continue

                strategy = zone_strategies[(zone_idx + seed) % len(zone_strategies)]
                zone_idx += 1

                # Interior of zone (avoid band cells)
                iy0 = zy0 + (band_thickness if hi > 0 else 0)
                iy1 = zy1
                ix0 = zx0 + (band_thickness if vi > 0 else 0)
                ix1 = zx1

                if iy1 - iy0 < 3 or ix1 - ix0 < 3:
                    continue

                if strategy == 'pillars':
                    # Scatter pillars every 3-4 cells
                    step = 3 + int(rng.integers(0, 2))
                    for y in range(iy0 + 1, iy1 - 1, step):
                        for x in range(ix0 + 1, ix1 - 1, step):
                            if 0 <= y < height and 0 <= x < width and grid[y, x] == 0:
                                grid[y, x] = 1

                elif strategy == 'partial_walls':
                    # A few short horizontal walls
                    num_walls = 1 + int(rng.integers(1, 4))
                    for _ in range(num_walls):
                        wy = int(rng.integers(iy0 + 1, max(iy0 + 2, iy1 - 1)))
                        wlen = int(rng.integers(2, max(3, (ix1 - ix0) // 2)))
                        wstart = int(rng.integers(ix0 + 1, max(ix0 + 2, ix1 - wlen)))
                        for wx in range(wstart, min(wstart + wlen, ix1 - 1)):
                            if 0 <= wy < height and 0 <= wx < width:
                                grid[wy, wx] = 1

                elif strategy == 'mini_shelves':
                    # Short shelf segments with gaps
                    for y in range(iy0 + 2, iy1 - 1, 3):
                        for x in range(ix0 + 1, ix1 - 1):
                            if rng.random() < 0.55 and 0 <= y < height and 0 <= x < width:
                                grid[y, x] = 1

                # 'empty' - leave zone clear

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
