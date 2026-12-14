import numpy as np

from map_generator_tools import ensure_connectivity, grid_to_string


def entrypoint():
    """
    Returns a warehouse-style map generator function (shelves + aisles).
    Inspired by pogema-toolbox's warehouse generator structure.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
        shelf_thickness: int = 1,
        aisle_width: int = 2,
        cross_aisle_every: int = 10,
        door_gap_prob: float = 0.15,
        border_openings: int = 2,
    ) -> str:
        """
        Generate a warehouse-like map:
        - periodic shelf blocks (obstacles) arranged in long rows
        - aisles between shelves for movement
        - occasional gaps ("doors") punched into shelves
        - optional cross-aisles to create alternate routes

        Args:
            seed: RNG seed
            width: map width
            height: map height
            shelf_thickness: thickness of shelf walls (>=1)
            aisle_width: width of aisles between shelves (>=1)
            cross_aisle_every: add a full-width cross aisle every N rows (0 disables)
            door_gap_prob: probability to punch a 1-cell gap into shelf segments
            border_openings: number of openings carved on each border side (0 disables)

        Returns:
            Map string with '.' (free) and '#' (obstacle)
        """
        rng = np.random.default_rng(seed)

        width = int(max(5, min(64, width)))
        height = int(max(5, min(64, height)))
        shelf_thickness = int(max(1, min(4, shelf_thickness)))
        aisle_width = int(max(1, min(6, aisle_width)))
        cross_aisle_every = int(max(0, cross_aisle_every))
        door_gap_prob = float(max(0.0, min(0.8, door_gap_prob)))
        border_openings = int(max(0, min(6, border_openings)))

        # Start with all free, then lay shelves.
        grid = np.zeros((height, width), dtype=np.int8)

        # Add outer border walls, keep a few openings for spawn/flow.
        grid[0, :] = 1
        grid[-1, :] = 1
        grid[:, 0] = 1
        grid[:, -1] = 1

        # Layout shelves as horizontal bands separated by aisles.
        # Keep at least 1-cell margin from border.
        y = 1 + aisle_width
        while y < height - 1 - shelf_thickness:
            # Optionally insert a cross-aisle (free row band) to connect corridors.
            if cross_aisle_every and (y % cross_aisle_every == 0):
                y += aisle_width
                continue

            # Place shelf band across the interior.
            y0 = y
            y1 = min(height - 1, y + shelf_thickness)
            grid[y0:y1, 1 : width - 1] = 1

            # Punch some door gaps so shelves don't fully block lanes.
            # Keep gaps away from immediate borders.
            for yy in range(y0, y1):
                for xx in range(2, width - 2):
                    if rng.random() < door_gap_prob:
                        grid[yy, xx] = 0

            y = y1 + aisle_width

        # Add a few vertical support columns to create local congestion pockets.
        # (still warehouse-like, but breaks pure grid regularity)
        num_cols = max(0, (width * height) // 900)
        for _ in range(num_cols):
            cx = int(rng.integers(2, width - 2))
            cy = int(rng.integers(2, height - 2))
            if grid[cy, cx] == 0:
                grid[cy, cx] = 1

        # Carve border openings (small 3-cell wide) on each side.
        if border_openings:
            for _ in range(border_openings):
                # top/bottom openings
                tx = int(rng.integers(2, width - 2))
                grid[0, max(1, tx - 1) : min(width - 1, tx + 2)] = 0
                bx = int(rng.integers(2, width - 2))
                grid[-1, max(1, bx - 1) : min(width - 1, bx + 2)] = 0

                # left/right openings
                ly = int(rng.integers(2, height - 2))
                grid[max(1, ly - 1) : min(height - 1, ly + 2), 0] = 0
                ry = int(rng.integers(2, height - 2))
                grid[max(1, ry - 1) : min(height - 1, ry + 2), -1] = 0

        # Final connectivity repair so shelf gaps and border openings always
        # yield a single traversable free region.
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map

