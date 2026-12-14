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
        shelf_thickness: int = 2,
        aisle_width: int = 1,
        cross_aisle_every: int = 8,
        door_gap_prob: float = 0.06,
        border_openings: int = 2,
    ) -> str:
        """Warehouse-style map tuned for a large adversarial gap.

        Uses single-cell aisles (aisle_width=1) between thick shelf bands to
        force head-on serialization, sparse door gaps so lanes stay narrow,
        and explicit junction chokepoints + dead-end pockets that inflate
        LC-MAPF path costs (greedy/reactive stalls and U-turns) far more than
        LaCAM. Vertical aisles are punched through shelves at a coarse spacing
        so the topology is a sparse grid of single-file corridors that meet at
        controlled merge points — coordination-heavy but LaCAM-solvable.
        """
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
        # Seed-dependent topology: thicker shelves / single-cell aisles some
        # seeds, thinner shelves / width-2 aisles others, so structure (not
        # only noise) varies while keeping single-file bottlenecks dominant.
        shelf_thickness = 2 + int(seed % 2)      # 2-3
        aisle_width = 1                          # force single-file lanes
        cross_aisle_every = 8 + int(seed % 4)    # 8-11 (fewer alternate routes)
        door_gap_prob = 0.0 + 0.02 * (seed % 2)  # 0.0-0.02 keep lanes strictly narrow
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

        # Carve a coarse set of vertical single-file corridors through the
        # shelves so horizontal lanes connect only at sparse merge points.
        vstep = 8 + int(seed % 3)  # 8-10 (fewer merge points, stronger priority conflicts)
        vcols = list(range(3, width - 3, vstep))
        for vx in vcols:
            grid[1 : height - 1, vx] = 0

        # Add junction chokepoints: at ~50% of lane intersections, block one
        # of the free orthogonal neighbors so agents cannot pass side-by-side.
        # This creates priority conflicts that LC-MAPF resolves poorly while
        # LaCAM plans around them — widening the adversarial gap.
        for vx in vcols:
            for yy in range(2, height - 2):
                if grid[yy, vx] != 0:
                    continue
                # Only at rows that are open horizontal aisles (a junction).
                left_open = grid[yy, vx - 1] == 0 if vx - 1 >= 0 else False
                right_open = grid[yy, vx + 1] == 0 if vx + 1 < width else False
                if left_open and right_open and rng.random() < 0.75:
                    # Pinch one horizontal side, keeping the vertical lane open.
                    side = vx - 1 if rng.random() < 0.5 else vx + 1
                    # Ensure the pinch doesn't isolate a neighbor (keep >=2
                    # free neighbors around the pinched cell).
                    free_nb = 0
                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = yy + dy, side + dx
                        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                            free_nb += 1
                    if free_nb >= 2:
                        grid[yy, side] = 1

        # Add short dead-end pockets branching off vertical corridors to induce
        # U-turns and oscillation in reactive planners (inflates LC-MAPF SoC).
        num_pockets = max(4, (width * height) // 150)
        for _ in range(num_pockets):
            vx = int(rng.choice(vcols)) if vcols else int(rng.integers(3, width - 3))
            py = int(rng.integers(3, height - 3))
            dir_x = 1 if rng.random() < 0.5 else -1
            plen = 2 + int(rng.integers(0, 2))
            cx = vx
            for _ in range(plen):
                cx += dir_x
                if 1 <= cx < width - 1 and grid[py, cx] == 1:
                    grid[py, cx] = 0
                else:
                    break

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
