import numpy as np

from map_generator_tools import (
    UnionFind,
    create_grid,
    ensure_connectivity,
    grid_to_string,
)


def entrypoint():
    """
    Returns a nested-districts map generator.
    Two-scale grid: coarse districts containing fine rooms.
    Districts have different themes and are connected by inter-district corridors.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        def _carve_door(grid, r1, r2, pos1, pos2, height, width, rng):
            """Carve a 1-2 cell door between adjacent rooms within a district."""
            ry0_1, rx0_1, ry1_1, rx1_1 = r1
            ry0_2, rx0_2, ry1_2, rx1_2 = r2

            door_width = 1 + int(rng.integers(0, 2))  # 1-2

            if pos1[0] == pos2[0]:  # horizontal neighbors
                wall_x_start = rx1_1 + 1
                wall_x_end = rx0_2 - 1
                oy0 = max(ry0_1, ry0_2)
                oy1 = min(ry1_1, ry1_2)
                if oy0 <= oy1:
                    door_y = int(rng.integers(oy0, min(oy0 + 1, oy1 + 1)))
                    for dy in range(door_width):
                        y = door_y + dy
                        for x in range(wall_x_start, wall_x_end + 1):
                            if 0 <= y < height and 0 <= x < width:
                                grid[y, x] = 0
            else:  # vertical neighbors
                wall_y_start = ry1_1 + 1
                wall_y_end = ry0_2 - 1
                ox0 = max(rx0_1, rx0_2)
                ox1 = min(rx1_1, rx1_2)
                if ox0 <= ox1:
                    door_x = int(rng.integers(ox0, min(ox0 + 1, ox1 + 1)))
                    for dx in range(door_width):
                        x = door_x + dx
                        for y in range(wall_y_start, wall_y_end + 1):
                            if 0 <= y < height and 0 <= x < width:
                                grid[y, x] = 0

        def _carve_inter_corridor(grid, r1, r2, direction, height, width, rng):
            """Carve a 1-cell corridor between border rooms of adjacent districts."""
            ry0_1, rx0_1, ry1_1, rx1_1 = r1
            ry0_2, rx0_2, ry1_2, rx1_2 = r2

            if direction == 'horizontal':
                oy0 = max(ry0_1, ry0_2)
                oy1 = min(ry1_1, ry1_2)
                if oy0 <= oy1:
                    cy = int(rng.integers(oy0, oy1 + 1))
                    for x in range(rx1_1, rx0_2 + 1):
                        if 0 <= cy < height and 0 <= x < width:
                            grid[cy, x] = 0
            else:  # vertical
                ox0 = max(rx0_1, rx0_2)
                ox1 = min(rx1_1, rx1_2)
                if ox0 <= ox1:
                    cx = int(rng.integers(ox0, ox1 + 1))
                    for y in range(ry1_1, ry0_2 + 1):
                        if 0 <= y < height and 0 <= cx < width:
                            grid[y, cx] = 0

        grid = create_grid(height, width)

        # Coarse grid: 2x2 or 3x3 districts
        num_districts = 2 + seed % 2  # 2 or 3
        # Fine grid: 2x2 or 3x3 rooms within each district
        num_rooms = 2 + (seed // 2) % 2  # 2 or 3

        district_h = height // num_districts
        district_w = width // num_districts
        room_h = district_h // num_rooms
        room_w = district_w // num_rooms

        if room_h < 3:
            room_h = 3
        if room_w < 3:
            room_w = 3

        themes = ['warehouse', 'maze_like', 'open_pillars', 'house_like']

        # Track all rooms: (district_r, district_c, room_r, room_c) -> (y0, x0, y1, x1)
        all_rooms = {}

        for dr in range(num_districts):
            for dc in range(num_districts):
                dy0 = dr * district_h
                dx0 = dc * district_w

                # Determine district theme
                dist_idx = dr * num_districts + dc
                theme = themes[(dist_idx + seed) % len(themes)]

                # Is this the central district?
                is_central = (dr == num_districts // 2 and dc == num_districts // 2)

                # Carve rooms within this district
                for rr in range(num_rooms):
                    for rc in range(num_rooms):
                        ry0 = dy0 + rr * room_h + 1
                        rx0 = dx0 + rc * room_w + 1
                        ry1 = min(ry0 + room_h - 2, height - 2)
                        rx1 = min(rx0 + room_w - 2, width - 2)

                        if ry1 <= ry0 or rx1 <= rx0:
                            continue

                        # Carve room
                        for y in range(ry0, ry1 + 1):
                            for x in range(rx0, rx1 + 1):
                                if 0 <= y < height and 0 <= x < width:
                                    grid[y, x] = 0

                        all_rooms[(dr, dc, rr, rc)] = (ry0, rx0, ry1, rx1)

                        # Apply theme-specific internal obstacles
                        rw = rx1 - rx0 + 1
                        rh_size = ry1 - ry0 + 1

                        if rw < 3 or rh_size < 3:
                            continue

                        density_mult = 1.5 if is_central else 1.0

                        if theme == 'warehouse':
                            # Horizontal shelf lines
                            for sy in range(ry0 + 2, ry1, 3):
                                for sx in range(rx0 + 1, rx1):
                                    if rng.random() < 0.6 * density_mult:
                                        grid[sy, sx] = 1

                        elif theme == 'maze_like':
                            # Short perpendicular walls
                            num_walls = int(1 + rng.integers(1, max(2, rw // 3)) * density_mult)
                            for _ in range(num_walls):
                                if rng.random() < 0.5:
                                    wy = int(rng.integers(ry0 + 1, ry1))
                                    wlen = int(rng.integers(1, max(2, rw // 2)))
                                    wstart = int(rng.integers(rx0 + 1, max(rx0 + 2, rx1 - wlen)))
                                    for wx in range(wstart, min(wstart + wlen, rx1)):
                                        grid[wy, wx] = 1
                                else:
                                    wx = int(rng.integers(rx0 + 1, rx1))
                                    wlen = int(rng.integers(1, max(2, rh_size // 2)))
                                    wstart = int(rng.integers(ry0 + 1, max(ry0 + 2, ry1 - wlen)))
                                    for wy in range(wstart, min(wstart + wlen, ry1)):
                                        grid[wy, wx] = 1

                        elif theme == 'open_pillars':
                            # Scattered pillars
                            num_pillars = int((rw * rh_size * 0.08) * density_mult)
                            for _ in range(num_pillars):
                                px = int(rng.integers(rx0 + 1, rx1))
                                py = int(rng.integers(ry0 + 1, ry1))
                                grid[py, px] = 1

                        elif theme == 'house_like':
                            # One internal dividing wall with a door
                            if rh_size >= 5:
                                wy = ry0 + rh_size // 2
                                for x in range(rx0, rx1 + 1):
                                    grid[wy, x] = 1
                                # Punch door
                                door_x = int(rng.integers(rx0 + 1, rx1))
                                grid[wy, door_x] = 0
                                if door_x + 1 <= rx1:
                                    grid[wy, door_x + 1] = 0

                # Intra-district connections: spanning tree among rooms in this district
                intra_edges = []
                for rr in range(num_rooms):
                    for rc in range(num_rooms):
                        if rc + 1 < num_rooms:
                            intra_edges.append(((rr, rc), (rr, rc + 1)))
                        if rr + 1 < num_rooms:
                            intra_edges.append(((rr, rc), (rr + 1, rc)))

                rng.shuffle(intra_edges)
                room_index = {
                    (rr, rc): rr * num_rooms + rc
                    for rr in range(num_rooms)
                    for rc in range(num_rooms)
                }
                uf = UnionFind(num_rooms * num_rooms)

                for (a, b) in intra_edges:
                    if uf.union(room_index[a], room_index[b]):
                        r1 = all_rooms.get((dr, dc, a[0], a[1]))
                        r2 = all_rooms.get((dr, dc, b[0], b[1]))
                        if r1 is None or r2 is None:
                            continue
                        _carve_door(grid, r1, r2, a, b, height, width, rng)

        # Inter-district connections: 1-cell corridors between border rooms
        for dr in range(num_districts):
            for dc in range(num_districts):
                # Connect to right neighbor
                if dc + 1 < num_districts:
                    # Pick border rooms: rightmost room in (dr,dc) and leftmost in (dr,dc+1)
                    for rr in range(num_rooms):
                        r1 = all_rooms.get((dr, dc, rr, num_rooms - 1))
                        r2 = all_rooms.get((dr, dc + 1, rr, 0))
                        if r1 and r2:
                            _carve_inter_corridor(grid, r1, r2, 'horizontal', height, width, rng)
                            break

                # Connect to bottom neighbor
                if dr + 1 < num_districts:
                    for rc in range(num_rooms):
                        r1 = all_rooms.get((dr, dc, num_rooms - 1, rc))
                        r2 = all_rooms.get((dr + 1, dc, 0, rc))
                        if r1 and r2:
                            _carve_inter_corridor(grid, r1, r2, 'vertical', height, width, rng)
                            break

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
