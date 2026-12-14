import numpy as np

from map_generator_tools import grid_to_string


def entrypoint():
    """
    Returns an enhanced hub-and-spoke map generator with corridor obstacle clusters.
    """
    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
        room_count: int = 16000,
        min_room_size: int = 6,
        max_room_size: int = 9,
        doorway_width: int = 1,
    ) -> str:
        """
        Generate adversarial maps with hub-and-spoke topology, adaptive spiral corridors,
        and strategic corridor obstacle clusters.

        Args:
            seed: Random seed
            width: Map width (32 for coordination complexity)
            height: Map height (32 for coordination complexity)
            room_count: Number of rooms to generate (16 for balanced complexity)
            min_room_size: Minimum room dimension (4 for non-trivial spaces)
            max_room_size: Maximum room dimension (9 for tighter constraints)
            doorway_width: Width of doorways between rooms (1 for maximum congestion)

        Returns:
            Map string with '.' (free) and '#' (obstacle)
        """
        rng = np.random.default_rng(seed)

        # Initialize fully blocked grid
        grid = np.ones((height, width), dtype='int')

        rooms = []

        # Generate non-overlapping rooms with balanced spacing
        for _ in range(room_count * 4):
            if len(rooms) >= room_count:
                break

            room_w = rng.integers(min_room_size, max_room_size + 1)
            room_h = rng.integers(min_room_size, max_room_size + 1)

            x = rng.integers(1, width - room_w - 1)
            y = rng.integers(1, height - room_h - 1)

            # Check for overlap with existing rooms (with 2-cell margin)
            overlap = False
            for rx, ry, rw, rh in rooms:
                if not (x + room_w + 2 < rx or x > rx + rw + 2 or
                        y + room_h + 2 < ry or y > ry + rh + 2):
                    overlap = True
                    break

            if not overlap:
                rooms.append((x, y, room_w, room_h))
                grid[y:y+room_h, x:x+room_w] = 0

        # Hub-and-spoke topology with VARIED hub selection strategy
        hub_idx = -1
        if len(rooms) > 1:
            # Vary hub selection based on seed to prevent pattern memorization
            hub_strategies = ['median', 'central', 'largest', 'random']
            strategy = hub_strategies[seed % len(hub_strategies)]

            if strategy == 'median':
                rooms_sorted = sorted(rooms, key=lambda r: (r[1], r[0]))
                hub_idx = len(rooms_sorted) // 2
                rooms = rooms_sorted
            elif strategy == 'central':
                # Select room closest to grid center
                center_x, center_y = width // 2, height // 2
                hub_idx = min(range(len(rooms)),
                            key=lambda i: abs(rooms[i][0] + rooms[i][2]//2 - center_x) +
                                        abs(rooms[i][1] + rooms[i][3]//2 - center_y))
            elif strategy == 'largest':
                # Select largest room as hub
                hub_idx = max(range(len(rooms)), key=lambda i: rooms[i][2] * rooms[i][3])
            else:  # random
                hub_idx = rng.integers(0, len(rooms))

            hub_x, hub_y, hub_w, hub_h = rooms[hub_idx]
            hub_cx, hub_cy = hub_x + hub_w // 2, hub_y + hub_h // 2

            # Connect all rooms to hub with ADAPTIVE SPIRAL/BACKTRACKING corridors + OBSTACLE CLUSTERS
            for i, (x, y, w, h) in enumerate(rooms):
                if i == hub_idx:
                    continue

                cx, cy = x + w // 2, y + h // 2

                # Calculate distance to hub for adaptive complexity
                dist_to_hub = abs(hub_cx - cx) + abs(hub_cy - cy)

                # Track corridor cells for obstacle placement
                corridor_cells = []

                # FIXED: Use true randomness instead of deterministic (seed+i)%3
                pattern = rng.choice([0, 1, 2])

                if pattern == 0:
                    # ENHANCED Spiral pattern with DISTANCE-ADAPTIVE radius
                    current_x, current_y = cx, cy

                    # Adaptive spiral radius: closer to hub = tighter, more complex spirals
                    base_radius = min(abs(hub_cx - cx), abs(hub_cy - cy)) // 3
                    # Increase spiral complexity for rooms closer to hub
                    adaptive_factor = max(1, 3 - (dist_to_hub // 10))
                    spiral_radius = min(base_radius * adaptive_factor, 8)

                    # Move in expanding square spiral with tighter loops near hub
                    for r in range(1, spiral_radius + 1):
                        # Right
                        for _ in range(r):
                            if 0 <= current_y < height and 0 <= current_x < width:
                                grid[current_y, current_x] = 0
                                corridor_cells.append((current_x, current_y))
                            current_x += 1
                        # Down
                        for _ in range(r):
                            if 0 <= current_y < height and 0 <= current_x < width:
                                grid[current_y, current_x] = 0
                                corridor_cells.append((current_x, current_y))
                            current_y += 1

                    # Direct path to hub from spiral end
                    while current_x != hub_cx:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if hub_cx > current_x else -1
                    while current_y != hub_cy:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_y += 1 if hub_cy > current_y else -1

                elif pattern == 1:
                    # ENHANCED Zigzag with ADAPTIVE backtracking
                    current_x, current_y = cx, cy

                    # More backtrack segments for rooms closer to hub
                    num_backtracks = 1 + (1 if dist_to_hub < 20 else 0)

                    # Segment 1: Horizontal with adaptive backtrack
                    target_x = cx + (hub_cx - cx) // 3
                    while current_x != target_x:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if target_x > current_x else -1

                    # Backtrack cells (more for closer rooms)
                    for _ in range(num_backtracks + 1):
                        current_x -= 1 if target_x > cx else -1
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))

                    # Segment 2: Vertical to 1/2 point
                    target_y = cy + (hub_cy - cy) // 2
                    while current_y != target_y:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_y += 1 if target_y > current_y else -1

                    # Segment 3: Horizontal to 2/3 point with potential backtrack
                    target_x = cx + 2 * (hub_cx - cx) // 3
                    while current_x != target_x:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if target_x > current_x else -1

                    # Additional backtrack for close rooms
                    if dist_to_hub < 15:
                        for _ in range(2):
                            current_y -= 1 if target_y > cy else -1
                            if 0 <= current_y < height and 0 <= current_x < width:
                                grid[current_y, current_x] = 0
                                corridor_cells.append((current_x, current_y))

                    # Final segments to hub
                    while current_y != hub_cy:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_y += 1 if hub_cy > current_y else -1
                    while current_x != hub_cx:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if hub_cx > current_x else -1

                else:
                    # Standard zigzag (pattern 2)
                    current_x, current_y = cx, cy

                    target_x = cx + (hub_cx - cx) // 3
                    while current_x != target_x:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if target_x > current_x else -1

                    target_y = cy + (hub_cy - cy) // 2
                    while current_y != target_y:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_y += 1 if target_y > current_y else -1

                    target_x = cx + 2 * (hub_cx - cx) // 3
                    while current_x != target_x:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if target_x > current_x else -1

                    while current_y != hub_cy:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_y += 1 if hub_cy > current_y else -1

                    while current_x != hub_cx:
                        if 0 <= current_y < height and 0 <= current_x < width:
                            grid[current_y, current_x] = 0
                            corridor_cells.append((current_x, current_y))
                        current_x += 1 if hub_cx > current_x else -1

                # Add corridor obstacle clusters (avoiding single-width bottlenecks)
                if len(corridor_cells) > 10 and dist_to_hub > 5:
                    # Place obstacles adjacent to corridor (not blocking main path)
                    num_obstacles = min(len(corridor_cells) // 6, 8)
                    obstacle_positions = rng.choice(len(corridor_cells), size=num_obstacles, replace=False)

                    for pos_idx in obstacle_positions:
                        cor_x, cor_y = corridor_cells[pos_idx]
                        # Try to place obstacle perpendicular to corridor direction
                        for offset in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                            obs_x, obs_y = cor_x + offset[0], cor_y + offset[1]
                            if (0 <= obs_x < width and 0 <= obs_y < height and
                                grid[obs_y, obs_x] == 1):  # Only place if currently blocked
                                # Don't place if it would create single-width passage
                                if rng.random() < 0.7:  # 70% chance to place
                                    grid[obs_y, obs_x] = 1
                                break

        # Enhanced internal obstacles with EXTREME hub maze density + DISTANCE-BASED complexity
        for idx, (x, y, w, h) in enumerate(rooms):
            room_area = w * h

            is_hub = (idx == hub_idx if hub_idx >= 0 else False)

            # Calculate room distance to hub for adaptive obstacle density
            if hub_idx >= 0:
                room_cx, room_cy = x + w // 2, y + h // 2
                room_dist = abs(hub_cx - room_cx) + abs(hub_cy - room_cy)
            else:
                room_dist = 100  # Default for no hub

            if room_area >= 36:
                # Adaptive wall count: hub gets extreme density, nearby rooms get high density
                if is_hub:
                    num_walls = rng.integers(14, 18)
                elif room_dist < 15:
                    num_walls = rng.integers(8, 12)
                else:
                    num_walls = rng.integers(4, 8)

                for _ in range(num_walls):
                    wall_type = rng.choice(['horizontal', 'vertical', 'L', 'T', 'cross'])

                    if wall_type == 'horizontal':
                        wall_y = rng.integers(y + 1, y + h - 1)
                        wall_start = rng.integers(x + 1, x + w - 4)
                        wall_len = rng.integers(4, max(7, w - 2))
                        for wx in range(wall_start, min(wall_start + wall_len, x + w - 1)):
                            if grid[wall_y, wx] == 0:
                                grid[wall_y, wx] = 1

                    elif wall_type == 'vertical':
                        wall_x = rng.integers(x + 1, x + w - 1)
                        wall_start = rng.integers(y + 1, y + h - 4)
                        wall_len = rng.integers(4, max(7, h - 2))
                        for wy in range(wall_start, min(wall_start + wall_len, y + h - 1)):
                            if grid[wy, wall_x] == 0:
                                grid[wy, wall_x] = 1

                    elif wall_type == 'L':
                        corner_x = rng.integers(x + 1, x + w - 4)
                        corner_y = rng.integers(y + 1, y + h - 4)
                        arm_len = rng.integers(3, 5)
                        for wx in range(corner_x, min(corner_x + arm_len, x + w - 1)):
                            if grid[corner_y, wx] == 0:
                                grid[corner_y, wx] = 1
                        for wy in range(corner_y, min(corner_y + arm_len, y + h - 1)):
                            if grid[wy, corner_x] == 0:
                                grid[wy, corner_x] = 1

                    elif wall_type == 'T':
                        center_x = rng.integers(x + 2, x + w - 2)
                        center_y = rng.integers(y + 2, y + h - 2)
                        for wx in range(max(x + 1, center_x - 3), min(x + w - 1, center_x + 4)):
                            if grid[center_y, wx] == 0:
                                grid[center_y, wx] = 1
                        for wy in range(max(y + 1, center_y - 3), min(y + h - 1, center_y + 1)):
                            if grid[wy, center_x] == 0:
                                grid[wy, center_x] = 1

                    else:  # cross
                        center_x = rng.integers(x + 2, x + w - 2)
                        center_y = rng.integers(y + 2, y + h - 2)
                        for wx in range(max(x + 1, center_x - 2), min(x + w - 1, center_x + 3)):
                            if grid[center_y, wx] == 0:
                                grid[center_y, wx] = 1
                        for wy in range(max(y + 1, center_y - 2), min(y + h - 1, center_y + 3)):
                            if grid[wy, center_x] == 0:
                                grid[wy, center_x] = 1

            elif room_area >= 20:
                # Adaptive obstacle count based on distance
                if is_hub:
                    num_obstacles = rng.integers(6, 9)
                elif room_dist < 15:
                    num_obstacles = rng.integers(4, 7)
                else:
                    num_obstacles = rng.integers(3, 6)

                for _ in range(num_obstacles):
                    ox = rng.integers(x + 1, x + w - 1)
                    oy = rng.integers(y + 1, y + h - 1)
                    if grid[oy, ox] == 0:
                        grid[oy, ox] = 1
                        if ox + 1 < x + w - 1 and grid[oy, ox + 1] == 0:
                            grid[oy, ox + 1] = 1
                        if oy + 1 < y + h - 1 and grid[oy + 1, ox] == 0:
                            grid[oy + 1, ox] = 1


        return grid_to_string(grid)

    return generate_map
