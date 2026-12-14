"""Room placement and BSP tree utilities.

Patterns extracted from 14+ programs (place_rooms_random) and 21 programs (bsp_split).
"""

from __future__ import annotations

import numpy as np

from map_generator_tools.corridors import carve_l_corridor


def place_rooms_random(
    grid: np.ndarray,
    rng: np.random.Generator,
    *,
    num_rooms: int = 12,
    min_size: int = 3,
    max_size: int = 6,
    margin: int = 1,
    max_attempts_factor: int = 60,
) -> list[tuple[int, int, int, int]]:
    """Place non-overlapping rectangular rooms on the grid.

    Each room is carved as free space (0). Rooms are placed with a *margin*
    gap to prevent direct adjacency.

    Args:
        grid: 2-D numpy array (modified in-place).
        rng: Numpy random generator.
        num_rooms: Target number of rooms.
        min_size: Minimum room width/height.
        max_size: Maximum room width/height.
        margin: Minimum gap between rooms.
        max_attempts_factor: Max placement attempts = num_rooms * this factor.

    Returns:
        List of (x, y, w, h) tuples for each placed room.
    """
    height, width = grid.shape
    rooms: list[tuple[int, int, int, int]] = []

    for _ in range(num_rooms * max_attempts_factor):
        if len(rooms) >= num_rooms:
            break

        room_w = int(rng.integers(min_size, max_size + 1))
        room_h = int(rng.integers(min_size, max_size + 1))

        x = int(rng.integers(1, max(2, width - room_w - 1)))
        y = int(rng.integers(1, max(2, height - room_h - 1)))

        overlap = False
        for rx, ry, rw, rh in rooms:
            if not (
                x + room_w + margin < rx
                or x > rx + rw + margin
                or y + room_h + margin < ry
                or y > ry + rh + margin
            ):
                overlap = True
                break

        if not overlap:
            rooms.append((x, y, room_w, room_h))
            grid[y : y + room_h, x : x + room_w] = 0

    # Fallback: ensure at least 2 rooms
    if len(rooms) < 2:
        grid[2 : height // 3, 2 : width // 3] = 0
        rooms.append((2, 2, width // 3 - 2, height // 3 - 2))
        grid[height // 2 : height - 2, width // 2 : width - 2] = 0
        rooms.append(
            (width // 2, height // 2, width - 2 - width // 2, height - 2 - height // 2)
        )

    return rooms


def bsp_split(
    rng: np.random.Generator,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    max_depth: int = 4,
    min_size: int = 8,
) -> list[tuple[int, int, int, int]]:
    """Recursively split a rectangle via binary space partitioning.

    Args:
        rng: Numpy random generator.
        x0, y0: Top-left corner of the area to split.
        x1, y1: Bottom-right corner (exclusive).
        max_depth: Maximum recursion depth.
        min_size: Minimum dimension to allow further splitting.

    Returns:
        List of (x0, y0, x1, y1) leaf rectangles.
    """
    leaves: list[tuple[int, int, int, int]] = []

    def _split(x0: int, y0: int, x1: int, y1: int, depth: int) -> None:
        w = x1 - x0
        h = y1 - y0
        if depth >= max_depth or (w < min_size and h < min_size):
            leaves.append((x0, y0, x1, y1))
            return
        if w > h and w >= min_size + 2:
            # Vertical split
            margin = min(4, w // 3)
            split_x = int(rng.integers(x0 + margin, max(x0 + margin + 1, x1 - margin)))
            _split(x0, y0, split_x, y1, depth + 1)
            _split(split_x, y0, x1, y1, depth + 1)
        elif h >= min_size + 2:
            # Horizontal split
            margin = min(4, h // 3)
            split_y = int(rng.integers(y0 + margin, max(y0 + margin + 1, y1 - margin)))
            _split(x0, y0, x1, split_y, depth + 1)
            _split(x0, split_y, x1, y1, depth + 1)
        else:
            leaves.append((x0, y0, x1, y1))

    _split(x0, y0, x1, y1, 0)
    return leaves


def connect_rooms_mst(
    grid: np.ndarray,
    rooms: list[tuple[int, int, int, int]],
) -> None:
    """Connect rooms via L-shaped corridors using a greedy MST (Prim's).

    Each room is represented by its center. Rooms are connected one at a time
    to the closest already-connected room.

    Args:
        grid: 2-D numpy array (modified in-place).
        rooms: List of (x, y, w, h) room tuples.
    """
    if len(rooms) < 2:
        return

    centers = [(x + w // 2, y + h // 2) for x, y, w, h in rooms]
    connected = {0}
    remaining = set(range(1, len(rooms)))

    while remaining:
        best_dist = float("inf")
        best_pair = None
        for ci in connected:
            for ri in remaining:
                cx1, cy1 = centers[ci]
                cx2, cy2 = centers[ri]
                dist = abs(cy1 - cy2) + abs(cx1 - cx2)
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (ci, ri)

        if best_pair is None:
            break

        ci, ri = best_pair
        connected.add(ri)
        remaining.discard(ri)

        cx1, cy1 = centers[ci]
        cx2, cy2 = centers[ri]
        carve_l_corridor(grid, cy1, cx1, cy2, cx2)


def add_room_obstacles(
    grid: np.ndarray,
    rooms: list[tuple[int, int, int, int]],
    rng: np.random.Generator,
    *,
    patterns: tuple[str, ...] = ("pillar", "L", "wall", "cross", "T"),
    min_area: int = 12,
) -> None:
    """Add structured obstacles inside rooms.

    Args:
        grid: 2-D numpy array (modified in-place).
        rooms: List of (x, y, w, h) room tuples.
        rng: Numpy random generator.
        patterns: Obstacle pattern names to choose from.
        min_area: Minimum room area to receive obstacles.
    """
    height, width = grid.shape

    for x, y, w, h in rooms:
        area = w * h
        if area < min_area:
            continue

        num_obs = int(rng.integers(2, max(3, area // 4)))
        for _ in range(num_obs):
            pattern = str(rng.choice(list(patterns)))

            if pattern == "wall" and h > 3:
                # Horizontal partial wall
                wy = int(rng.integers(y + 1, y + h - 1))
                wlen = int(rng.integers(2, max(3, w - 1)))
                wstart = int(rng.integers(x, max(x + 1, x + w - wlen)))
                gap = int(rng.integers(0, wlen))
                for wx in range(wstart, min(wstart + wlen, x + w)):
                    if wx - wstart != gap and 0 <= wy < height and 0 <= wx < width and grid[wy, wx] == 0:
                        grid[wy, wx] = 1

            elif pattern == "L" and w > 3 and h > 3:
                cx = int(rng.integers(x + 1, max(x + 2, x + w - 2)))
                cy = int(rng.integers(y + 1, max(y + 2, y + h - 2)))
                arm = int(rng.integers(2, 4))
                for wx in range(cx, min(cx + arm, x + w)):
                    if 0 <= cy < height and 0 <= wx < width and grid[cy, wx] == 0:
                        grid[cy, wx] = 1
                for wy in range(cy + 1, min(cy + arm, y + h)):
                    if 0 <= wy < height and 0 <= cx < width and grid[wy, cx] == 0:
                        grid[wy, cx] = 1

            elif pattern == "T" and w > 3 and h > 3:
                cx = int(rng.integers(x + 1, max(x + 2, x + w - 1)))
                cy = int(rng.integers(y + 1, max(y + 2, y + h - 1)))
                for wx in range(max(x, cx - 2), min(x + w, cx + 3)):
                    if 0 <= cy < height and 0 <= wx < width and grid[cy, wx] == 0:
                        grid[cy, wx] = 1
                for wy in range(cy + 1, min(y + h, cy + 3)):
                    if 0 <= wy < height and 0 <= cx < width and grid[wy, cx] == 0:
                        grid[wy, cx] = 1

            elif pattern == "cross" and w > 4 and h > 4:
                cx = int(rng.integers(x + 2, max(x + 3, x + w - 2)))
                cy = int(rng.integers(y + 2, max(y + 3, y + h - 2)))
                for wx in range(max(x + 1, cx - 2), min(x + w - 1, cx + 3)):
                    if 0 <= cy < height and 0 <= wx < width and grid[cy, wx] == 0:
                        grid[cy, wx] = 1
                for wy in range(max(y + 1, cy - 2), min(y + h - 1, cy + 3)):
                    if 0 <= wy < height and 0 <= cx < width and grid[wy, cx] == 0:
                        grid[wy, cx] = 1

            else:
                # Pillar fallback
                px = int(rng.integers(x, x + w))
                py = int(rng.integers(y, y + h))
                if 0 <= py < height and 0 <= px < width and grid[py, px] == 0:
                    grid[py, px] = 1
