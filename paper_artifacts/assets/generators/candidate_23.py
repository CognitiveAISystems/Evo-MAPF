import numpy as np

from map_generator_tools import (
    ensure_connectivity,
    find_connected_components,
    grid_to_string,
)


def entrypoint():
    """
    Returns an organic noise-based island map generator.
    Uses octave sum of sine waves to generate terrain,
    connects components via MST corridors, and adds chokepoints.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Generate 2D noise via octave sum of sine waves (pure numpy)
        noise = np.zeros((height, width), dtype=np.float64)
        num_octaves = 3 + seed % 2  # 3-4 octaves

        for octave in range(num_octaves):
            freq = (2.0 ** octave) * 0.1
            amplitude = 1.0 / (1.5 ** octave)

            # Random phase shifts for this octave
            phase_x = rng.random() * 2 * np.pi
            phase_y = rng.random() * 2 * np.pi
            angle = rng.random() * np.pi  # rotation for variety

            for y in range(height):
                for x in range(width):
                    # Rotated coordinates for more natural patterns
                    rx = x * np.cos(angle) + y * np.sin(angle)
                    ry = -x * np.sin(angle) + y * np.cos(angle)
                    val = np.sin(rx * freq + phase_x) + np.sin(ry * freq + phase_y)
                    noise[y, x] += val * amplitude

        # Normalize to [0, 1]
        nmin, nmax = noise.min(), noise.max()
        if nmax > nmin:
            noise = (noise - nmin) / (nmax - nmin)

        # Threshold to ~48-58% obstacles (denser -> more congestion for LC-MAPF)
        threshold = 0.48 + (seed % 3) * 0.05  # 0.48-0.58
        grid = np.zeros((height, width), dtype=np.int8)
        grid[noise < threshold] = 1  # below threshold = obstacle

        # Ensure borders have some free cells
        for y in [0, height - 1]:
            for x in range(0, width, 3):
                if x < width:
                    grid[y, x] = 0
        for x in [0, width - 1]:
            for y in range(0, height, 3):
                if y < height:
                    grid[y, x] = 0

        # Find connected components via library BFS (convert to lists for indexing)
        components = [list(comp) for comp in find_connected_components(grid)]

        if len(components) == 0:
            # Fallback: carve center
            cy, cx = height // 2, width // 2
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        grid[ny, nx] = 0
            components = [[(cy + dy, cx + dx) for dy in range(-2, 3) for dx in range(-2, 3)
                          if 0 <= cy + dy < height and 0 <= cx + dx < width]]

        # Compute centroids
        centroids = []
        for comp in components:
            cy = sum(p[0] for p in comp) / len(comp)
            cx = sum(p[1] for p in comp) / len(comp)
            centroids.append((cy, cx))

        # Connect components via MST of centroids using Prim's
        if len(components) > 1:
            in_mst = [False] * len(components)
            in_mst[0] = True
            mst_edges = []

            for _ in range(len(components) - 1):
                best_dist = float('inf')
                best_edge = None
                for i in range(len(components)):
                    if not in_mst[i]:
                        continue
                    for j in range(len(components)):
                        if in_mst[j]:
                            continue
                        dist = abs(centroids[i][0] - centroids[j][0]) + abs(centroids[i][1] - centroids[j][1])
                        if dist < best_dist:
                            best_dist = dist
                            best_edge = (i, j)
                if best_edge:
                    mst_edges.append(best_edge)
                    in_mst[best_edge[1]] = True

            # Carve L-shaped corridors along MST edges (1-2 cells wide)
            corridor_junctions = []
            for i, j in mst_edges:
                # Pick a cell from each component close to centroid
                c1 = min(components[i], key=lambda p: abs(p[0] - centroids[i][0]) + abs(p[1] - centroids[i][1]))
                c2 = min(components[j], key=lambda p: abs(p[0] - centroids[j][0]) + abs(p[1] - centroids[j][1]))

                y1, x1 = c1
                y2, x2 = c2

                corridor_width = 1  # force single-cell corridors for head-on conflicts

                # Horizontal leg
                for x in range(min(x1, x2), max(x1, x2) + 1):
                    for cw in range(corridor_width):
                        cy = y1 + cw
                        if 0 <= cy < height and 0 <= x < width:
                            grid[cy, x] = 0

                # Vertical leg
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    for cw in range(corridor_width):
                        cx = x2 + cw
                        if 0 <= y < height and 0 <= cx < width:
                            grid[y, cx] = 0

                # Record junction point
                corridor_junctions.append((y1, x2))

            # Add chokepoints at 50% of corridor junctions (more bottlenecks)
            num_choke = max(1, int(len(corridor_junctions) * 0.5))
            if corridor_junctions:
                choke_indices = rng.choice(len(corridor_junctions), size=min(num_choke, len(corridor_junctions)), replace=False)
                for idx in choke_indices:
                    jy, jx = corridor_junctions[idx]
                    # Place obstacle adjacent to junction
                    for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                        ny, nx = jy + dy, jx + dx
                        if 0 <= ny < height and 0 <= nx < width and grid[ny, nx] == 0:
                            # Check it won't disconnect
                            neighbors_free = 0
                            for ddy, ddx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                                nny, nnx = ny + ddy, nx + ddx
                                if 0 <= nny < height and 0 <= nnx < width and grid[nny, nnx] == 0:
                                    neighbors_free += 1
                            if neighbors_free >= 3:
                                grid[ny, nx] = 1
                                break

            # Pinch wide passages down to single-cell width to force serialization.
            # Scan interior; where a free cell has 4 free neighbors (open plaza),
            # occasionally drop a pillar to create local narrowing without disconnecting.
            for py in range(1, height - 1):
                for px in range(1, width - 1):
                    if grid[py, px] != 0:
                        continue
                    free_n = 0
                    for ddy, ddx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        if grid[py + ddy, px + ddx] == 0:
                            free_n += 1
                    # Only pinch fully-open cells, at moderate rate, checkerboard-biased
                    if free_n == 4 and ((py + px) % 2 == 0) and rng.random() < 0.30:
                        grid[py, px] = 1

        # Final connectivity check
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
