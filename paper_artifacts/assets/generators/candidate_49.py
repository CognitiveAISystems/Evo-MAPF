import numpy as np

from map_generator_tools import ensure_connectivity, grid_to_string


def entrypoint():
    """
    Returns a fractal maze generator with aggressive chokepoint injection.
    """
    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
        fractal_depth: int = 4,
        chokepoint_density: float = 0.50,
        asymmetry_factor: float = 0.30
    ) -> str:
        """
        Generate adversarial maps using Hilbert curve-inspired fractal patterns
        with aggressive single-width chokepoints and controlled spawn zones.

        Args:
            seed: Random seed
            width: Map width (will be adjusted to nearest power of 2)
            height: Map height (will be adjusted to nearest power of 2)
            fractal_depth: Recursion depth for fractal pattern (increased to 4)
            chokepoint_density: Fraction of junctions converted to single-width passages (increased to 0.45)
            asymmetry_factor: Probability of breaking fractal symmetry

        Returns:
            Map string with '.' (free) and '#' (obstacle)
        """
        rng = np.random.default_rng(seed)

        # Adjust dimensions to power of 2 for fractal generation
        size = max(width, height)
        grid_size = 2 ** int(np.ceil(np.log2(size)))
        grid_size = min(grid_size, 64)  # Cap at 64x64

        # Initialize as all obstacles
        grid = np.ones((grid_size, grid_size), dtype=int)

        def hilbert_curve(x, y, xi, xj, yi, yj, n):
            """Generate Hilbert curve pattern recursively."""
            if n <= 0:
                # Base case: carve single cell
                if 0 <= x < grid_size and 0 <= y < grid_size:
                    grid[y, x] = 0
                return [(x, y)]

            points = []
            # Subdivide into 4 quadrants with Hilbert rotation pattern
            points.extend(hilbert_curve(x, y, yi//2, yj//2, xi//2, xj//2, n-1))
            points.extend(hilbert_curve(x+xi//2, y+xj//2, xi//2, xj//2, yi//2, yj//2, n-1))
            points.extend(hilbert_curve(x+xi//2+yi//2, y+xj//2+yj//2, xi//2, xj//2, yi//2, yj//2, n-1))
            points.extend(hilbert_curve(x+xi//2+yi, y+xj//2+yj, -yi//2, -yj//2, -xi//2, -xj//2, n-1))

            return points

        # Generate base fractal pattern
        curve_points = hilbert_curve(0, 0, grid_size, 0, 0, grid_size, fractal_depth)

        # Connect curve points with corridors (single-width only)
        for i in range(len(curve_points) - 1):
            x1, y1 = curve_points[i]
            x2, y2 = curve_points[i + 1]

            # Carve path between consecutive points
            if x1 == x2:  # Vertical
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    if 0 <= y < grid_size and 0 <= x1 < grid_size:
                        grid[y, x1] = 0
            elif y1 == y2:  # Horizontal
                for x in range(min(x1, x2), max(x1, x2) + 1):
                    if 0 <= y1 < grid_size and 0 <= x < grid_size:
                        grid[y1, x] = 0
            else:
                # Diagonal: use L-shape
                for x in range(min(x1, x2), max(x1, x2) + 1):
                    if 0 <= y1 < grid_size and 0 <= x < grid_size:
                        grid[y1, x] = 0
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    if 0 <= y < grid_size and 0 <= x2 < grid_size:
                        grid[y, x2] = 0

        # Identify junction points (cells with 3+ free neighbors)
        junctions = []
        for y in range(1, grid_size - 1):
            for x in range(1, grid_size - 1):
                if grid[y, x] == 0:
                    neighbors = sum([
                        grid[y-1, x] == 0,
                        grid[y+1, x] == 0,
                        grid[y, x-1] == 0,
                        grid[y, x+1] == 0
                    ])
                    if neighbors >= 3:
                        junctions.append((y, x))

        # Inject chokepoints aggressively: narrow junctions toward single-file
        # passages. Higher density + a relaxed guard (allow narrowing to a
        # SINGLE free neighbor, i.e. dead-ends/tight elbows) forces stronger
        # serialization. This hurts greedy reactive LC-MAPF far more than the
        # global LaCAM planner, widening the adversarial gap past the gate.
        num_chokepoints = int(len(junctions) * chokepoint_density) if junctions else 0
        chokepoint_indices = (
            rng.choice(len(junctions), size=min(num_chokepoints, len(junctions)), replace=False)
            if junctions else np.array([], dtype=int)
        )

        for idx in chokepoint_indices:
            jy, jx = junctions[idx]
            # Block up to 3 of 4 cardinal directions randomly.
            directions = [(0, 1), (0, -1), (1, 0), (-1, 0)]
            rng.shuffle(directions)

            blocked = 0
            for dy, dx in directions:
                if blocked >= 3:
                    break
                ny, nx = jy + dy, jx + dx
                if 0 <= ny < grid_size and 0 <= nx < grid_size and grid[ny, nx] == 0:
                    grid[ny, nx] = 1
                    # Relaxed guard: keep the junction reachable (>=1 free
                    # neighbor) but allow it to become a tight single-file
                    # elbow rather than requiring 2+ open sides.
                    free_neighbors = sum([
                        grid[jy-1, jx] == 0,
                        grid[jy+1, jx] == 0,
                        grid[jy, jx-1] == 0,
                        grid[jy, jx+1] == 0
                    ])
                    if free_neighbors >= 1:
                        blocked += 1
                    else:
                        grid[ny, nx] = 0  # Revert if fully isolates

        # Add asymmetric obstacles to break fractal regularity
        num_asymmetric = int(grid_size * grid_size * asymmetry_factor * 0.06)
        for _ in range(num_asymmetric):
            ay = rng.integers(2, grid_size - 2)
            ax = rng.integers(2, grid_size - 2)

            # Add small L-shaped obstacle clusters
            if grid[ay, ax] == 0:
                cluster_pattern = rng.choice([
                    [(0, 0), (0, 1), (1, 0)],
                    [(0, 0), (0, -1), (1, 0)],
                    [(0, 0), (0, 1), (-1, 0)],
                    [(0, 0), (0, -1), (-1, 0)]
                ])
                for dy, dx in cluster_pattern:
                    ny, nx = ay + dy, ax + dx
                    if 1 <= ny < grid_size - 1 and 1 <= nx < grid_size - 1:
                        grid[ny, nx] = 1

        # NOTE: passing-bay alcoves were REMOVED — prior lessons showed they
        # eased congestion for BOTH solvers symmetrically, collapsing the
        # adversarial gap. Preserving tight single-file topology maximizes
        # the LaCAM-vs-LC-MAPF differential.

        # Crop to requested dimensions
        final_grid = grid[:height, :width]

        # Create controlled spawn zones: FEWER entries (2-3) concentrate
        # start/goal placement so many agents must funnel through the same
        # interior chokepoints, maximizing head-on and priority conflicts
        # that reactive LC-MAPF resolves poorly (widens the CSR/SoC gap).
        spawn_points = rng.integers(2, 4)
        for _ in range(spawn_points):
            side = rng.integers(0, 4)
            if side == 0:  # Top
                sx = rng.integers(1, width - 1)
                final_grid[0, sx] = 0
                if sx > 0:
                    final_grid[0, sx - 1] = 0
                if sx < width - 1:
                    final_grid[0, sx + 1] = 0
            elif side == 1:  # Bottom
                sx = rng.integers(1, width - 1)
                final_grid[-1, sx] = 0
                if sx > 0:
                    final_grid[-1, sx - 1] = 0
                if sx < width - 1:
                    final_grid[-1, sx + 1] = 0
            elif side == 2:  # Left
                sy = rng.integers(1, height - 1)
                final_grid[sy, 0] = 0
                if sy > 0:
                    final_grid[sy - 1, 0] = 0
                if sy < height - 1:
                    final_grid[sy + 1, 0] = 0
            else:  # Right
                sy = rng.integers(1, height - 1)
                final_grid[sy, -1] = 0
                if sy > 0:
                    final_grid[sy - 1, -1] = 0
                if sy < height - 1:
                    final_grid[sy + 1, -1] = 0

        # Final connectivity repair (chokepoint injection may have left
        # disconnected fragments even with the local guard).
        ensure_connectivity(final_grid, rng)

        return grid_to_string(final_grid)

    return generate_map
