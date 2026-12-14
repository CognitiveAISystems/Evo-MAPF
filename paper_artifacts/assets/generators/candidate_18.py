import numpy as np

from map_generator_tools import ensure_connectivity, grid_to_string


def entrypoint():
    """
    Returns a concentric rings + radial spokes map generator.
    Draws concentric rectangular obstacle rings around center,
    cuts radial spoke passages, punches asymmetric gaps, and
    adds pillar obstacles in arc segments.
    """

    def generate_map(
        seed: int,
        width: int = 32,
        height: int = 32,
    ) -> str:
        rng = np.random.default_rng(seed)

        # Start with all free
        grid = np.zeros((height, width), dtype=np.int8)

        cy, cx = height // 2, width // 2
        num_rings = 4 + seed % 3  # 4-6 (denser)
        max_radius = min(cy, cx) - 1

        # Ring radii evenly spaced from center outward
        ring_radii = []
        spacing = max(2, max_radius // (num_rings + 1))
        for i in range(num_rings):
            r = spacing * (i + 1)
            if r < max_radius:
                ring_radii.append(r)

        # Draw rectangular rings (thickness 1-2)
        ring_thickness = 1 + seed % 2  # 1-2
        for r in ring_radii:
            y0 = max(0, cy - r)
            y1 = min(height - 1, cy + r)
            x0 = max(0, cx - r)
            x1 = min(width - 1, cx + r)
            for t in range(ring_thickness):
                # Top edge
                if y0 + t < height:
                    for x in range(x0, x1 + 1):
                        if 0 <= x < width:
                            grid[y0 + t, x] = 1
                # Bottom edge
                if y1 - t >= 0:
                    for x in range(x0, x1 + 1):
                        if 0 <= x < width:
                            grid[y1 - t, x] = 1
                # Left edge
                if x0 + t < width:
                    for y in range(y0, y1 + 1):
                        if 0 <= y < height:
                            grid[y, x0 + t] = 1
                # Right edge
                if x1 - t >= 0:
                    for y in range(y0, y1 + 1):
                        if 0 <= y < height:
                            grid[y, x1 - t] = 1

        # Cut radial spoke passages through all rings (mostly single-width for congestion)
        num_spokes = 3 + seed % 3  # 3-5 (fewer routes = more contention)
        spoke_width = 1  # single-width corridors force priority conflicts

        # Distribute spokes around center (approximate angles via directions)
        spoke_dirs = []
        for s in range(num_spokes):
            angle = 2 * np.pi * s / num_spokes + rng.random() * 0.3
            dy = np.sin(angle)
            dx = np.cos(angle)
            spoke_dirs.append((dy, dx))

        for dy, dx in spoke_dirs:
            # Trace from center outward
            for step in range(1, max_radius + 2):
                for sw in range(spoke_width):
                    # Main direction
                    sy = int(round(cy + dy * step))
                    sx = int(round(cx + dx * step))
                    # Offset perpendicular for width
                    perp_dy = -dx
                    perp_dx = dy
                    py = int(round(sy + perp_dy * sw))
                    px = int(round(sx + perp_dx * sw))
                    if 0 <= py < height and 0 <= px < width:
                        grid[py, px] = 0

        # Punch minimal extra gaps per ring (keep rings restrictive)
        for r in ring_radii:
            num_gaps = int(rng.integers(0, 2))  # 0-1 (force contention through spokes)
            for _ in range(num_gaps):
                # Pick a random side and position
                side = int(rng.integers(0, 4))
                y0 = max(0, cy - r)
                y1 = min(height - 1, cy + r)
                x0 = max(0, cx - r)
                x1 = min(width - 1, cx + r)
                gap_len = 2 + int(rng.integers(0, 3))  # 2-4 cells

                if side == 0:  # top
                    gx = int(rng.integers(x0 + 1, max(x0 + 2, x1 - gap_len)))
                    for t in range(ring_thickness):
                        for g in range(gap_len):
                            if 0 <= y0 + t < height and 0 <= gx + g < width:
                                grid[y0 + t, gx + g] = 0
                elif side == 1:  # bottom
                    gx = int(rng.integers(x0 + 1, max(x0 + 2, x1 - gap_len)))
                    for t in range(ring_thickness):
                        for g in range(gap_len):
                            if 0 <= y1 - t < height and 0 <= gx + g < width:
                                grid[y1 - t, gx + g] = 0
                elif side == 2:  # left
                    gy = int(rng.integers(y0 + 1, max(y0 + 2, y1 - gap_len)))
                    for t in range(ring_thickness):
                        for g in range(gap_len):
                            if 0 <= gy + g < height and 0 <= x0 + t < width:
                                grid[gy + g, x0 + t] = 0
                else:  # right
                    gy = int(rng.integers(y0 + 1, max(y0 + 2, y1 - gap_len)))
                    for t in range(ring_thickness):
                        for g in range(gap_len):
                            if 0 <= gy + g < height and 0 <= x1 - t < width:
                                grid[gy + g, x1 - t] = 0

        # Place pillar obstacles in arc segments between spokes
        for y in range(height):
            for x in range(width):
                if grid[y, x] == 0:
                    dy_c = y - cy
                    dx_c = x - cx
                    dist = abs(dy_c) + abs(dx_c)
                    # Only in mid-ring areas (not too close to center or edges)
                    if dist > 3 and dist < max_radius - 1:
                        # Check if far from any spoke
                        near_spoke = False
                        for sdy, sdx in spoke_dirs:
                            # Project onto spoke direction
                            proj = dy_c * sdy + dx_c * sdx
                            if proj > 0:
                                # Perpendicular distance
                                perp = abs(dy_c * sdx - dx_c * sdy)
                                if perp < spoke_width + 1:
                                    near_spoke = True
                                    break
                        # Higher density pillars create maze-like congestion pockets
                        if not near_spoke and rng.random() < 0.22:
                            grid[y, x] = 1

        # Add a central obstacle cluster to force detours through the hub area
        hub_r = max(1, max_radius // 6)
        for y in range(cy - hub_r, cy + hub_r + 1):
            for x in range(cx - hub_r, cx + hub_r + 1):
                if 0 <= y < height and 0 <= x < width:
                    # Checkerboard-ish pillars in the core
                    if (y + x) % 2 == 0 and rng.random() < 0.5:
                        grid[y, x] = 1

        # Narrow bottleneck: place obstacle pairs near spoke exits on outer ring
        if ring_radii:
            outer = ring_radii[-1]
            for sdy, sdx in spoke_dirs:
                by = int(round(cy + sdy * (outer + 1)))
                bx = int(round(cx + sdx * (outer + 1)))
                # place a perpendicular pinch on one side only (asymmetric)
                perp_dy = -sdx
                perp_dx = sdy
                py = int(round(by + perp_dy))
                px = int(round(bx + perp_dx))
                if 0 <= py < height and 0 <= px < width and rng.random() < 0.4:
                    grid[py, px] = 1

        # Ensure connectivity
        ensure_connectivity(grid, rng)

        return grid_to_string(grid)

    return generate_map
