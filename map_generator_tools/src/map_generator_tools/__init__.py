"""
map_generator_tools — Reusable building blocks for MAPF map generators.

Provides grid utilities, connectivity repair, corridor carving, room placement,
maze generation, bottleneck injection, density control, and warehouse layouts.

All functions operate on numpy int8 grids where 1=wall, 0=free.
Functions modify grids in-place and accept an explicit numpy RNG.
"""

from map_generator_tools.grid_utils import (
    DIRS4,
    count_free_neighbors,
    create_grid,
    grid_to_string,
    set_borders,
)
from map_generator_tools.connectivity import (
    ensure_connectivity,
    find_connected_components,
    label_connected_regions,
)
from map_generator_tools.corridors import (
    carve_l_corridor,
    carve_straight_line,
    carve_winding_corridor,
)
from map_generator_tools.rooms import (
    add_room_obstacles,
    bsp_split,
    connect_rooms_mst,
    place_rooms_random,
)
from map_generator_tools.maze import (
    build_dfs_maze,
)
from map_generator_tools.bottlenecks import (
    add_bottlenecks,
    add_corridor_obstacles,
    narrow_corridors,
)
from map_generator_tools.density import (
    clamp_density,
    get_density,
)
from map_generator_tools.warehouse import (
    build_dense_warehouse,
    build_warehouse,
)
from map_generator_tools.union_find import UnionFind

__all__ = [
    # grid_utils
    "DIRS4",
    "create_grid",
    "grid_to_string",
    "set_borders",
    "count_free_neighbors",
    # connectivity
    "find_connected_components",
    "ensure_connectivity",
    "label_connected_regions",
    # corridors
    "carve_l_corridor",
    "carve_winding_corridor",
    "carve_straight_line",
    # rooms
    "place_rooms_random",
    "bsp_split",
    "add_room_obstacles",
    "connect_rooms_mst",
    # maze
    "build_dfs_maze",
    # bottlenecks
    "add_bottlenecks",
    "add_corridor_obstacles",
    "narrow_corridors",
    # density
    "clamp_density",
    "get_density",
    # warehouse
    "build_warehouse",
    "build_dense_warehouse",
    # union_find
    "UnionFind",
]
