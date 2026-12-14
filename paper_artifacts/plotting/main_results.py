"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


FIGURE_DIR = ROOT / "build/figures"


FAMILY_ORDER = [
    "sparse_maze",
    "empty_room",
    "dense_maze",
    "dense_room",
    "dense_warehouse",
    "ost003d",
]


DISPLAY_FAMILY_ORDER = [
    "empty_room",
    "dense_room",
    "ost003d",
    "dense_warehouse",
    "sparse_maze",
    "dense_maze",
]


FAMILY_LABELS = {
    "sparse_maze": "Sparse Maze",
    "empty_room": "Empty Room",
    "dense_maze": "Dense Maze",
    "dense_room": "Dense Room",
    "dense_warehouse": "Dense Warehouse",
    "ost003d": "ost003d",
}


METHOD_ORDER = [
    "lacam3_30s_seed0",
    "magat_unshielded",
    "hmagat_unshielded",
    "mapfgpt_ddg_2m",
    "base_init_800k",
    "evolved2",
]


METHOD_LABELS = {
    "lacam3_30s_seed0": "LaCAM3",
    "magat_unshielded": "MAGAT+",
    "hmagat_unshielded": "H-MAGAT",
    "mapfgpt_ddg_2m": "MAPF-GPT-DDG",
    "base_init_800k": "LC-MAPF",
    "evolved2": "Evo-MAPF",
}


BRANDED_COLORS = {
    "LaCAM3": "#277EB6",
    "MAGAT+": "#DF4F98",
    "H-MAGAT": "#D99A13",
    "MAPF-GPT-DDG": "#00A6B8",
    "LC-MAPF": "#B86B65",
}


EVO_CORE_COLOR = "#6D28D9"


EVO_HIGHLIGHT_COLOR = "#F0ABFC"


EVO_CONFIDENCE_COLOR = "#9662C0"


BRANDED_AXES_BACKGROUND = "#F4F7F8"


BRANDED_GRID_COLOR = "#C2CDD1"


BRANDED_BORDER_COLOR = "#8FA4AD"


BRANDED_TEXT_COLOR = "#24343A"


BRANDED_FONT_DIR = ROOT / "assets/fonts"


BRANDED_FONT_FAMILY = "JetBrains Mono"


BRANDED_CORNER_RADIUS_IN = 0.16


@dataclass(frozen=True)
class BrandedStyle:
    name: str
    base_font_size: float
    tick_label_size: float
    title_font_size: float
    axis_label_font_size: float
    legend_font_size: float
    annotation_font_size: float
    tick_pad: float | None
    tick_width: float | None
    tick_length: float | None
    max_x_labels: int | None
    max_y_labels: int | None
    grid_linewidth: float
    border_linewidth: float
    reference_linewidth: float
    comparator_linewidth: float
    comparator_marker_area: float
    legend_marker_size: float
    annotation_stroke_width: float
    evo_core_linewidth: float
    evo_highlight_linewidth: float
    evo_marker_area: float
    evo_marker_edgewidth: float
    evo_legend_marker_size: float


PAPER_BRANDED_STYLE = BrandedStyle(
    name="paper",
    base_font_size=20,
    tick_label_size=16,
    title_font_size=26,
    axis_label_font_size=24,
    legend_font_size=22,
    annotation_font_size=22,
    tick_pad=0.1,
    tick_width=1.2,
    tick_length=5.0,
    max_x_labels=6,
    max_y_labels=7,
    grid_linewidth=1.0,
    border_linewidth=1.2,
    reference_linewidth=1.6,
    comparator_linewidth=2.0,
    comparator_marker_area=80.0,
    legend_marker_size=16.0,
    annotation_stroke_width=3.0,
    evo_core_linewidth=6.0,
    evo_highlight_linewidth=2.0,
    evo_marker_area=210.0,
    evo_marker_edgewidth=1.4,
    evo_legend_marker_size=20.0,
)


TickAxisOverride = tuple[tuple[float, ...], tuple[str, ...]]


TickOverrides = dict[
    str,
    dict[str, dict[str, TickAxisOverride | None]],
]


PAPER_TICK_OVERRIDES: TickOverrides = {
    "empty_room": {
        "success_rate": {
            "x": (
                (32, 64, 96, 128, 160, 192, 224),
                ("32", "64", "96", "128", "160", "192", "224"),
            ),
            "y": (
                (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"),
            ),
        },
        "relative_soc_mean": {
            "x": None,
            "y": None,
        },
        "relative_soc_unfiltered_mean": {
            "x": (
                (32, 64, 96, 128, 160, 192, 224),
                ("32", "64", "96", "128", "160", "192", "224"),
            ),
            "y": (
                (2, 4, 6, 8, 10, 12, 14, 16, 18),
                ("2", "4", "6", "8", "10", "12", "14", "16", "18"),
            ),
        },
        "collision_mean": {
            "x": (
                (32, 64, 96, 128, 160, 192, 224),
                ("32", "64", "96", "128", "160", "192", "224"),
            ),
            "y": (
                (1e1, 1e2, 1e3, 1e4, 1e5),
                ("10¹", "10²", "10³", "10⁴", "10⁵"),
            ),
        },
    },
    "dense_room": {
        "success_rate": {
            "x": (
                (32, 64, 96, 128),
                ("32", "64", "96", "128"),
            ),
            "y": (
                (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"),
            ),
        },
        "relative_soc_mean": {
            "x": None,
            "y": None,
        },
        "relative_soc_unfiltered_mean": {
            "x": (
                (32, 64, 96, 128),
                ("32", "64", "96", "128"),
            ),
            "y": (
                (1, 3, 5, 7, 9, 11),
                ("1", "3", "5", "7", "9", "11"),
            ),
        },
        "collision_mean": {
            "x": (
                (32, 64, 96, 128),
                ("32", "64", "96", "128"),
            ),
            "y": (
                (1e1, 1e2, 1e3, 1e4, 1e5),
                ("10¹", "10²", "10³", "10⁴", "10⁵"),
            ),
        },
    },
    "ost003d": {
        "success_rate": {
            "x": (
                (64, 96, 128, 160, 192, 256, 384, 512),
                ("64", "", "128", "", "192", "256", "384", "512"),
            ),
            "y": (
                (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"),
            ),
        },
        "relative_soc_mean": {
            "x": None,
            "y": None,
        },
        "relative_soc_unfiltered_mean": {
            "x": (
                (64, 96, 128, 160, 192, 256, 384, 512),
                ("64", "", "128", "", "192", "256", "384", "512"),
            ),
            "y": (
                (1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0),
                # ("1.0", "", "1.2", "", "1.4", "", "1.6", "", "1.8", "", "2.0"),
                ("", "1.1", "", "1.3", "", "1.5", "", "1.7", "", "1.9", ""),
            ),
        },
        "collision_mean": {
            "x": (
                (64, 96, 128, 160, 192, 256, 384, 512),
                ("64", "", "128", "", "192", "256", "384", "512"),
            ),
            "y": (
                (1e1, 1e2, 1e3, 1e4, 1e5),
                ("10¹", "10²", "10³", "10⁴", "10⁵"),
            ),
        },
    },
    "dense_warehouse": {
        "success_rate": {
            "x": (
                (32, 64, 96, 128),
                ("32", "64", "96", "128"),
            ),
            "y": (
                (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"),
            ),
        },
        "relative_soc_mean": {
            "x": None,
            "y": None,
        },
        "relative_soc_unfiltered_mean": {
            "x": (
                (32, 64, 96, 128),
                ("32", "64", "96", "128"),
            ),
            "y": (
                (2, 4, 6, 8, 10, 12),
                ("2", "4", "6", "8", "10", "12"),
            ),
        },
        "collision_mean": {
            "x": (
                (32, 64, 96, 128),
                ("32", "64", "96", "128"),
            ),
            "y": (
                (1e2, 1e3, 1e4, 1e5),
                ("10²", "10³", "10⁴", "10⁵"),
            ),
        },
    },
    "sparse_maze": {
        "success_rate": {
            "x": (
                (32, 64, 96, 128, 160, 192, 224),
                ("32", "64", "96", "128", "160", "192", "224"),
            ),
            "y": (
                (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"),
            ),
        },
        "relative_soc_mean": {
            "x": None,
            "y": None,
        },
        "relative_soc_unfiltered_mean": {
            "x": (
                (32, 64, 96, 128, 160, 192, 224),
                ("32", "64", "96", "128", "160", "192", "224"),
            ),
            "y": (
                (2, 4, 6, 8, 10, 12),
                ("2", "4", "6", "8", "10", "12"),
            ),
        },
        "collision_mean": {
            "x": (
                (32, 64, 96, 128, 160, 192, 224),
                ("32", "64", "96", "128", "160", "192", "224"),
            ),
            "y": (
                (1e1, 1e2, 1e3, 1e4, 1e5),
                ("10¹", "10²", "10³", "10⁴", "10⁵"),
            ),
        },
    },
    "dense_maze": {
        "success_rate": {
            "x": (
                (32, 64, 96, 128, 160),
                ("32", "64", "96", "128", "160"),
            ),
            "y": (
                (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                ("0.0", "0.2", "0.4", "0.6", "0.8", "1.0"),
            ),
        },
        "relative_soc_mean": {
            "x": None,
            "y": None,
        },
        "relative_soc_unfiltered_mean": {
            "x": (
                (32, 64, 96, 128, 160),
                ("32", "64", "96", "128", "160"),
            ),
            "y": (
                (2, 4, 6, 8, 10, 12),
                ("2", "4", "6", "8", "10", "12"),
            ),
        },
        "collision_mean": {
            "x": (
                (32, 64, 96, 128, 160),
                ("32", "64", "96", "128", "160"),
            ),
            "y": (
                (1e2, 1e3, 1e4, 1e5),
                ("10²", "10³", "10⁴", "10⁵"),
            ),
        },
    },
}


UNFILTERED_RELATIVE_SOC_LIMITS = {
    "empty_room": (0.90, 18.0),
    "dense_room": (0.90, 11.0),
    "ost003d": (0.99, 2.0),
    "dense_warehouse": (0.90, 12.0),
    "sparse_maze": (0.90, 13.0),
    "dense_maze": (0.90, 14.0),
}


ANNOTATION_POSITIONS = {
    "empty_room": {
        "success_rate": (230.0, 0.54),
        "relative_soc_unfiltered_mean": (230.0, 7.6),
        "collision_mean": (230.0, 2.0e4),
    },
    "dense_room": {
        "success_rate": (131.0, 0.92),
        "relative_soc_unfiltered_mean": (131.0, 1.6),
        "collision_mean": (131.0, 1.2e3),
    },
    "ost003d": {
        "success_rate": (524.0, 0.90),
        "relative_soc_unfiltered_mean": (524.0, 1.16),
        "collision_mean": (524.0, 2.8e3),
    },
    "dense_warehouse": {
        "success_rate": (130.0, 0.85),
        "relative_soc_unfiltered_mean": (130.0, 2.35),
        "collision_mean": (130.0, 2.0e3),
    },
    "sparse_maze": {
        "success_rate": (230.0, 0.74),
        "relative_soc_unfiltered_mean": (230.0, 8.0),
        "collision_mean": (230.0, 0.8e4),
    },
    "dense_maze": {
        "success_rate": (164.0, 0.57),
        "relative_soc_unfiltered_mean": (164.0, 5.1),
        "collision_mean": (164.0, 2.0e4),
    },
}


ANNOTATION_LABEL_OVERRIDES = {
    "dense_room": {
        "success_rate": "0pp",
        "relative_soc_unfiltered_mean": "-31%",
        "collision_mean": "-50%",
    },
}


BASELINE_METHOD_PREFERENCE = [
    "base_init_800k",
    "mapfgpt_ddg_2m",
    "hmagat_unshielded",
    "magat_unshielded",
]


MARKERS = {
    "LaCAM3": "D",
    "MAGAT+": "P",
    "H-MAGAT": "X",
    "MAPF-GPT-DDG": "v",
    "LC-MAPF": "o",
    "Evo-MAPF": "*",
}


BOOTSTRAP_SAMPLES = 10_000


BOOTSTRAP_SEED = 20260716


MINIMUM_JOINT_SUCCESSES = 16


class TwoColorLegendHandle:
    """Marker object rendered by the custom Evo-MAPF legend handler."""


class HandlerTwoColorLine(HandlerBase):
    def __init__(self, style: BrandedStyle) -> None:
        super().__init__()
        self.style = style

    def create_artists(
        self,
        legend: Any,
        orig_handle: Any,
        xdescent: float,
        ydescent: float,
        width: float,
        height: float,
        fontsize: float,
        trans: Any,
    ) -> list[Line2D]:
        del legend, orig_handle, fontsize
        y = (height - ydescent) / 2.0
        xs = [xdescent, xdescent + width]
        artists = [
            Line2D(
                xs,
                [y, y],
                color=EVO_CORE_COLOR,
                linewidth=self.style.evo_core_linewidth,
                solid_capstyle="butt",
                transform=trans,
            ),
            Line2D(
                xs,
                [y, y],
                color=EVO_HIGHLIGHT_COLOR,
                linewidth=self.style.evo_highlight_linewidth,
                solid_capstyle="butt",
                transform=trans,
            ),
        ]
        marker_x = xdescent + width * 0.58
        artists.append(
            Line2D(
                [marker_x],
                [y],
                marker="*",
                markersize=self.style.evo_legend_marker_size,
                markerfacecolor=EVO_CORE_COLOR,
                markeredgecolor="white",
                markeredgewidth=self.style.evo_marker_edgewidth,
                linestyle="none",
                transform=trans,
            )
        )
        return artists


def finite(values: Iterable[Any]) -> np.ndarray:
    numeric = pd.to_numeric(pd.Series(list(values)), errors="coerce")
    return numeric[np.isfinite(numeric)].to_numpy(dtype=float)


def derived_seed(label: str) -> int:
    digest = hashlib.sha256(
        f"{BOOTSTRAP_SEED}|{label}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def bootstrap_mean_ci(
    values: Iterable[Any],
    *,
    label: str,
) -> tuple[float, float, float, int]:
    array = finite(values)
    count = int(array.size)
    if count == 0:
        return math.nan, math.nan, math.nan, 0
    value = float(array.mean())
    if count == 1:
        return value, value, value, 1
    rng = np.random.default_rng(derived_seed(label))
    means: list[np.ndarray] = []
    remaining = BOOTSTRAP_SAMPLES
    while remaining:
        chunk = min(1000, remaining)
        indices = rng.integers(0, count, size=(chunk, count))
        means.append(array[indices].mean(axis=1))
        remaining -= chunk
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    return value, float(low), float(high), count


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Invalid Wilson interval inputs")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return center - margin, center + margin


def aggregate_points(episodes: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = episodes.groupby(['method_id', 'map_name', 'num_agents'], sort=True)
    for ((method_id, family, agent_count), point) in grouped:
        assert len(point) == 32
        point_kinds = point['point_kind'].dropna().unique()
        episode_limits = point['episode_limit'].dropna().unique()
        assert len(point_kinds) == 1
        assert len(episode_limits) == 1
        success_count = int(point['CSR'].sum())
        (success_low, success_high) = wilson_interval(success_count, len(point))
        ratios = point.loc[point['joint_success'], 'relative_soc_joint_success']
        joint_success_count = int(ratios.notna().sum())
        if joint_success_count:
            (relative_unfiltered_mean, relative_unfiltered_low, relative_unfiltered_high, relative_unfiltered_count) = bootstrap_mean_ci(ratios, label=f'relative|{method_id}|{family}|{agent_count}')
        else:
            relative_unfiltered_mean = math.nan
            relative_unfiltered_low = math.nan
            relative_unfiltered_high = math.nan
            relative_unfiltered_count = 0
        relative_eligible = joint_success_count >= MINIMUM_JOINT_SUCCESSES
        if relative_eligible:
            relative_mean = relative_unfiltered_mean
            relative_low = relative_unfiltered_low
            relative_high = relative_unfiltered_high
            relative_count = relative_unfiltered_count
        else:
            relative_mean = relative_low = relative_high = math.nan
            relative_count = 0
        if method_id == 'lacam3_30s_seed0':
            collision_mean = collision_low = collision_high = math.nan
            collision_count = 0
        else:
            (collision_mean, collision_low, collision_high, collision_count) = bootstrap_mean_ci(point['collision_total'], label=f'collisions|{method_id}|{family}|{agent_count}')
        rows.append({'method_id': method_id, 'method': METHOD_LABELS[method_id], 'family': family, 'agent_count': int(agent_count), 'point_kind': point_kinds[0], 'episode_limit': int(episode_limits[0]), 'scenario_count': len(point), 'success_count': success_count, 'success_rate': success_count / len(point), 'success_wilson95_low': success_low, 'success_wilson95_high': success_high, 'joint_success_count': joint_success_count, 'relative_soc_eligible': relative_eligible, 'relative_soc_count': relative_count, 'relative_soc_mean': relative_mean, 'relative_soc_bootstrap95_low': relative_low, 'relative_soc_bootstrap95_high': relative_high, 'relative_soc_unfiltered_count': relative_unfiltered_count, 'relative_soc_unfiltered_mean': relative_unfiltered_mean, 'relative_soc_unfiltered_bootstrap95_low': relative_unfiltered_low, 'relative_soc_unfiltered_bootstrap95_high': relative_unfiltered_high, 'collision_episode_count': collision_count, 'collision_mean': collision_mean, 'collision_bootstrap95_low': collision_low, 'collision_bootstrap95_high': collision_high})
    points = pd.DataFrame(rows)
    family_rank = {family: index for (index, family) in enumerate(FAMILY_ORDER)}
    method_rank = {method: index for (index, method) in enumerate(METHOD_ORDER)}
    points['_family_rank'] = points['family'].map(family_rank)
    points['_method_rank'] = points['method_id'].map(method_rank)
    points = points.sort_values(['_family_rank', 'agent_count', '_method_rank']).drop(columns=['_family_rank', '_method_rank'])
    points = points.reset_index(drop=True)
    return points


def contiguous_runs(valid: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    split_points = np.flatnonzero(np.diff(indices) > 1) + 1
    return [run for run in np.split(indices, split_points) if len(run)]


def thin_major_tick_labels(axis: Any, max_visible: int) -> None:
    """Hide alternating labels while preserving every major tick mark."""
    labelled_ticks = [
        tick
        for tick in axis.get_major_ticks()
        if tick.label1.get_visible() and tick.label1.get_text()
    ]
    if len(labelled_ticks) <= max_visible:
        return
    keep = {0, len(labelled_ticks) - 1, *range(0, len(labelled_ticks), 2)}
    for index, tick in enumerate(labelled_ticks):
        if index not in keep:
            tick.label1.set_visible(False)


def apply_tick_overrides(
    ax: plt.Axes,
    overrides: TickOverrides,
    family: str,
    metric: str,
) -> tuple[bool, bool]:
    subplot = overrides.get(family, {}).get(metric, {})
    applied: dict[str, bool] = {"x": False, "y": False}
    for axis_name in ("x", "y"):
        spec = subplot.get(axis_name)
        if spec is None:
            continue
        positions, labels = spec
        if not positions or len(positions) != len(labels):
            raise ValueError(
                f"Invalid {axis_name}-tick override for {family}/{metric}"
            )
        numeric_positions = np.asarray(positions, dtype=float)
        if not np.isfinite(numeric_positions).all() or not np.all(
            np.diff(numeric_positions) > 0
        ):
            raise ValueError(
                f"Tick positions must be finite and increasing for "
                f"{family}/{metric}/{axis_name}"
            )
        if axis_name == "y" and ax.get_yscale() == "log":
            if not np.all(numeric_positions > 0):
                raise ValueError(
                    f"Log-scale y ticks must be positive for {family}/{metric}"
                )
        setter = ax.set_xticks if axis_name == "x" else ax.set_yticks
        setter(numeric_positions, labels=labels)
        applied[axis_name] = True
    return applied["x"], applied["y"]


def register_branded_font() -> Path:
    font_files = font_manager.findSystemFonts(
        fontpaths=[str(BRANDED_FONT_DIR)]
    )
    for font_file in font_files:
        font_manager.fontManager.addfont(font_file)
    resolved = Path(
        font_manager.findfont(
            BRANDED_FONT_FAMILY,
            fallback_to_default=False,
        )
    )
    if not resolved.is_file() or "JetBrainsMono" not in resolved.name:
        raise RuntimeError(
            f"Could not resolve {BRANDED_FONT_FAMILY!r} from "
            f"{BRANDED_FONT_DIR}"
        )
    return resolved


def symmetric_corner_fractions(
    ax_width_in: float,
    ax_height_in: float,
    radius_in: float,
) -> tuple[float, float]:
    if ax_width_in <= 0 or ax_height_in <= 0 or radius_in <= 0:
        raise ValueError("Axis dimensions and corner radius must be positive")
    rx = min(radius_in / ax_width_in, 0.5)
    ry = min(radius_in / ax_height_in, 0.5)
    physical_rx = rx * ax_width_in
    physical_ry = ry * ax_height_in
    if radius_in <= min(ax_width_in, ax_height_in) / 2:
        assert math.isclose(physical_rx, radius_in, abs_tol=1e-12)
        assert math.isclose(physical_ry, radius_in, abs_tol=1e-12)
    return rx, ry


def axis_rounded_rect(
    ax: plt.Axes,
    *,
    radius_in: float = BRANDED_CORNER_RADIUS_IN,
    border_linewidth: float = 1.0,
) -> PathPatch:
    """Add a physically symmetric rounded path behind an already-laid-out axis."""
    fig = ax.figure
    bbox = ax.get_position()
    ax_width_in = bbox.width * fig.get_figwidth()
    ax_height_in = bbox.height * fig.get_figheight()
    rx, ry = symmetric_corner_fractions(
        ax_width_in,
        ax_height_in,
        radius_in,
    )
    kx = 0.5522847498 * rx
    ky = 0.5522847498 * ry
    verts = [
        (rx, 0.0),
        (1.0 - rx, 0.0),
        (1.0 - rx + kx, 0.0),
        (1.0, ry - ky),
        (1.0, ry),
        (1.0, 1.0 - ry),
        (1.0, 1.0 - ry + ky),
        (1.0 - rx + kx, 1.0),
        (1.0 - rx, 1.0),
        (rx, 1.0),
        (rx - kx, 1.0),
        (0.0, 1.0 - ry + ky),
        (0.0, 1.0 - ry),
        (0.0, ry),
        (0.0, ry - ky),
        (rx - kx, 0.0),
        (rx, 0.0),
        (0.0, 0.0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = PathPatch(
        MplPath(verts, codes),
        transform=ax.transAxes,
        facecolor=BRANDED_AXES_BACKGROUND,
        edgecolor=BRANDED_BORDER_COLOR,
        linewidth=border_linewidth,
        clip_on=False,
        zorder=-10,
    )
    ax.set_facecolor("none")
    ax.patch.set_visible(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(patch)

    for artist in [
        *ax.lines,
        *ax.collections,
        *ax.get_xgridlines(),
        *ax.get_ygridlines(),
    ]:
        artist.set_clip_path(patch)
    for tick in [
        *ax.xaxis.get_major_ticks(),
        *ax.yaxis.get_major_ticks(),
    ]:
        tick.tick1line.set_clip_path(patch)
        tick.tick2line.set_clip_path(patch)
    return patch


def draw_branded_evo_series(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    style: BrandedStyle,
) -> None:
    valid = np.isfinite(y)
    bounds_valid = valid & np.isfinite(low) & np.isfinite(high)
    ax.fill_between(
        x,
        np.ma.masked_where(~bounds_valid, low),
        np.ma.masked_where(~bounds_valid, high),
        color=EVO_CONFIDENCE_COLOR,
        alpha=0.09,
        linewidth=0,
        zorder=1,
    )
    for run in contiguous_runs(valid):
        run_x = x[run]
        run_y = y[run]
        ax.plot(
            run_x,
            run_y,
            color=EVO_CORE_COLOR,
            linewidth=style.evo_core_linewidth,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=3.0,
        )
        ax.plot(
            run_x,
            run_y,
            color=EVO_HIGHLIGHT_COLOR,
            linewidth=style.evo_highlight_linewidth,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=3.2,
        )
        ax.scatter(
            run_x,
            run_y,
            marker="*",
            s=style.evo_marker_area,
            c=EVO_CORE_COLOR,
            edgecolors="white",
            linewidths=style.evo_marker_edgewidth,
            zorder=4.0,
        )


def draw_branded_series(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metric: str,
    low_column: str,
    high_column: str,
    *,
    include_lacam: bool,
    style: BrandedStyle,
) -> None:
    for method_id in METHOD_ORDER:
        if not include_lacam and method_id == "lacam3_30s_seed0":
            continue
        method = METHOD_LABELS[method_id]
        line = frame.loc[frame["method_id"].eq(method_id)].sort_values(
            "agent_count"
        )
        x = line["agent_count"].to_numpy(dtype=float)
        y = pd.to_numeric(line[metric], errors="coerce").to_numpy(dtype=float)
        low = pd.to_numeric(line[low_column], errors="coerce").to_numpy(
            dtype=float
        )
        high = pd.to_numeric(line[high_column], errors="coerce").to_numpy(
            dtype=float
        )
        valid = np.isfinite(y)
        if not valid.any():
            continue
        if method == "Evo-MAPF":
            draw_branded_evo_series(ax, x, y, low, high, style)
            continue

        color = BRANDED_COLORS[method]
        bounds_valid = valid & np.isfinite(low) & np.isfinite(high)
        ax.fill_between(
            x,
            np.ma.masked_where(~bounds_valid, low),
            np.ma.masked_where(~bounds_valid, high),
            color=color,
            alpha=0.065,
            linewidth=0,
            zorder=1,
        )
        ax.plot(
            x,
            y,
            color=color,
            linewidth=style.comparator_linewidth,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=3,
        )
        ax.scatter(
            x[valid],
            y[valid],
            marker=MARKERS[method],
            s=style.comparator_marker_area,
            facecolors=color,
            edgecolors="none",
            linewidths=0,
            zorder=4,
        )


def build_annotation_comparisons(points: pd.DataFrame) -> pd.DataFrame:
    metric_specs = [
        ("success_rate", "higher", "percentage_points"),
        ("relative_soc_unfiltered_mean", "lower", "percent"),
        ("collision_mean", "lower", "percent"),
    ]
    preference = {
        method_id: index
        for index, method_id in enumerate(BASELINE_METHOD_PREFERENCE)
    }
    rows: list[dict[str, Any]] = []
    for family in DISPLAY_FAMILY_ORDER:
        family_points = points.loc[points["family"].eq(family)]
        for metric, direction, change_units in metric_specs:
            evo = family_points.loc[
                family_points["method_id"].eq("evolved2")
                & family_points[metric].notna()
            ].sort_values("agent_count")
            if evo.empty:
                continue
            evo_row = evo.iloc[-1]
            evo_load = int(evo_row["agent_count"])
            baselines = family_points.loc[
                family_points["method_id"].isin(BASELINE_METHOD_PREFERENCE)
                & family_points[metric].notna()
                & family_points["agent_count"].eq(evo_load)
            ].copy()
            if baselines.empty:
                lower_loads = family_points.loc[
                    family_points["method_id"].isin(
                        BASELINE_METHOD_PREFERENCE
                    )
                    & family_points[metric].notna()
                    & family_points["agent_count"].lt(evo_load),
                    "agent_count",
                ]
                if lower_loads.empty:
                    continue
                baseline_load = int(lower_loads.max())
                baselines = family_points.loc[
                    family_points["method_id"].isin(
                        BASELINE_METHOD_PREFERENCE
                    )
                    & family_points[metric].notna()
                    & family_points["agent_count"].eq(baseline_load)
                ].copy()
            else:
                baseline_load = evo_load

            baselines["_preference"] = baselines["method_id"].map(
                preference
            )
            baselines = baselines.sort_values(
                [metric, "_preference"],
                ascending=[direction == "lower", True],
            )
            baseline_row = baselines.iloc[0]
            evo_value = float(evo_row[metric])
            baseline_value = float(baseline_row[metric])
            if change_units == "percentage_points":
                change = (evo_value - baseline_value) * 100.0
                label = f"{change:+.0f}pp"
            else:
                if baseline_value == 0:
                    continue
                change = (evo_value - baseline_value) / baseline_value * 100.0
                label = f"{change:+.0f}%"
            label = ANNOTATION_LABEL_OVERRIDES.get(family, {}).get(
                metric,
                label,
            )
            annotation_x, annotation_y = ANNOTATION_POSITIONS[family][metric]
            rows.append(
                {
                    "family": family,
                    "family_label": FAMILY_LABELS[family],
                    "metric": metric,
                    "direction": direction,
                    "change_units": change_units,
                    "evo_agent_count": evo_load,
                    "evo_value": evo_value,
                    "baseline_method_id": baseline_row["method_id"],
                    "baseline_method": baseline_row["method"],
                    "baseline_agent_count": baseline_load,
                    "baseline_value": baseline_value,
                    "same_load_comparison": baseline_load == evo_load,
                    "change": change,
                    "label": label,
                    "annotation_x": annotation_x,
                    "annotation_y": annotation_y,
                }
            )
    comparisons = pd.DataFrame(rows)
    assert len(comparisons) == 18
    assert comparisons.groupby("family").size().eq(3).all()
    return comparisons


def draw_improvement_annotation(
    ax: plt.Axes,
    comparisons: pd.DataFrame,
    family: str,
    metric: str,
    style: BrandedStyle,
) -> None:
    match = comparisons.loc[
        comparisons["family"].eq(family)
        & comparisons["metric"].eq(metric)
    ]
    if match.empty:
        return
    assert len(match) == 1
    row = match.iloc[0]
    ax.text(
        float(row["annotation_x"]),
        float(row["annotation_y"]),
        str(row["label"]),
        color=EVO_CORE_COLOR,
        fontsize=style.annotation_font_size,
        fontweight="bold",
        ha="right",
        va="center",
        clip_on=True,
        zorder=8,
        path_effects=[
            path_effects.Stroke(
                linewidth=style.annotation_stroke_width,
                foreground="white",
            ),
            path_effects.Normal(),
        ],
    )


def plot_branded_figure(
    points: pd.DataFrame,
    *,
    stem: str,
    style: BrandedStyle,
    tick_overrides: TickOverrides,
    relative_metric: str,
    relative_low: str,
    relative_high: str,
    relative_label: str,
    annotations: pd.DataFrame | None = None,
    relative_limits: dict[str, tuple[float, float]] | None = None,
    include_collisions: bool = True,
) -> tuple[Path, Path, Path]:
    register_branded_font()
    branded_rc = {
        **sns.axes_style("white"),
        **sns.plotting_context("notebook"),
        "font.family": BRANDED_FONT_FAMILY,
        "font.size": style.base_font_size,
        "font.weight": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": BRANDED_TEXT_COLOR,
        "axes.labelcolor": BRANDED_TEXT_COLOR,
        "axes.titlecolor": BRANDED_TEXT_COLOR,
    }
    with plt.rc_context(branded_rc):
        return _plot_branded_figure(
            points,
            stem=stem,
            style=style,
            tick_overrides=tick_overrides,
            relative_metric=relative_metric,
            relative_low=relative_low,
            relative_high=relative_high,
            relative_label=relative_label,
            annotations=annotations,
            relative_limits=relative_limits,
            include_collisions=include_collisions,
        )


def _plot_branded_figure(
    points: pd.DataFrame,
    *,
    stem: str,
    style: BrandedStyle,
    tick_overrides: TickOverrides,
    relative_metric: str,
    relative_low: str,
    relative_high: str,
    relative_label: str,
    annotations: pd.DataFrame | None,
    relative_limits: dict[str, tuple[float, float]] | None,
    include_collisions: bool,
) -> tuple[Path, Path, Path]:
    row_count = 3 if include_collisions else 2
    figure_height = 12.5 if include_collisions else 8.6
    fig, axes = plt.subplots(
        row_count,
        6,
        figsize=(25, figure_height),
        constrained_layout=True,
        facecolor="white",
    )
    assert axes.shape == (row_count, 6)

    metric_rows = [
        (
            "success_rate",
            "Success Rate",
            "success_wilson95_low",
            "success_wilson95_high",
            True,
        ),
        (
            relative_metric,
            relative_label,
            relative_low,
            relative_high,
            True,
        ),
    ]
    if include_collisions:
        metric_rows.append(
            (
                "collision_mean",
                "Collision Counts",
                "collision_bootstrap95_low",
                "collision_bootstrap95_high",
                False,
            )
        )
    manual_x_axes: set[plt.Axes] = set()
    manual_y_axes: set[plt.Axes] = set()

    for column_index, family in enumerate(DISPLAY_FAMILY_ORDER):
        family_points = points.loc[points["family"].eq(family)]
        ticks = sorted(family_points["agent_count"].unique())
        for row_index, (
            metric,
            ylabel,
            low_column,
            high_column,
            include_lacam,
        ) in enumerate(metric_rows):
            ax = axes[row_index, column_index]
            ax.set_facecolor(BRANDED_AXES_BACKGROUND)
            ax.grid(
                True,
                color=BRANDED_GRID_COLOR,
                alpha=0.70,
                linewidth=style.grid_linewidth,
                zorder=0,
            )
            tick_params: dict[str, Any] = {
                "axis": "both",
                "colors": BRANDED_TEXT_COLOR,
                "labelcolor": BRANDED_TEXT_COLOR,
                "labelsize": style.tick_label_size,
            }
            if style.tick_pad is not None:
                tick_params["pad"] = style.tick_pad
            if style.tick_width is not None:
                tick_params["width"] = style.tick_width
            if style.tick_length is not None:
                tick_params["length"] = style.tick_length
            ax.tick_params(**tick_params)
            draw_branded_series(
                ax,
                family_points,
                metric,
                low_column,
                high_column,
                include_lacam=include_lacam,
                style=style,
            )
            if row_index == 0:
                ax.set_title(
                    FAMILY_LABELS[family],
                    fontsize=style.title_font_size,
                    fontweight="bold",
                )
                ax.set_ylim(-0.03, 1.04)
            elif row_index == 1:
                ax.axhline(
                    1.0,
                    color=BRANDED_GRID_COLOR,
                    linestyle=":",
                    linewidth=style.reference_linewidth,
                    zorder=0.5,
                )
                if relative_limits is None:
                    ax.set_ylim(bottom=0.9)
                else:
                    ax.set_ylim(*relative_limits[family])
            else:
                ax.set_yscale("log")
            if row_index == len(metric_rows) - 1:
                ax.set_xlabel(
                    "Number of Agents",
                    fontsize=style.axis_label_font_size,
                    fontweight="bold",
                )
            if column_index == 0:
                ax.set_ylabel(
                    ylabel,
                    fontsize=style.axis_label_font_size,
                    fontweight="bold",
                )
            ax.set_xticks(ticks)
            manual_x, manual_y = apply_tick_overrides(
                ax,
                tick_overrides,
                family,
                metric,
            )
            if manual_x:
                manual_x_axes.add(ax)
            if manual_y:
                manual_y_axes.add(ax)
            x_tick_params: dict[str, Any] = {
                "axis": "x",
                "rotation": 45,
                "labelsize": style.tick_label_size,
            }
            if style.tick_pad is not None:
                x_tick_params["pad"] = style.tick_pad
            ax.tick_params(**x_tick_params)
            if annotations is not None:
                draw_improvement_annotation(
                    ax,
                    annotations,
                    family,
                    metric,
                    style,
                )

    handles: list[Any] = []
    labels: list[str] = []
    for method_id in METHOD_ORDER:
        method = METHOD_LABELS[method_id]
        labels.append(method)
        if method == "Evo-MAPF":
            handles.append(TwoColorLegendHandle())
        else:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=BRANDED_COLORS[method],
                    marker=MARKERS[method],
                    markerfacecolor=BRANDED_COLORS[method],
                    markeredgecolor="none",
                    markeredgewidth=0,
                    linewidth=style.comparator_linewidth,
                    markersize=style.legend_marker_size,
                    solid_capstyle="butt",
                )
            )
    fig.legend(
        handles=handles,
        labels=labels,
        handler_map={TwoColorLegendHandle: HandlerTwoColorLine(style)},
        loc="lower center",
        bbox_to_anchor=(0.5, 1.002),
        ncol=len(handles),
        frameon=False,
        labelcolor=BRANDED_TEXT_COLOR,
        handlelength=4.2,
        handleheight=1.4,
        handletextpad=0.8,
        columnspacing=1.5,
        prop={
            "family": BRANDED_FONT_FAMILY,
            "size": style.legend_font_size,
            "weight": "normal",
        },
    )

    fig.canvas.draw()
    if style.max_x_labels is not None or style.max_y_labels is not None:
        for ax in axes.flat:
            if style.max_x_labels is not None and ax not in manual_x_axes:
                thin_major_tick_labels(ax.xaxis, style.max_x_labels)
            if style.max_y_labels is not None and ax not in manual_y_axes:
                thin_major_tick_labels(ax.yaxis, style.max_y_labels)
        fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax in axes.flat:
        axis_rounded_rect(ax, border_linewidth=style.border_linewidth)

    png = FIGURE_DIR / f"{stem}.png"
    pdf = FIGURE_DIR / f"{stem}.pdf"
    svg = FIGURE_DIR / f"{stem}.svg"
    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )
    fig.savefig(pdf, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(svg, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf.read_bytes()[:4] == b"%PDF"
    assert b"<svg" in svg.read_bytes()[:512]
    return png, pdf, svg
