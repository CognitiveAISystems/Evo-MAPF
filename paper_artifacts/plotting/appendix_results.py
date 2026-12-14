"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import matplotlib
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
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
    "empty_room",
    "dense_room",
    "sparse_warehouse",
    "dense_warehouse",
    "sparse_maze",
    "dense_maze",
    "ost003d",
    "lak303d",
    "paris_1_256",
    "berlin_1_256",
]


FAMILY_LABELS = {
    "empty_room": "Empty Room",
    "dense_room": "Dense Room",
    "sparse_warehouse": "Sparse Warehouse",
    "dense_warehouse": "Dense Warehouse",
    "sparse_maze": "Sparse Maze",
    "dense_maze": "Dense Maze",
    "ost003d": "ost003d",
    "lak303d": "lak303d",
    "paris_1_256": "Paris",
    "berlin_1_256": "Berlin",
}


LACAM_METHOD_ID = "lacam3_30s_seed0"


METHOD_ORDER = {
    "unshielded": [
        LACAM_METHOD_ID,
        "magat_unshielded",
        "hmagat_unshielded",
        "mapfgpt_ddg_2m",
        "base_init_800k",
        "evolved2",
    ],
    "cs_pibt": [
        LACAM_METHOD_ID,
        "magat_plus_cs_pibt",
        "hmagat_cs_pibt",
        "mapfgpt_ddg_2m_cs_pibt",
        "base_init_800k_cs_pibt",
        "evolved2_cs_pibt",
    ],
}


METHOD_LABELS = {
    LACAM_METHOD_ID: "LaCAM3",
    "magat_unshielded": "MAGAT+",
    "magat_plus_cs_pibt": "MAGAT+",
    "hmagat_unshielded": "H-MAGAT",
    "hmagat_cs_pibt": "H-MAGAT",
    "mapfgpt_ddg_2m": "MAPF-GPT-DDG",
    "mapfgpt_ddg_2m_cs_pibt": "MAPF-GPT-DDG",
    "base_init_800k": "LC-MAPF",
    "base_init_800k_cs_pibt": "LC-MAPF",
    "evolved2": "Evo-MAPF",
    "evolved2_cs_pibt": "Evo-MAPF",
}


BASELINE_METHOD_PREFERENCE = {
    "unshielded": [
        "base_init_800k",
        "mapfgpt_ddg_2m",
        "hmagat_unshielded",
        "magat_unshielded",
    ],
    "cs_pibt": [
        "base_init_800k_cs_pibt",
        "mapfgpt_ddg_2m_cs_pibt",
        "hmagat_cs_pibt",
        "magat_plus_cs_pibt",
    ],
}


BRANDED_COLORS = {
    "LaCAM3": "#277EB6",
    "MAGAT+": "#DF4F98",
    "H-MAGAT": "#D99A13",
    "MAPF-GPT-DDG": "#00A6B8",
    "LC-MAPF": "#B86B65",
}


MARKERS = {
    "LaCAM3": "D",
    "MAGAT+": "P",
    "H-MAGAT": "X",
    "MAPF-GPT-DDG": "v",
    "LC-MAPF": "o",
    "Evo-MAPF": "*",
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


UNSHIELDED_RELATIVE_LIMITS = {
    "empty_room": (0.90, 18.0),
    "dense_room": (0.90, 11.0),
    "sparse_warehouse": (0.90, 7.0),
    "dense_warehouse": (0.90, 12.0),
    "sparse_maze": (0.90, 13.0),
    "dense_maze": (0.90, 14.0),
    "ost003d": (0.99, 2.0),
    "lak303d": (0.99, 1.75),
    "paris_1_256": (0.99, 1.09),
    "berlin_1_256": (0.99, 1.09),
}


SHIELDED_RELATIVE_LIMITS = {
    "empty_room": (0.90, 1.90),
    "dense_room": (0.87, 2.25),
    "sparse_warehouse": (0.90, 2.85),
    "dense_warehouse": (0.80, 3.0),
    "sparse_maze": (0.90, 1.95),
    "dense_maze": (0.87, 2.25),
    "ost003d": (0.985, 1.15),
    "lak303d": (0.99, 1.23),
    "paris_1_256": (0.99, 1.085),
    "berlin_1_256": (0.99, 1.085),
}


BOOTSTRAP_SAMPLES = 10_000


BOOTSTRAP_SEED = 20260731


FIGURE_WIDTH = 25.0 * len(FAMILY_ORDER) / 6.0


@dataclass(frozen=True)
class BrandedStyle:
    base_font_size: float = 20
    tick_label_size: float = 16
    title_font_size: float = 26
    axis_label_font_size: float = 24
    legend_font_size: float = 22
    annotation_font_size: float = 22
    tick_pad: float = 0.1
    tick_width: float = 1.2
    tick_length: float = 5.0
    max_x_labels: int = 6
    max_y_labels: int = 7
    grid_linewidth: float = 1.0
    border_linewidth: float = 1.2
    reference_linewidth: float = 1.6
    comparator_linewidth: float = 2.0
    comparator_marker_area: float = 80.0
    legend_marker_size: float = 16.0
    annotation_stroke_width: float = 3.0
    evo_core_linewidth: float = 6.0
    evo_highlight_linewidth: float = 2.0
    evo_marker_area: float = 210.0
    evo_marker_edgewidth: float = 1.4
    evo_legend_marker_size: float = 20.0


STYLE = BrandedStyle()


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


def bootstrap_mean_ci(
    values: pd.Series,
    label: str,
) -> tuple[float, float, float, int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().to_numpy(
        dtype=float
    )
    numeric = numeric[np.isfinite(numeric)]
    count = len(numeric)
    if count == 0:
        return math.nan, math.nan, math.nan, 0
    if count == 1:
        value = float(numeric[0])
        return value, value, value, 1
    seed_bytes = hashlib.sha256(
        f"{BOOTSTRAP_SEED}|{label}".encode()
    ).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "little"))
    samples = rng.choice(
        numeric,
        size=(BOOTSTRAP_SAMPLES, count),
        replace=True,
    ).mean(axis=1)
    return (
        float(numeric.mean()),
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
        count,
    )


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return math.nan, math.nan
    z = 1.959963984540054
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            rate * (1.0 - rate) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def aggregate_points(episodes: pd.DataFrame, mode: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = episodes.groupby(
        ["method_id", "map_name", "num_agents"],
        sort=True,
    )
    for (method_id, family, agent_count), point in grouped:
        if len(point) != 32:
            raise ValueError(
                f"Expected 32 rows for {method_id}/{family}/{agent_count}"
            )
        success_count = int(point["CSR"].eq(1.0).sum())
        success_low, success_high = wilson_interval(
            success_count,
            len(point),
        )
        ratios = point.loc[
            point["joint_success"].fillna(False),
            "relative_soc_joint_success",
        ]
        (
            relative_mean,
            relative_low,
            relative_high,
            relative_count,
        ) = bootstrap_mean_ci(
            ratios,
            f"relative|{mode}|{method_id}|{family}|{agent_count}",
        )
        if method_id == LACAM_METHOD_ID:
            collision_mean = collision_low = collision_high = math.nan
            collision_count = 0
        else:
            (
                collision_mean,
                collision_low,
                collision_high,
                collision_count,
            ) = bootstrap_mean_ci(
                point["collision_total"],
                f"collisions|{mode}|{method_id}|{family}|{agent_count}",
            )
        rows.append(
            {
                "evaluation_mode": mode,
                "method_id": method_id,
                "method": METHOD_LABELS[method_id],
                "family": family,
                "agent_count": int(agent_count),
                "episode_limit": int(
                    pd.to_numeric(
                        point["episode_limit"], errors="coerce"
                    ).dropna().iloc[0]
                ),
                "scenario_count": len(point),
                "success_count": success_count,
                "success_rate": success_count / len(point),
                "success_wilson95_low": success_low,
                "success_wilson95_high": success_high,
                "joint_success_count": relative_count,
                "relative_soc_unfiltered_mean": relative_mean,
                "relative_soc_unfiltered_bootstrap95_low": relative_low,
                "relative_soc_unfiltered_bootstrap95_high": relative_high,
                "collision_episode_count": collision_count,
                "collision_mean": collision_mean,
                "collision_bootstrap95_low": collision_low,
                "collision_bootstrap95_high": collision_high,
                "runtime_censored_count": int(
                    point["status"].eq("runtime_censored").sum()
                ),
                "status_counts": json.dumps(
                    point["status"].value_counts().sort_index().to_dict(),
                    sort_keys=True,
                ),
            }
        )
    points = pd.DataFrame(rows)
    family_rank = {name: rank for rank, name in enumerate(FAMILY_ORDER)}
    method_rank = {
        name: rank for rank, name in enumerate(METHOD_ORDER[mode])
    }
    points["_family_rank"] = points["family"].map(family_rank)
    points["_method_rank"] = points["method_id"].map(method_rank)
    points = points.sort_values(
        ["_family_rank", "agent_count", "_method_rank"]
    ).drop(columns=["_family_rank", "_method_rank"])
    return points.reset_index(drop=True)


def build_annotation_comparisons(
    points: pd.DataFrame,
    mode: str,
) -> pd.DataFrame:
    metric_specs = [
        ("success_rate", "higher", "percentage_points"),
        ("relative_soc_unfiltered_mean", "lower", "percent"),
        ("collision_mean", "lower", "percent"),
    ]
    baseline_order = BASELINE_METHOD_PREFERENCE[mode]
    preference = {
        method_id: rank
        for rank, method_id in enumerate(baseline_order)
    }
    evo_method = (
        "evolved2" if mode == "unshielded" else "evolved2_cs_pibt"
    )
    rows: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        family_points = points.loc[points["family"].eq(family)]
        for metric, direction, units in metric_specs:
            evo = family_points.loc[
                family_points["method_id"].eq(evo_method)
                & family_points[metric].notna()
            ].sort_values("agent_count")
            if evo.empty:
                continue
            evo_row = evo.iloc[-1]
            evo_load = int(evo_row["agent_count"])
            baselines = family_points.loc[
                family_points["method_id"].isin(baseline_order)
                & family_points[metric].notna()
                & family_points["agent_count"].eq(evo_load)
            ].copy()
            if baselines.empty:
                lower_loads = family_points.loc[
                    family_points["method_id"].isin(baseline_order)
                    & family_points[metric].notna()
                    & family_points["agent_count"].lt(evo_load),
                    "agent_count",
                ]
                if lower_loads.empty:
                    continue
                baseline_load = int(lower_loads.max())
                baselines = family_points.loc[
                    family_points["method_id"].isin(baseline_order)
                    & family_points[metric].notna()
                    & family_points["agent_count"].eq(baseline_load)
                ].copy()
            else:
                baseline_load = evo_load
            baselines["_preference"] = baselines["method_id"].map(preference)
            baselines = baselines.sort_values(
                [metric, "_preference"],
                ascending=[direction == "lower", True],
            )
            baseline = baselines.iloc[0]
            evo_value = float(evo_row[metric])
            baseline_value = float(baseline[metric])
            if units == "percentage_points":
                change = (evo_value - baseline_value) * 100.0
                label = f"{change:+.0f}pp"
            else:
                if baseline_value == 0:
                    continue
                change = (evo_value - baseline_value) / baseline_value * 100.0
                label = f"{change:+.0f}%"
            rows.append(
                {
                    "family": family,
                    "family_label": FAMILY_LABELS[family],
                    "metric": metric,
                    "direction": direction,
                    "change_units": units,
                    "evo_agent_count": evo_load,
                    "evo_value": evo_value,
                    "baseline_method_id": baseline["method_id"],
                    "baseline_method": baseline["method"],
                    "baseline_agent_count": baseline_load,
                    "baseline_value": baseline_value,
                    "same_load_comparison": baseline_load == evo_load,
                    "change": change,
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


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


def contiguous_runs(valid: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    splits = np.flatnonzero(np.diff(indices) > 1) + 1
    return [run for run in np.split(indices, splits) if len(run)]


def thin_major_tick_labels(axis: Any, max_visible: int) -> None:
    ticks = [
        tick
        for tick in axis.get_major_ticks()
        if tick.label1.get_visible() and tick.label1.get_text()
    ]
    if len(ticks) <= max_visible:
        return
    keep = {0, len(ticks) - 1, *range(0, len(ticks), 2)}
    for index, tick in enumerate(ticks):
        if index not in keep:
            tick.label1.set_visible(False)


def symmetric_corner_fractions(
    ax_width_in: float,
    ax_height_in: float,
    radius_in: float,
) -> tuple[float, float]:
    if ax_width_in <= 0 or ax_height_in <= 0 or radius_in <= 0:
        raise ValueError("Axis dimensions and corner radius must be positive")
    return (
        min(radius_in / ax_width_in, 0.5),
        min(radius_in / ax_height_in, 0.5),
    )


def axis_rounded_rect(
    ax: plt.Axes,
    border_linewidth: float,
) -> PathPatch:
    fig = ax.figure
    bbox = ax.get_position()
    rx, ry = symmetric_corner_fractions(
        bbox.width * fig.get_figwidth(),
        bbox.height * fig.get_figheight(),
        BRANDED_CORNER_RADIUS_IN,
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
    return patch


def draw_evo_series(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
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
            linewidth=STYLE.evo_core_linewidth,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=3.0,
        )
        ax.plot(
            run_x,
            run_y,
            color=EVO_HIGHLIGHT_COLOR,
            linewidth=STYLE.evo_highlight_linewidth,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=3.2,
        )
        ax.scatter(
            run_x,
            run_y,
            marker="*",
            s=STYLE.evo_marker_area,
            c=EVO_CORE_COLOR,
            edgecolors="white",
            linewidths=STYLE.evo_marker_edgewidth,
            zorder=4.0,
        )


def draw_series(
    ax: plt.Axes,
    frame: pd.DataFrame,
    mode: str,
    metric: str,
    low_column: str,
    high_column: str,
    include_lacam: bool,
) -> None:
    for method_id in METHOD_ORDER[mode]:
        if not include_lacam and method_id == LACAM_METHOD_ID:
            continue
        method = METHOD_LABELS[method_id]
        line = frame.loc[frame["method_id"].eq(method_id)].sort_values(
            "agent_count"
        )
        x = line["agent_count"].to_numpy(dtype=float)
        y = pd.to_numeric(line[metric], errors="coerce").to_numpy(dtype=float)
        low = pd.to_numeric(
            line[low_column], errors="coerce"
        ).to_numpy(dtype=float)
        high = pd.to_numeric(
            line[high_column], errors="coerce"
        ).to_numpy(dtype=float)
        valid = np.isfinite(y)
        if not valid.any():
            continue
        if method == "Evo-MAPF":
            draw_evo_series(ax, x, y, low, high)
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
            linewidth=STYLE.comparator_linewidth,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=3,
        )
        ax.scatter(
            x[valid],
            y[valid],
            marker=MARKERS[method],
            s=STYLE.comparator_marker_area,
            facecolors=color,
            edgecolors="none",
            linewidths=0,
            zorder=4,
        )


def draw_annotation(
    ax: plt.Axes,
    comparisons: pd.DataFrame,
    family: str,
    metric: str,
) -> None:
    match = comparisons.loc[
        comparisons["family"].eq(family)
        & comparisons["metric"].eq(metric)
    ]
    if match.empty:
        return
    row = match.iloc[0]
    x = float(row["evo_agent_count"])
    y = float(row["evo_value"])
    display_fraction = float(
        ax.transAxes.inverted().transform(ax.transData.transform((x, y)))[1]
    )
    offset_y = -18 if display_fraction >= 0.78 else 12
    vertical_alignment = "top" if offset_y < 0 else "bottom"
    ax.annotate(
        str(row["label"]),
        xy=(x, y),
        xytext=(-8, offset_y),
        textcoords="offset points",
        color=EVO_CORE_COLOR,
        fontsize=STYLE.annotation_font_size,
        fontweight="bold",
        ha="right",
        va=vertical_alignment,
        clip_on=True,
        zorder=8,
        path_effects=[
            path_effects.Stroke(
                linewidth=STYLE.annotation_stroke_width,
                foreground="white",
            ),
            path_effects.Normal(),
        ],
    )


def build_legend_handles(mode: str) -> tuple[list[Any], list[str]]:
    handles: list[Any] = []
    labels: list[str] = []
    for method_id in METHOD_ORDER[mode]:
        method = METHOD_LABELS[method_id]
        labels.append(method)
        if method == "Evo-MAPF":
            handles.append(TwoColorLegendHandle())
            continue
        handles.append(
            Line2D(
                [0],
                [0],
                color=BRANDED_COLORS[method],
                marker=MARKERS[method],
                markerfacecolor=BRANDED_COLORS[method],
                markeredgecolor="none",
                linewidth=STYLE.comparator_linewidth,
                markersize=STYLE.legend_marker_size,
                solid_capstyle="butt",
            )
        )
    return handles, labels


def plot_mode(
    points: pd.DataFrame,
    mode: str,
    annotations: pd.DataFrame | None,
) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    include_collisions = mode == "unshielded"
    row_count = 3 if include_collisions else 2
    figure_height = 12.5 if include_collisions else 8.6
    relative_limits = (
        UNSHIELDED_RELATIVE_LIMITS
        if mode == "unshielded"
        else SHIELDED_RELATIVE_LIMITS
    )
    metric_rows = [
        (
            "success_rate",
            "Success Rate",
            "success_wilson95_low",
            "success_wilson95_high",
            True,
        ),
        (
            "relative_soc_unfiltered_mean",
            "Relative SoC",
            "relative_soc_unfiltered_bootstrap95_low",
            "relative_soc_unfiltered_bootstrap95_high",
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

    rc = {
        **sns.axes_style("white"),
        **sns.plotting_context("notebook"),
        "font.family": BRANDED_FONT_FAMILY,
        "font.size": STYLE.base_font_size,
        "font.weight": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": BRANDED_TEXT_COLOR,
        "axes.labelcolor": BRANDED_TEXT_COLOR,
        "axes.titlecolor": BRANDED_TEXT_COLOR,
    }
    clipping: list[dict[str, Any]] = []
    with plt.rc_context(rc):
        fig, axes = plt.subplots(
            row_count,
            len(FAMILY_ORDER),
            figsize=(FIGURE_WIDTH, figure_height),
            constrained_layout=True,
            facecolor="white",
        )
        for column_index, family in enumerate(FAMILY_ORDER):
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
                    linewidth=STYLE.grid_linewidth,
                    zorder=0,
                )
                ax.tick_params(
                    axis="both",
                    colors=BRANDED_TEXT_COLOR,
                    labelcolor=BRANDED_TEXT_COLOR,
                    labelsize=STYLE.tick_label_size,
                    pad=STYLE.tick_pad,
                    width=STYLE.tick_width,
                    length=STYLE.tick_length,
                )
                draw_series(
                    ax,
                    family_points,
                    mode,
                    metric,
                    low_column,
                    high_column,
                    include_lacam,
                )
                if row_index == 0:
                    ax.set_title(
                        FAMILY_LABELS[family],
                        fontsize=STYLE.title_font_size,
                        fontweight="bold",
                    )
                    ax.set_ylim(-0.03, 1.04)
                elif row_index == 1:
                    ax.axhline(
                        1.0,
                        color=BRANDED_GRID_COLOR,
                        linestyle=":",
                        linewidth=STYLE.reference_linewidth,
                        zorder=0.5,
                    )
                    ax.set_ylim(*relative_limits[family])
                else:
                    ax.set_yscale("log")
                if row_index == row_count - 1:
                    ax.set_xlabel(
                        "Number of Agents",
                        fontsize=STYLE.axis_label_font_size,
                        fontweight="bold",
                    )
                if column_index == 0:
                    ax.set_ylabel(
                        ylabel,
                        fontsize=STYLE.axis_label_font_size,
                        fontweight="bold",
                    )
                ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
                ax.tick_params(
                    axis="x",
                    rotation=45,
                    labelsize=STYLE.tick_label_size,
                    pad=STYLE.tick_pad,
                )
                if annotations is not None:
                    draw_annotation(
                        ax,
                        annotations,
                        family,
                        metric,
                    )

                y_min, y_max = ax.get_ylim()
                metric_values = pd.to_numeric(
                    family_points[metric], errors="coerce"
                )
                for value in metric_values.dropna():
                    if value < y_min or value > y_max:
                        clipping.append(
                            {
                                "mode": mode,
                                "family": family,
                                "metric": metric,
                                "kind": "point_estimate",
                                "value": float(value),
                                "lower_limit": float(y_min),
                                "upper_limit": float(y_max),
                            }
                        )
                for bound_name in (low_column, high_column):
                    bounds = pd.to_numeric(
                        family_points[bound_name],
                        errors="coerce",
                    )
                    for value in bounds.dropna():
                        if value < y_min or value > y_max:
                            clipping.append(
                                {
                                    "mode": mode,
                                    "family": family,
                                    "metric": metric,
                                    "kind": bound_name,
                                    "value": float(value),
                                    "lower_limit": float(y_min),
                                    "upper_limit": float(y_max),
                                }
                            )

        handles, labels = build_legend_handles(mode)
        fig.legend(
            handles=handles,
            labels=labels,
            handler_map={
                TwoColorLegendHandle: HandlerTwoColorLine(STYLE),
            },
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
                "size": STYLE.legend_font_size,
                "weight": "normal",
            },
        )
        fig.canvas.draw()
        for ax in axes.flat:
            thin_major_tick_labels(ax.xaxis, STYLE.max_x_labels)
            thin_major_tick_labels(ax.yaxis, STYLE.max_y_labels)
        fig.canvas.draw()
        fig.set_layout_engine("none")
        for ax in axes.flat:
            axis_rounded_rect(ax, STYLE.border_linewidth)

        stem = (
            "appendix_combined_unshielded"
            if mode == "unshielded"
            else "appendix_combined_cs_pibt"
        )
        png = FIGURE_DIR / f"{stem}.png"
        pdf = FIGURE_DIR / f"{stem}.pdf"
        svg = FIGURE_DIR / f"{stem}.svg"
        fig.savefig(
            png,
            dpi=300,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        fig.savefig(
            pdf,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        fig.savefig(
            svg,
            bbox_inches="tight",
            facecolor=fig.get_facecolor(),
        )
        plt.close(fig)
    return png, pdf, svg, clipping
