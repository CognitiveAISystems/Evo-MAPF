"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, OffsetImage
import numpy as np
import pandas as pd
from PIL import Image
from . import evolution_style as base

matplotlib.use("Agg")

WORK = Path(__file__).resolve().parents[1]


INSIGHTS_PATH = WORK / "data/evolution/reflections.json"


MAP_DIR = WORK / "assets/maps"


DISPLAY_MAX_ORDINAL = 83


FAMILY_CENTERS = {
    "Rooms / districts": 4.0,
    "Mazes / tunnels": 3.0,
    "Warehouse / lattice": 2.0,
    "Rings / rivers": 1.0,
    "Organic / random": 0.0,
}


PROMOTION_GAINS = {
    3: "+18%",
    23: "+4.8%",
    81: "+2.1%",
}


CARD_FILL = "#FBFCFC"


MAP_FREE = "#F7F3EA"


def stable_jitter(key: str, amplitude: float) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    unit = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return (2.0 * unit - 1.0) * amplitude


def load_inputs() -> tuple[base.RunData, dict[int, dict[str, object]]]:
    run = base.load_evolution()
    run = base.RunData(
        candidates=run.candidates.loc[
            run.candidates["ordinal"].le(DISPLAY_MAX_ORDINAL)
        ]
        .copy()
        .reset_index(drop=True),
        events=run.events.copy(),
        promotions=run.promotions.copy(),
    )
    payload = json.loads(INSIGHTS_PATH.read_text())
    insights = {
        int(entry["ordinal"]): entry for entry in payload["insights"]
    }
    return run, insights


def root_lane_positions(candidates: pd.DataFrame) -> dict[str, float]:
    positions: dict[str, float] = {}
    for family in base.FAMILY_ORDER:
        family_rows = candidates.loc[candidates["family"].eq(family)]
        roots = (
            family_rows.groupby("root_strategy", sort=False)["ordinal"]
            .min()
            .sort_values()
            .index.tolist()
        )
        offsets = np.linspace(-0.27, 0.27, max(1, len(roots)))
        for root, offset in zip(roots, offsets):
            positions[str(root)] = FAMILY_CENTERS[family] + float(offset)
    return positions


def lineage_positions(candidates: pd.DataFrame) -> dict[str, float]:
    roots = root_lane_positions(candidates)
    positions: dict[str, float] = {}
    children_seen: dict[str, int] = {}
    for _, row in candidates.sort_values("ordinal").iterrows():
        program_id = str(row["program_id"])
        parent = row["parent_id"]
        family = str(row["family"])
        center = FAMILY_CENTERS[family]
        if not isinstance(parent, str):
            positions[program_id] = roots[str(row["root_strategy"])]
            continue
        if parent not in positions:
            raise AssertionError(
                f"Parent {parent} was not positioned before child {program_id}"
            )
        sibling = children_seen.get(parent, 0)
        children_seen[parent] = sibling + 1
        direction = 1.0 if sibling % 2 == 0 else -1.0
        offset = direction * min(0.19, 0.045 * (1 + sibling // 2))
        proposed = positions[parent] + offset + stable_jitter(program_id, 0.020)
        positions[program_id] = min(center + 0.36, max(center - 0.36, proposed))
    return positions


def insight_symbol(kind: str) -> DrawingArea:
    symbol = DrawingArea(11.0, 10.0, 0.0, 0.0)
    if kind == "evaluated":
        symbol.add_artist(
            Line2D(
                [5.5],
                [4.0],
                marker="o",
                markersize=5.4,
                markerfacecolor=base.FAMILY_COLORS["Rooms / districts"],
                markeredgecolor="white",
                markeredgewidth=0.6,
                linestyle="none",
            )
        )
    elif kind == "finetuned":
        symbol.add_artist(
            Line2D(
                [5.5],
                [4.0],
                marker="o",
                markersize=7.3,
                markerfacecolor="white",
                markeredgecolor=base.BRANDED_TEXT_COLOR,
                markeredgewidth=0.8,
                linestyle="none",
            )
        )
        symbol.add_artist(
            Line2D(
                [5.5],
                [4.0],
                marker="o",
                markersize=4.7,
                markerfacecolor=base.FAMILY_COLORS["Rooms / districts"],
                markeredgecolor="white",
                markeredgewidth=0.4,
                linestyle="none",
            )
        )
    elif kind == "promoted":
        symbol.add_artist(
            Line2D(
                [5.5],
                [4.0],
                marker="*",
                markersize=9.0,
                markerfacecolor=base.EVO_CORE_COLOR,
                markeredgecolor="white",
                markeredgewidth=1.0,
                linestyle="none",
            )
        )
    else:
        raise ValueError(kind)
    return symbol


def recolored_map(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        source = np.asarray(image.convert("RGBA"))
    obstacle = source[:, :, 3] > 0
    free_rgba = np.asarray((*base.color_to_rgba(MAP_FREE)[:3], 255), dtype=np.uint8)
    obstacle_rgba = np.asarray(
        (*base.color_to_rgba(base.BRANDED_TEXT_COLOR)[:3], 255),
        dtype=np.uint8,
    )
    rendered = np.empty_like(source)
    rendered[:, :] = free_rgba
    rendered[obstacle] = obstacle_rgba
    return rendered


def add_map(
    ax: plt.Axes,
    path: Path,
    center: tuple[float, float],
    *,
    zoom: float,
    border_color: str,
) -> None:
    image = OffsetImage(
        recolored_map(path),
        zoom=zoom,
        interpolation="nearest",
    )
    box = AnnotationBbox(
        image,
        center,
        xycoords=ax.transAxes,
        frameon=True,
        pad=0.015,
        bboxprops={
            "boxstyle": "round,pad=0.015,rounding_size=0.035",
            "facecolor": MAP_FREE,
            "edgecolor": border_color,
            "linewidth": 0.90,
        },
        zorder=3,
    )
    ax.add_artist(box)


def card_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    size: float,
    weight: str = "normal",
    color: str = base.BRANDED_TEXT_COLOR,
    linespacing: float = 1.10,
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=size,
        fontweight=weight,
        color=color,
        linespacing=linespacing,
    )
