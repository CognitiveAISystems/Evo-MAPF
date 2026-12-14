"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    AnnotationBbox,
    DrawingArea,
    HPacker,
    OffsetImage,
    TextArea,
    VPacker,
)
import numpy as np
import pandas as pd
from PIL import Image
from . import evolution_style as base

matplotlib.use("Agg")

WORK = Path(__file__).resolve().parents[1] / "build/figures"


OUTPUT_NAME = "evolution_trajectory"


FIGURE_SIZE_IN = (9.4, 3.2)


BANDS = {
    "gap": (0.00, 0.28),
    "soc": (0.28, 1.00),
}


GAP_SPAN = (0.020, 0.260)


SOC_SPAN = (0.315, 0.925)


GAP_DOMAIN = base.GAP_DOMAIN


GAP_GUIDE_VALUES = (0.0, 0.3, 0.9, 1.5)


SOC_DOMAIN = (0.0, 25.0)


NEUTRAL_OBSTACLE_COLOR = base.BRANDED_TEXT_COLOR


NEUTRAL_OBSTACLE_RGBA = np.asarray(
    base.color_to_rgba(NEUTRAL_OBSTACLE_COLOR),
    dtype=np.uint8,
)


FREE_RGBA = np.asarray((247, 243, 234, 255), dtype=np.uint8)


PROMOTION_STRUCTURE = {
    1: "Rooms root · winding corridors",
    2: "Random root · island chokepoints",
    3: "Rooms root · room–maze hybrid",
}


PROMOTION_CARD_POSITION = {
    1: (14.7, 10),
    2: (44.0, 10),
    3: (72.1, 10),
}


PROMOTION_ARROW_POSITION = {
    1: {"tail": (5.7, 15.7), "tip": (3.9, 16.9)},
    2: {"tail": (34.3, 15.7), "tip": (24.0, 20.8)},
    3: {"tail": (76.6, 16.7), "tip": (80.2, 21.2)},
}


PROMOTION_MAP_ZOOM = 0.185


PROMOTION_MAP_PAIR_SPACING = 2.4


PROMOTION_DESCRIPTOR_FONTSIZE = 6.8


PROMOTION_SEED_FONTSIZE = 6.1


def linear_map(
    value: float | pd.Series | np.ndarray,
    domain: tuple[float, float],
    span: tuple[float, float],
) -> float | np.ndarray:
    values = np.asarray(value, dtype=float)
    mapped = span[0] + (values - domain[0]) * (span[1] - span[0]) / (
        domain[1] - domain[0]
    )
    return float(mapped) if mapped.ndim == 0 else mapped


def promotion_candidate(run: base.RunData, number: int) -> pd.Series:
    promotion = run.promotions.loc[
        run.promotions["promotion_number"].eq(number)
    ].iloc[0]
    return run.candidates.loc[
        run.candidates["ordinal"].eq(int(promotion["ordinal"]))
    ].iloc[0]


def neutralized_promotion_map(
    run: base.RunData,
    number: int,
    size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    path = base.promotion_map_path(number, size, seed)
    with Image.open(path) as image:
        source = np.asarray(image.convert("RGBA"))

    candidate = promotion_candidate(run, number)
    source_obstacle = np.asarray(
        base.color_to_rgba(base.FAMILY_COLORS[str(candidate["family"])]),
        dtype=np.uint8,
    )
    free_mask = np.all(source == FREE_RGBA, axis=2)
    obstacle_mask = np.all(source == source_obstacle, axis=2)
    if not np.all(free_mask | obstacle_mask):
        raise AssertionError(f"Unexpected colors in frozen map {path.name}")

    rendered = source.copy()
    rendered[obstacle_mask] = NEUTRAL_OBSTACLE_RGBA
    if not np.array_equal(
        obstacle_mask,
        np.all(rendered == NEUTRAL_OBSTACLE_RGBA, axis=2),
    ):
        raise AssertionError(f"Neutral recoloring changed map geometry: {path.name}")
    return rendered, obstacle_mask


def add_composite_legend(fig: plt.Figure) -> None:
    top_row = HPacker(
        children=[
            base.legend_entry(
                base.checkpoint_legend_symbol(),
                "Active Checkpoint",
                fontsize=7.9,
            ),
            base.legend_entry(
                base.gate_legend_symbol(),
                "Fine-tuning threshold (LaCAM3 Gap ≥ 0.3)",
                fontsize=7.9,
            ),
        ],
        align="center",
        pad=0.0,
        sep=11.0,
    )
    ancestry_row = HPacker(
        children=[
            base.legend_text(
                "Point color = root ancestry:",
                fontsize=7.8,
                bold=True,
            ),
            *[
                base.legend_entry(
                    base.family_legend_symbol(family),
                    base.FAMILY_LABELS[family],
                    fontsize=7.8,
                )
                for family in base.FAMILY_ORDER
            ],
        ],
        align="center",
        pad=0.0,
        sep=7.0,
    )
    legend = AnchoredOffsetbox(
        loc="upper center",
        child=VPacker(
            children=[top_row, ancestry_row],
            align="center",
            pad=0.0,
            sep=2.8,
        ),
        frameon=False,
        bbox_to_anchor=(0.55, 0.992),
        bbox_transform=fig.transFigure,
        borderpad=0.0,
        pad=0.0,
    )
    fig.add_artist(legend)


def add_band_structure(ax: plt.Axes) -> None:
    for name, (low, high) in BANDS.items():
        ax.axhspan(
            low,
            high,
            color={"gap": base.GAP_FILL, "soc": base.SOC_FILL}[name],
            zorder=0,
        )

    minor_grids = [
        *[
            linear_map(value, SOC_DOMAIN, SOC_SPAN)
            for value in np.linspace(0.0, 25.0, 11)
        ],
    ]
    ax.hlines(
        minor_grids,
        0.5,
        83.5,
        color=base.BRANDED_GRID_COLOR,
        lw=0.38,
        alpha=0.60,
        zorder=2,
    )

    major_grids = [
        *[
            linear_map(value, GAP_DOMAIN, GAP_SPAN)
            for value in GAP_GUIDE_VALUES
        ],
        *[
            linear_map(value, SOC_DOMAIN, SOC_SPAN)
            for value in np.linspace(0.0, 25.0, 6)
        ],
    ]
    ax.hlines(
        major_grids,
        0.5,
        83.5,
        color=base.BRANDED_GRID_COLOR,
        lw=0.60,
        alpha=0.86,
        zorder=2.2,
    )
    ax.hlines(
        BANDS["gap"][1],
        0.5,
        83.5,
        color=base.SEPARATOR_COLOR,
        lw=base.SEPARATOR_LINEWIDTH,
        zorder=3,
    )


def add_policy_phases(ax: plt.Axes) -> None:
    phases = [
        (0.5, 55.5, "Random Sampling", 0.0),
        (55.5, 69.5, "Elite Search\n+ Restarts", 0.050),
        (69.5, 83.5, "Champion\nRefinement", 0.018),
    ]
    for start, end, label, alpha in phases:
        if alpha:
            ax.axvspan(
                start,
                end,
                color=base.POLICY_SHADE,
                alpha=alpha,
                zorder=1,
            )
        ax.text(
            (start + end) / 2,
            0.992,
            label,
            ha="center",
            va="top",
            fontsize=7.7,
            color=base.MUTED,
            fontfamily=base.FONT_FAMILY,
            fontweight="bold",
            fontstyle="normal",
            linespacing=0.86,
            clip_on=True,
            zorder=9,
        )
    for boundary in (55.5, 69.5):
        ax.axvline(
            boundary,
            color=base.POLICY_SHADE,
            lw=0.72,
            ls=(0, (2, 2)),
            alpha=0.78,
            zorder=3,
        )


def add_shared_grid(ax: plt.Axes) -> None:
    grid_x = [1, 10, 20, 30, 40, 50, 60, 70, 80]
    ax.set_xticks(grid_x)
    ax.set_xticklabels([str(value) for value in grid_x])
    ax.vlines(
        grid_x,
        0.0,
        1.0,
        color=base.BRANDED_GRID_COLOR,
        lw=0.50,
        alpha=0.70,
        zorder=2,
    )
    ax.tick_params(axis="x", length=0, pad=0)
    ax.set_xlabel(
        "Evaluated map-generator program",
        labelpad=-1.5,
        fontsize=8.6,
        color=base.BRANDED_TEXT_COLOR,
        fontfamily=base.FONT_FAMILY,
        fontweight="bold",
    )


def add_composite_y_axis(ax: plt.Axes) -> None:
    ticks: list[tuple[float, str]] = []
    ticks.extend(
        (linear_map(value, GAP_DOMAIN, GAP_SPAN), f"{value:.1f}")
        for value in GAP_GUIDE_VALUES
    )
    ticks.extend(
        (linear_map(value, SOC_DOMAIN, SOC_SPAN), label)
        for value, label in (
            (0.0, "0"),
            (5.0, "5"),
            (10.0, "10"),
            (15.0, "15"),
            (20.0, "20"),
            (25.0, "25"),
        )
    )
    ticks.sort(key=lambda item: item[0])
    ax.set_yticks([item[0] for item in ticks])
    ax.set_yticklabels([item[1] for item in ticks])
    ax.tick_params(axis="y", length=2.5, width=0.6, pad=0.5, labelsize=7.9)

    for y, label in (
        (sum(BANDS["gap"]) / 2, "LaCAM3 Gap"),
        (sum(BANDS["soc"]) / 2, "SoC Reduction, %"),
    ):
        ax.text(
            -0.038,
            y,
            label,
            transform=ax.transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.6,
            color=base.BRANDED_TEXT_COLOR,
            fontweight="bold",
            clip_on=False,
        )


def family_scatter(
    ax: plt.Axes,
    frame: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    size: float,
    alpha: float,
    linewidth: float,
) -> None:
    y_values = pd.Series(np.asarray(y, dtype=float), index=frame.index)
    for family in base.FAMILY_ORDER:
        group = frame[frame["family"] == family]
        if group.empty:
            continue
        ax.scatter(
            group["ordinal"],
            y_values.loc[group.index],
            s=size,
            color=base.FAMILY_COLORS[family],
            alpha=alpha,
            edgecolor="white",
            linewidth=max(linewidth, 0.50),
            zorder=base.CANDIDATE_ZORDER,
        )


def active_step(run: base.RunData) -> tuple[np.ndarray, np.ndarray]:
    x = [0.5]
    y = [0.0]
    active = 0.0
    for _, row in run.promotions.sort_values("ordinal").iterrows():
        ordinal = float(row["ordinal"])
        if ordinal > base.DISPLAY_MAX_ORDINAL:
            break
        x.extend([ordinal, ordinal])
        y.extend([active, float(row["cumulative_reduction_pct"])])
        active = float(row["cumulative_reduction_pct"])
    x.append(base.DISPLAY_MAX_ORDINAL + 0.5)
    y.append(active)
    return np.asarray(x), np.asarray(y)


def descriptor_row(family: str, text: str) -> HPacker:
    dot = DrawingArea(6.0, 7.0, 0.0, 0.0)
    dot.add_artist(
        plt.Line2D(
            [3.0],
            [2.1],
            marker="o",
            markersize=4.0,
            markerfacecolor=base.FAMILY_COLORS[family],
            markeredgecolor="white",
            markeredgewidth=0.45,
            linestyle="none",
        )
    )
    label = TextArea(
        text,
        textprops={
            "color": base.BRANDED_TEXT_COLOR,
            "fontsize": PROMOTION_DESCRIPTOR_FONTSIZE,
            "fontweight": "bold",
            "ha": "center",
        },
    )
    return HPacker(
        children=[dot, label],
        align="center",
        pad=0.0,
        sep=1.2,
    )


def add_promotion_map_card(
    ax: plt.Axes,
    run: base.RunData,
    *,
    number: int,
    local_reduction_pct: float,
) -> None:
    candidate = promotion_candidate(run, number)
    family = str(candidate["family"])
    tiles = []
    for size, seed in base.PROMOTION_MAP_SPECS:
        image, _ = neutralized_promotion_map(run, number, size, seed)
        image_box = OffsetImage(
            image,
            zoom=PROMOTION_MAP_ZOOM,
            interpolation="nearest",
        )
        map_label = TextArea(
            f"seed{seed}",
            textprops={
                "color": base.MUTED,
                "fontsize": PROMOTION_SEED_FONTSIZE,
                "ha": "center",
            },
        )
        tiles.append(
            VPacker(
                children=[image_box, map_label],
                align="center",
                pad=0.0,
                sep=0.6,
            )
        )
    map_pair = HPacker(
        children=tiles,
        align="bottom",
        pad=0.0,
        sep=PROMOTION_MAP_PAIR_SPACING,
    )
    caption = TextArea(
        base.format_gain(local_reduction_pct),
        textprops={
            "color": base.EVO_CORE_COLOR,
            "fontsize": base.PROMOTION_LABEL_FONTSIZE,
            "fontweight": "bold",
            "ha": "center",
            "path_effects": [
                path_effects.Stroke(
                    linewidth=base.PROMOTION_LABEL_STROKE_WIDTH,
                    foreground="white",
                ),
                path_effects.Normal(),
            ],
        },
    )
    descriptor = descriptor_row(family, PROMOTION_STRUCTURE[number])
    card = VPacker(
        children=[caption, descriptor, map_pair],
        align="center",
        pad=0.0,
        sep=1.0,
    )
    card_x, card_soc = PROMOTION_CARD_POSITION[number]
    annotation = AnnotationBbox(
        card,
        (card_x, linear_map(card_soc, SOC_DOMAIN, SOC_SPAN)),
        xycoords="data",
        box_alignment=(0.5, 0.5),
        frameon=False,
        zorder=base.ANNOTATION_ZORDER,
    )
    ax.add_artist(annotation)


def add_promotion_arrow(ax: plt.Axes, number: int) -> None:
    tail_x, tail_soc = PROMOTION_ARROW_POSITION[number]["tail"]
    tip_x, tip_soc = PROMOTION_ARROW_POSITION[number]["tip"]
    ax.annotate(
        "",
        xy=(tip_x, linear_map(tip_soc, SOC_DOMAIN, SOC_SPAN)),
        xytext=(tail_x, linear_map(tail_soc, SOC_DOMAIN, SOC_SPAN)),
        arrowprops={
            "arrowstyle": "-|>",
            "color": base.EVO_CORE_COLOR,
            "lw": base.PROMOTION_ARROW_LINEWIDTH,
            "alpha": 1.0,
            "mutation_scale": 3.8,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        annotation_clip=False,
        zorder=base.ANNOTATION_ZORDER,
    )


def plot_soc(ax: plt.Axes, run: base.RunData, shown: pd.DataFrame) -> None:
    finetuned = shown[shown["local_soc_reduction_pct"].notna()]
    candidates = finetuned[~finetuned["promoted"].astype(bool)]

    for family in base.FAMILY_ORDER:
        group = candidates[candidates["family"] == family]
        if group.empty:
            continue
        ax.vlines(
            group["ordinal"],
            linear_map(
                group["active_checkpoint_reduction_pct"],
                SOC_DOMAIN,
                SOC_SPAN,
            ),
            linear_map(
                group["projected_cumulative_reduction_pct"],
                SOC_DOMAIN,
                SOC_SPAN,
            ),
            color=base.FAMILY_COLORS[family],
            lw=0.76,
            alpha=0.32,
            zorder=4,
        )
    family_scatter(
        ax,
        candidates,
        linear_map(
            candidates["projected_cumulative_reduction_pct"],
            SOC_DOMAIN,
            SOC_SPAN,
        ),
        size=27,
        alpha=0.88,
        linewidth=0.42,
    )

    step_x, step_value = active_step(run)
    step_y = linear_map(step_value, SOC_DOMAIN, SOC_SPAN)
    ax.plot(
        step_x,
        step_y,
        color=base.EVO_CORE_COLOR,
        lw=base.EVO_CORE_LINEWIDTH,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=7,
    )
    ax.plot(
        step_x,
        step_y,
        color=base.EVO_HIGHLIGHT_COLOR,
        lw=base.EVO_HIGHLIGHT_LINEWIDTH,
        solid_capstyle="butt",
        solid_joinstyle="miter",
        zorder=7.2,
    )

    for _, row in run.promotions.sort_values("ordinal").iterrows():
        ordinal = int(row["ordinal"])
        if ordinal > base.DISPLAY_MAX_ORDINAL:
            continue
        number = int(row["promotion_number"])
        final = number == len(run.promotions)
        y = linear_map(
            float(row["cumulative_reduction_pct"]),
            SOC_DOMAIN,
            SOC_SPAN,
        )
        ax.scatter(
            ordinal,
            y,
            marker="*",
            s=base.EVO_MARKER_AREA + (18.0 if final else 0.0),
            facecolor=base.EVO_CORE_COLOR,
            edgecolor="white",
            linewidth=base.EVO_MARKER_EDGEWIDTH,
            zorder=base.PROMOTION_ZORDER,
        )
        add_promotion_arrow(ax, number)
        add_promotion_map_card(
            ax,
            run,
            number=number,
            local_reduction_pct=float(row["verified_local_reduction_pct"]),
        )


def plot_gap(ax: plt.Axes, shown: pd.DataFrame) -> None:
    gap = shown[
        shown["adversarial_gap"].notna() & (shown["adversarial_gap"] > 0)
    ]
    family_scatter(
        ax,
        gap,
        linear_map(gap["adversarial_gap"], GAP_DOMAIN, GAP_SPAN),
        size=18,
        alpha=0.82,
        linewidth=0.32,
    )
    ax.hlines(
        linear_map(base.GAP_GATE, GAP_DOMAIN, GAP_SPAN),
        0.5,
        83.5,
        color=base.BRANDED_TEXT_COLOR,
        lw=0.80,
        ls="--",
        alpha=0.82,
        zorder=4,
    )


def add_shared_structure(ax: plt.Axes, run: base.RunData) -> None:
    add_band_structure(ax)
    add_policy_phases(ax)
    add_shared_grid(ax)
    base.add_promotion_guides(ax, run)
    add_composite_y_axis(ax)


def render(run: base.RunData) -> None:
    shown = base.displayed_candidates(run)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_IN, facecolor="white")
    ax.set_xlim(0.5, base.DISPLAY_MAX_ORDINAL + 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_axisbelow(True)
    ax.tick_params(
        axis="both",
        colors=base.BRANDED_TEXT_COLOR,
        labelcolor=base.BRANDED_TEXT_COLOR,
    )

    add_shared_structure(ax, run)
    plot_soc(ax, run, shown)
    plot_gap(ax, shown)
    add_composite_legend(fig)

    fig.subplots_adjust(left=0.087, right=0.994, top=0.835, bottom=0.105)
    fig.canvas.draw()
    base.rounded_axis_frame(ax)

    for fmt in ("png", "pdf", "svg"):
        for target in (WORK / f"{OUTPUT_NAME}.{fmt}",):
            target.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                target,
                bbox_inches="tight",
                pad_inches=0.040,
                facecolor="white",
            )
    plt.close(fig)
