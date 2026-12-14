"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
from pathlib import Path
import matplotlib
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, VPacker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath
from . import lineage_helpers as wide

matplotlib.use("Agg")

base = wide.base


WORK = Path(__file__).resolve().parents[1] / "build/figures"


OUTPUT_NAME = "appendix_lineage"


FIGURE_SIZE_IN = (3.28, 6.20)


DISPLAYED_REFLECTIONS = (18, 44)


PHASES = (
    (0.5, 55.0, "Random", 0.025),
    (55.0, 69.0, "Elite", 0.070),
    (69.0, 83.5, "Champion", 0.115),
)


PROMOTION_OFFSETS = {
    3: (3, 5),
    23: (3, 5),
    81: (-39, 8),
}


def add_compact_legend(fig: plt.Figure) -> None:
    semantics = HPacker(
        children=[
            base.legend_entry(
                wide.insight_symbol("evaluated"),
                "Program",
                fontsize=6.8,
            ),
            base.legend_entry(
                wide.insight_symbol("finetuned"),
                "Fine-tuned",
                fontsize=6.8,
            ),
            base.legend_entry(
                wide.insight_symbol("promoted"),
                "Update",
                fontsize=6.8,
            ),
        ],
        align="center",
        pad=0.0,
        sep=7.0,
    )
    note = base.legend_text(
        "Color / lane = root-family ancestry",
        fontsize=6.5,
        bold=True,
    )
    legend = AnchoredOffsetbox(
        loc="upper center",
        child=VPacker(
            children=[semantics, note],
            align="center",
            pad=0.0,
            sep=2.0,
        ),
        frameon=False,
        bbox_to_anchor=(0.57, 0.963),
        bbox_transform=fig.transFigure,
        borderpad=0.0,
        pad=0.0,
    )
    fig.add_artist(legend)


def draw_compact_phase_header(ax: plt.Axes) -> None:
    ax.set_xlim(0.5, wide.DISPLAY_MAX_ORDINAL + 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    for start, end, label, alpha in PHASES:
        ax.axvspan(
            start,
            end,
            color=base.POLICY_SHADE,
            alpha=alpha,
            zorder=0,
        )
        ax.text(
            (start + end) / 2.0,
            0.50,
            label,
            ha="center",
            va="center",
            color=base.MUTED,
            fontfamily=base.FONT_FAMILY,
            fontweight="bold",
            fontsize=5.9 if start >= 55.0 else 6.3,
            linespacing=0.88,
        )
    for boundary in (55.0, 69.0):
        ax.axvline(
            boundary,
            color=base.BRANDED_BORDER_COLOR,
            lw=0.65,
            ls=(0, (1.7, 1.5)),
            alpha=0.90,
        )


def draw_compact_lineage_tree(
    ax: plt.Axes,
    run: base.RunData,
    positions: dict[str, float],
) -> None:
    candidates = run.candidates
    ax.set_xlim(0.5, wide.DISPLAY_MAX_ORDINAL + 0.5)
    ax.set_ylim(-0.50, 4.50)
    ax.set_facecolor(base.BRANDED_AXES_BACKGROUND)
    ax.set_axisbelow(True)

    for family in base.FAMILY_ORDER:
        center = wide.FAMILY_CENTERS[family]
        ax.axhspan(
            center - 0.48,
            center + 0.48,
            color=base.FAMILY_COLORS[family],
            alpha=0.045,
            zorder=0,
        )
    for y in (-0.5, 0.5, 1.5, 2.5, 3.5, 4.5):
        ax.axhline(
            y,
            color=base.BRANDED_GRID_COLOR,
            lw=0.55,
            alpha=0.78,
            zorder=0.5,
        )
    for x in (20, 40, 60, 80):
        ax.axvline(
            x,
            color=base.BRANDED_GRID_COLOR,
            lw=0.40,
            alpha=0.58,
            zorder=0.6,
        )
    for boundary in (55.0, 69.0):
        ax.axvline(
            boundary,
            color=base.BRANDED_BORDER_COLOR,
            lw=0.65,
            ls=(0, (1.7, 1.5)),
            alpha=0.88,
            zorder=1,
        )
    for ordinal in wide.PROMOTION_GAINS:
        ax.axvline(
            ordinal,
            color=base.EVO_CORE_COLOR,
            lw=0.65,
            alpha=0.14,
            zorder=1,
        )

    by_id = {
        str(row["program_id"]): row
        for _, row in candidates.iterrows()
    }
    for _, child in candidates.loc[candidates["parent_id"].notna()].iterrows():
        parent = by_id[str(child["parent_id"])]
        xs = [float(parent["ordinal"]), float(child["ordinal"])]
        ys = [
            positions[str(parent["program_id"])],
            positions[str(child["program_id"])],
        ]
        if int(child["promoted"]) == 1:
            ax.plot(
                xs,
                ys,
                color=base.EVO_CORE_COLOR,
                lw=2.0,
                alpha=0.94,
                solid_capstyle="round",
                zorder=3.0,
            )
            ax.plot(
                xs,
                ys,
                color=base.EVO_HIGHLIGHT_COLOR,
                lw=0.70,
                alpha=0.96,
                solid_capstyle="round",
                zorder=3.2,
            )
        else:
            finetuned = int(child["finetuned"]) == 1
            ax.plot(
                xs,
                ys,
                color=base.FAMILY_COLORS[str(child["family"])],
                lw=0.68 if finetuned else 0.45,
                alpha=0.36 if finetuned else 0.19,
                solid_capstyle="round",
                zorder=2,
            )

    ordinary = candidates.loc[candidates["promoted"].eq(0)]
    for family in base.FAMILY_ORDER:
        family_rows = ordinary.loc[ordinary["family"].eq(family)]
        non_finetuned = family_rows.loc[family_rows["finetuned"].eq(0)]
        finetuned = family_rows.loc[family_rows["finetuned"].eq(1)]
        ax.scatter(
            non_finetuned["ordinal"],
            [positions[str(pid)] for pid in non_finetuned["program_id"]],
            s=13,
            marker="o",
            facecolor=base.FAMILY_COLORS[family],
            edgecolor="white",
            linewidth=0.38,
            alpha=0.84,
            zorder=5,
        )
        if not finetuned.empty:
            ys = [positions[str(pid)] for pid in finetuned["program_id"]]
            ax.scatter(
                finetuned["ordinal"],
                ys,
                s=31,
                marker="o",
                facecolor="none",
                edgecolor=base.BRANDED_TEXT_COLOR,
                linewidth=0.60,
                alpha=0.84,
                zorder=5.2,
            )
            ax.scatter(
                finetuned["ordinal"],
                ys,
                s=18,
                marker="o",
                facecolor=base.FAMILY_COLORS[family],
                edgecolor="white",
                linewidth=0.42,
                alpha=0.98,
                zorder=5.4,
            )

    promotions = candidates.loc[candidates["promoted"].eq(1)].sort_values("ordinal")
    for promotion_number, (_, row) in enumerate(promotions.iterrows(), start=1):
        ordinal = int(row["ordinal"])
        y = positions[str(row["program_id"])]
        ax.scatter(
            ordinal,
            y,
            s=96 if ordinal == 81 else 84,
            marker="*",
            facecolor=base.EVO_CORE_COLOR,
            edgecolor="white",
            linewidth=0.85,
            zorder=8,
        )
        label = f"P{promotion_number} {wide.PROMOTION_GAINS[ordinal]}"
        annotation = ax.annotate(
            label,
            (ordinal, y),
            xytext=PROMOTION_OFFSETS[ordinal],
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=6.8,
            fontweight="bold",
            color=base.EVO_CORE_COLOR,
            zorder=9,
        )
        annotation.set_path_effects(
            [
                path_effects.Stroke(linewidth=1.8, foreground="white"),
                path_effects.Normal(),
            ]
        )

    for ordinal in DISPLAYED_REFLECTIONS:
        row = candidates.loc[candidates["ordinal"].eq(ordinal)].iloc[0]
        y = positions[str(row["program_id"])]
        family_color = base.FAMILY_COLORS[str(row["family"])]
        ax.scatter(
            ordinal,
            y,
            s=66,
            marker="D",
            facecolor="white",
            edgecolor=base.BRANDED_TEXT_COLOR,
            linewidth=0.95,
            zorder=7,
        )
        ax.scatter(
            ordinal,
            y,
            s=40,
            marker="D",
            facecolor="white",
            edgecolor=family_color,
            linewidth=1.05,
            zorder=7.1,
        )
        callout = ax.annotate(
            f"#{ordinal}",
            (ordinal, y),
            xytext=(3, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            fontsize=5.5,
            fontweight="bold",
            color=base.BRANDED_TEXT_COLOR,
            zorder=7.2,
        )
        callout.set_path_effects(
            [
                path_effects.Stroke(linewidth=1.5, foreground="white"),
                path_effects.Normal(),
            ]
        )

    ax.set_yticks(
        [wide.FAMILY_CENTERS[family] for family in reversed(base.FAMILY_ORDER)]
    )
    ax.set_yticklabels(
        [
            base.FAMILY_LABELS[family]
            for family in reversed(base.FAMILY_ORDER)
        ],
        fontweight="bold",
        color=base.BRANDED_TEXT_COLOR,
        fontsize=6.4,
    )
    ax.set_xticks([1, 20, 40, 60, 80])
    ax.tick_params(
        axis="x",
        pad=1.0,
        length=2.8,
        colors=base.BRANDED_TEXT_COLOR,
        labelsize=6.3,
    )
    ax.tick_params(axis="y", pad=2.5, length=0)
    ax.spines[:].set_visible(False)


def add_card_background(ax: plt.Axes, color: str) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    card = FancyBboxPatch(
        (0.018, 0.045),
        0.964,
        0.900,
        boxstyle="round,pad=0.006,rounding_size=0.045",
        transform=ax.transAxes,
        facecolor=wide.CARD_FILL,
        edgecolor=base.BRANDED_BORDER_COLOR,
        linewidth=0.80,
        zorder=0,
    )
    ax.add_patch(card)
    ax.plot(
        [0.040, 0.960],
        [0.930, 0.930],
        transform=ax.transAxes,
        color=color,
        lw=2.0,
        solid_capstyle="round",
        zorder=2,
    )


def add_reflection_badge(
    ax: plt.Axes,
    x: float,
    text: str,
    color: str,
    width: float,
) -> None:
    badge = FancyBboxPatch(
        (x - 0.010, 0.775),
        width,
        0.145,
        boxstyle="round,pad=0.005,rounding_size=0.022",
        transform=ax.transAxes,
        facecolor=color,
        edgecolor=color,
        linewidth=0.60,
        alpha=0.10,
        zorder=1.5,
    )
    ax.add_patch(badge)
    ax.text(
        x,
        0.847,
        text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=color,
        zorder=2,
    )


def add_reflection_copy(
    ax: plt.Axes,
    x: float,
    first_line: str,
    second_line: str,
    color: str,
) -> None:
    ax.text(
        x,
        0.350,
        "Reflection:",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.6,
        fontweight="bold",
        color=color,
    )
    ax.text(
        x,
        0.230,
        f"{first_line}\n{second_line}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.3,
        color=base.MUTED,
        linespacing=1.05,
    )


def draw_candidate_reflection(
    ax: plt.Axes,
    insight: dict[str, object],
) -> None:
    color = base.FAMILY_COLORS["Rings / rivers"]
    add_card_background(ax, color)
    wide.add_map(
        ax,
        wide.MAP_DIR / str(insight["map_asset"]),
        (0.145, 0.49),
        zoom=0.068,
        border_color=color,
    )
    ax.text(
        0.145,
        0.125,
        "program #18",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=5.7,
        fontweight="bold",
        color=color,
    )
    x = 0.30
    add_reflection_badge(ax, x, "CANDIDATE REFLECTION", color, 0.45)
    wide.card_text(ax, x, 0.650, "Ring exploration  #18", size=7.4, weight="bold")
    wide.card_text(
        ax,
        x,
        0.475,
        "Expert-Policy Gap  0.24 < 0.30",
        size=5.8,
        weight="bold",
    )
    add_reflection_copy(
        ax,
        x,
        "Rings + spokes are too easy;",
        "add tighter merge points.",
        color,
    )


def draw_lineage_reflection(
    ax: plt.Axes,
    insight: dict[str, object],
) -> None:
    color = base.FAMILY_COLORS["Warehouse / lattice"]
    add_card_background(ax, color)
    assets = [str(value) for value in insight["map_assets"]]
    wide.add_map(
        ax,
        wide.MAP_DIR / assets[0],
        (0.080, 0.46),
        zoom=0.050,
        border_color=color,
    )
    wide.add_map(
        ax,
        wide.MAP_DIR / assets[1],
        (0.225, 0.46),
        zoom=0.050,
        border_color=color,
    )
    ax.annotate(
        "",
        xy=(0.171, 0.46),
        xytext=(0.132, 0.46),
        xycoords=ax.transAxes,
        arrowprops={
            "arrowstyle": "-|>",
            "color": base.BRANDED_TEXT_COLOR,
            "linewidth": 1.0,
            "mutation_scale": 7.0,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        zorder=4,
    )
    for x, label in (
        (0.080, "program\n#43"),
        (0.225, "program\n#44"),
    ):
        ax.text(
            x,
            0.755,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=5.3,
            fontweight="bold",
            color=color,
            linespacing=0.98,
        )

    x = 0.35
    add_reflection_badge(ax, x, "LINEAGE REFLECTION", color, 0.41)
    wide.card_text(
        ax,
        x,
        0.650,
        "Warehouse lineage  #43 -> #44",
        size=7.2,
        weight="bold",
    )
    wide.card_text(
        ax,
        x,
        0.475,
        "Expert-Policy Gap  0.21 -> 0.26",
        size=5.8,
        weight="bold",
    )
    add_reflection_copy(
        ax,
        x,
        "Fewer detours raised Gap by 24%;",
        "still below the 0.30 threshold.",
        color,
    )


def data_to_figure(
    fig: plt.Figure,
    ax: plt.Axes,
    point: tuple[float, float],
) -> tuple[float, float]:
    display = ax.transData.transform(point)
    return tuple(fig.transFigure.inverted().transform(display))


def axes_to_figure(
    fig: plt.Figure,
    ax: plt.Axes,
    point: tuple[float, float],
) -> tuple[float, float]:
    display = ax.transAxes.transform(point)
    return tuple(fig.transFigure.inverted().transform(display))


def add_curved_reflection_arrows(
    fig: plt.Figure,
    tree_ax: plt.Axes,
    card_axes: tuple[plt.Axes, plt.Axes],
    run: base.RunData,
    positions: dict[str, float],
) -> None:
    candidates = run.candidates

    row18 = candidates.loc[candidates["ordinal"].eq(18)].iloc[0]
    start18 = data_to_figure(
        fig,
        tree_ax,
        (18.0, positions[str(row18["program_id"])]),
    )
    end18 = axes_to_figure(fig, card_axes[0], (0.145, 0.955))
    path18 = MplPath(
        [
            start18,
            (start18[0] - 0.045, start18[1] - 0.075),
            (end18[0] + 0.045, end18[1] + 0.045),
            end18,
        ],
        [
            MplPath.MOVETO,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
        ],
    )
    arrow18 = FancyArrowPatch(
        path=path18,
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=8.0,
        linewidth=1.25,
        color=base.FAMILY_COLORS["Rings / rivers"],
        shrinkA=5.0,
        shrinkB=2.0,
        clip_on=False,
        zorder=6,
    )
    arrow18.set_path_effects(
        [
            path_effects.Stroke(linewidth=2.8, foreground="white"),
            path_effects.Normal(),
        ]
    )
    fig.add_artist(arrow18)

    row44 = candidates.loc[candidates["ordinal"].eq(44)].iloc[0]
    diamond44 = data_to_figure(
        fig,
        tree_ax,
        (44.0, positions[str(row44["program_id"])]),
    )
    # Leave visible clearance around the diamond, exit through the Warehouse
    # lane, and descend in the outside gutter.  The final control point shares
    # the endpoint x-coordinate so the arrowhead meets the card vertically.
    start44 = (diamond44[0] + 0.024, diamond44[1])
    end44 = axes_to_figure(fig, card_axes[1], (0.900, 0.955))
    corridor_x = 0.986
    lane_exit_y = start44[1] - 0.024
    card_turn_y = end44[1] + 0.055
    path44 = MplPath(
        [
            start44,
            (start44[0] + 0.075, start44[1]),
            (corridor_x, lane_exit_y + 0.040),
            (corridor_x, lane_exit_y),
            (corridor_x, lane_exit_y - 0.085),
            (corridor_x, card_turn_y + 0.055),
            (corridor_x, card_turn_y),
            (corridor_x, card_turn_y - 0.026),
            (end44[0], end44[1] + 0.026),
            end44,
        ],
        [
            MplPath.MOVETO,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
            MplPath.CURVE4,
        ],
    )
    arrow44 = FancyArrowPatch(
        path=path44,
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=7.2,
        linewidth=1.05,
        color=base.FAMILY_COLORS["Warehouse / lattice"],
        shrinkA=0.0,
        shrinkB=2.0,
        clip_on=False,
        zorder=6,
    )
    arrow44.set_path_effects(
        [
            path_effects.Stroke(linewidth=2.25, foreground="white"),
            path_effects.Normal(),
        ]
    )
    fig.add_artist(arrow44)


def save_figure(fig):
    WORK.mkdir(parents=True,exist_ok=True)
    for fmt in ("png","pdf","svg"):
        fig.savefig(WORK / f"{OUTPUT_NAME}.{fmt}",facecolor="white")


def render(
    run: base.RunData,
    insights: dict[int, dict[str, object]],
    positions: dict[str, float],
) -> None:
    fig = plt.figure(figsize=FIGURE_SIZE_IN, facecolor="white")
    phase_ax = fig.add_axes((0.235, 0.858, 0.735, 0.035))
    tree_ax = fig.add_axes((0.235, 0.590, 0.735, 0.255))
    card1_ax = fig.add_axes((0.060, 0.305, 0.915, 0.220))
    card2_ax = fig.add_axes((0.060, 0.075, 0.915, 0.220))

    add_compact_legend(fig)
    draw_compact_phase_header(phase_ax)
    draw_compact_lineage_tree(tree_ax, run, positions)
    fig.text(
        0.605,
        0.557,
        "Evaluated map-generator program",
        ha="center",
        va="center",
        fontsize=7.4,
        fontweight="bold",
        color=base.BRANDED_TEXT_COLOR,
    )
    draw_candidate_reflection(card1_ax, insights[18])
    draw_lineage_reflection(card2_ax, insights[44])

    fig.canvas.draw()
    base.rounded_axis_frame(tree_ax)
    add_curved_reflection_arrows(
        fig,
        tree_ax,
        (card1_ax, card2_ax),
        run,
        positions,
    )
    save_figure(fig)
    plt.close(fig)
