"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import DrawingArea, HPacker, TextArea
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
import pandas as pd

matplotlib.use("Agg")

WORK = Path(__file__).resolve().parents[1]


DISPLAY_MAX_ORDINAL = 83


GAP_GATE = 0.3


FAMILY_ORDER = [
    "Rooms / districts",
    "Mazes / tunnels",
    "Warehouse / lattice",
    "Rings / rivers",
    "Organic / random",
]


@dataclass(frozen=True)
class RunData:
    candidates: pd.DataFrame
    events: pd.DataFrame
    promotions: pd.DataFrame


GAP_DOMAIN = (0.00, 1.50)


GAP_FILL = "#E4EEF2"


SOC_FILL = "#F4F7F8"


SEPARATOR_COLOR = "#748E99"


SEPARATOR_LINEWIDTH = 1.6


BRANDED_AXES_BACKGROUND = "#F4F7F8"


BRANDED_GRID_COLOR = "#C2CDD1"


BRANDED_BORDER_COLOR = "#8FA4AD"


BRANDED_TEXT_COLOR = "#24343A"


EVO_CORE_COLOR = "#6D28D9"


EVO_HIGHLIGHT_COLOR = "#F0ABFC"


POLICY_SHADE = "#7D8790"


MUTED = "#65757C"


FONT_FAMILY = "JetBrains Mono"


FONT_DIR = WORK / "assets/fonts"


FONT_FILES = (
    FONT_DIR / "JetBrainsMono-Regular.ttf",
    FONT_DIR / "JetBrainsMono-Bold.ttf",
)


FAMILY_COLORS = {
    "Rooms / districts": "#277EB6",
    "Mazes / tunnels": "#DF4F98",
    "Warehouse / lattice": "#D99A13",
    "Rings / rivers": "#00A6B8",
    "Organic / random": "#B86B65",
    "Unknown": BRANDED_BORDER_COLOR,
}


FAMILY_LABELS = {
    "Rooms / districts": "Rooms",
    "Mazes / tunnels": "Mazes",
    "Warehouse / lattice": "Warehouse",
    "Rings / rivers": "Rings",
    "Organic / random": "Random",
    "Unknown": "Unknown",
}


EVO_CORE_LINEWIDTH = 4.4


EVO_HIGHLIGHT_LINEWIDTH = 1.5


EVO_MARKER_AREA = 118.0


EVO_MARKER_EDGEWIDTH = 1.35


EVO_LEGEND_MARKER_SIZE = 10.0


CORNER_RADIUS_IN = 0.16


PROMOTION_PROGRAMS = {
    1: "06e226b1",
    2: "11c42021",
    3: "19c987b8",
}


PROMOTION_MAP_SPECS = ((32, 1), (32, 4))


PROMOTION_MAP_DIR = WORK / "assets/maps"


PROMOTION_LABEL_FONTSIZE = 8.5


PROMOTION_LABEL_STROKE_WIDTH = 2.0


PROMOTION_ARROW_LINEWIDTH = 1.35


CANDIDATE_ZORDER = 12


ANNOTATION_ZORDER = 13


PROMOTION_ZORDER = 14


def register_branded_font() -> Path:
    missing = [str(path) for path in FONT_FILES if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing branded font files: {missing}")
    for path in FONT_FILES:
        font_manager.fontManager.addfont(path)
    resolved = Path(font_manager.findfont(FONT_FAMILY, fallback_to_default=False))
    if not resolved.is_file() or "JetBrainsMono" not in resolved.name:
        raise RuntimeError(f"Could not resolve {FONT_FAMILY!r} from {FONT_DIR}")
    return resolved


def configure_branded_style() -> Path:
    font_path = register_branded_font()
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": 9.4,
            "font.weight": "normal",
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.2,
            "axes.labelcolor": BRANDED_TEXT_COLOR,
            "axes.titlecolor": BRANDED_TEXT_COLOR,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "text.color": BRANDED_TEXT_COLOR,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.3,
            "figure.dpi": 140,
            "savefig.dpi": 360,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return font_path


def load_evolution():
    data = WORK / "data/evolution"
    return RunData(pd.read_csv(data / "candidates.csv").sort_values("ordinal"),
                   pd.read_csv(data / "events.csv"),
                   pd.read_csv(data / "promotions.csv").sort_values("promotion_number"))


def active_checkpoint_before(run: RunData, ordinal: int) -> float:
    previous = run.promotions[run.promotions["ordinal"] < ordinal]
    if previous.empty:
        return 0.0
    return float(previous.iloc[-1]["cumulative_reduction_pct"])


def with_projected_soc(run: RunData, frame: pd.DataFrame) -> pd.DataFrame:
    projected = frame.copy()
    projected["active_checkpoint_reduction_pct"] = projected["ordinal"].map(
        lambda ordinal: active_checkpoint_before(run, int(ordinal))
    )
    local = projected["local_soc_reduction_pct"]
    active = projected["active_checkpoint_reduction_pct"]
    projected["projected_cumulative_reduction_pct"] = 100.0 * (
        1.0 - (1.0 - active / 100.0) * (1.0 - local / 100.0)
    )
    return projected


def displayed_candidates(run: RunData) -> pd.DataFrame:
    return with_projected_soc(
        run,
        run.candidates[run.candidates["ordinal"] <= DISPLAY_MAX_ORDINAL].copy(),
    )


def promotion_map_path(number: int, size: int, seed: int) -> Path:
    del size
    prefix = PROMOTION_PROGRAMS[number]
    return PROMOTION_MAP_DIR / f"{prefix}_seed{seed}.png"


def color_to_rgba(color: str) -> tuple[int, int, int, int]:
    value = color.removeprefix("#")
    if len(value) != 6:
        raise ValueError(f"Expected a six-digit color, got {color!r}")
    return (
        int(value[0:2], 16),
        int(value[2:4], 16),
        int(value[4:6], 16),
        255,
    )


def format_gain(value: float) -> str:
    number = f"{value:.1f}".rstrip("0").rstrip(".")
    return f"+{number}%"


def legend_text(text: str, *, fontsize: float, bold: bool = False) -> TextArea:
    return TextArea(
        text,
        textprops={
            "color": BRANDED_TEXT_COLOR,
            "fontfamily": FONT_FAMILY,
            "fontsize": fontsize,
            "fontweight": "bold" if bold else "normal",
            "va": "center",
        },
    )


def legend_entry(symbol: DrawingArea, label: str, *, fontsize: float) -> HPacker:
    return HPacker(
        children=[symbol, legend_text(label, fontsize=fontsize)],
        align="center",
        pad=0.0,
        sep=3.0,
    )


def checkpoint_legend_symbol() -> DrawingArea:
    symbol = DrawingArea(27.0, 10.0, 0.0, 0.0)
    y = 2.0
    symbol.add_artist(
        Line2D(
            [0.0, 27.0],
            [y, y],
            color=EVO_CORE_COLOR,
            linewidth=EVO_CORE_LINEWIDTH,
            solid_capstyle="butt",
        )
    )
    symbol.add_artist(
        Line2D(
            [0.0, 27.0],
            [y, y],
            color=EVO_HIGHLIGHT_COLOR,
            linewidth=EVO_HIGHLIGHT_LINEWIDTH,
            solid_capstyle="butt",
        )
    )
    symbol.add_artist(
        Line2D(
            [13.5],
            [y],
            marker="*",
            markersize=EVO_LEGEND_MARKER_SIZE,
            markerfacecolor=EVO_CORE_COLOR,
            markeredgecolor="white",
            markeredgewidth=EVO_MARKER_EDGEWIDTH,
            linestyle="none",
        )
    )
    return symbol


def gate_legend_symbol() -> DrawingArea:
    symbol = DrawingArea(24.0, 10.0, 0.0, 0.0)
    symbol.add_artist(
        Line2D(
            [0.0, 24.0],
            [2.0, 2.0],
            color=BRANDED_TEXT_COLOR,
            linewidth=0.82,
            linestyle="--",
        )
    )
    return symbol


def family_legend_symbol(family: str) -> DrawingArea:
    symbol = DrawingArea(8.0, 8.0, 0.0, 0.0)
    symbol.add_artist(
        Line2D(
            [4.0],
            [-1.0],
            marker="o",
            markersize=5.2,
            markerfacecolor=FAMILY_COLORS[family],
            markeredgecolor="white",
            markeredgewidth=0.5,
            linestyle="none",
        )
    )
    return symbol


def rounded_axis_frame(ax: plt.Axes) -> None:
    fig = ax.figure
    bbox = ax.get_position()
    width_in = bbox.width * fig.get_figwidth()
    height_in = bbox.height * fig.get_figheight()
    rx = min(CORNER_RADIUS_IN / width_in, 0.5)
    ry = min(CORNER_RADIUS_IN / height_in, 0.5)
    kx = 0.5522847498 * rx
    ky = 0.5522847498 * ry
    vertices = [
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
    path = MplPath(vertices, codes)
    existing_patches = list(ax.patches)
    clip_patch = PathPatch(
        path,
        transform=ax.transAxes,
        facecolor=BRANDED_AXES_BACKGROUND,
        edgecolor="none",
        clip_on=False,
        zorder=-10,
    )
    ax.set_facecolor("none")
    ax.patch.set_visible(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(clip_patch)
    for artist in [
        *ax.lines,
        *ax.collections,
        *existing_patches,
        *ax.get_xgridlines(),
        *ax.get_ygridlines(),
    ]:
        artist.set_clip_path(clip_patch)
    outline = PathPatch(
        path,
        transform=ax.transAxes,
        facecolor="none",
        edgecolor=BRANDED_BORDER_COLOR,
        linewidth=1.0,
        clip_on=False,
        zorder=20,
    )
    ax.add_patch(outline)


def add_promotion_guides(ax: plt.Axes, run: RunData) -> None:
    for _, row in run.promotions.iterrows():
        if int(row["ordinal"]) <= DISPLAY_MAX_ORDINAL:
            ax.axvline(
                float(row["ordinal"]),
                color=EVO_CORE_COLOR,
                lw=0.72,
                alpha=0.18,
                zorder=3,
            )
