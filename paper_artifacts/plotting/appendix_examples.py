"""Plotting and aggregation adapted from the submitted paper sources."""
from __future__ import annotations
import importlib.util
import math
from pathlib import Path
import sys
import matplotlib
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image
import yaml

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]


MAPS = ROOT / "assets/maps"


SOURCE_EVOLUTION_MAPS = ROOT / "assets/maps"


CONNECTIVITY_MAPS = ROOT / "assets/connectivity"


APPENDIX_SOURCES = ROOT.parent / "map_generator_tools/src"


VALIDATION_CONFIGS = ROOT / "assets/validation"


ABLATION_GENERATORS = ROOT / "assets/generators"


OUT = ROOT / "build/figures"


FONT_DIR = ROOT / "assets/fonts"


INK = "#24343A"


MUTED = "#687A82"


GRID = "#C2CDD1"


BORDER = "#8FA4AD"


PAPER = "#FFFFFF"


PANEL = "#F4F7F8"


WARM = "#F7F3EA"


ACCENT = "#B86B65"


ACCENT_DARK = "#9E4F4A"


TEAL = "#00A6B8"


BLUE = "#277EB6"


GOLD = "#D99A13"


PURPLE = "#6D28D9"


def configure_fonts() -> None:
    regular = FONT_DIR / "JetBrainsMono-Regular.ttf"
    bold = FONT_DIR / "JetBrainsMono-Bold.ttf"
    for path in (regular, bold):
        if path.exists():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": "JetBrains Mono" if regular.exists() else "DejaVu Sans Mono",
            "font.size": 8.5,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "savefig.facecolor": PAPER,
        }
    )


def load_map(name: str) -> np.ndarray:
    path = MAPS / name
    if not path.exists():
        path = SOURCE_EVOLUTION_MAPS / name
    with Image.open(path) as image:
        rgba = np.asarray(image.convert("RGBA"))
    rgb = rgba[:, :, :3].copy()
    alpha = rgba[:, :, 3:4].astype(float) / 255.0
    return (rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)


def rounded_panel(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    facecolor: str = PANEL,
    edgecolor: str = BORDER,
    linewidth: float = 0.8,
    radius: float = 0.015,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        clip_on=False,
    )
    ax.add_patch(patch)
    return patch


def add_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 8.0,
    color: str = INK,
    weight: str = "normal",
    family: str | None = None,
    ha: str = "left",
    va: str = "top",
    linespacing: float = 1.25,
) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=size,
        color=color,
        fontweight=weight,
        fontfamily=family,
        ha=ha,
        va=va,
        linespacing=linespacing,
    )


def add_map_inset(
    fig: plt.Figure,
    bounds: tuple[float, float, float, float],
    name: str,
    label: str,
    label_size: float = 7.3,
) -> plt.Axes:
    ax = fig.add_axes(bounds)
    ax.imshow(load_map(name), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.8)
    ax.set_title(label, fontsize=label_size, color=INK, pad=2.5)
    return ax


def save_figure_bundle(fig: plt.Figure, stem: str, *, pad_inches: float = 0.04) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            OUT / f"{stem}.{suffix}",
            dpi=320 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=pad_inches,
            facecolor=PAPER,
        )


def parse_grid(grid: str, *, source: str) -> list[str]:
    rows = [line.strip() for line in grid.splitlines() if line.strip()]
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError(f"Expected a non-empty rectangular map from {source}")
    return rows


def draw_obstacle_map(
    ax: plt.Axes,
    rows: list[str],
    *,
    obstacle_color: str,
    border_color: str,
    title: str,
    title_size: float = 6.8,
) -> None:
    obstacle = np.asarray(
        [[cell == "#" for cell in row] for row in rows],
        dtype=float,
    )
    free_rgb = np.asarray(matplotlib.colors.to_rgb("#F8FBFC"))
    obstacle_rgb = np.asarray(matplotlib.colors.to_rgb(obstacle_color))
    rgb = free_rgb[None, None, :] * (1.0 - obstacle[:, :, None])
    rgb += obstacle_rgb[None, None, :] * obstacle[:, :, None]
    ax.imshow(rgb, interpolation="nearest", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=title_size, fontweight="bold", color=INK, pad=2.5)
    for spine in ax.spines.values():
        spine.set_color(border_color)
        spine.set_linewidth(0.9)


def build_validation_layouts() -> None:
    movingai = yaml.safe_load(
        (VALIDATION_CONFIGS / "movingai_maps.yaml").read_text(encoding="utf-8")
    )
    warehouse = yaml.safe_load(
        (VALIDATION_CONFIGS / "warehouse_maps.yaml").read_text(encoding="utf-8")
    )
    examples = [
        (
            movingai["Berlin_1_256_00"],
            "MovingAI city tile A",
            BLUE,
            BLUE,
        ),
        (
            movingai["Berlin_1_256_01"],
            "MovingAI city tile B",
            BLUE,
            BLUE,
        ),
        (
            warehouse["warehouse_w12_h1_r6_c4_bg1_hg1_vg2"],
            "Warehouse layout A",
            GOLD,
            GOLD,
        ),
        (
            warehouse["warehouse_w12_h1_r6_c4_bg1_hg1_vg3"],
            "Warehouse layout B",
            GOLD,
            GOLD,
        ),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(3.3, 2.25),
        facecolor=PAPER,
        gridspec_kw={"height_ratios": [1.0, 0.48]},
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.02, wspace=0.08, hspace=0.20)
    for ax, (grid, title, obstacle_color, border_color) in zip(
        axes.flat,
        examples,
    ):
        draw_obstacle_map(
            ax,
            parse_grid(grid, source=title),
            obstacle_color=obstacle_color,
            border_color=border_color,
            title=title,
        )

    save_figure_bundle(fig, "appendix_validation_layouts", pad_inches=0.01)
    plt.close(fig)


def load_generator_sample(path: Path, *, seed: int) -> list[str]:
    source_root = str(APPENDIX_SOURCES)
    if source_root not in sys.path:
        sys.path.insert(0, source_root)
    spec = importlib.util.spec_from_file_location(f"appendix_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load generator program {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    generator = module.entrypoint()
    return parse_grid(
        generator(seed=seed, width=32, height=32),
        source=str(path),
    )


def build_ablation_generator_panel() -> None:
    examples = [
        ("dataset_a.py", "Generator A", TEAL),
        ("dataset_b.py", "Generator B", BLUE),
        ("dataset_c.py", "Generator C", GOLD),
        ("dataset_d.py", "Generator D", ACCENT),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.3, 3.05), facecolor=PAPER)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.02, wspace=0.10, hspace=0.18)
    for ax, (filename, title, accent) in zip(axes.flat, examples):
        rows = load_generator_sample(
            ABLATION_GENERATORS / filename,
            seed=0,
        )
        draw_obstacle_map(
            ax,
            rows,
            obstacle_color=INK,
            border_color=accent,
            title=title,
            title_size=7.2,
        )

    save_figure_bundle(fig, "appendix_ablation_generators", pad_inches=0.01)
    plt.close(fig)


def load_component_map(path: Path) -> tuple[np.ndarray, list[int], float]:
    rows = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 32 or any(len(row) != 32 for row in rows):
        raise ValueError(f"{path} must contain a 32x32 map")
    unexpected = set("".join(rows)) - {".", "#"}
    if unexpected:
        raise ValueError(f"{path} contains unsupported cells: {sorted(unexpected)}")

    free = np.asarray([[cell == "." for cell in row] for row in rows])
    labels = np.full(free.shape, -1, dtype=int)
    components: list[list[tuple[int, int]]] = []
    for row in range(free.shape[0]):
        for column in range(free.shape[1]):
            if not free[row, column] or labels[row, column] >= 0:
                continue
            component_id = len(components)
            stack = [(row, column)]
            labels[row, column] = component_id
            cells: list[tuple[int, int]] = []
            while stack:
                current_row, current_column = stack.pop()
                cells.append((current_row, current_column))
                for neighbor_row, neighbor_column in (
                    (current_row - 1, current_column),
                    (current_row + 1, current_column),
                    (current_row, current_column - 1),
                    (current_row, current_column + 1),
                ):
                    if (
                        0 <= neighbor_row < free.shape[0]
                        and 0 <= neighbor_column < free.shape[1]
                        and free[neighbor_row, neighbor_column]
                        and labels[neighbor_row, neighbor_column] < 0
                    ):
                        labels[neighbor_row, neighbor_column] = component_id
                        stack.append((neighbor_row, neighbor_column))
            components.append(cells)

    sizes = [len(component) for component in components]
    free_count = sum(sizes)
    score = math.exp(
        sum(math.log(size / free_count) for size in sizes) / len(sizes)
    )

    palette = [
        "#CBE8EE",
        "#F3DDB0",
        "#E6D5F5",
        "#F0CFCB",
        "#CFE3D4",
    ]
    rgb = np.zeros((*free.shape, 3), dtype=float)
    rgb[:, :, :] = np.asarray(matplotlib.colors.to_rgb(INK))
    component_order = sorted(
        range(len(components)),
        key=lambda component_id: sizes[component_id],
        reverse=True,
    )
    for color_index, component_id in enumerate(component_order):
        color = matplotlib.colors.to_rgb(palette[color_index % len(palette)])
        for row, column in components[component_id]:
            rgb[row, column] = color

    return rgb, sorted(sizes, reverse=True), score


def build_connectivity_examples() -> None:
    examples = [
        (0, [406], 1.0, "Connected"),
        (423, [247, 173], 0.492178046, "Two components\nnear-equal"),
        (1476, [381, 42], 0.299052037, "Two components\nimbalanced"),
        (279, [328, 37, 14, 14], 0.099928728, "Four components"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(3.3, 1.42), facecolor=PAPER)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.70, bottom=0.18, wspace=0.08)

    for ax, (seed, expected_sizes, expected_score, title) in zip(axes, examples):
        path = CONNECTIVITY_MAPS / f"program49_32x32_seed{seed}.map"
        rgb, sizes, score = load_component_map(path)
        if sizes != expected_sizes or not math.isclose(
            score,
            expected_score,
            rel_tol=1e-7,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"Unexpected connectivity for {path}: sizes={sizes}, score={score}"
            )

        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(
            title,
            fontsize=5.8,
            fontweight="bold",
            linespacing=1.05,
            pad=2.0,
            color=INK,
        )
        ax.set_xlabel(
            rf"$C(G)={score:.2f}$",
            fontsize=6.4,
            fontweight="bold",
            labelpad=2.0,
            color=INK,
        )
        for spine in ax.spines.values():
            spine.set_color(BORDER)
            spine.set_linewidth(0.55)

    save_figure_bundle(
        fig,
        "appendix_connectivity_examples",
        pad_inches=0.01,
    )
    plt.close(fig)


def build_generator_evolution() -> None:
    fig = plt.figure(figsize=(9.4, 5.75), facecolor=PAPER)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.axis("off")

    def add_case_panel(
        y: float,
        height: float,
        color: str,
        title: str,
    ) -> None:
        rounded_panel(
            canvas,
            (0.02, y),
            0.96,
            height,
            facecolor="#FAFBFB",
            edgecolor=BORDER,
            linewidth=0.9,
            radius=0.018,
        )
        canvas.plot(
            [0.035, 0.965],
            [y + height - 0.012, y + height - 0.012],
            transform=canvas.transAxes,
            color=color,
            linewidth=3.2,
            solid_capstyle="round",
        )
        add_text(
            canvas,
            0.04,
            y + height - 0.037,
            title,
            size=9.0,
            weight="bold",
            color=color,
        )

    add_case_panel(
        0.525,
        0.45,
        ACCENT,
        "(a) GEOMETRY REFINEMENT  |  RANDOM-FAMILY LINEAGE",
    )
    add_text(canvas, 0.145, 0.885, "Initial program #12", size=8.5, weight="bold", ha="center")
    add_map_inset(
        fig,
        (0.05, 0.675, 0.09, 0.139),
        "initial-program-12_32x32_seed0.png",
        "seed 0",
        label_size=7.8,
    )
    add_map_inset(
        fig,
        (0.155, 0.675, 0.09, 0.139),
        "initial-program-12_32x32_seed6.png",
        "seed 6",
        label_size=7.8,
    )
    add_text(canvas, 0.855, 0.885, "Generated child #23", size=8.5, weight="bold", ha="center")
    add_map_inset(
        fig,
        (0.755, 0.675, 0.09, 0.139),
        "generated-child-23_32x32_seed0.png",
        "seed 0",
        label_size=7.8,
    )
    add_map_inset(
        fig,
        (0.86, 0.675, 0.09, 0.139),
        "generated-child-23_32x32_seed6.png",
        "seed 6",
        label_size=7.8,
    )
    rounded_panel(canvas, (0.28, 0.625), 0.44, 0.255, facecolor=PANEL, linewidth=0.7)
    add_text(canvas, 0.30, 0.855, "Generator LLM mutation (abridged)", size=8.0, weight="bold")
    add_text(
        canvas,
        0.30,
        0.81,
        "- threshold = 0.40 + (seed % 3) * 0.05\n"
        "+ threshold = 0.48 + (seed % 3) * 0.05\n"
        "- corridor_width = 1 + int(rng.integers(0, 2))\n"
        "+ corridor_width = 1  # single-cell corridors\n"
        "- num_choke = max(1, int(len(corridor_junctions) * 0.2))\n"
        "+ num_choke = max(1, int(len(corridor_junctions) * 0.5))\n"
        "+ if free_n == 4 and ((py + px) % 2 == 0)\n"
        "+        and rng.random() < 0.30:\n"
        "+     grid[py, px] = 1  # local pinch",
        size=5.65,
        family="JetBrains Mono",
        linespacing=1.10,
    )
    add_text(
        canvas,
        0.30,
        0.595,
        "Expert-Policy Gap  0.13 -> 1.43  (+1.30)",
        size=8.1,
        weight="bold",
        color=ACCENT_DARK,
    )
    add_text(
        canvas,
        0.64,
        0.595,
        "Accepted update  4.8% lower validation SoC",
        size=8.1,
        weight="bold",
        color=PURPLE,
    )
    add_text(
        canvas,
        0.30,
        0.555,
        "Denser regions, single-cell corridors, and local pinches increase interaction pressure.",
        size=6.8,
        color=MUTED,
    )

    add_case_panel(
        0.035,
        0.45,
        GOLD,
        "(b) DETOUR SUPPRESSION  |  WAREHOUSE-FAMILY LINEAGE",
    )
    add_text(canvas, 0.13, 0.395, "Parent program #43", size=8.5, weight="bold", ha="center")
    add_map_inset(
        fig,
        (0.06, 0.125, 0.14, 0.205),
        "warehouse-parent-43_32x32_seed2.png",
        "seed 2",
        label_size=7.8,
    )
    add_text(canvas, 0.87, 0.395, "Child program #44", size=8.5, weight="bold", ha="center")
    add_map_inset(
        fig,
        (0.80, 0.125, 0.14, 0.205),
        "warehouse-child-44_32x32_seed2.png",
        "seed 2",
        label_size=7.8,
    )
    rounded_panel(canvas, (0.24, 0.125), 0.52, 0.245, facecolor=PANEL, linewidth=0.7)
    add_text(canvas, 0.26, 0.35, "Generator LLM mutation (abridged)", size=8.0, weight="bold")
    add_text(
        canvas,
        0.26,
        0.31,
        "- cross_aisle_every = 6 + seed % 4\n"
        "+ cross_aisle_every = 8 + seed % 4\n"
        "- door_gap_prob = .04 + .04 * (seed % 2)\n"
        "+ door_gap_prob = .00 + .02 * (seed % 2)\n"
        "- vstep = 5 + seed % 3\n"
        "+ vstep = 8 + seed % 3\n"
        "- if ... and rng.random() < 0.50:\n"
        "+ if ... and rng.random() < 0.75:",
        size=6.2,
        family="JetBrains Mono",
        linespacing=1.14,
    )
    add_text(
        canvas,
        0.26,
        0.10,
        "Expert-Policy Gap  0.21 -> 0.26  (+0.05)",
        size=8.1,
        weight="bold",
        color=GOLD,
    )
    add_text(
        canvas,
        0.585,
        0.10,
        "Below 0.30 adaptation threshold; transition lesson stored",
        size=7.5,
        weight="bold",
        color=INK,
    )
    add_text(
        canvas,
        0.26,
        0.06,
        "Fewer bypasses and merge points concentrate contention in the remaining passages.",
        size=6.8,
        color=MUTED,
    )

    for x0, x1, y, color in (
        (0.245, 0.28, 0.74, ACCENT),
        (0.72, 0.755, 0.74, ACCENT),
        (0.20, 0.24, 0.225, GOLD),
        (0.76, 0.80, 0.225, GOLD),
    ):
        canvas.add_patch(
            FancyArrowPatch(
                (x0, y),
                (x1, y),
                transform=canvas.transAxes,
                arrowstyle="-|>",
                mutation_scale=9,
                color=color,
                linewidth=1.1,
            )
        )

    save_figure_bundle(fig, "appendix_generator_evolution")
    plt.close(fig)


def build_semantic_memory() -> None:
    fig = plt.figure(figsize=(9.4, 3.45), facecolor=PAPER)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.axis("off")

    def add_top_rule(x: float, y: float, width: float, color: str) -> None:
        canvas.plot(
            [x, x + width],
            [y, y],
            transform=canvas.transAxes,
            color=color,
            linewidth=3.0,
            solid_capstyle="round",
        )

    def add_flow_arrow(
        start: tuple[float, float],
        end: tuple[float, float],
        color: str,
        *,
        connectionstyle: str = "arc3,rad=0.0",
    ) -> None:
        canvas.add_patch(
            FancyArrowPatch(
                start,
                end,
                transform=canvas.transAxes,
                arrowstyle="-|>",
                mutation_scale=10,
                color=color,
                linewidth=1.35,
                connectionstyle=connectionstyle,
            )
        )

    rounded_panel(canvas, (0.01, 0.02), 0.31, 0.96, facecolor="#FAFBFB")
    add_top_rule(0.025, 0.955, 0.28, GOLD)
    add_text(
        canvas,
        0.03,
        0.92,
        "Evaluated transition",
        size=9.0,
        weight="bold",
        color=GOLD,
    )
    add_map_inset(
        fig,
        (0.035, 0.56, 0.11, 0.24),
        "warehouse-parent-43_32x32_seed2.png",
        "parent program #43",
    )
    add_map_inset(
        fig,
        (0.185, 0.56, 0.11, 0.24),
        "warehouse-child-44_32x32_seed2.png",
        "child program #44",
    )
    add_flow_arrow((0.15, 0.68), (0.185, 0.68), GOLD)

    rounded_panel(canvas, (0.03, 0.34), 0.27, 0.19, facecolor=PANEL, linewidth=0.7)
    add_text(canvas, 0.045, 0.51, "Abridged source difference", size=7.2, weight="bold")
    add_text(
        canvas,
        0.045,
        0.462,
        "cross_aisles: 6-9 -> 8-11\n"
        "door_gap: .04-.08 -> .00-.02\n"
        "vstep: 5-7 -> 8-10",
        size=5.8,
        family="JetBrains Mono",
        linespacing=1.25,
    )
    add_text(canvas, 0.04, 0.285, "Measured change", size=7.4, weight="bold")
    add_text(
        canvas,
        0.04,
        0.235,
        "Connectivity       1.00 -> 1.00\n"
        "Expert-Policy Gap  0.21 -> 0.26",
        size=6.1,
        family="JetBrains Mono",
        linespacing=1.25,
    )

    rounded_panel(canvas, (0.35, 0.53), 0.385, 0.45, facecolor="#FAFBFB")
    add_top_rule(0.365, 0.955, 0.355, TEAL)
    add_text(canvas, 0.37, 0.92, "Candidate Reflection", size=8.8, weight="bold", color=TEAL)
    add_text(canvas, 0.37, 0.84, "Observes", size=7.2, weight="bold")
    add_text(
        canvas,
        0.44,
        0.84,
        "child code + metrics + artifacts",
        size=7.0,
        color=MUTED,
    )
    add_text(canvas, 0.37, 0.755, "Abridged candidate hypothesis", size=7.2, weight="bold")
    add_text(
        canvas,
        0.37,
        0.69,
        "Connectivity-guarded pinches create\n"
        "priority conflicts; preserve and extend\n"
        "them in future mutations.",
        size=7.4,
        color=INK,
    )

    rounded_panel(canvas, (0.35, 0.02), 0.385, 0.46, facecolor="#FAFBFB")
    add_top_rule(0.365, 0.455, 0.355, GOLD)
    add_text(canvas, 0.37, 0.42, "Lineage Reflection", size=8.8, weight="bold", color=GOLD)
    add_text(canvas, 0.37, 0.34, "Observes", size=7.2, weight="bold")
    add_text(
        canvas,
        0.44,
        0.34,
        "source diff + metric deltas",
        size=7.0,
        color=MUTED,
    )
    add_text(canvas, 0.37, 0.255, "Abridged transition lesson", size=7.2, weight="bold")
    add_text(
        canvas,
        0.37,
        0.19,
        "Wider cross-aisle spacing and fewer\n"
        "door gaps remove bypass routes and\n"
        "concentrate coordination conflicts.",
        size=7.4,
        color=INK,
    )

    rounded_panel(canvas, (0.78, 0.12), 0.20, 0.76, facecolor=WARM)
    add_top_rule(0.795, 0.855, 0.17, GOLD)
    add_text(
        canvas,
        0.88,
        0.81,
        "Semantic Evolution\nMemory",
        size=8.6,
        weight="bold",
        ha="center",
    )
    add_text(canvas, 0.80, 0.64, "Stored summaries", size=7.3, weight="bold", color=GOLD)
    add_text(canvas, 0.80, 0.58, "Candidate hypotheses", size=7.0, color=INK)
    add_text(canvas, 0.80, 0.515, "Transition lessons", size=7.0, color=INK)
    canvas.plot(
        [0.80, 0.96],
        [0.455, 0.455],
        transform=canvas.transAxes,
        color=GRID,
        linewidth=0.8,
    )
    add_text(
        canvas,
        0.88,
        0.40,
        "Combined with code, metrics,",
        size=7.0,
        color=MUTED,
        ha="center",
    )
    add_text(
        canvas,
        0.88,
        0.33,
        "and evaluator feedback\nfor future mutations",
        size=7.2,
        weight="bold",
        ha="center",
    )

    add_flow_arrow((0.32, 0.74), (0.35, 0.74), TEAL)
    add_flow_arrow((0.32, 0.245), (0.35, 0.245), GOLD)
    add_flow_arrow((0.735, 0.74), (0.78, 0.63), TEAL)
    add_flow_arrow((0.735, 0.245), (0.78, 0.37), GOLD)

    save_figure_bundle(fig, "appendix_semantic_memory", pad_inches=0.0)
    plt.close(fig)
