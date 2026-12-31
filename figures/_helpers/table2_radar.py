#!/usr/bin/env python3
"""Plot the 13 six-axis Table 2 Plan A profiles from the three-seed global means."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgba
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

if __package__ == "_helpers":
    from palettes import PALETTE_NAMES, get_palette
else:
    from figures.palettes import PALETTE_NAMES, get_palette


DEFAULT_PALETTE = "S1_B1_coral_cobalt"
OUTPUT_STEM = "Fig_Table2_model_radars"
FIGURE_MM = (180.0, 188.0)
DPI = 600
PYXIS = "part1_v23_feasible_gated"

STYLE = {
    "font.family": "Arial", "font.size": 5.6, "text.usetex": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.transparent": False, "savefig.bbox": None, "legend.frameon": False,
    "figure.autolayout": False, "figure.constrained_layout.use": False,
}


class RadarAxis(NamedTuple):
    column: str
    full_label: str
    short_label: str
    center: float
    rim: float


# Endpoints use CSV units. More negative Top-5 DS and lower SA plot farther out.
AXES = (
    RadarAxis("strict_hit_ratio_pct_mean", "Strict\n(0–20%)", "Strict", 0.0, 20.0),
    RadarAxis("standard_hit_ratio_pct_mean", "Std\n(0–50%)", "Std", 0.0, 50.0),
    RadarAxis("strict_retention_pct_mean", "Retent.\n(0–65%)", "Ret.", 0.0, 65.0),
    RadarAxis("ds_top5pct_strict_qual_mean", "Top-5 −DS\n(7.5–11.0)", "Top-5 −DS", -7.5, -11.0),
    RadarAxis("qed_mean_mean", "QED\n(0.4–0.8)", "QED", 0.40, 0.80),
    RadarAxis("sa_mean_mean", "SA↓\n(4.5–2.0)", "SA↓", 4.5, 2.0),
)
ANGLES = np.linspace(0, 2 * np.pi, len(AXES), endpoint=False)
CLOSED_ANGLES = np.append(ANGLES, 2 * np.pi)

BASELINES = (
    ("genmol", "GenMol", "PRIMARY"),
    ("graph_ga", "Graph GA", "PRIMARY"),
    ("hiervae", "HierVAE", "PRIMARY"),
    ("genetic_gfn", "Genetic GFN", "PRIMARY"),
    ("geam", "GEAM", "WARN"),
    ("augmented_memory", "Aug. Mem.", "PRIMARY"),
    ("rationalerl", "RationaleRL", "PRIMARY"),
    ("reinvent", "REINVENT4", "PRIMARY"),
    ("graph_grpo", "Graph-GRPO", "WARN"),
    ("freed", "FREED", "WARN"),
    ("mood", "MOOD", "WARN"),
    ("rxnflow", "RxnFlow", "SLATE"),
)
REFERENCE_STYLE = dict(lw=0.85, ls="--", alpha=0.60)


def load_models(path):
    """Read one finite global mean per selected arm and metric, in any CSV row order."""
    expected = {arm for arm, _, _ in BASELINES} | {PYXIS}
    columns = [axis.column for axis in AXES]
    models = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"arm", *columns}.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing CSV columns in {path}: {', '.join(sorted(missing))}")
        for row in reader:
            arm = (row["arm"] or "").strip()
            if arm not in expected:
                continue
            if arm in models:
                raise ValueError(f"Duplicate Table 2 arm {arm!r} in {path}")
            means = {}
            for column in columns:
                try:
                    value = float(row[column])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid {column} for {arm}: {row[column]!r}") from exc
                if not isfinite(value):
                    raise ValueError(f"Non-finite {column} for {arm}: {value}")
                means[column] = value
            models[arm] = means
    missing = expected.difference(models)
    if missing:
        raise ValueError(f"Missing Table 2 arms in {path}: {', '.join(sorted(missing))}")
    return models


def normalized_radii(means):
    return np.clip([(means[a.column] - a.center) / (a.rim - a.center) for a in AXES], 0.0, 1.0)


def caption(arm, means):
    """Use the original, unclipped means for all printed numbers."""
    strict = means["strict_hit_ratio_pct_mean"]
    top5 = f"{means['ds_top5pct_strict_qual_mean']:.2f}".replace("-", "−")
    sa = means["sa_mean_mean"]
    if arm == PYXIS:
        std = means["standard_hit_ratio_pct_mean"]
        ret = means["strict_retention_pct_mean"]
        qed = means["qed_mean_mean"]
        return (f"Strict {strict:.1f}% · Std {std:.1f}% · Ret. {ret:.1f}% · "
                f"Top-5 {top5} · QED {qed:.2f} · SA {sa:.2f}")
    return f"Strict {strict:.1f}% · Top-5 {top5} · SA {sa:.2f}"


def draw_web(ax, palette, *, rmax, label_radius, label_size, label_color, full_labels=False):
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set(ylim=(0, rmax), xticks=[], yticks=[])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)

    # Explicit vertices keep the rings straight in the polar projection.
    for radius in (0.33, 0.67, 1.0):
        outer = radius == 1.0
        ax.plot(CLOSED_ANGLES, np.full_like(CLOSED_ANGLES, radius),
                color=palette["BORDER" if outer else "GRID"], lw=0.65 if outer else 0.45,
                solid_joinstyle="miter", zorder=1)
    for theta, axis in zip(ANGLES, AXES):
        ax.plot([theta, theta], [0, 1], color=palette["GRID"], lw=0.45, zorder=0)
        dx, dy = np.sin(theta), np.cos(theta)
        ha = "center" if abs(dy) >= 0.7 else ("left" if dx > 0 else "right")
        va = "center" if abs(dy) < 0.7 else ("bottom" if dy > 0 else "top")
        ax.text(theta, label_radius, axis.full_label if full_labels else axis.short_label,
                ha=ha, va=va, linespacing=1.32,
                fontsize=label_size, color=label_color, clip_on=False)


def draw_profile(ax, radii, color, *, lw, ls="-", fill_alpha=0.0, alpha=1.0, ms=0, zorder=3):
    values = np.append(radii, radii[0])
    if fill_alpha:
        ax.fill(CLOSED_ANGLES, values, facecolor=color, edgecolor="none",
                alpha=fill_alpha, zorder=2)
    line, = ax.plot(CLOSED_ANGLES, values, color=color, lw=lw, ls=ls, alpha=alpha,
                    marker="o" if ms else None, ms=ms, markeredgewidth=0,
                    markevery=slice(0, -1), solid_joinstyle="round", zorder=zorder)
    return line


def draw_scale_legend(fig, palette):
    ax = fig.add_axes([0.485, 0.690, 0.485, 0.255], label="Metric scales and legend")
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0.01, 0.95, "Axis scales (center → outer rim; outer = better)",
            ha="left", va="center", fontsize=6.2, fontweight="bold", color=palette["INK"])

    text_style = dict(va="center", fontsize=5.5, color=palette["TEXT_SUB"])
    for x, label, align in ((0.01, "Axis", "left"), (0.24, "Table 2 metric", "left"),
                            (0.99, "Range", "right")):
        ax.text(x, 0.84, label, ha=align, fontweight="bold", **text_style)
    rows = (
        (0.73, "Strict hit ratio", "0 → 20%"),
        (0.63, "Standard hit ratio", "0 → 50%"),
        (0.53, "Strict retention (Strict / Std)", "0 → 65%"),
        (0.43, "Top-5% strict-qualified −DS", "7.5 → 11.0 kcal/mol"),
        (0.33, "Mean QED", "0.40 → 0.80"),
        (0.23, "Mean SA score (inverted)", "4.5 → 2.0"),
    )
    for axis, (y, metric, scale) in zip(AXES, rows):
        ax.text(0.01, y, axis.short_label, ha="left", **text_style)
        ax.text(0.24, y, metric, ha="left", **text_style)
        ax.text(0.99, y, scale, ha="right", **text_style)
    ax.hlines((0.89, 0.18), 0.01, 0.99, colors=palette["BORDER"], lw=0.55)
    ax.hlines(0.79, 0.01, 0.99, colors=palette["GRID"], lw=0.45)

    handles = [Patch(facecolor=to_rgba(palette[role], opacity), edgecolor=palette[role],
                     lw=0.85, label=label)
               for label, role, opacity in (("Pyxis", "HERO", 0.22),
                                            ("Conservative", "PRIMARY", 0.24),
                                            ("SA collapse", "WARN", 0.24),
                                            ("Template", "SLATE", 0.24))]
    handles.insert(1, Line2D([], [], color=palette["HERO"], label="Pyxis ref.", **REFERENCE_STYLE))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(0.01, 0.06), ncol=5,
              fontsize=5.3, labelcolor=palette["TEXT_SUB"], handlelength=1.7,
              handletextpad=0.5, columnspacing=1.2, borderpad=0, borderaxespad=0)


def draw_overview(fig, models, radii, palette):
    ax = fig.add_axes([0.04, 0.715, 0.40, 0.230], projection="polar", label=PYXIS)
    draw_web(ax, palette, rmax=1.34, label_radius=1.06, label_size=5.5,
             label_color=palette["TEXT_SUB"], full_labels=True)
    draw_profile(ax, radii[PYXIS], palette["HERO"], lw=1.7, fill_alpha=0.22, ms=3.2)
    fig.text(0.24, 0.692, caption(PYXIS, models[PYXIS]), ha="center", va="center",
             fontsize=5.3, color=palette["MUTED"])
    draw_scale_legend(fig, palette)


def draw_baselines(fig, models, radii, palette):
    grid = GridSpec(3, 4, figure=fig, left=0.035, right=0.965, top=0.625, bottom=0.028,
                    wspace=0.26, hspace=0.48)
    label_radius = 1.18
    for i, (arm, name, role) in enumerate(BASELINES):
        # Reserve a band at the top of every cell for the two title lines.
        slot = grid[i].subgridspec(2, 1, height_ratios=(0.20, 0.80), hspace=0)
        ax = fig.add_subplot(slot[1], projection="polar", label=arm)
        draw_web(ax, palette, rmax=1.12, label_radius=label_radius,
                 label_size=4.9, label_color=palette["MUTED"])
        draw_profile(ax, radii[PYXIS], palette["HERO"], zorder=1.5, **REFERENCE_STYLE)
        draw_profile(ax, radii[arm], palette[role], lw=1.35, fill_alpha=0.24, ms=2.0)
        # Offset in printed points from the bottom of the twelve-o'clock Strict label.
        title_style = dict(xy=(0, label_radius), textcoords="offset points", annotation_clip=False,
                           ha="center", va="bottom")
        ax.annotate(name, xytext=(0, 15.0), fontsize=6.5, fontweight="bold",
                    color=palette["INK"], **title_style)
        ax.annotate(caption(arm, models[arm]), xytext=(0, 7.8), fontsize=5.0,
                    color=palette["MUTED"], **title_style)


def build_figure(models, palette):
    fig = plt.figure(figsize=np.asarray(FIGURE_MM) / 25.4, dpi=DPI)
    radii = {arm: normalized_radii(means) for arm, means in models.items()}
    draw_overview(fig, models, radii, palette)
    draw_baselines(fig, models, radii, palette)
    for x, y, heading in (
        (0.025, 0.970, "A  Pyxis multi-objective profile"),
        (0.025, 0.652, "B  Twelve Plan A baselines (ranked by strict hit ratio)"),
    ):
        fig.text(x, y, heading, ha="left", va="center", fontsize=8.0,
                 fontweight="bold", color=palette["INK"])
    return fig


def render(global_csv, out_dir, palette=DEFAULT_PALETTE):
    models = load_models(global_csv)
    with mpl.rc_context(STYLE):
        for weight in ("normal", "bold"):
            font_manager.findfont(font_manager.FontProperties(family="Arial", weight=weight),
                                  fallback_to_default=False)
        fig = build_figure(models, get_palette(palette))
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".table2-", dir=out_dir) as staging:
                pdf = Path(staging) / f"{OUTPUT_STEM}.pdf"
                png = pdf.with_suffix(".png")
                fig.savefig(pdf, dpi=DPI)
                # Keep the PDF MediaBox in millimetres and give Agg an integer-pixel canvas.
                pixels = np.rint(fig.get_size_inches() * DPI).astype(int)
                fig.set_size_inches(pixels / DPI, forward=False)
                fig.savefig(png, dpi=DPI)
                for path in (pdf, png):
                    path.replace(out_dir / path.name)
        finally:
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-csv", type=Path, required=True,
                        help="Path to benchmark5_3seed_global_mean_sd.csv")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for the PDF and PNG")
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    render(**vars(parser.parse_args()))
    print("TABLE2_RADAR_OK")


if __name__ == "__main__":
    main()
