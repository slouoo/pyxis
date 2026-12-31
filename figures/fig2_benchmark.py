"""Pyxis v2.4 airy Figure 2 — Multi-objective performance and chemical-space exploration."""

import argparse
import os
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox

if __package__:
    from figures._helpers import fig2_base as fig2
    from figures._helpers import table2_radar as radar
else:
    from _helpers import fig2_base as fig2
    from _helpers import table2_radar as radar
if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette

ROOT = Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
DEFAULT_PALETTE = "S1_B1_coral_cobalt"
OUTPUT_STEM = "Fig2_pyxis_v2_airy_benchmark_diversity"
FIGURE_MM = (180.0, 228.0)
DPI = 600
PYXIS = "part1_v23_feasible_gated"
BASELINES = {
    "saturn": "Saturn",
    "genmol": "GenMol",
    "graph_ga": "Graph GA",
    "genetic_gfn": "Genetic GFN",
    "geam": "GEAM",
    "augmented_memory": "Aug. Mem.",
    "rationalerl": "RationaleRL",
    "reinvent": "REINVENT4",
    "graph_grpo": "Graph-GRPO",
    "freed": "FREED",
    "mood": "MOOD",
    "rxnflow": "RxnFlow",
}
NAMES = {PYXIS: "Pyxis", **BASELINES}
CURVES = {
    # Role, line width, line style, z-order, marker, size, edge width (0 for solid).
    PYXIS: ("HERO", 1.35, "-", 5, "o", 3.4, 0),
    "saturn": ("SLATE", 1.15, "--", 4, "p", 3.6, 0.85),
    "genmol": ("PRIMARY", 1.15, "-", 3, "s", 3.0, 0),
    "graph_ga": ("TEAL", 1.15, "-.", 3, "^", 3.6, 0.85),
    "geam": ("WARN", 1.15, ":", 3, "D", 3.1, 0.80),
}
TARGETS = ["parp1", "fa7", "5ht1b", "braf", "jak2"]
SERIES = "top100_butina_T040_mean"
STRICT = "strict_hit_ratio_pct_mean"
DEPTH = "ds_top5pct_strict_qual_mean"
RADAR_AXES = ("Strict", "Series", "IntDiv", "Top-5 −DS", "SA↓", "−DS")
TITLES = (
    "Docking score vs. structural clusters",
    "All-strict chemical series",
    "Scaffolds vs. clusters (BM → Butina)",
    "Series growth across Top-K hits",
    "Pairwise Tanimoto crowding",
    "Per-target strict series coverage",
    "Medicinal-chemistry structural quality",
)


def load_data(global_csv, audit_dir):
    def read(name):
        return pd.read_csv(audit_dir / f"fig2_v2_{name}.csv")

    models = pd.read_csv(global_csv, index_col="arm").loc[list(NAMES)]
    audit = read("global_mean_sd").set_index("arm")
    models = models.join(
        audit[
            [
                SERIES,
                "all_strict_butina_T040_mean",
                "all_strict_butina_T040_sd",
                "all_strict_bm_scaffolds_mean",
                "top100_bm_scaffolds_mean",
                "top100_frac_pairs_ge05_mean",
            ]
        ],
        validate="one_to_one",
    )
    pools = read("per_pool_diversity")
    pools = pools[pools.arm.isin(NAMES)]
    values = pools.top100_intdiv1.where(pools.top100_n >= 2, 0).fillna(0)
    index = pd.MultiIndex.from_product(
        [list(NAMES), pools.seed.unique(), TARGETS], names=["arm", "seed", "target"]
    )
    if pools.seed.nunique() != 3:
        raise ValueError("Expected three seeds")
    filled = values.set_axis(pools.set_index(["arm", "seed", "target"]).index).reindex(
        index, fill_value=0
    )
    models["intdiv"] = filled.groupby(level=["arm", "seed"]).mean().groupby(level="arm").mean()
    if (
        not np.isfinite(models[[STRICT, DEPTH, SERIES, "ds_mean_mean", "sa_mean_mean", "intdiv"]])
        .all()
        .all()
    ):
        raise ValueError("Incomplete radar inputs")
    return (
        models,
        read("per_target_mean_sd"),
        read("topk_curves"),
        read("pairwise_tanimoto_hist"),
        read("top100_structural_validity_3seed").set_index("arm"),
    )


def normalized_radii(row):
    return np.clip(
        [
            np.sqrt(max(0, row[STRICT]) / 40),
            row[SERIES] / 50,
            (row.intdiv - 0.55) / 0.31,
            (row[DEPTH] + 7.5) / -3.8,
            (row.sa_mean_mean - 4.5) / -2.5,
            (row.ds_mean_mean + 7) / -3,
        ],
        0,
        1,
    )


def draw_radar_panel(fig, models, palette):
    ref_style = dict(color=palette["HERO"], lw=0.95, ls="--", alpha=0.75)
    reference = normalized_radii(models.loc[PYXIS])
    baseline = palette["PRIMARY"]
    handles = [
        Line2D([], [], label="Pyxis ref.", **ref_style),
        Patch(facecolor=to_rgba(baseline, 0.25), edgecolor=baseline, lw=1.2, label="Baseline"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.976),
        ncol=2,
        fontsize=5.3,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0,
    )
    grid = GridSpec(
        2, 6, figure=fig, left=0.022, right=0.985, top=0.948, bottom=0.732, wspace=0.17, hspace=0.16
    )
    label_radius = 1.13
    for i, (arm, name) in enumerate(BASELINES.items()):
        slot = grid[i].subgridspec(2, 1, height_ratios=(0.10, 0.90), hspace=0)
        ax = fig.add_subplot(slot[1], projection="polar", label=arm)
        radar.draw_web(
            ax,
            palette,
            rmax=1.34,
            label_radius=label_radius,
            label_size=4.8,
            label_color=palette["MUTED"],
        )
        # The shared web creates one text artist per spoke in clockwise order.
        for text, label in zip(ax.texts, RADAR_AXES):
            text.set_text(label)
        radar.draw_profile(ax, reference, zorder=1.5, **ref_style)
        radar.draw_profile(
            ax,
            normalized_radii(models.loc[arm]),
            baseline,
            lw=1.20,
            fill_alpha=0.25,
            ms=1.6,
            zorder=3,
        )
        ax.annotate(
            name,
            xy=(0, label_radius),
            xytext=(0, 7.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            annotation_clip=False,
            fontsize=6.0,
            fontweight="normal",
            color=palette["INK"],
        )


OFFSETS_PT = {
    PYXIS: (26, 0),
    "saturn": (-2, -18),
    "graph_ga": (22, 12),
    "genmol": (20, -14),
    "geam": (22, -2),
    "genetic_gfn": (-16, 14),
    "augmented_memory": (-24, 2),
    "reinvent": (-24, -4),
    "rationalerl": (-34, 0),
    "graph_grpo": (-34, 0),
    "freed": (0, 14),
    "mood": (0, 14),
    "rxnflow": (4, 16),
}


def label_frontier(ax, palette, points, sizes, key_circles):
    """Place labels and their straight leaders using the measured size of the printed panel."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    px = renderer.points_to_pixels(1)
    x_cut = ax.transData.transform((-10.0, 60.0))[0]
    used = [text.get_window_extent(renderer).padded(px) for text in ax.texts]
    for x, y, size in key_circles:
        center = ax.transData.transform((x, y))
        radius = (np.sqrt(size) / 2 + 0.45 + 2) * px
        used.append(Bbox([center - radius, center + radius]))
    clearance = np.sqrt(sizes) / 2 + 2.2
    marks = {}
    leaders = []
    notes = {}
    for arm, (x, y) in points.items():
        center = ax.transData.transform((x, y))
        radius = clearance[arm] * px
        half_size = np.array([radius, radius])
        marks[arm] = Bbox([center - half_size, center + half_size])
    step = 2  # points between alternative label positions
    radius = int(np.ceil(max(ax.bbox.width, ax.bbox.height) / (step * px))) + 2
    shifts = sorted(
        product(range(-radius, radius + 1), repeat=2), key=lambda p: p[0] ** 2 + p[1] ** 2
    )
    for arm, (ox, oy) in OFFSETS_PT.items():
        hero = arm == PYXIS
        name = NAMES[arm]
        color = palette["HERO"] if hero else palette["TEXT_SUB"]
        note = ax.annotate(
            name,
            points[arm],
            xytext=(0, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            multialignment="left",
            color=color,
            fontweight="bold" if hero else "normal",
            fontsize=5.3,
            zorder=7,
            arrowprops=dict(
                arrowstyle="-",
                color=color if hero else palette["SLATE"],
                lw=0.45,
                shrinkA=2,
                shrinkB=clearance[arm],
            ),
        )
        note.update_positions(renderer)
        # Allow for small font-metric differences between renderers.
        bounds = Text.get_window_extent(note, renderer).padded((2.5 if hero else 0.7) * px)
        center = ax.transData.transform(points[arm])
        other_marks = [box for key, box in marks.items() if key != arm]
        # Allow for Matplotlib's 2 pt text padding, shrinkA and a visible segment.
        own_mark = marks[arm].padded(6 * px)
        for i, j in shifts:
            offset = np.array((ox + step * i, oy + step * j))
            shift = offset * px
            box = bounds.translated(*shift)
            if points[arm][0] <= -10.0 and box.x0 < x_cut + 2 * px:
                continue
            if points[arm][0] > -10.0 and box.x1 > x_cut - 2 * px:
                continue
            if not all(ax.bbox.fully_contains(*p) for p in box.get_points()):
                continue
            if box.overlaps(own_mark) or any(box.overlaps(b) for b in other_marks):
                continue
            leader = MplPath([center, center + shift])
            if any(box.overlaps(b) or leader.intersects_bbox(b, filled=False) for b in used):
                continue
            if any(leader.intersects_bbox(b, filled=False) for b in other_marks):
                continue
            if any(line.intersects_bbox(box, filled=False) or line.intersects_path(leader, filled=False)
                   for line in leaders):
                continue
            note.set_position(offset)
            notes[arm] = note
            used.append(box)
            leaders.append(leader)
            break
        else:
            raise ValueError(f"No collision-free position for the {name!r} label")

    # Check the actual clipped paths after Matplotlib has applied both shrink distances.
    ax.figure.canvas.draw()
    for arm, note in notes.items():
        arrow = note.arrow_patch
        start, end = arrow.get_transform().transform(arrow.get_path().vertices[[0, -1]])
        center = ax.transData.transform(points[arm])
        outer_radius = (np.sqrt(sizes[arm]) / 2 + 0.5) * px
        if np.linalg.norm(end - center) <= outer_radius or np.linalg.norm(start - end) < px:
            raise ValueError(f"Insufficient leader clearance for {NAMES[arm]}")


SIZE_KEY = ((3.52, -7.20, 50), (3.24, -7.20, 100))


def bubble_size(series):
    return 12 + 1.05 * series


def frontier(ax, m, p):
    ax.set(
        xlim=(-7.35, -11.45), ylim=(-8, 134),
        xticks=[-8.0, -9.0, -10.0, -11.0], yticks=[0, 30, 60, 90, 120],
        xlabel="Top-5% strict DS (kcal/mol)", ylabel="All-strict Butina series (T = 0.40)",
    )
    ax.axvspan(-10.0, -11.45, facecolor=p["POSITIVE_BG"], alpha=0.72, lw=0, zorder=0)
    ax.axvline(-10.0, color=p["POSITIVE"], ls="--", lw=0.85, zorder=1)
    ax.text(-10.08, -4.0, "Top-5% DS ≤ −10.0", ha="left", va="bottom",
            fontsize=5.0, style="italic", color=p["POSITIVE_DARK"])
    key_style = dict(fontsize=4.9, color=p["MUTED"], ha="center", va="center")
    ax.text(-8.10, 126, "Strict hit (%)", **key_style)
    key_circles = []
    for x, v, label_y in ((-7.78, 10, 97), (-8.42, 30, 94)):
        size = 16.0 + 4.8 * v
        key_circles.append((x, 111, size))
        ax.scatter(x, 111, marker="o", s=size, facecolor=to_rgba(p["PRIMARY_MIST"], 0.36),
                   edgecolor="#5E8CB5", lw=0.9)
        ax.text(x, label_y, str(v), **key_style)
    points = {}
    sizes = 16.0 + 4.8 * m[STRICT]
    sizes.at[PYXIS] = 200.0
    for arm, r in m.iterrows():
        x, y = points[arm] = (r[DEPTH], r["all_strict_butina_T040_mean"])
        if arm == PYXIS:
            ax.scatter(x, y, marker="*", s=sizes[arm], facecolor=p["HERO"],
                       edgecolor="white", lw=0.85, zorder=6)
            continue
        role = "PRIMARY" if x <= -10.0 else "PRIMARY_MIST"
        ax.scatter(
            x, y, marker="o", s=sizes[arm], facecolor=to_rgba(p[role], 0.36),
            edgecolor=p["PRIMARY"] if x <= -10.0 else "#5E8CB5", lw=1.0, zorder=4,
        )
    label_frontier(ax, p, points, sizes, key_circles)


def model_rows(ax, order, p, tick_role="TEXT_SUB"):
    ax.set_yticks(range(len(order)), [NAMES[a] for a in order])
    ax.tick_params(axis="y", length=0, pad=2, labelsize=5.6)
    for i, (arm, tick) in enumerate(zip(order, ax.get_yticklabels())):
        highlight = arm == PYXIS
        color = p["HERO"] if highlight else p["TEXT_SUB"]
        tick.set(color=color if highlight else p[tick_role], weight="bold" if highlight else "normal")
        yield i, arm, dict(color=color, weight="bold" if highlight else "normal")


def strict_series(ax, m, p):
    order = m.sort_values("all_strict_butina_T040_mean", ascending=False).index
    ax.set(xlim=(0, 176), xticks=[0, 50, 100, 150], ylim=(len(order) - 0.5, -0.5),
           xlabel="Strict-hit Butina series (T = 0.40)")
    for i, arm, style in model_rows(ax, order, p):
        mean = m.at[arm, "all_strict_butina_T040_mean"]
        sd = m.at[arm, "all_strict_butina_T040_sd"]
        role = "HERO" if arm == PYXIS else ("PRIMARY" if arm in CURVES else "PRIMARY_MIST")
        ax.barh(
            i, mean, height=0.66, color=p[role], xerr=sd,
            error_kw=dict(ecolor=p["INK"], elinewidth=0.55, capsize=1.2, capthick=0.55),
        )
        label = f"{mean:.1f}"
        if mean >= 10:
            label += f" ± {sd:.1f}"
        ax.annotate(label, (mean + sd, i), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=5.6, **style)
    ax.legend(handles=[Patch(facecolor=p["PRIMARY"], label="Top-5% DS ≤ −10.0"),
                       Patch(facecolor=p["PRIMARY_MIST"], label="Other baselines")],
              loc="lower right", bbox_to_anchor=(0.99, 0.04), frameon=False,
              fontsize=5.2, handlelength=0.9, labelspacing=0.28)


def scaffolds(ax, m, p):
    order = m.loc[list(CURVES)].sort_values(SERIES, ascending=False).index
    ax.set(xlim=(-2, 130), xticks=[0, 25, 50, 75, 100], ylim=(5.25, -0.65),
           xlabel="Top-100 unique count")
    for i, arm, style in model_rows(ax, order, p):
        butina, bm = m.at[arm, SERIES], m.at[arm, "top100_bm_scaffolds_mean"]
        ax.hlines(i, butina, bm, color=p["HERO_MID" if arm == PYXIS else "BORDER"], lw=1.35)
        ax.scatter(bm, i, s=22, facecolor="white", edgecolor=p["SLATE"], lw=1.15, zorder=3)
        ax.scatter(butina, i, s=24, color=p[CURVES[arm][0]], lw=0, zorder=4)
        ax.annotate(f"{bm:.0f} → {butina:.1f}", (bm, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=5.8, **style)
    ax.legend(
        handles=[
            fig2.dot("BM scaffolds", "white", p["SLATE"]),
            fig2.dot("Butina T=0.40", p["PRIMARY"]),
        ],
        loc="lower center",
        ncol=2,
        columnspacing=0.8,
        handletextpad=0.4,
        fontsize=5.7,
        handlelength=1,
        labelspacing=0.2,
    )


def coverage(ax, data, p):
    x = np.arange(len(TARGETS))
    width = 0.132
    for t in (1, 3):
        ax.axvspan(t - 0.43, t + 0.43, facecolor="#F6F8FA", lw=0, zorder=0)
    for i, arm in enumerate(CURVES):
        rows = data[data.arm == arm].set_index("target").loc[TARGETS]
        pos = x + (i - 2) * 0.155
        mean = rows.all_strict_butina_T040_mean
        sd = rows.all_strict_butina_T040_sd
        ax.bar(
            pos, mean, width=width, color=p[CURVES[arm][0]], alpha=0.90, edgecolor="none",
            label=NAMES[arm], yerr=sd,
            error_kw=dict(ecolor=p["INK"], elinewidth=0.60, capsize=1.35, capthick=0.58, zorder=5),
        )
    ax.set_xticks(x, [t.upper() for t in TARGETS], fontsize=5.8)
    ax.set(ylim=(0, 282), yticks=[0, 50, 100, 150, 200, 250],
           xlabel="Target", ylabel="Strict-hit Butina series", xlim=(-0.52, 4.52))
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 1.01),
        ncol=3,
        fontsize=5.2,
        borderpad=0,
        borderaxespad=0.35,
        columnspacing=0.6,
        handlelength=0.9,
        labelspacing=0.22,
        handletextpad=0.4,
    )


def curves(ax, data, p, models, kind):
    if kind == "growth":
        key, metric = "K", "butina_T040"
        grid = [10, 25, 50, 100, 150, 200, 300]
        ax.set(
            xlabel="Top-K strict hits (per target)",
            ylabel="Butina clusters (T = 0.40)",
            xlim=(0, 312),
            ylim=(0, 74),
            yticks=[0, 20, 40, 60],
            xticks=[10, 100, 200, 300],
        )
    else:
        from scipy.interpolate import PchipInterpolator

        key = "bin_center"
        ax.set(
            xlabel="Pairwise ECFP4 Tanimoto",
            ylabel="Pair fraction",
            xlim=(0, 0.95),
            ylim=(0.0, 0.34),
            yticks=[0.0, 0.1, 0.2, 0.3],
            xticks=[0, 0.2, 0.4, 0.6, 0.8],
        )
        ax.axvline(0.5, color=p["SLATE"], ls="--", lw=0.8, zorder=2)
    hist = kind == "pairs"
    for arm, (role, lw, ls, z, marker, ms, mew) in CURVES.items():
        rows = data[data.arm == arm].set_index(key).sort_index()
        color = p[role]
        label = NAMES[arm]
        if hist:
            # Interpolate through the bin centers without overshooting the observed peaks.
            centers = rows.index.to_numpy()
            x = np.linspace(centers[0], centers[-1], 16 * (len(centers) - 1) + 1)
            y = PchipInterpolator(centers, rows.fraction.to_numpy())(x)
            label += f" ({models.at[arm, 'top100_frac_pairs_ge05_mean']:.1%})"
            if arm == PYXIS:
                ax.fill_between(x, 0, y, color=color, alpha=0.11, lw=0)
        else:
            x = np.asarray(grid)
            y, sd = rows.loc[grid, [metric + "_mean", metric + "_sd"]].to_numpy().T
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.11, lw=0)
        ax.plot(
            x,
            y,
            color=color,
            lw=lw,
            ls=ls,
            zorder=z,
            label=label,
            marker="None" if hist else marker,
            ms=ms,
            mfc=color if mew == 0 else "white",
            mec=color,
            mew=mew,
        )
    legend = ax.legend(
        loc="upper right" if hist else "upper left",
        fontsize=5.5 if hist else 5.6,
        handlelength=1.5 if hist else 1.4,
        labelspacing=0.20 if hist else 0.18,
        handletextpad=0.45,
        **(dict(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", borderpad=0.2) if hist else {}),
    )
    if hist:
        legend.set_title("T ≥0.50", prop={"size": 5.5})
        legend.set_zorder(6)


def structural_validity(ax_h1, ax_h2, data, p):
    rows = data.sort_values("defect_free_pct_mean", ascending=False)
    ax_h1.set(xlim=(0, 144), xticks=[0, 25, 50, 75, 100], ylim=(9.5, -0.5),
              xlabel="Defect-free (%)")
    ax_h1.spines[["top", "right"]].set_visible(False)
    ax_h1.set_axisbelow(True)
    for i, arm, style in model_rows(ax_h1, rows.index, p, tick_role="INK"):
        role = "HERO" if arm == PYXIS else ("PRIMARY" if arm in CURVES else "PRIMARY_MIST")
        mean = rows.at[arm, "defect_free_pct_mean"]
        sd = rows.at[arm, "defect_free_pct_sd"]
        c = p[role]
        ax_h1.barh(
            i, mean, height=0.66, color=c, xerr=sd,
            error_kw=dict(ecolor=p["INK"], elinewidth=0.55, capsize=1.3, capthick=0.55),
        )
        ax_h1.annotate(f"{mean:.1f} ± {sd:.1f}", (mean + sd, i), xytext=(3, 0),
                       textcoords="offset points", va="center", fontsize=4.9, **style)
    ax_h1.tick_params(axis="y", labelsize=5.3, pad=2.5, labelrotation=0)

    defects = rows[["unprec_ring_pct_mean", "macro_ge8_pct_mean", "alert_pct_mean"]].to_numpy()
    cmap = LinearSegmentedColormap.from_list(
        "pyxis_defect", ["#F7F8FA", "#F4D5D3", "#E28382", "#B53848"]
    )
    ax_h2.grid(False)
    ax_h2.imshow(defects, cmap=cmap, vmin=0, vmax=35, aspect="auto", origin="upper",
                  interpolation="nearest")
    ax_h2.set(ylim=(9.5, -0.5), yticks=[])
    ax_h2.spines[:].set_visible(False)
    ax_h2.vlines([0.5, 1.5], -0.5, 9.5, color="white", lw=1.1)
    ax_h2.hlines(np.arange(9) + 0.5, -0.5, 2.5, color="white", lw=1.1)
    for (i, j), val in np.ndenumerate(defects):
        color = "white" if val >= 20 else p["INK"] if val > 0 else p["MUTED"]
        ax_h2.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color,
                   fontsize=4.85, weight="bold" if val >= 20 else "normal")
    ax_h2.set_xticks([0, 1, 2], ["Absent\nrings", "≥8-ring", "PAINS /\nBrenk"], fontsize=5.1)
    ax_h2.set_xlabel("Structural defects (%)", fontsize=6.3, labelpad=2)
    ax_h2.tick_params(length=0, pad=2)


def add_panel_titles(fig, axes, palette):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    left = [ax.yaxis.get_tightbbox(renderer).transformed(to_figure).x0 for ax in axes]
    style = dict(ha="left", va="bottom", fontfamily="Arial", fontsize=7.8,
                 fontweight="bold", color=palette["INK"])
    fig.text(min(left[0], left[2], left[5]), 0.969,
             "a  Six-metric benchmark profiles (baselines vs. Pyxis)", **style)
    for letter, title, ax, x in zip("bcdefgh", TITLES, axes, left):
        fig.text(x, ax.get_position().y1 + 0.009, f"{letter}  {title}", **style)


def render(global_csv, audit_dir, out_dir, palette=DEFAULT_PALETTE):
    models, targets, growth, pairs, validity = load_data(global_csv, audit_dir)
    fig2.apply_palette(palette)
    colors = get_palette(palette)
    fig = plt.figure(figsize=np.asarray(FIGURE_MM) / 25.4, dpi=150)
    try:
        draw_radar_panel(fig, models, colors)
        row2 = GridSpec(1, 2, figure=fig, left=0.072, right=0.982, top=0.688, bottom=0.514,
                        width_ratios=[1.00, 1.00], wspace=0.32)
        row3 = GridSpec(1, 3, figure=fig, left=0.072, right=0.982, top=0.446, bottom=0.292,
                        width_ratios=[1.00, 1.00, 1.00], wspace=0.32)
        row4 = GridSpec(1, 2, figure=fig, left=0.072, right=0.982, top=0.224, bottom=0.048,
                        width_ratios=[0.96, 1.24], wspace=0.28)
        sub = row4[1].subgridspec(1, 2, width_ratios=[1.12, 1.00], wspace=0.03)
        ax_b, ax_c = (fig.add_subplot(row2[i]) for i in range(2))
        ax_d, ax_e, ax_f = (fig.add_subplot(row3[i]) for i in range(3))
        ax_g = fig.add_subplot(row4[0])
        ax_h1, ax_h2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        axes = [ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h1]
        for ax in axes:
            ax.grid(False)
            ax.tick_params(length=2, width=0.55, pad=2)
        frontier(ax_b, models, colors)
        strict_series(ax_c, models, colors)
        scaffolds(ax_d, models, colors)
        curves(ax_e, growth, colors, models, "growth")
        curves(ax_f, pairs, colors, models, "pairs")
        coverage(ax_g, targets, colors)
        structural_validity(ax_h1, ax_h2, validity, colors)
        ax_g.xaxis.labelpad = ax_h1.xaxis.labelpad = 8.5
        add_panel_titles(fig, axes, colors)
        out_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".fig2-radar-", dir=out_dir) as staging:
            pdf = Path(staging) / f"{OUTPUT_STEM}.pdf"
            png = pdf.with_suffix(".png")
            fig.savefig(pdf, dpi=DPI)
            # Agg truncates fractional pixels. Round the raster canvas after saving the metric PDF.
            pixels = np.rint(fig.get_size_inches() * DPI)
            fig.set_size_inches(np.nextafter(pixels / DPI, np.inf), forward=False)
            fig.savefig(png, dpi=DPI)
            pdf.replace(out_dir / pdf.name)
            png.replace(out_dir / png.name)
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--global-csv",
        type=Path,
        default=ROOT / "evaluation_summary_3seed" / "benchmark5_3seed_global_mean_sd.csv",
    )
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "v2_phase1_audit_20261222")
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures")))
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    render(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
