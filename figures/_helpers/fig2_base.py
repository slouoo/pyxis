#!/usr/bin/env python3
"""Render the six-panel Pyxis Plan A benchmark from its summary JSON."""
import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox

if __package__ == "_helpers":
    from palettes import PALETTE_NAMES, get_palette
else:
    from figures.palettes import PALETTE_NAMES, get_palette

DEFAULT_PALETTE = "S2_rose_steel"

mpl.rcParams.update({
    "font.family": "Arial", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.55, "axes.axisbelow": True, "grid.linewidth": 0.45,
    "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "axes.labelsize": 7.5, "axes.labelweight": "bold",
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False, "figure.autolayout": False,
    "figure.constrained_layout.use": False, "savefig.bbox": None,
})

PYXIS = "part1_v23_feasible_gated"
STRICT, STANDARD = "strict_hit_ratio_pct_mean", "standard_hit_ratio_pct_mean"
DELTA_DS = "ΔDS = DS − active median\n(kcal/mol)"
# Preferred label centres relative to their markers, in printed points.
OFFSETS_PT = {PYXIS: (-24, 2), "genmol": (-4, 17), "graph_ga": (-36, 16),
              "hiervae": (-32, 4), "genetic_gfn": (18, -13), "geam": (3, 16),
              "graph_grpo": (28, -2), "reinvent": (-26, 9), "rxnflow": (10, 17),
              "mood": (14, 7), "freed": (18, 1)}


def apply_palette(name):
    global INK, TEXT_SUB, MUTED, BORDER, GRID
    global ROSE, ROSE_LIGHT, ROSE_BG, BLUE, BLUE_MID, BLUE_MIST
    global SAGE, SAGE_BG, TEAL, OCHRE, OCHRE_DARK, OCHRE_BG, SLATE, SLATE_LIGHT
    global BOX, TARGETS, CURVES, SA_CMAP

    p = get_palette(name)
    INK, TEXT_SUB, MUTED = p["INK"], p["TEXT_SUB"], p["MUTED"]
    BORDER, GRID = p["BORDER"], p["GRID"]
    ROSE, ROSE_LIGHT, ROSE_BG = p["HERO"], p["HERO_LIGHT"], p["HERO_BG"]
    BLUE, BLUE_MID, BLUE_MIST = p["PRIMARY"], p["PRIMARY_MID"], p["PRIMARY_MIST"]
    SAGE, SAGE_BG, TEAL = p["POSITIVE"], p["POSITIVE_BG"], p["TEAL"]
    OCHRE, OCHRE_DARK, OCHRE_BG = p["WARN"], p["WARN_DARK"], p["WARN_BG"]
    SLATE, SLATE_LIGHT = p["SLATE"], p["SLATE_LIGHT"]

    BOX = dict(boxstyle="round,pad=0.22", facecolor=ROSE_BG, edgecolor=ROSE_LIGHT, linewidth=0.5)
    TARGETS = {"parp1": BLUE, "fa7": TEAL, "5ht1b": ROSE_LIGHT, "braf": OCHRE, "jak2": SAGE}
    CURVES = {PYXIS: (ROSE, 1.6, "-"), "genmol": (BLUE, 1.0, "-"), "graph_ga": (TEAL, 1.0, "--"),
              "hiervae": (SAGE, 1.0, "-"), "genetic_gfn": (BLUE_MID, 1.0, "-."), "geam": (OCHRE, 1.0, "--"),
              "graph_grpo": (SLATE_LIGHT, 1.0, ":")}
    SA_CMAP = LinearSegmentedColormap.from_list("pyxis_sa", list(p["SA_CMAP"]))
    mpl.rcParams.update({
        "axes.edgecolor": BORDER, "grid.color": GRID, "axes.titlecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": TEXT_SUB, "ytick.color": TEXT_SUB,
    })


apply_palette(DEFAULT_PALETTE)


def short_label(data, arm):
    name = PYXIS if arm == PYXIS else data["global"][arm]["model_label"]
    return {PYXIS: "Pyxis", "Augmented Memory": "Aug. Mem."}.get(name, name)


def set_rows(ax, data, arms, bottom, top=0.7):
    ax.set_yticks(range(len(arms)), [short_label(data, arm) for arm in arms])
    ax.set_ylim(len(arms) - 1 + bottom, -top)
    ax.tick_params(axis="y", length=0, pad=4)
    for tick in ax.get_yticklabels():
        if tick.get_text() == "Pyxis":
            tick.set_color(ROSE)
            tick.set_fontweight("bold")


def dot(label, color, edge=None):
    return Line2D([], [], label=label, ls="none", marker="o", ms=3.5,
                  mfc=color, mec=edge or color, mew=1.1)


def label_frontier(ax, data, points, colorbar_ax):
    """Place labels and their straight leaders using the measured size of the printed panel."""
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    px = renderer.points_to_pixels(1)
    used = [colorbar_ax.get_tightbbox(renderer).padded(2 * px)]
    marks = {}
    leaders = []
    for arm, (x, y) in points.items():
        center = ax.transData.transform((x, y))
        radius = (5.5 if arm == PYXIS else 2.5) * px
        half_size = np.array([radius, radius])
        marks[arm] = Bbox([center - half_size, center + half_size])
    step = 3  # points between alternative label positions
    radius = int(np.ceil(max(ax.bbox.width, ax.bbox.height) / (step * px))) + 2
    shifts = sorted(product(range(-radius, radius + 1), repeat=2), key=lambda p: p[0]**2 + p[1]**2)
    for arm, (ox, oy) in OFFSETS_PT.items():
        hero = arm == PYXIS
        name = short_label(data, arm)
        if hero:
            name += f"\n{points[arm][1]:.1f} ± {data['global'][arm]['strict_hit_ratio_pct_sd']:.1f}%"
        note = ax.annotate(name, points[arm], xytext=(0, 0), textcoords="offset points",
                           ha="center", va="center", multialignment="left",
                           color=ROSE if hero else TEXT_SUB, fontweight="bold" if hero else "normal",
                           bbox=BOX if hero else None, zorder=7,
                           arrowprops=dict(arrowstyle="-", color=ROSE if hero else SLATE, lw=0.45,
                                           shrinkA=2, shrinkB=5.5 if hero else 2.5))
        note.update_positions(renderer)
        # Allow for the callout box and small font-metric differences between renderers.
        bounds = Text.get_window_extent(note, renderer).padded((2.5 if hero else 1.1) * px)
        center = ax.transData.transform(points[arm])
        other_marks = [box for key, box in marks.items() if key != arm]
        best = None
        fewest_crossings = np.inf
        for i, j in shifts:
            offset = np.array((ox + step * i, oy + step * j))
            shift = offset * px
            box = bounds.translated(*shift)
            if not all(ax.bbox.fully_contains(*p) for p in box.get_points()):
                continue
            if any(box.overlaps(b) for b in marks.values()):
                continue
            leader = MplPath([center, center + shift])
            if any(box.overlaps(b) or leader.intersects_bbox(b, filled=False) for b in used):
                continue
            if any(line.intersects_bbox(box, filled=False) for line in leaders):
                continue
            # Coincident data can force a leader to cross another mark at its origin.
            crossings = sum(leader.intersects_bbox(b, filled=False) for b in other_marks)
            crossings += sum(leader.intersects_path(line, filled=False) for line in leaders)
            if crossings < fewest_crossings:
                best = offset, box, leader
                fewest_crossings = crossings
                if crossings == 0:
                    break
        if best is None:
            raise ValueError(f"No collision-free position for the {name!r} label")
        offset, box, leader = best
        note.set_position(offset)
        used.append(box)
        leaders.append(leader)


def frontier(ax, data):
    ax.set(xlim=(-7.35, -10.95), ylim=(-1.2, 22.5))
    sa = mpl.cm.ScalarMappable(norm=Normalize(vmin=2.0, vmax=4.3), cmap=SA_CMAP)
    points = {}
    for arm, row in data["global"].items():
        hero = arm == PYXIS
        xy = points[arm] = (row["ds_top5pct_strict_qual_mean"], row[STRICT])
        color = ROSE if hero else sa.to_rgba(row["sa_mean_mean"])
        ax.scatter(*xy, s=95 if hero else 16, marker="*" if hero else "o", facecolor=color,
                   edgecolor="white", lw=1.0 if hero else 0.65, zorder=6 if hero else 3)
    bar = ax.figure.colorbar(sa, cax=ax.inset_axes([0.06, 0.855, 0.38, 0.046]),
                             orientation="horizontal", ticks=[2.2, 3.0, 4.0], format="%.1f")
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.set_label("Mean SA", fontsize=6.5, fontweight="normal", color=TEXT_SUB, labelpad=2)
    bar.ax.xaxis.set_label_position("top")
    bar.ax.tick_params(length=2, pad=1, labelsize=6.5)
    label_frontier(ax, data, points, bar.ax)


def collapse(ax, data):
    stats = data["global"]
    arms = sorted(stats, key=lambda arm: stats[arm][STANDARD], reverse=True)
    set_rows(ax, data, arms, bottom=0.70, top=0.65)
    ax.set_xlim(0, 62)
    for i, arm in enumerate(arms):
        std, strict = stats[arm][STANDARD], stats[arm][STRICT]
        retained = strict / max(std, 1e-9)
        color = ROSE if arm == PYXIS else (OCHRE if retained < 0.20 else BLUE)
        ax.hlines(i, strict, std, color=BORDER, lw=1.1)
        ax.scatter(std, i, s=15, facecolor="white", edgecolor=SLATE, lw=1.1, zorder=3)
        ax.scatter(strict, i, s=13, color=color, lw=0, zorder=4)
        if arm == PYXIS or arm in {"graph_grpo", "geam", "mood", "freed"}:
            text = f"→ {strict:.1f}%" if arm == PYXIS else f"{retained - 1:.0%}"
            ax.annotate(text, (std, i), xytext=(5, 0), textcoords="offset points", va="center",
                        color=ROSE if arm == PYXIS else OCHRE_DARK, weight="bold" if arm == PYXIS else "normal")
    ax.legend(handles=[dot("Std hit", "white", SLATE), dot("Strict hit", BLUE)], loc="lower right",
              ncol=2, handlelength=1, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.3)


def paired(ax, data):
    deltas_map = data["paired_top5_ds_deltas"]
    quartiles = {
        arm: np.percentile([p["delta"] for p in pools], [25, 50, 75])
        for arm, pools in deltas_map.items() if arm != PYXIS
    }
    arms = sorted(quartiles, key=lambda arm: quartiles[arm][1])
    set_rows(ax, data, arms, bottom=0.65, top=0.65)
    ax.set_xlim(-0.75, 4.55)
    ax.axvline(0, color=SLATE, ls="--", lw=0.9)
    ax.axvspan(0, ax.get_xlim()[1], facecolor=SAGE_BG, alpha=0.35, lw=0, zorder=0)
    for i, arm in enumerate(arms):
        pools = deltas_map[arm]
        deltas = [p["delta"] for p in pools]
        q1, median, q3 = quartiles[arm]
        ax.hlines(i, q1, q3, color=INK, lw=1.35, zorder=2)
        ax.scatter(deltas, [i + (p["seed"] - 43) * 0.12 for p in pools], s=9,
                   c=[TARGETS[p["target"].lower()] for p in pools], edgecolor="white", lw=0.3, zorder=3)
        ax.plot(median, i, marker="|", ms=6, mew=1.6, color=INK, zorder=4)
        ax.text(4.48, i, f"{median:+.2f}", ha="right", va="center", fontsize=6.5)
    p_value = ax.text(0.744, 0.956, r"11/12: $p \leq 1.2\times 10$", transform=ax.transAxes,
                      ha="right", va="top", color=MUTED, fontsize=6.2)
    # Raise the exponent while retaining the same 6.2-pt Arial as the p-value.
    ax.annotate("−4", (1, 1), xycoords=p_value, xytext=(0.1, 2.6), textcoords="offset points",
                va="top", color=MUTED, fontsize=6.2)
    ax.legend(handles=[dot(t.upper(), c) for t, c in TARGETS.items()], loc="upper right",
              bbox_to_anchor=(0.81, 0.87), ncol=1, fontsize=6.2, handletextpad=0.25, handlelength=1.0,
              labelspacing=0.18, frameon=True, facecolor="white", framealpha=0.88, edgecolor=BORDER, borderpad=0.25)


def landscape(ax, data):
    ax.set(xlim=(1.3, 4.8), ylim=(-3.4, 4.8))
    ax.add_patch(Rectangle((1.0, -3.8), 2.0, 3.8, facecolor=SAGE_BG, edgecolor="none", alpha=0.85, zorder=0))
    # End the threshold above the contours, below the legend handles.
    ax.axvline(3, ymax=0.74, color=SAGE, ls="--", lw=0.9)
    ax.axhline(0, color=SAGE, ls="--", lw=0.9)
    for arm, color, ls in ((PYXIS, ROSE, "-"), ("genmol", BLUE, "-"), ("geam", OCHRE, "--"), ("graph_grpo", TEAL, "-.")):
        d = data["density"][arm]
        sa, dds = np.asarray(d["sa_edges"]), np.asarray(d["dds_edges"])
        x, y = 0.5 * (sa[:-1] + sa[1:]), 0.5 * (dds[:-1] + dds[1:])
        z = np.asarray(d["grid"], dtype=float).T
        if arm == PYXIS:
            ax.contourf(x, y, z, levels=[0.35, 1.05], colors=[color], alpha=0.18, zorder=1)
        ax.contour(x, y, z, levels=[0.35, 0.70], colors=[color], linestyles=ls, linewidths=0.95, zorder=3)
        ax.plot(d["median_sa"], d["median_dds"], marker="o", ms=4.2, mec="white", mew=1, ls=ls, lw=0.95,
                color=color, zorder=4, label=f"{short_label(data, arm)} ({d['quadrant_pct']:.0f}%)")
    ax.text(1.38, -3.25, "Strict SA &\nactive-beating\nzone", ha="left", va="bottom",
            fontsize=6.2, fontstyle="italic", color=SAGE)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.014), frameon=False,
              borderaxespad=0, fontsize=6.2, borderpad=0.25, handlelength=1.4, handletextpad=0.35, labelspacing=0.18)


def depth(ax, data):
    ax.set(xlim=(0, 505), ylim=(-3.0, 1.25))
    ax.xaxis.label.set(fontsize=7.5, fontweight="bold", color=INK)
    ax.axhspan(-3.0, 0, facecolor=SAGE_BG, alpha=0.55, lw=0, zorder=0)
    ranks = np.asarray(data["ranks"])
    for arm, (color, width, linestyle) in CURVES.items():
        curve = data["rank_curves"][arm]
        mean, sd = np.asarray(curve["mean"], dtype=float), np.asarray(curve["sd"], dtype=float)
        valid = np.isfinite(mean)
        if arm == "graph_grpo":
            valid &= ranks <= max(curve["min_feasible_count"], 220)
        x, mean, sd = ranks[valid], mean[valid], sd[valid]
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.13, lw=0, clip_on=True, zorder=1)
        ax.plot(x, mean, color=color, lw=width, ls=linestyle, label=short_label(data, arm),
                zorder=4 if arm == PYXIS else 3)
    ax.axhline(0, color=SAGE, ls="--", lw=0.9, label="Active median")
    legend = ax.legend(loc="lower right", frameon=False, fontsize=6.2, labelspacing=0.15, handlelength=1.2,
                       borderpad=0.2, borderaxespad=0.3)
    legend.get_texts()[-1].set(color=SAGE, fontstyle="italic")


def diversity(ax, data):
    scaffolds = data["strict_hit_scaffolds"]
    arms = sorted(scaffolds, key=lambda arm: scaffolds[arm]["mean"], reverse=True)
    ax.set_xlim(0, 545)
    set_rows(ax, data, arms, bottom=0.65, top=0.65)
    for i, arm in enumerate(arms):
        mean, sd = scaffolds[arm]["mean"], scaffolds[arm]["sd"]
        color = BLUE if mean >= 150 else (BLUE_MIST if mean >= 50 else SLATE_LIGHT)
        ax.barh(i, mean, height=0.64, color=ROSE if arm == PYXIS else color, xerr=sd,
                error_kw=dict(ecolor=INK, capsize=1.4, elinewidth=0.55, capthick=0.55))
        text = f"{mean:.1f}" if mean < 10 else f"{mean:.0f} ± {sd:.0f}"
        ax.annotate(text, (mean + sd, i), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=6.5, color=ROSE if arm == PYXIS else TEXT_SUB)

    def ratio(arm):
        numerator, denominator = scaffolds[PYXIS]["mean"], scaffolds[arm]["mean"]
        if denominator == 0:
            return "∞×" if numerator else "n/a"
        return f"{numerator / denominator:.2f}×"

    second = next(arm for arm in arms if arm != PYXIS)
    ax.text(0.97, 0.04, f"Pyxis: {ratio(second)}–{ratio('graph_grpo')}\nvs. top baselines",
            transform=ax.transAxes, ha="right", va="bottom", multialignment="left", fontsize=6.2,
            color=ROSE, weight="bold", bbox=BOX)


PANELS = (
    (frontier, "a  Joint Pareto frontier", "Top-5% strict DS (kcal/mol)", "5-target strict hit (%)"),
    (collapse, "b  Strict-hit collapse (Std → Strict)", "Hit ratio (%)", ""),
    (paired, "c  Top-5% strict DS gain (n = 15)", "Baseline − Pyxis DS (kcal/mol)", ""),
    (landscape, "d  2D feasibility–affinity landscape", "Synthetic accessibility (SA)", DELTA_DS),
    (depth, "e  Strict-feasible binding depth", "Strict-feasible rank (per target)", DELTA_DS),
    (diversity, "f  Strict-hit scaffold diversity", "Strict-hit scaffolds (per target)", ""),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    args = parser.parse_args()
    apply_palette(args.palette)
    data = json.loads(args.data_json.read_text(encoding="utf-8-sig"))
    fig = plt.figure(figsize=(180 / 25.4, 118 / 25.4), dpi=150)
    gs = GridSpec(2, 3, figure=fig, left=0.102, right=0.980, top=0.935, bottom=0.100, hspace=0.46, wspace=0.46)
    for i, (draw, title, xlabel, ylabel) in enumerate(PANELS):
        ax = fig.add_subplot(gs[i])
        ax.set_title(title, loc="left", pad=5)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="both" if ylabel else "x")
        draw(ax, data)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "Fig2_pyxis_planA_1v12_benchmark"
    fig.savefig(output.with_suffix(".pdf"), dpi=600)
    # Agg truncates fractional pixels. Round only the raster page to the nearest pixel.
    raster_px = np.rint(fig.get_size_inches() * 600)
    fig.set_size_inches(np.nextafter(raster_px / 600, np.inf))
    fig.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
