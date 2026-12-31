"""Plot the seven-panel Pyxis ablation study from the five-target metrics JSON."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Bbox

if __package__ == "_helpers":
    from palettes import PALETTE_NAMES, get_palette
else:
    from figures.palettes import PALETTE_NAMES, get_palette

DEFAULT_PALETTE = "S1_B1_coral_cobalt"
FIGURE_MM = (180.0, 162.0)
DPI = 600
FULL, BASE, COUPLED = "part1_v23_feasible_gated", "part1_v21_compact_mw", "part1_v22_pareto_compact_div"
REFRESH, PARETO, V1 = "ablation_static_prefix", "ablation_no_pareto", "baseline_v1"
CLEAN_NAMES = {
    FULL: "Pyxis", BASE: "w/o Gate", "ablation_no_epsilon": "w/o ε-Explore",
    COUPLED: "Coupled Penalty", "part1_delayed_surrogate": "w/o Compact-MW",
    PARETO: "w/o Pareto", REFRESH: "w/o Refresh",
    "ablation_no_lora": "w/o Target LoRA", V1: "Vanilla MCTS",
    "ablation_v23_no_lora": "w/o Target LoRA",
}
NAMES = CLEAN_NAMES
OVERVIEW_TITLE = "a  Ablation overview: strict hit, binding depth & scaffolds"
PANEL_TITLES = {
    "A": OVERVIEW_TITLE,
    "B": "b  Decoupled gate vs. coupled penalty",
    "C": "c  Affinity vs. feasibility decoupling",
    "D": "d  Leaf-gate completion sweep",
    "E": "e  Leaf-gate trap interception",
    "F": "f  Cumulative strict hits & efficiency",
    "G": "g  Chunk-wise hit rate & MW stability",
}
OUTPUT_STEMS = {"bars": "Fig3_pyxis_ablation_study", "pareto": "Fig3_pyxis_ablation_v2_pareto"}


def apply_palette(name):
    global INK, TEXT_SUB, MUTED, BORDER, GRID
    global ROSE, ROSE_LIGHT, ROSE_BG, BLUE, BLUE_MID, BLUE_MIST
    global SAGE, SAGE_BG, SAGE_DARK, TEAL, OCHRE, OCHRE_DARK, OCHRE_BG
    global SLATE, SLATE_LIGHT, SLATE_BG, ACCENTS, LINE_STYLES, ROSE_CMAP

    p = get_palette(name)
    INK, TEXT_SUB, MUTED = p["INK"], p["TEXT_SUB"], p["MUTED"]
    BORDER, GRID = p["BORDER"], p["GRID"]
    ROSE, ROSE_LIGHT, ROSE_BG = p["HERO"], p["HERO_LIGHT"], p["HERO_BG"]
    BLUE, BLUE_MID, BLUE_MIST = p["PRIMARY"], p["PRIMARY_MID"], p["PRIMARY_MIST"]
    SAGE, SAGE_BG, TEAL = p["POSITIVE"], p["POSITIVE_BG"], p["TEAL"]
    SAGE_DARK = p["POSITIVE_DARK"]
    OCHRE, OCHRE_DARK, OCHRE_BG = p["WARN"], p["WARN_DARK"], p["WARN_BG"]
    SLATE, SLATE_LIGHT = p["SLATE"], p["SLATE_LIGHT"]
    SLATE_BG = p["SLATE_BG"]

    ACCENTS = {FULL: ROSE, BASE: BLUE, COUPLED: OCHRE}
    LINE_STYLES = (
        (FULL, ROSE, 1.6, "-"), (BASE, BLUE, 1.05, "-"), (COUPLED, OCHRE, 1.05, "--"),
        (V1, SLATE_LIGHT, 1.05, "--"), (REFRESH, TEAL, 1.05, "-."), (PARETO, SAGE, 1.05, ":"),
    )
    ROSE_CMAP = LinearSegmentedColormap.from_list("pyxis_rose", list(p["HEATMAP_STOPS"]))


apply_palette(DEFAULT_PALETTE)


def set_style():
    mpl.rcParams.update({
        "font.family": "Arial", "text.usetex": False, "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "font.size": 6.5, "font.weight": "normal", "text.color": TEXT_SUB,
        "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False, "savefig.bbox": None,
        "axes.titlelocation": "left", "axes.titlesize": 8.0, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlepad": 5, "axes.labelsize": 7.5, "axes.labelweight": "bold",
        "axes.labelcolor": INK, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": BORDER, "axes.linewidth": 0.55,
        "grid.color": GRID, "grid.linewidth": 0.45, "xtick.color": TEXT_SUB, "ytick.color": TEXT_SUB,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.frameon": False,
    })


def bar_style(arm):
    color = {BASE: BLUE, COUPLED: SLATE_LIGHT, FULL: ROSE}.get(arm, SLATE_LIGHT)
    return dict(color=color, edgecolor="none")


def highlight_pyxis(labels):
    for label in labels:
        if label.get_text() == NAMES[FULL]:
            label.set(color=ROSE, weight="bold")


def positive_sd(value):
    try:
        sd = float(value)
    except (TypeError, ValueError):
        return 0.0
    return sd if np.isfinite(sd) and sd > 0 else 0.0


def scatter_errorbars(ax, points, sds, x_metric, y_metric):
    for arm, xy in points.items():
        row = sds.get(arm) or {}
        xerr = positive_sd(row.get(x_metric))
        yerr = positive_sd(row.get(y_metric))
        if xerr or yerr:
            ax.errorbar(*xy, xerr=xerr or None, yerr=yerr or None, fmt="none",
                        ecolor=ACCENTS.get(arm, SLATE), elinewidth=0.8, capsize=2, zorder=2)


def signed(value, digits):
    return f"{value:+.{digits}f}".replace("-", "−")


def bubble_area(scaffolds):
    return 30 + 0.85 * scaffolds


def overview_bars(fig, cell, arms, hits, depth, scaffolds, gain, *, data=None):
    sub = cell.subgridspec(1, 3, width_ratios=[1.18, 1.06, 0.96], wspace=0.22)
    data = data or {}
    five_sds = data.get("five_target_sds") or {}
    columns = (
        (hits, "strict_hit_ratio_pct", (0, 27.5), "Strict hit (%)", "{:.1f}%"),
        (depth, "ds_top5pct_strict_qual", (-9.50, -10.98), "Top-5% strict DS (kcal/mol)", "{:.2f}"),
        (scaffolds, "strict_hit_scaffolds_sd", (0, 540), "Strict scaffolds", "{:.0f}"),
    )
    hit_ax = fig.add_subplot(sub[0])
    ds_ax = fig.add_subplot(sub[1], sharey=hit_ax)
    scaffold_ax = fig.add_subplot(sub[2], sharey=hit_ax)
    axes = [hit_ax, ds_ax, scaffold_ax]
    renderer = fig.canvas.get_renderer()
    for ax, (values, key, (left, right), xlabel, fmt) in zip(axes, columns):
        by_metric = five_sds.get(key) or {}
        if key == "strict_hit_scaffolds_sd":
            by_metric = data.get(key) or by_metric
        direction = 1 if right > left else -1
        near = direction * left
        label_tips = []
        for y, arm in enumerate(arms):
            value = values[arm]
            if value is None:
                ax.text(left, y, "n/a", va="center", fontsize=6.5)
                continue
            sd = positive_sd((five_sds.get(arm) or {}).get(key, by_metric.get(arm)))
            error = {}
            if sd:
                error = dict(xerr=sd, error_kw=dict(ecolor=INK, elinewidth=0.7, capthick=0.7, capsize=1.8))
            if arm == FULL:
                color = ROSE
            elif hits[arm] >= 10.0:
                color = BLUE
            elif hits[arm] >= 7.0:
                color = BLUE_MIST
            else:
                color = SLATE_LIGHT
            ax.barh(y, value - left, left=left, height=0.66, color=color, edgecolor="none", **error)
            tip = value + direction * sd
            label = ax.annotate(fmt.format(value), (tip, y), xytext=(3, 0), textcoords="offset points",
                                va="center", fontsize=6.5, color=ROSE if arm == FULL else TEXT_SUB,
                                weight="bold" if arm == FULL else "normal")
            width, _, _ = renderer.get_text_width_height_descent(label.get_text(), label.get_fontproperties(), False)
            # Leave room for the printed label, its 3 pt offset, and a small margin.
            label_tips.append((direction * tip, (width + 4.5 * fig.dpi / 72) / ax.bbox.width))
            near = min(near, direction * value - sd)
        far = max([direction * right] + [near + (tip - near) / (1 - fraction) for tip, fraction in label_tips])
        ax.set(xlim=(direction * near, direction * far), xlabel=xlabel)
        ax.tick_params(axis="y", length=0, labelleft=ax is hit_ax)
        ax.grid(axis="x")
    hit_ax.set_ylim(len(arms) - 0.35, -0.60)
    hit_ax.set_yticks(range(len(arms)), [CLEAN_NAMES[arm] for arm in arms])
    highlight_pyxis(hit_ax.get_yticklabels())
    ds_ax.set_xticks([-9.6, -10.2, -10.8])
    ds_ax.xaxis.label.set_x(0.45)
    return axes


def place_scatter_label(ax, xy, text, color, occupied, lines, *, radius=None, zone=None, offset=(0, 0), **style):
    """Choose the nearest clear label rectangle in physical units at the export aspect ratio."""
    label = ax.annotate(text, xy, xytext=(0, 0), textcoords="offset points", ha="center",
                        va="center", color=color, zorder=6, annotation_clip=False, **style)
    unit = ax.figure.dpi / 72
    renderer = ax.figure.canvas.get_renderer()
    bounds = ax.bbox if zone is None else zone
    if zone is not None and label.get_window_extent(renderer).width + 4 * unit > zone.width:
        label.set_text(text.replace(" ", "\n", 1))
    half = label.get_window_extent(renderer).size / 2 + 1.1 * unit
    anchor = ax.transData.transform(xy)
    preferred = anchor + np.asarray(offset) * unit
    low, high = bounds.get_points()
    low, high = low + half, high - half
    ticks = [np.unique(np.r_[np.arange(lo, hi, 2 * unit), np.clip(a, lo, hi), hi])
             for lo, hi, a in zip(low, high, preferred)]
    xs, ys = np.meshgrid(*ticks)
    free = np.ones(xs.shape, dtype=bool)
    for box in occupied:
        free &= ((xs + half[0] <= box.x0) | (xs - half[0] >= box.x1) |
                 (ys + half[1] <= box.y0) | (ys - half[1] >= box.y1))
    centers = np.column_stack((xs[free], ys[free]))
    offsets = centers - preferred
    gaps = np.maximum(np.abs(offsets) - half, 0)
    cost = np.sum(gaps**2 + 0.08 * offsets**2, axis=1)
    nearest = None
    for center in centers[np.argsort(cost, kind="stable")]:
        box = Bbox([center - half, center + half])
        if any(line.intersects_bbox(box, filled=False) for line in lines):
            continue
        if nearest is None:
            nearest = center, box
        edge = np.clip(anchor, *box.get_points())
        if radius is None or np.linalg.norm(edge - anchor) <= (radius + 1.5) * unit:
            break
        leader = PlotPath([anchor, edge])
        if any(leader.intersects_bbox(obstacle) for obstacle in occupied if not obstacle.contains(*anchor)):
            continue
        end = ax.transData.inverted().transform(edge)
        ax.plot([xy[0], end[0]], [xy[1], end[1]], lw=0.55, color=color, alpha=0.8, zorder=2)
        lines.append(leader)
        break
    else:
        if nearest is None:
            raise ValueError(f"No clear position for {text!r} in {ax.get_title(loc='left')!r}")
        center, box = nearest
    label.set_position((center - anchor) / unit)
    occupied.append(box)


def draw_comparison_marks(ax, points, areas, names):
    unit = ax.figure.dpi / 72
    radii = {}
    points, names = points.copy(), names.copy()
    low, high = ax.bbox.get_points()
    for arm, xy in points.items():
        size = areas[arm]
        radius = np.sqrt(size) / 2 + (3 if arm == FULL else 0)
        radii[arm] = radius + 0.5
        extent = radii[arm] * unit
        center = ax.transData.transform(xy)
        marker = "o"
        if not ax.bbox.contains(*center):
            # An edge triangle and its measured coordinates keep an off-scale arm visible.
            overflow = center - np.clip(center, low, high)
            dim = np.argmax(np.abs(overflow))
            marker = (("<", ">"), ("v", "^"))[dim][int(overflow[dim] > 0)]
            names[arm] += f"\noff-scale ({xy[0]:.2f}, {xy[1]:.1f})"
            center = np.clip(center, low + extent, high - extent)
            xy = points[arm] = ax.transData.inverted().transform(center)
        if arm == FULL:
            ax.scatter(*xy, s=(2 * radius)**2, marker=marker, color=ROSE_BG, edgecolors="none", zorder=3)
        ax.scatter(*xy, s=size, marker=marker, facecolor=ACCENTS.get(arm, SLATE_LIGHT),
                   edgecolor=OCHRE_DARK if arm == COUPLED else "white", linewidth=0.8,
                   zorder=5 if arm in ACCENTS else 4)

    start = points[BASE]
    for arm, width, style in ((FULL, 1.15, "-"), (COUPLED, 0.90, "--")):
        end = points[arm]
        ax.annotate("", end, xytext=start, zorder=2.5,
                    arrowprops=dict(arrowstyle="-|>", lw=width, linestyle=style, mutation_scale=7.5,
                                    color=ACCENTS[arm], shrinkA=radii[BASE] + 1, shrinkB=radii[arm] + 1))
    return points, names, radii


def comparison_scatter(ax, points, areas, names, deltas, *, legend=None, regimes=(),
                       label_offsets=None, delta_offsets=None, arm_fontsize=6.5, delta_fontsize=6.5,
                       connect_deltas=True):
    points, names, radii = draw_comparison_marks(ax, points, areas, names)
    start = points[BASE]
    lines = [PlotPath(ax.transData.transform([start, points[arm]])) for arm in (FULL, COUPLED)]
    occupied = [] if legend is None else [legend.get_window_extent(ax.figure.canvas.get_renderer())]
    for arm, xy in points.items():
        center = ax.transData.transform(xy)
        extent = radii[arm] * ax.figure.dpi / 72
        occupied.append(Bbox([center - extent, center + extent]))
    label_offsets, delta_offsets = label_offsets or {}, delta_offsets or {}

    for x0, x1, y0, y1, face, caption, color, top in regimes:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=face, edgecolor="none", zorder=0))
        zone = ax.transData.transform_bbox(Bbox.from_extents(x0, y0, x1, y1))
        xy = ((x0 + x1) / 2, y1 - 1 if top else y0 + 1)
        place_scatter_label(ax, xy, caption, color, occupied, lines, zone=zone, fontsize=6.0,
                            style="italic")

    for arm, caption in deltas.items():
        midpoint = np.mean([start, points[arm]], axis=0)
        color = ROSE if arm == FULL else OCHRE_DARK
        place_scatter_label(ax, midpoint, caption, color, occupied, lines, radius=0 if connect_deltas else None,
                            offset=delta_offsets.get(arm, (0, 0)), weight="bold",
                            fontsize=delta_fontsize)
    for arm in sorted(points, key=lambda a: (a not in ACCENTS, -len(names[a]))):
        color = OCHRE_DARK if arm == COUPLED else ACCENTS.get(arm, TEXT_SUB)
        place_scatter_label(ax, points[arm], names[arm], color, occupied, lines, radius=radii[arm],
                            offset=label_offsets.get(arm, (0, 0)), fontsize=arm_fontsize,
                            weight="bold" if arm == FULL else "normal")
    ax.grid()


def _overview_metrics(data):
    arms = data["arm_order"]
    means, scaffolds = data["five_target_means"], data["strict_hit_scaffolds"]
    hits = {arm: means[arm]["strict_hit_ratio_pct"] for arm in arms}
    depth = {arm: means[arm]["ds_top5pct_strict_qual"] for arm in arms}
    gain = f"{signed(100 * (scaffolds[FULL] / scaffolds[BASE] - 1), 0)}%" if scaffolds[BASE] else "n/a"
    return arms, hits, depth, scaffolds, gain


def panel_a_bars(fig, cell, data):
    return ablation_overview(fig, cell, data, "bars")


def ablation_overview(fig, cell, data, mode):
    metrics = _overview_metrics(data)
    if mode == "bars":
        axes = overview_bars(fig, cell, *metrics, data=data)
    else:
        axes = overview_pareto(fig, cell, *metrics, sds=data.get("five_target_sds"))
    for ax in axes:
        ax.tick_params(axis="x", pad=1)
        ax.xaxis.labelpad = 1.25
    return axes


def overview_pareto(fig, cell, arms, hits, depth, scaffolds, gain, sds=None):
    ax = fig.add_subplot(cell)
    ax.set(xlabel="Top-5% strict DS (kcal/mol)", ylabel="Five-target strict hit ratio (%)",
           xlim=(-9.75, -10.74), ylim=(4.2, 23.0))
    sizes = (150, 280, 429)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=np.sqrt(bubble_area(n)),
                      markerfacecolor=SLATE_LIGHT, markeredgecolor="white") for n in sizes]
    legend = ax.legend(handles, [str(n) for n in sizes], title="Scaffolds", title_fontsize=6.5, ncol=3,
                       loc="upper left", borderpad=0.85, labelspacing=1.05, handlelength=2.4,
                       handletextpad=0.4, columnspacing=1.0)
    points = {arm: (depth[arm], hits[arm]) for arm in arms}
    areas = {arm: bubble_area(scaffolds[arm]) for arm in arms}
    names = {arm: CLEAN_NAMES[arm] + (f" ({scaffolds[arm]:.0f})" if arm in ACCENTS else "") for arm in arms}
    deltas = {arm: f"{signed(hits[arm] - hits[BASE], 1)} pp | {signed(depth[arm] - depth[BASE], 2)} DS"
              for arm in (FULL, COUPLED)}
    deltas[FULL] += f" | {gain} scaf"
    scatter_errorbars(ax, points, sds or {}, "ds_top5pct_strict_qual", "strict_hit_ratio_pct")
    comparison_scatter(ax, points, areas, names, deltas, legend=legend)
    return [ax]


def panel_c_decoupling(ax, data):
    rows = data["affinity_feasibility_decomp"]
    points = {arm: (rows[arm]["feas_pct"], rows[arm]["aff_pct"]) for arm in data["arm_order"]}
    areas = {arm: 1.8 * rows[arm]["strict_pct"] for arm in points}
    ax.set(xlabel="Strict feasibility rate (%)", ylabel="Affinity hit rate (%)", xlim=(14, 65), ylim=(21, 68))
    ax.tick_params(axis="x", pad=1)
    ax.xaxis.labelpad = 1.25
    points, names, radii = draw_comparison_marks(ax, points, areas, CLEAN_NAMES)
    # Wrap the lower-left label so its first line clears the Refresh bubble.
    epsilon = "ablation_no_epsilon"
    names[epsilon] = names[epsilon].replace(" ", "\n", 1)
    names[REFRESH] = names[REFRESH].replace(" ", "\n", 1)
    label_offsets = {
        REFRESH: ((-7, -1), "right", "top"),
        epsilon: ((2, -14), "center", "top"),
        COUPLED: ((10, -10), "left", "top"),
        FULL: ((12, 0), "left", "center"),
        BASE: ((2, 8), "left", "bottom"),
        # Fan the three upper-left labels out from their nearly coincident bubbles.
        PARETO: ((10, 1), "left", "center"),
        "part1_delayed_surrogate": ((9, 6), "left", "bottom"),
        V1: ((2, -8), "left", "top"),
        "ablation_no_lora": ((-5, 0), "right", "center"),
        "ablation_v23_no_lora": ((-5, 0), "right", "center"),
    }
    for arm, xy in points.items():
        offset, ha, va = label_offsets[arm]
        leader = None
        if arm in (epsilon, PARETO, "part1_delayed_surrogate", V1):
            leader = dict(arrowstyle="-", color=SLATE, lw=0.55, shrinkA=0, shrinkB=radii[arm])
        ax.annotate(names[arm], xy, xytext=offset, textcoords="offset points", ha=ha, va=va,
                    fontsize=6.0, weight="bold" if arm == FULL else "normal", zorder=6,
                    color=OCHRE_DARK if arm == COUPLED else ACCENTS.get(arm, TEXT_SUB), arrowprops=leader)
    ax.grid()


def panel_d(ax, data):
    targets, arms = ("parp1", "fa7", "5ht1b", "braf", "jak2"), (BASE, COUPLED, FULL)
    ratios = data["per_target_strict_hit_ratio_pct"]
    sds_map = data.get("per_target_strict_hit_ratio_pct_sd") or {}
    lowest_tip = highest_tip = 0
    labels = []
    for offset, arm in zip((-0.27, 0, 0.27), arms):
        centers = np.arange(len(targets)) + offset
        values = [ratios[arm][t] for t in targets]
        arm_sds = sds_map.get(arm) or {}
        sds = np.array([positive_sd(arm_sds.get(t)) for t in targets])
        error = {}
        if np.any(sds > 0):
            # Missing entries in a partially populated arm must have neither a stem nor caps.
            error = dict(yerr=np.where(sds > 0, sds, np.nan),
                         error_kw=dict(ecolor=INK, elinewidth=0.65, capthick=0.65, capsize=1.6))
        ax.bar(centers, values, width=0.255, label=NAMES[arm], **error, **bar_style(arm))
        for x, value, sd in zip(centers, values, sds):
            tip = value + sd
            labels.append(ax.annotate(f"{value:.1f}", (x, tip), xytext=(0, 2), textcoords="offset points",
                                      rotation=90, rotation_mode="anchor", ha="left", va="center", fontsize=6.0, color=INK))
            lowest_tip = min(lowest_tip, value - sd)
            highest_tip = max(highest_tip, tip)
    renderer = ax.figure.canvas.get_renderer()
    # A rotated number takes up its unrotated text width above the error cap.
    number_height = max(renderer.get_text_width_height_descent(t.get_text(), t.get_fontproperties(), False)[0]
                        for t in labels)
    headroom = (number_height + 6.5 * ax.figure.dpi / 72) / ax.bbox.height
    bottom = lowest_tip - 0.01 * (highest_tip - lowest_tip) if lowest_tip < 0 else 0
    top = bottom + (max(1, highest_tip) - bottom) / (0.80 - headroom)
    ax.set(xlim=(-0.5, 4.5), ylim=(bottom, top), ylabel="Strict hit ratio (%)")
    ax.set_xlabel("Target", fontsize=7.5, weight="bold", color=INK)
    ax.set_xticks(range(len(targets)), [t.upper() for t in targets])
    ax.grid(axis="y")
    legend = ax.legend(loc="upper left", ncol=3, handlelength=0.8, handletextpad=0.35,
                       columnspacing=0.55, fontsize=6.2, borderaxespad=0.25)
    highlight_pyxis(legend.get_texts())


def panel_g(ax, data):
    ks = (1, 2, 4, 6, 8, 10, 12)
    sweep = [data["k_sweep"][str(k)] for k in ks]
    capture = [r["tier1_capture_pct"] for r in sweep]
    qeds = [r["mean_qed"] for r in sweep]
    twin = ax.twinx()
    ax.axvline(12, ls="--", color=ROSE_LIGHT, lw=1)
    ax.plot(ks, capture, color=ROSE, marker="o", lw=1.4, ms=3.0)
    twin.plot(ks, qeds, color=SAGE, ls="--", marker="s", lw=1.15, ms=2.8)
    ax.set(xticks=ks, xlim=(0.5, 12.6), ylim=(34, 61),
           xlabel="Free completions per leaf (K)")
    twin.set_ylim(0.605, 0.678)
    for axis, key, values, color in ((ax, "tier1_capture_pct", capture, ROSE), (twin, "mean_qed", qeds, SAGE)):
        if any(row.get(key + "_sd") is not None for row in sweep):
            mean = np.asarray(values, dtype=float)
            sd = np.array([positive_sd(row.get(key + "_sd")) for row in sweep])
            axis.fill_between(ks, mean - sd, mean + sd, color=color, alpha=0.14, linewidth=0)
            lo, hi = axis.get_ylim()
            axis.set_ylim(min(lo, min(mean - sd)), max(hi, max(mean + sd)))
    ax.set_ylabel("Strict-feasible capture (%)", color=ROSE)
    twin.set_ylabel("Mean selected QED", color=SAGE, labelpad=1)
    ax.tick_params(axis="y", colors=ROSE)
    twin.tick_params(axis="y", colors=SAGE, length=2, pad=1.5)
    for side in ("left", "bottom", "top"):
        twin.spines[side].set_visible(False)
    twin.spines["right"].set(visible=True, edgecolor=BORDER)
    ax.grid(axis="y")
    return ax, twin


def paired_distribution(ax, pairs, threshold, limits, ylabel):
    if not pairs:
        ax.text(0.5, 0.5, "No pairs", ha="center", transform=ax.transAxes)
        ax.set(xticks=[], yticks=[], ylabel=ylabel)
        return
    trap, change = np.asarray(pairs, dtype=float)[:, :2].T
    values = (trap, trap + change)
    ax.axhline(threshold, color=SAGE, ls="--", lw=0.9, zorder=1)
    violins = ax.violinplot(values, positions=[0, 1], widths=0.40, showextrema=False)
    for body, color in zip(violins["bodies"], (OCHRE, ROSE)):
        body.set(facecolor=color, edgecolor=color, alpha=0.28)
    boxes = ax.boxplot(values, positions=[0, 1], widths=0.20, showfliers=False, patch_artist=True,
                       medianprops=dict(color="white", lw=1.6), whiskerprops=dict(color=INK, lw=0.9),
                       capprops=dict(color=INK, lw=0.9))
    for box, color in zip(boxes["boxes"], (OCHRE_DARK, ROSE)):
        box.set(facecolor=color, edgecolor=color)
    ax.set_xticks([0, 1], ["Trap", "Selected"], fontsize=6.0)
    ax.get_xticklabels()[0].set_ha("right")
    ax.set(xlim=(-0.60, 1.65), ylim=limits)
    ax.tick_params(axis="y", length=2, pad=1.5)
    ax.set_ylabel(ylabel, labelpad=1.5)
    ax.grid(axis="y")


def panel_h(fig, cell, data):
    sub = cell.subgridspec(1, 2, wspace=0.66)
    qed_ax, mw_ax = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    trap = data["trap_interception"]
    paired_distribution(qed_ax, trap["qed"]["pairs"], 0.70, (0.05, 1.04), "QED")
    paired_distribution(mw_ax, trap["mw"]["pairs"], 500, (160, 750), "MW (Da)")
    return qed_ax, mw_ax


def cumulative_hits(ax, data):
    series = data["cumulative_strict_hits"]
    calls, curves = series["calls"], series.get("curves", series)
    end = calls[-1]
    ax.set_xlim(0, 3440)
    ax.set_ylim(0, 720)
    ax.set_yticks([0, 200, 400, 600])
    ax.set(xticks=[0, 1000, 2000, 3000],
           xlabel="Docking calls", ylabel="Cumulative strict hits\n(per target)")
    handles = {}
    endpoints = []
    for arm, color, width, style in LINE_STYLES:
        values = curves[arm]
        handles[arm], = ax.plot(calls, values, color=color, lw=width, ls=style, label=NAMES[arm],
                                zorder=4 if arm == FULL else 2)
        sd = series.get("curves_sd", {}).get(arm)
        if sd is not None:
            mean = np.asarray(values)
            ax.fill_between(calls, mean - sd, mean + sd, color=color, alpha=0.13, linewidth=0)
            ax.set_ylim(0, max(ax.get_ylim()[1], 1.03 * max(mean + sd)))
        endpoints.append((values[-1], arm, color))

    floor, ceiling = ax.get_ylim()
    units_per_pt = (ceiling - floor) * ax.figure.dpi / (72 * ax.bbox.height)
    endpoints.sort()
    steps = np.arange(len(endpoints)) * max(22, 8 * units_per_pt)
    bases = np.array([value for value, _, _ in endpoints]) - steps
    # Separate crowded labels equally above and below their endpoints.
    bases = (np.maximum.accumulate(bases) + np.minimum.accumulate(bases[::-1])[::-1]) / 2
    bases = np.clip(bases, floor + 5 * units_per_pt, ceiling - steps[-1] - 5 * units_per_pt)
    for (value, arm, color), label_y in zip(endpoints, bases + steps):
        offset = (label_y - value) / units_per_pt
        leader = dict(arrowstyle="-", lw=0.5, color=color, shrinkA=0, shrinkB=0) if abs(offset) > 1 else None
        ax.annotate(f"{value:.0f}", (end, value), xytext=(4, offset), textcoords="offset points",
                    va="center", fontsize=6.2, color=color, weight="bold" if arm == FULL else "normal", arrowprops=leader)
    ax.grid(axis="y")
    legend_order = (FULL, BASE, V1, COUPLED, REFRESH, PARETO)
    legend = ax.legend(handles=[handles[arm] for arm in legend_order], loc="upper left", ncol=2,
                       columnspacing=0.55, handlelength=1.0, handletextpad=0.35, labelspacing=0.15,
                       fontsize=5.8, borderaxespad=0.1, borderpad=0)
    highlight_pyxis(legend.get_texts())


def panel_f_cumulative(ax, data):
    cumulative_hits(ax, data)
    ax.axhline(100, color=BORDER, lw=0.8, ls="--", zorder=1)
    ax.annotate("OB 100", (0.012, 100), xycoords=("axes fraction", "data"), xytext=(0, 2.5),
                textcoords="offset points", va="bottom", color=MUTED)


def chunk_heatmap(ax, data):
    arms = (FULL, BASE, COUPLED, REFRESH)
    hits = np.array([data["chunk_strict_pct"][arm] for arm in arms], dtype=float)
    mw = np.array([data["chunk_mw"][arm] for arm in arms], dtype=float)
    mesh = ax.pcolormesh(hits, cmap=ROSE_CMAP, vmin=0, vmax=28, shading="flat", edgecolors="white", linewidth=0.8)
    ax.set_ylim(len(arms), 0)
    ax.set_yticks(np.arange(len(arms)) + 0.5, [NAMES[arm] for arm in arms])
    highlight_pyxis(ax.get_yticklabels())
    chunks = hits.shape[1]
    ax.set_xticks(np.arange(chunks) + 0.5, range(1, chunks + 1))
    ax.tick_params(length=0)
    for (row, col), hit in np.ndenumerate(hits):
        color = "white" if hit >= 22 else INK
        ax.text(col + 0.5, row + 0.34, f"{hit:.1f}", fontsize=5.8, color=color, weight="bold", ha="center", va="center")
        ax.text(col + 0.5, row + 0.67, f"{mw[row, col]:.0f}", fontsize=5.8, color=color, ha="center", va="center")
    ax.set_xlabel("Chunk (300 molecules/chunk)", fontsize=7.5, weight="bold", color=INK, labelpad=2)
    cbar = ax.figure.colorbar(mesh, ax=ax, ticks=[0, 7, 14, 21, 28],
                              fraction=0.036, pad=0.025, shrink=0.84)
    cbar.solids.set_rasterized(False)
    cbar.set_label("Strict hit (%)", fontsize=6.5, labelpad=2)
    cbar.ax.tick_params(length=2)
    cbar.outline.set(edgecolor=BORDER, linewidth=0.55)
    return ax, cbar.ax


# Retain the descriptive names used by callers of the alternate overview.
affinity_feasibility = panel_c_decoupling
target_comparison = panel_d
completion_sweep = panel_g
trap_interception = panel_h


def _save_figure_pair(fig, out_dir, stem):
    with TemporaryDirectory(prefix=".fig3-", dir=out_dir) as staging:
        pdf = Path(staging) / f"{stem}.pdf"
        png = pdf.with_suffix(".png")
        fig.savefig(pdf, dpi=DPI)
        # Agg truncates fractional pixels, so round only the raster canvas.
        page_inches = fig.get_size_inches()
        pixels = np.rint(DPI * page_inches)
        try:
            fig.set_size_inches(np.nextafter(pixels / DPI, np.inf), forward=False)
            fig.savefig(png, dpi=DPI)
        finally:
            fig.set_size_inches(page_inches, forward=False)
        pdf.replace(out_dir / pdf.name)
        png.replace(out_dir / png.name)


def save_figures(data, out_dir, panel_a_mode="bars"):
    set_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=np.asarray(FIGURE_MM) / 25.4, dpi=150)
    outer = GridSpec(3, 1, figure=fig, height_ratios=[1.14, 1.00, 0.94],
                     hspace=0.45, top=0.952, bottom=0.075)

    def row_grid(index, left, width_ratios, wspace):
        band = outer[index].get_position(fig)
        return GridSpec(1, len(width_ratios), figure=fig, left=left, right=0.978,
                        top=band.y1, bottom=band.y0, width_ratios=width_ratios, wspace=wspace)

    row0 = row_grid(0, left=0.118, width_ratios=[1.52, 1.00], wspace=0.24)
    row1 = row_grid(1, left=0.066, width_ratios=[1.02, 1.08, 1.06], wspace=0.52)
    row2 = row_grid(2, left=0.092, width_ratios=[0.66, 1.38], wspace=0.36)
    try:
        ax_b = fig.add_subplot(row0[1])
        panel_d(ax_b, data)
        ax_c = fig.add_subplot(row1[0])
        panel_c_decoupling(ax_c, data)
        ax_d, ax_d_twin = panel_g(fig.add_subplot(row1[1]), data)
        axes_e = panel_h(fig, row1[2], data)
        ax_f = fig.add_subplot(row2[0])
        panel_f_cumulative(ax_f, data)
        # Reserve the colorbar's outer tick and axis labels inside the page margin.
        heatmap = row2[1].subgridspec(1, 2, width_ratios=[1, 0.07], wspace=0)
        ax_g, ax_g_colorbar = chunk_heatmap(fig.add_subplot(heatmap[0]), data)
        title_style = dict(ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=INK)
        modes = OUTPUT_STEMS if panel_a_mode == "both" else (panel_a_mode,)
        for mode in modes:
            overview_axes = ablation_overview(fig, row0[0], data, mode)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            groups = (overview_axes, (ax_b,), (ax_c,), (ax_d, ax_d_twin), axes_e, (ax_f,), (ax_g, ax_g_colorbar))
            bbox_a, bbox_b, bbox_c, bbox_d, bbox_e, bbox_f, bbox_g = (
                Bbox.union([ax.get_tightbbox(renderer) for ax in group]).transformed(fig.transFigure.inverted())
                for group in groups
            )
            x_left = max(0.015, min(bbox_a.x0, bbox_c.x0, bbox_f.x0))
            y0 = max(bbox_a.y1, bbox_b.y1) + 0.012
            y1 = max(bbox_c.y1, bbox_d.y1, bbox_e.y1) + 0.012
            y2 = max(bbox_f.y1, bbox_g.y1) + 0.012
            title_positions = (
                ("A", x_left, y0), ("B", bbox_b.x0, y0),
                ("C", x_left, y1), ("D", bbox_d.x0, y1), ("E", bbox_e.x0, y1),
                ("F", x_left, y2), ("G", bbox_g.x0, y2),
            )
            titles = [fig.text(x, y, PANEL_TITLES[panel], **title_style) for panel, x, y in title_positions]
            _save_figure_pair(fig, out_dir, OUTPUT_STEMS[mode])
            for title in titles:
                title.remove()
            for ax in overview_axes:
                ax.remove()
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--panel-a-mode", choices=("bars", "pareto", "both"), default="bars",
                        help="Panel A design to export (default: bars)")
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    args = parser.parse_args()
    apply_palette(args.palette)
    data = json.loads(args.metrics_json.read_text(encoding="utf-8-sig"))
    save_figures(data, args.out_dir, args.panel_a_mode)
    print("PYXIS_STYLE_FIG3_OK")


if __name__ == "__main__":
    main()
