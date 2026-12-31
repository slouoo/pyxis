"""Render the three-panel extended Figure S1 from the Pyxis summary JSON and threshold CSV."""

import argparse
import os
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette

DPI = 600
SIZE_MM = (180.0, 148.0)
STEM = "FigS1_pyxis_planA_extended"
PYXIS = "part1_v23_feasible_gated"
AUDIT = Path(os.environ.get("PYXIS_RESULTS_DIR", "./results")) / "v2_phase1_audit_20261222"
DEEP = {"saturn", "genmol", "graph_ga", "geam"}
THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)
TARGETS_ORDER = ("parp1", "fa7", "5ht1b", "braf", "jak2")
METRICS = (
    ("qed", "QED", (0.05, 1.00), [0.2, 0.5, 0.7, 1.0], 0.70),
    ("sa", "SA", (1.2, 5.6), [2, 3, 4, 5], 3.0),
    ("mw", "MW (Da)", (150, 560), [200, 350, 500], 370),
)
TITLES = (
    "a  Drug-likeness, synthesizability & size distributions",
    "b  Per-target Top-5% strict DS (kcal/mol)",
    "c  Clustering threshold sensitivity (Top-5% DS ≤ −10.0)",
)


def archetype(arm):
    if arm == PYXIS:
        return "HERO"
    return "PRIMARY" if arm in DEEP else "PRIMARY_MIST"


def distributions(fig, cell, data, p):
    arms = data["arms"]
    axes = cell.subgridspec(1, 3, wspace=0.14).subplots(sharey=True)
    for ax, (key, label, (lo, hi), ticks, ref) in zip(axes, METRICS):
        if key != "mw":
            band = (ref, hi) if key == "qed" else (lo, ref)
            ax.axvspan(*band, facecolor=p["POSITIVE_BG"], alpha=0.55, zorder=0)
        ax.axvline(ref, color=p["SLATE" if key == "mw" else "POSITIVE"], ls="--", lw=0.7)
        for row, arm in enumerate(arms):
            dist = data["distributions"][arm]
            samples = dist[f"{key}_quantiles"]
            q05 = np.clip(samples[4], lo, hi)
            q95 = np.clip(samples[94], lo, hi)
            q25, med, q75 = np.clip(
                [dist[f"{key}_q25"], dist[f"{key}_med"], dist[f"{key}_q75"]], lo, hi
            )
            role = archetype(arm)
            light = role == "PRIMARY_MIST"
            ax.bxp(
                [dict(whislo=q05, q1=q25, med=med, q3=q75, whishi=q95)],
                positions=[row], vert=False, widths=0.56, capwidths=0.28,
                showfliers=False, manage_ticks=False, patch_artist=True,
                whiskerprops=dict(color=p["INK"], linewidth=0.65, zorder=2.5),
                capprops=dict(color=p["INK"], linewidth=0.65, zorder=2.5),
                boxprops=dict(facecolor=p[role], alpha=0.88 if arm == PYXIS else 0.82,
                              edgecolor=p["INK"], linewidth=0.55, zorder=3),
                medianprops=dict(color=p["INK"] if light else "white",
                                 linewidth=1.15 if light else 1.25, solid_capstyle="butt", zorder=4),
            )
        ax.set(xlim=(lo, hi), xticks=ticks, xlabel=label, ylim=(12.5, -0.5))
        ax.tick_params(axis="y", left=False, labelleft=ax is axes[0], pad=2)
    axes[0].set_yticks(range(len(arms)), [data["labels"][a] for a in arms], fontsize=6.0)
    axes[0].get_yticklabels()[0].set(color=p["HERO"], fontweight="bold")
    roles = [("Pyxis", "HERO"), ("Top-5% DS ≤ −10.0", "PRIMARY"), ("Other baselines", "PRIMARY_MIST")]
    handles = [Patch(facecolor=p[role], edgecolor="none", label=label) for label, role in roles]
    pos = axes[-1].get_position()
    legend = fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(pos.x1, pos.y1 + 0.008),
                        ncol=3, frameon=False, fontsize=5.6, handlelength=1, handletextpad=0.35,
                        columnspacing=0.9, borderpad=0.1, borderaxespad=0)
    return axes[0], legend


def luminance(rgb):
    rgb = np.asarray(rgb)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def heatmap(ax, data, p):
    targets = data["targets"]
    records = [[data["per_target"][arm][t] for t in targets] for arm in data["arms"]]
    ds = np.array([[r["top5_ds_mean"] for r in row] for row in records])
    gain = -np.array([[r["dds_mean"] for r in row] for row in records])
    cmap = LinearSegmentedColormap.from_list("pyxis_s1", list(p["HEATMAP_STOPS"]))
    im = ax.pcolormesh(np.arange(len(targets) + 1) - 0.5, np.arange(len(records) + 1) - 0.5,
                       gain, cmap=cmap, vmin=-0.4, vmax=1.8, shading="flat",
                       edgecolors="white", linewidth=0.45)
    light = luminance(im.to_rgba(gain)[..., :3])
    # Equal contrast against white and ink occurs at this background luminance.
    crossover = np.sqrt(1.05 * (luminance(to_rgb(p["INK"])) + 0.05)) - 0.05
    for (row, col), v in np.ndenumerate(ds):
        ax.text(col, row, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.5,
                color="white" if light[row, col] < crossover else p["INK"],
                fontweight="bold" if row == 0 else "normal")
    ax.set_xticks(range(len(targets)), [t.upper() for t in targets])
    ax.set(xlabel="Target", ylim=(12.5, -0.5))
    ax.tick_params(axis="y", left=False, labelleft=False)
    bar = ax.figure.colorbar(im, ax=ax, fraction=0.045, pad=0.03, shrink=0.88)
    bar.outline.set(edgecolor=p["BORDER"], linewidth=0.45)
    bar.solids.set_rasterized(False)
    bar.set_label("−ΔDS (kcal/mol)", fontsize=6.5, fontweight="bold", labelpad=2)
    bar.ax.tick_params(labelsize=5.5, length=2, pad=1.5)


def threshold_panels(curves, ratio, path, p):
    styles = (
        (PYXIS, "Pyxis", "HERO", "o"),
        ("graph_ga", "Graph GA", "TEAL", "s"),
        ("geam", "GEAM", "WARN", "^"),
        ("genmol", "GenMol", "PRIMARY", "D"),
        ("saturn", "Saturn", "SLATE", "v"),
    )
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["arm"], float(row["tanimoto_threshold"])
            if key[0] != PYXIS and key[0] not in DEEP:
                continue
            if key in records:
                raise ValueError(f"Duplicate threshold record: {key}")
            records[key] = float(row["top100_butina_mean"]), float(row["top100_butina_sd"])

    means = {}
    curves.axvline(0.40, color=p["SLATE_LIGHT"], ls="--", lw=0.7, zorder=0)
    for arm, label, role, marker in styles:
        mean, sd = np.array([records[arm, t] for t in THRESHOLDS]).T
        means[arm] = mean
        hero = arm == PYXIS
        color = p[role]
        curves.fill_between(THRESHOLDS, mean - sd, mean + sd, color=color, alpha=0.12, lw=0)
        curves.plot(THRESHOLDS, mean, color=color, label=label, ls="-", lw=1.35 if hero else 1.05,
                    marker=marker, ms=4.0 if hero else 3.6, mfc=color if hero else "white",
                    mec="white" if hero else color, mew=0.6 if hero else 0.85, zorder=4 if hero else 3)
    header = dict(fontsize=6.5, fontweight="bold", color=p["TEXT_SUB"], loc="left", pad=3.5)
    curves.set_title("Cluster growth across thresholds", **header)
    curves.set(xlim=(0.28, 0.72), ylim=(0, 100), ylabel="Top-100 Butina clusters (mean ± SD)")
    legend = curves.legend(loc="upper left", bbox_to_anchor=(0.29, 1), ncol=2, frameon=False, fontsize=5.8,
                           handlelength=1.6, handletextpad=0.4, columnspacing=1.0)
    legend.get_texts()[0].set(color=p["HERO"], fontweight="bold")

    if np.any(means["saturn"] <= 0):
        raise ValueError("Saturn means must be positive for fold ratios.")
    folds = means[PYXIS] / means["saturn"]
    ratio.set_title("Pyxis / Saturn cluster ratio", **header)
    ratio.bar(THRESHOLDS, folds, width=0.052, color=p["HERO"])
    ratio.axhline(1, color=p["SLATE"], ls="--", lw=0.7)
    ratio.set(xlim=(0.24, 0.76), ylim=(0, max(5, folds.max() * 1.16)), ylabel="Pyxis / Saturn (fold)")
    for t, fold in zip(THRESHOLDS, folds):
        ratio.annotate(f"{fold:.2f}×", (t, fold), xytext=(0, 3), textcoords="offset points",
                       ha="center", va="bottom", fontsize=6, color=p["HERO"], fontweight="bold")
    for ax in (curves, ratio):
        ax.set_xticks(THRESHOLDS, [f"{t:.2f}" for t in THRESHOLDS])
        ax.set_xlabel("Tanimoto threshold (T)")


def build_figure(data, p, threshold_csv):
    arms = data["arms"]
    if (len(arms) != 13 or len(set(arms)) != 13 or arms[0] != PYXIS
            or not DEEP.issubset(arms) or "hiervae" in arms):
        raise ValueError("Expected 13 distinct arms with Pyxis first and Saturn replacing HierVAE.")
    if tuple(data["targets"]) != TARGETS_ORDER:
        raise ValueError(f"Expected target order {list(TARGETS_ORDER)}.")
    fig = Figure(figsize=np.array(SIZE_MM) / 25.4, dpi=DPI, layout="none")
    FigureCanvasAgg(fig)
    row1_left, row1_right = 0.098, 0.978
    outer = fig.add_gridspec(2, 1, height_ratios=[1.28, 0.82], hspace=0.38, top=0.914, bottom=0.078,
                             left=row1_left, right=row1_right)
    pos0 = outer[0].get_position(fig)
    row0 = fig.add_gridspec(1, 2, left=0.098, right=0.948, bottom=pos0.y0, top=pos0.y1,
                            width_ratios=[1.48, 1.00], wspace=0.14)
    a, legend = distributions(fig, row0[0], data, p)
    b = fig.add_subplot(row0[1], sharey=a)
    heatmap(b, data, p)
    c_axes = outer[1].subgridspec(1, 2, width_ratios=[1.38, 1.00], wspace=0.22).subplots()
    threshold_panels(*c_axes, threshold_csv, p)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    a_bounds = a.get_tightbbox(renderer).transformed(to_figure)
    b_bounds = b.get_tightbbox(renderer).transformed(to_figure)
    c_bounds = Bbox.union([ax.get_tightbbox(renderer) for ax in c_axes]).transformed(to_figure)
    legend_top = legend.get_window_extent(renderer).transformed(to_figure).y1
    top = max(legend_top, a_bounds.y1, b_bounds.y1) + 0.012
    for title, bounds, y in zip(TITLES, (a_bounds, b_bounds, c_bounds), (top, top, c_bounds.y1 + 0.012)):
        fig.text(bounds.x0, y, title, ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=p["INK"])
    return fig


def save_figure(fig, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{STEM}.pdf", dpi=DPI)
    # Preserve the PDF page in mm, then size the Agg canvas to whole pixels.
    pixels = np.rint(fig.get_size_inches() * DPI)
    fig.set_size_inches(np.nextafter(pixels / DPI, np.inf))
    fig.savefig(out_dir / f"{STEM}.png", dpi=DPI)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-json", type=Path, default=AUDIT / "figS1_v2_data.json")
    parser.add_argument("--threshold-csv", type=Path, default=AUDIT / "fig2_v2_threshold_sensitivity.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default="S1_B1_coral_cobalt")
    args = parser.parse_args()
    data = json.loads(args.data_json.read_text(encoding="utf-8-sig"))
    p = get_palette(args.palette)
    style = {
        "font.family": "Arial", "font.size": 6.0, "text.usetex": False, "text.color": p["INK"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False, "savefig.bbox": None,
        "axes.grid": False,
        "axes.labelsize": 7, "axes.labelweight": "bold", "axes.labelcolor": p["INK"],
        "axes.edgecolor": p["BORDER"], "axes.linewidth": 0.55, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": p["INK"], "ytick.color": p["INK"],
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
    }
    with mpl.rc_context(style):
        save_figure(build_figure(data, p, args.threshold_csv), args.out_dir)
    print("PYXIS_STYLE_FIGS1_OK")


if __name__ == "__main__":
    main()
