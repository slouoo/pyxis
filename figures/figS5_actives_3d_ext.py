"""Render Supplementary Fig. S5 (extended active recovery & 3D interaction fingerprints) at 600 dpi."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette

DPI = 600
SIZE_MM = (180.0, 128.0)
STEM = "FigS5_pyxis_actives_and_3d_extended"
PYXIS = "part1_v23_feasible_gated"
DEEP = {"saturn", "genmol", "graph_ga", "geam"}
MODELS = {
    PYXIS: "Pyxis", "saturn": "Saturn", "genetic_gfn": "Genetic GFN",
    "augmented_memory": "Aug. Mem.", "geam": "GEAM", "graph_ga": "Graph GA",
    "rationalerl": "RationaleRL", "genmol": "GenMol", "reinvent": "REINVENT4",
    "graph_grpo": "Graph-GRPO", "mood": "MOOD", "freed": "FREED", "rxnflow": "RxnFlow",
}
POSE_TARGETS = ("PARP1", "JAK2", "BRAF", "5HT1B", "FA7")
TITLES = (
    "a  External bioactive reference library",
    "b  Multi-threshold bioactive clusters",
    "c  High-similarity clusters (T ≥ 0.60) & exact",
    "d  3D pocket interaction fingerprints (Top-5 residues per target)",
)


def luminance(rgb):
    rgb = np.asarray(rgb)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def panel_a_library(ax, data, p):
    rows = sorted(data["library_summary"], key=lambda r: r["n_actives"], reverse=True)
    y = np.arange(len(rows))
    both = np.array([r["n_both"] for r in rows], dtype=float)
    bdb = np.array([r["n_bindingdb_only"] for r in rows], dtype=float)
    ch = np.array([r["n_chembl_only"] for r in rows], dtype=float)
    tot = both + bdb + ch
    ax.barh(y, both, height=0.52, color=p["WARN"], alpha=0.88, edgecolor="white", lw=0.4, label="Both")
    ax.barh(y, bdb, left=both, height=0.52, color=p["PRIMARY"], alpha=0.82, edgecolor="white", lw=0.4, label="BindingDB only")
    ax.barh(y, ch, left=both + bdb, height=0.52, color=p["TEAL"], alpha=0.88, edgecolor="white", lw=0.4, label="ChEMBL only")
    for idx, r in enumerate(rows):
        txt = f"{int(r['n_actives']):,}\n({int(r['n_scaffolds']):,} scaf.)"
        ax.annotate(txt, (tot[idx], idx), xytext=(3.0, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=5.0, linespacing=1.06, color=p["TEXT_SUB"],
                    fontweight="bold" if idx == 0 else "normal")
    ax.set(xlim=(0, 21500), ylim=(len(rows) - 0.45, -0.60),
           xticks=[0, 5000, 10000, 15000], xlabel="Human actives ≤ 1 μM")
    ax.set_xticklabels(["0", "5k", "10k", "15k"], fontsize=5.3)
    ax.set_yticks(y, [r["target"].upper() for r in rows], fontsize=5.6)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.legend(loc="lower right", frameon=False, fontsize=5.0, handlelength=0.95,
              handletextpad=0.32, labelspacing=0.20, borderpad=0.26)


def panel_b_multithreshold(ax, data, p):
    ths = [float(t) for t in data["thresholds"]]
    styles = (
        (PYXIS, p["HERO"], "-", "o"),
        ("saturn", p["SLATE"], "-", "s"),
        ("genetic_gfn", p["TEAL"], "--", "^"),
        ("augmented_memory", p["POSITIVE"], "-.", "D"),
        ("geam", p["WARN"], "--", "v"),
        ("graph_ga", p["PRIMARY_MID"], ":", "P"),
        ("genmol", p["PRIMARY"], ":", "X"),
    )
    ax.axvline(0.50, color=p["SLATE_LIGHT"], ls="--", lw=0.80, zorder=1)
    for arm, col, ls, mk in styles:
        means = np.array([data["multi_threshold"][arm][f"{t:.2f}"]["mean"] for t in ths])
        sds = np.array([data["multi_threshold"][arm][f"{t:.2f}"]["sd"] for t in ths])
        y_plot = np.maximum(means, 0.08)
        if arm == PYXIS:
            lo = np.maximum(means - sds, 0.08)
            hi = np.maximum(means + sds, 0.08)
            ax.fill_between(ths, lo, hi, color=col, alpha=0.12, lw=0, zorder=2)
        hero = arm == PYXIS
        ax.plot(ths, y_plot, color=col, lw=1.35 if hero else 1.00, ls=ls, marker=mk,
                ms=3.4 if hero else 2.8, mfc=col if hero else "white", mec="white" if hero else col,
                mew=0.6 if hero else 0.7, label=MODELS[arm], zorder=5 if hero else 3)
    ax.set_yscale("log")
    ax.set(xlim=(0.39, 0.66), ylim=(0.18, 190), xticks=ths,
           xlabel="Tanimoto threshold (T)", ylabel="Bioactive clusters / 3k")
    ax.set_xticklabels([f"{t:.2f}" for t in ths], fontsize=5.1)
    ax.set_yticks([0.2, 1, 5, 25, 100])
    ax.set_yticklabels(["0.2", "1", "5", "25", "100"], fontsize=5.2)
    ax.minorticks_off()
    leg = ax.legend(loc="upper right", ncol=2, frameon=False,
                    fontsize=5.0, handlelength=1.05, handletextpad=0.30,
                    columnspacing=0.45, labelspacing=0.16, borderpad=0.1, borderaxespad=0.2)
    leg.get_texts()[0].set(color=p["HERO"], fontweight="bold")


def panel_c_t060(ax, data, p):
    rows = sorted(data["t060_summary"], key=lambda r: (r["mean"], r["exact_scaf_targets"], -r["sd"]), reverse=True)
    y = np.arange(len(rows))
    # Reserve point widths for the longest mean ± SD label and the Exact column.
    width_pt = ax.get_position().width * ax.figure.get_figwidth() * 72
    peak = max(max(r["mean"] + r["sd"], r["s42"], r["s43"], r["s44"]) for r in rows)
    xmax = max(3.4, peak) / (1 - 56 / width_pt)
    for idx, r in enumerate(rows):
        arm, mean, sd = r["arm"], r["mean"], r["sd"]
        seeds = [r["s42"], r["s43"], r["s44"]]
        pyxis = arm == PYXIS
        role = "HERO" if pyxis else ("PRIMARY" if arm in DEEP else "PRIMARY_MIST")
        if mean or sd:
            ax.barh(idx, mean, height=0.58, color=p[role],
                    alpha=1.0 if pyxis else 0.88, edgecolor="none", zorder=2)
            ax.errorbar(mean, idx, xerr=sd, fmt="none", ecolor=p["TEXT_SUB"],
                        elinewidth=0.55, capsize=1.2, capthick=0.55, zorder=3)
        ax.plot(seeds, idx + np.array([-0.24, 0, 0.24]), ls="none", marker="o", ms=2.0,
                mfc="white", mec=p["INK"], mew=0.38, clip_on=False, zorder=4)
        lbl = f"{mean:.1f} ± {sd:.1f}" if pyxis else (f"{mean:.1f}" if mean else "0")
        offset = 4.0 if mean == 0 and sd == 0 else 2.8
        ax.annotate(lbl, (max(mean + sd, *seeds), idx), xytext=(offset, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=5.0,
                    color=p["HERO"] if pyxis else p["TEXT_SUB"],
                    fontweight="bold" if pyxis else "normal")
        ex = r["exact_scaf_targets"]
        ax.text(1, idx, f"{ex:.1f}/5" if ex else "0", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=5.0,
                color=p["HERO"] if pyxis else (p["TEXT_SUB"] if ex else p["SLATE_LIGHT"]),
                fontweight="bold" if pyxis else "normal")
    ax.text(1, -0.64, "Exact", transform=ax.get_yaxis_transform(),
             ha="right", va="bottom", fontsize=5.0, fontweight="bold", color=p["MUTED"])
    ax.set(xlim=(-0.18, xmax), ylim=(len(rows) - 0.45, -0.60), xticks=[0, 1, 2, 3],
           xlabel="Bioactive clusters (T ≥ 0.60) / 3k")
    ax.spines["bottom"].set_bounds(0, 3)
    ax.set_xticklabels(["0", "1", "2", "3"], fontsize=5.3)
    ax.set_yticks(y, [MODELS[r["arm"]] for r in rows], fontsize=5.2)
    for tick, row in zip(ax.get_yticklabels(), rows):
        if row["arm"] == PYXIS:
            tick.set(color=p["HERO"], fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=2.2)


def panel_d_3d_heatmaps(axes_d, cax, data, p):
    cols = ("pct_any", "pct_hydrophobic", "pct_pipi", "pct_hbond", "pct_halogen", "pct_pication")
    col_labels = ("Any", "Hyd", "π–π", "HB", "X–O", "π+")
    hs = data["hotspots_top5"]
    cmap = LinearSegmentedColormap.from_list("pyxis_s5", list(p["HEATMAP_STOPS"]))
    crossover = np.sqrt(1.05 * (luminance(to_rgb(p["INK"])) + 0.05)) - 0.05
    mesh = None
    for idx, (ax, target) in enumerate(zip(axes_d, POSE_TARGETS)):
        recs = hs[target]
        mat = np.array([[rec[c] for c in cols] for rec in recs], dtype=float)
        res_labels = [rec["canon"] for rec in recs]
        mesh = ax.pcolormesh(np.arange(len(cols) + 1) - 0.5, np.arange(len(mat) + 1) - 0.5,
                             mat, cmap=cmap, vmin=0, vmax=100, shading="flat",
                             edgecolors="white", linewidth=0.45)
        for (r, c), v in np.ndenumerate(mat):
            if v >= 1.0:
                lum = luminance(mesh.to_rgba(v)[:3])
                ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=5.0,
                        color="white" if lum < crossover else p["INK"],
                        fontweight="bold" if (c == 0 and v >= 90) else "normal")
            else:
                ax.text(c, r, "·", ha="center", va="center", fontsize=5.0, color=p["SLATE_LIGHT"])
        ax.set_title(target, fontsize=6.1, fontweight="bold", color=p["INK"], pad=3.2)
        ax.set(xlim=(-0.5, len(cols) - 0.5), ylim=(len(mat) - 0.5, -0.5))
        ax.set_xticks(range(len(cols)), col_labels, fontsize=5.0)
        ax.set_yticks(range(len(res_labels)), res_labels, fontsize=5.0)
        ax.tick_params(length=0, pad=1.8)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if idx == 2:
            ax.set_xlabel("Interaction type (% of 150 poses per target)", fontsize=6.4,
                          fontweight="bold", labelpad=4.0)
    bar = cax.figure.colorbar(mesh, cax=cax, ticks=[0, 25, 50, 75, 100])
    bar.solids.set_rasterized(False)
    bar.set_label("Contact freq. (%)", fontsize=5.8, fontweight="bold", labelpad=2.2)
    bar.ax.tick_params(labelsize=5.0, length=1.8, pad=1.4)
    bar.outline.set(edgecolor=p["BORDER"], linewidth=0.45)


def build_figure(data, p):
    fig = Figure(figsize=np.array(SIZE_MM) / 25.4, dpi=DPI, layout="none")
    FigureCanvasAgg(fig)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.26, 0.74], hspace=0.44, top=0.930, bottom=0.075)
    pos0, pos1 = outer[0].get_position(fig), outer[1].get_position(fig)
    row0 = fig.add_gridspec(1, 3, left=0.064, right=0.986, bottom=pos0.y0, top=pos0.y1,
                            width_ratios=[0.96, 1.02, 1.14], wspace=0.42)
    row1 = fig.add_gridspec(1, 5, left=0.064, right=0.914, bottom=pos1.y0, top=pos1.y1,
                            wspace=0.44)
    ax_a, ax_b, ax_c = row0.subplots()
    axes_d = list(row1.subplots())
    cax = fig.add_axes([0.928, pos1.y0 + 0.006, 0.012, (pos1.y1 - pos1.y0) - 0.012])

    panel_a_library(ax_a, data, p)
    panel_b_multithreshold(ax_b, data, p)
    panel_c_t060(ax_c, data, p)
    panel_d_3d_heatmaps(axes_d, cax, data, p)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    for title, ax in zip(TITLES, (ax_a, ax_b, ax_c, axes_d[0])):
        left = ax.get_tightbbox(renderer).transformed(to_fig).x0
        y = pos1.y1 + 0.056 if ax is axes_d[0] else pos0.y1 + 0.025
        fig.text(left, y, title, ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=p["INK"])
    return fig


def save_figure(fig, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{STEM}.pdf", dpi=DPI)
    pixels = np.rint(fig.get_size_inches() * DPI)
    fig.set_size_inches(np.nextafter(pixels / DPI, np.inf))
    fig.savefig(out_dir / f"{STEM}.png", dpi=DPI)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default="S1_B1_coral_cobalt")
    args = parser.parse_args()
    data = json.loads(args.data_json.read_text(encoding="utf-8-sig"))
    p = get_palette(args.palette)
    style = {
        "font.family": "Arial", "font.size": 5.8, "text.usetex": False, "text.color": p["INK"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False, "savefig.bbox": None,
        "axes.grid": False,
        "axes.labelsize": 6.4, "axes.labelweight": "bold", "axes.labelcolor": p["INK"],
        "axes.edgecolor": p["BORDER"], "axes.linewidth": 0.55, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": p["TEXT_SUB"], "ytick.color": p["TEXT_SUB"],
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
    }
    with mpl.rc_context(style):
        save_figure(build_figure(data, p), args.out_dir)
    print("PYXIS_STYLE_FIGS5_OK")


if __name__ == "__main__":
    main()
