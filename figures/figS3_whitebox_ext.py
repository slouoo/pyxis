"""Render Supplementary Fig. S3 (extended white-box audit diagnostics) at 600 dpi."""

import argparse
import os
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette

DPI = 600
SIZE_MM = (180.0, 152.0)
STEM = "FigS3_pyxis_whitebox_extended"
DEFAULT_DATA_JSON = (Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
                     / "tree_interpretability_dedup_20261229" / "figs3_whitebox_data_dedup.json")
TARGETS = ("parp1", "fa7", "5ht1b", "braf", "jak2")
FEAT_A_LABELS = {
    "pred_ds_rank_in_tier": ("Within-gate DS rank", "PRIMARY"),
    "qed_margin_vs_sib_med": ("QED margin", "POSITIVE"),
    "n_tier1_in_batch": ("Strict candidates", "HERO"),
    "qed": ("QED", "POSITIVE"),
    "is_tier1": ("Strict gate", "HERO"),
    "is_tier2": ("Standard gate", "HERO_LIGHT"),
    "pred_ds_margin_vs_sib_med": ("DS margin", "PRIMARY"),
    "sa_margin_vs_sib_med": ("SA margin", "POSITIVE"),
    "mw": ("MW", "WARN"),
}
FEAT_B_LABELS = {
    "is_tier1": "Strict gate",
    "n_tier1_in_batch": "Strict candidates",
    "qed": "QED",
    "predicted_p_top5": "P(Top-5%)",
    "predicted_quantile_ds": "Q10 DS",
    "predicted_docking_affinity": "Hybrid DS",
    "aromatic_rings": "Arom. rings",
    "mw": "MW",
}
TITLES = (
    "a  Three-rule pre-docking decision tree (Model B)",
    "b  Candidate attribution (Model A)",
    "c  Cross-target Saabas consistency",
    "d  Pre-docking probability calibration",
)


def luminance(rgb):
    rgb = np.asarray(rgb)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def _tree_card(ax, xc, yc, w, h, title, sub, fc, ec, title_col, sub_col, lw=0.75, bold_sub=False):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(xc, yc + h * 0.16, title, ha="center", va="center", fontsize=5.8,
            fontweight="bold", color=title_col, zorder=4)
    ax.text(xc, yc - h * 0.21, sub, ha="center", va="center", fontsize=5.3,
            fontweight="bold" if bold_sub else "normal", color=sub_col, zorder=4)


def _tree_edge(ax, x0, y0, x1, y1, label, col, lw=0.85, lx_bias=0.50):
    ym = (y0 + y1) / 2
    ax.plot([x0, x0, x1, x1], [y0, ym, ym, y1 + 1.2], color=col, lw=lw, zorder=2, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((x1, y1 + 1.8), (x1, y1), arrowstyle="-|>,head_length=2.8,head_width=1.5",
                                 mutation_scale=1.0, fc=col, ec=col, lw=lw, zorder=2.5))
    lx = x0 + (x1 - x0) * lx_bias
    ax.text(lx, ym + 0.6, label, ha="center", va="bottom", fontsize=5.1, color=col,
            fontweight="bold" if col != "#8396A4" else "normal",
            bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.92), zorder=4)


def panel_a_tree(ax, data, p):
    r = data["rules_b"]
    thr2 = r["thresholds"][2]
    thr3 = r["thresholds"][3]
    thr6 = r["thresholds"][6]
    lift = r["p1"][5] / r["p1"][0]
    n = r["samples"]
    p1 = [100.0 * v for v in r["p1"]]
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()

    # Coordinates (xc, yc, w, h) for all 9 nodes of the 3-level tree
    nw, nh = 18.2, 16.5
    pos = {
        0: (39.0, 88.5, 22.0, 16.5),
        1: (11.5, 59.5, 19.5, 16.5),
        2: (62.0, 59.5, 22.5, 16.5),
        3: (40.0, 34.5, 21.5, 16.0),
        6: (80.5, 34.5, 20.5, 16.0),
        4: (26.0, 8.2, 18.5, 14.8),
        5: (50.5, 8.2, 21.5, 14.8),
        7: (72.5, 8.2, 17.5, 14.8),
        8: (91.2, 8.2, 16.5, 14.8),
    }

    # Edges (parent bottom -> child top)
    edges = [
        (0, 1, "No Strict (≤ 0)", p["SLATE_LIGHT"], 0.80, 0.52),
        (0, 2, "Has Strict (≥ 1)", p["HERO"], 1.05, 0.52),
        (2, 3, f"Pred. DS ≤ {thr2:.2f}".replace("-", "−"), p["HERO"], 1.05, 0.50),
        (2, 6, f"Pred. DS > {thr2:.2f}".replace("-", "−"), p["SLATE_LIGHT"], 0.80, 0.52),
        (3, 4, f"P(Top-5%) ≤ {thr3:.3f}", p["SLATE_LIGHT"], 0.80, 0.52),
        (3, 5, f"P(Top-5%) > {thr3:.3f}", p["HERO"], 1.15, 0.52),
        (6, 7, f"≤ {thr6:.2f}".replace("-", "−"), p["SLATE_LIGHT"], 0.75, 0.52),
        (6, 8, f"> {thr6:.2f}".replace("-", "−"), p["SLATE_LIGHT"], 0.75, 0.52),
    ]
    for u, v, lbl, col, lw, bias in edges:
        x0, y0, _, h0 = pos[u]
        x1, y1, _, h1 = pos[v]
        _tree_edge(ax, x0, y0 - h0 / 2, x1, y1 + h1 / 2, lbl, col, lw=lw, lx_bias=bias)

    # Nodes
    _tree_card(ax, *pos[0], "All Leaf Decisions (Root)",
               f"n = {n[0]:,}  |  Strict: {p1[0]:.1f}%",
               p["PRIMARY_BG"], p["PRIMARY"], p["INK"], p["TEXT_SUB"], lw=0.85)
    _tree_card(ax, *pos[1], "Leaf: Standard / Fallback",
               f"n = {n[1]:,}  |  Strict: {p1[1]:.1f}%",
               p["SLATE_BG"], p["BORDER"], p["MUTED"], p["MUTED"], lw=0.70)
    _tree_card(ax, *pos[2], "Rule 1: Strict Gate Pass",
               f"n = {n[2]:,}  |  Strict: {p1[2]:.1f}%",
               "white", p["HERO_LIGHT"], p["INK"], p["HERO"], lw=0.85, bold_sub=True)
    _tree_card(ax, *pos[3], "Rule 2: Strong Surrogate DS",
               f"n = {n[3]:,}  |  Strict: {p1[3]:.1f}%",
               "white", p["HERO_LIGHT"], p["INK"], p["HERO"], lw=0.85, bold_sub=True)
    _tree_card(ax, *pos[6], "Weak Surrogate DS",
               f"n = {n[6]:,}  |  Strict: {p1[6]:.1f}%",
               p["SLATE_BG"], p["BORDER"], p["TEXT_SUB"], p["MUTED"], lw=0.70)
    _tree_card(ax, *pos[4], "Leaf: Moderate Prob.",
               f"n = {n[4]:,}  |  {p1[4]:.1f}%",
               p["PRIMARY_BG"], p["BORDER"], p["INK"], p["TEXT_SUB"], lw=0.70)
    _tree_card(ax, *pos[5], f"High-Purity Leaf ({lift:.2f}×)",
               f"n = {n[5]:,}  |  Strict: {p1[5]:.1f}%",
               p["HERO_BG"], p["HERO"], p["HERO"], p["HERO"], lw=1.15, bold_sub=True)
    _tree_card(ax, *pos[7], "Leaf: Borderline",
               f"n = {n[7]:,}  |  {p1[7]:.1f}%",
               p["SLATE_BG"], p["BORDER"], p["TEXT_SUB"], p["MUTED"], lw=0.65)
    _tree_card(ax, *pos[8], "Leaf: Low Yield",
               f"n = {n[8]:,}  |  {p1[8]:.1f}%",
               p["SLATE_BG"], p["BORDER"], p["TEXT_SUB"], p["MUTED"], lw=0.65)


def panel_b_model_a(ax, data, p):
    rows = data["model_a_fi"]
    labels = [FEAT_A_LABELS.get(r["feature"], (r["feature"], "SLATE"))[0] for r in rows]
    colors = [p[FEAT_A_LABELS.get(r["feature"], (r["feature"], "SLATE"))[1]] for r in rows]
    vals = [r["mean_abs_contrib"] for r in rows]
    y = np.arange(len(rows))
    bars = ax.barh(y, vals, height=0.62, color=colors, alpha=0.90)
    ax.bar_label(bars, fmt="%.3f", padding=2.0, fontsize=5.4, color=p["TEXT_SUB"])
    ax.set(xlim=(0, 0.0365), ylim=(len(rows) - 0.4, -0.6), xticks=[0, 0.01, 0.02, 0.03],
           xlabel="Mean |ΔP| (Candidate selection)")
    ax.set_yticks(y, labels, fontsize=5.8)
    ax.tick_params(axis="y", length=0, pad=2.5)
    cv = data["model_a_cv"]
    ax.text(0.97, 0.04, f"5-fold GroupKFold\nRF AUC {cv['rf_mean']:.3f} ± {cv['rf_sd']:.3f}\nDT AUC {cv['dt_mean']:.3f} ± {cv['dt_sd']:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.2, color=p["MUTED"],
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=p["BORDER"], lw=0.45))


def panel_c_saabas(ax, data, p):
    feats = data["feats_b"]
    mat = np.array([[data["per_target_saabas"][t][f] for t in TARGETS] for f in feats], dtype=float)
    cmap = LinearSegmentedColormap.from_list("pyxis_s3", list(p["HEATMAP_STOPS"]))
    mesh = ax.pcolormesh(np.arange(len(TARGETS) + 1) - 0.5, np.arange(len(feats) + 1) - 0.5,
                         mat, cmap=cmap, vmin=0.01, vmax=0.070, shading="flat",
                         edgecolors="white", linewidth=0.55)
    crossover = np.sqrt(1.05 * (luminance(to_rgb(p["INK"])) + 0.05)) - 0.05
    for (r, c), v in np.ndenumerate(mat):
        lum = luminance(mesh.to_rgba(v)[:3])
        ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=5.0,
                color="white" if lum < crossover else p["INK"],
                fontweight="bold" if r < 2 else "normal")
    ax.set(xlim=(-0.5, len(TARGETS) - 0.5), ylim=(len(feats) - 0.5, -0.5), xlabel="Target")
    ax.set_xticks(range(len(TARGETS)), [t.upper() for t in TARGETS], fontsize=5.5)
    ax.set_yticks(range(len(feats)), [FEAT_B_LABELS[f] for f in feats], fontsize=5.8)
    for tick in ax.get_yticklabels()[:2]:
        tick.set(color=p["HERO"], fontweight="bold")
    ax.tick_params(length=0, pad=2.5)
    for sp in ax.spines.values():
        sp.set_visible(False)


def panel_d_calibration(ax, data, p):
    cal = data["calibration"]
    t_colors = {"parp1": p["PRIMARY"], "fa7": p["TEAL"], "5ht1b": p["HERO_LIGHT"],
                "braf": p["WARN"], "jak2": p["POSITIVE"]}
    ax.plot([0, 1], [0, 1], ls="--", color=p["SLATE_LIGHT"], lw=0.85, zorder=1, label="Ideal")
    for t in TARGETS:
        c = cal[t]
        ax.plot(c["mean_pred"], c["frac_pos"], "-o", color=t_colors[t], lw=0.95, ms=2.4,
                alpha=0.85, label=f"{t.upper()} ({c['pr_auc']:.2f})", zorder=3)
    g = cal["global"]
    ax.plot(g["mean_pred"], g["frac_pos"], "-s", color=p["HERO"], lw=1.6, ms=3.2,
            mec="white", mew=0.4, label=f"ALL ({g['pr_auc']:.2f})", zorder=5)
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.07),
           xticks=[0, 0.25, 0.5, 0.75, 1.0], yticks=[0, 0.25, 0.5, 0.75, 1.0],
           xlabel="Predicted P(Strict Hit)", ylabel="Empirical strict hit rate")
    leg = ax.legend(loc="upper left", title="Target (PR-AUC)", title_fontsize=5.0, fontsize=5.0,
                    frameon=False,
                    handlelength=1.0, handletextpad=0.35, labelspacing=0.14, borderpad=0.22)
    leg.get_texts()[-1].set(color=p["HERO"], fontweight="bold")
    ax.text(0.97, 0.04, f"Global Brier = {g['brier']:.3f}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.4, fontweight="bold", color=p["HERO"])


def build_figure(data, p):
    fig = Figure(figsize=np.array(SIZE_MM) / 25.4, dpi=DPI, layout="none")
    FigureCanvasAgg(fig)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.08], hspace=0.20, top=0.948, bottom=0.078)
    pos0, pos1 = outer[0].get_position(fig), outer[1].get_position(fig)
    ax_a = fig.add_axes([0.016, pos0.y0, 0.968, pos0.height])
    row1 = fig.add_gridspec(1, 3, left=0.118, right=0.978, bottom=pos1.y0, top=pos1.y1 - 0.032,
                            width_ratios=[0.94, 1.08, 1.02], wspace=0.50)
    ax_b, ax_c, ax_d = row1.subplots()
    panel_a_tree(ax_a, data, p)
    panel_b_model_a(ax_b, data, p)
    panel_c_saabas(ax_c, data, p)
    panel_d_calibration(ax_d, data, p)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    x_left = 0.016
    c_left = ax_c.get_tightbbox(renderer).transformed(to_fig).x0
    d_left = ax_d.get_tightbbox(renderer).transformed(to_fig).x0
    fig.text(x_left, pos0.y1 + 0.010, TITLES[0], ha="left", va="bottom",
             fontsize=8.0, fontweight="bold", color=p["INK"])
    y_r1 = ax_b.get_position().y1 + 0.014
    for x, title in ((x_left, TITLES[1]), (c_left, TITLES[2]), (d_left, TITLES[3])):
        fig.text(x, y_r1, title, ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=p["INK"])
    return fig


def save_figure(fig, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{STEM}.pdf", dpi=DPI)
    pixels = np.rint(fig.get_size_inches() * DPI)
    fig.set_size_inches(np.nextafter(pixels / DPI, np.inf))
    fig.savefig(out_dir / f"{STEM}.png", dpi=DPI)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-json", type=Path, default=DEFAULT_DATA_JSON)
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
        "axes.labelsize": 7.0, "axes.labelweight": "bold", "axes.labelcolor": p["INK"],
        "axes.edgecolor": p["BORDER"], "axes.linewidth": 0.55, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": p["TEXT_SUB"], "ytick.color": p["TEXT_SUB"],
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
    }
    with mpl.rc_context(style):
        save_figure(build_figure(data, p), args.out_dir)
    print("PYXIS_STYLE_FIGS3_OK")


if __name__ == "__main__":
    main()
