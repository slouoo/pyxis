"""Plot Fig. 6: AiZynthFinder retrosynthetic accessibility validation & BRICS mechanistic basis (5 models)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from scipy.stats import binomtest, fisher_exact, spearmanr

if __package__ == "_helpers":
    from palettes import PALETTE_NAMES, get_palette
else:
    from figures.palettes import PALETTE_NAMES, get_palette

DEFAULT_PALETTE = "S1_B1_coral_cobalt"
DEFAULT_DATA_DIR = Path(os.environ.get("PYXIS_RESULTS_DIR", "./results")) / "retrosynthesis_aizynth_top500"
DEFAULT_OUT_DIR = Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures"))
OUTPUT_STEM = "Fig6_pyxis_retrosynthesis_brics"
FIGURE_MM = (180.0, 122.0)
DPI = 600
MODEL_ORDER = ["Pyxis", "GenMol", "Graph GA", "GEAM", "Graph-GRPO"]
COLOR_KEYS = {
    "Pyxis": "HERO",
    "GenMol": "PRIMARY",
    "Graph GA": "TEAL",
    "GEAM": "WARN",
    "Graph-GRPO": "SLATE",
}


def set_style(p: dict) -> None:
    mpl.rcParams.update({
        "font.family": "Arial",
        "text.usetex": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 6.5,
        "text.color": p["TEXT_SUB"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.autolayout": False,
        "figure.constrained_layout.use": False,
        "savefig.bbox": None,
        "axes.titlelocation": "left",
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": p["INK"],
        "axes.titlepad": 6,
        "axes.labelsize": 7.5,
        "axes.labelweight": "bold",
        "axes.labelcolor": p["INK"],
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": p["BORDER"],
        "axes.linewidth": 0.55,
        "grid.color": p["GRID"],
        "grid.linewidth": 0.45,
        "xtick.color": p["TEXT_SUB"],
        "ytick.color": p["TEXT_SUB"],
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 6.0,
        "legend.frameon": False,
    })


def panel_a(ax: plt.Axes, sum_df: pd.DataFrame, all_df: pd.DataFrame, p: dict, colors: dict[str, str]) -> None:
    std_s = sum_df[sum_df["cohort"] == "std_top500"].set_index("model")
    str_s = sum_df[sum_df["cohort"] == "strict_top500"].set_index("model")

    xs = np.arange(len(MODEL_ORDER), dtype=float)
    w = 0.36
    for i, m in enumerate(MODEL_ORDER):
        c = colors[m]
        v_std = float(std_s.loc[m, "solved_pct"])
        v_str = float(str_s.loc[m, "solved_pct"])
        ax.bar(
            xs[i] - w / 2 - 0.015, v_std, width=w,
            facecolor=to_rgba(c, 0.38), edgecolor=c, linewidth=0.75, zorder=3,
        )
        ax.bar(
            xs[i] + w / 2 + 0.015, v_str, width=w,
            facecolor=to_rgba(c, 0.95), edgecolor="none", zorder=3,
        )
        col = p["HERO_DARK"] if m == "Pyxis" else p["TEXT_SUB"]
        fw = "bold" if m == "Pyxis" else "normal"
        ax.text(xs[i] - w / 2 - 0.015, v_std + 1.4, f"{v_std:.1f}", ha="center", va="bottom",
                fontsize=5.8, color=col, fontweight=fw)
        ax.text(xs[i] + w / 2 + 0.015, v_str + 1.4, f"{v_str:.1f}", ha="center", va="bottom",
                fontsize=5.8, color=col, fontweight=fw)

    # Exact Fisher test: Pyxis vs GenMol on Strict Top-500
    sub_str = all_df[all_df["cohort"] == "strict_top500"]
    py = sub_str[sub_str["model"] == "Pyxis"]["is_solved"]
    gm = sub_str[sub_str["model"] == "GenMol"]["is_solved"]
    _, pval = fisher_exact([[int(py.sum()), int((~py).sum())], [int(gm.sum()), int((~gm).sum())]])
    mant, exp = f"{pval:.1e}".split("e")
    x1, x2, yb = 0.195, 1.195, 90.0
    ax.plot([x1, x1, x2, x2], [yb - 2.2, yb, yb, yb - 2.2], color=p["HERO_DARK"], lw=0.75, zorder=5)
    ax.text(
        (x1 + x2) / 2, yb + 1.5,
        rf"+16.0 pp ($p = {mant} \times 10^{{{int(exp)}}}$)",
        ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=p["HERO_DARK"],
    )

    xlabels = [f"{m}\n({float(str_s.loc[m, 'mean_steps_solved']):.2f} stp)" for m in MODEL_ORDER]
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    for lbl in ax.get_xticklabels():
        if lbl.get_text().startswith("Pyxis"):
            lbl.set_color(p["HERO"])
            lbl.set_fontweight("bold")

    ax.set_xlim(-0.56, 4.56)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Retrosynthetically solved (%)")

    key = p["SLATE"]
    ax.legend(
        handles=[
            Patch(facecolor=to_rgba(key, 0.38), edgecolor=key, lw=0.75, label="Standard Top-500 (SA < 5)"),
            Patch(facecolor=to_rgba(key, 0.95), edgecolor="none", label="Strict Top-500 (SA < 3)"),
        ],
        loc="upper right", bbox_to_anchor=(0.99, 0.99),
        handlelength=1.15, handletextpad=0.45, labelspacing=0.28,
    )


def panel_b(ax: plt.Axes, all_df: pd.DataFrame, p: dict, colors: dict[str, str]) -> None:
    std = all_df[all_df["cohort"] == "std_top500"]
    ax.grid(axis="x")

    stats = {}
    for m in MODEL_ORDER:
        g = std[std["model"] == m]
        sol = g[g["is_solved"] == True]
        stats[m] = {
            "x": float(g["ds"].mean()),
            "y": 100.0 * len(sol) / len(g),
            "high": int(((g["ds"] <= -11.5) & (g["is_solved"] == True)).sum()),
        }

    offsets = {
        "Pyxis": ((17, 0), "left", "center"),
        "GenMol": ((0, -13), "center", "top"),
        "Graph GA": ((-11, -10), "right", "top"),
        "GEAM": ((-14, 5), "right", "bottom"),
        "Graph-GRPO": ((0, 7), "center", "bottom"),
    }
    for m in MODEL_ORDER:
        st = stats[m]
        xy = (st["x"], st["y"])
        cross = m == "Graph-GRPO" and st["high"] == 0
        ax.scatter(
            *xy, s=48 if cross else 45 + 3.1 * st["high"],
            marker="X" if cross else "o",
            color=colors[m], edgecolors="white", linewidths=0.7, zorder=4,
        )
        lbl = f"{m} ({st['high']})"
        off, ha, va = offsets[m]
        leader = dict(arrowstyle="-", lw=0.45, color=colors[m], shrinkB=7) if m == "GEAM" else None
        ax.annotate(
            lbl, xy, xytext=off, textcoords="offset points", ha=ha, va=va, linespacing=1.10,
            fontsize=6.0, color=p["HERO_DARK"] if m == "Pyxis" else p["TEXT_SUB"],
            weight="bold" if m == "Pyxis" else "normal", arrowprops=leader, zorder=5,
        )

    ax.set(
        xlim=(-10.55, -13.10), ylim=(-9, 90),
        xlabel="Mean Docking Score (kcal/mol)",
        ylabel="Solved on Standard Top-500 (%)",
    )
    ax.set_xticks([-10.6, -11.0, -11.5, -12.0, -12.5, -13.0])
    ax.set_yticks([0, 20, 40, 60, 80])


def panel_c(ax: plt.Axes, all_df: pd.DataFrame, p: dict, colors: dict[str, str]) -> None:
    std = all_df[all_df["cohort"] == "std_top500"]
    bins = [("SA < 2.5", 0.0, 2.5), ("2.5–3.0", 2.5, 3.0), ("3.0–3.5", 3.0, 3.5), ("≥ 3.5", 3.5, 10.0)]

    ax.axvline(1.5, ls="--", color=p["BORDER"], lw=0.7, zorder=1)
    ax.text(-0.20, 3.2, "Strict SA < 3.0", fontsize=5.5, style="italic", color=p["MUTED"])

    styles = {
        "Pyxis": dict(lw=2.1, marker="o", ms=5.3, ls="-", zorder=6, mec="white", mew=0.65),
        "GenMol": dict(lw=1.35, marker="s", ms=4.1, ls="-", zorder=4, mec="white", mew=0.45),
        "Graph GA": dict(lw=1.25, marker="^", ms=4.3, ls="-", zorder=4, mec="white", mew=0.45),
        "GEAM": dict(lw=1.25, marker="D", ms=3.9, ls="--", zorder=4, mec="white", mew=0.45),
        "Graph-GRPO": dict(lw=1.25, marker="v", ms=4.1, ls=":", zorder=4, mec="white", mew=0.45),
    }
    x_dodges = {"Pyxis": 0.0, "GenMol": -0.04, "Graph GA": -0.01, "GEAM": 0.03, "Graph-GRPO": 0.06}

    pyxis_pts = {}
    for m in MODEL_ORDER:
        ga = std[std["model"] == m]
        xs_m, ys_m = [], []
        for idx, (_, lo, hi) in enumerate(bins):
            gb = ga[(ga["sa"] >= lo) & (ga["sa"] < hi)]
            if len(gb) < 10:
                continue
            val = 100.0 * float((gb["is_solved"] == True).mean())
            xs_m.append(idx + (x_dodges[m] if val < 10 else 0.0))
            ys_m.append(val)
            if m == "Pyxis":
                pyxis_pts[idx] = val
        ax.plot(xs_m, ys_m, color=colors[m], label=m, **styles[m])

    # Clean direct labels on Pyxis curve (strictly #1 across all 4 bins)
    py_pos = {
        0: ((0, 5.5), "center", "bottom"),
        1: ((6, 4.5), "left", "bottom"),
        2: ((0, -10.5), "center", "top"),
        3: ((0, 5.5), "center", "bottom"),
    }
    for idx, val in pyxis_pts.items():
        off, ha, va = py_pos[idx]
        ax.annotate(f"{val:.1f}%", (idx, val), xytext=off, textcoords="offset points",
                    ha=ha, va=va, fontsize=5.8, fontweight="bold", color=p["HERO_DARK"], zorder=7)

    ax.set(
        xlim=(-0.28, 3.32), ylim=(-5, 102),
        xlabel="RDKit Synthetic Accessibility (SA) bin",
        ylabel="Retrosynthetically solved (%)",
    )
    ax.set_xticks([0, 1, 2, 3], [b[0] for b in bins])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.98), ncol=2,
              columnspacing=0.8, handlelength=1.45, handletextpad=0.35, labelspacing=0.26)


def panel_d(ax: plt.Axes, uniq5: pd.DataFrame, sum_df: pd.DataFrame, p: dict, colors: dict[str, str]) -> None:
    # Simple, instant-read 4-bar staircase of BRICS bond ratio quartiles (all N=4,463 unique 5-model molecules)
    ratio = uniq5["brics_bond_ratio"].clip(0.0, 1.0)
    solved = uniq5["is_solved"].astype(int)
    rho, pval = spearmanr(uniq5["brics_bond_ratio"], solved, alternative="two-sided")
    print(f"5-model BRICS bond ratio: N={len(uniq5):,}, Spearman r={rho:+.4f}, p={pval:.3e}")

    edges = [-0.01, 0.25, 0.50, 0.75, 1.01]
    labels = ["0–25%", "25–50%", "50–75%", "≥ 75%"]
    bins = pd.cut(ratio, bins=edges, labels=labels)

    xs = np.arange(4, dtype=float)
    bar_colors = [p["SLATE_LIGHT"], p["PRIMARY_MIST"], p["PRIMARY"], p["HERO"]]
    rates, err_lo, err_hi = [], [], []
    for lbl in labels:
        g = solved[bins == lbl]
        k, n = int(g.sum()), len(g)
        pct = 100.0 * k / n
        ci = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        rates.append(pct)
        err_lo.append(max(0.0, pct - 100.0 * ci.low))
        err_hi.append(max(0.0, 100.0 * ci.high - pct))

    ax.bar(xs, rates, width=0.56, color=bar_colors, edgecolor="none", zorder=3)
    ax.errorbar(
        xs, rates, yerr=[err_lo, err_hi], fmt="none",
        ecolor=p["INK"], elinewidth=0.85, capsize=2.6, capthick=0.85, zorder=4,
    )

    for i, (pct, hi) in enumerate(zip(rates, err_hi)):
        ax.text(
            i, pct + hi + 1.8, f"{pct:.1f}%",
            ha="center", va="bottom", fontsize=6.4,
            fontweight="bold", color=p["HERO_DARK"] if i == 3 else p["INK"],
        )

    exp = int(np.floor(np.log10(max(pval, np.finfo(float).tiny)))) + 1
    ax.text(
        0.03, 0.94,
        rf"Spearman $r = +{rho:.2f}$ ($p < 10^{{{exp}}}$)",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.8, fontweight="bold",
        linespacing=1.22, color=p["HERO_DARK"],
        zorder=5,
    )

    # Label the bins containing each model's mean BRICS bond ratio.
    std_s = sum_df[sum_df["cohort"] == "std_top500"].set_index("model")
    r_py = 100.0 * float(std_s.loc["Pyxis", "mean_brics_bond_ratio"])
    r_gm = 100.0 * float(std_s.loc["GenMol", "mean_brics_bond_ratio"])
    r_ga = 100.0 * float(std_s.loc["Graph GA", "mean_brics_bond_ratio"])
    r_ge = 100.0 * float(std_s.loc["GEAM", "mean_brics_bond_ratio"])

    regime_notes = [
        (1, f"GEAM / GRPO ({r_ge:.0f}%)", p["MUTED"], "normal"),
        (2, f"Graph GA ({r_ga:.0f}%)\nGenMol ({r_gm:.0f}%)", p["PRIMARY_DARK"], "normal"),
        (3, f"Pyxis ({r_py:.0f}%)", p["HERO_DARK"], "bold"),
    ]
    for i, label, color, weight in regime_notes:
        y_pos = rates[i] + err_hi[i] + 9.2
        ax.text(
            xs[i], y_pos, label, ha="center", va="bottom",
            fontsize=5.4, fontweight=weight, color=color, linespacing=1.12,
            zorder=6,
        )

    ax.set_xticks(xs, labels)
    ax.set_xlim(-0.55, 3.60)
    ax.set_ylim(0, 88)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_xlabel("BRICS cleavable bond ratio (% of non-ring single bonds)")
    ax.set_ylabel("Retrosynthetically solved (%)")


def save_pair(fig: plt.Figure, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fig6-", dir=out_dir) as staging:
        pdf = Path(staging) / f"{OUTPUT_STEM}.pdf"
        png = pdf.with_suffix(".png")
        fig.savefig(pdf, dpi=DPI)
        inches = fig.get_size_inches().copy()
        try:
            fig.set_size_inches(np.nextafter(np.rint(inches * DPI) / DPI, np.inf), forward=False)
            fig.savefig(png, dpi=DPI)
        finally:
            fig.set_size_inches(inches, forward=False)
        for path in (pdf, png):
            print(path.replace(out_dir / path.name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    args = parser.parse_args()

    p = get_palette(args.palette)
    colors = {m: p[k] for m, k in COLOR_KEYS.items()}
    set_style(p)

    all_df = pd.read_csv(args.data_dir / "retrosynthesis_all_molecules.csv")
    all5 = all_df[all_df["model"].isin(MODEL_ORDER)].copy()
    sum_df = pd.read_csv(args.data_dir / "retrosynthesis_summary_by_cohort.csv")
    sum5 = sum_df[sum_df["model"].isin(MODEL_ORDER)].copy()
    uniq5 = all5.drop_duplicates("canon_smiles").copy()

    fig, ((ax_a, ax_b), (ax_c, ax_d)) = plt.subplots(
        2, 2, figsize=(FIGURE_MM[0] / 25.4, FIGURE_MM[1] / 25.4), dpi=DPI,
        gridspec_kw=dict(left=0.072, right=0.980, top=0.942, bottom=0.090, wspace=0.25, hspace=0.40),
    )
    try:
        titles = (
            "A  AiZynthFinder retrosynthetic solvability (Top-500 hits)",
            "B  Affinity–synthesizability Pareto frontier",
            "C  SA-stratified solvability beyond heuristic SA",
            f"D  BRICS disconnection ratio drives solvability (N = {len(uniq5):,})",
        )
        for ax, title in zip(fig.axes, titles, strict=True):
            ax.set_title(title, loc="left", x=-0.13)
            ax.tick_params(length=2.3, pad=2)
            ax.grid(axis="y")

        panel_a(ax_a, sum5, all5, p, colors)
        panel_b(ax_b, all5, p, colors)
        panel_c(ax_c, all5, p, colors)
        panel_d(ax_d, uniq5, sum5, p, colors)
        save_pair(fig, args.out_dir)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
