"""Render Pyxis Fig. 3 from the historical controls and fresh scheduling experiment."""

import argparse
import os
import json
from pathlib import Path

if __package__:
    from . import ablation_stages as stage
else:
    import ablation_stages as stage
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

if __package__:
    from figures._helpers import fig3_base as reference
else:
    from _helpers import fig3_base as reference
if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette


ROOT = Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
DATA = ROOT / "v2_phase1_audit_20261222/ablation_v2/ablation_3seed_metrics_v2.json"
EXTRA = stage.EXTRA
STEM = "Fig3_pyxis_ablation_study"
FIGURE_MM = (180.0, 146.0)
DPI = 600
DEFAULT_PALETTE = "S1_B1_coral_cobalt"

FULL = "part1_v23_feasible_gated"
EQ_BASE = "ablation_v23_eq_wo_gate"
EQ_COUPLED = "ablation_v23_eq_coupled"
SM_BASE = "sm_wo_gate"
SM_GATED = "sm_gated"
NO_LORA = "ablation_v23_no_lora"
REFRESH = "ablation_static_prefix"
V1 = "baseline_v1"
PARETO = "ablation_no_pareto"
NO_EPS = "ablation_no_epsilon"
NO_MW = "part1_delayed_surrogate"

NAMES = {
    FULL: "Pyxis", SM_GATED: "SMILES + Gate", NO_EPS: "w/o ε-Explore",
    NO_LORA: "w/o Target LoRA", EQ_COUPLED: "Coupled",
    EQ_BASE: "w/o Gate", SM_BASE: "SMILES w/o Gate",
    NO_MW: "w/o Compact-MW", REFRESH: "w/o Refresh",
    V1: "Vanilla MCTS", PARETO: "w/o Pareto",
}
MAIN_ARMS = tuple(NAMES)
HIT = "strict_hit_ratio_pct"
DEPTH = "ds_top5pct_strict_qual"
TITLES = (
    "a  Ablation overview: strict hit, docking score & scaffolds",
    "b  Docking pass vs. feasibility decoupling",
    "c  Clean 2×2: schedule × leaf gate",
    "d  Branch recovery & docking trade-off",
    "e  2×2 factorial: BRICS × leaf gate",
)


def configure(palette):
    reference.apply_palette(palette)
    reference.set_style()
    mpl.rcParams.update({
        "font.family": "Arial", "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.grid": False, "savefig.facecolor": "white", "savefig.transparent": False,
        "axes.labelsize": 6.3, "axes.labelpad": 1.5,
        "xtick.labelsize": 5.7, "ytick.labelsize": 5.7,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
    })
    return get_palette(palette)


def metric_sd(data, arm, key):
    table = data.get("five_target_sds") or {}
    return reference.positive_sd((table.get(arm) or {}).get(key, (table.get(key) or {}).get(arm)))


def errors(p):
    return dict(ecolor=p["INK"], elinewidth=0.65, capthick=0.65, capsize=1.6)


def overview(fig, cell, data, arms, p):
    sub = cell.subgridspec(1, 3, wspace=0.20, width_ratios=[1, 1.14, 1])
    means = data["five_target_means"]
    axes = []
    for i, (key, title, limits, fmt) in enumerate((
        (HIT, "Strict hit (%)", (0, 27), "{:.1f}%"),
        (DEPTH, "Top-5% strict DS (kcal/mol)", (-9.45, -10.95), "{:.2f}"),
        ("strict_hit_scaffolds", "Strict scaffolds", (0, 520), "{:.0f}"),
    )):
        ax = fig.add_subplot(sub[i], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.set(xlim=limits, ylim=(len(arms) - 0.4, -0.6))
        ax.set_xlabel(title, fontsize=5.6 if i == 1 else 6.3)
        if i == 1:
            ax.set_xticks([-9.6, -10.2, -10.8])
        ax.tick_params(axis="y", length=0, labelleft=i == 0, labelsize=5.6)
        for y, arm in enumerate(arms):
            if i == 2:
                value = data[key][arm]
                sd = reference.positive_sd((data.get(key + "_sd") or {}).get(arm))
                sd = sd or metric_sd(data, arm, key) or metric_sd(data, arm, key + "_sd")
            else:
                value = means[arm][key]
                sd = metric_sd(data, arm, key)
            color = p["PRIMARY" if means[arm][HIT] >= 9.5 else "PRIMARY_MIST"]
            if arm == FULL:
                color = p["HERO"]
            if value is None:
                ax.text(limits[0], y, "n/a", va="center", fontsize=5.5)
                continue
            ax.barh(y, value - limits[0], left=limits[0], height=0.64, color=color,
                    edgecolor="none", xerr=sd or None, error_kw=errors(p))
            tip = value + (-sd if i == 1 else sd)
            ax.annotate(fmt.format(value).replace("-", "−"), (tip, y),
                        xytext=(1.5, 0), textcoords="offset points", va="center",
                        fontsize=5.5, color=color if arm == FULL else p["TEXT_SUB"],
                        weight="bold" if arm == FULL else "normal")
    axes[0].set_yticks(range(len(arms)), [NAMES[a] for a in arms])
    reference.highlight_pyxis(axes[0].get_yticklabels())
    return axes


def signed(value, decimals=1):
    return f"{value:+.{decimals}f}".replace("-", "−")


def slopes(fig, cell, panels, names, p):
    """Use identical encodings for schedule and representation comparisons."""
    sub = cell.subgridspec(1, 2, wspace=0.58)
    axes = [fig.add_subplot(sub[i]) for i in range(2)]
    for ax, (label, limits, ticks, hero, control) in zip(axes, panels):
        ax.set(xlim=(-0.35, 1.58), ylim=limits, yticks=ticks)
        ax.set_ylabel(label, fontsize=5.8, labelpad=1)
        ax.set_xticks([0, 1], ["w/o Gate", "+ Gate"], fontsize=5.1)
        ax.tick_params(axis="y", labelsize=5.2, pad=1)
        series = label == "Butina series"
        for top, values, name in ((True, hero, names[0]), (False, control, names[1])):
            color = p["HERO" if top else "PRIMARY"]
            xs = [-0.038, 0.962] if top else [0.038, 1.038]
            ax.plot(xs, values, color=color, ls="-" if top else "--",
                    lw=1.35 if top else 1.25, marker="o", ms=4.5,
                    mec=color, mfc=color if top else "white",
                    mew=0.80, label=name, zorder=4 if top else 3)
            delta = values[1] - values[0]
            above = top != series
            offset = (0, 5) if above else (1, -6)
            if not above and values[1] > values[0]:
                offset = (3, -32 if not series else -17)
            ax.annotate(signed(delta) + ("" if series else " pp"), (xs[1], values[1]),
                        xytext=offset, textcoords="offset points", ha="center",
                        va="bottom" if above else "top", fontsize=5.3,
                        color=color, weight="bold" if top else "normal")
    legend = axes[0].legend(loc="upper left", fontsize=5.1, handlelength=2.1, markerscale=0.85,
                            borderpad=0, handletextpad=0.4, labelspacing=0.4)
    legend.get_lines()[1].set_dashes([1.3, 1.0])
    return axes


def scheduling(fig, cell, results, p):
    means = results.fresh
    panels = []
    for key, label, limits, ticks in (
        (stage.STRICT, "Strict hit (%)", (4.5, 22), [5, 10, 15, 20]),
        (stage.SERIES, "Butina series", (20, 168), [30, 60, 90, 120, 150]),
    ):
        prog = means.loc[["A10", "A11"], key].to_numpy()
        full = means.loc[["A00", "A01"], key].to_numpy()
        panels.append((label, limits, ticks, prog, full))
    return slopes(fig, cell, panels, ("Delayed λ", "Full λ = 1"), p)


def factorial(fig, cell, data, p):
    rows = data["affinity_feasibility_decomp"]
    brics, smiles = (EQ_BASE, FULL), (SM_BASE, SM_GATED)
    def hit(pair):
        return [data["five_target_means"][a][HIT] for a in pair]

    def aff(pair):
        return [rows[a]["aff_pct"] for a in pair]

    panels = [
        ("Strict hit (%)", (8, 21.5), [10, 12, 14, 16, 18, 20], hit(brics), hit(smiles)),
        ("Docking pass (%)", (31.5, 52.5), [35, 40, 45, 50], aff(brics), aff(smiles)),
    ]
    return slopes(fig, cell, panels, ("BRICS", "SMILES"), p)


def preservation(fig, cell, results, p):
    sub = cell.subgridspec(1, 2, width_ratios=[1.02, 1.08], wspace=0.44)
    left, right = (fig.add_subplot(sub[i]) for i in range(2))
    for ax, title in ((left, "Shallow branch recovery"), (right, "Delayed − Full (gated)")):
        ax.set_title(title, fontsize=5.7, loc="center", pad=4)
        ax.tick_params(labelsize=5.2, pad=1)
    x = np.arange(3)
    a01, a11 = results.fresh.loc[["A01", "A11"], stage.BRANCH].to_numpy()
    for values, offset, name, color in ((a01, -0.18, "A01", "PRIMARY"), (a11, 0.18, "A11", "HERO")):
        left.bar(x + offset, values, width=0.33, color=p[color], edgecolor="none",
                 label="Full + Gate" if name == "A01" else "Delayed + Gate")
        for pos, value in zip(x + offset, values):
            left.annotate(f"{value:.1f}", (pos, value), xytext=(0 if name == "A11" else -1.2, 1.5),
                          textcoords="offset points", va="bottom", ha="center", fontsize=5.0,
                          color=p["HERO_DARK" if name == "A11" else "PRIMARY_DARK"])
    for pos, value, fold in zip(x + 0.18, a11, a11 / a01):
        left.annotate(f"{fold:.1f}×", (pos, value), xytext=(0, 9.5),
                      textcoords="offset points", va="bottom", ha="center", fontsize=5.6,
                      color=p["HERO_DARK"], weight="bold")
    left.set(ylim=(0, 25.5), xlim=(-0.56, 2.58), yticks=range(0, 26, 5))
    left.set_ylabel("Branch rate (%)", fontsize=5.8, labelpad=1)
    left.set_xticks(x, ["d=2\nrevisit", "d=1\nrecov.", "d=2\nrecov."])
    left.legend(loc="upper right", fontsize=4.7, borderpad=0, handlelength=0.9, ncol=1,
                handletextpad=0.5, labelspacing=0.4)
    right.set(xlim=(-0.8, 8.2), ylim=(-65, 8), xticks=[0, 2, 4, 6, 8],
              yticks=[-60, -40, -20, 0])
    right.set_xlabel("Δ Docking pass (pp)", fontsize=5.8, labelpad=1)
    right.set_ylabel("Δ Butina series", fontsize=5.8, labelpad=1)
    right.fill_between([0, 8.2], -65, 0, color=p["HERO_BG"], alpha=0.55, lw=0)
    for line in (right.axvline, right.axhline):
        line(0, ls="--", lw=0.6, color=p["SLATE"], zorder=1)
    positions = {"parp1": (0, 7), "fa7": (5, 0), "5ht1b": (5, 0),
                 "braf": (5, 0), "jak2": (-5, 0), "grand": (0, -8)}
    for name, (dx, dy) in positions.items():
        xy = results.contrast.loc[[stage.DOCK, stage.SERIES], name + "_mean"].to_numpy()
        mean = name == "grand"
        right.scatter(*xy, marker="*" if mean else "o", s=62 if mean else 20,
                      c=p["HERO" if mean else "PRIMARY"], zorder=3, ec="white", lw=0.65)
        right.annotate("Mean" if mean else name.upper(), xy, xytext=(dx, dy),
                       textcoords="offset points", va="center", fontsize=5.2,
                       ha="left" if dx > 0 else "right" if dx < 0 else "center",
                       color=p["HERO_DARK" if mean else "PRIMARY_DARK"],
                       weight="bold" if mean else "normal")
    return left, right


def decoupling(ax, data, results, p):
    history = results.history.loc["A01"]
    rows = dict(data["affinity_feasibility_decomp"])
    rows["A01"] = dict(feas_pct=history[stage.FEAS], aff_pct=history[stage.DOCK],
                       strict_pct=history[stage.STRICT])
    labels = {**NAMES, "A01": "Full + Gate"}
    ax.set(xlim=(9, 74), ylim=(23, 66), xlabel="Strict feasibility (%)", ylabel="Docking pass (%)")
    colors = {FULL: p["HERO"], EQ_BASE: p["PRIMARY"], SM_GATED: p["PRIMARY"],
              EQ_COUPLED: p["WARN"], NO_LORA: p["TEAL"], "A01": p["PRIMARY"]}
    points, radii = {}, {}
    for arm in labels:
        row = rows[arm]
        xy = points[arm] = (row["feas_pct"], row["aff_pct"])
        area = 18 + 2.2 * row["strict_pct"]
        r = radii[arm] = np.sqrt(area) / 2 + (3 if arm == FULL else 0.4)
        if arm == FULL:
            ax.scatter(*xy, s=4*r*r, color=p["HERO"], alpha=0.17, linewidth=0, zorder=3)
        if arm == "A01":
            ax.scatter(*xy, s=area + 19, fc="white", ec=p["PRIMARY"], lw=0.9, zorder=4)
            radii[arm] += 0.9
            area *= 0.68
        ax.scatter(*xy, s=area, color=colors.get(arm, p["SLATE_LIGHT"]),
                   edgecolor=p["WARN_DARK"] if arm == EQ_COUPLED else "white",
                   linewidth=0.6, zorder=5 if arm in colors else 4)
    for start, end, color, lw, ls in (
        (EQ_BASE, FULL, "HERO", 1.15, "-"), (EQ_BASE, EQ_COUPLED, "WARN", 0.95, "--"),
        (SM_BASE, SM_GATED, "PRIMARY", 0.95, "--"),
        ("A01", FULL, "SLATE", 0.85, "--"),
    ):
        ax.annotate("", points[end], xytext=points[start], zorder=2.5,
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=7, color=p[color],
                                    lw=lw, ls=ls, shrinkA=radii[start]+1, shrinkB=radii[end]+1))
    positions = {
        "A01": ((73, 44.5), "right"),
        PARETO: ((21, 63.5), "left"),
        NO_MW: ((28, 58.7), "left"),
        V1: ((10.5, 48.0), "left"),
        EQ_BASE: ((31.5, 51.5), "center"),
        NO_EPS: ((43.5, 53.0), "center"),
        SM_BASE: ((10.5, 43.8), "left"),
        REFRESH: ((18.5, 34.0), "center"),
        EQ_COUPLED: ((39.0, 32.5), "center"),
        FULL: ((55, 51), "center"),
        SM_GATED: ((59, 32.5), "center"),
        NO_LORA: ((47.0, 26.8), "right"),
    }
    for arm, (position, ha) in positions.items():
        label_color = p["WARN_DARK"] if arm == EQ_COUPLED else colors.get(arm, p["TEXT_SUB"])
        ax.annotate(labels[arm], xy=points[arm], xytext=position, textcoords="data",
                    ha=ha, va="center", fontsize=5.4, color=label_color, zorder=6,
                    weight="bold" if arm == FULL else "normal",
                    arrowprops=dict(arrowstyle="-", lw=0.55, color=label_color, alpha=0.80,
                                    shrinkA=1, shrinkB=radii[arm]))


def sweep(ax, data, p):
    ks = (1, 2, 4, 6, 8, 10, 12)
    rows = [data["k_sweep"][str(k)] for k in ks]
    twin = ax.twinx()
    ax.axvline(12, ls="--", color=p["HERO_LIGHT"], lw=0.8)
    ax.set(xticks=ks, xlim=(0.5, 12.6), xlabel="Free completions per leaf (K)")
    for axis, key, label, color, alpha, style in (
        (ax, "tier1_capture_pct", "Strict-feasible capture (%)", p["HERO"], 0.14,
         dict(lw=1.25, marker="o", ms=3.6, mec="white", mew=0.55)),
        (twin, "mean_qed", "Mean selected QED", p["POSITIVE"], 0.12,
         dict(lw=1.15, ls="--", marker="s", ms=3.4, mfc="white", mec=p["POSITIVE"], mew=0.9)),
    ):
        y = np.array([r[key] for r in rows])
        sd = np.array([reference.positive_sd(r.get(key + "_sd")) for r in rows])
        axis.fill_between(ks, y-sd, y+sd, color=color, alpha=alpha, linewidth=0)
        axis.plot(ks, y, color=color, **style)
        axis.set_ylabel(label, color=color, labelpad=1)
        axis.tick_params(axis="y", colors=color, pad=1)
        axis.margins(y=0.10)
    twin.spines["left"].set_visible(False)
    twin.spines["bottom"].set_visible(False)
    twin.spines["right"].set_visible(True)
    return ax, twin


def traps(fig, cell, data):
    sub = cell.subgridspec(1, 2, wspace=0.67)
    axes = [fig.add_subplot(sub[i]) for i in range(2)]
    trap = data["trap_interception"]
    reference.paired_distribution(axes[0], trap["qed"]["pairs"], 0.70, (0.05, 1.04), "QED")
    reference.paired_distribution(axes[1], trap["mw"]["pairs"], 500, (160, 750), "MW (Da)")
    # Keep the original MW window. Clip the long violin tail in data space
    # as well as on canvas, so the PDF path stays inside its panel.
    for body in axes[1].collections:
        if isinstance(body, mpl.collections.PolyCollection):
            body.set_verts([path.clip_to_bbox(axes[1].viewLim).vertices for path in body.get_paths()])
    for ax in axes:
        ax.set_xlim(-0.62, 1.62)
        ax.set_xticks([0, 1], ["Trap", "Selected"], fontsize=5.3, ha="center")
        ax.get_xticklabels()[0].set_ha("right")
        ax.tick_params(axis="y", labelsize=5.1, pad=1)
        ax.yaxis.label.set_size(5.8)
        ax.yaxis.labelpad = 1
    return axes


def heatmap(fig, cell, data, p):
    # Reserve space for the colorbar tick labels and axis label.
    ax = fig.add_subplot(cell.subgridspec(1, 2, width_ratios=[1, 0.12], wspace=0)[0])
    arms = (FULL, EQ_BASE, EQ_COUPLED, REFRESH)
    hits = np.array([data["chunk_strict_pct"][a] for a in arms])
    mw = np.array([data["chunk_mw"][a] for a in arms])
    if hits.shape != (4, 10) or mw.shape != hits.shape:
        raise ValueError("Expected ten hit rates and molecular weights for each heatmap arm")
    mesh = ax.pcolormesh(hits, cmap=reference.ROSE_CMAP, vmin=0, vmax=28,
                         shading="flat", edgecolors="white", linewidth=0.8)
    ax.set(ylim=(4, 0), xlabel="Chunk (300 molecules/chunk)")
    ax.set_xticks(np.arange(10) + 0.5, range(1, 11))
    ax.set_yticks(np.arange(4) + 0.5, [NAMES[a] for a in arms], fontsize=5.6,
                  rotation=35, ha="right", va="center")
    ax.get_yticklabels()[0].set(weight="bold", color=p["HERO"])
    ax.tick_params(length=0)
    for (i, j), hit in np.ndenumerate(hits):
        style = dict(ha="center", va="center", fontsize=5.0, color="white" if hit >= 22 else p["INK"])
        ax.text(j+0.5, i+0.34, f"{hit:.1f}", weight="bold", **style)
        ax.text(j+0.5, i+0.66, f"{mw[i, j]:.0f}", **style)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.028, pad=0.018, ticks=[0, 7, 14, 21, 28])
    bar.set_label("Strict hit (%)", labelpad=1)
    bar.solids.set_rasterized(False)
    bar.solids.set(edgecolor="face", linewidth=0.15)
    bar.outline.set(edgecolor=p["BORDER"], linewidth=0.55)
    return ax, bar.ax


def align_titles(fig, rows):
    for ax in fig.axes:
        ax.grid(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    titles = iter(TITLES)
    for row in rows:
        boxes = [[ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
                  for ax in group] for group in row]
        baseline = max(box.y1 for group in boxes for box in group) + 0.012
        for group in row:
            fig.text(stage.title_left(group[0], renderer), baseline, next(titles), ha="left", va="baseline",
                     fontsize=8.0, weight="bold", color=reference.INK)


def save_figures(data, out_dir, extra_out_dir, palette):
    p = configure(palette)
    arms = sorted(MAIN_ARMS, key=lambda a: data["five_target_means"][a][HIT], reverse=True)
    fig = plt.figure(figsize=np.asarray(FIGURE_MM) / 25.4, dpi=360, facecolor="white")
    outer = GridSpec(2, 1, figure=fig, height_ratios=[1.18, 1.05],
                     hspace=0.35, top=0.945, bottom=0.068)

    def row(index, ratios, space, left=0.095):
        band = outer[index].get_position(fig)
        return GridSpec(1, len(ratios), figure=fig, left=left, right=0.980, top=band.y1,
                        bottom=band.y0, width_ratios=ratios, wspace=space)

    try:
        results = stage.load_results()
        first = row(0, [1.62, 1.06], 0.205, left=0.112)
        second = row(1, [1.02, 1.18, 0.98], 0.245, left=0.062)
        a = overview(fig, first[0], data, arms, p)
        b = fig.add_subplot(first[1])
        decoupling(b, data, results, p)
        c = scheduling(fig, second[0], results, p)
        d = preservation(fig, second[1], results, p)
        e = factorial(fig, second[2], data, p)
        align_titles(fig, ((a, (b,)), (c, d, e)))
        out_dir.mkdir(parents=True, exist_ok=True)
        stage.check_layout(fig, {"a": a, "ab": [a[-1], b], "c": c, "d": d, "e": e}, out_dir, STEM,
                           {"a": "Additional space for the binding energy scale.",
                            "ab": "Overview column beside the larger phase map.",
                            "d": "Extra width for target labels on the scatter."})
        # Shared exporter retains the physical PDF size and rounds Agg pixels.
        if reference.DPI != DPI:
            raise ValueError("The shared Pyxis exporter must use 600 dpi")
        reference._save_figure_pair(fig, out_dir, STEM)
    finally:
        plt.close(fig)
    stage.mirror_pair(out_dir, extra_out_dir, STEM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-json", type=Path, default=DATA)
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("PYXIS_OUT_DIR", "./outputs/figures")))
    parser.add_argument("--extra-out-dir", default=EXTRA, help="Secondary directory (empty to skip)")
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    args = parser.parse_args()
    data = json.loads(args.data_json.read_text(encoding="utf-8-sig"))
    save_figures(data, args.out_dir, Path(args.extra_out_dir) if args.extra_out_dir else None,
                 args.palette)
    print("PYXIS_STYLE_FIG3_V2_OK")


if __name__ == "__main__":
    main()
