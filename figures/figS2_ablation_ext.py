"""Plot historical ablations, fresh factorial means and per-target recovery in Fig. S2."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import ablation_stages as stage
else:
    import ablation_stages as stage
import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure

if __package__:
    from . import fig3_ablation as fig3
else:
    import fig3_ablation as fig3
if __package__:
    from figures._helpers import fig3_base as reference
else:
    from _helpers import fig3_base as reference
if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette


FIGSIZE = (180.0 / 25.4, 218.0 / 25.4)
PNG_DPI = 600
OUTPUT_STEM = "FigS2_pyxis_ablation_extended"
PYXIS = "part1_v23_feasible_gated"
COUPLED = "part1_v22_pareto_compact_div"

NO_GATE = "part1_v21_compact_mw"
EQ_GATELESS = "ablation_v23_eq_wo_gate"
EQ_COUPLED = "ablation_v23_eq_coupled"

NAMES = {
    PYXIS: "Pyxis",
    "sm_gated": "SMILES + Gate",
    NO_GATE: "w/o Gate (K=1)",
    "ablation_no_epsilon": "w/o ε-Explore",
    "ablation_v23_no_lora": "w/o Target LoRA",
    EQ_COUPLED: "Coupled (K=12)",
    EQ_GATELESS: "w/o Gate (K=12)",
    "sm_wo_gate": "SMILES w/o Gate",
    COUPLED: "Coupled (K=1)",
    "part1_delayed_surrogate": "w/o Compact-MW",
    "ablation_static_prefix": "w/o Refresh",
    "baseline_v1": "Vanilla MCTS",
    "ablation_no_pareto": "w/o Pareto",
    "ablation_no_lora": "w/o Target LoRA",
}
CURVE_STYLES = {
    PYXIS: ("HERO", 1.30, "-", "o"),
    EQ_COUPLED: ("WARN", 1.00, "--", "^"),
    EQ_GATELESS: ("TEAL", 1.00, "-.", "D"),
    "ablation_static_prefix": ("POSITIVE", 1.00, ":", "v"),
}
CHUNK_ARMS = (PYXIS, EQ_GATELESS, EQ_COUPLED, "ablation_static_prefix")
LEGACY_ARMS = {EQ_GATELESS: NO_GATE, EQ_COUPLED: COUPLED}


def available_arms(requested, *series):
    for slot in requested:
        for arm in (slot, LEGACY_ARMS.get(slot)):
            if arm is not None and all(arm in values for values in series):
                yield slot, arm
                break


def curve_style(slot, arm, p):
    key, width, style, marker = CURVE_STYLES[slot]
    hero = arm == PYXIS
    return dict(color=p[key], lw=width, ls=style, marker=marker,
                ms=2.8, mew=0.55,
                mfc=p[key] if hero else "white", mec="white" if hero else p[key],
                label=NAMES[arm], zorder=5 if hero else 2)


def figure_style(p):
    return {
        "font.family": "Arial", "svg.fonttype": "none", "font.size": 6.0,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.sf": "Arial",
        "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "text.usetex": False, "pdf.fonttype": 42, "pdf.use14corefonts": False,
        "text.color": p["INK"], "axes.labelcolor": p["INK"],
        "axes.labelsize": 7.0, "axes.labelweight": "bold", "axes.labelpad": 2.5,
        "axes.edgecolor": p["BORDER"], "axes.linewidth": 0.55,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "xtick.color": p["TEXT_SUB"], "ytick.color": p["TEXT_SUB"],
        "xtick.labelsize": 6.0, "ytick.labelsize": 6.0,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "axes.grid": False,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "savefig.facecolor": "white", "savefig.bbox": None,
    }


def luminance(color):
    rgb = np.array(to_rgb(color))
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ [0.2126, 0.7152, 0.0722]


def plot_heatmap(fig, ax, data, p):
    arms, targets = data["arm_order"], data["targets"]
    hits = data["per_target_strict_hit"]
    values = np.array([[hits[arm][target] for target in targets] for arm in arms])
    cmap = LinearSegmentedColormap.from_list("pyxis_s2", list(p["HEATMAP_STOPS"]))
    mesh = ax.pcolormesh(values, cmap=cmap, vmin=0, vmax=34, shading="flat",
                         edgecolors="white", linewidth=0.6, rasterized=False)
    best = values.max(axis=0)
    ink = luminance(p["INK"])
    for (row, col), v in np.ndenumerate(values):
        background = luminance(cmap(mesh.norm(v)))
        white_contrast = 1.05 / (background + 0.05)
        ink_contrast = (background + 0.05) / (ink + 0.05)
        ax.text(col + 0.5, row + 0.5, f"{v:.1f}", ha="center", va="center",
                fontsize=5.6, color="white" if white_contrast > ink_contrast else p["INK"],
                fontweight="bold" if arms[row] == PYXIS or v == best[col] else "normal")

    ax.set_ylim(len(arms), 0)
    ax.set_xticks(np.arange(len(targets)) + 0.5, [t.upper() for t in targets])
    ax.set_yticks(np.arange(len(arms)) + 0.5, [NAMES[arm] for arm in arms])
    ax.tick_params(axis="y", length=0, labelsize=5.5)
    ax.get_yticklabels()[arms.index(PYXIS)].set(color=p["HERO"], fontweight="bold")
    ax.set_xlabel("Target")
    cbar = fig.colorbar(mesh, ax=ax, orientation="vertical", fraction=0.042,
                        pad=0.025, shrink=0.88)
    cbar.set_label("Strict hit (%)", fontsize=6.5, fontweight="bold", labelpad=2)
    cbar.ax.tick_params(labelsize=5.5, length=2, pad=1.5)
    cbar.solids.set_rasterized(False)
    cbar.solids.set(edgecolor="face", linewidth=0.15)


def plot_tiers(ax, data, p):
    targets = [*data["targets"], "global"]
    rows = [data["tier_breakdown"][target] for target in targets]
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    tiers = (
        ("Strict", "HERO", 0.90, "white"),
        ("Standard", "PRIMARY", 0.80, "white"),
        ("Fallback", "SLATE_LIGHT", 0.85, p["INK"]),
    )
    for tier, (label, key, alpha, text_color) in enumerate(tiers, start=1):
        shares = np.array([row[f"t{tier}_pct"] for row in rows], dtype=float)
        ax.barh(y, shares, left=left, height=0.62, color=p[key], alpha=alpha,
                edgecolor="none", label=label)
        for i, pct in enumerate(shares):
            if pct >= 9.0:
                ax.text(left[i] + pct / 2, i, f"{pct:.0f}%", ha="center", va="center",
                        fontsize=5.4, color=text_color)
        left += shares

    for i, (target, row) in enumerate(zip(targets, rows)):
        is_global = target == "global"
        purity = row["t1_strict_pct"]
        ax.text(125, i, f"{purity:.1f}%" if purity is not None else "n/a", ha="right", va="center",
                fontsize=5.6, color=p["INK"] if is_global else p["TEXT_SUB"],
                fontweight="bold" if is_global else "normal")
    ax.set(xlim=(0, 126), ylim=(len(rows) - 0.5, -0.5), xlabel="Leaf-gate share (%)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_yticks(y, [t.upper() for t in targets])
    ax.tick_params(axis="y", length=0)
    ax.get_yticklabels()[-1].set(color=p["INK"], fontweight="bold")
    ax.text(125, 1.015, "Strict hit", transform=ax.get_xaxis_transform(), ha="right",
            va="bottom", fontsize=5.6, fontweight="bold", color=p["MUTED"])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=3, fontsize=5.6,
              borderaxespad=0, borderpad=0, handlelength=1.2, handletextpad=0.4,
              columnspacing=1.0)


def plot_chunks(axes, data, p):
    chunks = range(1, 11)
    arms = list(available_arms(CHUNK_ARMS, data["chunk_qed"], data["chunk_sa"]))
    for ax, field, label in zip(axes, ("chunk_qed", "chunk_sa"), ("Mean QED", "Mean SA")):
        for slot, arm in arms:
            style = curve_style(slot, arm, p)
            ax.plot(chunks, data[field][arm], **style)
            sd = data.get(field + "_sd", {}).get(arm)
            if sd is not None:
                mean = np.asarray(data[field][arm])
                ax.fill_between(chunks, mean - sd, mean + sd, color=style["color"], alpha=0.12, linewidth=0)
        ax.set(xlim=(0.75, 10.25), xlabel="Chunk (300 molecules/chunk)", ylabel=label)
        ax.set_xticks(chunks)
        lo, hi = (0.53, 0.731) if field == "chunk_qed" else (2.18, 2.59)
        if field + "_sd" in data:
            lower_band, upper_band = ax.get_ylim()
            lo, hi = min(lo, lower_band), max(hi, upper_band)
        ax.set_ylim(lo, hi)

    qed, sa = axes
    qed.set_yticks([0.55, 0.60, 0.65, 0.70])
    qed.axhline(0.70, color=p["POSITIVE"], ls="--", lw=0.8, zorder=1)
    qed.annotate("Strict QED = 0.70", (0.025, 0.70), xycoords=qed.get_yaxis_transform(),
                 xytext=(0, 4), textcoords="offset points", va="bottom",
                 fontsize=5.5, color=p["POSITIVE"])
    sa.set_yticks([2.2, 2.3, 2.4, 2.5])
    caption = "All < 3.0 strict SA" if all(max(data["chunk_sa"][a]) < 3 for _, a in arms) else "Strict SA < 3.0"
    sa.text(0.025, 0.97, caption, transform=sa.transAxes, va="top",
            fontsize=5.5, fontstyle="italic", color=p["POSITIVE"])


CONTROL_LABELS = {
    "A00": "Full, w/o Gate", "A10": "Delayed, w/o Gate",
    "A01": "Full + Gate", "A11": "Delayed + Gate",
}


def plot_fresh(axes, results, p):
    colors = [p[k] for k in ("SLATE_LIGHT", "TEAL", "PRIMARY", "HERO")]
    for ax, key, title, limit, ticks in zip(
        axes, stage.METRICS,
        ("Strict hit (%)", "Docking pass (%)", "Strict feas. (%)", "Butina clusters"),
        (24, 68, 72, 188), ([0, 10, 20], [0, 30, 60], [0, 30, 60], [0, 80, 160]),
    ):
        ax.set(xlim=(-0.55, 3.55), ylim=(0, limit), xticks=[], yticks=ticks)
        ax.tick_params(axis="y", labelsize=5.1, pad=1, length=1.5)
        ax.set_xlabel(title, fontsize=5.7, labelpad=4)
        for i, (name, color) in enumerate(zip(stage.CONTROLS, colors)):
            value = results.fresh.loc[name, key]
            ax.bar(i, value, width=0.74, color=color, edgecolor="none", label=CONTROL_LABELS[name])
            label = f"{value:.0f}" if key == stage.SERIES else f"{value:.1f}"
            ax.annotate(label, (i, value), xytext=(0, 1.8), textcoords="offset points",
                        ha="center", va="bottom", rotation=0, fontsize=4.25,
                        color=p["HERO" if name == "A11" else "TEXT_SUB"],
                        weight="bold" if name == "A11" else "normal")


def plot_branches(axes, results, p):
    x = np.arange(len(stage.TARGETS))
    for ax, key, label, limit in zip(axes, (stage.REVISIT, stage.RECOVERY2),
                                     ("d=2 revisit rate (%)", "d=2 strict-hit recovery (%)"),
                                     (26, 3.5)):
        for name, color, offset in (("A01", "PRIMARY", -0.18), ("A11", "HERO", 0.18)):
            values = results.branch.loc[name].loc[stage.TARGETS, key].to_numpy()
            ax.bar(x + offset, values, width=0.34, color=p[color], edgecolor="none", label=CONTROL_LABELS[name])
        ax.set(xlim=(-0.5, 4.5), ylim=(0, limit))
        ax.set_yticks(range(0, 26, 5) if key == stage.REVISIT else [0, 1, 2, 3])
        ax.set_xticks(x, [name.upper() for name in stage.TARGETS])
        ax.set_ylabel(label, fontsize=6.0, labelpad=1.4)
        ax.tick_params(labelsize=5.2, pad=1.2)


def bottom_labels(fig, axes_d, axes_e):
    pt = 1 / (72 * fig.get_figheight())
    for axes in (axes_d, axes_e):
        first, last = axes[0].get_position(), axes[-1].get_position()
        center = (first.x0 + last.x1) / 2
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=len(handles), fontsize=5.8, loc="lower center",
                   bbox_to_anchor=(center, first.y1 + 4 * pt), borderaxespad=0, borderpad=0,
                   handlelength=1.3, handletextpad=0.5, columnspacing=1.25)


def add_panel_titles(fig, ax_a, ax_b, axes_c, axes_d, axes_e, p):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    boxes = {ax: ax.get_tightbbox(renderer).transformed(to_figure)
             for ax in (ax_a, ax_b, *axes_c)}
    pt = 1 / (72 * fig.get_figheight())

    def title_left(ax):
        return stage.title_left(ax, renderer)

    y_ab = max(boxes[ax_a].y1, boxes[ax_b].y1) + 4 * pt
    title_style = dict(ha="left", va="bottom", fontsize=8.0, fontweight="bold")
    fig.text(title_left(ax_a), y_ab, "a  Per-target strict hit across ablation controls", **title_style)
    fig.text(title_left(ax_b), y_ab, "b  Per-target leaf-gate stratum breakdown", **title_style)

    base = axes_d[0].get_position().y1 + 15 * pt
    fig.text(title_left(axes_d[0]), base,
             "d  2×2 schedule × gate controls", **title_style)
    fig.text(title_left(axes_e[0]), base,
             "e  Per-target shallow branch recovery (gated)", **title_style)

    y = max(boxes[ax].y1 for ax in axes_c) + 4 * pt
    heading = fig.text(title_left(axes_c[0]), y, "c  Chunk-wise QED & SA stability", **title_style)
    title_box = heading.get_window_extent(renderer).transformed(to_figure)
    center_y = (title_box.y0 + title_box.y1) / 2
    handles, labels = axes_c[0].get_legend_handles_labels()
    if handles:
        legend = fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.975, center_y),
                            ncol=len(handles), fontsize=5.8, borderaxespad=0, borderpad=0,
                            handlelength=1.9, handletextpad=0.45, columnspacing=1.1)
        for label in legend.get_texts():
            if label.get_text() == NAMES[PYXIS]:
                label.set(color=p["HERO"], weight="bold")


def build_figure(data, p, results, out_dir):
    fig = Figure(figsize=FIGSIZE, dpi=360)
    FigureCanvasAgg(fig)
    outer = fig.add_gridspec(4, 1, height_ratios=[1.12, 0.72, 0.68, 0.78],
                               hspace=0.47, top=0.952, bottom=0.050)
    top, chunks, controls, bottom = (cell.get_position(fig) for cell in outer)
    row_ab = fig.add_gridspec(1, 2, left=0.125, right=0.975, top=top.y1, bottom=top.y0,
                              width_ratios=[1.16, 1.00], wspace=0.36)
    row_c = fig.add_gridspec(1, 2, left=0.072, right=0.975, top=chunks.y1, bottom=chunks.y0,
                             wspace=0.28)
    ax_a, ax_b = (fig.add_subplot(row_ab[i]) for i in range(2))
    axes_c = [fig.add_subplot(row_c[i]) for i in range(2)]
    plot_heatmap(fig, ax_a, data, p)
    plot_tiers(ax_b, data, p)
    plot_chunks(axes_c, data, p)
    # Balance the extra legends above d/e against the shorter labels below them.
    controls = controls.translated(0, -8 / (72 * fig.get_figheight()))
    row_de = fig.add_gridspec(1, 2, left=0.052, right=0.978, top=controls.y1, bottom=controls.y0,
                              width_ratios=[1.23, 1.00], wspace=0.18)
    d = row_de[0].subgridspec(1, 4, wspace=0.34)
    e = row_de[1].subgridspec(1, 2, wspace=0.30)
    axes_d = [fig.add_subplot(cell) for cell in d]
    axes_e = [fig.add_subplot(cell) for cell in e]
    plot_fresh(axes_d, results, p)
    plot_branches(axes_e, results, p)
    bottom_labels(fig, axes_d, axes_e)
    add_panel_titles(fig, ax_a, ax_b, axes_c, axes_d, axes_e, p)
    row_fgh = fig.add_gridspec(1, 3, left=0.064, right=0.980, top=bottom.y1, bottom=bottom.y0,
                               width_ratios=[0.96, 0.72, 1.44], wspace=0.44)
    f = fig3.sweep(fig.add_subplot(row_fgh[0]), data, p)
    f[0].set_xlabel("Oracle-free completions per leaf (K)")
    g = fig3.traps(fig, row_fgh[1], data)
    h = fig3.heatmap(fig, row_fgh[2], data, p)
    for lbl in h[0].get_yticklabels():
        lbl.set(rotation=0, ha="right")
    for ax in fig.axes:
        ax.grid(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    baseline = max(ax.get_tightbbox(renderer).y1 for ax in (*f, *g, *h)) / fig.bbox.height
    for group, title in ((f, "f  Leaf-gate completion sweep"),
                         (g, "g  Leaf-gate interception"),
                         (h, "h  Chunk-wise hit rate & MW stability")):
        fig.text(stage.title_left(group[0], renderer), baseline + 4 / (72 * fig.get_figheight()),
                 title, ha="left", va="bottom", fontsize=8.0, fontweight="bold")
    stage.check_layout(fig, {"ab": [ax_a, ax_b], "c": axes_c,
                             "d": axes_d, "e": axes_e, "g": g, "fh": [f[0], h[0]]}, out_dir, OUTPUT_STEM,
                       {"ab": "The heatmap has a separate colour scale beside the stratum bars.",
                        "fh": "Ten heatmap columns require more space than the sweep."})
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--extra-out-dir", default=stage.EXTRA, help="Secondary directory (empty to skip)")
    parser.add_argument("--palette", choices=PALETTE_NAMES, default="S1_B1_coral_cobalt")
    args = parser.parse_args()
    with args.data_json.open(encoding="utf-8-sig") as source:
        data = json.load(source)
    required = {"k_sweep", "trap_interception", "chunk_strict_pct", "chunk_mw"}
    missing = required.difference(data)
    if missing:
        metrics = json.loads(fig3.DATA.read_text(encoding="utf-8-sig"))
        data.update({key: metrics[key] for key in missing})
    reference.apply_palette(args.palette)
    p = get_palette(args.palette)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(figure_style(p)):
        fig = build_figure(data, p, stage.load_results(), args.out_dir)
        fig.savefig(args.out_dir / f"{OUTPUT_STEM}.pdf")
        # Agg truncates fractional pixels. Snap only the PNG canvas to whole pixels.
        fig.set_size_inches([round(side * PNG_DPI) / PNG_DPI for side in FIGSIZE])
        fig.savefig(args.out_dir / f"{OUTPUT_STEM}.png", dpi=PNG_DPI)
    stage.mirror_pair(args.out_dir, Path(args.extra_out_dir) if args.extra_out_dir else None, OUTPUT_STEM)
    print("PYXIS_STYLE_FIGS2_OK")


if __name__ == "__main__":
    main()
