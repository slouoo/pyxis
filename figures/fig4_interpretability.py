"""Render the white-box rules, search dynamics, and BRAF Tree 16 case at final print size."""

import argparse
import os
import csv
import gzip
import json
from math import ceil
from pathlib import Path
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import SVGPath
from matplotlib import font_manager
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D, offset_copy
from rdkit import Chem
from rdkit.Chem import AllChem, rdDepictor, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

if __package__:
    from .palettes import PALETTE_NAMES, get_palette
else:
    from palettes import PALETTE_NAMES, get_palette


OUTPUT_DPI = 600
OUTPUT_NAME = "Fig4_pyxis_whitebox_and_mcts"
DEFAULT_COND_CSV = (Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
                    / "v2_phase1_audit_20261222" / "fig4c_conditional_oof_metrics_dedup.csv")
DEFAULT_INTERP_DIR = (Path(os.environ.get("PYXIS_RESULTS_DIR", "./results"))
                      / "tree_interpretability_dedup_20261229")
DEFAULT_PALETTE = "S1_B1_coral_cobalt"
INK, TEXT_SUB, MUTED = "#252829", "#3F4447", "#566873"
BORDER, GRID = "#B8C9D6", "#E6EDF2"
CENTER = dict(ha="center", va="center")
METRIC = dict(fontsize=7.5, fontweight="bold", color=INK)
STYLE = {
    "font.family": "Arial", "font.size": 6.0, "text.color": INK, "text.usetex": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.use14corefonts": False,
    "savefig.bbox": None, "savefig.facecolor": "white", "figure.facecolor": "white",
    "figure.autolayout": False, "figure.constrained_layout.use": False,
    "axes.facecolor": "white", "axes.linewidth": 0.55, "axes.edgecolor": BORDER,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 8.0, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlepad": 6, "axes.labelcolor": TEXT_SUB,
    "axes.labelsize": 7.5, "axes.labelweight": "normal", "axes.labelpad": 2.5,
    "xtick.labelsize": 6.0, "ytick.labelsize": 6.0, "xtick.color": TEXT_SUB,
    "ytick.color": TEXT_SUB, "xtick.major.size": 2.2, "ytick.major.size": 2.2,
    "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55,
    "legend.fontsize": 6.2, "legend.frameon": False,
}


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _spread_tick_labels(ax, margin_pt):
    """Space the two-line labels around their fixed tick positions."""
    labels = ax.get_xticklabels()
    for label, dx in zip(labels, np.linspace(-margin_pt, margin_pt, len(labels))):
        label.set_transform(offset_copy(label.get_transform(), fig=ax.figure, x=dx, units="points"))


def panel_a(ax, interp_dir):
    with (interp_dir / "tree_model_rules.json").open(encoding="utf-8-sig") as stream:
        tree = json.load(stream)["B"]

    # The first bar is the excluded branch. The next four trace the golden path.
    nodes = [1, 0, 2, 3, 5]
    stages = ["Non-Strict", "All", "+Strict", "+DS", "High-Purity"]
    rates = [100 * tree["p1"][node] for node in nodes]
    x = np.arange(len(nodes))

    ax.set(xlim=(-0.40, 4.43), ylim=(0, 92), yticks=[0, 20, 40, 60, 80])
    ax.set_ylabel("Strict hit rate (%)", **METRIC)
    ax.set_xlabel("Pre-docking rule", labelpad=2.0, **METRIC)
    ax.set_xticks(x, stages, fontsize=5.4)
    ax.tick_params(axis="x", length=1.8, pad=1.2)
    ax.hlines([20, 40, 60], *ax.get_xlim(), colors=GRID, lw=0.45, zorder=0)
    ax.axvline(0.5, ymax=0.59, color=BORDER, lw=0.65, ls=(0, (2, 2)))
    bars = ax.bar(x, rates, width=0.62, color=[SLATE_LIGHT, BORDER, BLUE, ROSE_LIGHT, ROSE])
    values = [f"{rate:.1f}%" for rate in rates]
    if rates[1] > 0:
        values[-1] += f"\n({rates[-1] / rates[1]:.2f}×)"
    labels = ax.bar_label(bars, labels=values, padding=2, fontsize=5.8, color=TEXT_SUB)
    labels[-1].set(color=ROSE, weight="bold", linespacing=1.05)


def panel_b(ax, cv_rows, cond_rows):
    targets = ["JAK2", "BRAF", "PARP1", "FA7", "5HT1B"]
    auc = {r["target"].upper(): float(r["roc_auc"]) for r in cv_rows
           if r["model"] == "B" and r["estimator"] == "RF" and r["fold"] == "pooled"
           and r["target"].upper() in targets}
    # Within is_tier1 == 1, QED and SA already pass, leaving only the docking-hit outcome.
    strict = {(r["fit_scope"], r["estimator"], r["target"].upper(), r["fold"]): r["roc_auc"]
              for r in cond_rows if r["regime"] == "conditional_strict_gated"}
    all_rf = [auc[t] for t in targets]
    strict_rf = [float(strict["within_target_5fold", "RF", t, "pooled"]) for t in targets]
    pred_ds = [float(strict["global_5fold", "Raw_NegPredDS", t, "pooled"]) for t in targets]

    x = np.arange(len(targets) + 1)
    ax.set(xlim=(-0.56, 5.96), ylim=(0.55, 1.04))
    ax.set_xticks(x, [*targets, "Mean"], fontsize=5.8)
    ax.get_xticklabels()[-1].set_weight("bold")
    _spread_tick_labels(ax, 2.8)
    ticks = [0.60, 0.70, 0.80, 0.90, 1.00]
    ax.set_yticks(ticks, [f"{tick:.2f}" for tick in ticks])
    ax.set_ylabel("Pre-docking ROC-AUC", **METRIC)
    ax.set_xlabel("Target (GroupKFold)", **METRIC)
    ax.axhline(0.90, color=SAGE, lw=0.7, ls=(0, (3, 2)), zorder=0)
    ax.axhline(0.80, color=BORDER, lw=0.55, ls=":", zorder=0)
    ax.axvline(4.5, ymax=0.80, color=BORDER, lw=0.55, ls=":", zorder=0)

    style = dict(mew=0.75, elinewidth=0.8, capsize=1.8)
    markers, labels = [], []
    for label, pooled, dx, marker, color, fill, size in [
        ("All-leaf: RF", all_rf, -0.22, "o", ROSE, ROSE, 3.4),
        ("Strict-gated: RF", strict_rf, 0.0, "D", BLUE, BLUE, 3.1),
        ("Strict-gated: Pred. DS", pred_ds, 0.22, "^", TEAL, "white", 3.2),
    ]:
        mean, sd = np.mean(pooled), np.std(pooled, ddof=1)
        print(f"{label} (5 targets): {mean} ± {sd}")
        errors = ax.errorbar(x + dx, [*pooled, mean], yerr=[0.0] * len(targets) + [sd],
                             errorevery=(5, 1), fmt=marker, color=color, mfc=fill, ms=size, **style)
        markers.append(errors.lines[0])
        labels.append(label)
        if pooled is all_rf:
            for i, value in enumerate(pooled):
                ax.annotate(f"{value:.3f}", (x[i] + dx, value), xytext=(2 if i == 0 else 0, 3.2),
                            textcoords="offset points", ha="center", va="bottom", fontsize=4.5, color=ROSE)
            ax.annotate(f"{mean:.3f}", (x[-1] + dx, mean + sd), xytext=(0, 2.5),
                        textcoords="offset points", ha="center", va="bottom", fontsize=4.6, color=ROSE)
        elif pooled is strict_rf:
            for xi, value in enumerate(pooled):
                offset, ha, va = (-3.2, -1.5), "right", "top"
                if targets[xi] == "JAK2":
                    offset, ha, va = (0, 3.5), "center", "bottom"
                elif targets[xi] == "PARP1":
                    offset, ha, va = (-5.0, -5.5), "center", "top"
                ax.annotate(f"{value:.3f}", (xi, value), xytext=offset, textcoords="offset points",
                            ha=ha, va=va, fontsize=4.5, color=BLUE)
            ax.annotate(f"{mean:.3f}", (x[-1], mean + sd), xytext=(1.8, 2.2),
                        textcoords="offset points", ha="left", va="bottom",
                        fontsize=4.6, color=BLUE, weight="bold")
        else:
            ax.annotate(f"{mean:.3f}", (x[-1] + dx, mean - sd), xytext=(0, -2.8),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=4.6, color=TEAL, weight="bold")
    ax.legend(markers, labels,
              loc="lower left", ncol=1, fontsize=5.0, handlelength=1.0, handletextpad=0.35,
              labelspacing=0.22, borderaxespad=0.3)


def _model_b_importance(interp_dir):
    summary = interp_dir / "tree_model_feature_importance.csv"
    if summary.is_file():
        return {r["feature"]: float(r["mean_abs_contrib"]) for r in _read_csv(summary)
                if r["model"] == "B"}

    # Older exports contain per-decision path contributions only.
    with gzip.open(interp_dir / "model_b_path_contributions.csv.gz", "rt",
                   encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        columns = [c for c in (rows.fieldnames or []) if c.startswith("contrib_")]
        totals = np.zeros(len(columns))
        count = 0
        for count, row in enumerate(rows, 1):
            totals += [abs(float(row[c])) for c in columns]
        if not count:
            raise ValueError("The Model B contributions table has no decisions.")
    return {c[len("contrib_"):].lstrip("_"): total / count for c, total in zip(columns, totals)}


def panel_c(ax, interp_dir):
    importance = _model_b_importance(interp_dir)
    top = sorted(importance, key=importance.get, reverse=True)[:8]
    if len(top) < 8:
        raise ValueError("Panel C requires eight Model B feature contributions.")
    names, colors = zip(*(FEATURES.get(key, (key.replace("_", " "), SLATE)) for key in top))
    values = [importance[key] for key in top]
    y = np.arange(len(top))

    ax.set(xlim=(0, 0.090), ylim=(7.65, -0.55), xticks=[0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xlabel("Mean |ΔP| (Strict Hit prob.)", **METRIC)
    ax.set_yticks(y, names, fontsize=6.0)
    ax.tick_params(axis="y", length=0, pad=2.5)
    bars = ax.barh(y, values, height=0.62, color=colors)
    labels = ax.bar_label(bars, fmt="%.3f", padding=1.8, fontsize=5.8, color=TEXT_SUB)
    for tick, value, color in zip(ax.get_yticklabels(), labels, colors):
        if color == ROSE:
            tick.set(color=ROSE, weight="bold")
            value.set(color=ROSE, weight="bold")
    categories = [("Leaf gate", ROSE), ("Drug-likeness", SAGE),
                  ("Surrogate", BLUE), ("Size (−)", OCHRE)]
    ax.legend(handles=[Patch(facecolor=color, label=label) for label, color in categories],
              loc="lower right", bbox_to_anchor=(1.02, 0.0), fontsize=5.3, handlelength=0.80, handletextpad=0.40,
              labelspacing=0.28, borderpad=0, borderaxespad=0.20)


def panel_d(ax, interp_dir):
    targets = ["PARP1", "FA7", "5HT1B", "BRAF", "JAK2", "GLOBAL"]
    audit = {(r["target"].upper(), r["is_selected"].lower()): r
             for r in _read_csv(interp_dir / "gate_sibling_audit.csv")}
    rejected = np.array([100 * float(audit[t, "false"]["is_tier1"]) for t in targets])
    selected = np.array([100 * float(audit[t, "true"]["is_tier1"]) for t in targets])
    y = np.arange(len(targets))
    ax.set(xlim=(20, 78), ylim=(5.95, -0.75), xticks=[20, 40, 60])
    ax.set_xlabel("Strict-feasible rate (%)", **METRIC)
    ax.set_yticks(y, targets, fontsize=6.0)
    ax.get_yticklabels()[-1].set(color=ROSE, weight="bold")
    ax.tick_params(axis="y", length=0)
    ax.hlines(y, rejected, selected, color=BORDER, lw=1.15)
    ax.plot(rejected, y, "o", ms=4.0, color=SLATE, mfc="white", mew=0.9, label="Rejected")
    ax.plot(selected, y, "o", ms=4.0, color=ROSE, mew=0.6, label="Selected")
    for yi, target, gain in zip(y, targets, selected - rejected):
        ax.text(77, yi, f"{gain:+.0f}pp", ha="right", va="center", fontsize=6.0,
                color=ROSE if target == "GLOBAL" else TEXT_SUB,
                weight="bold" if target == "GLOBAL" else "normal")
    ax.legend(loc="lower right", ncol=2, fontsize=5.5, handlelength=1, handletextpad=0.3,
              columnspacing=0.8, borderaxespad=0.4)


def _mini_node(ax, xc, yc, w, h, title, sub, fc, ec, title_col, sub_col, lw=0.75, bold_sub=False):
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=1.8",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(xc, yc + h * 0.17, title, ha="center", va="center", fontsize=5.3,
            fontweight="bold", color=title_col, zorder=4)
    ax.text(xc, yc - h * 0.22, sub, ha="center", va="center", fontsize=5.0,
            fontweight="bold" if bold_sub else "normal", color=sub_col, zorder=4)


def _mini_edge(ax, x0, y0, x1, y1, label, col, lw=0.85):
    ym = (y0 + y1) / 2
    ax.plot([x0, x0, x1, x1], [y0, ym, ym, y1 + 1.8], color=col, lw=lw, zorder=2, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((x1, y1 + 2.4), (x1, y1),
                                 arrowstyle="-|>,head_length=2.6,head_width=1.4",
                                 mutation_scale=1.0, fc=col, ec=col, lw=lw, zorder=2.5))
    lx = (x0 + x1) / 2
    ax.text(lx, ym, label, ha="center", va="center", fontsize=4.9, color=col,
            fontweight="bold" if col == ROSE else "normal",
            bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.96), zorder=4)


def panel_e(ax, interp_dir):
    with (interp_dir / "tree_model_rules.json").open(encoding="utf-8-sig") as stream:
        r = json.load(stream)["B"]
    ds_thr = r["thresholds"][2]
    p_thr = r["thresholds"][3]
    lift = r["p1"][5] / r["p1"][0]
    p1 = [100.0 * v for v in r["p1"]]
    ax.set(xlim=(0, 100), ylim=(0, 100))
    ax.set_axis_off()

    pos = {
        0: (42.0, 92.0, 44.0, 15.2),
        1: (16.5, 64.2, 31.0, 14.8),
        2: (65.0, 64.2, 45.0, 14.8),
        3: (40.5, 36.4, 44.0, 14.8),
        6: (84.0, 36.4, 30.0, 14.8),
        4: (18.0, 8.6, 33.0, 14.8),
        5: (68.0, 8.6, 53.0, 15.2),
    }
    edges = [
        (0, 1, "Non-Strict", SLATE_LIGHT, 0.75),
        (0, 2, "+Strict", ROSE, 1.00),
        (2, 3, f"DS ≤ {ds_thr:.1f}".replace("-", "−"), ROSE, 1.00),
        (2, 6, f"> {ds_thr:.1f}".replace("-", "−"), SLATE_LIGHT, 0.75),
        (3, 4, f"P ≤ {p_thr:.3f}", SLATE_LIGHT, 0.75),
        (3, 5, f"P > {p_thr:.3f}", ROSE, 1.10),
    ]
    for u, v, lbl, col, lw in edges:
        x0, y0, _, h0 = pos[u]
        x1, y1, _, h1 = pos[v]
        _mini_edge(ax, x0, y0 - h0 / 2, x1, y1 + h1 / 2, lbl, col, lw=lw)

    _mini_node(ax, *pos[0], "All Leaves (Root)", f"Strict: {p1[0]:.1f}%",
               BLUE_BG, BLUE, INK, TEXT_SUB, lw=0.80)
    _mini_node(ax, *pos[1], "Non-Strict", f"{p1[1]:.1f}%",
               SLATE_BG, BORDER, MUTED, MUTED, lw=0.65)
    _mini_node(ax, *pos[2], "Rule 1: Strict Gate", f"Strict: {p1[2]:.1f}%",
               "white", ROSE_LIGHT, INK, ROSE, lw=0.85, bold_sub=True)
    _mini_node(ax, *pos[3], "Rule 2: Strong DS", f"Strict: {p1[3]:.1f}%",
               "white", ROSE_LIGHT, INK, ROSE, lw=0.85, bold_sub=True)
    _mini_node(ax, *pos[6], "Weak DS", f"{p1[6]:.1f}%",
               SLATE_BG, BORDER, TEXT_SUB, MUTED, lw=0.65)
    _mini_node(ax, *pos[4], "Mod. Prob.", f"{p1[4]:.1f}%",
               BLUE_BG, BORDER, INK, TEXT_SUB, lw=0.65)
    _mini_node(ax, *pos[5], f"High-Purity ({lift:.2f}×)", f"Strict: {p1[5]:.1f}%",
               ROSE_BG, ROSE, ROSE, ROSE, lw=1.10, bold_sub=True)


def panel_f(ax, interp_dir):
    by_epoch = {int(r["search_epoch"]): r for r in _read_csv(interp_dir / "epoch_dynamics.csv")}
    epochs = np.arange(5)
    rows = [by_epoch[i] for i in epochs]
    strict = [float(r["strict_hit_pct"]) for r in rows]
    standard = [float(r["std_hit_pct"]) for r in rows]
    ds = [float(r["mean_ds"]) for r in rows]

    ax.set(xlim=(-0.84, 4.54), ylim=(14, 48), xticks=epochs, yticks=[15, 25, 35, 45])
    ax.set_xlabel("Seed-fragment refresh epoch", **METRIC)
    ax.set_ylabel("Hit rate (%)", fontsize=7.5, weight="bold", color=ROSE)
    ax.tick_params(axis="y", colors=ROSE)
    hit_line, = ax.plot(epochs, strict, "-o", color=ROSE, lw=1.25, ms=3.3, label="Strict hit")
    std_line, = ax.plot(epochs, standard, "--^", color=ROSE_LIGHT, mfc="white", mew=0.8,
                        lw=1.15, ms=3.8, label="Std hit")
    twin = ax.twinx()
    twin.spines[["left", "bottom", "top"]].set_visible(False)
    twin.spines["right"].set_visible(True)
    twin.set_ylim(-8.95, -9.60)
    twin.set_yticks([-9.0, -9.2, -9.4, -9.6])
    twin.set_ylabel("Mean DS (kcal/mol)", fontsize=7.5, weight="bold", color=BLUE)
    twin.tick_params(axis="y", colors=BLUE)
    ds_line, = twin.plot(epochs, ds, "-s", color=BLUE, lw=1.15, ms=3.0, label="Mean DS")

    for series, color in [(strict, ROSE), (standard, ROSE_LIGHT)]:
        ax.annotate(f"{series[-1]:.1f}%", (epochs[-1], series[-1]), xytext=(1.5, 3.8),
                    textcoords="offset points", ha="right", va="bottom", fontsize=5.8, color=color)
    for i, dx, dy, va in [(0, -1, 4, "bottom"), (-1, 1.5, -8, "top")]:
        twin.annotate(f"{ds[i]:.2f}".replace("-", "−"), (epochs[i], ds[i]), xytext=(dx, dy),
                      textcoords="offset points", ha="right", va=va, fontsize=5.8, color=BLUE)
    ax.legend(handles=[hit_line, std_line, ds_line], loc="upper left", fontsize=5.5,
              handlelength=1.6, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.4)


# BRAF Tree 16. Intermediate nodes carry a parent index in the preceding
# layer. All four leaves expand the winning Layer 4 scaffold (LEAF_PARENT).
FTOL = "Cc1ccc(F)cc1"
PYRAZ = "Cn1cccn1"
CLPHEN = "Clc1ccccc1[*]"
AMINE = "[*]N"
L2_WIN = "Cn1cc(-c2cccc(F)c2)cn1"
L2_PYR = "Cn1cc(-c2cc3c[nH]nc3cn2)cn1"
L3_WIN = "Cn1cc(-c2ccc(-c3ccc(F)cc3)c(F)c2)cn1"
L3_META = "Cn1cc(-c2ccc(-c3ccccc3)c(F)c2)cn1"
LEAF_PARENT = "Cn1cc(-c2ccc(-c3ccc(F)c(C=O)c3)c(F)c2)cn1"


def _mcts_layers(p):
    return [
        (81.8, 92.4, SLATE_BG, SLATE, "Seed cores", None, [
            (10.5, "Cc1ccc(F)c([*])c1", None, "DS −8.9 · QED 0.91", False, None),
            (28.5, "Cn1cc([*])cn1", None, "DS −9.8 · QED 0.77", True, None),
            (46.5, "[*]c1ccc(Cl)c([*])c1", None, "DS −10.1 · QED 0.75", False, None),
            (64.5, "Nc1cccc([*])c1", None, "DS −9.3 · QED 0.74", False, None),
            (82.5, "[*]N[*]", None, "DS −8.9 · QED 0.91", False, None)]),
        (64.0, 76.6, BLUE_BG, BLUE, "2-frag ext.", p["HL_LAYER2"], [
            (10.5, "Cc1ccc(F)c(N[*])c1", FTOL, "DS −8.9 · QED 0.71", False, 0),
            (28.5, "Cn1cc(-c2ccc([*])c(F)c2)cn1", PYRAZ, "DS −9.9 · QED 0.73", True, 1),
            (46.5, "Cn1cc(-c2cc3c([*])n[nH]c3cn2)cn1", PYRAZ, "DS −10.1 · QED 0.61", False, 1),
            (64.5, "Fc1cccc(F)c1-c1ccc(Cl)c([*])c1", CLPHEN, "DS −8.9 · QED 0.64", False, 2),
            (82.5, "[*]NC(=O)C[*]", AMINE, "DS −8.7 · QED 0.95", False, 4)]),
        (45.0, 58.8, SAGE_BG, SAGE, "3-frag ext.", p["HL_LAYER3"], [
            (13.5, "Cn1cc(-c2ccc(-c3ccc(F)c([*])c3)c(F)c2)cn1", L2_WIN, "DS −10.3 · QED 0.77", True, 1),
            (36.5, "Cn1cc(-c2ccc(N3Cc4ccccc4C3=O)c(F)c2)cn1", L2_WIN, "DS −9.9 · QED 0.73", False, 1),
            (59.5, "Cn1cc(-c2ccc(-c3cccc([*])c3)c(F)c2)cn1", L2_WIN, "DS −10.0 · QED 0.72", False, 1),
            (81.5, "Cn1cc(-c2cc3c(-c4ccc(F)c(F)c4)n[nH]c3cn2)cn1", L2_PYR, "DS −9.4 · QED 0.62", False, 2)]),
        (25.4, 39.8, OCHRE_BG, OCHRE, "Linker SAR", p["HL_LAYER4"], [
            (13.5, "Cn1cc(-c2ccc(-c3ccc(F)c(C([*])=O)c3)c(F)c2)cn1", L3_WIN, "DS −11.1 · QED 0.76", True, 0),
            (36.5, "Cn1cc(-c2ccc(-c3ccc(F)c(CN4CCCC4)c3)c(F)c2)cn1", L3_WIN, "DS −10.1 · QED 0.68", False, 0),
            (59.5, "Cn1cc(-c2ccc(-c3ccc(F)c(CN[*])c3)c(F)c2)cn1", L3_WIN, "DS −10.9 · QED 0.48", False, 0),
            (81.5, "Cn1cc(-c2ccc(-c3cccc(S(=O)(=O)c4cnn(C)c4)c3)c(F)c2)cn1", L3_META, "DS −10.8 · QED 0.53", False, 2)]),
        (0.8, 20.0, ROSE_BG, ROSE_LIGHT, "Exact Strict\nLeaf Gate", None, [
            (13.5, "Cn1cc(-c2ccc(-c3ccc(F)c(C(=O)N4CCNCC4)c3)c(F)c2)cn1", "★ Gate Selected (Strict Hit)", "QVina02 −11.1 · QED 0.76 · SA 2.38", ROSE, "-", p["HL_WIN"], True),
            (36.5, "Cn1cc(-c2ccc(-c3ccc(F)c(C(=O)Nc4cccc(-c5ccccc5F)c4)c3)c(F)c2)cn1", "✗ Gate Blocked (Low QED)", "Pred −13.2 · QED 0.29", OCHRE_DARK, "--", p["HL_WIN"], False),
            (59.5, "Cn1cc(-c2ccc(-c3ccc(F)c(C(=O)Nc4cccc(C(F)(F)F)c4)c3)c(F)c2)cn1", "✗ Gate Blocked (Low QED)", "Pred −12.4 · QED 0.37", OCHRE_DARK, "--", p["HL_WIN"], False),
            (81.5, "Cn1cc(-c2ccc(-c3ccc(F)c(C(=O)N4CCc5cnccc5C4)c3)c(F)c2)cn1", "✗ Gate Blocked (Low QED)", "Pred −12.1 · QED 0.48", OCHRE_DARK, "--", p["HL_WIN"], False)])]


def apply_palette(name):
    global ROSE, ROSE_LIGHT, ROSE_BG, ROSE_SOFT, BLUE, BLUE_BG, SAGE, SAGE_BG
    global OCHRE, OCHRE_DARK, OCHRE_BG, SLATE, SLATE_LIGHT, SLATE_BG
    global FEATURES, LAYERS, TEAL

    p = get_palette(name)
    TEAL = p["TEAL"]
    ROSE, ROSE_LIGHT, ROSE_BG = p["HERO"], p["HERO_LIGHT"], p["HERO_BG"]
    ROSE_SOFT = p["HERO_SOFT"]
    BLUE, BLUE_BG = p["PRIMARY"], p["PRIMARY_BG"]
    SAGE, SAGE_BG = p["POSITIVE"], p["POSITIVE_BG"]
    OCHRE, OCHRE_DARK, OCHRE_BG = p["WARN"], p["WARN_DARK"], p["WARN_BG"]
    SLATE, SLATE_LIGHT, SLATE_BG = p["SLATE"], p["SLATE_LIGHT"], p["SLATE_BG"]

    FEATURES = {
        "is_tier1": ("Strict gate", ROSE),
        "n_tier1_in_batch": ("Strict candidates", ROSE),
        "qed": ("QED", SAGE),
        "predicted_p_top5": ("P(Top-5%)", BLUE),
        "predicted_quantile_ds": ("Q10 DS", BLUE),
        "predicted_docking_affinity": ("Hybrid DS", BLUE),
        "aromatic_rings": ("Arom. rings (−)", OCHRE),
        "mw": ("MW (−)", OCHRE),
    }
    LAYERS = _mcts_layers(p)


apply_palette(DEFAULT_PALETTE)


_TEMPLATES_2D = {}


def _align_horizontal(mol):
    """Rotate the 2D conformer onto its principal axis, first atom to last."""
    conf = mol.GetConformer()
    xy = conf.GetPositions()[:, :2]
    if len(xy) < 2:
        return
    center = xy.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov(xy, rowvar=False))
    dx, dy = axes[:, -1]
    rotated = (xy - center) @ np.array([[dx, -dy], [dy, dx]])
    if rotated[0, 0] > rotated[-1, 0]:
        rotated = -rotated
    for idx, (x, y) in enumerate(rotated + center):
        conf.SetAtomPosition(idx, (x, y, 0.0))


def _template_2d(smiles):
    if smiles not in _TEMPLATES_2D:
        mol = Chem.MolFromSmiles(smiles)
        AllChem.Compute2DCoords(mol)
        _align_horizontal(mol)
        _TEMPLATES_2D[smiles] = mol
    return _TEMPLATES_2D[smiles]


def _molecule_svg(smiles, parent, hl_rgb, bg_hex, w=-1, h=-1, level=1):
    """Draw an ACS-sized SVG, keeping the parent scaffold and fragment highlights."""
    mol = Chem.MolFromSmiles(smiles)
    new_atoms, new_bonds = [], []
    if parent:
        template = _template_2d(parent)
        match = mol.GetSubstructMatch(template)
        if not match:
            core = rdFMCS.FindMCS([mol, template], ringMatchesRingOnly=True,
                                  completeRingsOnly=True, timeout=1).smartsString
            match = mol.GetSubstructMatch(Chem.MolFromSmarts(core)) if core else ()
        if hl_rgb is not None:
            new_atoms = [atom for atom in range(mol.GetNumAtoms()) if atom not in match]
            new_bonds = [b.GetIdx() for b in mol.GetBonds()
                         if b.GetBeginAtomIdx() in new_atoms or b.GetEndAtomIdx() in new_atoms]
        try:
            # Keep new side chains in the aligned template's coordinate frame.
            rdDepictor.GenerateDepictionMatching2DStructure(mol, template)
        except (ValueError, RuntimeError):
            AllChem.Compute2DCoords(mol)
            _align_horizontal(mol)
        else:
            if template.GetNumHeavyAtoms() <= 7 and mol.GetNumHeavyAtoms() >= 12:
                _align_horizontal(mol)
    else:
        AllChem.Compute2DCoords(mol)
        _align_horizontal(mol)
    mol = rdMolDraw2D.PrepareMolForDrawing(mol, kekulize=True, addChiralHs=False)
    conf = mol.GetConformer()
    xs = [conf.GetAtomPosition(i).x for i in range(mol.GetNumAtoms())]
    ys = [conf.GetAtomPosition(i).y for i in range(mol.GetNumAtoms())]
    span_x = max(max(xs) - min(xs), 1.5)
    span_y = max(max(ys) - min(ys), 1.5)
    mean_bl = max(rdMolDraw2D.MeanBondLength(mol), 1.0)
    fixed_bl = 27.0 if mol.GetNumHeavyAtoms() <= 10 else -1
    fit_bond_px = 0.92 * min(w / span_x, h / span_y) * mean_bl
    bond_px = min(fixed_bl, fit_bond_px) if fixed_bl > 0 else fit_bond_px

    drawer = rdMolDraw2D.MolDraw2DSVG(w, h)
    opts = drawer.drawOptions()
    rdMolDraw2D.SetACS1996Mode(opts, mean_bl)
    opts.fixedBondLength = fixed_bl
    opts.minFontSize = 4
    opts.fixedFontSize = int(round(np.clip(0.54 * bond_px, 7, 13)))
    opts.bondLineWidth = 1.35
    opts.fontFile = font_manager.findfont("Arial", fallback_to_default=False)
    opts.setBackgroundColour(to_rgb(bg_hex))
    opts.padding, opts.highlightRadius, opts.fillHighlights = 0.02, 0.30, True
    opts.prepareMolsBeforeDrawing = False
    opts.standardColoursForHighlightedAtoms = True
    opts.updateAtomPalette({0: to_rgb(SLATE), 6: to_rgb(INK), 7: to_rgb("#2D5D9B"),
                            8: to_rgb("#C03946"), 9: to_rgb("#3D7A5A")})
    drawer.DrawMolecule(mol, highlightAtoms=new_atoms, highlightBonds=new_bonds,
                        highlightAtomColors=dict.fromkeys(new_atoms, hl_rgb),
                        highlightBondColors=dict.fromkeys(new_bonds, hl_rgb))
    drawer.FinishDrawing()
    return ElementTree.fromstring(drawer.GetDrawingText())


def _svg_path(element):
    """Translate one RDKit SVG shape into a Matplotlib path, including atom glyphs."""
    svg = SVGPath()
    svg.root = element
    pen = RecordingPen()
    svg.draw(pen)
    path_codes = {"moveTo": MplPath.MOVETO, "lineTo": MplPath.LINETO,
                  "qCurveTo": MplPath.CURVE3, "curveTo": MplPath.CURVE4}
    vertices, codes = [], []
    for command, points in pen.value:
        if command == "closePath":
            vertices.append((0, 0))  # CLOSEPOLY ignores its vertex.
            codes.append(MplPath.CLOSEPOLY)
        elif points:
            vertices.extend(points)
            codes.extend([path_codes[command]] * len(points))
    return MplPath(vertices, codes) if vertices else None


def _place_mol(ax, svg, xc, y0, w, h):
    vx, vy, svg_w, svg_h = map(float, svg.get("viewBox").split())
    pt_per_x, pt_per_y = ax.bbox.size * (72.0 / ax.figure.dpi) / 100.0
    w_pt, h_pt = w * pt_per_x, h * pt_per_y
    # Fit in printed points so a bond has the same scale in both directions.
    scale = min(w_pt / svg_w, h_pt / svg_h)
    transform = (Affine2D().translate(-vx - svg_w / 2, -vy - svg_h / 2)
                 .scale(scale / pt_per_x, -scale / pt_per_y)
                 .translate(xc, y0 + h / 2)
                 + ax.transData)
    for element in svg:
        path = _svg_path(element)
        if path is None:
            continue
        style = dict(item.split(":", 1) for item in element.get("style", "").split(";") if item)
        stroke_px = float(style.get("stroke-width", "1").rstrip("px"))
        lw = max(0.50, min(0.82, stroke_px * (w_pt / svg_w)))
        ax.add_patch(PathPatch(path, transform=transform, zorder=1, snap=False,
                               facecolor=style.get("fill", element.get("fill", "black")),
                               edgecolor=style.get("stroke", "none"),
                               lw=lw, capstyle="round", joinstyle="round"))


def _box(ax, x, y, w, h, bg, edge=BORDER, radius=0.85, zorder=0, **style):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=bg, edgecolor=edge, zorder=zorder, **style))


def _pill(ax, x, y, label, bg, edge):
    ax.text(x, y, label, fontsize=6.0, weight="bold", color=INK, zorder=5, **CENTER,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.85", fc=bg, ec=edge, lw=0.65))


def _marked_label(ax, x, y, label, color, fontsize=5.8, weight="normal"):
    mark, words = label.split(" ", 1)
    style = dict(color=color, fontsize=fontsize, fontweight=weight)
    content = HPacker(children=[
        TextArea(mark, textprops=dict(style, fontfamily="DejaVu Sans")),
        TextArea(words, textprops=dict(style, fontfamily="Arial")),
    ], align="baseline", pad=0, sep=1.6)
    ax.add_artist(AnnotationBbox(content, (x, y), frameon=False, pad=0, zorder=5))


def _arrow(ax, x0, y0, x1, y1, win, straight=False):
    lw = 0.68
    head = "-|>,head_length=2.8,head_width=1.4"
    if win:
        color, stroke = ROSE, dict(lw=lw, zorder=5.0)
    else:
        color, stroke = SLATE_LIGHT, dict(lw=lw, alpha=0.72, zorder=3.0)
    halo = dict(fc="none", ec="white", lw=1.5, alpha=0.88, capstyle="round", zorder=4.6)

    if straight or abs(x1 - x0) < 0.35:
        arrow_start = (x0, y0)
        if win:
            line = MplPath([arrow_start, (x1, y1)], [MplPath.MOVETO, MplPath.LINETO])
            ax.add_patch(PathPatch(line, **halo))
    else:
        dy = y0 - y1
        tail = min(1.8, 0.34 * dy)
        y_land = y1 + tail
        curve_dy = y0 - y_land
        arrow_start = (x1, y_land)
        stem = MplPath([(x0, y0), (x0, y0 - 0.52 * curve_dy),
                        (x1, y_land + 0.52 * curve_dy), arrow_start],
                       [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
        if win:
            ax.add_patch(PathPatch(stem, **halo))
            landing = MplPath([arrow_start, (x1, y1 + 0.6)], [MplPath.MOVETO, MplPath.LINETO])
            ax.add_patch(PathPatch(landing, **halo))
        ax.add_patch(PathPatch(stem, fc="none", ec=color, capstyle="round", **stroke))

    ax.add_patch(FancyArrowPatch(arrow_start, (x1, y1), arrowstyle=head, mutation_scale=1.0,
                                 shrinkA=0, shrinkB=0, fc=color, ec=color, **stroke))


def panel_g_mcts(ax):
    ax.set_axis_off()
    fig = ax.figure
    pt_per_x, pt_per_y = ax.bbox.size * (72.0 / fig.dpi) / 100.0
    header_y, root_x = 97.2, 46.5
    _pill(ax, root_x, header_y, "[BOS] Root", OCHRE_BG, OCHRE)
    for x, text, win in [(1.4, "Winning path", True), (16.2, "Competing / pruned", False)]:
        _arrow(ax, x, header_y, x + 3, header_y, win, straight=True)
        ax.text(x + 3.9, header_y, text, va="center", fontsize=6.0, color=TEXT_SUB)
    _marked_label(ax, 67.0, header_y, "★ Strict-Gate Hit", ROSE, fontsize=6.0)
    _marked_label(ax, 85.5, header_y, "✗ Gate-blocked trap", OCHRE_DARK, fontsize=6.0)

    parents = [(root_x, header_y - 1.7)]
    for level, (lo, hi, band_bg, accent, role, highlight, nodes) in enumerate(LAYERS, 1):
        ax.add_patch(Rectangle((0.8, lo), 91.4, hi - lo, fc=band_bg, ec=BORDER, lw=0.45, zorder=0))
        ax.add_patch(FancyBboxPatch((0.8, lo), 0.7, hi - lo, boxstyle="round,pad=0,rounding_size=0.35",
                                    fc=accent, ec="none", zorder=0.4))
        mid = (lo + hi) / 2
        ax.text(95.8, mid + 0.3, f"Layer {level}", ha="center", va="bottom",
                fontsize=6.2, weight="bold", color=accent)
        ax.text(95.8, mid - 0.3, role, ha="center", va="top", fontsize=5.0,
                color=ROSE if level == 5 else MUTED, linespacing=1.1)
        if level <= 2:
            card_pad = 0.35
            card_w, mol_w = (16.6, 15.8) if level == 1 else (16.8, 16.0)
            score_y, size = lo + 1.45, 5.4
            mol_y, mol_h = lo + 2.55, (hi - lo) - 3.25
        elif level <= 4:
            card_pad, card_w = 0.40, 20.8
            score_y, size = lo + 1.50, 5.6
            mol_y, mol_w, mol_h = lo + 2.65, 19.8, (hi - lo) - 3.35
        else:
            card_pad, card_w = 0.7, 20.8
            score_y, size = lo + 2.00, 5.6
            mol_y, mol_w, mol_h = lo + 3.35, 19.8, 12.4

        card_bottom, card_top = lo + card_pad, hi - card_pad
        image_w, image_h = ceil(mol_w * pt_per_x * 2.0), ceil(mol_h * pt_per_y * 2.0)
        anchors = []
        for node in nodes:
            if level < 5:
                x, smiles, scaffold, scores, win, parent_idx = node
                hl_rgb = highlight
            else:
                x, smiles, badge, scores, color, linestyle, hl_rgb, win = node
                parent_idx, scaffold = 0, LEAF_PARENT
                _marked_label(ax, x, hi - 2.30, badge, color, fontsize=5.8, weight="bold")
            image_bg = "white" if win else band_bg
            if level == 5:
                _box(ax, x - card_w / 2, card_bottom, card_w, card_top - card_bottom, image_bg, color,
                     lw=0.85 if win else 0.65, ls=linestyle, zorder=0.6 if win else 0.5)
            elif win:
                _box(ax, x - card_w / 2, card_bottom, card_w, card_top - card_bottom,
                     image_bg, ROSE, radius=0.75, lw=0.85, zorder=0.5)
            has_card = win or level == 5
            arrow_tip_y = card_top if has_card else hi
            parent_x, source_y = parents[0 if parent_idx is None else parent_idx]
            _arrow(ax, parent_x, source_y, x, arrow_tip_y, win)
            svg = _molecule_svg(smiles, scaffold, hl_rgb, image_bg, image_w, image_h, level=level)
            _place_mol(ax, svg, x, mol_y, mol_w, mol_h)
            ax.text(x, score_y, scores, fontsize=size, linespacing=1.25, **CENTER,
                    color=ROSE if win else TEXT_SUB, weight="bold" if win else "normal", zorder=2)
            anchors.append((x, card_bottom if has_card else lo))
        parents = anchors


def build_figure(interp_dir, cond_csv=DEFAULT_COND_CSV):
    cond_rows = _read_csv(cond_csv)
    cv_rows = _read_csv(interp_dir / "tree_model_cv_metrics.csv")
    fig = plt.figure(figsize=(180 / 25.4, 224 / 25.4), dpi=150)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.06, 1.02, 1.06],
                  height_ratios=[1.02, 1.00], wspace=0.48, hspace=0.46,
                  left=0.072, right=0.932, top=0.968, bottom=0.592)
    (ax_a, ax_b, ax_c), (ax_d, ax_e, ax_f) = gs.subplots()
    ax_g = fig.add_axes([0.016, 0.008, 0.968, 0.520], xlim=(0, 100), ylim=(0, 100))
    pos_a = ax_a.get_position()
    ax_a.set_axes_locator(None)
    ax_a.set_position([0.018, pos_a.y0 - 0.028, pos_a.x1 - 0.018 + 0.008, pos_a.height + 0.032])
    panel_e(ax_a, interp_dir)
    pos_b = ax_b.get_position()
    ax_b.set_axes_locator(None)
    ax_b.set_position([pos_b.x0 - 0.006, pos_b.y0, pos_b.width, pos_b.height])
    panel_a(ax_b, interp_dir)
    panel_b(ax_c, cv_rows, cond_rows)
    pos_d = ax_d.get_position()
    ax_d.set_axes_locator(None)
    ax_d.set_position([0.114, pos_d.y0, pos_d.x1 - 0.114 + 0.008, pos_d.height])
    panel_c(ax_d, interp_dir)
    pos_e = ax_e.get_position()
    ax_e.set_axes_locator(None)
    ax_e.set_position([pos_e.x0 - 0.010, pos_e.y0, pos_e.width, pos_e.height])
    panel_d(ax_e, interp_dir)
    panel_f(ax_f, interp_dir)
    panel_g_mcts(ax_g)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_a, bbox_b, bbox_c, bbox_d, bbox_e, bbox_f, _ = (
        ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        for ax in (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g)
    )
    x_col1 = max(0.014, min(ax_a.get_position().x0, bbox_d.x0))
    y_r0 = ax_b.get_position().y1 + 0.010
    y_r1 = ax_d.get_position().y1 + 0.010
    y_r2 = ax_g.get_position().y1 + 0.004
    for x, y, title in (
        (x_col1, y_r0, "a  Pre-docking 3-rule decision path"),
        (bbox_b.x0, y_r0, "b  Pre-docking triage rule funnel"),
        (bbox_c.x0, y_r0, "c  Cross-tree discrimination (all vs. gated)"),
        (x_col1, y_r1, "d  Pre-docking attribution (Saabas)"),
        (bbox_e.x0, y_r1, "e  Same-prefix candidate screening"),
        (bbox_f.x0, y_r1, "f  Epoch-wise self-improvement"),
        (x_col1, y_r2, "g  Real 5-layer MCTS fragment-tree expansion & exact leaf-gate selection (BRAF, Tree 16)"),
    ):
        fig.text(x, y, title, fontsize=8.0, fontweight="bold", color=INK, ha="left", va="bottom")
    return fig


def render(interp_dir, out_dir, palette=DEFAULT_PALETTE, cond_csv=DEFAULT_COND_CSV):
    apply_palette(palette)
    with plt.rc_context(STYLE):
        font_manager.findfont("Arial", fallback_to_default=False)
        fig = build_figure(interp_dir, cond_csv)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_dir / f"{OUTPUT_NAME}.pdf", dpi=OUTPUT_DPI, bbox_inches=None)
            # Agg truncates fractional pixel dimensions. Round the raster canvas
            # separately so the PDF retains the exact millimetre MediaBox.
            pixels = np.rint(fig.get_size_inches() * OUTPUT_DPI).astype(int)
            fig.set_size_inches(pixels / OUTPUT_DPI, forward=False)
            fig.savefig(out_dir / f"{OUTPUT_NAME}.png", dpi=OUTPUT_DPI, bbox_inches=None)
        finally:
            plt.close(fig)
    print("PYXIS_STYLE_FIG4_UNIFIED_OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interp-dir", type=Path, default=DEFAULT_INTERP_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--palette", choices=PALETTE_NAMES, default=DEFAULT_PALETTE)
    parser.add_argument("--cond-csv", type=Path, default=DEFAULT_COND_CSV)
    args = parser.parse_args()
    render(**vars(args))


if __name__ == "__main__":
    main()
