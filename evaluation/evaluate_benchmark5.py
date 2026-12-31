"""Evaluate and plot Part I Optimized StereoLinkGPT-v2 vs Baseline-v1 across the 5 GEAM benchmarks.

Targets: parp1, fa7, 5ht1b, braf, jak2
Official MOOD/GEAM active medians: parp1=-10.0, fa7=-8.5, 5ht1b=-8.7845, braf=-10.3, jak2=-9.1

Computes:
- Top-5% Docking Score (all & qualified), Mean DS
- Standard Hit Ratio (DS < active_median, QED > 0.5, SA < 5)
- Strict Hit Ratio   (DS < active_median, QED > 0.7, SA < 3) & Retention
- Ligand Efficiency (LE = -DS / HA), MW, QED, SA_raw
- Exact Novelty vs 1M ChEMBL37 (Novel Standard & Strict Hit Ratio, Tanimoto < 0.4), IntDiv1, Unique Bemis-Murcko Scaffolds
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from pyxis.config import (
    BENCHMARK5_ACTIVE_MEDIANS,
    BENCHMARK5_TARGETS,
    STANDARD_QED_MIN,
    STANDARD_SA_MAX,
    STRICT_QED_MIN,
    STRICT_SA_MAX,
)

RDLogger.DisableLog("rdApp.*")

# Display names and colors shared by the summary and external-baseline figures.
_EXTERNAL_STYLES = {
    "reinvent": ("REINVENT4 (2017)", "#d1495b"),
    "graph_ga": ("Graph GA (2019)", "#e69f00"),
    "gegl": ("GEGL (2020)", "#699447"),
    "ga_d": ("GA+D (2020)", "#c77cff"),
    "morld": ("MORLD (2020)", "#a8763e"),
    "hiervae": ("HierVAE (2020)", "#5b8e7d"),
    "rationalerl": ("RationaleRL (2020)", "#3d5a80"),
    "drugex": ("DrugEx (2021)", "#9264ab"),
    "freed": ("FREED (2021)", "#8c564b"),
    "mars": ("MARS (2021)", "#bc4749"),
    "mood": ("MOOD (2023)", "#2a9d8f"),
    "augmented_memory": ("Augmented Memory (2024)", "#d970a7"),
    "geam": ("GEAM (2024)", "#159c90"),
    "genetic_gfn": ("Genetic GFN (2024)", "#797c36"),
    "saturn": ("Saturn (2025)", "#62717d"),
    "genmol": ("GenMol (2025)", "#e76f51"),
    "rxnflow": ("RxnFlow (2025)", "#264653"),
    "graph_grpo": ("Graph-GRPO (2026)", "#df713b"),
}

_FIGURE_PADDING = {
    "figure.constrained_layout.w_pad": 0.15,
    "figure.constrained_layout.h_pad": 0.12,
    "figure.constrained_layout.wspace": 0.04,
    "figure.constrained_layout.hspace": 0.05,
}


def _load_scores(scores_jsonl: Path) -> list[dict[str, Any]]:
    rows = []
    with scores_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") != "ok" or not r.get("smiles"):
                continue
            try:
                ds = float(r["docking_affinity"])
                qed = float(r["qed"])
                sa_raw = float(r["sa_raw"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            # Inclusive bounds reject NaN, infinities, and finite QuickVina2 overflows near -1e24.
            if -30.0 <= ds <= 50.0 and 0.0 <= qed <= 1.001 and 0.0 <= sa_raw <= 10.5:
                rows.append(r)
    rows.sort(key=lambda x: int(x.get("success_index") or 10**9))
    return rows


def evaluate_pool_benchmark5(
    scores_jsonl: Path,
    arm: str,
    target: str,
    seed: int,
    sim_map: dict[str, float] | None = None,
) -> dict[str, Any]:
    rows = _load_scores(scores_jsonl)
    n = len(rows)
    med = BENCHMARK5_ACTIVE_MEDIANS[target]
    ds = np.array([float(r["docking_affinity"]) for r in rows], dtype=np.float64)
    qed = np.array([float(r["qed"]) for r in rows], dtype=np.float64)
    sa = np.array([float(r["sa_raw"]) for r in rows], dtype=np.float64)
    smis = [str(r["smiles"]) for r in rows]

    ha = np.zeros(n, dtype=np.int32)
    mw = np.zeros(n, dtype=np.float64)
    scafs: set[str] = set()
    for i, smi in enumerate(smis):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            ha[i] = mol.GetNumHeavyAtoms()
            mw[i] = float(Descriptors.MolWt(mol))
            try:
                sc = MurckoScaffold.GetScaffoldForMol(mol)
                if sc is not None:
                    scafs.add(Chem.MolToSmiles(sc, canonical=True, isomericSmiles=False))
            except Exception:
                pass

    le_pos = np.where(ha > 0, -ds / np.maximum(ha, 1), np.nan)
    std_q = (qed > STANDARD_QED_MIN) & (sa < STANDARD_SA_MAX)
    strict_q = (qed > STRICT_QED_MIN) & (sa < STRICT_SA_MAX)
    beats = ds < med
    std_hit = beats & std_q
    strict_hit = beats & strict_q

    k5 = max(1, int(math.ceil(0.05 * n)))
    top5_all_ds = float(np.mean(np.sort(ds)[:k5]))
    top5_std_ds = float(np.mean(np.sort(ds[std_q])[: min(k5, int(std_q.sum()))])) if std_q.any() else float("nan")
    top5_strict_ds = float(np.mean(np.sort(ds[strict_q])[: min(k5, int(strict_q.sum()))])) if strict_q.any() else float("nan")

    novel_std_pct = float("nan")
    novel_strict_pct = float("nan")
    if sim_map is not None:
        std_smis = [smis[i] for i in np.where(std_hit)[0]]
        str_smis = [smis[i] for i in np.where(strict_hit)[0]]
        novel_std_pct = 100.0 * sum(1 for s in std_smis if sim_map.get(s, 1.0) < 0.4) / max(n, 1)
        novel_strict_pct = 100.0 * sum(1 for s in str_smis if sim_map.get(s, 1.0) < 0.4) / max(n, 1)

    return {
        "arm": arm,
        "target": target,
        "seed": seed,
        "pool_size": n,
        "active_median_ds": med,
        "standard_hit_ratio_pct": 100.0 * float(std_hit.mean()),
        "strict_hit_ratio_pct": 100.0 * float(strict_hit.mean()),
        "strict_retention_pct": 100.0 * float(strict_hit.sum()) / max(int(std_hit.sum()), 1),
        "ds_mean": float(np.mean(ds)),
        "ds_top5pct_all": top5_all_ds,
        "ds_top5pct_std_qual": top5_std_ds,
        "ds_top5pct_strict_qual": top5_strict_ds,
        "le_pos_mean": float(np.nanmean(le_pos)),
        "le_pos_hits_mean": float(np.nanmean(le_pos[std_hit])) if std_hit.any() else float("nan"),
        "mw_mean": float(np.mean(mw)),
        "qed_mean": float(np.mean(qed)),
        "sa_mean": float(np.mean(sa)),
        "unique_scaffolds": len(scafs),
        "novel_standard_hit_ratio_pct": novel_std_pct,
        "novel_strict_hit_ratio_pct": novel_strict_pct,
    }


def _flagship_arm(present: set[str]) -> str:
    return "part1_v23_feasible_gated" if "part1_v23_feasible_gated" in present else "part1_v21_compact_mw"


def _benchmark_target_means(df: pd.DataFrame) -> pd.DataFrame:
    """Average replicates first so each benchmark target has equal weight."""
    return df.loc[df["target"].isin(BENCHMARK5_TARGETS)].groupby(["arm", "target"]).mean(numeric_only=True)


def _style_horizontal_bars(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str, *, bbox_inches: str | None = None) -> None:
    with plt.rc_context({"pdf.fonttype": 42}):
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches=bbox_inches)
    plt.close(fig)


def _plot_labeled_pareto(
    ax: plt.Axes,
    points: pd.DataFrame,
    labels: dict[str, str],
    colors: dict[str, str],
    flagship: str,
    *,
    reverse_x: bool,
    fontsize: float,
    star_size: float = 170,
) -> None:
    points = points.replace([np.inf, -np.inf], np.nan).dropna()
    if points.empty:
        return
    xcol, ycol = points.columns
    low, high = points[xcol].min(), points[xcol].max()
    span = high - low or max(abs(low) * 0.05, 0.01)
    # Reserve the right side of the axes for labels, with one slot per point in y order.
    ax.set_xlim((high + 0.10 * span, low - 0.86 * span) if reverse_x
                else (low - 0.10 * span, high + 0.86 * span))
    bottom, top = points[ycol].min(), points[ycol].max()
    pad = (top - bottom or max(abs(bottom) * 0.05, 0.01)) * 0.12
    ax.set_ylim(bottom - pad, top + pad)
    points = points.sort_values(ycol, kind="stable")
    gap = min(0.075, 0.94 / max(len(points) - 1, 1))
    previous = 0.03 - gap
    for i, (arm, point) in enumerate(points.iterrows()):
        xval, yval = point[xcol], point[ycol]
        desired = (yval - bottom + pad) / (top - bottom + 2 * pad)
        slot = min(max(desired, previous + gap), 0.97 - (len(points) - i - 1) * gap)
        previous = slot
        marker = "o" if arm.startswith(("baseline", "part1", "ablation")) else "s"
        if arm == "part1_v2_le_hybrid":
            marker = "D"
        ax.scatter(xval, yval, s=star_size if arm == flagship else 80, color=colors[arm],
                   marker="*" if arm == flagship else marker, edgecolor="#243348",
                   zorder=5 if arm == flagship else 4)
        ax.annotate(labels[arm], (xval, yval), xytext=(0.64, slot), textcoords="axes fraction",
                    ha="left", va="center", fontsize=fontsize, fontweight="bold" if arm == flagship else "normal",
                    arrowprops={"arrowstyle": "-", "color": colors[arm], "lw": 0.65, "relpos": (0, 0.5)}, zorder=3)


def plot_part1_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    target_means = _benchmark_target_means(df)
    if target_means.empty:
        return
    targets = [t for t in BENCHMARK5_TARGETS if t in target_means.index.get_level_values("target")]
    styles = {
        **_EXTERNAL_STYLES,
        "baseline_v1": ("StereoLinkGPT-v1", "#94c4dc"),
        "part1_delayed_surrogate": ("StereoLinkGPT-v2 (I-1+I-3)", "#286ca6"),
        "part1_full_v2": ("StereoLinkGPT-v2 (I-1+I-2raw+I-3)", "#174982"),
        "part1_v2_le_hybrid": ("StereoLinkGPT-v2 (LE-Hybrid 6+6)", "#092959"),
        "part1_optimized_v2": ("StereoLinkGPT-v2 (Optimized)", "#38588d"),
        "part1_v21_compact_mw": ("StereoLinkGPT-v2.1 (Compact-MW)", "#001d4a"),
        "part1_v22_pareto_compact_div": ("StereoLinkGPT-v2.2 (Pareto-Div)", "#1d4ed8"),
        "part1_v23_feasible_gated": ("StereoLinkGPT-v2.3 (Feasible-Gated)", "#b91c1c"),
        "ablation_no_lora": ("Ablation: w/o LoRA", "#94a3b8"),
        "ablation_no_pareto": ("Ablation: w/o Pareto", "#64748b"),
        "ablation_static_prefix": ("Ablation: Static Prefix", "#cbd5e1"),
        "ablation_no_epsilon": ("Ablation: w/o Epsilon", "#475569"),
    }
    present = set(target_means.index.get_level_values("arm"))
    arms = [arm for arm in styles if arm in present] + sorted(present - styles.keys())
    labels = {arm: styles.get(arm, (arm, "#475569"))[0] for arm in arms}
    colors = {arm: styles.get(arm, (arm, "#475569"))[1] for arm in arms}
    n_arms = len(arms)
    compact_arm = "part1_v23_feasible_gated" if "part1_v23_feasible_gated" in present else "part1_v21_compact_mw"
    if n_arms > 15:
        comparison_size, legend_cols, legend_y, legend_font, layout_top = (21, 12), 6, 0.962, 8.2, 0.84
    elif n_arms > 8:
        comparison_size, legend_cols, legend_y, legend_font, layout_top = (19, 11), 5, 0.956, 9.2, 0.87
    else:
        comparison_size, legend_cols, legend_y, legend_font, layout_top = (16.5, 10.2), min(4, n_arms), 0.956, 9.2, 0.90
    fig, axes = plt.subplots(2, 2, figsize=comparison_size)
    panels = [
        (axes[0, 0], "standard_hit_ratio_pct", "Standard Hit Ratio (%)\n(DS < Active Median, QED > 0.5, SA < 5)", False),
        (axes[0, 1], "strict_hit_ratio_pct", "Strict Hit Ratio (%)\n(DS < Active Median, QED > 0.7, SA < 3)", False),
        (axes[1, 0], "ds_top5pct_std_qual", "Top-5% Qualified Docking Score\n(kcal/mol, more negative = better)", True),
        (axes[1, 1], "le_pos_mean", "Mean Ligand Efficiency\n(LE = −DS / Heavy Atoms)", False),
    ]

    x = np.arange(len(targets))
    w = min(0.28, 0.82 / n_arms)
    for ax, col, title, invert in panels:
        per_target = target_means[col].unstack("target").reindex(columns=targets)
        all_vals = []
        for i, arm in enumerate(arms):
            vals = per_target.loc[arm]
            clean_vals = [0.0 if not math.isfinite(v) else v for v in vals]
            all_vals.extend(clean_vals)
            offset = (i - (n_arms - 1) / 2.0) * w
            ax.bar(
                x + offset,
                clean_vals,
                w,
                color=colors.get(arm, "#475569"),
                edgecolor="#1e293b",
                linewidth=0.6,
                label=labels.get(arm, arm),
            )
            if n_arms > 10:
                continue
            for bx, v in zip(x + offset, vals):
                if not math.isfinite(v):
                    continue
                # On an inverted y-axis (0 at bottom, -16 at top), more negative is higher up,
                # so va="bottom" places text cleanly above the bar tip.
                va = "bottom"
                dy = -0.22 if invert else max(abs(v) * 0.018, 0.005)
                fmt = f"{v:.2f}" if col.startswith("ds_") or col.startswith("le_") else f"{v:.1f}"
                is_bold = arm == compact_arm
                fs = 6.5 if n_arms >= 6 else 7.4
                ax.text(bx, v + dy, fmt, ha="center", va=va, fontsize=fs, fontweight="bold" if is_bold else "normal", rotation=90 if n_arms >= 6 else 0)
        if invert:
            lo = min(all_vals) if all_vals else -12.0
            ax.set_ylim(0, (lo or -1) * (1.08 if n_arms > 10 else 1.38))
        else:
            hi = max(all_vals) if all_vals else 1.0
            ax.set_ylim(0, (hi or 1) * (1.08 if n_arms > 10 else 1.36))
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in targets], fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, legend_y),
        ncol=legend_cols,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=legend_font,
    )
    for arm, text in zip(arms, legend.get_texts()):
        if arm == compact_arm:
            text.set_fontweight("bold")
    fig.suptitle(
        "StereoLinkGPT-v2 vs External Baselines — 5-Target Classic Benchmark (3,000 mols/pool)",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, layout_top])
    _save_figure(fig, out_dir, "fig_part1_benchmark5_comparison", bbox_inches="tight")

    glob = target_means.groupby(level="arm").mean()
    if n_arms > 8:
        ranking = glob.loc[arms].sort_values("strict_hit_ratio_pct", ascending=False, kind="stable")
        metrics = [
            ("standard_hit_ratio_pct", "Standard Hit Ratio (%)", 2),
            ("strict_hit_ratio_pct", "Strict Hit Ratio (%)", 2),
            ("ds_top5pct_std_qual", "Top-5% Qualified DS (kcal/mol)", 3),
            ("le_pos_hits_mean", "Hit Mean LE", 4),
        ]
        counts = target_means.groupby(level="arm").count()
        fig3, rank_axes = plt.subplots(1, 4, sharey=True, figsize=(20.5, max(7.8, 0.44 * n_arms)))
        positions = np.arange(n_arms)
        for ax, (metric, title, digits) in zip(rank_axes, metrics):
            values = ranking[metric]
            ax.barh(positions, values, color=[colors[arm] for arm in ranking.index], height=0.68)
            for y, (arm, value) in enumerate(values.items()):
                finite = np.isfinite(value)
                tip = value if finite else 0
                count = counts.at[arm, metric]
                label = f"{value:.{digits}f}" if finite else "N/A"
                if finite and count < len(BENCHMARK5_TARGETS):
                    label += f" ({count}/5)"
                left = tip < 0
                ax.annotate(label, (tip, y), xytext=(-4 if left else 4, 0),
                            textcoords="offset points", va="center", ha="right" if left else "left",
                            fontsize=8.5, fontweight="bold" if arm == compact_arm else "normal")
            # Include the origin and reserve room for numeric labels, including partial coverage.
            finite_values = values[np.isfinite(values)]
            lo = min(0., finite_values.min()) if len(finite_values) else 0.
            hi = max(0., finite_values.max()) if len(finite_values) else 0.
            span = hi - lo or 1.
            ax.set_xlim(lo - (0.44 if lo < 0 else 0.02) * span, hi + (0.44 if hi > 0 or lo == 0 else 0.04) * span)
            ax.set_title(title, fontsize=11, fontweight="bold")
            _style_horizontal_bars(ax)
        rank_axes[0].set_yticks(positions, [labels[arm] for arm in ranking.index])
        for arm, tick in zip(ranking.index, rank_axes[0].get_yticklabels()):
            if arm == compact_arm:
                tick.set_fontweight("bold")
        rank_axes[0].invert_yaxis()
        fig3.suptitle("Five-target mean performance, ranked by strict hit ratio", fontsize=15, fontweight="bold")
        fig3.tight_layout(rect=[0, 0, 1, 0.95])
        _save_figure(fig3, out_dir, f"fig_benchmark5_{n_arms}methods_ranking", bbox_inches="tight")

    pareto_size = (18, 7) if n_arms > 8 else (14.5, 5.8)
    if n_arms > 16:
        pareto_size = (20, max(7.5, 0.40 * n_arms))
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=pareto_size)
    scatter_labels = {arm: label.replace("StereoLinkGPT-", "SLG-") for arm, label in labels.items()}
    for ax, xcol, ycol, reverse in (
        (ax1, "ds_top5pct_std_qual", "strict_hit_ratio_pct", True),
        (ax2, "mw_mean", "le_pos_mean", False),
    ):
        _plot_labeled_pareto(ax, glob.loc[arms, [xcol, ycol]], scatter_labels, colors, compact_arm,
                             reverse_x=reverse, fontsize=7.8 if n_arms > 16 else 8.3)

    ax1.set_xlabel("Top-5% Qualified Docking Score (kcal/mol, right = stronger)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Strict Hit Ratio (%) [QED > 0.7, SA < 3]", fontsize=10, fontweight="bold")
    ax1.set_title("Affinity vs. Strict Drug-Likeness Pareto Frontier\n(Top-Right = Better)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xlabel("Mean Molecular Weight (Da, left = more compact)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Mean Ligand Efficiency (LE = −DS / Heavy Atoms)", fontsize=10, fontweight="bold")
    ax2.set_title("Molecular Compactness vs. Atom Efficiency\n(Top-Left = Better)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig2.suptitle("5-Target Global Pareto & Efficiency Comparison (3,000 mols/pool)", fontsize=13, fontweight="bold", y=1.01)
    fig2.tight_layout()
    _save_figure(fig2, out_dir, "fig_benchmark5_pareto_tradeoff", bbox_inches="tight")


def plot_part4_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    styles = {
        "part1_v23_feasible_gated": ("v2.3 Feasible-Gated (Full+)", "#b91c1c"),
        "part1_v21_compact_mw": ("v2.1 Compact-MW (Base)", "#001d4a"),
        "ablation_no_epsilon": ("w/o Epsilon (Greedy)", "#3b82f6"),
        "part1_delayed_surrogate": ("w/o Compact-MW", "#0284c7"),
        "ablation_no_pareto": ("w/o Pareto Reward", "#d97706"),
        "ablation_static_prefix": ("w/o Dynamic Prefix", "#7c3aed"),
        "ablation_no_lora": ("w/o Target LoRA", "#dc2626"),
        "baseline_v1": ("v1 Baseline", "#64748b"),
    }
    present = set(df["arm"])
    arms = [arm for arm in styles if arm in present]
    if len(arms) < 4:
        return
    target_means = _benchmark_target_means(df.loc[df["arm"].isin(arms)])
    means = target_means.groupby(level="arm").mean().reindex(arms)
    colors = [styles[arm][1] for arm in arms]
    y = np.arange(len(arms))
    with plt.rc_context(_FIGURE_PADDING):
        fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True, constrained_layout=True)
    strict_ax, retention_ax, dock_ax, mass_ax = axes.flat
    for ax, title in zip(axes.flat, (
        "(a)  Strict hit ratio", "(b)  Standard hits and strict retention",
        "(c)  Docking affinity", "(d)  Molecular weight and drug-likeness",
    )):
        _style_horizontal_bars(ax)
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=9)
    strict_ax.set_yticks(y, [styles[arm][0] for arm in arms], fontsize=10)
    strict_ax.set_ylim(len(arms) - 0.45, -1.35)  # Keep a row above the data for the paired-bar legends.
    flagship = _flagship_arm(present)
    for ax in axes[:, 0]:
        for arm, tick in zip(arms, ax.get_yticklabels()):
            if arm == flagship:
                tick.set_fontweight("bold")

    strict = means["strict_hit_ratio_pct"]
    base = strict.get("part1_v21_compact_mw", np.nan)
    bars = strict_ax.barh(y, strict, color=colors, height=0.64)
    xlabel = "Strict hit ratio (%)"
    delta_labels = None
    if np.isfinite(base):
        delta_labels = [f"{v:.1f}% ({v - base:+.1f}%)" for v in strict]
        xlabel += "   (Δ from v2.1 in percentage points)"
    strict_ax.bar_label(bars, labels=delta_labels, fmt="%.1f%%", padding=4, fontsize=9)
    max_strict = strict.max()
    strict_ax.set_xlim(0, (max_strict if max_strict > 0 else 1.0) * 1.42)
    strict_ax.set_xlabel(xlabel)

    hit_metrics = ("standard_hit_ratio_pct", "strict_retention_pct")
    dock_metrics = ("ds_top5pct_strict_qual", "ds_mean")
    for ax, metrics, names, fmt in (
        (retention_ax, hit_metrics, ("Standard hit ratio", "Strict retention"), "%.1f%%"),
        (dock_ax, dock_metrics, ("Top 5% (strict-qualified)", "Pool mean"), "%.2f"),
    ):
        for metric, name, offset, color in zip(metrics, names, (-0.18, 0.18), ("#365875", "#93b8b0")):
            bars = ax.barh(y + offset, means[metric], height=0.31, color=color, label=name)
            ax.bar_label(bars, fmt=fmt, padding=4, fontsize=9)
        ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    max_pct = means[list(hit_metrics)].max().max()
    retention_ax.set_xlim(0, (max_pct if max_pct > 0 else 1.0) * 1.25)
    retention_ax.set_xlabel("Hit ratio or retention (%)")
    min_ds = means[list(dock_metrics)].min().min()
    dock_ax.set_xlim((min_ds if min_ds < 0 else -1.0) * 1.28, 0.2)
    dock_ax.set_xlabel("Docking score (kcal/mol)")

    mass = means["mw_mean"]
    bars = mass_ax.barh(y, mass, color=colors, height=0.64)
    mass_labels = []
    for mw, qed, sa in zip(mass, means["qed_mean"], means["sa_mean"]):
        qed_label = f"{qed:.3f}" if np.isfinite(qed) else "N/A"
        sa_label = f"{sa:.2f}" if np.isfinite(sa) else "N/A"
        mass_labels.append(f"{mw:.1f} Da (QED={qed_label}, SA={sa_label})")
    mass_ax.bar_label(bars, labels=mass_labels, padding=4, fontsize=9)
    max_mw = mass.max()
    mass_ax.set_xlim(0, (max_mw if max_mw > 0 else 1.0) * 1.55)
    mass_ax.set_xlabel("Mean molecular weight (Da)")
    fig.suptitle("StereoLinkGPT ablation study across five targets", fontsize=17, fontweight="bold")
    _save_figure(fig, out_dir, "fig_part4_ablation_study")


def plot_flagship_1v18(df: pd.DataFrame, out_dir: Path) -> None:
    present = set(df["arm"])
    flagship = _flagship_arm(present)
    externals = [arm for arm in _EXTERNAL_STYLES if arm in present]
    if flagship not in present or len(externals) < 10:
        return
    arms = [flagship, *externals]
    target_means = _benchmark_target_means(df.loc[df["arm"].isin(arms)])
    means = target_means.groupby(level="arm").mean().reindex(arms)
    comparators = ("saturn", "genmol", "graph_ga", "hiervae", "geam", "graph_grpo")
    labels = {arm: _EXTERNAL_STYLES[arm][0].rsplit(" (", 1)[0] for arm in externals}
    labels[flagship] = ("StereoLinkGPT-v2.3 (Feasible-Gated)" if flagship == "part1_v23_feasible_gated"
                        else "StereoLinkGPT-v2.1 (Compact-MW)")
    colors = {arm: _EXTERNAL_STYLES[arm][1] if arm in comparators else "#9daeba" for arm in externals}
    colors[flagship] = "#b91c1c"

    with plt.rc_context(_FIGURE_PADDING):
        fig = plt.figure(figsize=(19.5, 13.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.85])
    rank_ax = fig.add_subplot(grid[0, 0])
    pareto_ax = fig.add_subplot(grid[0, 1])
    target_ax = fig.add_subplot(grid[1, :])
    for ax, title in (
        (rank_ax, "(a)  Five-target mean strict hit ratio"),
        (pareto_ax, "(b)  Docking affinity and strict hit ratio"),
        (target_ax, "(c)  Strict hit ratio by target"),
    ):
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=10)

    ranking = means["strict_hit_ratio_pct"].sort_values(ascending=False, kind="stable")
    y = np.arange(len(ranking))
    bars = rank_ax.barh(y, ranking, height=0.68, color=[colors[arm] for arm in ranking.index])
    values = rank_ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    rank_ax.set_yticks(y, [labels[arm] for arm in ranking.index], fontsize=10)
    for arm, tick, value in zip(ranking.index, rank_ax.get_yticklabels(), values):
        if arm == flagship:
            tick.set_fontweight("bold")
            value.set_fontweight("bold")
    rank_ax.set_ylim(len(y) - 0.4, -0.6)
    max_strict = ranking.max()
    rank_ax.set_xlim(0, (max_strict if max_strict > 0 else 1.0) * 1.22)
    rank_ax.set_xlabel("Strict hit ratio (%)")
    _style_horizontal_bars(rank_ax)

    _plot_labeled_pareto(pareto_ax, means[["ds_top5pct_strict_qual", "strict_hit_ratio_pct"]],
                         labels, colors, flagship, reverse_x=True, fontsize=9, star_size=220)
    pareto_ax.set_xlabel("Top-5% strict-qualified docking score (kcal/mol, stronger to the right)")
    pareto_ax.set_ylabel("Strict hit ratio (%)")
    pareto_ax.set_axisbelow(True)
    pareto_ax.grid(linestyle=":", alpha=0.4)
    pareto_ax.spines[["top", "right"]].set_visible(False)

    target_arms = [flagship, *(arm for arm in comparators if arm in present)]
    by_target = target_means["strict_hit_ratio_pct"].unstack("arm").reindex(
        index=BENCHMARK5_TARGETS, columns=target_arms
    )
    x = np.arange(len(by_target))
    width = min(0.32, 0.86 / len(target_arms))
    for i, arm in enumerate(target_arms):
        offset = (i - (len(target_arms) - 1) / 2) * width
        bars = target_ax.bar(x + offset, by_target[arm], width=0.92 * width, color=colors[arm], label=labels[arm])
        target_ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9,
                            fontweight="bold" if arm == flagship else "normal")
    target_ax.set_xticks(x, [t.upper() for t in by_target.index], fontsize=11, fontweight="bold")
    target_ax.set_xlim(-0.5, len(x) - 0.5)
    peak = by_target.max().max()
    target_ax.set_ylim(0, (peak if peak > 0 else 1.0) * 1.22)
    target_ax.set_ylabel("Strict hit ratio (%)")
    target_ax.set_axisbelow(True)
    target_ax.grid(axis="y", linestyle=":", alpha=0.4)
    target_ax.spines[["top", "right"]].set_visible(False)
    legend = target_ax.legend(loc="upper center", ncol=len(target_arms), frameon=False, fontsize=10)
    legend.get_texts()[0].set_fontweight("bold")
    fig.suptitle(f"{labels[flagship]} vs. {len(externals)} external methods on the five-target benchmark",
                 fontsize=17, fontweight="bold")
    _save_figure(fig, out_dir, "fig_flagship_1v18_comparison")


def run_benchmark5_evaluation(
    exp_root: Path,
    seed: int = 42,
    chembl_fp_cache: Path | None = None,
    workers: int = 32,
    extra_runs_dirs: list[Path] | None = None,
) -> pd.DataFrame:
    runs_dir = exp_root / "runs"
    eval_out = exp_root / "evaluation_summary"
    eval_out.mkdir(parents=True, exist_ok=True)

    # Collect all hit SMILES for optional exact ChEMBL37 novelty lookup
    # First source wins for each arm/target/seed; extra roots fill missing pools.
    pools: dict[tuple[str, str], Path] = {}
    roots = [runs_dir, *(extra_runs_dirs or [])]
    for root in dict.fromkeys(Path(path).resolve() for path in roots):
        if root == runs_dir.resolve() and not root.exists() and extra_runs_dirs:
            continue
        for arm_dir in sorted(root.iterdir()):
            if not arm_dir.is_dir():
                continue
            for target in BENCHMARK5_TARGETS:
                sp = arm_dir / target / f"seed{seed}" / "evaluation" / "scores.jsonl"
                if sp.is_file():
                    key = (arm_dir.name, target)
                    if key in pools:
                        print(f"Skipping duplicate pool {sp}; using {pools[key]}")
                    else:
                        pools[key] = sp
    if not pools:
        raise ValueError(f"No benchmark score pools found for seed {seed} in {roots}")
    pool_entries = [(arm, target, sp) for (arm, target), sp in pools.items()]

    sim_map = None
    if chembl_fp_cache and chembl_fp_cache.exists():
        from stereolinkgpt_analysis.part2_benchmark.eval_novelty_diversity import (
            exact_max_tanimoto_parallel,
            smiles_to_packed_fp_batch,
        )

        hit_set: set[str] = set()
        for _, target, sp in pool_entries:
            med = BENCHMARK5_ACTIVE_MEDIANS[target]
            for r in _load_scores(sp):
                if float(r["docking_affinity"]) < med and float(r["qed"]) > 0.5 and float(r["sa_raw"]) < 5.0:
                    hit_set.add(str(r["smiles"]))
        hit_list = sorted(hit_set)
        if hit_list:
            data = np.load(chembl_fp_cache)
            qp, qc = smiles_to_packed_fp_batch(hit_list)
            sims = exact_max_tanimoto_parallel(qp, qc, data["packed"], data["counts"], workers=workers)
            sim_map = {s: float(v) for s, v in zip(hit_list, sims)}

    rows = [evaluate_pool_benchmark5(sp, arm, target, seed, sim_map=sim_map) for arm, target, sp in pool_entries]
    df = pd.DataFrame(rows).sort_values(["target", "arm"]).reset_index(drop=True)
    df.to_csv(eval_out / "benchmark5_per_target_comparison.csv", index=False)

    num_cols = [c for c in df.columns if c not in ("arm", "target", "seed")]
    glob = df.groupby("arm", as_index=False)[num_cols].mean()
    glob.to_csv(eval_out / "benchmark5_global_comparison.csv", index=False)

    if not df.empty:
        plot_part1_comparison(df, eval_out)
        plot_part4_ablation(df, eval_out)
        plot_flagship_1v18(df, eval_out)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Part I Benchmark5 results.")
    parser.add_argument("--exp-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chembl-fp-cache", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--extra-runs-dirs", type=Path, nargs="*",
                        help="Additional runs directories in priority order. The experiment root takes precedence.")
    args = parser.parse_args()
    df = run_benchmark5_evaluation(args.exp_root, args.seed, args.chembl_fp_cache, args.workers, args.extra_runs_dirs)
    cols = [
        "arm", "target", "standard_hit_ratio_pct", "strict_hit_ratio_pct",
        "ds_top5pct_std_qual", "le_pos_mean", "mw_mean", "qed_mean", "sa_mean",
        "novel_standard_hit_ratio_pct", "unique_scaffolds",
    ]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))
    print("\n=== 5-TARGET MEAN ===")
    print(df.groupby("arm")[[c for c in cols[2:] if c in df.columns]].mean().to_string())


if __name__ == "__main__":
    main()
